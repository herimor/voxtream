import io
import json
import tarfile
import wave

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.corpora import kazakh_tts as kz


def wav_bytes(seconds, rate=22050):
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\0\0" * int(seconds * rate))
    return data.getvalue()


def write_archive(folder, members, parts=3):
    """A tar.gz of `members` cut into `parts` files, as the repository has it."""
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        for name, content in members:
            if isinstance(content, str):
                content = content.encode()
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    blob = data.getvalue()
    step = len(blob) // parts + 1
    paths = []
    for k in range(parts):
        path = folder / f"ISSAI_KazakhTTS2.tar.gz.parta{'abc'[k]}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob[k * step : (k + 1) * step])
        paths.append(path)
    return paths


def clip(speaker, clip_id, text, seconds):
    """A clip in the archive; `speaker` may be `M1/Wiki`, a speaker and a category."""
    root = "ISSAI_KazakhTTS2"
    return [
        (f"{root}/{speaker}/Transcripts/{clip_id}.txt", text),
        (f"{root}/{speaker}/Audio/{clip_id}.wav", wav_bytes(seconds)),
    ]


def archive(tmp_path):
    members = [("ISSAI_KazakhTTS2/speaker_metadata.txt", "Speaker_ID Gender")]
    members += clip("F1", "inform_1_01", " Бұл Ресей,\nҚазақстан. ", 1.5)
    members += clip("F1", "inform_1_02", "Екі жүргізуші де.", 2.0)
    members += clip("M2", "Khabar_51_15", "Абай ауданының әкімі.", 3.0)
    members += clip("M1/Wiki", "wiki_9madeniettau2-bolіm3_15", "Мәдениет тауы.", 2.5)
    members += [
        ("ISSAI_KazakhTTS2/M2/Transcripts/no_audio.txt", "мәтін бар, дыбыс жоқ"),
        ("ISSAI_KazakhTTS2/M2/Audio/no_text.wav", wav_bytes(1.0)),
        ("ISSAI_KazakhTTS2/M2/Audio/../../escape.wav", wav_bytes(1.0)),
        ("ISSAI_KazakhTTS2/M2/Audio/sub/dir.wav", wav_bytes(1.0)),
        ("ISSAI_KazakhTTS2/M2/Other/x.wav", wav_bytes(1.0)),
    ]
    return write_archive(tmp_path / "raw" / "ISSAI_KazakhTTS2_by_parts", members)


def test_the_parts_are_read_as_one_stream(tmp_path):
    parts = archive(tmp_path)
    assert len(parts) == 3 and all(p.stat().st_size for p in parts)
    names = [member.name for _, member in kz.members(parts)]
    assert names[0] == "ISSAI_KazakhTTS2/speaker_metadata.txt" and len(names) == 14


def test_candidates_are_the_clips_with_a_transcript_and_audio(tmp_path):
    kz.candidates(tmp_path, archive(tmp_path))
    table = pq.read_table(tmp_path / "candidates.parquet")
    assert table.schema.names == kz.PROTOCOL_SCHEMA.names
    assert table.column("path").to_pylist() == [
        "F1/inform_1_01",
        "F1/inform_1_02",
        "M1/wiki_9madeniettau2-bolіm3_15",
        "M2/Khabar_51_15",
    ]
    assert table.column("speaker").to_pylist() == ["F1", "F1", "M1", "M2"]
    assert table.column("category").to_pylist() == ["", "", "Wiki", ""]
    assert table.column("text").to_pylist()[0] == "Бұл Ресей, Қазақстан."
    assert table.column("source_duration").to_pylist() == [1.5, 2.0, 2.5, 3.0]
    assert set(table.column("lang").to_pylist()) == {"kk"}
    assert set(table.column("split").to_pylist()) == {"train"}


def test_the_length_of_a_clip_is_that_of_its_file():
    data = wav_bytes(2.0)
    assert kz.wav_seconds(data[:4096], len(data)) == 2.0
    # a header that promises more than the file has
    assert kz.wav_seconds(data[:4096], 44 + 22050 * 2) == 1.0
    assert kz.wav_seconds(b"RIFF....WAVEnothing", 1000) is None
    long = wav_bytes(130.0)
    assert kz.wav_seconds(long[:4096], len(long)) is None


def test_draw_takes_up_to_the_hours_and_depends_on_the_seed_alone():
    paths = [f"F1/c{k:03d}" for k in range(100)]
    seconds = [36.0] * 100
    first = kz.draw("F1", paths, seconds, 0.5, seed=0)
    assert len(first) == 50 and set(first) <= set(paths)
    # the same whatever the order the clips come in
    assert kz.draw("F1", paths[::-1], seconds, 0.5, seed=0) == first
    assert kz.draw("F1", paths, seconds, 0.5, seed=1) != first
    # not the first fifty of the archive
    assert first != sorted(paths)[:50]
    # a speaker with less than the hours keeps every clip; so does `--hours 0`
    assert kz.draw("F1", paths, seconds, 10.0, seed=0) == sorted(paths)
    assert kz.draw("F1", paths, seconds, 0, seed=0) == sorted(paths)
    # a clip without a length is not taken
    assert kz.draw("F1", ["F1/a", "F1/b"], [None, 5.0], 10.0, seed=0) == ["F1/b"]


def candidates_table(tmp_path, clips):
    rows = [
        {
            "path": f"{speaker}/{clip_id}",
            "lang": "kk",
            "split": "train",
            "speaker": speaker,
            "category": "",
            "source_duration": seconds,
            "text": "мәтін",
        }
        for speaker, clip_id, seconds in clips
    ]
    table = pa.Table.from_pylist(rows, schema=kz.PROTOCOL_SCHEMA)
    pq.write_table(table, tmp_path / "candidates.parquet")


def test_sample_is_drawn_for_every_speaker(tmp_path):
    clips = [("F1", f"a{k:02d}", 36.0) for k in range(30)]
    clips += [("M2", f"b{k:02d}", 36.0) for k in range(5)]
    candidates_table(tmp_path, clips)

    kz.sample(tmp_path, hours=0.1, seed=0)

    protocol = pq.read_table(tmp_path / "protocol.parquet")
    speakers = protocol.column("speaker").to_pylist()
    assert speakers.count("F1") == 10 and speakers.count("M2") == 5
    report = json.loads((tmp_path / "sample.json").read_text())
    assert report["hours_asked"] == 0.1 and report["seed"] == 0
    assert report["speakers"]["F1"] == {
        "clips": 30,
        "hours": 0.3,
        "taken_clips": 10,
        "taken_hours": 0.1,
    }
    assert report["speakers"]["M2"]["taken_hours"] == 0.05


def test_sample_refuses_a_path_that_is_not_a_clip(tmp_path):
    candidates_table(tmp_path, [("..", "../escape", 5.0)])
    with pytest.raises(SystemExit):
        kz.sample(tmp_path, hours=10.0, seed=0)


def test_unpack_writes_the_audio_of_the_sample_and_deletes_the_parts(tmp_path):
    parts = archive(tmp_path)
    kz.candidates(tmp_path, parts)
    table = pq.read_table(tmp_path / "candidates.parquet")
    keep = pa.array([p != "F1/inform_1_02" for p in table.column("path").to_pylist()])
    pq.write_table(table.filter(keep), tmp_path / "protocol.parquet")

    kz.unpack(tmp_path, parts)

    audio = tmp_path / "audio"
    files = sorted(str(p.relative_to(audio)) for p in audio.rglob("*.wav"))
    assert files == [
        "F1/inform_1_01.wav",
        "M1/wiki_9madeniettau2-bolіm3_15.wav",
        "M2/Khabar_51_15.wav",
    ]
    assert (audio / "M2/Khabar_51_15.wav").read_bytes() == wav_bytes(3.0)
    assert not (tmp_path / "escape.wav").exists()
    assert json.loads((tmp_path / "unpack.json").read_text()) == {
        "clips": 3,
        "without_audio": 0,
    }
    assert not (tmp_path / "raw").exists()


def test_unpack_needs_the_parts(tmp_path):
    parts = archive(tmp_path)
    kz.candidates(tmp_path, parts)
    kz.sample(tmp_path, hours=10.0, seed=0)
    parts[1].unlink()
    with pytest.raises(SystemExit):
        kz.unpack(tmp_path, parts)


def test_the_parts_and_the_revision_are_read_back_from_the_listing(tmp_path):
    name = "ISSAI_KazakhTTS2_by_parts/ISSAI_KazakhTTS2.tar.gz.partaa"
    listing = {
        "repo": kz.REPO,
        "revision": "821c7d58",
        "parts": [{"name": name, "size": 5}],
    }
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    revision, parts = kz.archive_parts(tmp_path)
    assert revision == "821c7d58" and parts == [{"name": name, "size": 5}]
    assert kz.part_paths(tmp_path, parts) == [tmp_path / "raw" / name]

    listing["parts"][0]["name"] = "ISSAI_KazakhTTS.tar.gz"
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    with pytest.raises(SystemExit):
        kz.archive_parts(tmp_path)


def test_ten_hours_of_a_speaker_is_the_default():
    assert kz.HOURS == 10.0 and kz.LANG == "kk"


def test_a_second_draw_goes_on_where_the_first_one_stopped():
    paths = [f"F1/{k:04d}" for k in range(400)]
    seconds = [10.0 + k % 7 for k in range(400)]
    first = kz.draw("F1", paths, seconds, 0.2, seed=0)
    more = kz.draw("F1", paths, seconds, 0.2, seed=0, after=0.2)
    length = dict(zip(paths, seconds))
    # no clip is in both, and each has its hours
    assert more and not set(first) & set(more)
    assert 0.2 * 3600 - 17 < sum(length[path] for path in more) <= 0.2 * 3600
    # the two together are the draw of both their hours, give or take the clip at the seam
    both = kz.draw("F1", paths, seconds, 0.4, seed=0)
    assert set(first) <= set(both) and len(set(more) - set(both)) <= 1
    # nothing is left after all of it, and all that is left is taken with no hours
    assert kz.draw("F1", paths, seconds, 0.2, seed=0, after=10.0) == []
    rest = kz.draw("F1", paths, seconds, 0, seed=0, after=0.2)
    assert sorted(first + rest) == sorted(paths)
