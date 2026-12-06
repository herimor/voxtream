import io
import json
import wave

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.corpora import cml_tts


def wav_bytes(frames):
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(b"\0\0" * frames)
    return data.getvalue()


WAV = wav_bytes(36000)
STEM = "train-00000-of-00012-e5cf3a9ceb8d8a0e"


def shard_row(name, text, audio=WAV, **more):
    row = {
        "audio": {"bytes": audio, "path": name},
        "wav_filesize": 545804,
        "text": text,
        "transcript_wav2vec": "wokulski przybiegl do niej",
        "levenshtein": 0.875,
        "duration": 1.6326530612244898,  # of the dataset: 24000 / 22050 too long
        "num_words": 21,
        "speaker_id": 6892,
    }
    row.update(more)
    return row


def test_unpack_writes_a_clip_under_its_file_name_and_nothing_else(tmp_path):
    archive = tmp_path / f"{STEM}.parquet"
    rows = [
        shard_row("6892_10920_000780-0002.wav", " Wokulski przybiegł do niej. "),
        shard_row("../escape.wav", "a name that is a path"),
        shard_row("sub/dir.wav", "a name with a directory"),
        shard_row("6892_10920_000780-0003.flac", "a name of another kind"),
        shard_row("6892_10920_000780-0004.wav", "audio of another kind", audio=b"fLaC"),
        shard_row("6892_10920_000780-0005.wav", "no audio", audio=None),
        shard_row("7014_1_000001-0001.wav", ""),
    ]
    pq.write_table(pa.Table.from_pylist(rows), archive)

    target = tmp_path / "audio" / STEM
    out = cml_tts.unpack(archive, target)

    assert [row["id"] for row in out] == [
        "6892_10920_000780-0002",
        "7014_1_000001-0001",
    ]
    assert out[0]["text"] == "Wokulski przybiegł do niej."
    assert out[0]["speaker"] == "6892" and out[0]["num_words"] == 21
    # the length of the file, not the `duration` of the dataset
    assert out[0]["source_duration"] == 1.5 and out[0]["levenshtein"] == 0.875
    assert sorted(p.name for p in target.iterdir()) == [
        "6892_10920_000780-0002.wav",
        "7014_1_000001-0001.wav",
    ]
    assert (target / "6892_10920_000780-0002.wav").read_bytes() == WAV
    assert not (tmp_path / "audio" / "escape.wav").exists()


def test_clip_row_does_not_trust_the_shard():
    row = cml_tts.clip_row(
        "x",
        {"text": None, "duration": 12.5, "num_words": -5, "speaker_id": "../7"},
    )
    assert row["text"] == "" and row["speaker"] == ""
    assert row["source_duration"] is None and row["num_words"] is None
    assert cml_tts.wav_seconds(b"RIFF\x24\0\0\0WAVEfmt nothing") is None
    nan = cml_tts.clip_row("x", {"levenshtein": float("nan"), "speaker_id": True})
    assert nan["levenshtein"] is None and nan["speaker"] == ""


def write_shard(out_dir, stem, clips):
    """A shard as `fetch_shard` leaves it: its rows and, for `on_disk` ones, a file."""
    rows = []
    folder = out_dir / "audio" / stem
    folder.mkdir(parents=True)
    for clip_id, text, on_disk in clips:
        rows.append(cml_tts.clip_row(clip_id, shard_row(f"{clip_id}.wav", text)))
        if on_disk:
            (folder / f"{clip_id}.wav").write_bytes(WAV)
    marker = out_dir / "fetch" / f"{stem}.parquet"
    marker.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=cml_tts.ROW_SCHEMA), marker)


def test_protocol_keeps_the_clips_with_a_text_and_a_file(tmp_path):
    shards = [
        cml_tts.Shard("polish/train-00000-of-00002-aa.parquet", 1),
        cml_tts.Shard("polish/train-00001-of-00002-bb.parquet", 1),
    ]
    write_shard(
        tmp_path,
        "train-00000-of-00002-aa",
        [("a", "one", True), ("b", "", True), ("c", "three", False)],
    )
    write_shard(
        tmp_path, "train-00001-of-00002-bb", [("d", "four", True), ("a", "x", True)]
    )

    cml_tts.protocol("pl", tmp_path, shards)

    table = pq.read_table(tmp_path / "protocol.parquet")
    assert table.schema.names == cml_tts.PROTOCOL_SCHEMA.names
    assert table.column("path").to_pylist() == [
        "train-00000-of-00002-aa/a",
        "train-00001-of-00002-bb/d",
    ]
    assert table.column("text").to_pylist() == ["one", "four"]
    assert set(table.column("lang").to_pylist()) == {"pl"}
    assert set(table.column("split").to_pylist()) == {"train"}
    assert set(table.column("speaker").to_pylist()) == {"6892"}
    # the pipeline adds its own `duration`; the dataset's has another name
    assert "duration" not in table.schema.names


def test_protocol_needs_every_shard(tmp_path):
    with pytest.raises(SystemExit):
        cml_tts.protocol("pl", tmp_path, [cml_tts.Shard(f"polish/{STEM}.parquet", 1)])


def test_only_the_train_shards_of_the_language_are_taken():
    assert cml_tts.is_train_shard(f"polish/{STEM}.parquet", "pl")
    assert cml_tts.is_train_shard("polish/train-00000-of-00012.parquet", "pl")
    assert not cml_tts.is_train_shard(f"polish/{STEM}.parquet", "pt")
    for name in (
        "polish/dev-00000-of-00001-0f1c0bb0a4a3a4a1.parquet",
        "polish/test-00000-of-00001-0f1c0bb0a4a3a4a1.parquet",
        f"polish/../german/{STEM}.parquet",
        "cml_tts_dataset_segments_v0.1.tar.bz",
    ):
        assert not cml_tts.is_train_shard(name, "pl")


def test_the_shards_and_the_revision_are_read_back_from_the_listing(tmp_path):
    listing = {
        "repo": cml_tts.REPO,
        "revision": "48aedd7a",
        "lang": "pl",
        "shards": [{"name": f"polish/{STEM}.parquet", "size": 5}],
    }
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    revision, (shard,) = cml_tts.language_shards("pl", tmp_path)
    assert revision == "48aedd7a"
    assert (shard.stem, shard.size) == (STEM, 5)

    listing["shards"][0]["name"] = "polish/dev-00000-of-00001-aa.parquet"
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    with pytest.raises(SystemExit):
        cml_tts.language_shards("pl", tmp_path)
