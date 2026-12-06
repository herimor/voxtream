import io
import json
import os
import shutil
import subprocess
import wave

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.corpora import eurospeech as es
from voxtream.utils.text.languages import LANGUAGES

# GiB of train shards, as in the repository
GIB = {
    "bg": 106.1,
    "bs": 33.9,
    "da": 274.6,
    "et": 62.3,
    "hr": 247.0,
    "is": 39.3,
    "lt": 185.1,
    "lv": 66.1,
    "mt": 56.0,
    "nb": 195.0,
    "pt": 163.0,
    "sk": 124.0,
    "sl": 52.9,
    "sr": 82.2,
    "uk": 225.8,
}


def shard_row(key, text, cer=0.05, wer=0.2, duration=12.0, audio=b"OggS-audio"):
    return {
        "audio": {"bytes": audio, "path": None},
        "key": key,
        "country": "bosnia-herzegovina",
        "language": "bs",
        "video_id": "1668",
        "transcript_id": "1668",
        "start_seconds": 0.0,
        "end_seconds": duration,
        "duration_seconds": duration,
        "asr_transcript": "what the recognizer heard",
        "human_transcript": text,
        "cer": cer,
        "wer": wer,
        "original_transcript_start_idx": 32,
        "original_transcript_end_idx": 44,
    }


class Response:
    def __init__(self, status, content=b"", headers=None):
        self.status_code, self.content, self.headers = status, content, headers or {}


class Store:
    """A session that serves ranges of one file: the Hub redirects, the store answers."""

    def __init__(self, data):
        self.data = data
        self.hub = self.store = 0
        self.sent = 0

    def get(self, url, headers, allow_redirects, timeout):
        assert allow_redirects is False
        if "store.example" not in url:
            self.hub += 1
            return Response(
                302, headers={"Location": "https://store.example/file?sig=1"}
            )
        self.store += 1
        spec = headers["Range"][len("bytes=") :]
        size = len(self.data)
        if spec.startswith("-"):
            start, end = max(size - int(spec[1:]), 0), size - 1
        else:
            first, last = spec.split("-")
            start, end = int(first), min(int(last), size - 1)
        self.sent += end - start + 1
        content_range = f"bytes {start}-{end}/{size}"
        return Response(
            206, self.data[start : end + 1], {"Content-Range": content_range}
        )


def parquet_bytes(rows, row_group_size=2):
    data = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), data, row_group_size=row_group_size)
    return data.getvalue()


def test_the_rows_of_a_shard_are_read_without_its_audio():
    audio = b"OggS" + os.urandom(400_000)  # does not compress: the audio is the file
    rows = [
        shard_row("bosnia-herzegovina_1668_0_14825", " Dame i\ngospodo zastupnici. "),
        shard_row("bosnia-herzegovina_1668_1", "Hvala.", cer=0.0, wer=0.0, audio=audio),
        shard_row("bosnia-herzegovina_1668_2", "", audio=audio),
        shard_row("bosnia-herzegovina_1668_3", "treći", duration=15.5, audio=audio),
        shard_row("bosnia-herzegovina_1668_4", "peti", audio=audio),
    ]
    store = Store(parquet_bytes(rows))
    name = "bosnia-herzegovina/train-00000-of-00059.parquet"
    remote = es.RemoteFile(name, "77910a26", store)

    out = es.shard_rows(remote)

    assert [row["row"] for row in out] == [0, 1, 2, 3, 4]
    assert out[0]["key"] == "bosnia-herzegovina_1668_0_14825"
    assert out[0]["text"] == "Dame i gospodo zastupnici." and out[2]["text"] == ""
    assert out[1]["cer"] == 0.0 and out[1]["wer"] == 0.0
    assert out[3]["source_duration"] == 15.5 and out[3]["video_id"] == "1668"
    # one request to the Hub; the footer and a range per row group to the store
    assert store.hub == 1 and store.store == 1 + 3 and remote.requests == 5
    # and a small part of the file: the audio is not fetched
    assert store.sent < len(store.data) / 3


def test_a_range_that_was_not_fetched_costs_a_request_and_nothing_else():
    data = bytes(range(256)) * 40
    store = Store(data)
    remote = es.RemoteFile(
        "bosnia-herzegovina/train-00000-of-00059.parquet", "r", store
    )
    file = es.SparseFile(remote, len(data))
    file.add(1000, data[1000:2000])
    file.seek(1200)
    assert file.read(300) == data[1200:1500] and store.store == 0
    file.seek(-10, 2)
    assert file.read() == data[-10:] and file.tell() == len(data)
    assert store.hub == 1 and store.store == 1
    assert file.read(5) == b""


def test_clip_row_does_not_trust_the_shard():
    row = es.clip_row(
        3,
        {
            "human_transcript": None,
            "key": "a\nb",
            "video_id": 7,
            "cer": "low",
            "wer": float("nan"),
            "duration_seconds": 3600.0,
        },
    )
    assert row == {
        "row": 3,
        "key": "a b",
        "video_id": "",
        "cer": None,
        "wer": None,
        "source_duration": None,
        "text": "",
    }


def test_only_the_train_shards_of_the_language_are_taken():
    assert es.is_train_shard("bosnia-herzegovina/train-00000-of-00059.parquet", "bs")
    assert es.is_train_shard("norway/train-00342-of-00343.parquet", "nb")
    for name in (
        "bosnia-herzegovina/test-00000-of-00001.parquet",
        "bosnia-herzegovina/validation-00000-of-00001.parquet",
        "croatia/train-00000-of-00455.parquet",
        "bosnia-herzegovina/../croatia/train-00000-of-00455.parquet",
        "uk/train-00000-of-00277.parquet",
        "README.md",
    ):
        assert not es.is_train_shard(name, "bs")


def write_markers(out_dir, lang, shards):
    """The shards as `index` leaves them: {name: rows of the shard}."""
    out = []
    for name, rows in shards.items():
        shard = es.Shard(name, 1)
        marker = out_dir / "fetch" / f"{shard.stem}.parquet"
        marker.parent.mkdir(parents=True, exist_ok=True)
        clips = [es.clip_row(k, row) for k, row in enumerate(rows)]
        pq.write_table(pa.Table.from_pylist(clips, schema=es.ROW_SCHEMA), marker)
        out.append(shard)
    return out


def test_the_shortlist_is_the_best_hours_by_cer_and_wer(tmp_path):
    rows = [
        shard_row("a", "prvi", cer=0.00, wer=0.00, duration=36.0),  # the best on both
        shard_row("b", "drugi", cer=0.01, wer=0.90, duration=36.0),  # a poor wer
        shard_row("c", "treći", cer=0.02, wer=0.05, duration=36.0),  # second on both
        shard_row("d", "", cer=0.00, wer=0.00, duration=36.0),  # no transcript
        shard_row("e", "peti", cer=0.20, wer=0.01, duration=36.0),  # a poor cer
        shard_row("f", "šesti", cer=-1.0, wer=0.0, duration=36.0),  # not measured
    ]
    name = "bosnia-herzegovina/train-00000-of-00059.parquet"
    shards = write_markers(tmp_path, "bs", {name: rows})
    es.candidates("bs", tmp_path, shards)
    candidates = pq.read_table(tmp_path / "candidates.parquet")
    assert candidates.schema.names == es.CANDIDATE_SCHEMA.names
    assert candidates.num_rows == 5 and set(candidates.column("lang").to_pylist()) == {
        "bs"
    }

    es.shortlist(tmp_path, hours=0.02)

    kept = pq.read_table(tmp_path / "shortlist.parquet")
    assert kept.column("path").to_pylist() == [
        "train-00000-of-00059/000000",
        "train-00000-of-00059/000002",
    ]
    report = json.loads((tmp_path / "filter.json").read_text())
    assert report["candidates"] == {"clips": 5, "hours": 0.05}
    assert report["kept"] == {"clips": 2, "hours": 0.02}
    assert report["without_a_value"] == 1
    assert report["limits"] == {"cer": pytest.approx(0.02), "wer": pytest.approx(0.05)}
    assert report["shards_with_a_kept_clip"] == 1


def test_english_clips_of_maltese_are_not_candidates(tmp_path):
    rows = [
        shard_row("a", "fejn il-partit fil-gvern iħares lejn is-saltna tal-poter"),
        shard_row("b", "and the many needs of a social protection nature"),
    ]
    shards = write_markers(tmp_path, "mt", {"malta/train-00000-of-00109.parquet": rows})
    es.candidates("mt", tmp_path, shards)
    table = pq.read_table(tmp_path / "candidates.parquet")
    assert table.column("key").to_pylist() == ["a"]
    assert not es.english("fejn il-partit fil-gvern iħares lejn is-saltna tal-poter")


def opus(seconds, lead=0.0):
    """A clip of `seconds`, encoded the way the dataset is; `lead` seconds before it."""
    rate = 24000
    t = np.arange(int((lead + seconds) * rate)) / rate
    tone = np.where(t < lead, 0.0, 0.3 * np.sin(2 * np.pi * 440 * t))
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes((tone * 32767).astype("<i2").tobytes())
    done = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0"]
        + ["-c:a", "libopus", "-b:a", "48k", "-f", "ogg", "pipe:1"],
        input=data.getvalue(),
        capture_output=True,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")


@needs_ffmpeg
def test_decode_keeps_the_last_seconds_of_a_clip():
    data = opus(2.0, lead=0.5)
    assert data[:4] == es.OGG_MAGIC
    whole = es.decode(data, None)
    assert abs(len(whole) / es.SR - 2.5) < 0.05
    clip = es.decode(data, 2.0)
    assert len(clip) == 2 * es.SR and clip.dtype == np.dtype("<i2")
    # what is cut is the silence before the tone, not the tone
    assert np.abs(clip[: es.SR // 10]).max() > 3000
    assert np.abs(whole[: es.SR // 10]).max() < 300
    # a clip that is shorter than the dataset says stays as it is
    assert len(es.decode(data, 10.0)) == len(whole)
    # one with far more audio than its own is not the clip of the dataset
    assert es.decode(opus(1.0, lead=es.MAX_LEAD + 1.0), 1.0) is None
    assert es.decode(b"OggS-not-audio", 2.0) is None


def scores_table(paths, ovr, durations, statuses=None):
    statuses = statuses or ["ok"] * len(paths)
    return pa.table(
        {
            "path": paths,
            "status": statuses,
            "dnsmos_ovr": pa.array(ovr, pa.float32()),
            "dnsmos_sig": pa.array(ovr, pa.float32()),
            "dnsmos_bak": pa.array(ovr, pa.float32()),
            "duration": pa.array(durations, pa.float32()),
        }
    )


def shortlist_table(tmp_path, count):
    paths = [f"train-00000-of-00059/{k:06d}" for k in range(count)]
    rows = [
        {
            "path": path,
            "lang": "bs",
            "split": "train",
            "key": f"k{k}",
            "video_id": "1668",
            "cer": 0.01,
            "wer": 0.05,
            "source_duration": 12.0,
            "text": "tekst",
        }
        for k, path in enumerate(paths)
    ]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=es.CANDIDATE_SCHEMA),
        tmp_path / "shortlist.parquet",
    )
    folder = tmp_path / "audio" / "train-00000-of-00059"
    folder.mkdir(parents=True)
    for k in range(count):
        (folder / f"{k:06d}.flac").write_bytes(b"fLaC")
    return paths, folder


def test_select_keeps_the_half_of_the_trimmed_hours_that_sounds_best(tmp_path):
    paths, folder = shortlist_table(tmp_path, 6)
    ovr = [3.1, 3.6, None, 2.5, 3.4, 3.0]
    durations = [10.0, 10.0, None, 10.0, 10.0, 10.0]
    statuses = ["ok", "ok", "no_speech", "ok", "ok", "ok"]
    pq.write_table(
        scores_table(paths, ovr, durations, statuses), tmp_path / "dnsmos.parquet"
    )

    es.choose(tmp_path, share=0.5)

    protocol = pq.read_table(tmp_path / "protocol.parquet")
    assert protocol.schema.names == es.PROTOCOL_SCHEMA.names
    # 50 s were scored: the best two clips are 20 s, a third would pass the half
    assert protocol.column("path").to_pylist() == [paths[1], paths[4]]
    assert protocol.column("dnsmos_ovr").to_pylist() == pytest.approx([3.6, 3.4])
    assert sorted(p.name for p in folder.iterdir()) == ["000001.flac", "000004.flac"]
    report = json.loads((tmp_path / "select.json").read_text())
    assert report["shortlist"]["clips"] == 6 and report["scored"]["clips"] == 5
    assert report["without_a_score"] == {"no_speech": 1}
    assert report["kept"]["clips"] == 2 and report["audio_files_deleted"] == 4
    assert report["limit_dnsmos_ovr"] == pytest.approx(3.4)
    assert report["mean_dnsmos_ovr"]["kept"] == pytest.approx(3.5)


def test_select_refuses_the_scores_of_another_shortlist(tmp_path):
    paths, _ = shortlist_table(tmp_path, 3)
    scores = scores_table(paths[::-1], [3.0, 3.1, 3.2], [10.0, 10.0, 10.0])
    pq.write_table(scores, tmp_path / "dnsmos.parquet")
    with pytest.raises(SystemExit):
        es.choose(tmp_path, share=0.5)


def test_the_shards_and_the_revision_are_read_back_from_the_listing(tmp_path):
    name = "bosnia-herzegovina/train-00007-of-00059.parquet"
    listing = {
        "repo": es.REPO,
        "revision": "77910a26",
        "lang": "bs",
        "shards": [{"name": name, "size": 5}],
    }
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    revision, (shard,) = es.language_shards("bs", tmp_path)
    assert revision == "77910a26" and shard.stem == "train-00007-of-00059"

    listing["shards"][0]["name"] = "bosnia-herzegovina/test-00000-of-00001.parquet"
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    with pytest.raises(SystemExit):
        es.language_shards("bs", tmp_path)


def test_what_the_user_asked_for_is_the_default():
    assert es.HOURS == 200.0 and es.KEEP == 0.5
    assert sorted(es.FOLDERS) == sorted(GIB)
    for code in es.FOLDERS:
        assert code in LANGUAGES
    # English is left out, and so are the languages that have a hundred hours -
    # but for Portuguese, which was asked for
    assert "uk" not in es.FOLDERS.values() and not {"en", "fi", "sv"} & set(es.FOLDERS)
    assert es.FOLDERS["pt"] == "portugal"


def test_ukrainian_is_read_from_the_first_release_and_restored():
    # the 24 kHz repository has no Ukraine: its `uk` folder is the United Kingdom
    assert es.FOLDERS["uk"] == "ukraine" and "uk" in es.SIDON
    assert es.repo_of("ukraine/train-00000-of-00539.parquet") == es.FULL_REPO
    assert es.repo_of("ukraine") == "disco-eth/EuroSpeech"
    assert es.repo_of("estonia/train-00000-of-00114.parquet") == es.REPO
    assert es.repo_of("uk/train-00000-of-00100.parquet") == es.REPO
    assert es.is_train_shard("ukraine/train-00000-of-00539.parquet", "uk")
    assert not es.is_train_shard("ukraine/test-00000-of-00007.parquet", "uk")
    assert "enhance" in es.STEPS
    assert (
        es.STEPS.index("select") < es.STEPS.index("enhance") < es.STEPS.index("process")
    )


def test_a_russian_clip_of_the_ukrainian_parliament_is_left_out(tmp_path):
    assert not es.russian(
        "Шановні народні депутати, ми будемо розпочинати нашу роботу."
    )
    assert es.russian("Уважаемые народные депутаты, мы начинаем нашу работу.")
    assert es.russian("Это не моя работа")  # a letter that only Russian has
    assert not es.russian("Дякую. Так.")  # too short to tell: it stays
    shard = es.Shard("ukraine/train-00000-of-00539.parquet", 5)
    rows = [
        es.clip_row(0, shard_row("a", "Прошу провести реєстрацію народних депутатів.")),
        es.clip_row(
            1, shard_row("b", "Прошу провести регистрацию народных депутатов.")
        ),
    ]
    (tmp_path / "fetch").mkdir()
    pq.write_table(
        pa.Table.from_pylist(rows, schema=es.ROW_SCHEMA),
        tmp_path / "fetch" / f"{shard.stem}.parquet",
    )
    es.candidates("uk", tmp_path, [shard])
    table = pq.read_table(tmp_path / "candidates.parquet")
    assert table.column("key").to_pylist() == ["a"]
    assert table.column("lang").to_pylist() == ["uk"]


def test_the_pipeline_of_ukrainian_reads_the_restored_audio(tmp_path):
    class Args:
        lang, no_sidon = "uk", False

    assert es.audio_of(tmp_path, Args)[1::2] == [str(tmp_path / "audio_sidon"), ".flac"]
    Args.no_sidon = True
    assert es.audio_of(tmp_path, Args)[1::2] == [str(tmp_path / "audio"), ".flac"]
    Args.lang, Args.no_sidon = "bs", False
    assert es.audio_of(tmp_path, Args)[1::2] == [str(tmp_path / "audio"), ".flac"]
