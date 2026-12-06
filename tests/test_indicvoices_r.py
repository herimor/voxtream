import io
import json
import wave

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.corpora import indicvoices_r as ivr
from voxtream.utils.text.languages import LANGUAGES

STEM = "train-00000-of-00005"
# GiB of train shards, as in the repository
GIB = {
    "gu": 1.9,
    "kn": 25.2,
    "mr": 28.8,
    "or": 40.9,
    "pa": 42.1,
    "hi": 43.4,
    "ur": 45.1,
    "ml": 47.9,
    "ta": 58.4,
    "ne": 60.9,
    "bn": 66.8,
    "te": 79.7,
    "as": 100.8,
}


def wav_bytes(frames):
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(48000)
        wav.writeframes(b"\0\0\0\0" * frames)
    return data.getvalue()


WAV = wav_bytes(72000)


def shard_row(name, text, audio=WAV, **more):
    row = {
        "text": text,
        "lang": "gu",
        "samples": 447262,
        "verbatim": text,
        "normalized": text,
        "speaker_id": "S4258057600300333",
        "scenario": "Extempore",
        "task_name": "KYP - Traveling",
        "gender": "Male",
        "age_group": "30-45",
        "state": "Gujarat",
        "audio": {"bytes": audio, "path": name},
        "snr": 55.75,
        "c50": 58.5,
        "cer": "tensor(0.0229)",
        "duration": 10.142,
    }
    row.update(more)
    return row


def test_unpack_writes_a_clip_under_its_file_name_and_nothing_else(tmp_path):
    archive = tmp_path / f"{STEM}.parquet"
    rows = [
        shard_row("3377699720543985_chunk_1_enhanced.wav", " મુસાફરી કરવાનું "),
        shard_row("../escape.wav", "a name that is a path"),
        shard_row("sub/dir.wav", "a name with a directory"),
        shard_row("3377699720543985_chunk_2_enhanced.flac", "a name of another kind"),
        shard_row(
            "3377699720543985_chunk_3_enhanced.wav", "other audio", audio=b"fLaC"
        ),
        shard_row("3377699720543985_chunk_4_enhanced.wav", "no audio", audio=None),
        shard_row("3377699720595977_chunk_1_enhanced.wav", ""),
    ]
    pq.write_table(pa.Table.from_pylist(rows), archive)

    target = tmp_path / "audio" / STEM
    out = ivr.unpack(archive, target, "gu")

    assert [row["id"] for row in out] == [
        "3377699720543985_chunk_1_enhanced",
        "3377699720595977_chunk_1_enhanced",
    ]
    first = out[0]
    assert first["text"] == first["source_text"] == "મુસાફરી કરવાનું"
    assert first["speaker"] == "S4258057600300333" and first["gender"] == "Male"
    assert first["scenario"] == "Extempore" and first["state"] == "Gujarat"
    assert first["snr"] == 55.75 and first["c50"] == 58.5
    assert first["cer"] == pytest.approx(0.0229)
    # the length of the file, not the `duration` of the dataset
    assert first["source_duration"] == 1.5
    assert sorted(p.name for p in target.iterdir()) == [
        "3377699720543985_chunk_1_enhanced.wav",
        "3377699720595977_chunk_1_enhanced.wav",
    ]
    assert (target / "3377699720543985_chunk_1_enhanced.wav").read_bytes() == WAV
    assert not (tmp_path / "audio" / "escape.wav").exists()


def test_clip_row_does_not_trust_the_shard():
    row = ivr.clip_row(
        "x",
        {
            "text": None,
            "speaker_id": "../7",
            "gender": 5,
            "state": "West\n  Bengal",
            "snr": float("nan"),
            "c50": "loud",
            "cer": "tensor(nan)",
            "duration": float("inf"),
        },
        "bn",
    )
    assert row["text"] == "" and row["speaker"] == "" and row["gender"] == ""
    assert row["state"] == "West Bengal"
    assert row["snr"] is None and row["c50"] is None and row["cer"] is None
    assert row["source_duration"] is None
    assert ivr.clip_row("x", {"cer": 0.5, "duration": 2.0}, "bn")["cer"] == 0.5
    # without a readable header the duration of the dataset is kept
    assert ivr.clip_row("x", {"duration": 2.0}, "bn")["source_duration"] == 2.0


def test_letters_that_espeak_reads_by_name_are_replaced():
    # the Arabic kaf and yeh in Urdu, the letter wa in Odia
    assert ivr.repair("سكتي", "ur") == "سکتی"
    assert ivr.repair("ଦ୍ୱାରା", "or") == "ଦ୍ଵାରା"
    assert ivr.repair("سكتي", "hi") == "سكتي"
    row = ivr.clip_row("x", {"text": "ଦ୍ୱାରା"}, "or")
    assert row["source_text"] == "ଦ୍ୱାରା" and row["text"] == "ଦ୍ଵାରା"
    assert set(ivr.REPAIRS) <= set(ivr.FOLDERS)


def write_shard(out_dir, stem, clips, lang="gu"):
    """A shard as `fetch_shard` leaves it: its rows and, for `on_disk` ones, a file."""
    rows = []
    folder = out_dir / "audio" / stem
    folder.mkdir(parents=True)
    for clip_id, text, on_disk in clips:
        rows.append(ivr.clip_row(clip_id, shard_row(f"{clip_id}.wav", text), lang))
        if on_disk:
            (folder / f"{clip_id}.wav").write_bytes(WAV)
    marker = out_dir / "fetch" / f"{stem}.parquet"
    marker.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=ivr.ROW_SCHEMA), marker)


def test_protocol_keeps_the_clips_with_a_text_and_a_file(tmp_path):
    shards = [
        ivr.Shard("Gujarati/train-00000-of-00002.parquet", 1),
        ivr.Shard("Gujarati/train-00001-of-00002.parquet", 1),
    ]
    write_shard(
        tmp_path,
        "train-00000-of-00002",
        [("a", "one", True), ("b", "", True), ("c", "three", False)],
    )
    write_shard(
        tmp_path, "train-00001-of-00002", [("d", "four", True), ("a", "x", True)]
    )

    ivr.protocol("gu", tmp_path, shards)

    table = pq.read_table(tmp_path / "protocol.parquet")
    assert table.schema.names == ivr.PROTOCOL_SCHEMA.names
    assert table.column("path").to_pylist() == [
        "train-00000-of-00002/a",
        "train-00001-of-00002/d",
    ]
    assert table.column("text").to_pylist() == ["one", "four"]
    assert set(table.column("lang").to_pylist()) == {"gu"}
    assert set(table.column("split").to_pylist()) == {"train"}
    assert set(table.column("speaker").to_pylist()) == {"S4258057600300333"}
    # the pipeline adds its own `duration`; the dataset's has another name
    assert "duration" not in table.schema.names


def test_protocol_needs_every_shard(tmp_path):
    with pytest.raises(SystemExit):
        ivr.protocol("gu", tmp_path, [ivr.Shard(f"Gujarati/{STEM}.parquet", 1)])


def test_only_the_train_shards_of_the_language_are_taken():
    assert ivr.is_train_shard(f"Gujarati/{STEM}.parquet", "gu")
    assert not ivr.is_train_shard(f"Gujarati/{STEM}.parquet", "hi")
    for name in (
        "Gujarati/test-00000-of-00002.parquet",
        f"Gujarati/../Hindi/{STEM}.parquet",
        f"{STEM}.parquet",
        "README.md",
    ):
        assert not ivr.is_train_shard(name, "gu")


def test_the_shards_and_the_revision_are_read_back_from_the_listing(tmp_path):
    listing = {
        "repo": ivr.REPO,
        "revision": "5f4495c9",
        "lang": "gu",
        "shards": [{"name": f"Gujarati/{STEM}.parquet", "size": 5}],
    }
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    revision, (shard,) = ivr.language_shards("gu", tmp_path)
    assert revision == "5f4495c9"
    assert (shard.stem, shard.size) == (STEM, 5)

    listing["shards"][0]["name"] = "Gujarati/test-00000-of-00002.parquet"
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    with pytest.raises(SystemExit):
        ivr.language_shards("gu", tmp_path)


def test_every_language_has_a_phonemizer_and_an_aligner():
    assert sorted(ivr.FOLDERS) == sorted(GIB)
    for code in ivr.FOLDERS:
        assert LANGUAGES[code].g2p == "espeak"
        assert LANGUAGES[code].aligner in ("seamless", "mms")
    # espeak-ng spells these two out, letter by letter
    assert not {"kok", "sd"} & set(ivr.FOLDERS)
