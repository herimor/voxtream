import io
import json
import wave

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.corpora import vivoice as vv

STEM = "train-00000-of-00354"


def wav_bytes(seconds, rate=24000):
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\0\0" * int(seconds * rate))
    return data.getvalue()


def shard_row(channel, text, seconds=1.5, audio=None, name="audio_10.0_11.5.wav"):
    if audio is None:
        audio = wav_bytes(seconds)
    return {"channel": channel, "text": text, "audio": {"bytes": audio, "path": name}}


def test_unpack_writes_a_clip_under_its_row_and_nothing_else(tmp_path):
    archive = tmp_path / f"{STEM}.parquet"
    rows = [
        shard_row("@VoizFM", " Và mọi chuyện\nthì chưa dừng lại. "),
        shard_row("@cosu", "một cái tên là một đường dẫn", name="../../escape.wav"),
        shard_row("@cosu", "âm thanh khác", audio=b"OggS-not-wav"),
        shard_row("@cosu", "không có âm thanh", audio=None, name=None)
        | {"audio": {"bytes": None, "path": None}},
        shard_row("@duongfg", "", seconds=2.0),
    ]
    pq.write_table(pa.Table.from_pylist(rows), archive)

    target = tmp_path / "audio" / STEM
    out = vv.unpack(archive, target)

    # a clip is named by its place in the shard, whatever the shard calls it
    assert [row["row"] for row in out] == [0, 1, 4]
    assert out[0]["channel"] == "@VoizFM"
    assert out[0]["text"] == "Và mọi chuyện thì chưa dừng lại."
    assert out[0]["source_duration"] == 1.5 and out[2]["source_duration"] == 2.0
    assert sorted(p.name for p in target.iterdir()) == [
        "000000.wav",
        "000001.wav",
        "000004.wav",
    ]
    assert (target / "000000.wav").read_bytes() == wav_bytes(1.5)
    assert not (tmp_path / "escape.wav").exists()


def test_clip_row_does_not_trust_the_shard():
    row = vv.clip_row(3, {"channel": 5, "text": None})
    assert row == {"row": 3, "channel": "", "source_duration": None, "text": ""}
    long = vv.clip_row(0, {"channel": "@" + "x" * 200, "text": "a"}, 2.5)
    assert len(long["channel"]) == 64 and long["source_duration"] == 2.5


def write_shard(out_dir, stem, clips):
    """A shard as `fetch_shard` leaves it: its rows and, for `on_disk` ones, a file."""
    rows = []
    folder = out_dir / "audio" / stem
    folder.mkdir(parents=True)
    for k, (channel, text, on_disk) in enumerate(clips):
        rows.append(vv.clip_row(k, {"channel": channel, "text": text}, 3.0))
        if on_disk:
            (folder / f"{k:06d}.wav").write_bytes(b"RIFF")
    marker = out_dir / "fetch" / f"{stem}.parquet"
    marker.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=vv.ROW_SCHEMA), marker)


def test_protocol_keeps_the_clips_with_a_text_and_a_file(tmp_path):
    shards = [
        vv.Shard("data/train-00000-of-00002.parquet", 1),
        vv.Shard("data/train-00001-of-00002.parquet", 1),
    ]
    write_shard(
        tmp_path,
        "train-00000-of-00002",
        [("@a", "một", True), ("@a", "", True), ("@b", "ba", False)],
    )
    write_shard(tmp_path, "train-00001-of-00002", [("@b", "bốn", True)])

    vv.protocol(tmp_path, shards)

    table = pq.read_table(tmp_path / "protocol.parquet")
    assert table.schema.names == vv.PROTOCOL_SCHEMA.names
    assert table.column("path").to_pylist() == [
        "train-00000-of-00002/000000",
        "train-00001-of-00002/000000",
    ]
    assert table.column("channel").to_pylist() == ["@a", "@b"]
    assert table.column("text").to_pylist() == ["một", "bốn"]
    assert set(table.column("lang").to_pylist()) == {"vi"}
    assert set(table.column("split").to_pylist()) == {"train"}
    # the pipeline adds its own `duration`; the dataset's has another name
    assert "duration" not in table.schema.names


def test_protocol_needs_every_shard(tmp_path):
    with pytest.raises(SystemExit):
        vv.protocol(tmp_path, [vv.Shard(f"data/{STEM}.parquet", 1)])


def test_the_shards_and_the_revision_are_read_back_from_the_listing(tmp_path):
    listing = {
        "repo": vv.REPO,
        "revision": "693e9882",
        "shards": [{"name": f"data/{STEM}.parquet", "size": 5}],
    }
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    revision, (shard,) = vv.dataset_shards(tmp_path)
    assert revision == "693e9882" and shard.stem == STEM
    listing["shards"][0]["name"] = "README.md"
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    with pytest.raises(SystemExit):
        vv.dataset_shards(tmp_path)


def test_the_whole_dataset_goes_through_the_usual_steps():
    assert vv.STEPS == ("fetch", "protocol", "process", "merge", "verify", "clean")
