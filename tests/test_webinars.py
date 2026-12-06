import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.corpora import webinars

FLAC = b"fLaC-audio"


def shard_row(segment_id, text, audio=FLAC, **more):
    row = {
        "audio": {"bytes": audio, "path": "../../somewhere/else.flac"},
        "text": text,
        "id": segment_id,
        "duration": 24.5,
        "language": "ru",
        "recording_id": "7e10b8ca-9054-45c1-8e4d-45eff7cff7d0",
        "sample_rate": 48000,
        "start_seconds": 28.725,
        "end_seconds": 53.4,
        "source_spans": [{"start_sample": 0, "end_sample": 10}],
        "removed_pause_seconds": 0.175,
    }
    row.update(more)
    return row


def test_unpack_writes_a_segment_under_its_id_and_nothing_else(tmp_path):
    archive = tmp_path / "train-00000-of-00001.parquet"
    rows = [
        shard_row("0fd6f5a2bce35bed", " Всем привет. "),
        shard_row("../escape", "an id that is a path"),
        shard_row("sub/dir", "an id with a directory"),
        shard_row("notflac", "audio of another kind", audio=b"RIFF...."),
        shard_row("noaudio", "no audio", audio=None),
        shard_row("165372a8826c27a2", ""),
    ]
    pq.write_table(pa.Table.from_pylist(rows), archive)

    target = tmp_path / "audio" / "train-00000-of-00001"
    out = webinars.unpack(archive, target)

    assert [row["id"] for row in out] == ["0fd6f5a2bce35bed", "165372a8826c27a2"]
    assert out[0]["text"] == "Всем привет." and out[0]["sample_rate"] == 48000
    assert out[0]["source_duration"] == 24.5 and out[0]["start_seconds"] == 28.725
    assert out[0]["recording_id"] == "7e10b8ca-9054-45c1-8e4d-45eff7cff7d0"
    assert sorted(p.name for p in target.iterdir()) == [
        "0fd6f5a2bce35bed.flac",
        "165372a8826c27a2.flac",
    ]
    assert (target / "0fd6f5a2bce35bed.flac").read_bytes() == FLAC
    assert not (tmp_path / "audio" / "escape.flac").exists()


def test_segment_row_does_not_trust_the_shard():
    row = webinars.segment_row(
        "x", {"text": None, "duration": "long", "sample_rate": -5, "recording_id": 7}
    )
    assert row["text"] == "" and row["recording_id"] == ""
    assert row["source_duration"] is None and row["sample_rate"] is None
    assert (
        webinars.segment_row("x", {"duration": float("nan")})["source_duration"] is None
    )


def write_shard(out_dir, stem, segments):
    """A shard as `fetch_shard` leaves it: its rows and, for `on_disk` ones, a file."""
    rows = []
    folder = out_dir / "audio" / stem
    folder.mkdir(parents=True)
    for segment_id, text, on_disk in segments:
        rows.append(webinars.segment_row(segment_id, shard_row(segment_id, text)))
        if on_disk:
            (folder / f"{segment_id}.flac").write_bytes(FLAC)
    marker = out_dir / "fetch" / f"{stem}.parquet"
    marker.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=webinars.ROW_SCHEMA), marker)


def test_protocol_keeps_the_segments_with_a_transcript_and_a_file(tmp_path):
    shards = [
        webinars.Shard("data/train-00000-of-00002.parquet", 1),
        webinars.Shard("data/train-00001-of-00002.parquet", 1),
    ]
    write_shard(
        tmp_path,
        "train-00000-of-00002",
        [("a", "one", True), ("b", "", True), ("c", "three", False)],
    )
    write_shard(
        tmp_path, "train-00001-of-00002", [("d", "four", True), ("a", "x", True)]
    )

    webinars.protocol(tmp_path, shards)

    table = pq.read_table(tmp_path / "protocol.parquet")
    assert table.schema.names == webinars.PROTOCOL_SCHEMA.names
    assert table.column("path").to_pylist() == [
        "train-00000-of-00002/a",
        "train-00001-of-00002/d",
    ]
    assert table.column("text").to_pylist() == ["one", "four"]
    assert set(table.column("lang").to_pylist()) == {"ru"}
    assert set(table.column("split").to_pylist()) == {"train"}
    # the pipeline adds its own `duration`; the dataset's has another name
    assert "duration" not in table.schema.names


def test_protocol_needs_every_shard(tmp_path):
    with pytest.raises(SystemExit):
        webinars.protocol(
            tmp_path, [webinars.Shard("data/train-00000-of-00001.parquet", 1)]
        )


def test_the_shards_and_the_revision_are_read_back_from_the_listing(tmp_path):
    listing = {
        "repo": webinars.REPO,
        "revision": "9c0dc32f",
        "shards": [{"name": "data/train-00479-of-00965.parquet", "size": 5}],
    }
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    revision, (shard,) = webinars.dataset_shards(tmp_path)
    assert revision == "9c0dc32f"
    assert (shard.stem, shard.size) == ("train-00479-of-00965", 5)
    assert webinars.SHARD_RE.match(shard.name)
    assert not webinars.SHARD_RE.match("filter_scores.parquet")
