import io
import json
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.corpora import emilia


def add(tar, name, data=b"", link=None):
    info = tarfile.TarInfo(name)
    if link is not None:
        info.type = tarfile.SYMTYPE
        info.linkname = link
        tar.addfile(info)
    else:
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))


def record(text, **more):
    row = {
        "id": "KO_B00000_S00000_W000000",
        "wav": "KO_B00000/KO_B00000_S00000/mp3/KO_B00000_S00000_W000000.mp3",
        "text": text,
        "duration": 4.482,
        "speaker": "KO_B00000_S00000",
        "language": "ko",
        "dnsmos": 3.115,
    }
    row.update(more)
    return json.dumps(row).encode("utf8")


def test_unpack_takes_clips_and_nothing_else(tmp_path):
    archive = tmp_path / "KO-B000000.tar"
    with tarfile.open(archive, "w") as tar:
        add(tar, "aaa.json", record(" 첫 문장. "))
        add(tar, "aaa.mp3", b"mp3-a")
        add(tar, "../escape.mp3", b"x")
        add(tar, "sub/bbb.mp3", b"x")
        add(tar, "sub/bbb.json", record("in a directory"))
        add(tar, "ccc.json", record("no audio"))
        add(tar, "ddd.mp3", b"mp3-d")
        add(tar, "ddd.json", b"{not json")
        add(tar, "eee.mp3", link="/etc/passwd")
        add(tar, "eee.json", record("a link"))
        add(tar, "notes.txt", b"x")

    target = tmp_path / "audio" / "KO-B000000"
    rows = emilia.unpack(archive, target)

    assert [row["id"] for row in rows] == ["aaa"]
    assert rows[0]["text"] == "첫 문장." and rows[0]["speaker"] == "KO_B00000_S00000"
    assert rows[0]["dnsmos"] == 3.115 and rows[0]["source_duration"] == 4.482
    assert sorted(p.name for p in target.iterdir()) == ["aaa.mp3", "ddd.mp3"]
    assert (target / "aaa.mp3").read_bytes() == b"mp3-a"
    assert not (tmp_path / "audio" / "escape.mp3").exists()


def test_clip_row_does_not_trust_the_metadata():
    row = emilia.clip_row(
        "x", {"text": None, "dnsmos": "high", "duration": float("nan"), "speaker": 7}
    )
    assert row["text"] == "" and row["speaker"] == ""
    assert row["dnsmos"] is None and row["source_duration"] is None
    assert emilia.clip_row("x", {"dnsmos": True, "duration": 3})["dnsmos"] is None
    assert emilia.clip_row("x", {"duration": 3})["source_duration"] == 3.0


def write_shard(lang_dir, stem, clips):
    """A shard as `fetch_shard` leaves it: its rows and, for `on_disk` clips, a file."""
    rows = []
    folder = lang_dir / "audio" / stem
    folder.mkdir(parents=True)
    for clip_id, text, on_disk in clips:
        rows.append(emilia.clip_row(clip_id, json.loads(record(text))))
        if on_disk:
            (folder / f"{clip_id}.mp3").write_bytes(b"mp3")
    marker = lang_dir / "fetch" / f"{stem}.parquet"
    marker.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=emilia.SHARD_SCHEMA), marker)


def test_protocol_keeps_the_clips_with_a_transcript_and_a_file(tmp_path):
    shards = [
        emilia.Shard("Emilia/KO/KO-B000000.tar", 1),
        emilia.Shard("Emilia/KO/KO-B000001.tar", 1),
    ]
    write_shard(
        tmp_path,
        "KO-B000000",
        [("a", "one", True), ("b", "", True), ("c", "three", False)],
    )
    write_shard(tmp_path, "KO-B000001", [("d", "four", True), ("a", "again", True)])

    emilia.protocol("ko", tmp_path, shards)

    table = pq.read_table(tmp_path / "protocol.parquet")
    assert table.schema.names == emilia.PROTOCOL_SCHEMA.names
    assert table.column("path").to_pylist() == ["KO-B000000/a", "KO-B000001/d"]
    assert table.column("text").to_pylist() == ["one", "four"]
    assert set(table.column("lang").to_pylist()) == {"ko"}
    assert set(table.column("split").to_pylist()) == {"train"}
    assert table.column("speaker").to_pylist() == ["KO_B00000_S00000"] * 2
    # the pipeline adds its own `duration`; Emilia's has another name
    assert "duration" not in table.schema.names


def test_protocol_needs_every_shard(tmp_path):
    with pytest.raises(SystemExit):
        emilia.protocol("ko", tmp_path, [emilia.Shard("Emilia/KO/KO-B000000.tar", 1)])


def test_language_shards_are_read_back_from_the_listing(tmp_path):
    listing = {
        "repo": emilia.REPO,
        "shards": [{"name": "Emilia/KO/KO-B000039.tar", "size": 5}],
    }
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    (shard,) = emilia.language_shards("ko", tmp_path)
    assert (shard.stem, shard.size) == ("KO-B000039", 5)
    assert emilia.SHARD_RE.match(shard.name)
    assert not emilia.SHARD_RE.match("Emilia-YODAS/KO/KO-B000039.tar")


def test_every_language_is_a_language_of_the_plan():
    from voxtream.utils.text.languages import get_language

    for code, folder in emilia.FOLDERS.items():
        assert get_language(code).code == code
        assert emilia.SHARD_RE.match(f"Emilia/{folder}/{folder}-B000000.tar")
