import io
import json
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.corpora import common_voice as cv


def add(tar, name, data=b"", link=None):
    info = tarfile.TarInfo(name)
    if link is not None:
        info.type = tarfile.SYMTYPE
        info.linkname = link
        tar.addfile(info)
    else:
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))


def record(sentence, **more):
    row = {
        "client_id": "speaker-1",
        "path": "/somewhere/else/common_voice_af_1.mp3",
        "sentence": sentence,
        "up_votes": 2,
        "down_votes": 0,
        "age": "",
        "gender": "female_feminine",
        "accent": "",
        "variant": "",
    }
    row.update(more)
    return json.dumps(row).encode("utf8")


def test_unpack_takes_clips_and_nothing_else(tmp_path):
    archive = tmp_path / "train-00000.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        add(tar, "aaa.flac", b"fLaC-a")
        add(tar, "aaa.metadata.json", record(" Een sin. "))
        add(tar, "../escape.flac", b"x")
        add(tar, "sub/bbb.flac", b"x")
        add(tar, "sub/bbb.metadata.json", record("in a directory"))
        add(tar, "ccc.metadata.json", record("no audio"))
        add(tar, "ddd.flac", b"fLaC-d")
        add(tar, "ddd.metadata.json", b"{not json")
        add(tar, "eee.flac", link="/etc/passwd")
        add(tar, "eee.metadata.json", record("a link"))
        add(tar, "notes.txt", b"x")

    target = tmp_path / "audio" / "af" / "train-00000"
    rows = cv.unpack(archive, target)

    assert [row["id"] for row in rows] == ["aaa"]
    assert rows[0]["text"] == "Een sin." and rows[0]["clip"] == "common_voice_af_1"
    assert rows[0]["client_id"] == "speaker-1" and rows[0]["up_votes"] == 2
    assert sorted(p.name for p in target.iterdir()) == ["aaa.flac", "ddd.flac"]
    assert (target / "aaa.flac").read_bytes() == b"fLaC-a"
    assert not (tmp_path / "audio" / "af" / "escape.flac").exists()


def test_clip_row_does_not_trust_the_metadata():
    row = cv.clip_row("x", {"sentence": None, "up_votes": "many", "age": 7})
    assert row["text"] == "" and row["up_votes"] == 0 and row["age"] == ""
    assert row["clip"] == "" and row["client_id"] == ""


def write_shard(lang_dir, stem, clips):
    """A shard as `fetch_shard` leaves it: its rows and, for `on_disk` clips, a file."""
    rows = []
    folder = lang_dir / "audio" / stem
    folder.mkdir(parents=True)
    for clip_id, text, clip, on_disk in clips:
        rows.append(cv.clip_row(clip_id, json.loads(record(text, path=f"{clip}.mp3"))))
        if on_disk:
            (folder / f"{clip_id}.flac").write_bytes(b"fLaC")
    marker = lang_dir / "fetch" / f"{stem}.parquet"
    marker.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=cv.SHARD_SCHEMA), marker)


def test_protocol_keeps_the_clips_with_a_sentence_and_a_file(tmp_path):
    shards = [
        cv.Shard("yue/train-00000.tar.gz", 1),
        cv.Shard("yue/other-00000.tar.gz", 1),
        cv.Shard("zh-HK/train-00000.tar.gz", 1),
    ]
    write_shard(
        tmp_path,
        "yue/train-00000",
        [("a", "one", "c1", True), ("b", "", "c2", True), ("c", "three", "c3", False)],
    )
    write_shard(tmp_path, "yue/other-00000", [("d", "four", "c4", True)])
    write_shard(
        tmp_path,
        "zh-HK/train-00000",
        [("e", "five", "c5", True), ("f", "again", "c1", True)],
    )

    cv.protocol("yue", tmp_path, shards)

    table = pq.read_table(tmp_path / "protocol.parquet")
    assert table.schema.names == cv.PROTOCOL_SCHEMA.names
    assert table.column("path").to_pylist() == [
        "yue/train-00000/a",
        "yue/other-00000/d",
        "zh-HK/train-00000/e",
    ]
    assert table.column("split").to_pylist() == ["train", "other", "train"]
    assert table.column("locale").to_pylist() == ["yue", "yue", "zh-HK"]
    assert set(table.column("lang").to_pylist()) == {"yue"}
    assert table.column("text").to_pylist() == ["one", "four", "five"]


def test_protocol_needs_every_shard(tmp_path):
    with pytest.raises(SystemExit):
        cv.protocol("af", tmp_path, [cv.Shard("af/train-00000.tar.gz", 1)])


def test_language_shards_are_read_back_from_the_listing(tmp_path):
    listing = {
        "repo": cv.REPO,
        "shards": [{"name": "af/other-00003.tar.gz", "size": 5}],
    }
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    (shard,) = cv.language_shards("af", tmp_path)
    assert (shard.stem, shard.locale, shard.split) == ("af/other-00003", "af", "other")


def test_clean_deletes_only_what_is_verified(tmp_path):
    for name in cv.INTERMEDIATE:
        (tmp_path / name).mkdir()
    (tmp_path / "metadata.parquet").write_bytes(b"kept")

    with pytest.raises(SystemExit):
        cv.clean(tmp_path)
    report = {"ok": True, "reencoding": {"utterances": 0}}
    (tmp_path / "verify.json").write_text(json.dumps(report))
    with pytest.raises(SystemExit):  # nothing was compared with the audio
        cv.clean(tmp_path)
    assert all((tmp_path / name).is_dir() for name in cv.INTERMEDIATE)
    assert cv.state(tmp_path) == "processing"  # there is a `parts` directory

    report["reencoding"]["utterances"] = 100
    (tmp_path / "verify.json").write_text(json.dumps(report))
    assert cv.state(tmp_path) == "audio kept"
    cv.clean(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "metadata.parquet",
        "verify.json",
    ]
    assert cv.state(tmp_path) == "done"


def test_every_language_is_a_language_of_the_plan():
    from voxtream.utils.text.languages import get_language

    for code, locales in cv.LOCALES.items():
        assert get_language(code).code == code
        assert locales and all(
            cv.SHARD_RE.match(f"{x}/train-00000.tar.gz") for x in locales
        )
