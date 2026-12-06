import io
import json
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.corpora import nord_parl_tts as nord

MP3 = b"\xff\xf3-audio"


def record(text, start=10.0, end=13.0, dnsmos=3.2, **more):
    out = {
        "sample_rate": 24000,
        "start": start,
        "end": end,
        "dnsmos": dnsmos,
        "__key__": "ignored",
        "text_normalized": text.lower(),
        "text": text,
    }
    out.update(more)
    return out


def write_tar(path, members):
    with tarfile.open(path, "w") as tar:
        for name, data in members:
            if isinstance(data, dict):
                data = json.dumps(data).encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_unpack_writes_a_clip_under_its_key_and_nothing_else(tmp_path):
    archive = tmp_path / "sv-000000.tar"
    write_tar(
        archive,
        [
            (
                "unknown_i-NJr_267_0.json",
                record(" Herr talman! ", 2.5, 17.75, wer=0.03),
            ),
            ("unknown_i-NJr_267_0.mp3", MP3),
            ("../escape.mp3", MP3),
            ("../escape.json", record("a name that is a path")),
            ("sub/dir.mp3", MP3),
            ("sub/dir.json", record("a name with a directory")),
            ("only_json.json", record("no audio")),
            ("only_audio.mp3", MP3),
            ("broken.json", b"{not json"),
            ("broken.mp3", MP3),
            ("session-160-2020_71.mp3", MP3),
            ("session-160-2020_71.json", record("")),
        ],
    )

    target = tmp_path / "audio" / "sv-000000"
    out = nord.unpack(archive, target)

    assert sorted(row["id"] for row in out) == [
        "session-160-2020_71",
        "unknown_i-NJr_267_0",
    ]
    row = next(r for r in out if r["id"] == "unknown_i-NJr_267_0")
    assert row["text"] == "Herr talman!" and row["wer"] == 0.03
    assert row["dnsmos"] == 3.2 and row["source_duration"] == 15.25
    assert (row["start_seconds"], row["end_seconds"]) == (2.5, 17.75)
    assert sorted(p.name for p in target.iterdir()) == [
        "broken.mp3",
        "only_audio.mp3",
        "session-160-2020_71.mp3",
        "unknown_i-NJr_267_0.mp3",
    ]
    assert not (tmp_path / "audio" / "escape.mp3").exists()


def test_clip_row_does_not_trust_the_json():
    row = nord.clip_row(
        "x", {"text": 5, "start": "0", "end": 3.0, "dnsmos": float("nan"), "wer": True}
    )
    assert row["text"] == "" and row["dnsmos"] is None and row["wer"] is None
    assert row["source_duration"] is None
    # a clip cannot end before it starts, or last an hour
    assert nord.clip_row("x", {"start": 5.0, "end": 3.0})["source_duration"] is None
    assert nord.clip_row("x", {"start": 0.0, "end": 3600.0})["source_duration"] is None
    # Finnish has no `wer`
    assert nord.clip_row("x", record("a"))["wer"] is None


def test_one_criterion_keeps_the_best_hours():
    seconds = np.array([1800.0, 1800.0, 1800.0, 1800.0, 1800.0, np.nan])
    dnsmos = np.array([3.1, 3.5, np.nan, 3.3, 3.2, 3.9])
    mask, report = nord.select(seconds, [dnsmos], [True], hours=1.0)
    # the two best that have a value and a length
    assert mask.tolist() == [False, True, False, True, False, False]
    assert report["kept_hours"] == 1.0 and report["kept_clips"] == 2
    assert report["limits"] == [3.3] and report["clips_without_a_value"] == 2
    # a clip is not cut: 1.4 hours is two clips of half an hour
    assert nord.select(seconds, [dnsmos], [True], hours=1.4)[0].sum() == 2
    assert nord.select(seconds, [dnsmos], [True], hours=100)[0].sum() == 4


def test_two_criteria_keep_what_is_good_on_both():
    #                 a     b     c     d     e     f
    wer = np.array([0.00, 0.00, 0.10, 0.02, 0.02, 0.05])
    dns = np.array([3.50, 3.00, 3.60, 3.40, 3.30, 3.45])
    seconds = np.full(6, 3600.0)
    mask, report = nord.select(seconds, [wer, dns], [False, True], hours=3.0)
    # c has the best DNSMOS and the worst WER, b the best WER and the worst DNSMOS
    assert mask.tolist() == [True, False, False, True, True, False]
    assert report["limits"] == [0.02, pytest.approx(3.3)]
    # every clip that is kept is at least as good as the limits, on both
    assert all(wer[mask] <= 0.02) and all(dns[mask] >= 3.3)
    # the best single hour: no WER and a DNSMOS near the top
    best, _ = nord.select(seconds, [wer, dns], [False, True], hours=1.0)
    assert best.tolist() == [True, False, False, False, False, False]


def test_equal_clips_go_by_the_first_criterion_and_then_by_their_order():
    wer = np.array([0.0, 0.0, 0.0, 0.0])
    dns = np.array([3.2, 3.2, 3.2, 3.2])
    mask, _ = nord.select(np.full(4, 3600.0), [wer, dns], [False, True], hours=2.0)
    assert mask.tolist() == [True, True, False, False]


def prepare(out_dir, lang, clips):
    """`candidates.parquet` and the audio of `clips`: (key, hours, dnsmos, wer)."""
    stem = f"{lang}-000000"
    folder = out_dir / "audio" / stem
    folder.mkdir(parents=True)
    rows = []
    for key, hours, dnsmos, wer in clips:
        (folder / f"{key}.mp3").write_bytes(MP3)
        rows.append(
            {
                "path": f"{stem}/{key}",
                "lang": lang,
                "split": "train",
                "dnsmos": dnsmos,
                "wer": wer,
                "source_duration": hours * 3600,
                "start_seconds": 0.0,
                "end_seconds": hours * 3600,
                "text": f"text of {key}",
            }
        )
    table = pa.Table.from_pylist(rows, schema=nord.PROTOCOL_SCHEMA)
    pq.write_table(table, out_dir / "candidates.parquet")
    return folder


def test_filter_keeps_the_best_finnish_hours_and_deletes_the_other_audio(tmp_path):
    clips = [("a", 1, 3.1, None), ("b", 1, 3.4, None), ("c", 1, 3.3, None)]
    folder = prepare(tmp_path, "fi", clips)

    nord.filter_clips("fi", tmp_path, hours=2.0)

    protocol = pq.read_table(tmp_path / "protocol.parquet")
    assert protocol.schema.names == nord.PROTOCOL_SCHEMA.names
    assert protocol.column("path").to_pylist() == ["fi-000000/b", "fi-000000/c"]
    assert sorted(p.name for p in folder.iterdir()) == ["b.mp3", "c.mp3"]
    report = json.loads((tmp_path / "filter.json").read_text())
    assert report["kept_clips"] == 2 and report["kept_hours"] == 2.0
    assert report["hours"] == 3.0 and report["audio_files_deleted"] == 1
    assert report["criteria"] == [
        {"column": "dnsmos", "better": "higher", "limit": pytest.approx(3.3)}
    ]
    # every clip stays in the candidates, with its values
    assert pq.read_table(tmp_path / "candidates.parquet").num_rows == 3

    # run again after a stop: the same choice, nothing more to delete
    (tmp_path / "filter.json").unlink()
    nord.filter_clips("fi", tmp_path, hours=2.0)
    assert sorted(p.name for p in folder.iterdir()) == ["b.mp3", "c.mp3"]


def test_filter_ranks_swedish_by_wer_and_dnsmos(tmp_path):
    clips = [
        ("a", 1, 3.50, 0.00),
        ("b", 1, 3.00, 0.00),
        ("c", 1, 3.60, 0.10),
        ("d", 1, 3.40, 0.02),
    ]
    folder = prepare(tmp_path, "sv", clips)

    nord.filter_clips("sv", tmp_path, hours=2.0)

    assert sorted(p.name for p in folder.iterdir()) == ["a.mp3", "d.mp3"]
    report = json.loads((tmp_path / "filter.json").read_text())
    assert [c["column"] for c in report["criteria"]] == ["wer", "dnsmos"]
    assert report["criteria"][0]["limit"] == pytest.approx(0.02)
    assert report["criteria"][1]["limit"] == pytest.approx(3.4)


def test_filter_with_no_hours_keeps_everything(tmp_path):
    folder = prepare(tmp_path, "fi", [("a", 1, 3.1, None), ("b", 1, None, None)])
    nord.filter_clips("fi", tmp_path, hours=0)
    assert pq.read_table(tmp_path / "protocol.parquet").num_rows == 2
    assert len(list(folder.iterdir())) == 2


def test_filter_refuses_a_path_that_is_not_a_clip(tmp_path):
    prepare(tmp_path, "fi", [("a", 1, 3.1, None)])
    table = pq.read_table(tmp_path / "candidates.parquet").to_pylist()
    table[0]["path"] = "../../somewhere/else"
    pq.write_table(
        pa.Table.from_pylist(table, schema=nord.PROTOCOL_SCHEMA),
        tmp_path / "candidates.parquet",
    )
    with pytest.raises(SystemExit):
        nord.filter_clips("fi", tmp_path, hours=0.5)


def test_only_the_train_shards_of_the_language_are_taken():
    assert nord.is_train_shard("train/finnish/fi-000000.tar", "fi")
    assert nord.is_train_shard("train/swedish/sv-000084.tar", "sv")
    assert not nord.is_train_shard("train/swedish/sv-000084.tar", "fi")
    for name in (
        "test/finnish/audio.tar.gz",
        "test/finnish/eval.lst",
        "train/finnish/../swedish/sv-000000.tar",
        "README.md",
    ):
        assert not nord.is_train_shard(name, "fi")


def test_the_shards_and_the_revision_are_read_back_from_the_listing(tmp_path):
    listing = {
        "repo": nord.REPO,
        "revision": "f0811faf",
        "lang": "fi",
        "shards": [{"name": "train/finnish/fi-000007.tar", "size": 5}],
    }
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    revision, (shard,) = nord.language_shards("fi", tmp_path)
    assert revision == "f0811faf" and (shard.stem, shard.size) == ("fi-000007", 5)

    listing["shards"][0]["name"] = "test/finnish/audio.tar.gz"
    (tmp_path / "listing.json").write_text(json.dumps(listing))
    with pytest.raises(SystemExit):
        nord.language_shards("fi", tmp_path)


def test_what_the_user_asked_for_is_the_default():
    assert nord.HOURS == {"fi": 500.0, "sv": 2500.0}
    assert nord.CRITERIA["fi"] == [("dnsmos", True)]
    assert nord.CRITERIA["sv"] == [("wer", False), ("dnsmos", True)]
