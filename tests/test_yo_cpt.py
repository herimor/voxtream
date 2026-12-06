"""YO-CPT-ru: the rows of its shards, the best hours and the audio of those alone."""

import json
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.test_eurospeech import Store, parquet_bytes
from voxtream.utils.dataset.corpora import eurospeech as es, yo_cpt as yo


def shard_row(
    utt, text="Прив+ет, м+ир!", seconds=10.0, mos=4.0, audio=b"RIFF-wav", **more
):
    return {
        "utt_id": utt,
        "text": "привет мир",
        "text_denorm": text,
        "text_alignment": "[pause0.2](0.00,0.16)",
        "duration": seconds,
        "local_spk_id": f"{utt.split('_')[0]}__spk0",
        "global_spk_id": None,
        "lang": "ru",
        "spk_desc": "{}",
        "mos_score": mos,
        "audio": {"bytes": audio, "path": f"audio/{utt}.wav"},
        **more,
    }  # fmt: skip


def test_a_clip_is_read_without_its_stress_marks_and_keeps_them():
    row = yo.clip_row(3, shard_row("abc_0_1", " +Если  так+ое молок+о,\n 2+2 и C++. "))
    assert row["text"] == "Если такое молоко, 2+2 и C++."
    assert row["text_stress"] == "+Если так+ое молок+о, 2+2 и C++."
    assert row["row"] == 3 and row["utt_id"] == "abc_0_1" and row["clip_lang"] == "ru"
    assert row["mos_score"] == 4.0 and row["source_duration"] == 10.0
    # the speaker of the recording, where the dataset knows no other
    assert row["speaker"] == "abc__spk0"
    known = yo.clip_row(0, shard_row("abc_0_1", global_spk_id="spk_000123"))
    assert known["speaker"] == "spk_000123"
    # downloaded data: what is not what it should be is empty
    odd = yo.clip_row(0, {"utt_id": 5, "text_denorm": None, "mos_score": "high"})
    assert odd["text"] == "" and odd["mos_score"] is None and odd["speaker"] == ""


def indexed(out_dir, stem, rows):
    table = pa.Table.from_pylist(
        [yo.clip_row(k, row) for k, row in enumerate(rows)], schema=yo.ROW_SCHEMA
    )
    (out_dir / "fetch").mkdir(exist_ok=True)
    pq.write_table(table, out_dir / "fetch" / f"{stem}.parquet")


def test_the_best_hours_are_the_clips_that_score_high_and_are_long(tmp_path):
    shard = yo.Shard("data/ru000-000.parquet", 5)
    assert shard.stem == "ru000-000" and yo.SHARD_RE.match(shard.name)
    rows = [
        shard_row("a_0_0", seconds=1800.0, mos=4.5),  # the best of both
        shard_row("a_0_1", seconds=1800.0, mos=3.0),  # long, but it scores low
        shard_row("a_0_2", seconds=60.0, mos=4.6),  # scores best, but it is short
        shard_row("a_0_3", seconds=1800.0, mos=4.4),
        shard_row("a_0_4", text="", seconds=1800.0, mos=4.9),
        shard_row("a_0_5", seconds=1800.0, mos=4.9, lang="uk"),
        shard_row("a_0_6", seconds=2000.0, mos=4.9),  # too long to be a candidate
    ]
    indexed(tmp_path, shard.stem, rows)
    with pytest.raises(SystemExit, match="index"):
        yo.candidates(tmp_path, [yo.Shard("data/ru000-001.parquet", 5)], 1900.0)

    yo.candidates(tmp_path, [shard], max_seconds=1900.0)
    table = pq.read_table(tmp_path / "candidates.parquet")
    assert table.column("path").to_pylist() == [
        f"ru000-000/{k:06d}" for k in (0, 1, 2, 3)
    ]
    assert set(table.column("lang").to_pylist()) == {"ru"}

    yo.filter_clips(tmp_path, hours=1.0)
    kept = pq.read_table(tmp_path / "protocol.parquet")
    assert kept.column("path").to_pylist() == ["ru000-000/000000", "ru000-000/000003"]
    assert kept.column("text").to_pylist() == ["Привет, мир!"] * 2
    assert kept.column("text_stress").to_pylist() == ["Прив+ет, м+ир!"] * 2
    report = json.loads((tmp_path / "filter.json").read_text())
    assert report["by"] == ["mos_score", "source_duration"]
    assert report["kept_clips"] == 2 and report["limits"][1] == 1800.0
    assert report["limits"][0] == pytest.approx(4.4)
    assert report["mean_mos_score"]["kept"] > report["mean_mos_score"]["candidates"]


def test_only_the_row_groups_with_chosen_clips_are_fetched(tmp_path, monkeypatch):
    noise = [b"RIFF" + os.urandom(1_000_000) for _ in range(6)]
    rows = [shard_row(f"v_0_{k}", audio=audio) for k, audio in enumerate(noise)]
    rows[5]["audio"]["bytes"] = b"OggS" + noise[5][4:]  # not the audio of the dataset
    store = Store(parquet_bytes(rows, row_group_size=2))
    monkeypatch.setattr(yo, "session", lambda: store)
    name = "data/ru000-000.parquet"

    # the index reads no audio
    records = es.remote_records(
        es.RemoteFile(name, "rev", store, repo=yo.REPO), yo.META_COLUMNS
    )
    assert [record["utt_id"] for record in records] == [f"v_0_{k}" for k in range(6)]
    assert store.sent < len(store.data) / 10

    store.sent = 0
    done = yo.unpack_shard((name, "rev", str(tmp_path), [3, 5]))

    assert done[:2] == (name, 1)
    assert json.loads((tmp_path / "unpack" / "ru000-000.json").read_text()) == [3]
    folder = tmp_path / "audio" / "ru000-000"
    assert [path.name for path in folder.iterdir()] == ["000003.wav"]
    assert (folder / "000003.wav").read_bytes() == noise[3]
    # two of the three row groups, and not the one without a chosen clip
    assert len(store.data) / 2 < store.sent < len(store.data) * 0.8


def test_five_hundred_hours_is_the_default():
    assert yo.HOURS == 500.0 and yo.LANG == "ru" and yo.AUDIO_SUFFIX == ".wav"
    assert yo.PATH_RE.match("ru012-003/000417") and not yo.PATH_RE.match("../x/000001")


def test_the_stress_of_the_dataset_is_a_step_before_the_audio_is_deleted(tmp_path):
    steps = yo.STEPS
    assert steps.index("verify") < steps.index("stress") < steps.index("clean")
    assert not yo.stressed(tmp_path)
    (tmp_path / "stress.json").write_text(json.dumps({"tool": "dataset"}))
    assert not yo.stressed(tmp_path)
    (tmp_path / "stress.json").write_text(
        json.dumps({"tool": "dataset", "placed": [{"mark": "ˊ"}]})
    )
    assert yo.stressed(tmp_path)
