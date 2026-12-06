import json
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.corpora import emilia_stream as es
from voxtream.utils.dataset.corpora.emilia import Shard

SETTINGS = {"num_codebooks": 2, "frame_rate": 12.5, "sample_rate": 24000, "lufs": -23.0}
CHECK = {
    "utterances": 2,
    "first_codebook_identical": 1.0,
    "all_codebooks_identical": 0.99,
    "speaker_cosine_min": 0.999,
    "text_differs": 0,
    "length_differs": 0,
}


def shards(count):
    return [Shard(f"Emilia/ZH/ZH-B{k:06d}.tar", 1000 + k) for k in range(count)]


def finish(lang_dir, shard, rows=2, frames_per_row=3, check=None):
    """A shard as a job leaves it: its output, checked, without its audio."""
    folder = es.shard_dir(lang_dir, shard)
    folder.mkdir(parents=True)
    stem, frames = shard.stem, rows * frames_per_row
    paths = [f"{stem}/clip{k}" for k in range(rows)]
    number = int(stem[-3:])
    pq.write_table(
        pa.table(
            {
                "path": paths,
                "lang": ["cmn"] * rows,
                "num_frames": pa.array([frames_per_row] * rows, pa.int32()),
                "code_start": pa.array(
                    [k * frames_per_row for k in range(rows)], pa.int64()
                ),
            }
        ),
        folder / "metadata.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "path": paths,
                "text_norm": ["你好"] * rows,
                "word": [["你好"]] * rows,
                "word_start": pa.array([[0]] * rows, pa.list_(pa.int32())),
                "word_end": pa.array([[10]] * rows, pa.list_(pa.int32())),
                "phone_start": pa.array([[0, 5]] * rows, pa.list_(pa.int32())),
                "phone_end": pa.array([[5, 10]] * rows, pa.list_(pa.int32())),
            }
        ),
        folder / "alignment.parquet",
    )
    pq.write_table(
        pa.table({"path": [f"{stem}/lost"], "lang": ["cmn"], "reason": ["no_speech"]}),
        folder / "dropped.parquet",
    )
    pq.write_table(
        pa.table({"path": paths + [f"{stem}/lost"], "lang": ["cmn"] * (rows + 1)}),
        folder / "protocol.parquet",
    )
    np.save(folder / "mimi_codes.npy", np.full((frames, 2), number, np.uint16))
    np.save(folder / "spk_emb.npy", np.full((rows, 4), number, np.float16))
    meta = dict(SETTINGS, utterances=rows, dropped=1, hours=1.5, frames=frames)
    meta.update(shards=1, shards_merged=1)
    (folder / "meta.json").write_text(json.dumps(meta))
    report = {"ok": True, "problems": [], "reencoding": check or CHECK}
    (folder / "verify.json").write_text(json.dumps(report))
    return folder


def test_a_shard_is_finished_when_it_is_checked_and_its_audio_is_gone(tmp_path):
    (shard,) = shards(1)
    folder = finish(tmp_path, shard)
    assert es.finished(folder)
    (folder / "audio").mkdir()
    assert not es.finished(folder)
    (folder / "audio").rmdir()
    (folder / "verify.json").write_text(json.dumps({"ok": False, "reencoding": CHECK}))
    assert not es.finished(folder)
    assert not es.finished(tmp_path / "nothing")


def test_a_shard_is_held_by_one_job_at_a_time(tmp_path):
    (shard,) = shards(1)
    lock = es.claim(tmp_path, shard, "gpu 3")
    assert lock is not None
    assert es.claim(tmp_path, shard) is None
    assert es.holder(tmp_path, shard) == f"pid {os.getpid()}, gpu 3"
    es.release(lock)
    assert es.holder(tmp_path, shard) == ""
    again = es.claim(tmp_path, shard)
    assert again is not None
    es.release(again)


def test_a_claim_ends_with_the_process_that_held_it(tmp_path):
    (shard,) = shards(1)
    code = (
        "import sys, os\n"
        "from pathlib import Path\n"
        "from voxtream.utils.dataset.corpora import emilia_stream as es\n"
        "from voxtream.utils.dataset.corpora.emilia import Shard\n"
        "assert es.claim(Path(sys.argv[1]), Shard(sys.argv[2], 1)) is not None\n"
        "os._exit(0)\n"  # as if killed: nothing is released by hand
    )
    subprocess.run([sys.executable, "-c", code, str(tmp_path), shard.name], check=True)
    lock = es.claim(tmp_path, shard)
    assert lock is not None
    es.release(lock)


def job(**more):
    args = dict(gpu=0, threads=5, procs=1, only=None, max_shards=0)
    args.update(more)
    return Namespace(**args)


def test_a_job_takes_the_shards_nobody_has_and_skips_the_done(tmp_path, monkeypatch):
    todo = shards(4)
    finish(tmp_path, todo[0])
    held = es.claim(tmp_path, todo[2])  # another job is at work on it
    seen = []

    def do_shard(lang, shard, folder, args, lock):
        seen.append(shard.stem)
        finish(tmp_path, shard)

    monkeypatch.setattr(es, "do_shard", do_shard)
    es.work("cmn", tmp_path, todo, job())
    assert seen == ["ZH-B000001", "ZH-B000003"]
    # its claims are let go, the other job's is not touched
    assert es.claim(tmp_path, todo[2]) is None
    es.release(held)
    for shard in (todo[1], todo[3]):
        lock = es.claim(tmp_path, shard)
        assert lock is not None
        es.release(lock)


def test_a_failed_shard_is_passed_over_and_the_job_ends_with_an_error(
    tmp_path, monkeypatch
):
    todo = shards(3)
    seen = []

    def do_shard(lang, shard, folder, args, lock):
        seen.append(shard.stem)
        if shard is todo[0]:
            raise SystemExit("process failed with exit code 1")
        finish(tmp_path, shard)

    monkeypatch.setattr(es, "do_shard", do_shard)
    with pytest.raises(SystemExit):
        es.work("cmn", tmp_path, todo, job())
    # tried once, and the others were done all the same
    assert seen == ["ZH-B000000", "ZH-B000001", "ZH-B000002"]
    assert es.claim(tmp_path, todo[0]) is not None


def test_a_job_stops_when_shard_after_shard_fails(tmp_path, monkeypatch):
    seen = []

    def do_shard(lang, shard, folder, args, lock):
        seen.append(shard.stem)
        raise OSError("no network")

    monkeypatch.setattr(es, "do_shard", do_shard)
    with pytest.raises(SystemExit):
        es.work("cmn", tmp_path, shards(10), job())
    assert len(seen) == es.MAX_FAILURES


def test_a_job_can_be_given_some_shards_or_a_number_of_them(tmp_path, monkeypatch):
    todo = shards(5)
    seen = []

    def do_shard(lang, shard, folder, args, lock):
        seen.append(shard.stem)
        finish(tmp_path, shard)

    monkeypatch.setattr(es, "do_shard", do_shard)
    es.work("cmn", tmp_path, todo, job(only="ZH-B000003,ZH-B000001"))
    assert seen == ["ZH-B000001", "ZH-B000003"]
    es.work("cmn", tmp_path, todo, job(max_shards=1))
    assert seen[2:] == ["ZH-B000000"]
    with pytest.raises(SystemExit):
        es.work("cmn", tmp_path, todo, job(only="ZH-B999999"))


def checked(step, command, keep_open=()):
    """`utterance_check` for a test: the merged output is found in order."""
    out = Path(command[command.index("-o") + 1])
    assert "-a" not in command  # there is no audio any more
    report = {"ok": True, "problems": [], "reencoding": {"utterances": 0}}
    (out / "verify.json").write_text(json.dumps(report))


def test_merge_joins_the_shards_in_their_order(tmp_path, monkeypatch):
    monkeypatch.setattr(es, "run_step", checked)
    todo = shards(3)
    finish(tmp_path, todo[0], rows=2)
    finish(tmp_path, todo[1], rows=3, check=dict(CHECK, all_codebooks_identical=0.9))
    finish(tmp_path, todo[2], rows=1)
    args = Namespace(partial=False, keep_shards=False)
    es.merge("cmn", tmp_path, todo, args)

    meta = pq.read_table(tmp_path / "metadata.parquet").to_pydict()
    assert meta["path"][0] == "ZH-B000000/clip0" and len(meta["path"]) == 6
    # an utterance is found in the codes of the whole by its `code_start`
    assert meta["code_start"] == [0, 3, 6, 9, 12, 15]
    codes = np.load(tmp_path / "mimi_codes.npy")
    assert codes.shape == (18, 2) and codes.dtype == np.uint16
    assert [int(codes[at, 0]) for at in meta["code_start"]] == [0, 0, 1, 1, 1, 2]
    spk = np.load(tmp_path / "spk_emb.npy")
    assert spk.shape == (6, 4) and spk[:, 0].tolist() == [0, 0, 1, 1, 1, 2]
    aligned = pq.read_table(tmp_path / "alignment.parquet")
    assert aligned.column("path").to_pylist() == meta["path"]
    assert aligned.column("phone_end").to_pylist()[5] == [5, 10]
    assert pq.read_table(tmp_path / "dropped.parquet").num_rows == 3
    assert pq.read_table(tmp_path / "protocol.parquet").num_rows == 9

    summary = json.loads((tmp_path / "meta.json").read_text())
    assert summary["utterances"] == 6 and summary["frames"] == 18
    assert summary["hours"] == 4.5 and summary["tars"] == 3
    assert summary["num_codebooks"] == 2 and summary["tars_left_out"] == []
    # the re-encoding checks of the shards stand for the whole, the worst of them
    report = json.loads((tmp_path / "verify.json").read_text())["reencoding"]
    assert report["utterances"] == 6 and report["all_codebooks_identical"] == 0.9
    # the shards are deleted, and the language is done
    assert not (tmp_path / "shards").exists()
    assert es.merged_tars(tmp_path) == 3


def test_merge_waits_for_every_shard_unless_told_otherwise(tmp_path, monkeypatch):
    monkeypatch.setattr(es, "run_step", checked)
    todo = shards(3)
    finish(tmp_path, todo[0])
    finish(tmp_path, todo[2])
    with pytest.raises(SystemExit):
        es.merge("cmn", tmp_path, todo, Namespace(partial=False, keep_shards=False))
    assert not (tmp_path / "mimi_codes.npy").exists()

    es.merge("cmn", tmp_path, todo, Namespace(partial=True, keep_shards=False))
    summary = json.loads((tmp_path / "meta.json").read_text())
    assert summary["tars"] == 2 and summary["tars_left_out"] == ["ZH-B000001"]
    # the shards stay: the one left out can be done and all of them merged again
    assert (tmp_path / "shards").is_dir()
    finish(tmp_path, todo[1])
    es.merge("cmn", tmp_path, todo, Namespace(partial=False, keep_shards=False))
    assert json.loads((tmp_path / "meta.json").read_text())["tars"] == 3
    assert pq.read_table(tmp_path / "metadata.parquet").num_rows == 6


def test_merge_refuses_shards_of_other_settings_or_in_work(tmp_path, monkeypatch):
    monkeypatch.setattr(es, "run_step", checked)
    todo = shards(2)
    finish(tmp_path, todo[0])
    folder = finish(tmp_path, todo[1])
    args = Namespace(partial=False, keep_shards=False)
    lock = es.claim(tmp_path, todo[1])
    with pytest.raises(SystemExit, match="at work"):
        es.merge("cmn", tmp_path, todo, args)
    es.release(lock)
    meta = json.loads((folder / "meta.json").read_text())
    (folder / "meta.json").write_text(json.dumps(dict(meta, lufs=-20.0)))
    with pytest.raises(SystemExit, match="other settings"):
        es.merge("cmn", tmp_path, todo, args)


def test_status_counts_the_shards(tmp_path, capsys):
    todo = shards(5)
    finish(tmp_path, todo[0])
    es.shard_dir(tmp_path, todo[1]).mkdir(parents=True)  # begun, then its job stopped
    lock = es.claim(tmp_path, todo[2], "gpu 1")
    failed = finish(tmp_path, todo[3])
    (failed / "verify.json").write_text(json.dumps({"ok": False, "reencoding": CHECK}))
    report = es.status("cmn", tmp_path, todo)
    es.release(lock)
    assert report["done"] == 1 and report["hours_done"] == 1.5
    assert (report["in_work"], report["begun_and_left"]) == (1, 1)
    assert (report["check_failed"], report["to_do"]) == (1, 1)
    assert "ZH-B000002 (pid" in capsys.readouterr().out
