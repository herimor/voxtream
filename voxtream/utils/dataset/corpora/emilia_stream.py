"""
A language of Emilia that is too large to hold as audio, one shard at a time:

    python -m voxtream.utils.dataset.corpora.emilia_stream cmn -o /data/emilia \
        --aligner-root /path/to/forced-aligners-bench --gpu 0

is one job on one GPU. It takes a shard of `Emilia/ZH` nobody has taken, downloads it,
unpacks it, runs the pipeline, the merge and the check on it, deletes the shard and its
audio, and takes the next one, until none is left. Any number of jobs can run on the
same output at once, one per GPU: they share the work through `claims/`, a file per
shard that the job holds locked while it works on it. A job that is stopped lets its
shard go; the next job that looks (or the same command run again) continues it where
it stopped. So jobs can be started and stopped at any time.

What a shard leaves is the output of `emilia.py` for that shard alone, in
`{root}/{lang}/shards/{shard}`:

    protocol.parquet  metadata.parquet  alignment.parquet  spk_emb.npy  mimi_codes.npy
    dropped.parquet  meta.json  summary.json  verify.json

When the shards are done,

    python -m voxtream.utils.dataset.corpora.emilia_stream cmn -o /data/emilia --merge

joins them into the usual dataset in `{root}/{lang}` (the same files, the shards in
order), checks it and deletes `shards/`. `--partial` joins the shards that are done and
leaves the others out (and keeps `shards/`, so the rest can be done and merged
later); `--keep-shards` keeps `shards/`. `--status` says where the work is.

The audio of a shard is deleted only after its check has passed, as in `emilia.py`; a
shard whose check fails keeps its audio and is reported. A job gives up after three
shards in a row have failed. At any time a job needs room for one shard and its audio,
about twice the size of the shard (the largest of `Emilia/ZH` is 5.2 GiB).

Emilia gives a DNSMOS score for every clip; it is kept in the protocol as `dnsmos` and
nothing is left out by it.
"""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voxtream.utils.dataset.corpora import emilia
from voxtream.utils.dataset.corpora.cml_tts import missing_modules
from voxtream.utils.dataset.corpora.common_voice import (
    GIB,
    clean,
    log,
    pipeline_command,
    verified,
)
from voxtream.utils.dataset.corpora.emilia import AUDIO_SUFFIX, FOLDERS, PART, Shard
from voxtream.utils.dataset.pipeline.alignment_store import write_table

# shards in a row that may fail before a job stops: more is the network, the disk or
# the GPU, not the shards
MAX_FAILURES = 3
# what `meta.json` says about one output and not about the settings of the run
COUNTS = ("utterances", "dropped", "hours", "frames", "shards", "shards_merged")
__all__ = ["missing_modules"]


class Stop(Exception):
    """The job was told to stop."""


def shard_dir(lang_dir: Path, shard: Shard) -> Path:
    return lang_dir / "shards" / shard.stem


def finished(folder: Path) -> bool:
    """True if the shard of `folder` is processed, checked and cleaned."""
    return (
        verified(folder)
        and not (folder / "audio").exists()
        and not (folder / "raw").exists()
    )


def shards_of(lang: str, lang_dir: Path) -> List[Shard]:
    """`emilia.language_shards`, by one job at a time: they all start together."""
    lang_dir.mkdir(parents=True, exist_ok=True)
    with open(lang_dir / "listing.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return emilia.language_shards(lang, lang_dir)


# ---------------------------------------------------------------------------
# claims
# ---------------------------------------------------------------------------


def claim(lang_dir: Path, shard: Shard, note: str = "") -> Optional[int]:
    """
    Take a shard: its claim file, locked. None if another job has it.

    The lock belongs to the processes that hold the file open, so it is gone when they
    are, however they went; nothing has to be cleaned up after a job that was killed.
    """
    path = lang_dir / "claims" / f"{shard.stem}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()} {note}\n".encode())
    return fd


def release(fd: int) -> None:
    os.ftruncate(fd, 0)
    os.close(fd)


def holder(lang_dir: Path, shard: Shard) -> str:
    """Who works on a shard, as its claim file says, or "" if nobody does."""
    try:
        words = (lang_dir / "claims" / f"{shard.stem}.lock").read_text().split(None, 1)
        os.kill(int(words[0]), 0)
    except (OSError, ValueError, IndexError):
        return ""
    return f"pid {words[0]}" + (f", {words[1].strip()}" if len(words) > 1 else "")


# ---------------------------------------------------------------------------
# one shard
# ---------------------------------------------------------------------------


def run_step(step: str, command: List[str], keep_open: Tuple[int, ...] = ()) -> None:
    """
    Run a stage with one thread per process, and take it down with the job.

    The stage is a process group of its own, which is killed when the job is stopped,
    and it holds the claim of the shard (`keep_open`) for as long as it lives.
    """
    env = dict(os.environ)
    for name in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "NUMBA", "VECLIB"):
        env[f"{name}_NUM_THREADS"] = "1"
    log(f"{step}: " + " ".join(command))
    child = subprocess.Popen(
        command, env=env, start_new_session=True, pass_fds=keep_open
    )
    try:
        code = child.wait()
    except BaseException:
        for sig, seconds in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
            try:
                os.killpg(child.pid, sig)
                child.wait(seconds)
                break
            except (ProcessLookupError, subprocess.TimeoutExpired):
                continue
        raise
    if code != 0:
        raise SystemExit(f"{step} failed with exit code {code}")


def do_shard(lang: str, shard: Shard, folder: Path, args, lock: int) -> None:
    """Everything for one shard, each step skipped if its result is there."""
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "fetch" / f"{shard.stem}.parquet"
    merged = (folder / "meta.json").exists()
    audio = ["-a", str(folder / "audio"), "--audio-suffix", AUDIO_SUFFIX]
    if not merged:
        if not marker.exists():
            need = 2.2 * shard.size + 20 * GIB
            free = shutil.disk_usage(folder).free
            if free < need:
                raise Stop(
                    f"{shard.stem} needs about {need / GIB:.0f} GiB and {folder} has "
                    f"{free / GIB:.0f} GiB free"
                )
            t0 = time.perf_counter()
            _, clips = emilia.fetch_shard((shard.name, str(folder)))
            seconds = time.perf_counter() - t0
            log(
                f"fetch: {clips:,} clips, {shard.size / GIB:.2f} GiB in "
                f"{seconds / 60:.1f} min"
            )
        if not (folder / "protocol.parquet").exists():
            emilia.protocol(lang, folder, [shard])
        workers = max(1, args.threads // args.procs - 1)
        run_step(
            "process",
            pipeline_command(folder)
            + audio
            + ["--aligner-root", args.aligner_root, "--gpus", str(args.gpu)]
            + ["--procs-per-gpu", str(args.procs), "-nw", str(workers)]
            + ["--threads", "1"],
            (lock,),
        )
        run_step("merge", pipeline_command(folder) + ["--merge"], (lock,))
    if not verified(folder):
        run_step(
            "verify",
            [sys.executable, "-m", "voxtream.utils.dataset.pipeline.utterance_check"]
            + ["-m", str(folder / "protocol.parquet"), "-o", str(folder)]
            + audio
            + ["--gpu", str(args.gpu), "-n", str(args.verify_samples)],
            (lock,),
        )
    clean(folder)


def hours_of(folder: Path) -> float:
    with open(folder / "meta.json") as f:
        return float(json.load(f)["hours"])


def work(lang: str, lang_dir: Path, shards: List[Shard], args) -> None:
    """Shards, one after another, until none is left to take."""
    only = set(args.only.split(",")) if args.only else None
    if only is not None:
        unknown = sorted(only - {s.stem for s in shards})
        if unknown:
            raise SystemExit(f"no such shards: {', '.join(unknown)}")
        shards = [s for s in shards if s.stem in only]
    failed: Dict[str, str] = {}
    done = in_a_row = 0
    hours, t0 = 0.0, time.perf_counter()
    stopped = ""
    took = True
    while took and not stopped:
        took = False
        for shard in shards:
            folder = shard_dir(lang_dir, shard)
            if shard.stem in failed or finished(folder):
                continue
            if args.max_shards and done + len(failed) >= args.max_shards:
                stopped = f"--max-shards {args.max_shards}"
                break
            lock = claim(lang_dir, shard, f"gpu {args.gpu}")
            if lock is None:
                continue
            took = True
            try:
                if finished(folder):  # by the job that held it a moment ago
                    continue
                log(f"=== {shard.stem}, {shard.size / GIB:.2f} GiB ===")
                t1 = time.perf_counter()
                do_shard(lang, shard, folder, args, lock)
                done += 1
                in_a_row = 0
                hours += hours_of(folder)
                elapsed = time.perf_counter() - t0
                log(
                    f"{shard.stem}: {hours_of(folder):.1f} h of audio in "
                    f"{(time.perf_counter() - t1) / 60:.1f} min; this job: {done} "
                    f"shards, {hours:.1f} h, {hours * 3600 / elapsed:.0f}xRT"
                )
            except Stop as exc:
                stopped = str(exc)
                break
            except (Exception, SystemExit) as exc:
                failed[shard.stem] = f"{type(exc).__name__}: {exc}"
                in_a_row += 1
                log(f"{shard.stem} FAILED: {failed[shard.stem]}")
                if in_a_row >= MAX_FAILURES:
                    stopped = f"{MAX_FAILURES} shards in a row failed"
                    break
            finally:
                release(lock)
    left = sum(not finished(shard_dir(lang_dir, s)) for s in shards)
    log(
        f"{lang}: this job did {done} shards, {hours:.1f} h; {left} of {len(shards)} "
        "are not done" + (f"; stopped: {stopped}" if stopped else "")
    )
    for stem, why in failed.items():
        log(f"  failed: {stem}: {why}")
    if failed or (stopped and not stopped.startswith("--max-shards")):
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def status(lang: str, lang_dir: Path, shards: List[Shard]) -> Dict[str, Any]:
    done, busy, begun, bad = [], [], [], []
    hours = 0.0
    for shard in shards:
        folder = shard_dir(lang_dir, shard)
        who = holder(lang_dir, shard)
        if finished(folder):
            done.append(shard)
            hours += hours_of(folder)
        elif who:
            busy.append((shard, who))
        elif (folder / "verify.json").exists():
            bad.append(shard)
        elif folder.exists():
            begun.append(shard)
    size = sum(s.size for s in shards)
    size_done = sum(s.size for s in done)
    report = {
        "shards": len(shards),
        "done": len(done),
        "in_work": len(busy),
        "begun_and_left": len(begun),
        "check_failed": len(bad),
        "to_do": len(shards) - len(done) - len(busy) - len(begun) - len(bad),
        "gib": round(size / GIB, 1),
        "gib_done": round(size_done / GIB, 1),
        "hours_done": round(hours, 1),
        "merged": (lang_dir / "meta.json").exists(),
    }
    print(
        f"{lang}: {len(done)} of {len(shards)} shards done, "
        f"{size_done / GIB:.1f} of {size / GIB:.1f} GiB, {hours:,.1f} h of audio kept"
    )
    if done and len(done) < len(shards):
        print(f"  at this rate about {hours * size / size_done:,.0f} h in all")
    for shard, who in busy:
        print(f"  in work: {shard.stem} ({who})")
    for shard in begun:
        print(f"  begun and left, the next job continues it: {shard.stem}")
    for shard in bad:
        print(f"  check failed, audio kept: {shard_dir(lang_dir, shard)}")
    print(f"  not begun: {report['to_do']}" + ("; merged" if report["merged"] else ""))
    return report


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------


def merged_tars(lang_dir: Path) -> int:
    """How many shards the merged dataset of `lang_dir` holds; 0 if there is none."""
    if not (verified(lang_dir) and (lang_dir / "mimi_codes.npy").exists()):
        return 0
    with open(lang_dir / "meta.json") as f:
        return int(json.load(f).get("tars", 0))


def settings_of(meta: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in meta.items() if k not in COUNTS}


def reencoding_of(reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The re-encoding checks of the shards as one: sums, and the worst of the rates."""
    out: Dict[str, Any] = {"utterances": sum(r["utterances"] for r in reports)}
    for name in ("first_codebook_identical", "all_codebooks_identical"):
        out[name] = min(r[name] for r in reports)
    out["speaker_cosine_min"] = min(r["speaker_cosine_min"] for r in reports)
    for name in ("text_differs", "length_differs"):
        out[name] = sum(r[name] for r in reports)
    out["checked"] = "shard by shard, before the audio of a shard was deleted"
    return out


def merge(lang: str, lang_dir: Path, shards: List[Shard], args) -> None:
    """The shards that are done as one dataset, in the order of the shards."""
    done = [s for s in shards if finished(shard_dir(lang_dir, s))]
    if done and merged_tars(lang_dir) == len(done):
        log(f"{lang}: the {len(done)} shards that are done are merged, see {lang_dir}")
        return
    if len(done) < len(shards) and not args.partial:
        raise SystemExit(
            f"{len(shards) - len(done)} of {len(shards)} shards are not done; finish "
            "them, or pass --partial to leave them out"
        )
    if not done:
        raise SystemExit("no shard is done")
    busy = [s.stem for s in shards if holder(lang_dir, s)]
    if busy:
        raise SystemExit(f"jobs are still at work on {', '.join(busy[:8])}")

    metas, checks = [], []
    for shard in done:
        folder = shard_dir(lang_dir, shard)
        with open(folder / "meta.json") as f:
            metas.append(json.load(f))
        with open(folder / "verify.json") as f:
            checks.append(json.load(f)["reencoding"])
        if settings_of(metas[-1]) != settings_of(metas[0]):
            raise SystemExit(
                f"{shard.stem} was processed with other settings than {done[0].stem}"
            )
    rows = sum(m["utterances"] for m in metas)
    frames = sum(m["frames"] for m in metas)
    codebooks = metas[0]["num_codebooks"]
    need = 2 * frames * codebooks + 20 * GIB
    free = shutil.disk_usage(lang_dir).free
    if free < need:
        raise SystemExit(
            f"the merge needs about {need / GIB:.0f} GiB and {lang_dir} has "
            f"{free / GIB:.0f} GiB free"
        )
    log(f"merge: {len(done)} shards, {rows:,} utterances, {frames:,} frames")

    codes = np.lib.format.open_memmap(
        lang_dir / "mimi_codes.npy",
        mode="w+",
        dtype=np.uint16,
        shape=(frames, codebooks),
    )
    first = np.load(shard_dir(lang_dir, done[0]) / "spk_emb.npy", mmap_mode="r")
    spk = np.lib.format.open_memmap(
        lang_dir / "spk_emb.npy",
        mode="w+",
        dtype=first.dtype,
        shape=(rows, first.shape[1]),
    )
    tables, dropped, protocols = [], [], []
    alignment: Optional[pq.ParquetWriter] = None
    alignment_tmp = lang_dir / "alignment.parquet.tmp"
    row = frame = 0
    for n, (shard, meta) in enumerate(zip(done, metas), 1):
        folder = shard_dir(lang_dir, shard)
        table = pq.read_table(folder / "metadata.parquet")
        part = np.load(folder / "mimi_codes.npy", mmap_mode="r")
        embeddings = np.load(folder / "spk_emb.npy", mmap_mode="r")
        if (table.num_rows, len(part), len(embeddings)) != (
            meta["utterances"],
            meta["frames"],
            meta["utterances"],
        ):
            raise SystemExit(f"{shard.stem}: the files do not hold what meta.json says")
        codes[frame : frame + len(part)] = part
        spk[row : row + len(embeddings)] = embeddings
        start = pa.array(table.column("code_start").to_numpy() + frame, pa.int64())
        at = table.schema.get_field_index("code_start")
        tables.append(table.set_column(at, "code_start", start))
        aligned = pq.read_table(folder / "alignment.parquet")
        if alignment is None:
            delta = ("word_start", "word_end", "phone_start", "phone_end")
            alignment = pq.ParquetWriter(
                alignment_tmp,
                aligned.schema,
                compression="zstd",
                compression_level=9,
                use_dictionary=[c for c in aligned.schema.names if c not in delta],
                column_encoding={
                    f"{c}.list.element": "DELTA_BINARY_PACKED" for c in delta
                },
            )
        alignment.write_table(aligned.cast(alignment.schema))
        dropped.append(pq.read_table(folder / "dropped.parquet"))
        protocols.append(pq.read_table(folder / "protocol.parquet"))
        row += table.num_rows
        frame += len(part)
        if n % 50 == 0 or n == len(done):
            log(f"  [{n}/{len(done)}] {row:,} utterances, {frame:,} frames")
    assert alignment is not None and (row, frame) == (rows, frames)
    alignment.close()
    alignment_tmp.replace(lang_dir / "alignment.parquet")
    codes.flush()
    spk.flush()
    del codes, spk

    write_table(
        pa.concat_tables(tables, promote_options="default"),
        lang_dir / "metadata.parquet",
    )
    write_table(
        pa.concat_tables(dropped, promote_options="default"),
        lang_dir / "dropped.parquet",
    )
    pq.write_table(
        pa.concat_tables(protocols), lang_dir / "protocol.parquet", compression="zstd"
    )
    summary = dict(settings_of(metas[0]))
    summary.update(
        utterances=rows,
        dropped=sum(m["dropped"] for m in metas),
        hours=round(sum(m["hours"] for m in metas), 2),
        frames=frames,
        shards=sum(m["shards"] for m in metas),
        shards_merged=sum(m["shards_merged"] for m in metas),
        tars=len(done),
        tars_left_out=[s.stem for s in shards if s not in done],
    )
    with open(lang_dir / "meta.json", "w") as f:
        json.dump(summary, f, indent=2)

    # the check without the audio: the accounting and the structure of the whole
    run_step(
        "verify",
        [sys.executable, "-m", "voxtream.utils.dataset.pipeline.utterance_check"]
        + ["-m", str(lang_dir / "protocol.parquet"), "-o", str(lang_dir)],
    )
    with open(lang_dir / "verify.json") as f:
        report = json.load(f)
    report["reencoding"] = reencoding_of(checks)
    with open(lang_dir / "verify.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    if not verified(lang_dir):
        raise SystemExit("the merged dataset did not pass the check; shards/ stays")
    if not args.keep_shards and len(done) == len(shards):
        log(f"merge: deleting {lang_dir / 'shards'}")
        shutil.rmtree(lang_dir / "shards")
        shutil.rmtree(lang_dir / "claims", ignore_errors=True)
        (lang_dir / "listing.lock").unlink(missing_ok=True)
    log(f"{lang}: {rows:,} utterances, {summary['hours']:,.1f} h in {lang_dir}")


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("lang", help="language code: " + ", ".join(FOLDERS))
    p.add_argument("-o", "--root", required=True, help="output: `{root}/{lang}`")
    p.add_argument("--aligner-root", help="checkout that holds aligners/seamless")
    p.add_argument("--gpu", type=int, default=0, help="the one GPU the job uses")
    p.add_argument("--threads", type=int, default=5, help="CPU threads of the job")
    p.add_argument("--procs", type=int, default=1, help="pipeline processes on the GPU")
    p.add_argument("--verify-samples", type=int, default=20, help="per shard")
    p.add_argument("--max-shards", type=int, default=0, help="stop after so many")
    p.add_argument("--only", help="comma-separated shards, as ZH-B000000")
    p.add_argument("--status", action="store_true", help="say where the work is")
    p.add_argument("--merge", action="store_true", help="join the shards and exit")
    p.add_argument("--partial", action="store_true", help="merge what is done")
    p.add_argument("--keep-shards", action="store_true", help="after the merge")
    args = p.parse_args(argv)

    if args.lang not in FOLDERS:
        raise SystemExit(
            f"unknown language {args.lang!r}; Emilia has {', '.join(FOLDERS)}"
        )
    lang_dir = Path(args.root) / args.lang
    if args.status:
        if not (lang_dir / "listing.json").exists():
            raise SystemExit(f"{lang_dir}: nothing has been started")
        if merged_tars(lang_dir) and not (lang_dir / "shards").exists():
            print(
                f"{args.lang}: done, the {merged_tars(lang_dir)} shards are merged: "
                f"{hours_of(lang_dir):,.1f} h in {lang_dir}"
            )
            return
        status(args.lang, lang_dir, shards_of(args.lang, lang_dir))
        return
    if merged_tars(lang_dir) and not (lang_dir / "shards").exists():
        log(f"{args.lang}: done and merged, see {lang_dir}")
        return
    shards = shards_of(args.lang, lang_dir)
    if args.merge:
        merge(args.lang, lang_dir, shards, args)
        return
    if not args.aligner_root:
        raise SystemExit("--aligner-root is required")
    if args.threads < 2 * args.procs:
        raise SystemExit("--threads has to be at least twice --procs")
    log(
        f"{args.lang}: {PART}/{FOLDERS[args.lang]}, {len(shards)} shards, "
        f"{sum(s.size for s in shards) / GIB:.1f} GiB -> {lang_dir}; GPU {args.gpu}, "
        f"{args.threads} threads"
    )

    def stop(signum, frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        work(args.lang, lang_dir, shards, args)
    except KeyboardInterrupt:
        log("stopped; the shard in work is continued by the next job that takes it")
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
