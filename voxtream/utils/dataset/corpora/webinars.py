"""
Webinars (`TeraTTS/webinars`: Russian educational webinars, 315,085 segments, 2,065
hours), from the download to the training arrays:

    python -m voxtream.utils.dataset.corpora.webinars -o /data/webinars \
        --aligner-root /path/to/forced-aligners-bench --gpu 0

does for this dataset what `common_voice.py` does for a Common Voice language and
leaves, in `/data/webinars/ru`,

    protocol.parquet  metadata.parquet  alignment.parquet  spk_emb.npy  mimi_codes.npy
    dropped.parquet  meta.json  summary.json  verify.json  listing.json

The steps are those of `common_voice.py` and one more: `fetch` (the shards are
downloaded and unpacked, `--jobs` at a time, a shard deleted as soon as it is unpacked),
`protocol`, `normalize`, `process` (`utterance_pipeline.py`), `merge`, `verify`
(`utterance_check.py`) and `clean` (the audio is deleted, only after `verify` has
passed). Each one is skipped when its result is there, so a run that stopped is
continued by running the same command again. `--steps fetch,protocol` stops before the
GPU is needed, `--keep-audio` leaves the last step out.

`normalize` spells the transcripts out with RUNorm (`voxtream.utils.text.ru.runorm`):
they are automatic and write numbers in digits - more than half of the segments have
one - and Latin words as they are. The protocol then has the spelled-out text as `text`
and the transcript as `source_text`. Leave the step out of `--steps` to phonemize the
transcripts as they are.

The repository is public (MIT) and is read without a token, at the revision it had when
the run began (`listing.json` keeps it). It holds 965 Parquet shards,
`data/train-00000-of-00965.parquet`, 256 GiB in all, with the audio inside: a row is a
segment of 20-30 s as mono FLAC (44.1 or 48 kHz), its `text` (an automatic transcript)
and its `id`. The protocol path of a segment is `{shard}/{id}`, and the protocol keeps
`recording_id` (the webinar; there are no speaker labels), `start_seconds` and
`end_seconds` in the recording, `removed_pause_seconds`, `sample_rate`, and the
duration the dataset gives as `source_duration`.

CPU use is bounded by `--threads` (10) the way it is in `common_voice.py`.
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

from voxtream.utils.dataset.corpora.common_voice import (
    GIB,
    RETRIES,
    clean,
    log,
    pipeline_command,
    run,
    verified,
)

REPO = "TeraTTS/webinars"
STEPS = ("fetch", "protocol", "normalize", "process", "merge", "verify", "clean")
LANG = "ru"
AUDIO_SUFFIX = ".flac"

SHARD_RE = re.compile(r"^data/(train-\d{5}-of-\d{5})\.parquet$")
# the id of a segment names its file
ID_RE = re.compile(r"^[0-9A-Za-z_-]{1,64}$")
FLAC_MAGIC = b"fLaC"

# what is read of a shard; `source_spans` and `language` (`ru` in every row) are not
SHARD_COLUMNS = [
    "audio",
    "text",
    "id",
    "duration",
    "recording_id",
    "sample_rate",
    "start_seconds",
    "end_seconds",
    "removed_pause_seconds",
]
PROTOCOL_SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("lang", pa.string()),
        ("split", pa.string()),
        ("recording_id", pa.string()),
        ("sample_rate", pa.int32()),
        ("source_duration", pa.float32()),
        ("start_seconds", pa.float64()),
        ("end_seconds", pa.float64()),
        ("removed_pause_seconds", pa.float32()),
        ("text", pa.string()),
    ]
)
ROW_SCHEMA = pa.schema(
    [("id", pa.string())]
    + [f for f in PROTOCOL_SCHEMA if f.name not in ("path", "lang", "split")]
)


@dataclass(frozen=True)
class Shard:
    name: str  # data/train-{index}-of-{count}.parquet, as in the repository
    size: int

    @property
    def stem(self) -> str:
        return self.name.rsplit("/", 1)[-1][: -len(".parquet")]


def remote_shards() -> Tuple[str, List[Shard]]:
    """The revision of the repository and its shards."""
    from huggingface_hub import HfApi

    api = HfApi(token=False)
    revision = api.dataset_info(REPO).sha
    files = api.list_repo_tree(
        REPO, path_in_repo="data", repo_type="dataset", revision=revision
    )
    shards = [
        Shard(file.path, int(getattr(file, "size", 0) or 0))
        for file in files
        if SHARD_RE.match(file.path)
    ]
    return revision, sorted(shards, key=lambda s: s.name)


def dataset_shards(out_dir: Path) -> Tuple[str, List[Shard]]:
    """
    The revision and the shards of the run. They are kept in `listing.json`, so every
    step of a run - and the rerun after a stop - works on the same files.
    """
    listing = out_dir / "listing.json"
    if listing.exists():
        with open(listing) as f:
            saved = json.load(f)
        return saved["revision"], [Shard(**entry) for entry in saved["shards"]]
    revision, shards = remote_shards()
    if not shards:
        raise SystemExit(f"{REPO} has no shards in data/")
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = {"repo": REPO, "revision": revision, "shards": [asdict(s) for s in shards]}
    with open(listing, "w") as f:
        json.dump(saved, f, indent=1)
    return revision, shards


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------


def segment_row(segment_id: str, record: Dict[str, Any]) -> Dict[str, Any]:
    """A protocol row out of a row of a shard, which is downloaded data."""

    def text(key: str) -> str:
        value = record.get(key)
        return value.strip() if isinstance(value, str) else ""

    def number(key: str) -> Optional[float]:
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if value == value else None  # no NaN

    rate = number("sample_rate")
    return {
        "id": segment_id,
        "recording_id": text("recording_id"),
        "sample_rate": int(rate) if rate is not None and 0 < rate < 2**31 else None,
        "source_duration": number("duration"),
        "start_seconds": number("start_seconds"),
        "end_seconds": number("end_seconds"),
        "removed_pause_seconds": number("removed_pause_seconds"),
        "text": text("text"),
    }


def unpack(archive: Path, target: Path) -> List[Dict[str, Any]]:
    """
    Unpack a shard: the FLAC of its rows into `target`, the rest into rows.

    A row is taken only if its `id` can name a file and its audio is FLAC; the file is
    written under that id, never under a path the shard gives.
    """
    target.mkdir(parents=True, exist_ok=True)
    rows: Dict[str, Dict[str, Any]] = {}
    shard = pq.ParquetFile(archive)
    columns = [name for name in SHARD_COLUMNS if name in shard.schema_arrow.names]
    # a few rows at a time: a segment is several megabytes
    for batch in shard.iter_batches(batch_size=8, columns=columns):
        for record in batch.to_pylist():
            segment_id = record.get("id")
            audio = record.get("audio")
            data = audio.get("bytes") if isinstance(audio, dict) else None
            if not isinstance(segment_id, str) or not ID_RE.match(segment_id):
                continue
            if not isinstance(data, bytes) or data[:4] != FLAC_MAGIC:
                continue
            tmp = target / f"{segment_id}{AUDIO_SUFFIX}.tmp"
            tmp.write_bytes(data)
            tmp.replace(target / f"{segment_id}{AUDIO_SUFFIX}")
            rows[segment_id] = segment_row(segment_id, record)
    return list(rows.values())


def fetch_shard(job: Tuple[str, str, str]) -> Tuple[str, int]:
    """Download one shard, unpack it, write its rows, delete it."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
    name, revision, root = job
    out_dir = Path(root)
    stem = Shard(name, 0).stem
    marker = out_dir / "fetch" / f"{stem}.parquet"
    archive = out_dir / "raw" / name
    for attempt in range(RETRIES):
        try:
            hf_hub_download(
                REPO,
                name,
                repo_type="dataset",
                revision=revision,
                local_dir=out_dir / "raw",
                token=False,
            )
            rows = unpack(archive, out_dir / "audio" / stem)
            break
        except Exception as exc:
            refused = getattr(getattr(exc, "response", None), "status_code", 0)
            if attempt == RETRIES - 1 or refused in (401, 403, 404):
                raise
            # a broken connection or a truncated shard: it is fetched again
            archive.unlink(missing_ok=True)
            time.sleep(30 * (attempt + 1))
    marker.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=ROW_SCHEMA)
    tmp = Path(str(marker) + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(marker)  # the shard is unpacked from here on
    archive.unlink(missing_ok=True)
    return name, len(rows)


def fetch(out_dir: Path, revision: str, shards: List[Shard], jobs: int) -> None:
    todo = [s for s in shards if not (out_dir / "fetch" / f"{s.stem}.parquet").exists()]
    if not todo:
        log(f"fetch: all {len(shards)} shards are unpacked")
        return
    total = sum(s.size for s in todo)
    # the audio once, the shards in flight, and room for the output
    need = 1.05 * total + jobs * max(s.size for s in todo) + 20 * GIB
    out_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    if free < need:
        raise SystemExit(
            f"fetch needs about {need / GIB:.0f} GiB and {out_dir} has "
            f"{free / GIB:.0f} GiB free"
        )
    log(
        f"fetch: {len(todo)} of {len(shards)} shards, {total / GIB:.1f} GiB, "
        f"{jobs} at a time"
    )
    size = {s.name: s.size for s in todo}
    done, segments, t0 = 0, 0, time.perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(fetch_shard, (s.name, revision, str(out_dir))) for s in todo
        ]
        try:
            for n, future in enumerate(as_completed(futures), 1):
                name, count = future.result()
                done += size[name]
                segments += count
                if n % 10 == 0 or n == len(todo):
                    rate = done / 2**20 / max(time.perf_counter() - t0, 1e-9)
                    log(
                        f"  [{n}/{len(todo)}] {segments:,} segments; "
                        f"{done / GIB:.1f}/{total / GIB:.1f} GiB, {rate:.0f} MiB/s"
                    )
        except BaseException as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise SystemExit(
                f"fetch failed: {type(exc).__name__}: {exc}\n"
                "Run the command again, the shards that are unpacked are kept."
            ) from exc
    log(f"fetch: {segments:,} segments in {(time.perf_counter() - t0) / 60:.1f} min")


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------


def protocol(out_dir: Path, shards: List[Shard]) -> None:
    out_path = out_dir / "protocol.parquet"
    columns: Dict[str, List[Any]] = {name: [] for name in PROTOCOL_SCHEMA.names}
    seen = set()
    no_text = no_file = repeated = 0
    for shard in shards:
        marker = out_dir / "fetch" / f"{shard.stem}.parquet"
        if not marker.exists():
            raise SystemExit(f"{shard.name} is not unpacked; run the fetch step first")
        folder = out_dir / "audio" / shard.stem
        on_disk = set()
        if folder.is_dir():
            on_disk = {
                e.name[: -len(AUDIO_SUFFIX)]
                for e in os.scandir(folder)
                if e.name.endswith(AUDIO_SUFFIX)
            }
        for row in pq.read_table(marker).to_pylist():
            if not row["text"]:
                no_text += 1
            elif row["id"] not in on_disk:
                no_file += 1
            elif row["id"] in seen:
                repeated += 1
            else:
                seen.add(row["id"])
                columns["path"].append(f"{shard.stem}/{row['id']}")
                columns["lang"].append(LANG)
                columns["split"].append("train")
                for name in ROW_SCHEMA.names[1:]:
                    columns[name].append(row[name])
    table = pa.table(columns, schema=PROTOCOL_SCHEMA)
    if not table.num_rows:
        raise SystemExit("no segment has both a transcript and a file")
    tmp = Path(str(out_path) + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_path)
    hours = sum(d or 0.0 for d in columns["source_duration"]) / 3600
    log(
        f"protocol: {table.num_rows:,} segments, {hours:.1f} h, "
        f"{len(set(columns['recording_id'])):,} recordings; left out: {no_text:,} "
        f"without a transcript, {no_file:,} without a file, {repeated:,} repeated"
    )


# ---------------------------------------------------------------------------
# normalize, process, verify
# ---------------------------------------------------------------------------


def normalize(out_dir: Path, args) -> None:
    from voxtream.utils.text.ru.runorm import is_normalized

    protocol_path = out_dir / "protocol.parquet"
    if is_normalized(protocol_path):
        return
    if (out_dir / "parts").is_dir():
        raise SystemExit(
            f"normalize: the pipeline has begun on the transcripts as they are; delete "
            f"{out_dir / 'parts'} and {out_dir / 'shards.json'} to normalize them, or "
            "leave `normalize` out of --steps"
        )
    run(
        "normalize",
        [sys.executable, "-m", "voxtream.utils.text.ru.runorm"]
        + ["-m", str(protocol_path), "--gpu", str(args.gpu)]
        + ["--procs", str(args.threads)],
    )


def process(out_dir: Path, args) -> None:
    workers = max(1, args.threads // args.procs - 1)
    run(
        "process",
        pipeline_command(out_dir)
        + ["-a", str(out_dir / "audio"), "--audio-suffix", AUDIO_SUFFIX]
        + ["--aligner-root", args.aligner_root, "--gpus", str(args.gpu)]
        + ["--procs-per-gpu", str(args.procs), "-nw", str(workers), "--threads", "1"],
    )


def verify(out_dir: Path, args) -> None:
    run(
        "verify",
        [sys.executable, "-m", "voxtream.utils.dataset.pipeline.utterance_check"]
        + ["-m", str(out_dir / "protocol.parquet"), "-o", str(out_dir)]
        + ["-a", str(out_dir / "audio"), "--audio-suffix", AUDIO_SUFFIX]
        + ["--gpu", str(args.gpu), "-n", str(args.verify_samples)],
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-o", "--root", required=True, help=f"output: `{{root}}/{LANG}`")
    p.add_argument("--aligner-root", help="checkout that holds aligners/seamless")
    p.add_argument("--gpu", type=int, default=0, help="the one GPU the run uses")
    p.add_argument("--threads", type=int, default=10, help="CPU threads of the run")
    p.add_argument("--procs", type=int, default=2, help="pipeline processes on the GPU")
    p.add_argument("--jobs", type=int, default=8, help="shards fetched at a time")
    p.add_argument("--steps", default=",".join(STEPS), help="comma-separated")
    p.add_argument("--keep-audio", action="store_true", help="do not run `clean`")
    p.add_argument("--verify-samples", type=int, default=100)
    args = p.parse_args()

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        raise SystemExit(f"unknown steps {unknown}; the steps are {', '.join(STEPS)}")
    if args.keep_audio and "clean" in steps:
        steps.remove("clean")
    if "process" in steps and not args.aligner_root:
        raise SystemExit("--aligner-root is required for the process step")
    if args.threads < 2 * args.procs:
        raise SystemExit("--threads has to be at least twice --procs")

    out_dir = Path(args.root) / LANG
    if verified(out_dir) and not (out_dir / "audio").is_dir():
        log(f"done, see {out_dir}; delete the directory to redo it")
        return
    merged = (out_dir / "meta.json").exists()
    revision, shards = dataset_shards(out_dir)
    log(
        f"{REPO} at {revision[:12]}: {len(shards)} shards, "
        f"{sum(s.size for s in shards) / GIB:.1f} GiB -> {out_dir}"
    )

    t0 = time.perf_counter()
    if "fetch" in steps and not merged:
        fetch(out_dir, revision, shards, max(1, min(args.jobs, args.threads)))
    if "protocol" in steps and not (out_dir / "protocol.parquet").exists():
        protocol(out_dir, shards)
    if "normalize" in steps and not merged:
        normalize(out_dir, args)
    if "process" in steps and not merged:
        process(out_dir, args)
    if "merge" in steps and not merged:
        run("merge", pipeline_command(out_dir) + ["--merge"])
    if "verify" in steps and not verified(out_dir):
        verify(out_dir, args)
    if "clean" in steps:
        clean(out_dir)
    log(f"{', '.join(steps)} in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
