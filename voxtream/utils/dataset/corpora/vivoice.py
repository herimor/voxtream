"""
viVoice (`capleaf/viVoice`: 1,017 hours of Vietnamese from 186 YouTube channels, made
for speech synthesis), all of it from the download to the training arrays:

    python -m voxtream.utils.dataset.corpora.vivoice -o /data/vivoice \
        --aligner-root /path/to/forced-aligners-bench --gpu 0

does for this dataset what `common_voice.py` does for a Common Voice language and
leaves, in `/data/vivoice/vi`,

    protocol.parquet  metadata.parquet  alignment.parquet  spk_emb.npy  mimi_codes.npy
    dropped.parquet  meta.json  summary.json  verify.json  listing.json

The steps are those of `common_voice.py`: `fetch` (the shards are downloaded and
unpacked, `--jobs` at a time, a shard deleted as soon as it is unpacked), `protocol`,
`process` (`utterance_pipeline.py`), `merge`, `verify` (`utterance_check.py`) and
`clean` (the audio is deleted, only after `verify` has passed). Each one is skipped when
its result is there, so a run that stopped is continued by running the same command
again. `--steps fetch,protocol` stops before the GPU is needed, `--keep-audio` leaves
the last step out.

The repository is gated (CC BY-NC-SA 4.0): ask for access on its Hugging Face page and
log in (`hf auth login`, or `HF_TOKEN`). It is read at the revision it had when the run
began (`listing.json` keeps it). It holds 354 Parquet shards,
`data/train-00000-of-00354.parquet`, 157 GiB in all, with the audio inside: a row is a
clip - a sentence, 3 s at the median - as 16-bit WAV at 24 kHz, its `text` (with
capitals and punctuation, numbers in digits) and the `channel` it is from. The audio
was cleaned of noise and music by a separation model. It is not compressed in the
shards and takes their size again once it is unpacked.

The protocol path of a clip is `{shard}/{row}`, the row being its place in the shard,
and the protocol keeps `channel` and the length of the file as `source_duration`. A
channel is not a speaker - two channels of audiobooks have a fifth of the dataset -
and there are no speaker labels.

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

from voxtream.utils.dataset.corpora.cml_tts import missing_modules, wav_seconds
from voxtream.utils.dataset.corpora.common_voice import (
    GIB,
    RETRIES,
    clean,
    log,
    pipeline_command,
    run,
    verified,
)

REPO = "capleaf/viVoice"
STEPS = ("fetch", "protocol", "process", "merge", "verify", "clean")
LANG = "vi"
SPLIT = "train"
AUDIO_SUFFIX = ".wav"
# unpacked audio over the size of its shards
UNPACKED = 1.1

SHARD_RE = re.compile(r"^data/(train-\d{5}-of-\d{5})\.parquet$")

# what is read of a shard
SHARD_COLUMNS = ["channel", "text", "audio"]
PROTOCOL_SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("lang", pa.string()),
        ("split", pa.string()),
        ("channel", pa.string()),
        ("source_duration", pa.float32()),
        ("text", pa.string()),
    ]
)
ROW_SCHEMA = pa.schema(
    [("row", pa.int32())]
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

    api = HfApi()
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
        shards = [Shard(**entry) for entry in saved["shards"]]
        strangers = [s.name for s in shards if not SHARD_RE.match(s.name)]
        if strangers:
            raise SystemExit(f"{listing} names {strangers[0]}, not a shard")
        return saved["revision"], shards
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


def clip_row(
    row: int, record: Dict[str, Any], seconds: Optional[float] = None
) -> Dict[str, Any]:
    """A protocol row out of a row of a shard, which is downloaded data."""
    channel, text = record.get("channel"), record.get("text")
    return {
        "row": row,
        "channel": " ".join(channel.split())[:64] if isinstance(channel, str) else "",
        "source_duration": seconds,
        "text": " ".join(text.split()) if isinstance(text, str) else "",
    }


def unpack(archive: Path, target: Path) -> List[Dict[str, Any]]:
    """
    Unpack a shard: the WAV of its rows into `target`, the rest into rows.

    A clip is written under its place in the shard, `{row:06d}.wav`, never under a
    name the shard gives; a row whose audio is not WAV is left out.
    """
    target.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    shard = pq.ParquetFile(archive)
    columns = [name for name in SHARD_COLUMNS if name in shard.schema_arrow.names]
    row = -1
    # a few rows at a time: a clip is up to a megabyte
    for batch in shard.iter_batches(batch_size=64, columns=columns):
        for record in batch.to_pylist():
            row += 1
            audio = record.get("audio")
            data = audio.get("bytes") if isinstance(audio, dict) else None
            if not isinstance(data, bytes):
                continue
            if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
                continue
            tmp = target / f"{row:06d}{AUDIO_SUFFIX}.tmp"
            tmp.write_bytes(data)
            tmp.replace(target / f"{row:06d}{AUDIO_SUFFIX}")
            rows.append(clip_row(row, record, wav_seconds(data)))
    return rows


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
            )
            rows = unpack(archive, out_dir / "audio" / stem)
            break
        except Exception as exc:
            refused = getattr(getattr(exc, "response", None), "status_code", 0)
            if attempt == RETRIES - 1 or refused in (401, 403, 404):
                raise
            if refused != 429:
                # a broken connection or a truncated shard: it is fetched again
                archive.unlink(missing_ok=True)
            # too many requests are counted over five minutes
            time.sleep(300 if refused == 429 else 30 * (attempt + 1))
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
    need = UNPACKED * total + jobs * max(s.size for s in todo) + 30 * GIB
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
    done, clips, t0 = 0, 0, time.perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(fetch_shard, (s.name, revision, str(out_dir))) for s in todo
        ]
        try:
            for n, future in enumerate(as_completed(futures), 1):
                name, count = future.result()
                done += size[name]
                clips += count
                if n % 10 == 0 or n == len(todo):
                    rate = done / 2**20 / max(time.perf_counter() - t0, 1e-9)
                    log(
                        f"  [{n}/{len(todo)}] {clips:,} clips; "
                        f"{done / GIB:.1f}/{total / GIB:.1f} GiB, {rate:.0f} MiB/s"
                    )
        except BaseException as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise SystemExit(
                f"fetch failed: {type(exc).__name__}: {exc}\n"
                f"If access was refused: ask for access to {REPO} on its Hugging Face "
                "page and log in (`hf auth login`, or HF_TOKEN).\n"
                "Run the command again, the shards that are unpacked are kept."
            ) from exc
    log(f"fetch: {clips:,} clips in {(time.perf_counter() - t0) / 60:.1f} min")


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------


def protocol(out_dir: Path, shards: List[Shard]) -> None:
    out_path = out_dir / "protocol.parquet"
    columns: Dict[str, List[Any]] = {name: [] for name in PROTOCOL_SCHEMA.names}
    no_text = no_file = 0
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
            name = f"{row['row']:06d}"
            if not row["text"]:
                no_text += 1
            elif name not in on_disk:
                no_file += 1
            else:
                columns["path"].append(f"{shard.stem}/{name}")
                columns["lang"].append(LANG)
                columns["split"].append(SPLIT)
                for column in ROW_SCHEMA.names[1:]:
                    columns[column].append(row[column])
    table = pa.table(columns, schema=PROTOCOL_SCHEMA)
    if not table.num_rows:
        raise SystemExit("no clip has both a text and a file")
    tmp = Path(str(out_path) + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_path)
    hours = sum(d or 0.0 for d in columns["source_duration"]) / 3600
    log(
        f"protocol: {table.num_rows:,} clips, {hours:.1f} h, "
        f"{len(set(columns['channel'])):,} channels; left out: {no_text:,} without a "
        f"text, {no_file:,} without a file"
    )


# ---------------------------------------------------------------------------
# process, verify
# ---------------------------------------------------------------------------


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
    missing = missing_modules()
    if missing and {"process", "verify"} & set(steps):
        raise SystemExit(
            f"{sys.executable} has no {', '.join(missing)}: this is not the conda env "
            "of the data pipeline"
        )

    out_dir = Path(args.root) / LANG
    if verified(out_dir) and not (out_dir / "audio").is_dir():
        log(f"done, see {out_dir}; delete the directory to redo it")
        return
    merged = (out_dir / "meta.json").exists()
    revision, shards = dataset_shards(out_dir)
    size = sum(s.size for s in shards) / GIB
    log(f"{REPO} at {revision[:12]}: {len(shards)} shards, {size:.1f} GiB -> {out_dir}")

    t0 = time.perf_counter()
    if "fetch" in steps and not merged:
        fetch(out_dir, revision, shards, max(1, min(args.jobs, args.threads)))
    if "protocol" in steps and not (out_dir / "protocol.parquet").exists():
        protocol(out_dir, shards)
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
