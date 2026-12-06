"""
YO-CPT-ru (`NCSpeech/YO-CPT-ru`: Russian speech from YouTube, about 5,200 hours cut into
utterances with a quality score each), its best hours from the download to the training
arrays:

    python -m voxtream.utils.dataset.corpora.yo_cpt -o /data/yo-cpt-ru \
        --aligner-root /path/to/forced-aligners-bench --gpu 0

leaves, in `/data/yo-cpt-ru/ru`, what `common_voice.py` leaves for a language,

    protocol.parquet  metadata.parquet  alignment.parquet  spk_emb.npy  mimi_codes.npy
    dropped.parquet  meta.json  summary.json  verify.json  listing.json
    candidates.parquet  filter.json  unpack.json

The steps:

    index     what every shard says of its clips is read, without their audio
    protocol  every Russian clip with a text, in `candidates.parquet`
    filter    the best `--hours` (500) by `mos_score` and length, in `protocol.parquet`;
              `filter.json` says how it went
    unpack    the audio of those clips is fetched, `--jobs` shards at a time, and
              written; of a shard only the row groups that have such a clip are read
    process   `utterance_pipeline.py`
    merge, verify (`utterance_check.py`)
    stress    the stresses the dataset marked in its text become the Russian stress
              marks of the phonemes
    clean     the audio is deleted, only after `verify` has passed

Each one is skipped when its result is there, so a run that stopped is continued by
running the same command again. `--keep-audio` leaves the last step out.

`filter`. `mos_score` is the quality score the dataset gives a clip, the higher the
better, and a longer clip is better than a shorter one. A clip is as good as the worse
of its two ranks, the rank of a value being the share of the hours that are strictly
better than it, so what is kept is the clips over a limit of `mos_score` and over a
limit of length that cut the same share of the hours each (`nord_parl_tts.select`). The
hours are those of `duration`. A clip longer than `--max-seconds` (40, what the
pipeline keeps after trimming) is not a candidate.

`index` and `unpack` read by byte ranges (`eurospeech.RemoteFile`): the footer of a
shard, then the columns that are asked for of a row group. A shard is 2.5 GiB with a
megabyte of metadata, and a row group is a hundred clips: the choice is made before any
audio is fetched, and a row group without a chosen clip is never fetched at all.
Nothing but the audio of the chosen clips is written to the disk.

The repository is public and is read without a token, at the revision it had when the
run began (`listing.json` keeps it). It holds 379 Parquet shards, `data/ru000-000.parquet`,
940 GiB in all; a row is a clip as 16-bit WAV at 24 kHz with `utt_id`, `text` (lower
case, no punctuation), `text_denorm` (capitals, punctuation, and a "+" before every
stressed vowel), `duration`, `mos_score` and the speaker of the clip in its recording
(`local_spk_id`) and, where the dataset matched speakers across recordings, in the
dataset (`global_spk_id`).

`stress`. The dataset marks the stressed vowel of its words in `text_denorm`
("Прив+ет, м+ир!"). Those marks are taken for what RUAccent gives the other Russian
sets: `ru_stress.py --column text_stress` writes them as `stress.parquet` and
`stress.json`, a form a word of the alignment, and `ru_stress.py --place` puts the
Russian stress mark on the phonemes from them, in place of the guesses of espeak-ng. A
word the dataset left without a mark - a preposition, a particle - has no stress, as
with RUAccent. RUAccent itself is not run.

The protocol path of a clip is `{shard}/{row}`, the row being its place in the shard.
`text` is `text_denorm` without its stress marks, and `text_stress` keeps it as it is;
`speaker` is `global_spk_id`, or `local_spk_id` where there is none - a label of the
diarization of one recording, as in Emilia. The protocol keeps `utt_id`, `mos_score` and
the duration of the dataset as `source_duration`.

CPU use is bounded by `--threads` (10) the way it is in `common_voice.py`.
"""

import argparse
import json
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voxtream.utils.dataset.corpora.cml_tts import missing_modules
from voxtream.utils.dataset.corpora.common_voice import (
    GIB,
    clean,
    log,
    pipeline_command,
    run,
    verified,
)
from voxtream.utils.dataset.corpora.eurospeech import (
    RemoteFile,
    fetch_columns,
    open_remote,
    remote_records,
)
from voxtream.utils.dataset.corpora.nord_parl_tts import select

REPO = "NCSpeech/YO-CPT-ru"
STEPS = (
    "index",
    "protocol",
    "filter",
    "unpack",
    "process",
    "merge",
    "verify",
    "stress",
    "clean",
)
LANG = "ru"
SPLIT = "train"
AUDIO_SUFFIX = ".wav"
WAV_MAGIC = b"RIFF"
# hours that are kept
HOURS = 500.0
# the longest clip that is a candidate: what the pipeline keeps after trimming
MAX_SECONDS = 40.0
# the most a row group of audio may take, in bytes
MAX_GROUP = 1 << 30

SHARD_RE = re.compile(r"^data/(ru\d{3}-\d{3})\.parquet$")
PATH_RE = re.compile(r"^ru\d{3}-\d{3}/\d{6}$")
# a "+" that marks the stress of the Cyrillic vowel after it
STRESS_RE = re.compile(r"\+(?=[аеёиоуыэюяАЕЁИОУЫЭЮЯ])")

# what is read of a shard for the candidates
META_COLUMNS = [
    "utt_id",
    "text_denorm",
    "duration",
    "local_spk_id",
    "global_spk_id",
    "lang",
    "mos_score",
]
PROTOCOL_SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("lang", pa.string()),
        ("split", pa.string()),
        ("utt_id", pa.string()),
        ("speaker", pa.string()),
        ("mos_score", pa.float32()),
        ("source_duration", pa.float32()),
        ("text_stress", pa.string()),
        ("text", pa.string()),
    ]
)
ROW_SCHEMA = pa.schema(
    [("row", pa.int32()), ("clip_lang", pa.string())]
    + [f for f in PROTOCOL_SCHEMA if f.name not in ("path", "lang", "split")]
)


@dataclass(frozen=True)
class Shard:
    name: str  # data/ru{index}-{part}.parquet, as in the repository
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


def dataset_shards(out_dir: Path, limit: int = 0) -> Tuple[str, List[Shard]]:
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
    if limit:
        shards = shards[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = {"repo": REPO, "revision": revision, "shards": [asdict(s) for s in shards]}
    with open(listing, "w") as f:
        json.dump(saved, f, indent=1)
    return revision, shards


# ---------------------------------------------------------------------------
# index: what the shards say of their clips, read by byte ranges
# ---------------------------------------------------------------------------


def number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if np.isfinite(value) else None


def clip_row(row: int, record: Dict[str, Any]) -> Dict[str, Any]:
    """A row of the index out of a row of a shard, which is downloaded data."""
    marked = record.get("text_denorm")
    marked = " ".join(marked.split()) if isinstance(marked, str) else ""
    speaker = record.get("global_spk_id") or record.get("local_spk_id")
    utt_id, lang = record.get("utt_id"), record.get("lang")
    return {
        "row": row,
        "clip_lang": lang[:8] if isinstance(lang, str) else "",
        "utt_id": utt_id[:96] if isinstance(utt_id, str) else "",
        "speaker": " ".join(speaker.split())[:96] if isinstance(speaker, str) else "",
        "mos_score": number(record.get("mos_score")),
        "source_duration": number(record.get("duration")),
        "text_stress": marked,
        "text": " ".join(STRESS_RE.sub("", marked).split()),
    }


_local = threading.local()


def session() -> Any:
    import requests

    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


def index_shard(job: Tuple[str, str, str]) -> Tuple[str, int, int]:
    """Read the rows of one shard and write them; (name, clips, requests)."""
    name, revision, root = job
    remote = RemoteFile(name, revision, session(), repo=REPO)
    records = remote_records(remote, META_COLUMNS)
    rows = [clip_row(row, record) for row, record in enumerate(records)]
    marker = Path(root) / "fetch" / f"{Shard(name, 0).stem}.parquet"
    marker.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=ROW_SCHEMA)
    tmp = marker.with_name(marker.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(marker)  # the shard is indexed from here on
    return name, len(rows), remote.requests


def pooled(func: Any, jobs_list: List[Any], jobs: int, step: str, every: int) -> None:
    """`func` over `jobs_list` in threads; a failure stops the step, what is done stays."""
    done = clips = asked = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(func, job) for job in jobs_list]
        try:
            for future in as_completed(futures):
                _, count, requests = future.result()
                done, clips, asked = done + 1, clips + count, asked + requests
                if done % every == 0 or done == len(jobs_list):
                    minutes = (time.perf_counter() - t0) / 60
                    log(
                        f"  [{done}/{len(jobs_list)}] {clips:,} clips, {asked:,} "
                        f"requests, {minutes:.1f} min"
                    )
        except BaseException as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise SystemExit(
                f"{step} failed: {type(exc).__name__}: {exc}\n"
                "Run the command again, the shards that are done are kept."
            ) from exc


def index(out_dir: Path, revision: str, shards: List[Shard], jobs: int) -> None:
    todo = [s for s in shards if not (out_dir / "fetch" / f"{s.stem}.parquet").exists()]
    if not todo:
        log(f"index: all {len(shards)} shards are read")
        return
    log(f"index: {len(todo)} of {len(shards)} shards, {jobs} at a time")
    pooled(
        index_shard, [(s.name, revision, str(out_dir)) for s in todo], jobs, "index", 50
    )


# ---------------------------------------------------------------------------
# protocol and filter: the candidates, and the best hours of them
# ---------------------------------------------------------------------------


def candidates(out_dir: Path, shards: List[Shard], max_seconds: float) -> None:
    columns: Dict[str, List[Any]] = {name: [] for name in PROTOCOL_SCHEMA.names}
    no_text = other = long = 0
    for shard in shards:
        marker = out_dir / "fetch" / f"{shard.stem}.parquet"
        if not marker.exists():
            raise SystemExit(f"{shard.name} is not read; run the index step first")
        for row in pq.read_table(marker).to_pylist():
            if not row["text"]:
                no_text += 1
            elif row["clip_lang"] != LANG:
                other += 1
            elif (row["source_duration"] or 0.0) > max_seconds:
                long += 1
            else:
                columns["path"].append(f"{shard.stem}/{row['row']:06d}")
                columns["lang"].append(LANG)
                columns["split"].append(SPLIT)
                for name in PROTOCOL_SCHEMA.names[3:]:
                    columns[name].append(row[name])
    table = pa.table(columns, schema=PROTOCOL_SCHEMA)
    if not table.num_rows:
        raise SystemExit("no clip has a text")
    tmp = out_dir / "candidates.parquet.tmp"
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_dir / "candidates.parquet")
    hours = sum(d or 0.0 for d in columns["source_duration"]) / 3600
    log(
        f"protocol: {table.num_rows:,} clips, {hours:.1f} h; left out: {no_text:,} "
        f"without a text, {other:,} of another language, {long:,} over "
        f"{max_seconds:g} s"
    )


def numbers(table: pa.Table, name: str) -> np.ndarray:
    values = table.column(name).to_pylist()
    return np.array([np.nan if v is None else v for v in values], dtype=np.float64)


def filter_clips(out_dir: Path, hours: float) -> None:
    table = pq.read_table(out_dir / "candidates.parquet")
    seconds = numbers(table, "source_duration")
    mos = numbers(table, "mos_score")
    if hours > 0:
        mask, report = select(seconds, [mos, seconds], [True, True], hours)
    else:
        mask = np.isfinite(seconds) & (seconds > 0)
        report = {"clips": len(seconds), "kept_clips": int(mask.sum())}
    if not mask.any():
        raise SystemExit("filter: no clip is kept")
    report.update(hours_asked=hours, by=["mos_score", "source_duration"])
    report["mean_mos_score"] = {
        "candidates": round(float(np.nanmean(mos)), 3),
        "kept": round(float(np.nanmean(mos[mask])), 3),
    }
    report["mean_seconds"] = {
        "candidates": round(float(np.nanmean(seconds)), 2),
        "kept": round(float(np.nanmean(seconds[mask])), 2),
    }
    tmp = out_dir / "protocol.parquet.tmp"
    pq.write_table(table.filter(pa.array(mask)), tmp, compression="zstd")
    tmp.replace(out_dir / "protocol.parquet")
    tmp = out_dir / "filter.json.tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=1)
    tmp.replace(out_dir / "filter.json")  # the choice is made from here on
    limits = report.get("limits") or [None, None]
    log(
        f"filter: {report['kept_clips']:,} of {report['clips']:,} clips, "
        f"{report.get('kept_hours', 0):.1f} of {report.get('hours', 0):.1f} h "
        f"(mos_score >= {limits[0]}, length >= {limits[1]} s)"
    )


# ---------------------------------------------------------------------------
# unpack: the audio of the chosen clips, a row group at a time
# ---------------------------------------------------------------------------


def unpack_shard(job: Tuple[str, str, str, List[int]]) -> Tuple[str, int, int]:
    """Fetch the row groups of a shard that have chosen clips and write those clips."""
    name, revision, root, wanted = job
    out_dir = Path(root)
    stem = Shard(name, 0).stem
    remote = RemoteFile(name, revision, session(), repo=REPO)
    file, shard = open_remote(remote)
    footer = file.ranges[:1]
    folder = out_dir / "audio" / stem
    folder.mkdir(parents=True, exist_ok=True)
    rows = set(wanted)
    written: List[int] = []
    first = 0
    for group in range(shard.metadata.num_row_groups):
        count = shard.metadata.row_group(group).num_rows
        here = sorted(row for row in rows if first <= row < first + count)
        if here:
            fetch_columns(file, shard, group, ["audio"], MAX_GROUP)
            column = shard.read_row_group(group, columns=["audio"]).column(0)
            for row in here:
                audio = column[row - first].as_py()
                data = audio.get("bytes") if isinstance(audio, dict) else None
                if not isinstance(data, bytes) or data[:4] != WAV_MAGIC:
                    continue
                target = folder / f"{row:06d}{AUDIO_SUFFIX}"
                tmp = folder / f"{row:06d}{AUDIO_SUFFIX}.tmp"
                tmp.write_bytes(data)
                tmp.replace(target)
                written.append(row)
            del column
            file.ranges = list(footer)  # the row group is written, its bytes can go
        first += count
    marker = out_dir / "unpack" / f"{stem}.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    tmp = marker.with_name(marker.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(written, f)
    tmp.replace(marker)  # the shard is unpacked from here on
    return name, len(written), remote.requests


def unpack(out_dir: Path, revision: str, shards: List[Shard], jobs: int) -> None:
    table = pq.read_table(out_dir / "protocol.parquet")
    paths = table.column("path").to_pylist()
    seconds = table.column("source_duration").to_pylist()
    clips: Dict[str, List[int]] = {}
    for path in paths:
        if not PATH_RE.match(path):
            raise SystemExit(f"unpack: {path!r} is not the path of a clip")
        stem, row = path.split("/")
        clips.setdefault(stem, []).append(int(row))
    by_stem = {shard.stem: shard for shard in shards}
    unknown = sorted(set(clips) - set(by_stem))
    if unknown:
        raise SystemExit(f"unpack: {unknown[0]} is not a shard of the listing")
    todo = [s for s in clips if not (out_dir / "unpack" / f"{s}.json").exists()]
    if todo:
        # 16-bit audio at 24 kHz, and room for the output
        need = sum(d or 0.0 for d in seconds) * 48000 * 1.05 + 40 * GIB
        free = shutil.disk_usage(out_dir).free
        if free < need:
            raise SystemExit(
                f"unpack needs about {need / GIB:.0f} GiB and {out_dir} has "
                f"{free / GIB:.0f} GiB free"
            )
        log(f"unpack: {len(todo)} of {len(clips)} shards, {jobs} at a time")
        pooled(
            unpack_shard,
            [(by_stem[s].name, revision, str(out_dir), clips[s]) for s in todo],
            jobs,
            "unpack",
            10,
        )
    written = set()
    for stem in clips:
        with open(out_dir / "unpack" / f"{stem}.json") as f:
            written.update(f"{stem}/{row:06d}" for row in json.load(f))
    lost = [path for path in paths if path not in written]
    if lost:
        # a clip without audio leaves the protocol
        keep = pa.array([path in written for path in paths])
        tmp = out_dir / "protocol.parquet.tmp"
        pq.write_table(table.filter(keep), tmp, compression="zstd")
        tmp.replace(out_dir / "protocol.parquet")
    if not written:
        raise SystemExit("unpack: no clip has audio")
    tmp = out_dir / "unpack.json.tmp"
    with open(tmp, "w") as f:
        json.dump({"clips": len(written), "without_audio": len(lost)}, f)
    tmp.replace(out_dir / "unpack.json")  # the audio is unpacked from here on
    shutil.rmtree(out_dir / "unpack", ignore_errors=True)
    log(f"unpack: {len(written):,} clips written, {len(lost):,} without audio")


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


def stress(out_dir: Path) -> None:
    """The stress marks of the dataset as the Russian stress of the phonemes."""
    command = [sys.executable, "-m", "voxtream.utils.dataset.pipeline.ru_stress"]
    if not (out_dir / "stress.json").exists():
        run("stress", [*command, str(out_dir), "--column", "text_stress"])
    run("stress", [*command, str(out_dir), "--place"])


def stressed(out_dir: Path) -> bool:
    """True if the phonemes of `out_dir` have the stress of the dataset already."""
    from voxtream.utils.dataset.pipeline.ru_stress import placed

    return placed(out_dir)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-o", "--root", required=True, help=f"output: `{{root}}/{LANG}`")
    p.add_argument("--aligner-root", help="checkout that holds aligners/seamless")
    p.add_argument("--gpu", type=int, default=0, help="the one GPU the run uses")
    p.add_argument(
        "--hours", type=float, default=HOURS, help="hours that are kept; 0 takes all"
    )
    p.add_argument(
        "--max-seconds", type=float, default=MAX_SECONDS, help="of a candidate"
    )
    p.add_argument("--shards", type=int, default=0, help="first shards alone, a trial")
    p.add_argument("--threads", type=int, default=10, help="CPU threads of the run")
    p.add_argument("--procs", type=int, default=2, help="pipeline processes on the GPU")
    p.add_argument("--jobs", type=int, default=8, help="shards handled at a time")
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
    if args.hours < 0 or args.max_seconds <= 0:
        raise SystemExit("--hours cannot be negative, --max-seconds is over 0")
    missing = missing_modules()
    if missing and {"process", "verify"} & set(steps):
        raise SystemExit(
            f"{sys.executable} has no {', '.join(missing)}: this is not the conda env "
            "of the data pipeline"
        )

    out_dir = Path(args.root) / LANG
    done = verified(out_dir) and not (out_dir / "audio").is_dir()
    if done and (stressed(out_dir) or "stress" not in steps):
        log(f"done, see {out_dir}; delete the directory to redo it")
        return
    merged = (out_dir / "meta.json").exists()
    revision, shards = dataset_shards(out_dir, args.shards)
    size = sum(s.size for s in shards) / GIB
    log(f"{REPO} at {revision[:12]}: {len(shards)} shards, {size:.1f} GiB -> {out_dir}")

    t0 = time.perf_counter()
    jobs = max(1, min(args.jobs, args.threads))

    def have(name: str) -> bool:
        return (out_dir / name).exists()

    def need(step: str, name: str, before: str) -> None:
        if not have(name):
            raise SystemExit(f"{step}: run the {before} step first")

    if "index" in steps and not have("candidates.parquet"):
        index(out_dir, revision, shards, jobs)
    if "protocol" in steps and not have("candidates.parquet"):
        candidates(out_dir, shards, args.max_seconds)
    if "filter" in steps and not merged and not have("filter.json"):
        need("filter", "candidates.parquet", "protocol")
        filter_clips(out_dir, args.hours)
    if "unpack" in steps and not merged and not have("unpack.json"):
        need("unpack", "filter.json", "filter")
        unpack(out_dir, revision, shards, jobs)
    if "process" in steps and not merged:
        need("process", "unpack.json", "unpack")
        process(out_dir, args)
    if "merge" in steps and not merged:
        run("merge", pipeline_command(out_dir) + ["--merge"])
    if "verify" in steps and not verified(out_dir):
        verify(out_dir, args)
    if "stress" in steps and not stressed(out_dir):
        if not have("meta.json"):
            raise SystemExit("stress: run the merge step first")
        stress(out_dir)
    if "clean" in steps:
        clean(out_dir)
    log(f"{', '.join(steps)} in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
