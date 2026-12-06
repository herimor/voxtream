"""
Nord-Parl-TTS (`Aalto-Speech-Synthesis/Nord-Parl-TTS`: Finnish and Swedish speech from
the parliaments, 900 and 5,090 hours), the best part of the `train` split of one
language from the download to the training arrays:

    python -m voxtream.utils.dataset.corpora.nord_parl_tts fi -o /data/nord-parl-tts \
        --aligner-root /path/to/forced-aligners-bench --gpu 0

does for a language of this dataset what `common_voice.py` does for a Common Voice
language, with a selection in between, and leaves, in `/data/nord-parl-tts/fi`,

    protocol.parquet  metadata.parquet  alignment.parquet  spk_emb.npy  mimi_codes.npy
    dropped.parquet  meta.json  summary.json  verify.json  listing.json
    candidates.parquet  filter.json

The steps: `fetch` (the shards are downloaded and unpacked, `--jobs` at a time, a shard
deleted as soon as it is unpacked), `protocol` (every clip with a text and a file, in
`candidates.parquet`), `filter` (the best `--hours` of them go to `protocol.parquet`,
the audio of the others is deleted), `process` (`utterance_pipeline.py`), `merge`,
`verify` (`utterance_check.py`) and `clean` (the audio is deleted, only after `verify`
has passed). Each one is skipped when its result is there, so a run that stopped is
continued by running the same command again. `--steps fetch,protocol` stops before
anything is deleted, `--keep-audio` leaves the last step out.

`filter` keeps 500 hours of Finnish and 2,500 hours of Swedish, counted on the length
of the clips as the dataset gives it (`--hours` sets another amount, `--hours 0` keeps
everything). Finnish is ranked by `dnsmos` (DNSMOS P.835 OVRL, the higher the better).
Swedish is ranked by `wer` (the word error rate of a Swedish Whisper against the
transcript, the lower the better) and by `dnsmos` together: a clip is as good as the
worse of its two ranks, the rank of a value being the share of the hours that are
strictly better than it. What is kept is then the clips under a `wer` and over a
`dnsmos`, the two limits cutting the same share of the hours each; clips that are equal
there go by `wer`, then by `dnsmos`. `filter.json` has the limits and the amounts, and
`candidates.parquet` every clip with its values, kept or not.

The repository is gated (CC BY-NC-ND 4.0): accept its terms on the Hugging Face page and
log in (`hf auth login`, or `HF_TOKEN`). It is read at the revision it had when the run
of the language began (`listing.json` keeps it). A language is a folder of WebDataset
shards, `train/finnish/fi-000000.tar`, each holding `{key}.mp3` (24 kHz mono, 32 kbit/s)
and `{key}.json` with `text`, `start` and `end` in the recording, `dnsmos` and, for
Swedish, `wer`. The protocol path of a clip is `{shard}/{key}`. There are no speaker
labels. The Finnish text has no punctuation; the Swedish one has it, and numbers in
digits in a fifth of the clips, which espeak-ng reads and MMS aligns.

CPU use is bounded by `--threads` (10) the way it is in `common_voice.py`.
"""

import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voxtream.utils.dataset.corpora.cml_tts import missing_modules
from voxtream.utils.dataset.corpora.common_voice import (
    GIB,
    RETRIES,
    clean,
    log,
    pipeline_command,
    run,
    verified,
)

REPO = "Aalto-Speech-Synthesis/Nord-Parl-TTS"
STEPS = ("fetch", "protocol", "filter", "process", "merge", "verify", "clean")
SPLIT = "train"
AUDIO_SUFFIX = ".mp3"
# the folder of a language in `train/` of the repository
FOLDERS = {"fi": "finnish", "sv": "swedish"}
# hours that `filter` keeps
HOURS = {"fi": 500.0, "sv": 2500.0}
# what a language is ranked by: the column and whether more of it is better
CRITERIA: Dict[str, List[Tuple[str, bool]]] = {
    "fi": [("dnsmos", True)],
    "sv": [("wer", False), ("dnsmos", True)],
}
# a clip of the dataset is 3 to 30 s long
MAX_SECONDS = 120.0

SHARD_RE = re.compile(r"^train/([a-z]+)/([a-z]{2}-\d{6})\.tar$")
# a clip of a shard; anything with a directory in its name is not one
MEMBER_RE = re.compile(r"^([0-9A-Za-z_-]{1,96})\.(mp3|json)$")
PATH_RE = re.compile(r"^[a-z]{2}-\d{6}/[0-9A-Za-z_-]{1,96}$")

PROTOCOL_SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("lang", pa.string()),
        ("split", pa.string()),
        ("dnsmos", pa.float32()),
        ("wer", pa.float32()),
        ("source_duration", pa.float32()),
        ("start_seconds", pa.float64()),
        ("end_seconds", pa.float64()),
        ("text", pa.string()),
    ]
)
ROW_SCHEMA = pa.schema(
    [("id", pa.string())]
    + [f for f in PROTOCOL_SCHEMA if f.name not in ("path", "lang", "split")]
)


@dataclass(frozen=True)
class Shard:
    name: str  # train/{folder}/{lang}-{index}.tar, as in the repository
    size: int

    @property
    def stem(self) -> str:
        return self.name.rsplit("/", 1)[-1][: -len(".tar")]


def is_train_shard(name: str, lang: str) -> bool:
    match = SHARD_RE.match(name)
    return bool(match) and match.group(1) == FOLDERS[lang]


def remote_shards(lang: str) -> Tuple[str, List[Shard]]:
    """The revision of the repository and the `train` shards of a language."""
    from huggingface_hub import HfApi

    api = HfApi()
    revision = api.dataset_info(REPO).sha
    files = api.list_repo_tree(
        REPO,
        path_in_repo=f"train/{FOLDERS[lang]}",
        repo_type="dataset",
        revision=revision,
    )
    shards = [
        Shard(file.path, int(getattr(file, "size", 0) or 0))
        for file in files
        if is_train_shard(file.path, lang)
    ]
    return revision, sorted(shards, key=lambda s: s.name)


def language_shards(lang: str, out_dir: Path) -> Tuple[str, List[Shard]]:
    """
    The revision and the shards of the run. They are kept in `listing.json`, so every
    step of a run - and the rerun after a stop - works on the same files.
    """
    listing = out_dir / "listing.json"
    if listing.exists():
        with open(listing) as f:
            saved = json.load(f)
        shards = [Shard(**entry) for entry in saved["shards"]]
        strangers = [s.name for s in shards if not is_train_shard(s.name, lang)]
        if strangers:
            raise SystemExit(f"{listing} names {strangers[0]}, not a train shard")
        return saved["revision"], shards
    revision, shards = remote_shards(lang)
    if not shards:
        raise SystemExit(f"{REPO} has no shards in train/{FOLDERS[lang]}/")
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = {
        "repo": REPO,
        "revision": revision,
        "lang": lang,
        "shards": [asdict(s) for s in shards],
    }
    with open(listing, "w") as f:
        json.dump(saved, f, indent=1)
    return revision, shards


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------


def clip_row(clip_id: str, record: Dict[str, Any]) -> Dict[str, Any]:
    """A protocol row out of the json of a clip, which is downloaded data."""

    def number(key: str) -> Optional[float]:
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if abs(value) < 1e30 else None  # no NaN, no infinity

    text = record.get("text")
    start, end = number("start"), number("end")
    seconds = end - start if start is not None and end is not None else None
    if seconds is not None and not 0 < seconds <= MAX_SECONDS:
        seconds = None
    return {
        "id": clip_id,
        "dnsmos": number("dnsmos"),
        "wer": number("wer"),
        "source_duration": seconds,
        "start_seconds": start,
        "end_seconds": end,
        "text": text.strip() if isinstance(text, str) else "",
    }


def unpack(archive: Path, target: Path) -> List[Dict[str, Any]]:
    """
    Unpack a shard: its mp3 files into `target`, its json files into rows.

    Nothing is extracted by the name the archive gives it: a member is taken only if
    its name is `{key}.mp3` or `{key}.json` without a directory, and the file is
    written under that key.
    """
    target.mkdir(parents=True, exist_ok=True)
    records: Dict[str, Dict[str, Any]] = {}
    audio = set()
    with tarfile.open(archive, "r:*") as tar:
        for member in tar:
            match = MEMBER_RE.match(member.name)
            if match is None or not member.isfile():
                continue
            source = tar.extractfile(member)
            if source is None:
                continue
            clip_id = match.group(1)
            if match.group(2) == "mp3":
                tmp = target / f"{clip_id}{AUDIO_SUFFIX}.tmp"
                with open(tmp, "wb") as f:
                    shutil.copyfileobj(source, f, 1 << 20)
                tmp.replace(target / f"{clip_id}{AUDIO_SUFFIX}")
                audio.add(clip_id)
            else:
                try:
                    record = json.loads(source.read().decode("utf8"))
                except ValueError:
                    continue
                if isinstance(record, dict):
                    records[clip_id] = record
    return [clip_row(c, record) for c, record in records.items() if c in audio]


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
            # a broken connection or a truncated archive: the shard is fetched again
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
                f"If access was refused: accept the terms of {REPO} on its Hugging "
                "Face page and log in (`hf auth login`, or HF_TOKEN).\n"
                "Run the command again, the shards that are unpacked are kept."
            ) from exc
    log(f"fetch: {clips:,} clips in {(time.perf_counter() - t0) / 60:.1f} min")


# ---------------------------------------------------------------------------
# protocol: every clip, in candidates.parquet
# ---------------------------------------------------------------------------


def candidates(lang: str, out_dir: Path, shards: List[Shard]) -> None:
    out_path = out_dir / "candidates.parquet"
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
                columns["lang"].append(lang)
                columns["split"].append(SPLIT)
                for name in ROW_SCHEMA.names[1:]:
                    columns[name].append(row[name])
    table = pa.table(columns, schema=PROTOCOL_SCHEMA)
    if not table.num_rows:
        raise SystemExit("no clip has both a text and a file")
    tmp = Path(str(out_path) + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_path)
    hours = sum(d or 0.0 for d in columns["source_duration"]) / 3600
    log(
        f"protocol: {table.num_rows:,} clips, {hours:.1f} h; left out: {no_text:,} "
        f"without a text, {no_file:,} without a file, {repeated:,} repeated"
    )


# ---------------------------------------------------------------------------
# filter: the best hours go to protocol.parquet, the audio of the others goes
# ---------------------------------------------------------------------------


def select(
    seconds: np.ndarray, values: List[np.ndarray], better_high: List[bool], hours: float
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    The clips that make the best `hours`, as a mask, and what the choice came to.

    `values` are the criteria, in the order that settles a tie. A clip without a length
    or without one of the values is not kept. With one criterion the clips are taken
    from the best down. With several a clip is as good as the worse of its ranks, the
    rank of a value being the share of the seconds that are strictly better than it.
    """
    usable = np.isfinite(seconds) & (seconds > 0)
    for column in values:
        usable &= np.isfinite(column)
    index = np.flatnonzero(usable)
    length = seconds[index].astype(np.float64)
    # how bad a value is: the lower the better, whatever the criterion
    bad = [
        (-column[index] if high else column[index]).astype(np.float64)
        for column, high in zip(values, better_high)
    ]
    score = np.zeros(len(index))
    for column in bad:
        order = np.argsort(column, kind="stable")
        before = np.concatenate([[0.0], np.cumsum(length[order])])
        first = np.searchsorted(column[order], column, side="left")
        score = np.maximum(score, before[first] / max(length.sum(), 1e-9))
    # the score, then the criteria in their order, then the order of the clips
    order = np.lexsort((np.arange(len(index)), *bad[::-1], score))
    count = int(np.searchsorted(np.cumsum(length[order]), hours * 3600, side="right"))
    kept = index[order[:count]]
    mask = np.zeros(len(seconds), dtype=bool)
    mask[kept] = True
    report: Dict[str, Any] = {
        "clips": int(len(seconds)),
        "clips_without_a_value": int(len(seconds) - len(index)),
        "hours": round(float(np.nansum(seconds)) / 3600, 2),
        "kept_clips": int(count),
        "kept_hours": round(float(seconds[kept].sum()) / 3600, 2),
        "limits": [
            (
                float(column[kept].min() if high else column[kept].max())
                if count
                else None
            )
            for column, high in zip(values, better_high)
        ],
    }
    return mask, report


def filter_clips(lang: str, out_dir: Path, hours: float) -> None:
    table = pq.read_table(out_dir / "candidates.parquet")
    paths = table.column("path").to_pylist()
    strangers = [p for p in paths if not PATH_RE.match(p)]
    if strangers:
        raise SystemExit(f"filter: {strangers[0]!r} is not the path of a clip")
    seconds = table.column("source_duration").to_numpy(zero_copy_only=False)
    seconds = seconds.astype(np.float64)
    criteria = CRITERIA[lang]
    names = [name for name, _ in criteria]
    if hours > 0:
        values = [
            table.column(name).to_numpy(zero_copy_only=False).astype(np.float64)
            for name in names
        ]
        mask, report = select(seconds, values, [high for _, high in criteria], hours)
    else:  # everything
        mask = np.ones(len(paths), dtype=bool)
        report = {
            "clips": len(paths),
            "hours": round(float(np.nansum(seconds)) / 3600, 2),
            "kept_clips": len(paths),
            "kept_hours": round(float(np.nansum(seconds)) / 3600, 2),
            "limits": [None] * len(names),
        }
    if not mask.any():
        raise SystemExit("filter: no clip is kept")

    kept = table.filter(pa.array(mask))
    tmp = out_dir / "protocol.parquet.tmp"
    pq.write_table(kept, tmp, compression="zstd")
    tmp.replace(out_dir / "protocol.parquet")

    deleted = 0
    for path, keep in zip(paths, mask):
        if not keep:
            file = out_dir / "audio" / f"{path}{AUDIO_SUFFIX}"
            if file.exists():
                file.unlink()
                deleted += 1
    report = {
        "lang": lang,
        "hours_asked": hours,
        "criteria": [
            {"column": name, "better": "higher" if high else "lower", "limit": limit}
            for (name, high), limit in zip(criteria, report.pop("limits"))
        ],
        **report,
        "audio_files_deleted": deleted,
    }
    tmp = out_dir / "filter.json.tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=1)
    tmp.replace(out_dir / "filter.json")  # the selection is done from here on
    limits = ", ".join(
        f"{c['column']} {'>=' if c['better'] == 'higher' else '<='} {c['limit']:.3f}"
        for c in report["criteria"]
        if c["limit"] is not None
    )
    log(
        f"filter: {report['kept_clips']:,} of {report['clips']:,} clips kept, "
        f"{report['kept_hours']:.1f} of {report['hours']:.1f} h"
        + (f" ({limits})" if limits else "")
        + f"; {deleted:,} audio files deleted"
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
    p.add_argument("lang", choices=sorted(FOLDERS), help="language code")
    p.add_argument("-o", "--root", required=True, help="output: `{root}/{lang}`")
    p.add_argument("--aligner-root", help="checkout that holds aligners/seamless")
    p.add_argument("--gpu", type=int, default=0, help="the one GPU the run uses")
    p.add_argument(
        "--hours",
        type=float,
        help="hours that `filter` keeps (fi: 500, sv: 2500); 0 keeps everything",
    )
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
    hours = HOURS[args.lang] if args.hours is None else args.hours
    if hours < 0:
        raise SystemExit("--hours cannot be negative")
    missing = missing_modules()
    if missing and {"process", "verify"} & set(steps):
        raise SystemExit(
            f"{sys.executable} has no {', '.join(missing)}: this is not the conda env "
            "of the data pipeline"
        )

    out_dir = Path(args.root) / args.lang
    if verified(out_dir) and not (out_dir / "audio").is_dir():
        log(f"{args.lang}: done, see {out_dir}; delete the directory to redo it")
        return
    merged = (out_dir / "meta.json").exists()
    revision, shards = language_shards(args.lang, out_dir)
    log(
        f"{args.lang}: {REPO} at {revision[:12]}, {len(shards)} train shards, "
        f"{sum(s.size for s in shards) / GIB:.1f} GiB -> {out_dir}"
    )

    t0 = time.perf_counter()
    filtered = (out_dir / "filter.json").exists()
    if "fetch" in steps and not merged and not filtered:
        fetch(out_dir, revision, shards, max(1, min(args.jobs, args.threads)))
    if "protocol" in steps and not (out_dir / "candidates.parquet").exists():
        candidates(args.lang, out_dir, shards)
    if "filter" in steps and not merged:
        if filtered:
            with open(out_dir / "filter.json") as f:
                done = json.load(f)
            log(
                f"filter: done before, {done['kept_hours']:.1f} h kept "
                f"(asked for {done['hours_asked']:g})"
            )
        else:
            filter_clips(args.lang, out_dir, hours)
    if "process" in steps and not merged:
        if not (out_dir / "filter.json").exists():
            raise SystemExit("process: run the filter step first (--hours 0 keeps all)")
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
