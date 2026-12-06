"""
Emilia (`amphion/Emilia-Dataset`, the `Emilia` part), one language at a time, from the
download to the training arrays:

    python -m voxtream.utils.dataset.corpora.emilia ko -o /data/emilia \
        --aligner-root /path/to/forced-aligners-bench --gpu 0

does for Korean what `common_voice.py` does for a Common Voice language and leaves, in
`/data/emilia/ko`,

    protocol.parquet  metadata.parquet  alignment.parquet  spk_emb.npy  mimi_codes.npy
    dropped.parquet  meta.json  summary.json  verify.json  listing.json

The steps are those of `common_voice.py`: `fetch` (the shards of the language are
downloaded and unpacked, `--jobs` at a time, a shard deleted as soon as it is unpacked),
`protocol`, `process` (`utterance_pipeline.py`), `merge`, `verify`
(`utterance_check.py`) and `clean` (the audio is deleted, only after `verify` has
passed). Each one is skipped when its result is there, so a run that stopped is
continued by running the same command again. `--steps fetch,protocol` stops before the
GPU is needed, `--keep-audio` leaves the last step out.

The repository is gated: accept its terms on the Hugging Face page and log in
(`hf auth login`, or `HF_TOKEN`). The `Emilia` part is CC BY-NC. A language is a folder
of WebDataset shards, `Emilia/KO/KO-B000000.tar` (Korean: 40 shards, 4.7 GiB, about 200
hours). A clip is `{id}.mp3` (24 kHz mono) and `{id}.json`: `text` (an automatic
transcript), `speaker`, `duration`, `dnsmos`. The protocol path of a clip is
`{shard}/{id}`, as `KO-B000000/KO_B00000_S00000_W000000`, and the protocol keeps
`speaker`, `dnsmos` and the duration Emilia gives as `source_duration`.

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

import pyarrow as pa
import pyarrow.parquet as pq

from voxtream.utils.dataset.corpora.common_voice import (
    GIB,
    RETRIES,
    STEPS,
    clean,
    log,
    pipeline_command,
    run,
    verified,
)

REPO = "amphion/Emilia-Dataset"
PART = "Emilia"
AUDIO_SUFFIX = ".mp3"

# language of the data plan -> folder of the repository
FOLDERS: Dict[str, str] = {
    "cmn": "ZH",
    "de": "DE",
    "en": "EN",
    "fr": "FR",
    "ja": "JA",
    "ko": "KO",
}

SHARD_RE = re.compile(r"^Emilia/([A-Z]{2})/([A-Z]{2}-B\d{6})\.tar$")
# a clip of a shard; anything with a directory in its name is not one
MEMBER_RE = re.compile(r"^([0-9A-Za-z_-]{1,64})\.(mp3|json)$")

PROTOCOL_SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("lang", pa.string()),
        ("split", pa.string()),
        ("speaker", pa.string()),
        ("dnsmos", pa.float32()),
        ("source_duration", pa.float32()),
        ("text", pa.string()),
    ]
)
SHARD_SCHEMA = pa.schema(
    [("id", pa.string())]
    + [f for f in PROTOCOL_SCHEMA if f.name not in ("path", "lang", "split")]
)


@dataclass(frozen=True)
class Shard:
    name: str  # Emilia/{folder}/{folder}-B{index}.tar, as in the repository
    size: int

    @property
    def stem(self) -> str:
        return self.name.rsplit("/", 1)[-1][: -len(".tar")]


def remote_shards(folder: str) -> List[Shard]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_tree(
        REPO, path_in_repo=f"{PART}/{folder}", repo_type="dataset"
    )
    shards = [
        Shard(file.path, int(getattr(file, "size", 0) or 0))
        for file in files
        if SHARD_RE.match(file.path)
    ]
    return sorted(shards, key=lambda s: s.name)


def language_shards(lang: str, lang_dir: Path) -> List[Shard]:
    """
    The shards of a language. The list is kept in `listing.json`, so every step of a
    run - and the rerun after a stop - works on the same shards.
    """
    listing = lang_dir / "listing.json"
    if listing.exists():
        with open(listing) as f:
            return [Shard(**entry) for entry in json.load(f)["shards"]]
    shards = remote_shards(FOLDERS[lang])
    if not shards:
        raise SystemExit(f"{REPO} has no shards in {PART}/{FOLDERS[lang]}")
    lang_dir.mkdir(parents=True, exist_ok=True)
    with open(listing, "w") as f:
        json.dump({"repo": REPO, "shards": [asdict(s) for s in shards]}, f, indent=1)
    return shards


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------


def clip_row(clip_id: str, record: Dict[str, Any]) -> Dict[str, Any]:
    """An Emilia row out of a clip's json, which is downloaded data."""

    def text(key: str) -> str:
        value = record.get(key)
        return value.strip() if isinstance(value, str) else ""

    def number(key: str) -> Optional[float]:
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if value == value else None  # no NaN

    return {
        "id": clip_id,
        "speaker": text("speaker"),
        "dnsmos": number("dnsmos"),
        "source_duration": number("duration"),
        "text": text("text"),
    }


def unpack(archive: Path, target: Path) -> List[Dict[str, Any]]:
    """
    Unpack a shard: its mp3 files into `target`, its json files into rows.

    Nothing is extracted by the name the archive gives it: a member is taken only if
    its name is `{id}.mp3` or `{id}.json` without a directory, and the file is written
    under that id.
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


def fetch_shard(job: Tuple[str, str]) -> Tuple[str, int]:
    """Download one shard, unpack it, write its rows, delete it."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
    name, root = job
    lang_dir = Path(root)
    stem = Shard(name, 0).stem
    marker = lang_dir / "fetch" / f"{stem}.parquet"
    archive = lang_dir / "raw" / name
    for attempt in range(RETRIES):
        try:
            hf_hub_download(REPO, name, repo_type="dataset", local_dir=lang_dir / "raw")
            rows = unpack(archive, lang_dir / "audio" / stem)
            break
        except Exception as exc:
            refused = getattr(getattr(exc, "response", None), "status_code", 0)
            if attempt == RETRIES - 1 or refused in (401, 403):
                raise
            # a broken connection or a truncated archive: the shard is fetched again
            archive.unlink(missing_ok=True)
            time.sleep(30 * (attempt + 1))
    marker.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=SHARD_SCHEMA)
    tmp = Path(str(marker) + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(marker)  # the shard is unpacked from here on
    archive.unlink(missing_ok=True)
    return name, len(rows)


def fetch(lang_dir: Path, shards: List[Shard], jobs: int) -> None:
    todo = [
        s for s in shards if not (lang_dir / "fetch" / f"{s.stem}.parquet").exists()
    ]
    if not todo:
        log(f"fetch: all {len(shards)} shards are unpacked")
        return
    total = sum(s.size for s in todo)
    # the audio once, the shards in flight, and room for the output
    need = 1.05 * total + jobs * max(s.size for s in todo) + 20 * GIB
    lang_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(lang_dir).free
    if free < need:
        raise SystemExit(
            f"fetch needs about {need / GIB:.0f} GiB and {lang_dir} has "
            f"{free / GIB:.0f} GiB free"
        )
    log(
        f"fetch: {len(todo)} of {len(shards)} shards, {total / GIB:.1f} GiB, "
        f"{jobs} at a time"
    )
    size = {s.name: s.size for s in todo}
    done, clips, t0 = 0, 0, time.perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        futures = [pool.submit(fetch_shard, (s.name, str(lang_dir))) for s in todo]
        try:
            for n, future in enumerate(as_completed(futures), 1):
                name, count = future.result()
                done += size[name]
                clips += count
                rate = done / 2**20 / max(time.perf_counter() - t0, 1e-9)
                log(
                    f"  [{n}/{len(todo)}] {name}: {count:,} clips; "
                    f"{done / GIB:.1f}/{total / GIB:.1f} GiB, {rate:.0f} MiB/s"
                )
        except BaseException as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise SystemExit(
                f"fetch failed: {type(exc).__name__}: {exc}\n"
                f"If access was refused: accept the terms of {REPO} on its Hugging "
                "Face page and log in (`hf auth login`). Otherwise run the command "
                "again, the shards that are unpacked are kept."
            ) from exc
    log(f"fetch: {clips:,} clips in {(time.perf_counter() - t0) / 60:.1f} min")


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------


def protocol(lang: str, lang_dir: Path, shards: List[Shard]) -> None:
    out_path = lang_dir / "protocol.parquet"
    columns: Dict[str, List[Any]] = {name: [] for name in PROTOCOL_SCHEMA.names}
    seen = set()
    no_text = no_file = repeated = 0
    for shard in shards:
        marker = lang_dir / "fetch" / f"{shard.stem}.parquet"
        if not marker.exists():
            raise SystemExit(f"{shard.name} is not unpacked; run the fetch step first")
        folder = lang_dir / "audio" / shard.stem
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
                columns["split"].append("train")
                for name in SHARD_SCHEMA.names[1:]:
                    columns[name].append(row[name])
    table = pa.table(columns, schema=PROTOCOL_SCHEMA)
    if not table.num_rows:
        raise SystemExit(f"no clip of {lang!r} has both a transcript and a file")
    tmp = Path(str(out_path) + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_path)
    hours = sum(d or 0.0 for d in columns["source_duration"]) / 3600
    log(
        f"protocol: {table.num_rows:,} clips, {hours:.1f} h, "
        f"{len(set(columns['speaker'])):,} speakers; left out: {no_text:,} without "
        f"a transcript, {no_file:,} without a file, {repeated:,} repeated"
    )


# ---------------------------------------------------------------------------
# process, verify
# ---------------------------------------------------------------------------


def process(lang_dir: Path, args) -> None:
    workers = max(1, args.threads // args.procs - 1)
    run(
        "process",
        pipeline_command(lang_dir)
        + ["-a", str(lang_dir / "audio"), "--audio-suffix", AUDIO_SUFFIX]
        + ["--aligner-root", args.aligner_root, "--gpus", str(args.gpu)]
        + ["--procs-per-gpu", str(args.procs), "-nw", str(workers), "--threads", "1"],
    )


def verify(lang_dir: Path, args) -> None:
    run(
        "verify",
        [sys.executable, "-m", "voxtream.utils.dataset.pipeline.utterance_check"]
        + ["-m", str(lang_dir / "protocol.parquet"), "-o", str(lang_dir)]
        + ["-a", str(lang_dir / "audio"), "--audio-suffix", AUDIO_SUFFIX]
        + ["--gpu", str(args.gpu), "-n", str(args.verify_samples)],
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("lang", help="language code: " + ", ".join(FOLDERS))
    p.add_argument("-o", "--root", required=True, help="output: `{root}/{lang}`")
    p.add_argument("--aligner-root", help="checkout that holds aligners/seamless")
    p.add_argument("--gpu", type=int, default=0, help="the one GPU the run uses")
    p.add_argument("--threads", type=int, default=8, help="CPU threads of the run")
    p.add_argument("--procs", type=int, default=2, help="pipeline processes on the GPU")
    p.add_argument("--jobs", type=int, default=8, help="shards fetched at a time")
    p.add_argument("--steps", default=",".join(STEPS), help="comma-separated")
    p.add_argument("--keep-audio", action="store_true", help="do not run `clean`")
    p.add_argument("--verify-samples", type=int, default=100)
    args = p.parse_args()

    if args.lang not in FOLDERS:
        raise SystemExit(
            f"unknown language {args.lang!r}; Emilia has {', '.join(FOLDERS)}"
        )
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

    lang_dir = Path(args.root) / args.lang
    if verified(lang_dir) and not (lang_dir / "audio").is_dir():
        log(f"{args.lang}: done, see {lang_dir}; delete the directory to redo it")
        return
    merged = (lang_dir / "meta.json").exists()
    shards = language_shards(args.lang, lang_dir)
    log(
        f"{args.lang}: {PART}/{FOLDERS[args.lang]}, {len(shards)} shards, "
        f"{sum(s.size for s in shards) / GIB:.1f} GiB -> {lang_dir}"
    )

    t0 = time.perf_counter()
    if "fetch" in steps and not merged:
        fetch(lang_dir, shards, max(1, min(args.jobs, args.threads)))
    if "protocol" in steps and not (lang_dir / "protocol.parquet").exists():
        protocol(args.lang, lang_dir, shards)
    if "process" in steps and not merged:
        process(lang_dir, args)
    if "merge" in steps and not merged:
        run("merge", pipeline_command(lang_dir) + ["--merge"])
    if "verify" in steps and not verified(lang_dir):
        verify(lang_dir, args)
    if "clean" in steps:
        clean(lang_dir)
    log(f"{args.lang}: {', '.join(steps)} in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
