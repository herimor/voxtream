"""
CML-TTS (`ylacombe/cml-tts`: read speech from LibriVox audiobooks in seven European
languages), the `train` split of one language from the download to the training arrays:

    python -m voxtream.utils.dataset.corpora.cml_tts pl -o /data/cml-tts \
        --aligner-root /path/to/forced-aligners-bench --gpu 0

does for a language of this dataset what `common_voice.py` does for a Common Voice
language and leaves, in `/data/cml-tts/pl`,

    protocol.parquet  metadata.parquet  alignment.parquet  spk_emb.npy  mimi_codes.npy
    dropped.parquet  meta.json  summary.json  verify.json  listing.json

The steps are those of `common_voice.py`: `fetch` (the shards are downloaded and
unpacked, `--jobs` at a time, a shard deleted as soon as it is unpacked), `protocol`,
`process` (`utterance_pipeline.py`), `merge`, `verify` (`utterance_check.py`) and
`clean` (the audio is deleted, only after `verify` has passed). Each one is skipped when
its result is there, so a run that stopped is continued by running the same command
again. `--steps fetch,protocol` stops before the GPU is needed, `--keep-audio` leaves
the last step out.

The repository is public (CC BY 4.0) and is read without a token, at the revision it had
when the run of the language began (`listing.json` keeps it). A language is a folder of
Parquet shards, `polish/train-00000-of-00012-e5cf3a9ceb8d8a0e.parquet`, with the audio
inside: a row is a clip of up to 22 s as mono 16-bit WAV at 24 kHz, its `text` (the
passage of the book, with punctuation and without digits) and its `speaker_id`. Only
the `train` shards are read. The audio is not compressed in the shards and takes their
size again once it is unpacked.

    language  code  shards  GiB    clips
    Polish    pl        12    6.9   18,719
    Portuguese pt       42   12.3   34,265
    Italian   it        61   18.9   50,345
    Spanish   es       203   65.5  168,524
    Dutch     nl       373  119.9  309,785
    French    fr       130   41.9  107,598
    German    de       739  256.8  608,296

A clip is named by its file in the dataset, `{speaker}_{book}_{passage}-{segment}`, and
its protocol path is `{shard}/{name}`. The protocol keeps the speaker as `speaker`,
`num_words`, and `levenshtein`: the similarity, from 0 to 1, of the text and of what a
wav2vec recognizer heard, which the authors of the dataset computed. Nothing is filtered
on it here. `source_duration` is the length of the file: the `duration` of the dataset
is 8.8 % longer than the audio (it counts the 24 kHz samples at 22.05 kHz), and so are
the hours of its card.

CPU use is bounded by `--threads` (10) the way it is in `common_voice.py`.
"""

import argparse
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import time
import wave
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

REPO = "ylacombe/cml-tts"
STEPS = ("fetch", "protocol", "process", "merge", "verify", "clean")
SPLIT = "train"
AUDIO_SUFFIX = ".wav"
# the folder of a language in the repository
FOLDERS = {
    "de": "german",
    "es": "spanish",
    "fr": "french",
    "it": "italian",
    "nl": "dutch",
    "pl": "polish",
    "pt": "portuguese",
}
# unpacked audio over the size of its shards (1.03 for a Polish shard)
UNPACKED = 1.1

SHARD_RE = re.compile(r"^([a-z]+)/(train-\d{5}-of-\d{5}(?:-[0-9a-f]{1,32})?)\.parquet$")
# the file name of a clip in a shard; it names the file of the clip here as well
NAME_RE = re.compile(r"^([0-9A-Za-z_-]{1,64})\.wav$")
SPEAKER_RE = re.compile(r"^[0-9A-Za-z_-]{1,64}$")

# packages of the pipeline that an environment made for the model alone does not have;
# without them every utterance of a run is dropped at the word alignment
PIPELINE_MODULES = ("espeakng_loader", "uroman", "resampy", "loguru", "overrides")

# what is read of a shard; `wav_filesize`, `transcript_wav2vec` and `duration` are not
SHARD_COLUMNS = ["audio", "text", "levenshtein", "num_words", "speaker_id"]
PROTOCOL_SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("lang", pa.string()),
        ("split", pa.string()),
        ("speaker", pa.string()),
        ("source_duration", pa.float32()),
        ("levenshtein", pa.float32()),
        ("num_words", pa.int32()),
        ("text", pa.string()),
    ]
)
ROW_SCHEMA = pa.schema(
    [("id", pa.string())]
    + [f for f in PROTOCOL_SCHEMA if f.name not in ("path", "lang", "split")]
)


@dataclass(frozen=True)
class Shard:
    name: str  # {folder}/train-{index}-of-{count}-{hash}.parquet, as in the repository
    size: int

    @property
    def stem(self) -> str:
        return self.name.rsplit("/", 1)[-1][: -len(".parquet")]


def is_train_shard(name: str, lang: str) -> bool:
    match = SHARD_RE.match(name)
    return bool(match) and match.group(1) == FOLDERS[lang]


def remote_shards(lang: str) -> Tuple[str, List[Shard]]:
    """The revision of the repository and the `train` shards of a language."""
    from huggingface_hub import HfApi

    api = HfApi(token=False)
    revision = api.dataset_info(REPO).sha
    files = api.list_repo_tree(
        REPO, path_in_repo=FOLDERS[lang], repo_type="dataset", revision=revision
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
        raise SystemExit(f"{REPO} has no train shards in {FOLDERS[lang]}/")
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


def wav_seconds(data: bytes) -> Optional[float]:
    """The length of a PCM WAV by its header, None if the header cannot be read."""
    try:
        with wave.open(io.BytesIO(data)) as wav:
            return wav.getnframes() / wav.getframerate()
    except Exception:
        return None


def clip_row(
    clip_id: str, record: Dict[str, Any], seconds: Optional[float] = None
) -> Dict[str, Any]:
    """A protocol row out of a row of a shard, which is downloaded data."""

    def number(key: str) -> Optional[float]:
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if value == value else None  # no NaN

    text = record.get("text")
    speaker = record.get("speaker_id")
    if isinstance(speaker, bool) or not isinstance(speaker, (int, str)):
        speaker = ""
    speaker = str(speaker)
    words = number("num_words")
    return {
        "id": clip_id,
        "speaker": speaker if SPEAKER_RE.match(speaker) else "",
        "source_duration": seconds,
        "levenshtein": number("levenshtein"),
        "num_words": int(words) if words is not None and 0 <= words < 2**31 else None,
        "text": text.strip() if isinstance(text, str) else "",
    }


def unpack(archive: Path, target: Path) -> List[Dict[str, Any]]:
    """
    Unpack a shard: the WAV of its rows into `target`, the rest into rows.

    A row is taken only if the name of its audio is a plain file name and the audio is
    WAV; the file is written under that name, never under a path.
    """
    target.mkdir(parents=True, exist_ok=True)
    rows: Dict[str, Dict[str, Any]] = {}
    shard = pq.ParquetFile(archive)
    columns = [name for name in SHARD_COLUMNS if name in shard.schema_arrow.names]
    # a few rows at a time: a clip is up to a megabyte
    for batch in shard.iter_batches(batch_size=32, columns=columns):
        for record in batch.to_pylist():
            audio = record.get("audio")
            name = audio.get("path") if isinstance(audio, dict) else None
            data = audio.get("bytes") if isinstance(audio, dict) else None
            match = NAME_RE.match(name) if isinstance(name, str) else None
            if not match or not isinstance(data, bytes):
                continue
            if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
                continue
            clip_id = match.group(1)
            tmp = target / f"{clip_id}{AUDIO_SUFFIX}.tmp"
            tmp.write_bytes(data)
            tmp.replace(target / f"{clip_id}{AUDIO_SUFFIX}")
            rows[clip_id] = clip_row(clip_id, record, wav_seconds(data))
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
    need = UNPACKED * total + jobs * max(s.size for s in todo) + 20 * GIB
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
                "Run the command again, the shards that are unpacked are kept."
            ) from exc
    log(f"fetch: {clips:,} clips in {(time.perf_counter() - t0) / 60:.1f} min")


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------


def protocol(lang: str, out_dir: Path, shards: List[Shard]) -> None:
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
        f"protocol: {table.num_rows:,} clips, {hours:.1f} h, "
        f"{len(set(columns['speaker'])):,} speakers; left out: {no_text:,} without a "
        f"text, {no_file:,} without a file, {repeated:,} repeated"
    )


# ---------------------------------------------------------------------------
# process, verify
# ---------------------------------------------------------------------------


def missing_modules() -> List[str]:
    """The packages of the pipeline that this Python does not have."""
    return [m for m in PIPELINE_MODULES if importlib.util.find_spec(m) is None]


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
    if "fetch" in steps and not merged:
        fetch(out_dir, revision, shards, max(1, min(args.jobs, args.threads)))
    if "protocol" in steps and not (out_dir / "protocol.parquet").exists():
        protocol(args.lang, out_dir, shards)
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
