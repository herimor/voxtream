"""
KazakhTTS2 (`issai/KazakhTTS`: five professional narrators reading news and books in
Kazakh, 271 hours), a sample of every speaker from the download to the training arrays:

    python -m voxtream.utils.dataset.corpora.kazakh_tts -o /data/kazakh-tts \
        --aligner-root /path/to/forced-aligners-bench --gpu 0

leaves, in `/data/kazakh-tts/kk`, what `common_voice.py` leaves for a language,

    protocol.parquet  metadata.parquet  alignment.parquet  spk_emb.npy  mimi_codes.npy
    dropped.parquet  meta.json  summary.json  verify.json  listing.json
    candidates.parquet  sample.json  unpack.json

The steps:

    fetch     the six parts of the archive are downloaded (33 GiB) and kept until
              `unpack`
    protocol  the archive is read through once: every clip with a transcript, its
              speaker and its length go to `candidates.parquet`
    sample    up to `--hours` (10) of every speaker, drawn at random with `--seed`, go
              to `protocol.parquet`; `sample.json` says what each speaker had and got
    unpack    the archive is read through again, the audio of those clips is written
              and the parts are deleted
    process   `utterance_pipeline.py`
    merge, verify (`utterance_check.py`), clean (the audio is deleted, only after
              `verify` has passed)

Each one is skipped when its result is there, so a run that stopped is continued by
running the same command again. `--keep-audio` leaves the last step out.

The sample is random because the clips have no measure of quality to rank them by: the
clips of a speaker are put in an order that depends on `--seed` alone and taken until
the next one would pass the hours. The hours are those of the files. `--hours 0` takes
every clip.

More of a speaker is taken by a second run, into a folder of its own: `--after-hours 10
--name kk-2` leaves out the clips that a run of 10 hours with the same seed took - the
order of the clips is the same, and the draw starts where that one stopped - and
writes to `{root}/kk-2`. The two outputs are parts of one language, and no clip is in
both.

The repository is public and is read without a token, at the revision it had when the
run began (`listing.json` keeps it). The archive, `ISSAI_KazakhTTS2.tar.gz`, is split
into six parts that are read as one stream; it holds, for each of the speakers `F1`,
`F2`, `F3` and `M2`, `Transcripts/{id}.txt` and `Audio/{id}.wav`, and for `M1` the same
two folders under `Book`, `News` and `Wiki`. The audio is mono, 16 bit, 22.05 kHz. The
speakers have 36, 26, 48, 103 and 58 hours (`F1`, `F2`, `F3`, `M1`, `M2`). The
transcripts have capitals and punctuation, and numbers written out. The protocol path
of a clip is `{speaker}/{id}`, and the protocol keeps `speaker`, `category` (`Book`,
`News` or `Wiki` for `M1`, empty for the others) and the length of the file as
`source_duration`. The first corpus of the repository, `ISSAI_KazakhTTS.tar.gz`, is not
read: its two speakers, `F1` and `M1`, are in the second with the same clips.

CPU use is bounded by `--threads` (10) the way it is in `common_voice.py`.
"""

import argparse
import io
import json
import random
import re
import shutil
import sys
import tarfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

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

REPO = "issai/KazakhTTS"
STEPS = (
    "fetch",
    "protocol",
    "sample",
    "unpack",
    "process",
    "merge",
    "verify",
    "clean",
)
LANG = "kk"
SPLIT = "train"
AUDIO_SUFFIX = ".wav"
# hours taken of a speaker
HOURS = 10.0
# a clip of the corpus is a sentence or a few
MAX_SECONDS = 120.0

# a part of the archive in the repository; the parts are one gzip stream, in this order
PART_RE = re.compile(
    r"^ISSAI_KazakhTTS2_by_parts/ISSAI_KazakhTTS2\.tar\.gz\.part[a-z]{2}$"
)
# a clip in the archive: {root}/{speaker}/Transcripts/{id}.txt and .../Audio/{id}.wav,
# for one speaker with a folder in between: {root}/M1/{Book,News,Wiki}/Audio/{id}.wav.
# An id may have a Cyrillic letter (`wiki_9madeniettau2-bolіm3_15`), never a separator.
MEMBER_RE = re.compile(
    r"^[0-9A-Za-z_]{1,64}/([0-9A-Za-z_]{1,32})/(?:([0-9A-Za-z_]{1,32})/)?"
    r"(Transcripts|Audio)/([\w-]{1,96})\.(txt|wav)$"
)
PATH_RE = re.compile(r"^[0-9A-Za-z_]{1,32}/[\w-]{1,96}$")

PROTOCOL_SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("lang", pa.string()),
        ("split", pa.string()),
        ("speaker", pa.string()),
        ("category", pa.string()),
        ("source_duration", pa.float32()),
        ("text", pa.string()),
    ]
)


class Parts(io.RawIOBase):
    """Files read one after another, as one stream."""

    def __init__(self, paths: List[Path]):
        super().__init__()
        self.paths = list(paths)
        self.file: Optional[io.BufferedReader] = None

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while True:
            if self.file is None:
                if not self.paths:
                    return 0
                self.file = open(self.paths.pop(0), "rb")
            count = self.file.readinto(buffer)
            if count:
                return count
            self.file.close()
            self.file = None

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None
        super().close()


def members(parts: List[Path]) -> Iterator[Tuple[tarfile.TarFile, tarfile.TarInfo]]:
    """The members of the archive, read as a stream from its parts."""
    stream = io.BufferedReader(Parts(parts), 1 << 22)
    try:
        with tarfile.open(fileobj=stream, mode="r|gz") as tar:
            for member in tar:
                yield tar, member
    finally:
        stream.close()


def wav_seconds(head: bytes, size: int) -> Optional[float]:
    """The length of a PCM WAV of `size` bytes by its first bytes, None if unknown."""
    try:
        with wave.open(io.BytesIO(head)) as wav:
            rate = wav.getframerate()
            frame = wav.getnchannels() * wav.getsampwidth()
            # the header may promise more than the file has
            frames = min(wav.getnframes(), max(size - 44, 0) // frame)
            seconds = frames / rate
    except Exception:
        return None
    return seconds if 0 < seconds <= MAX_SECONDS else None


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------


def remote_parts() -> Tuple[str, List[Dict[str, Any]]]:
    """The revision of the repository and the parts of the archive, in their order."""
    from huggingface_hub import HfApi

    api = HfApi(token=False)
    revision = api.dataset_info(REPO).sha
    files = api.list_repo_tree(
        REPO,
        path_in_repo="ISSAI_KazakhTTS2_by_parts",
        repo_type="dataset",
        revision=revision,
    )
    parts = [
        {"name": file.path, "size": int(getattr(file, "size", 0) or 0)}
        for file in files
        if PART_RE.match(file.path)
    ]
    return revision, sorted(parts, key=lambda part: part["name"])


def archive_parts(out_dir: Path) -> Tuple[str, List[Dict[str, Any]]]:
    """
    The revision and the parts of the run. They are kept in `listing.json`, so every
    step of a run - and the rerun after a stop - works on the same files.
    """
    listing = out_dir / "listing.json"
    if listing.exists():
        with open(listing) as f:
            saved = json.load(f)
        strangers = [p["name"] for p in saved["parts"] if not PART_RE.match(p["name"])]
        if strangers:
            raise SystemExit(
                f"{listing} names {strangers[0]}, not a part of the archive"
            )
        return saved["revision"], saved["parts"]
    revision, parts = remote_parts()
    if not parts:
        raise SystemExit(f"{REPO} has no parts of ISSAI_KazakhTTS2.tar.gz")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(listing, "w") as f:
        json.dump({"repo": REPO, "revision": revision, "parts": parts}, f, indent=1)
    return revision, parts


def part_paths(out_dir: Path, parts: List[Dict[str, Any]]) -> List[Path]:
    return [out_dir / "raw" / part["name"] for part in parts]


def fetch_part(job: Tuple[str, str, str]) -> str:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
    name, revision, root = job
    for attempt in range(RETRIES):
        try:
            hf_hub_download(
                REPO,
                name,
                repo_type="dataset",
                revision=revision,
                local_dir=Path(root) / "raw",
                token=False,
            )
            break
        except Exception as exc:
            refused = getattr(getattr(exc, "response", None), "status_code", 0)
            if attempt == RETRIES - 1 or refused in (401, 403, 404):
                raise
            time.sleep(300 if refused == 429 else 30 * (attempt + 1))
    return name


def fetch(out_dir: Path, revision: str, parts: List[Dict[str, Any]], jobs: int) -> None:
    todo = [
        part
        for part, path in zip(parts, part_paths(out_dir, parts))
        if not path.exists() or path.stat().st_size != part["size"]
    ]
    if not todo:
        log(f"fetch: all {len(parts)} parts are here")
        return
    total = sum(part["size"] for part in todo)
    # the parts stay until `unpack`; then the audio of the sample, and the output
    need = total + 30 * GIB
    out_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    if free < need:
        raise SystemExit(
            f"fetch needs about {need / GIB:.0f} GiB and {out_dir} has "
            f"{free / GIB:.0f} GiB free"
        )
    log(f"fetch: {len(todo)} of {len(parts)} parts, {total / GIB:.1f} GiB")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(min(jobs, len(todo))) as pool:
        try:
            for name in pool.map(
                fetch_part, [(part["name"], revision, str(out_dir)) for part in todo]
            ):
                log(f"  {name}")
        except Exception as exc:
            raise SystemExit(
                f"fetch failed: {type(exc).__name__}: {exc}\n"
                "Run the command again, the parts that are here are kept."
            ) from exc
    minutes = (time.perf_counter() - t0) / 60
    log(f"fetch: {total / GIB:.1f} GiB in {minutes:.1f} min")


# ---------------------------------------------------------------------------
# protocol: every clip, in candidates.parquet
# ---------------------------------------------------------------------------


def candidates(out_dir: Path, parts: List[Path]) -> None:
    """Read the archive through: the transcript and the length of every clip."""
    texts: Dict[Tuple[str, str], str] = {}
    seconds: Dict[Tuple[str, str], Optional[float]] = {}
    categories: Dict[Tuple[str, str], str] = {}
    t0 = time.perf_counter()
    for tar, member in members(parts):
        match = MEMBER_RE.match(member.name)
        if match is None or not member.isfile():
            continue
        speaker, category, folder, clip_id, kind = match.groups()
        source = tar.extractfile(member)
        if source is None:
            continue
        if (folder, kind) == ("Transcripts", "txt"):
            text = source.read(1 << 16).decode("utf8", "replace")
            texts[(speaker, clip_id)] = " ".join(text.split())
        elif (folder, kind) == ("Audio", "wav"):
            seconds[(speaker, clip_id)] = wav_seconds(source.read(4096), member.size)
            categories[(speaker, clip_id)] = category or ""
            if len(seconds) % 20000 == 0:
                log(f"  {len(seconds):,} clips read")
    columns: Dict[str, List[Any]] = {name: [] for name in PROTOCOL_SCHEMA.names}
    no_text = 0
    for speaker, clip_id in sorted(seconds):
        text = texts.get((speaker, clip_id), "")
        if not text:
            no_text += 1
            continue
        columns["path"].append(f"{speaker}/{clip_id}")
        columns["lang"].append(LANG)
        columns["split"].append(SPLIT)
        columns["speaker"].append(speaker)
        columns["category"].append(categories[(speaker, clip_id)])
        columns["source_duration"].append(seconds[(speaker, clip_id)])
        columns["text"].append(text)
    table = pa.table(columns, schema=PROTOCOL_SCHEMA)
    if not table.num_rows:
        raise SystemExit("the archive has no clip with a transcript")
    tmp = out_dir / "candidates.parquet.tmp"
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_dir / "candidates.parquet")
    hours = sum(d or 0.0 for d in columns["source_duration"]) / 3600
    log(
        f"protocol: {table.num_rows:,} clips of {len(set(columns['speaker']))} "
        f"speakers, {hours:.1f} h; {no_text:,} without a transcript, "
        f"{len(texts) - table.num_rows:,} transcripts without audio; "
        f"read in {(time.perf_counter() - t0) / 60:.1f} min"
    )


# ---------------------------------------------------------------------------
# sample: up to the hours of every speaker, in protocol.parquet
# ---------------------------------------------------------------------------


def draw(
    speaker: str,
    paths: List[str],
    seconds: List[Optional[float]],
    hours: float,
    seed: int,
    after: float = 0.0,
) -> List[str]:
    """
    The clips of one speaker that are taken: in an order that depends on the seed, the
    speaker and their paths alone, until the next one would pass `hours`. A clip
    without a length is not taken.

    `after` is the hours of an earlier draw with the same seed: its clips, the first of
    the order until the next one would pass `after`, are left out, and this draw goes on
    from there.
    """
    known = sorted((path, s) for path, s in zip(paths, seconds) if s)
    random.Random(f"{seed}:{speaker}").shuffle(known)
    first, earlier = 0, 0.0
    while after > 0 and first < len(known):
        if earlier + known[first][1] > after * 3600:
            break
        earlier += known[first][1]
        first += 1
    known = known[first:]
    if hours <= 0:
        return sorted(path for path, _ in known)
    taken, total = [], 0.0
    for path, length in known:
        if total + length > hours * 3600:
            break
        taken.append(path)
        total += length
    return sorted(taken)


def sample(out_dir: Path, hours: float, seed: int, after: float = 0.0) -> None:
    table = pq.read_table(out_dir / "candidates.parquet")
    rows = table.to_pylist()
    strangers = [row["path"] for row in rows if not PATH_RE.match(row["path"])]
    if strangers:
        raise SystemExit(f"sample: {strangers[0]!r} is not the path of a clip")
    by_speaker: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_speaker.setdefault(row["speaker"], []).append(row)
    taken = set()
    report: Dict[str, Any] = {
        "hours_asked": hours,
        "after_hours": after,
        "seed": seed,
        "speakers": {},
    }
    for speaker in sorted(by_speaker):
        clips = by_speaker[speaker]
        length = {row["path"]: row["source_duration"] or 0.0 for row in clips}
        chosen = draw(speaker, list(length), list(length.values()), hours, seed, after)
        taken.update(chosen)
        report["speakers"][speaker] = {
            "clips": len(clips),
            "hours": round(sum(length.values()) / 3600, 2),
            "taken_clips": len(chosen),
            "taken_hours": round(sum(length[path] for path in chosen) / 3600, 2),
        }
    if not taken:
        raise SystemExit("sample: no clip is taken")
    keep = pa.array([row["path"] in taken for row in rows])
    tmp = out_dir / "protocol.parquet.tmp"
    pq.write_table(table.filter(keep), tmp, compression="zstd")
    tmp.replace(out_dir / "protocol.parquet")
    tmp = out_dir / "sample.json.tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=1)
    tmp.replace(out_dir / "sample.json")  # the sample is drawn from here on
    log(
        "sample: "
        + ", ".join(
            f"{speaker} {s['taken_hours']:.1f} of {s['hours']:.1f} h"
            for speaker, s in report["speakers"].items()
        )
    )


# ---------------------------------------------------------------------------
# unpack: the audio of the sample
# ---------------------------------------------------------------------------


def unpack(out_dir: Path, parts: List[Path]) -> None:
    table = pq.read_table(out_dir / "protocol.parquet")
    paths = table.column("path").to_pylist()
    strangers = [path for path in paths if not PATH_RE.match(path)]
    if strangers:
        raise SystemExit(f"unpack: {strangers[0]!r} is not the path of a clip")
    missing = [str(part) for part in parts if not part.exists()]
    if missing:
        raise SystemExit(f"unpack: {missing[0]} is not here; run fetch again")
    wanted = set(paths)
    written = set()
    log(f"unpack: {len(wanted):,} clips")
    for tar, member in members(parts):
        match = MEMBER_RE.match(member.name)
        if match is None or not member.isfile():
            continue
        speaker, _, folder, clip_id, kind = match.groups()
        path = f"{speaker}/{clip_id}"
        if (folder, kind) != ("Audio", "wav") or path not in wanted:
            continue
        source = tar.extractfile(member)
        if source is None:
            continue
        target = out_dir / "audio" / f"{path}{AUDIO_SUFFIX}"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        with open(tmp, "wb") as f:
            shutil.copyfileobj(source, f, 1 << 20)
        tmp.replace(target)
        written.add(path)
        if len(written) == len(wanted):
            break  # the rest of the archive is not needed
    lost = len(wanted) - len(written)
    if lost:
        keep = pa.array([path in written for path in paths])
        tmp = out_dir / "protocol.parquet.tmp"
        pq.write_table(table.filter(keep), tmp, compression="zstd")
        tmp.replace(out_dir / "protocol.parquet")
    if not written:
        raise SystemExit("unpack: no clip has audio")
    tmp = out_dir / "unpack.json.tmp"
    with open(tmp, "w") as f:
        json.dump({"clips": len(written), "without_audio": lost}, f)
    tmp.replace(out_dir / "unpack.json")  # the audio is unpacked from here on
    shutil.rmtree(out_dir / "raw", ignore_errors=True)
    log(f"unpack: {len(written):,} clips written; the parts are deleted")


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
    p.add_argument(
        "--hours", type=float, default=HOURS, help="hours of a speaker; 0 takes all"
    )
    p.add_argument("--seed", type=int, default=0, help="of the sample")
    p.add_argument(
        "--after-hours",
        type=float,
        default=0.0,
        help="hours of a speaker that an earlier run with this seed took: left out",
    )
    p.add_argument("--name", default=LANG, help="folder of the output under the root")
    p.add_argument("--threads", type=int, default=10, help="CPU threads of the run")
    p.add_argument("--procs", type=int, default=2, help="pipeline processes on the GPU")
    p.add_argument("--jobs", type=int, default=6, help="parts fetched at a time")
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
    if args.hours < 0 or args.after_hours < 0:
        raise SystemExit("--hours and --after-hours cannot be negative")
    if not re.fullmatch(r"[0-9A-Za-z_-]{1,32}", args.name):
        raise SystemExit("--name is letters, digits, - and _")
    missing = missing_modules()
    if missing and {"process", "verify"} & set(steps):
        raise SystemExit(
            f"{sys.executable} has no {', '.join(missing)}: this is not the conda env "
            "of the data pipeline"
        )

    out_dir = Path(args.root) / args.name
    if verified(out_dir) and not (out_dir / "audio").is_dir():
        log(f"done, see {out_dir}; delete the directory to redo it")
        return
    merged = (out_dir / "meta.json").exists()
    revision, parts = archive_parts(out_dir)
    paths = part_paths(out_dir, parts)
    size = sum(part["size"] for part in parts) / GIB
    log(f"{REPO} at {revision[:12]}: {len(parts)} parts, {size:.1f} GiB -> {out_dir}")

    t0 = time.perf_counter()

    def have(name: str) -> bool:
        return (out_dir / name).exists()

    if "fetch" in steps and not merged and not have("unpack.json"):
        fetch(out_dir, revision, parts, max(1, min(args.jobs, args.threads)))
    if "protocol" in steps and not have("candidates.parquet"):
        candidates(out_dir, paths)
    if "sample" in steps and not merged and not have("sample.json"):
        sample(out_dir, args.hours, args.seed, args.after_hours)
    if "unpack" in steps and not merged and not have("unpack.json"):
        if not have("sample.json"):
            raise SystemExit("unpack: run the sample step first")
        unpack(out_dir, paths)
    if "process" in steps and not merged:
        if not have("unpack.json"):
            raise SystemExit("process: run the unpack step first")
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
