"""
Common Voice 22 restored with Sidon (`sarulab-speech/commonvoice22_sidon`), one language
at a time, from the download to the training arrays:

    python -m voxtream.utils.dataset.corpora.common_voice ca -o /data/commonvoice22-sidon \
        --aligner-root /path/to/forced-aligners-bench --gpu 0

does for Catalan what was done for FLEURS-R and leaves, in `/data/commonvoice22-sidon/ca`,

    protocol.parquet  metadata.parquet  alignment.parquet  spk_emb.npy  mimi_codes.npy
    dropped.parquet  meta.json  summary.json  verify.json  listing.json

The steps. Each one is skipped when its result is there, so a run that stopped is
continued by running the same command again:

  fetch     the `train` and `other` shards of the language are downloaded and unpacked,
            `--jobs` at a time; a shard is deleted as soon as it is unpacked, so the
            disk holds the audio once
  protocol  one row per clip that has a sentence and a file
  process   `utterance_pipeline.py`: silence trimming, loudness, text normalization and
            phonemes, word and phoneme alignment, speaker embeddings, Mimi codes
  merge     its parts into one dataset
  verify    `utterance_check.py`: accounting, structure, and a sample encoded again
            from the audio
  clean     the audio and everything intermediate are deleted - only after `verify`
            has passed

`--steps fetch,protocol` stops before the GPU is needed, `--keep-audio` leaves the last
step out, `--list` shows the languages with their size and state.

The repository is gated: accept its terms on the Hugging Face page and log in
(`hf auth login`, or `HF_TOKEN`). It holds, per Common Voice locale, WebDataset shards
`{locale}/{split}-{index}.tar.gz` of up to 5,000 clips, a clip being `{id}.flac` (48 kHz
mono) and `{id}.metadata.json` (the Common Voice row: `client_id`, the path of the
original mp3, `sentence`, `up_votes`, `down_votes`, `age`, `gender`, `accent`,
`variant`). `train` is the validated training split and `other` the clips that do not
have two votes yet; `validation`, `test` and `invalidated` are not taken. The protocol
keeps the Common Voice columns, `client_id` among them - the speaker.

A language is a code of `voxtream.utils.text.languages`; `LOCALES` says which Common
Voice locales it takes (Mandarin both `zh-CN` and `zh-TW`, Cantonese `yue` and `zh-HK`).

CPU use is bounded by `--threads` (10): `fetch` runs at most that many processes, and
`process` runs `--procs` GPU processes with `threads / procs - 1` loader workers each,
every one of them single-threaded.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

REPO = "sarulab-speech/commonvoice22_sidon"
SPLITS = ("train", "other")
AUDIO_SUFFIX = ".flac"
STEPS = ("fetch", "protocol", "process", "merge", "verify", "clean")
INTERMEDIATE = ("audio", "raw", "fetch", "parts")
RETRIES = 4
GIB = float(2**30)

# language of the data plan -> Common Voice locales
LOCALES: Dict[str, Tuple[str, ...]] = {
    "af": ("af",),
    "am": ("am",),
    "ar": ("ar",),
    "as": ("as",),
    "az": ("az",),
    "ba": ("ba",),
    "be": ("be",),
    "bg": ("bg",),
    "bn": ("bn",),
    "ca": ("ca",),
    "cmn": ("zh-CN", "zh-TW"),
    "cs": ("cs",),
    "cy": ("cy",),
    "da": ("da",),
    "de": ("de",),
    "el": ("el",),
    "en": ("en",),
    "es": ("es",),
    "et": ("et",),
    "eu": ("eu",),
    "fa": ("fa",),
    "fi": ("fi",),
    "fr": ("fr",),
    "ga": ("ga-IE",),
    "gn": ("gn",),
    "he": ("he",),
    "hi": ("hi",),
    "hu": ("hu",),
    "hy": ("hy-AM",),
    "id": ("id",),
    "is": ("is",),
    "it": ("it",),
    "ja": ("ja",),
    "ka": ("ka",),
    "kk": ("kk",),
    "ko": ("ko",),
    "ku": ("kmr",),
    "ky": ("ky",),
    "lt": ("lt",),
    "ltg": ("ltg",),
    "lv": ("lv",),
    "mk": ("mk",),
    "ml": ("ml",),
    "mn": ("mn",),
    "mr": ("mr",),
    "mt": ("mt",),
    "nb": ("nb-NO",),
    "ne": ("ne-NP",),
    "nl": ("nl",),
    "or": ("or",),
    "pa": ("pa-IN",),
    "pl": ("pl",),
    "pt": ("pt",),
    "ro": ("ro",),
    "ru": ("ru",),
    "sd": ("sd",),
    "sk": ("sk",),
    "sl": ("sl",),
    "sq": ("sq",),
    "sr": ("sr",),
    "sv": ("sv-SE",),
    "sw": ("sw",),
    "ta": ("ta",),
    "te": ("te",),
    "th": ("th",),
    "ti": ("ti",),
    "tn": ("tn",),
    "tr": ("tr",),
    "tt": ("tt",),
    "ug": ("ug",),
    "uk": ("uk",),
    "ur": ("ur",),
    "uz": ("uz",),
    "vi": ("vi",),
    "yue": ("yue", "zh-HK"),
}

SHARD_RE = re.compile(r"^([A-Za-z-]+)/([a-z]+)-(\d{5})\.tar\.gz$")
# a clip of a shard; anything with a directory in its name is not one
MEMBER_RE = re.compile(r"^([0-9A-Za-z_-]{1,64})\.(flac|metadata\.json)$")

PROTOCOL_SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("lang", pa.string()),
        ("locale", pa.string()),
        ("split", pa.string()),
        ("clip", pa.string()),
        ("client_id", pa.string()),
        ("up_votes", pa.int32()),
        ("down_votes", pa.int32()),
        ("age", pa.string()),
        ("gender", pa.string()),
        ("accent", pa.string()),
        ("variant", pa.string()),
        ("text", pa.string()),
    ]
)
SHARD_SCHEMA = pa.schema(
    [("id", pa.string())]
    + [f for f in PROTOCOL_SCHEMA if f.name not in ("path", "lang", "locale", "split")]
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


@dataclass(frozen=True)
class Shard:
    name: str  # {locale}/{split}-{index}.tar.gz, as in the repository
    size: int

    @property
    def stem(self) -> str:
        return self.name[: -len(".tar.gz")]

    @property
    def locale(self) -> str:
        return self.name.split("/")[0]

    @property
    def split(self) -> str:
        return self.name.split("/")[1].split("-")[0]


def remote_shards() -> Dict[str, List[Shard]]:
    """The `train` and `other` shards of every locale of the repository."""
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(REPO, files_metadata=True)
    shards: Dict[str, List[Shard]] = {}
    for file in info.siblings or []:
        match = SHARD_RE.match(file.rfilename)
        if match and match.group(2) in SPLITS:
            shards.setdefault(match.group(1), []).append(
                Shard(file.rfilename, int(file.size or 0))
            )
    return shards


def language_shards(lang: str, lang_dir: Path) -> List[Shard]:
    """
    The shards of a language: locale by locale, `train` before `other`. The list is
    kept in `listing.json`, so every step of a run - and the rerun after a stop - works
    on the same shards.
    """
    listing = lang_dir / "listing.json"
    if listing.exists():
        with open(listing) as f:
            return [Shard(**entry) for entry in json.load(f)["shards"]]
    remote = remote_shards()
    shards = [
        shard
        for locale in LOCALES[lang]
        for split in SPLITS
        for shard in sorted(remote.get(locale, []), key=lambda s: s.name)
        if shard.split == split
    ]
    if not shards:
        raise SystemExit(f"{REPO} has no {'/'.join(SPLITS)} shards for {lang!r}")
    lang_dir.mkdir(parents=True, exist_ok=True)
    with open(listing, "w") as f:
        json.dump({"repo": REPO, "shards": [asdict(s) for s in shards]}, f, indent=1)
    return shards


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------


def clip_row(clip_id: str, record: Dict[str, Any]) -> Dict[str, Any]:
    """A Common Voice row out of a `metadata.json`, which is downloaded data."""

    def text(key: str) -> str:
        value = record.get(key)
        return value.strip() if isinstance(value, str) else ""

    def number(key: str) -> int:
        value = record.get(key)
        return int(value) if isinstance(value, (int, float)) else 0

    return {
        "id": clip_id,
        "clip": text("path").rsplit("/", 1)[-1].rsplit(".", 1)[0],
        "client_id": text("client_id"),
        "up_votes": number("up_votes"),
        "down_votes": number("down_votes"),
        "age": text("age"),
        "gender": text("gender"),
        "accent": text("accent"),
        "variant": text("variant"),
        "text": text("sentence"),
    }


def unpack(archive: Path, target: Path) -> List[Dict[str, Any]]:
    """
    Unpack a shard: its flac files into `target`, its metadata into rows.

    Nothing is extracted by the name the archive gives it: a member is taken only if
    its name is `{id}.flac` or `{id}.metadata.json` without a directory, and the file is
    written under that id.
    """
    target.mkdir(parents=True, exist_ok=True)
    records: Dict[str, Dict[str, Any]] = {}
    audio = set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            match = MEMBER_RE.match(member.name)
            if match is None or not member.isfile():
                continue
            source = tar.extractfile(member)
            if source is None:
                continue
            clip_id = match.group(1)
            if match.group(2) == "flac":
                tmp = target / f"{clip_id}.flac.tmp"
                with open(tmp, "wb") as f:
                    shutil.copyfileobj(source, f, 1 << 20)
                tmp.replace(target / f"{clip_id}.flac")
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
    stem = name[: -len(".tar.gz")]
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
            elif (row["clip"] or row["id"]) in seen:
                repeated += 1
            else:
                seen.add(row["clip"] or row["id"])
                columns["path"].append(f"{shard.stem}/{row['id']}")
                columns["lang"].append(lang)
                columns["locale"].append(shard.locale)
                columns["split"].append(shard.split)
                for name in SHARD_SCHEMA.names[1:]:
                    columns[name].append(row[name])
    table = pa.table(columns, schema=PROTOCOL_SCHEMA)
    if not table.num_rows:
        raise SystemExit(f"no clip of {lang!r} has both a sentence and a file")
    tmp = Path(str(out_path) + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_path)
    per_split = {s: columns["split"].count(s) for s in SPLITS}
    log(
        f"protocol: {table.num_rows:,} clips {per_split}, "
        f"{len(set(columns['client_id'])):,} speakers; left out: {no_text:,} without "
        f"a sentence, {no_file:,} without a file, {repeated:,} repeated"
    )


# ---------------------------------------------------------------------------
# process, merge, verify, clean
# ---------------------------------------------------------------------------


def run(step: str, command: List[str]) -> None:
    """Run a stage of the pipeline with one thread per process."""
    env = dict(os.environ)
    for name in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "NUMBA", "VECLIB"):
        env[f"{name}_NUM_THREADS"] = "1"
    log(f"{step}: " + " ".join(command))
    code = subprocess.run(command, env=env).returncode
    if code != 0:
        raise SystemExit(f"{step} failed with exit code {code}; run the command again")


def pipeline_command(lang_dir: Path) -> List[str]:
    return [
        sys.executable,
        "-m",
        "voxtream.utils.dataset.pipeline.utterance_pipeline",
        "-m",
        str(lang_dir / "protocol.parquet"),
        "-o",
        str(lang_dir),
    ]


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


def verified(lang_dir: Path) -> bool:
    """True if the dataset of `lang_dir` passed `verify` with a re-encoded sample."""
    path = lang_dir / "verify.json"
    if not path.exists():
        return False
    with open(path) as f:
        report = json.load(f)
    return bool(report.get("ok")) and report["reencoding"]["utterances"] > 0


def clean(lang_dir: Path) -> None:
    if not verified(lang_dir):
        raise SystemExit("clean: the dataset is not verified, the audio stays")
    for name in INTERMEDIATE:
        if (lang_dir / name).is_dir():
            log(f"clean: deleting {lang_dir / name}")
            shutil.rmtree(lang_dir / name)
    (lang_dir / "shards.json").unlink(missing_ok=True)


def state(lang_dir: Path) -> str:
    if not lang_dir.is_dir():
        return "-"
    if verified(lang_dir):
        return "audio kept" if (lang_dir / "audio").is_dir() else "done"
    if (lang_dir / "meta.json").exists():
        return "merged"
    if (lang_dir / "parts").is_dir():
        return "processing"
    return "fetching"


def show_languages(root: Optional[Path]) -> None:
    remote = remote_shards()
    rows = []
    for lang, locales in LOCALES.items():
        shards = [s for locale in locales for s in remote.get(locale, [])]
        size = {k: sum(s.size for s in shards if s.split == k) / GIB for k in SPLITS}
        rows.append((sum(size.values()), lang, locales, len(shards), size))
    print(
        f"{'lang':5s} {'locales':14s} {'shards':>6s} {'train':>8s} {'other':>8s}  state"
    )
    for _, lang, locales, count, size in sorted(rows, reverse=True):
        print(
            f"{lang:5s} {' '.join(locales):14s} {count:6d} {size['train']:8.1f} "
            f"{size['other']:8.1f}  {state(root / lang) if root else ''}"
        )
    print(f"GiB to download; {sum(r[0] for r in rows):.0f} GiB in all")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("lang", nargs="?", help="language code, see --list")
    p.add_argument("-o", "--root", help="the language goes to `{root}/{lang}`")
    p.add_argument("--aligner-root", help="checkout that holds aligners/seamless")
    p.add_argument("--gpu", type=int, default=0, help="the one GPU the run uses")
    p.add_argument("--threads", type=int, default=10, help="CPU threads of the run")
    p.add_argument("--procs", type=int, default=2, help="pipeline processes on the GPU")
    p.add_argument("--jobs", type=int, default=8, help="shards fetched at a time")
    p.add_argument("--steps", default=",".join(STEPS), help="comma-separated")
    p.add_argument("--keep-audio", action="store_true", help="do not run `clean`")
    p.add_argument("--verify-samples", type=int, default=100)
    p.add_argument("--list", action="store_true", help="languages, sizes and state")
    args = p.parse_args()

    root = Path(args.root) if args.root else None
    if args.list:
        show_languages(root)
        return
    if args.lang not in LOCALES:
        raise SystemExit(
            f"unknown language {args.lang!r}; --list shows the {len(LOCALES)}"
        )
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        raise SystemExit(f"unknown steps {unknown}; the steps are {', '.join(STEPS)}")
    if args.keep_audio and "clean" in steps:
        steps.remove("clean")
    if root is None:
        raise SystemExit("-o/--root is required")
    if "process" in steps and not args.aligner_root:
        raise SystemExit("--aligner-root is required for the process step")
    if args.threads < 2 * args.procs:
        raise SystemExit("--threads has to be at least twice --procs")

    lang_dir = root / args.lang
    if verified(lang_dir) and not (lang_dir / "audio").is_dir():
        log(f"{args.lang}: done, see {lang_dir}; delete the directory to redo it")
        return
    merged = (lang_dir / "meta.json").exists()
    shards = language_shards(args.lang, lang_dir)
    log(
        f"{args.lang}: locales {', '.join(LOCALES[args.lang])}, {len(shards)} shards, "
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
