"""
WorldSpeech (`disco-eth/WorldSpeech`: 65,000 hours of transcribed speech from
parliaments, broadcasters and audiobooks, 127 language-region configs), the best hours
of the `train` split of one language from the download to the training arrays:

    python -m voxtream.utils.dataset.corpora.worldspeech az -o /data/worldspeech \
        --aligner-root /path/to/forced-aligners-bench --gpu 0

leaves, in `/data/worldspeech/az`, what `common_voice.py` leaves for a language,

    protocol.parquet  metadata.parquet  alignment.parquet  spk_emb.npy  mimi_codes.npy
    dropped.parquet  meta.json  summary.json  verify.json  listing.json
    candidates.parquet  filter.json  unpack.json

The steps:

    fetch     the train shards of the configs of the language are downloaded, `--jobs`
              at a time, and kept until `unpack`; what they say of their clips is read
    protocol  every clip with a transcript, in `candidates.parquet`
    filter    the clips to keep, in `protocol.parquet`; `filter.json` says how it went
    unpack    the audio of those clips is written, the shards are deleted
    process   `utterance_pipeline.py`
    merge, verify (`utterance_check.py`), clean (the audio is deleted, only after
              `verify` has passed)

Each one is skipped when its result is there, so a run that stopped is continued by
running the same command again. `--keep-audio` leaves the last step out.

`filter` keeps a clip if

  - its `cer` - the character error rate of a recognizer against the transcript - is at
    most `--max-cer` (0.15); a clip without a transcript has a `cer` of -1 and is not
    a candidate at all;
  - its transcript is in the language (see below);

and of those the best `--hours` (100), by `snr` (WADA-SNR) and `dnsmos_ovr` (DNSMOS
P.835 OVRL) together: a clip is as good as the worse of its two ranks, the rank of a
value being the share of the hours that are strictly better than it, so what is kept is
the clips over a limit of `snr` and over a limit of `dnsmos_ovr` that cut the same share
of the hours each (`nord_parl_tts.select`). A language with fewer hours keeps them all.
The hours are those of `duration`, as the dataset gives it.

The language of a transcript. Three parliaments work in English as well, and a clip in
English passes the `cer` limit more easily than one in the language: most of what passes
it in Setswana is English. A clip of `af`, `mi` or `tn` is left out when a quarter of
its words are English function words. The Kazakh parliament speaks Russian as well: a
clip of `kk` needs a letter that only Kazakh has. A clip of `ro` (Moldova) is left out
when it has Cyrillic letters. Words of another language inside a sentence stay.

The repository is public (CC BY-NC 4.0) and is read without a token, at the revision it
had when the run of the language began (`listing.json` keeps it). A config is a folder
of Parquet shards, `data/az_az/train-00000.parquet`, a row being a clip of up to 30 s
as Ogg Opus (24 kHz), its `human_transcript` and the measures above. Only the `train`
shards are read. The protocol path of a clip is `{config}/{shard}/{row}`, the row being
its place in the shard, and the protocol keeps `config`, `source`, `segment_id`, `cer`,
`snr`, `dnsmos_ovr` and the duration of the dataset as `source_duration`. There are no
speaker labels.

What is known of the transcripts: they are cut out of longer documents, and in 5 to 25
percent of the clips, depending on the config, the first or the last word is cut short.
Half of the Kannada clips have a zero written for the anusvara inside a word, which
espeak-ng reads as the number; `REPAIRS` puts the anusvara back.

The languages are those of the data plan with less than 100 hours of other data
and have audio and usable transcripts here (GiB of train shards, hours of the card):

    af   0.5    20     el   9.6   430     hy  27.6  1139     ml   1.7    57     ro  41.1  1746
    am   1.1    40     fa   0.7    28     id  12.4   340     mn   4.4   181     sq   9.6   434
    az   7.4   305     gu   0.8    27     kk   4.2   179     mr   3.3   114     ti   0.4    14
    cmn 35.5  1482     he   1.0    42     kn   0.9    30     ms   9.9   432     tn   1.2    51
                       hi  57.0  1707     mi   0.04    2     om   0.5    16     tr  22.8  1008
                                                             pl  68.6  2732

and Portuguese (`pt`: `pt_br`, 39.6 GiB, 1764 hours of the card), which had more and
was asked for. Little of it passes: the transcripts of the Brazilian parliament are
shifted against the audio by a few words, their `cer` has a median of 0.23, and half a
percent of the hours - about 9 - are within 0.15.

Left out: Burmese and Vietnamese (the configs have no audio); Irish (one clip in
twenty-five has a transcript, and none of those passes the `cer` limit); Arabic (the
transcripts are either damaged by the extraction from PDF - `ar_dz`, `ar_ma`, `ar_tn`,
`ar_un` - or spelled without ta marbuta and hamza - `ar_bh`, `ar_iq`, `ar_kw`, `ar_sa` -
and `ar_eg` is recitation of the Quran); Luxembourgish (1 % of the clips pass the `cer` limit, most
of them quotations in German, French or English); Punjabi (4 hours, 4 % of which pass,
with broken vowel signs).

CPU use is bounded by `--threads` (10) the way it is in `common_voice.py`.
"""

import argparse
import json
import re
import shutil
import sys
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
from voxtream.utils.dataset.corpora.nord_parl_tts import select

REPO = "disco-eth/WorldSpeech"
STEPS = (
    "fetch",
    "protocol",
    "filter",
    "unpack",
    "process",
    "merge",
    "verify",
    "clean",
)
SPLIT = "train"
AUDIO_SUFFIX = ".ogg"
OGG_MAGIC = b"OggS"
# the configs of a language of the data plan; see the module docstring for the others
CONFIGS: Dict[str, List[str]] = {
    "af": ["af_za"],
    "am": ["am_et"],
    "az": ["az_az"],
    "cmn": ["zh_tw"],
    "el": ["el_cy", "el_gr"],
    "fa": ["fa_ir"],
    "gu": ["gu_in"],
    "he": ["he_il"],
    "hi": ["hi_in"],
    "hy": ["hy_am"],
    "id": ["id_id"],
    "kk": ["kk_kz"],
    "kn": ["kn_in"],
    "mi": ["mi_nz"],
    "ml": ["ml_in"],
    "mn": ["mn_mn"],
    "mr": ["mr_in"],
    "ms": ["ms_my"],
    "om": ["om_et"],
    "pl": ["pl_pl"],
    "pt": ["pt_br"],
    "ro": ["ro_md", "ro_ro"],
    "sq": ["sq_al", "sq_xk"],
    "ti": ["ti_et"],
    "tn": ["tn_bw", "tn_za"],
    "tr": ["tr_tr"],
}
# the highest character error rate of a clip, the hours kept of a language
MAX_CER = 0.15
HOURS = 100.0
# what the clips are ranked by, in the order that settles a tie; more is better
CRITERIA = ("snr", "dnsmos_ovr")
# a clip of the dataset is up to 30 s long (a few are longer)
MAX_SECONDS = 120.0

# languages whose parliament works in English as well
ENGLISH_MIXED = {"af", "mi", "tn"}
ENGLISH_WORDS = frozenset(
    "the and of to in that is for we this have be are with on it as was will not by "
    "from they their has which you our at an would been there or can".split()
)
ENGLISH_SHARE = 0.25  # of the words of a clip, from four words on
# a clip of the language has one of these letters, or none of these
REQUIRED = {"kk": re.compile("[әғқңөұүһі]", re.IGNORECASE)}
FORBIDDEN = {"ro": re.compile("[Ѐ-ӿ]")}

# a zero, ASCII or Kannada, after a Kannada letter and not in a number: the anusvara
REPAIRS = {
    "kn": (re.compile("(?<=[\u0c80-\u0ce3])[0\u0ce6](?![0-9\u0ce6-\u0cef])"), "\u0c82")
}

SHARD_RE = re.compile(
    r"^data/([a-z]{2,3}_[a-z]{2})/([0-9a-z_]+(?:-[0-9a-z_]+)*)\.parquet$"
)
TRAIN_RE = re.compile(r"(?:^|-)train-")
PATH_RE = re.compile(r"^[a-z]{2,3}_[a-z]{2}/[0-9a-z_-]{1,64}/\d{6}$")

# what is read of a shard for the candidates; the audio is read by `unpack`
META_COLUMNS = [
    "human_transcript",
    "cer",
    "snr",
    "dnsmos_ovr",
    "duration",
    "source",
    "segment_id",
]
PROTOCOL_SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("lang", pa.string()),
        ("split", pa.string()),
        ("config", pa.string()),
        ("source", pa.string()),
        ("segment_id", pa.string()),
        ("cer", pa.float32()),
        ("snr", pa.float32()),
        ("dnsmos_ovr", pa.float32()),
        ("source_duration", pa.float32()),
        ("text", pa.string()),
    ]
)
ROW_SCHEMA = pa.schema(
    [("row", pa.int32())]
    + [f for f in PROTOCOL_SCHEMA if f.name not in ("path", "lang", "split", "config")]
)


@dataclass(frozen=True)
class Shard:
    name: str  # data/{config}/{...train-...}.parquet, as in the repository
    size: int

    @property
    def config(self) -> str:
        return self.name.split("/")[1]

    @property
    def stem(self) -> str:
        return self.name.rsplit("/", 1)[-1][: -len(".parquet")]

    @property
    def key(self) -> str:
        """`{config}/{stem}`: the folder of its clips and the start of their paths."""
        return f"{self.config}/{self.stem}"


def is_train_shard(name: str, lang: str) -> bool:
    match = SHARD_RE.match(name)
    if match is None or match.group(1) not in CONFIGS[lang]:
        return False
    return bool(TRAIN_RE.search(match.group(2))) and len(match.group(2)) <= 64


def remote_shards(lang: str) -> Tuple[str, List[Shard]]:
    """The revision of the repository and the `train` shards of a language."""
    from huggingface_hub import HfApi

    api = HfApi(token=False)
    revision = api.dataset_info(REPO).sha
    shards = []
    for config in CONFIGS[lang]:
        files = api.list_repo_tree(
            REPO, path_in_repo=f"data/{config}", repo_type="dataset", revision=revision
        )
        shards += [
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
        raise SystemExit(f"{REPO} has no train shards for {CONFIGS[lang]}")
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


def marker_path(out_dir: Path, shard: Shard) -> Path:
    return out_dir / "fetch" / f"{shard.config}__{shard.stem}.parquet"


# ---------------------------------------------------------------------------
# fetch: the shards, and what they say of their clips
# ---------------------------------------------------------------------------


def clip_row(row: int, record: Dict[str, Any]) -> Dict[str, Any]:
    """A candidate out of a row of a shard, which is downloaded data."""

    def number(key: str) -> Optional[float]:
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if abs(value) < 1e30 else None  # no NaN, no infinity

    def label(key: str) -> str:
        value = record.get(key)
        return " ".join(value.split())[:128] if isinstance(value, str) else ""

    text = record.get("human_transcript")
    seconds = number("duration")
    if seconds is not None and not 0 < seconds <= MAX_SECONDS:
        seconds = None
    return {
        "row": row,
        "source": label("source"),
        "segment_id": label("segment_id"),
        "cer": number("cer"),
        "snr": number("snr"),
        "dnsmos_ovr": number("dnsmos_ovr"),
        "source_duration": seconds,
        # a transcript cut out of a document has its line breaks
        "text": " ".join(text.split()) if isinstance(text, str) else "",
    }


def shard_rows(archive: Path) -> List[Dict[str, Any]]:
    """What a shard says of its clips, without their audio."""
    shard = pq.ParquetFile(archive)
    if "audio" not in shard.schema_arrow.names:
        raise ValueError(f"{archive.name} has no audio")
    columns = [name for name in META_COLUMNS if name in shard.schema_arrow.names]
    records = shard.read(columns=columns).to_pylist()
    return [clip_row(row, record) for row, record in enumerate(records)]


def fetch_shard(job: Tuple[str, str, str]) -> Tuple[str, int]:
    """Download one shard and write the rows of its clips; the shard stays."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
    name, revision, root = job
    out_dir = Path(root)
    shard = Shard(name, 0)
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
            rows = shard_rows(archive)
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
    marker = marker_path(out_dir, shard)
    marker.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=ROW_SCHEMA)
    tmp = Path(str(marker) + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(marker)  # the shard is fetched from here on
    return name, len(rows)


def fetch(out_dir: Path, revision: str, shards: List[Shard], jobs: int) -> None:
    todo = [
        s
        for s in shards
        if not marker_path(out_dir, s).exists()
        or not (out_dir / "raw" / s.name).exists()
    ]
    if not todo:
        log(f"fetch: all {len(shards)} shards are here")
        return
    total = sum(s.size for s in todo)
    # the shards stay until `unpack`; then the audio that is kept, and the output
    need = 1.02 * total + 20 * GIB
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
                "Run the command again, the shards that are here are kept."
            ) from exc
    log(f"fetch: {clips:,} clips in {(time.perf_counter() - t0) / 60:.1f} min")


# ---------------------------------------------------------------------------
# protocol: every clip with a transcript, in candidates.parquet
# ---------------------------------------------------------------------------


def repair(text: str, lang: str) -> str:
    """`text` with what `REPAIRS` knows of the transcripts of `lang` put right."""
    if lang not in REPAIRS:
        return text
    pattern, replacement = REPAIRS[lang]
    return pattern.sub(replacement, text)


def candidates(lang: str, out_dir: Path, shards: List[Shard]) -> None:
    out_path = out_dir / "candidates.parquet"
    columns: Dict[str, List[Any]] = {name: [] for name in PROTOCOL_SCHEMA.names}
    no_text = 0
    for shard in shards:
        marker = marker_path(out_dir, shard)
        if not marker.exists():
            raise SystemExit(f"{shard.name} is not fetched; run the fetch step first")
        for row in pq.read_table(marker).to_pylist():
            if not row["text"]:
                no_text += 1
                continue
            columns["path"].append(f"{shard.key}/{row['row']:06d}")
            columns["lang"].append(lang)
            columns["split"].append(SPLIT)
            columns["config"].append(shard.config)
            for name in ROW_SCHEMA.names[1:]:
                columns[name].append(row[name])
            columns["text"][-1] = repair(row["text"], lang)
    table = pa.table(columns, schema=PROTOCOL_SCHEMA)
    if not table.num_rows:
        raise SystemExit("no clip has a transcript")
    tmp = Path(str(out_path) + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_path)
    hours = sum(d or 0.0 for d in columns["source_duration"]) / 3600
    log(
        f"protocol: {table.num_rows:,} clips with a transcript, {hours:.1f} h; "
        f"{no_text:,} without one"
    )


# ---------------------------------------------------------------------------
# filter: the clips to keep, in protocol.parquet
# ---------------------------------------------------------------------------


def in_language(text: str, lang: str) -> bool:
    """False if `text` is, by the rules of the module docstring, not in `lang`."""
    if lang in REQUIRED and not REQUIRED[lang].search(text):
        return False
    if lang in FORBIDDEN and FORBIDDEN[lang].search(text):
        return False
    if lang in ENGLISH_MIXED:
        words = re.findall(r"[a-z']+", text.lower())
        english = sum(word in ENGLISH_WORDS for word in words)
        if len(words) >= 4 and english >= ENGLISH_SHARE * len(words):
            return False
    return True


def filter_clips(lang: str, out_dir: Path, hours: float, max_cer: float) -> None:
    table = pq.read_table(out_dir / "candidates.parquet")
    paths = table.column("path").to_pylist()
    strangers = [p for p in paths if not PATH_RE.match(p)]
    if strangers:
        raise SystemExit(f"filter: {strangers[0]!r} is not the path of a clip")

    def column(name: str) -> np.ndarray:
        values = table.column(name).to_numpy(zero_copy_only=False)
        return values.astype(np.float64)

    seconds, cer = column("source_duration"), column("cer")
    values = [column(name) for name in CRITERIA]

    def amount(mask: np.ndarray) -> Dict[str, Any]:
        total = float(np.nansum(seconds[mask])) / 3600
        return {"clips": int(mask.sum()), "hours": round(total, 2)}

    everything = np.ones(len(paths), dtype=bool)
    measured = np.isfinite(seconds) & (seconds > 0) & np.isfinite(cer)
    for value in values:
        measured &= np.isfinite(value)
    # `cer` is a 32-bit number in the dataset: 0.15 there is a little over 0.15 here
    low_cer = measured & (cer >= 0) & (cer <= float(np.float32(max_cer)))
    texts = table.column("text").to_pylist()
    language = np.array([in_language(text, lang) for text in texts], dtype=bool)
    eligible = low_cer & language
    if not eligible.any():
        raise SystemExit(
            f"filter: none of the {len(paths):,} clips has a cer of at most {max_cer} "
            "and a transcript in the language"
        )

    index = np.flatnonzero(eligible)
    budget = hours if hours > 0 else float("inf")
    chosen, report = select(
        seconds[index], [v[index] for v in values], [True] * len(values), budget
    )
    kept = np.zeros(len(paths), dtype=bool)
    kept[index[chosen]] = True
    if not kept.any():
        raise SystemExit(f"filter: {hours:g} hours are less than one clip")
    configs = np.array(table.column("config").to_pylist())

    tmp = out_dir / "protocol.parquet.tmp"
    pq.write_table(table.filter(pa.array(kept)), tmp, compression="zstd")
    tmp.replace(out_dir / "protocol.parquet")
    result = {
        "lang": lang,
        "max_cer": max_cer,
        "hours_asked": hours,
        "candidates": amount(everything),
        "with_all_measures": amount(measured),
        "within_max_cer": amount(low_cer),
        "in_the_language": amount(eligible),
        "kept": amount(kept),
        "limits": dict(zip(CRITERIA, report["limits"])),
        "kept_by_config": {
            config: amount(kept & (configs == config))
            for config in sorted(set(configs.tolist()))
        },
    }
    tmp = out_dir / "filter.json.tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=1)
    tmp.replace(out_dir / "filter.json")  # the selection is done from here on
    limits = ", ".join(
        f"{name} >= {limit:.2f}" for name, limit in result["limits"].items()
    )
    log(
        f"filter: {result['candidates']['hours']:.1f} h of candidates, "
        f"{result['within_max_cer']['hours']:.1f} h with cer <= {max_cer:g}, "
        f"{result['in_the_language']['hours']:.1f} h in the language; kept "
        f"{result['kept']['clips']:,} clips, {result['kept']['hours']:.1f} h ({limits})"
    )


# ---------------------------------------------------------------------------
# unpack: the audio of the clips that are kept
# ---------------------------------------------------------------------------


def unpack_shard(job: Tuple[str, str, List[int]]) -> Tuple[str, List[int]]:
    """Write the audio of `rows` of a shard under their row numbers."""
    archive, target, rows = job
    wanted = set(rows)
    folder = Path(target)
    folder.mkdir(parents=True, exist_ok=True)
    written: List[int] = []
    offset = 0
    # a few rows at a time: a shard is often one row group of a gigabyte
    for batch in pq.ParquetFile(archive).iter_batches(batch_size=64, columns=["audio"]):
        hits = [i for i in range(batch.num_rows) if offset + i in wanted]
        column = batch.column(0)
        for i in hits:
            audio = column[i].as_py()
            data = audio.get("bytes") if isinstance(audio, dict) else None
            if not isinstance(data, bytes) or data[:4] != OGG_MAGIC:
                continue
            tmp = folder / f"{offset + i:06d}{AUDIO_SUFFIX}.tmp"
            tmp.write_bytes(data)
            tmp.replace(folder / f"{offset + i:06d}{AUDIO_SUFFIX}")
            written.append(offset + i)
        offset += batch.num_rows
    return archive, written


def unpack(out_dir: Path, shards: List[Shard], jobs: int) -> None:
    table = pq.read_table(out_dir / "protocol.parquet")
    paths = table.column("path").to_pylist()
    rows: Dict[str, List[int]] = {}
    for path in paths:
        if not PATH_RE.match(path):
            raise SystemExit(f"unpack: {path!r} is not the path of a clip")
        key, row = path.rsplit("/", 1)
        rows.setdefault(key, []).append(int(row))
    by_key = {shard.key: shard for shard in shards}
    work = []
    for key in sorted(rows):
        archive = out_dir / "raw" / by_key[key].name if key in by_key else None
        if archive is None or not archive.exists():
            raise SystemExit(f"unpack: the shard of {key} is not here; run fetch again")
        work.append((str(archive), str(out_dir / "audio" / key), sorted(rows[key])))
    log(f"unpack: {len(paths):,} clips of {len(work)} shards, {jobs} at a time")
    written = set()
    with ProcessPoolExecutor(jobs) as pool:
        for archive, done in pool.map(unpack_shard, work):
            key = "/".join(Path(archive).with_suffix("").parts[-2:])
            written.update(f"{key}/{row:06d}" for row in done)
    missing = [path for path in paths if path not in written]
    if missing:
        # a clip whose audio is not Ogg: it leaves the protocol
        keep = pa.array([path in written for path in paths])
        tmp = out_dir / "protocol.parquet.tmp"
        pq.write_table(table.filter(keep), tmp, compression="zstd")
        tmp.replace(out_dir / "protocol.parquet")
    if not written:
        raise SystemExit("unpack: no clip has audio")
    tmp = out_dir / "unpack.json.tmp"
    with open(tmp, "w") as f:
        json.dump({"clips": len(written), "without_audio": len(missing)}, f)
    tmp.replace(out_dir / "unpack.json")  # the audio is unpacked from here on
    shutil.rmtree(out_dir / "raw", ignore_errors=True)
    log(
        f"unpack: {len(written):,} clips written, {len(missing):,} without audio; "
        "the shards are deleted"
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
    p.add_argument("lang", choices=sorted(CONFIGS), help="language code")
    p.add_argument("-o", "--root", required=True, help="output: `{root}/{lang}`")
    p.add_argument("--aligner-root", help="checkout that holds aligners/seamless")
    p.add_argument("--gpu", type=int, default=0, help="the one GPU the run uses")
    p.add_argument(
        "--hours", type=float, default=HOURS, help="hours kept; 0 keeps all that pass"
    )
    p.add_argument("--max-cer", type=float, default=MAX_CER)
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
    if args.hours < 0 or args.max_cer < 0:
        raise SystemExit("--hours and --max-cer cannot be negative")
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
        f"{args.lang}: {REPO} at {revision[:12]}, {len(shards)} train shards of "
        f"{', '.join(CONFIGS[args.lang])}, {sum(s.size for s in shards) / GIB:.1f} GiB "
        f"-> {out_dir}"
    )

    t0 = time.perf_counter()
    jobs = max(1, min(args.jobs, args.threads))

    def unpacked() -> bool:
        return (out_dir / "unpack.json").exists()

    if "fetch" in steps and not merged and not unpacked():
        fetch(out_dir, revision, shards, jobs)
    if "protocol" in steps and not (out_dir / "candidates.parquet").exists():
        candidates(args.lang, out_dir, shards)
    if "filter" in steps and not merged and not (out_dir / "filter.json").exists():
        filter_clips(args.lang, out_dir, args.hours, args.max_cer)
    if "unpack" in steps and not merged and not unpacked():
        if not (out_dir / "filter.json").exists():
            raise SystemExit("unpack: run the filter step first")
        unpack(out_dir, shards, max(1, jobs // 2))
    if "process" in steps and not merged:
        if not unpacked():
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
