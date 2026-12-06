"""
EuroSpeech (`disco-eth/EuroSpeech-24kHz`: parliamentary speech of 20 European
countries, 50,000 hours with a character error rate under 20 %), the best hours of the
`train` split of one language from the download to the training arrays:

    python -m voxtream.utils.dataset.corpora.eurospeech bs -o /data/eurospeech \
        --aligner-root /path/to/forced-aligners-bench --gpu 0

leaves, in `/data/eurospeech/bs`, what `common_voice.py` leaves for a language,

    protocol.parquet  metadata.parquet  alignment.parquet  spk_emb.npy  mimi_codes.npy
    dropped.parquet  meta.json  summary.json  verify.json  listing.json
    candidates.parquet  filter.json  shortlist.parquet  dnsmos.parquet  select.json

The clips are chosen in two rounds, the first on what the dataset says of them, the
second on what they sound like:

    index     what every train shard says of its clips is read, without their audio
    protocol  every clip with a transcript, in `candidates.parquet`
    filter    the best `--hours` (200) by `cer` and `wer`, in `shortlist.parquet`
    unpack    the shards are downloaded, `--jobs` at a time; the audio of the shortlist
              is decoded and written, and each shard is deleted when it is done
    dnsmos    DNSMOS of the shortlist, on the audio the pipeline would keep (`dnsmos.py`)
    select    the best `--keep` (0.5) of its hours by DNSMOS overall, in
              `protocol.parquet`; the audio of the others is deleted
    enhance   Ukrainian alone: the audio is restored with Sidon (`sidon_restore.py`)
    process   `utterance_pipeline.py`
    merge, verify (`utterance_check.py`), clean (the audio is deleted, only after
              `verify` has passed)

Each one is skipped when its result is there, so a run that stopped is continued by
running the same command again. `--keep-audio` leaves the last step out.

`filter`. `cer` and `wer` are the character and the word error rate of a recognizer
against the transcript, which is the official record and not always what was said. A
clip is as good as the worse of its two ranks, the rank of a value being the share of
the hours that are strictly better than it, so what is kept is the clips under a limit
of `cer` and under a limit of `wer` that cut the same share of the hours each
(`nord_parl_tts.select`). The hours are those of `duration_seconds`.

`dnsmos` and `select`. A clip of the shortlist is trimmed by the voice activity
detector and set to -23 LUFS, as the pipeline does, and DNSMOS P.835 is computed on
that. The half of the hours with the highest overall score is kept - the hours of the
trimmed audio, which is what the pipeline will have; a clip without a score - the
detector found no speech in it - is not kept. `select.json` has the limit.

`index` reads no audio: the metadata of a shard is a megabyte in a file of 600, and it
is fetched by byte ranges (`RemoteFile`) - the footer, then the columns of every row
group but the audio. One request per shard goes to the Hub, the others to the store it
redirects to. So the choice is made before anything is downloaded, and a shard is on
the disk only while it is unpacked.

The repository is public (MIT) and is read without a token, at the revision it had when
the run of the language began (`listing.json` keeps it). A country is a folder of
Parquet shards, `croatia/train-00000-of-00455.parquet`; a row is a clip of 10 to 20 s
as Ogg Opus, its `human_transcript`, `cer`, `wer` and the session it is from
(`video_id`). The clips start with up to a second of audio that a player is meant to
skip - libsndfile refuses them for it - so `unpack` decodes a clip with `ffmpeg`, keeps
its last `duration_seconds` and writes it as FLAC at 24 kHz. The protocol path of a
clip is `{shard}/{row}`, the row being its place in the shard, and the protocol keeps
`key`, `video_id`, `cer`, `wer`, `dnsmos_ovr` and the duration of the dataset as
`source_duration`. There are no speaker labels.

The languages are those of the data plan with less than 100 hours of other data
(GiB of train shards, hours of the card with a `cer` under 20 %):

    bs  bosnia-herzegovina   33.9   691     lv  latvia      66.1  1219
    bg  bulgaria            106.1  2200     mt  malta       56.0   613
    da  denmark             274.6  5560     nb  norway     195.0  3867
    et  estonia              62.3  1015     sk  slovakia   124.0  2554
    hr  croatia             247.0  5616     sl  slovenia    52.9  1156
    is  iceland              39.3   647     sr  serbia      82.2  1856
    lt  lithuania           185.1  2681

and Portuguese (`pt`: `portugal`, 163.0 GiB, 3294 hours), which had more and was asked
for. It is the Portuguese of Portugal, and the voice of `pt` in the data plan is the
Brazilian one: the phonemes are those a Brazilian reading would have.

The parliament of Malta works in English as well: a clip of `mt` is left out when a
quarter of its words are English function words, as in `worldspeech.py`.

Ukrainian (`uk`) is not in the 24 kHz repository. It is read from the first release,
`disco-eth/EuroSpeech` (`ukraine`: 539 train shards, 225.8 GiB, about 1,050 hours of
16 kHz stereo WAV), with the same columns and the same two rounds. Its parliament spoke
Russian as well: a clip is left out when its transcript has a letter that only Russian
has, or none that only Ukrainian has (`russian`). Because the audio is 16 kHz, the
clips that `select` keeps are restored to 48 kHz with Sidon before the pipeline
(`enhance`, into `audio_sidon/`), so the loudness, the speaker embedding and the Mimi
codes are those of the restored audio; DNSMOS has ranked the audio as it came.
`--no-sidon` leaves the step out.

CPU use is bounded by `--threads` (10) the way it is in `common_voice.py`.
"""

import argparse
import io
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin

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
from voxtream.utils.dataset.corpora.worldspeech import ENGLISH_SHARE, ENGLISH_WORDS

REPO = "disco-eth/EuroSpeech-24kHz"
# the first release, for the countries the 24 kHz one does not have: WAV at 16 kHz
FULL_REPO = "disco-eth/EuroSpeech"
FULL_REPO_FOLDERS = {"ukraine"}
STEPS = (
    "index",
    "protocol",
    "filter",
    "unpack",
    "dnsmos",
    "select",
    "enhance",
    "process",
    "merge",
    "verify",
    "clean",
)
SPLIT = "train"
AUDIO_SUFFIX = ".flac"
SR = 24000  # of the audio that is written
OGG_MAGIC = b"OggS"
WAV_MAGIC = b"RIFF"
# the audio that `enhance` writes
SIDON_FOLDER, SIDON_SUFFIX = "audio_sidon", ".flac"
# the folder of a language of the data plan in the repository
FOLDERS = {
    "bg": "bulgaria",
    "bs": "bosnia-herzegovina",
    "da": "denmark",
    "et": "estonia",
    "hr": "croatia",
    "is": "iceland",
    "lt": "lithuania",
    "lv": "latvia",
    "mt": "malta",
    "nb": "norway",
    "pt": "portugal",
    "sk": "slovakia",
    "sl": "slovenia",
    "sr": "serbia",
    "uk": "ukraine",
}
# languages whose parliament works in English as well
ENGLISH_MIXED = {"mt"}
# languages whose parliament worked in Russian as well
RUSSIAN_MIXED = {"uk"}
RUSSIAN_LETTERS = frozenset("ыэъё")
UKRAINIAN_LETTERS = frozenset("іїєґ")
# languages of 16 kHz audio, restored with Sidon before the pipeline
SIDON = {"uk"}
# hours of the shortlist, the share of them that is kept
HOURS = 200.0
KEEP = 0.5
# a clip of the dataset is 3 to 20 s long
MAX_SECONDS = 60.0
# the audio a clip may start with before its own, in seconds
MAX_LEAD = 5.0

SHARD_RE = re.compile(r"^([a-z-]{2,32})/(train-\d{5}-of-\d{5})\.parquet$")
PATH_RE = re.compile(r"^train-\d{5}-of-\d{5}/\d{6}$")

# what is read of a shard for the candidates
META_COLUMNS = ["key", "video_id", "duration_seconds", "human_transcript", "cer", "wer"]
CANDIDATE_SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("lang", pa.string()),
        ("split", pa.string()),
        ("key", pa.string()),
        ("video_id", pa.string()),
        ("cer", pa.float32()),
        ("wer", pa.float32()),
        ("source_duration", pa.float32()),
        ("text", pa.string()),
    ]
)
ROW_SCHEMA = pa.schema(
    [("row", pa.int32())]
    + [f for f in CANDIDATE_SCHEMA if f.name not in ("path", "lang", "split")]
)
# the protocol has the score of the second round as well
PROTOCOL_SCHEMA = CANDIDATE_SCHEMA.insert(7, pa.field("dnsmos_ovr", pa.float32()))


@dataclass(frozen=True)
class Shard:
    name: str  # {folder}/train-{index}-of-{count}.parquet, as in the repository
    size: int

    @property
    def stem(self) -> str:
        return self.name.rsplit("/", 1)[-1][: -len(".parquet")]


def repo_of(name: str) -> str:
    """The repository that has a shard, or a folder of shards."""
    return FULL_REPO if name.split("/")[0] in FULL_REPO_FOLDERS else REPO


def is_train_shard(name: str, lang: str) -> bool:
    match = SHARD_RE.match(name)
    return bool(match) and match.group(1) == FOLDERS[lang]


def remote_shards(lang: str) -> Tuple[str, List[Shard]]:
    """The revision of the repository and the `train` shards of a language."""
    from huggingface_hub import HfApi

    api = HfApi(token=False)
    repo = repo_of(FOLDERS[lang])
    revision = api.dataset_info(repo).sha
    files = api.list_repo_tree(
        repo, path_in_repo=FOLDERS[lang], repo_type="dataset", revision=revision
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
        raise SystemExit(
            f"{repo_of(FOLDERS[lang])} has no train shards in {FOLDERS[lang]}/"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = {
        "repo": repo_of(FOLDERS[lang]),
        "revision": revision,
        "lang": lang,
        "shards": [asdict(s) for s in shards],
    }
    with open(listing, "w") as f:
        json.dump(saved, f, indent=1)
    return revision, shards


# ---------------------------------------------------------------------------
# index: what the shards say of their clips, read by byte ranges
# ---------------------------------------------------------------------------


class RemoteFile:
    """
    A file of the repository, read by byte ranges. The Hub answers the first request
    with a redirect to the store that holds the file; the address is kept, so the
    other ranges do not go through the Hub.
    """

    def __init__(
        self, name: str, revision: str, session: Any, repo: Optional[str] = None
    ) -> None:
        from huggingface_hub import hf_hub_url

        self.url = hf_hub_url(
            repo or repo_of(name), name, repo_type="dataset", revision=revision
        )
        self.session = session
        self.location: Optional[str] = None
        self.requests = 0

    def get(self, byte_range: str) -> Any:
        """The response to `Range: bytes={byte_range}`."""
        failure = ""
        for attempt in range(2 * RETRIES):
            url = self.location or self.url
            try:
                response = self.session.get(
                    url,
                    headers={"Range": f"bytes={byte_range}"},
                    allow_redirects=False,
                    timeout=120,
                )
            except Exception as exc:  # a broken connection
                failure = f"{type(exc).__name__}: {exc}"
                time.sleep(10 * (attempt + 1))
                continue
            self.requests += 1
            code = response.status_code
            if code in (301, 302, 303, 307, 308):
                self.location = urljoin(url, response.headers["Location"])
            elif code == 206:
                return response
            elif code in (401, 403, 404) and self.location is None:
                raise RuntimeError(f"{self.url}: HTTP {code}")
            elif code in (401, 403, 404):
                self.location = None  # the address of the store has expired
            else:
                failure = f"HTTP {code}"
                # too many requests are counted over five minutes
                time.sleep(300 if code == 429 else 10 * (attempt + 1))
        raise RuntimeError(f"{self.url}: {failure or 'too many redirects'}")


class SparseFile(io.RawIOBase):
    """
    A file of which only some ranges are here, for a reader that asks for no other. A
    read outside them is fetched, so a wrong guess costs a request and nothing else.
    """

    def __init__(self, remote: RemoteFile, size: int) -> None:
        super().__init__()
        self.remote, self.size = remote, size
        self.position = 0
        self.ranges: List[Tuple[int, bytes]] = []

    def add(self, start: int, data: bytes) -> None:
        self.ranges.append((start, data))

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        base = (0, self.position, self.size)[whence]
        self.position = base + offset
        return self.position

    def read(self, count: int = -1) -> bytes:
        if count < 0:
            count = self.size - self.position
        count = max(0, min(count, self.size - self.position))
        start, end = self.position, self.position + count
        if not count:
            return b""
        for first, data in self.ranges:
            if first <= start and end <= first + len(data):
                break
        else:
            first, data = start, self.remote.get(f"{start}-{end - 1}").content
            self.add(first, data)
        self.position = end
        return data[start - first : end - first]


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
    seconds = number("duration_seconds")
    if seconds is not None and not 0 < seconds <= MAX_SECONDS:
        seconds = None
    return {
        "row": row,
        "key": label("key"),
        "video_id": label("video_id"),
        "cer": number("cer"),
        "wer": number("wer"),
        "source_duration": seconds,
        "text": " ".join(text.split()) if isinstance(text, str) else "",
    }


def open_remote(remote: RemoteFile) -> Tuple[SparseFile, pq.ParquetFile]:
    """A shard of the repository as a Parquet file of which the footer is here."""
    tail = remote.get("-262144")
    size = int(tail.headers["Content-Range"].rsplit("/", 1)[1])
    file = SparseFile(remote, size)
    file.add(size - len(tail.content), tail.content)
    return file, pq.ParquetFile(file)


def fetch_columns(
    file: SparseFile,
    shard: pq.ParquetFile,
    group: int,
    columns: List[str],
    limit: int = 64 << 20,
) -> None:
    """Fetch the columns of a row group in one range, for a read that follows."""
    row_group = shard.metadata.row_group(group)
    spans = []
    for k in range(row_group.num_columns):
        chunk = row_group.column(k)
        if chunk.path_in_schema.split(".")[0] not in columns:
            continue
        offsets = (chunk.dictionary_page_offset, chunk.data_page_offset)
        start = min(offset for offset in offsets if offset)
        spans.append((start, start + chunk.total_compressed_size))
    start, end = min(s for s, _ in spans), max(e for _, e in spans)
    if end - start > limit:
        raise ValueError("the columns of a row group are not in one place")
    # the columns of a row group lie one after another: one range has them all
    file.add(start, file.remote.get(f"{start}-{end - 1}").content)


def remote_records(remote: RemoteFile, wanted: List[str]) -> List[Dict[str, Any]]:
    """The columns `wanted` of every row of a shard, fetched without its audio."""
    file, shard = open_remote(remote)
    names = shard.schema_arrow.names
    if "audio" not in names:
        raise ValueError("the shard has no audio")
    columns = [name for name in wanted if name in names]
    records: List[Dict[str, Any]] = []
    for group in range(shard.metadata.num_row_groups):
        fetch_columns(file, shard, group, columns)
        records += shard.read_row_group(group, columns=columns).to_pylist()
    return records


def shard_rows(remote: RemoteFile) -> List[Dict[str, Any]]:
    """What a shard says of its clips, fetched without their audio."""
    records = remote_records(remote, META_COLUMNS)
    return [clip_row(row, record) for row, record in enumerate(records)]


_local = threading.local()


def index_shard(job: Tuple[str, str, str]) -> Tuple[str, int, int]:
    """Read the rows of one shard and write them; (name, clips, requests)."""
    import requests

    name, revision, root = job
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    remote = RemoteFile(name, revision, _local.session)
    rows = shard_rows(remote)
    marker = Path(root) / "fetch" / f"{Shard(name, 0).stem}.parquet"
    marker.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=ROW_SCHEMA)
    tmp = marker.with_name(marker.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(marker)  # the shard is indexed from here on
    return name, len(rows), remote.requests


def index(out_dir: Path, revision: str, shards: List[Shard], jobs: int) -> None:
    todo = [s for s in shards if not (out_dir / "fetch" / f"{s.stem}.parquet").exists()]
    if not todo:
        log(f"index: all {len(shards)} shards are read")
        return
    log(f"index: {len(todo)} of {len(shards)} shards, {jobs} at a time")
    clips, requests, t0 = 0, 0, time.perf_counter()
    with ThreadPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(index_shard, (s.name, revision, str(out_dir))) for s in todo
        ]
        try:
            for n, future in enumerate(as_completed(futures), 1):
                _, count, asked = future.result()
                clips += count
                requests += asked
                if n % 50 == 0 or n == len(todo):
                    log(f"  [{n}/{len(todo)}] {clips:,} clips, {requests:,} requests")
        except BaseException as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise SystemExit(
                f"index failed: {type(exc).__name__}: {exc}\n"
                "Run the command again, the shards that are read are kept."
            ) from exc
    log(f"index: {clips:,} clips in {(time.perf_counter() - t0) / 60:.1f} min")


# ---------------------------------------------------------------------------
# protocol and filter: the candidates, and the shortlist by cer and wer
# ---------------------------------------------------------------------------


def english(text: str) -> bool:
    """True if a quarter of the words of `text`, four or more, are English ones."""
    words = re.findall(r"[a-z']+", text.lower())
    count = sum(word in ENGLISH_WORDS for word in words)
    return len(words) >= 4 and count >= ENGLISH_SHARE * len(words)


def russian(text: str) -> bool:
    """True if `text`, of the Ukrainian parliament, is Russian: it has a letter that
    only Russian has, or it is four words or more with no letter only Ukrainian has."""
    letters = set(text.lower())
    if letters & RUSSIAN_LETTERS:
        return True
    return not letters & UKRAINIAN_LETTERS and len(text.split()) >= 4


def candidates(lang: str, out_dir: Path, shards: List[Shard]) -> None:
    columns: Dict[str, List[Any]] = {name: [] for name in CANDIDATE_SCHEMA.names}
    no_text = other = 0
    for shard in shards:
        marker = out_dir / "fetch" / f"{shard.stem}.parquet"
        if not marker.exists():
            raise SystemExit(f"{shard.name} is not read; run the index step first")
        for row in pq.read_table(marker).to_pylist():
            if not row["text"]:
                no_text += 1
                continue
            if lang in ENGLISH_MIXED and english(row["text"]):
                other += 1
                continue
            if lang in RUSSIAN_MIXED and russian(row["text"]):
                other += 1
                continue
            columns["path"].append(f"{shard.stem}/{row['row']:06d}")
            columns["lang"].append(lang)
            columns["split"].append(SPLIT)
            for name in ROW_SCHEMA.names[1:]:
                columns[name].append(row[name])
    table = pa.table(columns, schema=CANDIDATE_SCHEMA)
    if not table.num_rows:
        raise SystemExit("no clip has a transcript")
    tmp = out_dir / "candidates.parquet.tmp"
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_dir / "candidates.parquet")
    hours = sum(d or 0.0 for d in columns["source_duration"]) / 3600
    log(
        f"protocol: {table.num_rows:,} clips with a transcript, {hours:.1f} h; "
        f"{no_text:,} without one, {other:,} in another language"
    )


def numbers(table: pa.Table, name: str) -> np.ndarray:
    values = table.column(name).to_numpy(zero_copy_only=False)
    return values.astype(np.float64)


def amount(seconds: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
    hours = float(np.nansum(seconds[mask])) / 3600
    return {"clips": int(mask.sum()), "hours": round(hours, 2)}


def shortlist(out_dir: Path, hours: float) -> None:
    """The best `hours` of the candidates by `cer` and `wer`."""
    table = pq.read_table(out_dir / "candidates.parquet")
    paths = table.column("path").to_pylist()
    strangers = [p for p in paths if not PATH_RE.match(p)]
    if strangers:
        raise SystemExit(f"filter: {strangers[0]!r} is not the path of a clip")
    seconds = numbers(table, "source_duration")
    cer, wer = numbers(table, "cer"), numbers(table, "wer")
    # an error rate is not negative; a clip without one is not ranked
    for rate in (cer, wer):
        rate[rate < 0] = np.nan
    budget = hours if hours > 0 else float("inf")
    kept, report = select(seconds, [cer, wer], [False, False], budget)
    if not kept.any():
        raise SystemExit("filter: no clip is kept")
    tmp = out_dir / "shortlist.parquet.tmp"
    pq.write_table(table.filter(pa.array(kept)), tmp, compression="zstd")
    tmp.replace(out_dir / "shortlist.parquet")
    everything = np.ones(len(paths), dtype=bool)
    result = {
        "hours_asked": hours,
        "candidates": amount(seconds, everything),
        "without_a_value": report["clips_without_a_value"],
        "kept": amount(seconds, kept),
        "limits": dict(zip(("cer", "wer"), report["limits"])),
        "shards_with_a_kept_clip": len(
            {p.split("/")[0] for p, k in zip(paths, kept) if k}
        ),
    }
    tmp = out_dir / "filter.json.tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=1)
    tmp.replace(out_dir / "filter.json")  # the shortlist is made from here on
    log(
        f"filter: {result['kept']['clips']:,} of {result['candidates']['clips']:,} "
        f"clips, {result['kept']['hours']:.1f} of {result['candidates']['hours']:.1f} h "
        f"(cer <= {result['limits']['cer']:.3f}, wer <= {result['limits']['wer']:.3f}), "
        f"in {result['shards_with_a_kept_clip']} shards"
    )


# ---------------------------------------------------------------------------
# unpack: the audio of the shortlist
# ---------------------------------------------------------------------------


def decode(data: bytes, seconds: Optional[float]) -> Optional[np.ndarray]:
    """
    A clip as 16-bit samples at 24 kHz, None if it cannot be decoded.

    A clip starts with audio from before its own start, which a player skips by the
    timestamps of the stream; here the last `seconds` of what is decoded are kept.
    """
    try:
        done = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0"]
            + ["-f", "s16le", "-ac", "1", "-ar", str(SR), "pipe:1"],
            input=data,
            capture_output=True,
            timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    audio = np.frombuffer(done.stdout[: len(done.stdout) // 2 * 2], dtype="<i2")
    if seconds is not None:
        lead = len(audio) - int(round(seconds * SR))
        if lead > MAX_LEAD * SR:
            return None  # not the clip the dataset describes
        if lead > 0:
            audio = audio[lead:]
    return audio if len(audio) else None


def unpack_shard(job: Tuple[str, str, str, List[Tuple[int, Optional[float]]]]) -> str:
    """Download a shard, write the clips of the shortlist, delete the shard."""
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
    name, revision, root, clips = job
    out_dir = Path(root)
    stem = Shard(name, 0).stem
    archive = out_dir / "raw" / name
    for attempt in range(RETRIES):
        try:
            hf_hub_download(
                repo_of(name),
                name,
                repo_type="dataset",
                revision=revision,
                local_dir=out_dir / "raw",
                token=False,
            )
            shard = pq.ParquetFile(archive)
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
    folder = out_dir / "audio" / stem
    folder.mkdir(parents=True, exist_ok=True)
    wanted = dict(clips)
    written: List[int] = []
    first = 0
    for group in range(shard.metadata.num_row_groups):
        count = shard.metadata.row_group(group).num_rows
        rows = [row for row in wanted if first <= row < first + count]
        if rows:
            column = shard.read_row_group(group, columns=["audio"]).column(0)
            for row in sorted(rows):
                audio = column[row - first].as_py()
                data = audio.get("bytes") if isinstance(audio, dict) else None
                if not isinstance(data, bytes):
                    continue
                if data[:4] not in (OGG_MAGIC, WAV_MAGIC):
                    continue
                samples = decode(data, wanted[row])
                if samples is None:
                    continue
                target = folder / f"{row:06d}{AUDIO_SUFFIX}"
                tmp = folder / f"{row:06d}.tmp{AUDIO_SUFFIX}"
                sf.write(tmp, samples, SR, format="FLAC", subtype="PCM_16")
                tmp.replace(target)
                written.append(row)
        first += count
    marker = out_dir / "unpack" / f"{stem}.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    tmp = marker.with_name(marker.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(written, f)
    tmp.replace(marker)  # the shard is unpacked from here on
    archive.unlink(missing_ok=True)
    return name


def unpack(out_dir: Path, revision: str, shards: List[Shard], jobs: int) -> None:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("unpack: ffmpeg is not on the PATH; it decodes the clips")
    table = pq.read_table(out_dir / "shortlist.parquet")
    paths = table.column("path").to_pylist()
    seconds = table.column("source_duration").to_pylist()
    clips: Dict[str, List[Tuple[int, Optional[float]]]] = {}
    for path, length in zip(paths, seconds):
        if not PATH_RE.match(path):
            raise SystemExit(f"unpack: {path!r} is not the path of a clip")
        stem, row = path.split("/")
        clips.setdefault(stem, []).append((int(row), length))
    by_stem = {shard.stem: shard for shard in shards}
    unknown = sorted(set(clips) - set(by_stem))
    if unknown:
        raise SystemExit(f"unpack: {unknown[0]} is not a shard of the listing")
    todo = [s for s in clips if not (out_dir / "unpack" / f"{s}.json").exists()]
    total = sum(by_stem[s].size for s in todo)
    if todo:
        # the shards in flight, the audio of the shortlist, and room for the output
        need = jobs * max(by_stem[s].size for s in todo) + 60 * GIB
        free = shutil.disk_usage(out_dir).free
        if free < need:
            raise SystemExit(
                f"unpack needs about {need / GIB:.0f} GiB and {out_dir} has "
                f"{free / GIB:.0f} GiB free"
            )
        log(
            f"unpack: {len(todo)} of {len(clips)} shards, {total / GIB:.1f} GiB, "
            f"{jobs} at a time"
        )
    done, t0 = 0, time.perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(
                unpack_shard, (by_stem[s].name, revision, str(out_dir), clips[s])
            )
            for s in todo
        ]
        try:
            for n, future in enumerate(as_completed(futures), 1):
                done += by_stem[Shard(future.result(), 0).stem].size
                if n % 10 == 0 or n == len(todo):
                    rate = done / 2**20 / max(time.perf_counter() - t0, 1e-9)
                    log(
                        f"  [{n}/{len(todo)}] {done / GIB:.1f}/{total / GIB:.1f} GiB, "
                        f"{rate:.0f} MiB/s"
                    )
        except BaseException as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise SystemExit(
                f"unpack failed: {type(exc).__name__}: {exc}\n"
                "Run the command again, the shards that are unpacked are kept."
            ) from exc
    written = set()
    for stem in clips:
        with open(out_dir / "unpack" / f"{stem}.json") as f:
            written.update(f"{stem}/{row:06d}" for row in json.load(f))
    lost = [path for path in paths if path not in written]
    if lost:
        # a clip that could not be decoded leaves the shortlist
        keep = pa.array([path in written for path in paths])
        tmp = out_dir / "shortlist.parquet.tmp"
        pq.write_table(table.filter(keep), tmp, compression="zstd")
        tmp.replace(out_dir / "shortlist.parquet")
    if not written:
        raise SystemExit("unpack: no clip could be decoded")
    tmp = out_dir / "unpack.json.tmp"
    with open(tmp, "w") as f:
        json.dump({"clips": len(written), "not_decoded": len(lost)}, f)
    tmp.replace(out_dir / "unpack.json")  # the audio is unpacked from here on
    shutil.rmtree(out_dir / "unpack", ignore_errors=True)
    shutil.rmtree(out_dir / "raw", ignore_errors=True)
    log(f"unpack: {len(written):,} clips written, {len(lost):,} not decoded")


# ---------------------------------------------------------------------------
# dnsmos and select: the half of the shortlist that sounds best
# ---------------------------------------------------------------------------


def dnsmos(out_dir: Path, args) -> None:
    run(
        "dnsmos",
        [sys.executable, "-m", "voxtream.utils.dataset.pipeline.dnsmos"]
        + ["-m", str(out_dir / "shortlist.parquet"), "-a", str(out_dir / "audio")]
        + ["--audio-suffix", AUDIO_SUFFIX, "-o", str(out_dir / "dnsmos.parquet")]
        + ["--gpu", str(args.gpu), "--workers", str(max(1, args.threads - 1))],
    )


def choose(out_dir: Path, share: float) -> None:
    """The best `share` of the hours of the shortlist by DNSMOS overall."""
    table = pq.read_table(out_dir / "shortlist.parquet")
    scores = pq.read_table(out_dir / "dnsmos.parquet")
    paths = table.column("path").to_pylist()
    if scores.column("path").to_pylist() != paths:
        raise SystemExit("select: dnsmos.parquet is not of this shortlist; delete it")
    strangers = [p for p in paths if not PATH_RE.match(p)]
    if strangers:
        raise SystemExit(f"select: {strangers[0]!r} is not the path of a clip")
    # the hours of the audio as the pipeline will have it
    seconds = numbers(scores, "duration")
    ovr = numbers(scores, "dnsmos_ovr")
    scored = np.isfinite(ovr) & np.isfinite(seconds)
    budget = share * float(seconds[scored].sum()) / 3600
    kept, report = select(seconds, [ovr], [True], budget)
    if not kept.any():
        raise SystemExit("select: no clip is kept")
    index = PROTOCOL_SCHEMA.get_field_index("dnsmos_ovr")
    column = pa.array(ovr, type=pa.float32(), from_pandas=True)
    protocol = table.add_column(index, PROTOCOL_SCHEMA.field(index), column)
    tmp = out_dir / "protocol.parquet.tmp"
    pq.write_table(protocol.filter(pa.array(kept)), tmp, compression="zstd")
    tmp.replace(out_dir / "protocol.parquet")
    deleted = 0
    for path, keep in zip(paths, kept):
        file = out_dir / "audio" / f"{path}{AUDIO_SUFFIX}"
        if not keep and file.exists():
            file.unlink()
            deleted += 1
    statuses = scores.column("status").to_pylist()
    result = {
        "share_asked": share,
        "shortlist": amount(seconds, np.ones(len(paths), dtype=bool)),
        "scored": amount(seconds, scored),
        "without_a_score": {
            status: statuses.count(status) for status in sorted(set(statuses) - {"ok"})
        },
        "kept": amount(seconds, kept),
        "limit_dnsmos_ovr": report["limits"][0],
        "mean_dnsmos_ovr": {
            "scored": round(float(ovr[scored].mean()), 3),
            "kept": round(float(ovr[kept].mean()), 3),
        },
        "audio_files_deleted": deleted,
    }
    tmp = out_dir / "select.json.tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=1)
    tmp.replace(out_dir / "select.json")  # the choice is made from here on
    log(
        f"select: {result['kept']['clips']:,} of {result['scored']['clips']:,} scored "
        f"clips, {result['kept']['hours']:.1f} of {result['scored']['hours']:.1f} h "
        f"(dnsmos_ovr >= {result['limit_dnsmos_ovr']:.2f}); "
        f"{deleted:,} audio files deleted"
    )


# ---------------------------------------------------------------------------
# process, verify
# ---------------------------------------------------------------------------


def restored(args) -> bool:
    """True if the pipeline of this run reads the audio that Sidon restored."""
    return args.lang in SIDON and not args.no_sidon


def audio_of(out_dir: Path, args) -> List[str]:
    """The audio the pipeline reads, as its arguments."""
    if restored(args):
        return ["-a", str(out_dir / SIDON_FOLDER), "--audio-suffix", SIDON_SUFFIX]
    return ["-a", str(out_dir / "audio"), "--audio-suffix", AUDIO_SUFFIX]


def enhance(out_dir: Path, args) -> None:
    run(
        "enhance",
        [sys.executable, "-m", "voxtream.utils.dataset.pipeline.sidon_restore"]
        + ["-m", str(out_dir / "protocol.parquet"), "-a", str(out_dir / "audio")]
        + ["--audio-suffix", AUDIO_SUFFIX, "-o", str(out_dir / SIDON_FOLDER)]
        + ["--gpu", str(args.gpu), "--workers", str(max(1, args.threads - 2))],
    )


def process(out_dir: Path, args) -> None:
    workers = max(1, args.threads // args.procs - 1)
    run(
        "process",
        pipeline_command(out_dir)
        + audio_of(out_dir, args)
        + ["--aligner-root", args.aligner_root, "--gpus", str(args.gpu)]
        + ["--procs-per-gpu", str(args.procs), "-nw", str(workers), "--threads", "1"],
    )


def verify(out_dir: Path, args) -> None:
    run(
        "verify",
        [sys.executable, "-m", "voxtream.utils.dataset.pipeline.utterance_check"]
        + ["-m", str(out_dir / "protocol.parquet"), "-o", str(out_dir)]
        + audio_of(out_dir, args)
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
        "--hours", type=float, default=HOURS, help="of the shortlist; 0 takes all"
    )
    p.add_argument(
        "--keep", type=float, default=KEEP, help="share of the shortlist that is kept"
    )
    p.add_argument("--threads", type=int, default=10, help="CPU threads of the run")
    p.add_argument("--procs", type=int, default=2, help="pipeline processes on the GPU")
    p.add_argument("--jobs", type=int, default=8, help="shards handled at a time")
    p.add_argument("--steps", default=",".join(STEPS), help="comma-separated")
    p.add_argument("--keep-audio", action="store_true", help="do not run `clean`")
    p.add_argument("--no-sidon", action="store_true", help="leave `enhance` out")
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
    if args.hours < 0 or not 0 < args.keep <= 1:
        raise SystemExit("--hours cannot be negative, --keep is over 0 and up to 1")
    missing = missing_modules()
    if missing and {"dnsmos", "process", "verify"} & set(steps):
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
        f"{args.lang}: {repo_of(FOLDERS[args.lang])} at {revision[:12]}, "
        f"{len(shards)} train shards, "
        f"{sum(s.size for s in shards) / GIB:.1f} GiB -> {out_dir}"
    )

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
        candidates(args.lang, out_dir, shards)
    if "filter" in steps and not merged and not have("filter.json"):
        need("filter", "candidates.parquet", "protocol")
        shortlist(out_dir, args.hours)
    if "unpack" in steps and not merged and not have("unpack.json"):
        need("unpack", "filter.json", "filter")
        unpack(out_dir, revision, shards, jobs)
    if "dnsmos" in steps and not merged and not have("dnsmos.parquet"):
        need("dnsmos", "unpack.json", "unpack")
        dnsmos(out_dir, args)
    if "select" in steps and not merged and not have("select.json"):
        need("select", "dnsmos.parquet", "dnsmos")
        choose(out_dir, args.keep)
    if "enhance" in steps and not merged and restored(args):
        need("enhance", "select.json", "select")
        if not have(f"{SIDON_FOLDER}/sidon.json"):
            enhance(out_dir, args)
    if "process" in steps and not merged:
        need("process", "select.json", "select")
        if restored(args):
            need("process", f"{SIDON_FOLDER}/sidon.json", "enhance")
        process(out_dir, args)
    if "merge" in steps and not merged:
        run("merge", pipeline_command(out_dir) + ["--merge"])
    if "verify" in steps and not verified(out_dir):
        verify(out_dir, args)
    if "clean" in steps:
        clean(out_dir)
        if (out_dir / SIDON_FOLDER).is_dir():
            log(f"clean: deleting {out_dir / SIDON_FOLDER}")
            shutil.rmtree(out_dir / SIDON_FOLDER)
    log(f"{', '.join(steps)} in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
