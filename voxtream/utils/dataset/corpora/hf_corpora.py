"""
Small speech corpora of the Hugging Face Hub, one of them and one language at a time,
from the download to the training arrays:

    python -m voxtream.utils.dataset.corpora.hf_corpora rasa gu -o /data \
        --aligner-root /path/to/forced-aligners-bench --gpu 0

does for the Gujarati of `ai4bharat/Rasa` what `common_voice.py` does for a Common Voice
language and leaves, in `/data/rasa/gu`,

    protocol.parquet  metadata.parquet  alignment.parquet  spk_emb.npy  mimi_codes.npy
    dropped.parquet  meta.json  summary.json  verify.json  listing.json

`python -m voxtream.utils.dataset.corpora.hf_corpora --list` names the corpora (`CORPORA`):

    name               repository                                        languages
    rasa               ai4bharat/Rasa (gated)                            gu pa kn sd
    amharic-tts-clean  hayuLabs/amharic-tts-clean, config `core`         am
    akylai             the-cramer-project/Akylai_voice_dataset_mk4_Base  ky
    clartts            MBZUAI/ClArTTS                                    ar
    openslr-32         voice-biomarkers/openslr-32-hq-SA-languages-Afrikaans  af
    coral-tts          CoRal-project/coral-tts                           da
    waxal              google/WaxalNLP, the ASR part                     om ti am
    mana-tts           MahtaFetrat/Mana-TTS, the best 50 hours           fa
    tatar-tts          issai/TatarTTS                                    tt
    dialogs-ru         langswap/dialogs-ru-emotional-conversations       ru
    feruza-speech      k2speech/FeruzaSpeech (gated)                     uz
    bu-tts             techiaith/bu-tts-cy-en (gated), Welsh alone       cy

Only the `train` split of a corpus is taken where it has splits. The steps:

    fetch     the files of the corpus are downloaded, `--jobs` at a time; the audio of
              their clips is written and each file is deleted when it is done
    protocol  every clip with a text and a file, in `protocol.parquet`; a corpus with
              `--hours` keeps its best hours (`select.json` says how it went)
    enhance   a corpus recorded at 16 kHz is restored with Sidon (`sidon_restore.py`)
    process   `utterance_pipeline.py`
    merge, verify (`utterance_check.py`), clean (the audio is deleted, only after
              `verify` has passed)

Each one is skipped when its result is there, so a run that stopped is continued by
running the same command again. `--steps fetch,protocol` stops before the GPU is needed,
`--keep-audio` leaves the last step out, `--shards N` takes the first N files of the
corpus alone, for a trial (the first N folders of a corpus of loose files).

A corpus is a row of `CORPORA`: where its train files are, which column has the audio,
the text and the speaker, and what else is kept. Most are Parquet shards with the audio
inside, as the bytes of a file (WAV or MP3, written as they are) or as an array of
samples (written as 16-bit WAV). The protocol path of a clip is `{file}/{row}`, the row
being its place in the file, and the protocol keeps `speaker`, the length and the
sample rate of the file (`source_duration`, `source_rate`) and the columns the corpus
names. The repositories are read at the revision they had when the run began
(`listing.json` keeps it), the public ones without a token (but for `dialogs-ru`).

What is particular to a corpus:

  rasa        a speaker is a language and a gender (two a language); `style` is kept
              (`WIKI`, `CONV`, `HAPPY`, ...). Its Sindhi is written in Devanagari, the
              Sindhi of Common Voice in Arabic letters: `g2p.py` reads both.
  amharic-tts-clean, waxal
              the Amharic of both is the same recordings (Digital Umuganda), at 16 kHz
              in the first and as 48 kHz MP3 in the second. `waxal am` leaves out the
              recordings of the `core` train split of the first, by their ids.
  mana-tts    one speaker, 114 hours. The best `--hours` (50) are those with the lowest
              `CER`, the character error rate of a recognizer against the transcript
              that the corpus gives for every clip.
  tatar-tts   an archive in three parts, a zip inside a split zip, both stored without
              compression: it is read in place, as one file over the parts
              (`Parts`). The `male` and `female` folders are taken, not their `_test`.
  dialogs-ru  loose WAV files and `train.csv`; a clip of `train.csv` without a file in
              the repository is left out. `accent_text`, the text with its stresses,
              is kept. Ten thousand files are more requests than the Hub answers
              without a login, so this public repository is read with the token of
              the login as well, and the fetch waits and goes on when it is slowed.
  feruza-speech
              loose WAV files in a folder a chapter and `train.tsv`; one speaker, a
              novel and news read at 16 kHz, so it is restored with Sidon. The text
              is the one in Latin letters (`text_latin`): the voice of espeak-ng
              spells out some Cyrillic letters of Uzbek.
  bu-tts      the columns are found by their names, and a clip is left out when its
              language column says English or, without one, when a quarter of its
              words are English function words (as in `worldspeech.py`).

`enhance` is for the corpora of 16 kHz (`sidon_below`): a clip under 24 kHz is restored
to 48 kHz before the pipeline, which then sets the loudness of the restored audio and
takes the speaker embedding and the Mimi codes from it. `--no-sidon` leaves it out.

CPU use is bounded by `--threads` (10) the way it is in `common_voice.py`.
"""

import argparse
import csv
import io
import json
import os
import re
import shutil
import struct
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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

STEPS = ("fetch", "protocol", "enhance", "process", "merge", "verify", "clean")
SPLIT = "train"
# what the bytes of a clip start with, by the suffix they are written under
MAGIC: Dict[str, Tuple[bytes, ...]] = {
    ".wav": (b"RIFF",),
    ".mp3": (b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2", b"\xff\xfa"),
    ".flac": (b"fLaC",),
}
# the audio that `enhance` writes
SIDON_FOLDER, SIDON_SUFFIX = "audio_sidon", ".flac"
# audio under this rate is restored
SIDON_BELOW = 24000

NAME_RE = re.compile(r"^[0-9A-Za-z_-]{1,96}$")
PATH_RE = re.compile(r"^[0-9A-Za-z_-]{1,96}/[0-9A-Za-z_-]{1,96}$")
SPEAKER_RE = re.compile(r"[^0-9A-Za-z_-]+")


@dataclass(frozen=True)
class Corpus:
    """One corpus: where its train files are and what their columns mean."""

    name: str
    repo: str
    folder: str  # of its outputs under the root
    # a language of the data plan -> what the repository calls it
    langs: Dict[str, str]
    # the train files of a language, `{name}` being what the repository calls it
    files: str = r"data/train-\d{5}-of-\d{5}\.parquet"
    kind: str = "parquet"  # or "tatar", "files"
    gated: bool = False
    # read with the token of the login although it is public: it is thousands of
    # files, more requests than the Hub answers without one
    login: bool = False
    # the columns, the first of the names that a file has
    audio: Tuple[str, ...] = ("audio",)
    text: Tuple[str, ...] = ("text",)
    rate: Tuple[str, ...] = ("sampling_rate", "samplerate")  # of audio in samples
    # the speaker: a column, or what is made of a row by `speaker_of`
    speaker: Tuple[str, ...] = ()
    speaker_of: Optional[Callable[[Dict[str, Any], str], str]] = None
    keep: Tuple[str, ...] = ()  # columns carried to the protocol, as strings
    suffix: str = ".wav"  # of the audio that is written
    # a row that is not taken: (row, language) -> True
    refuse: Optional[Callable[[Dict[str, Any], str], bool]] = None
    hours: Optional[float] = None  # the best hours that are kept, by `rank`
    rank: Tuple[str, ...] = ()  # the kept columns the hours are chosen by, low first
    sidon_below: Optional[int] = None  # audio under this rate is restored
    # ids of clips to leave out: (language) -> (kept column, ids)
    exclude: Optional[Callable[[str], Tuple[str, set]]] = None
    # of the kind "files": the folder of the loose files, and how the table that
    # names them (`files`) is written; `audio` is its column with the path of a file
    tree: str = "wavs"
    delimiter: str = "|"
    quoted: bool = False  # a field with the delimiter or a quote in it is quoted
    notes: str = field(default="", compare=False)


def column_name(name: str) -> str:
    """A column of a corpus as a column of the protocol."""
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def english(text: str) -> bool:
    """True if a quarter of the words of `text`, four or more, are English ones."""
    words = re.findall(r"[a-z']+", text.lower())
    count = sum(word in ENGLISH_WORDS for word in words)
    return len(words) >= 4 and count >= ENGLISH_SHARE * len(words)


def rasa_speaker(row: Dict[str, Any], lang: str) -> str:
    return f"{lang}_{str(row.get('gender') or 'unknown').lower()}"


def openslr_speaker(row: Dict[str, Any], lang: str) -> str:
    # afr_8963_6542844630.wav: the speaker is the second part of the name
    parts = str(row.get("audio_path") or "").split("_")
    return parts[1] if len(parts) == 3 else "unknown"


def not_welsh(row: Dict[str, Any], lang: str) -> bool:
    """A row of the Welsh and English corpus that is not Welsh."""
    for name in ("language", "lang", "locale", "iaith"):
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return not value.strip().lower().startswith(("cy", "wel", "cym"))
    return english(str(row.get("text") or ""))


def waxal_exclude(lang: str) -> Tuple[str, set]:
    """The recordings of WAXAL that `amharic-tts-clean` has, by their ids."""
    if lang != "am":
        return "id", set()
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "hayuLabs/amharic-tts-clean",
        "manifests/core/train.jsonl",
        repo_type="dataset",
        token=False,
    )
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line) if line.strip() else {}
            if isinstance(record.get("source_recording_id"), str):
                ids.add(record["source_recording_id"])
    if not ids:
        raise SystemExit("the manifest of amharic-tts-clean names no recording")
    return "id", ids


CORPORA: Dict[str, Corpus] = {
    corpus.name: corpus
    for corpus in [
        Corpus(
            name="rasa",
            repo="ai4bharat/Rasa",
            folder="rasa",
            langs={"gu": "Gujarati", "pa": "Punjabi", "kn": "Kannada", "sd": "Sindhi"},
            files=r"{name}/train-\d{5}-of-\d{5}\.parquet",
            gated=True,
            speaker_of=rasa_speaker,
            keep=("filename", "gender", "style"),
        ),
        Corpus(
            name="amharic-tts-clean",
            repo="hayuLabs/amharic-tts-clean",
            folder="amharic-tts-clean",
            langs={"am": "core"},
            files=r"data/{name}/train-\d{5}-of-\d{5}\.parquet",
            speaker=("speaker",),
            keep=("id", "source_recording_id", "gender", "asr_cer", "asr_wer"),
            sidon_below=SIDON_BELOW,
        ),
        Corpus(
            name="akylai",
            repo="the-cramer-project/Akylai_voice_dataset_mk4_Base",
            folder="akylai",
            langs={"ky": ""},
            text=("raw_transcription",),
            speaker_of=lambda row, lang: "kanykey",
            keep=("id", "sentence_type"),
        ),
        Corpus(
            name="clartts",
            repo="MBZUAI/ClArTTS",
            folder="clartts",
            langs={"ar": ""},
            speaker_of=lambda row, lang: "clartts",
            keep=("file",),
        ),
        Corpus(
            name="openslr-32",
            repo="voice-biomarkers/openslr-32-hq-SA-languages-Afrikaans",
            folder="openslr-32",
            langs={"af": ""},
            text=("transcription",),
            speaker_of=openslr_speaker,
        ),
        Corpus(
            name="coral-tts",
            repo="CoRal-project/coral-tts",
            folder="coral-tts",
            langs={"da": ""},
            speaker=("speaker_id",),
            keep=("transcription_id",),
        ),
        Corpus(
            name="waxal",
            repo="google/WaxalNLP",
            folder="waxal",
            langs={"om": "orm", "ti": "tir", "am": "amh"},
            files=r"data/ASR/{name}/{name}-train-\d{5}\.parquet",
            text=("transcription",),
            speaker=("speaker_id",),
            keep=("id", "gender"),
            suffix=".mp3",
            exclude=waxal_exclude,
        ),
        Corpus(
            name="mana-tts",
            repo="MahtaFetrat/Mana-TTS",
            folder="mana-tts",
            langs={"fa": ""},
            files=r"dataset/dataset_part_\d{3}\.parquet",
            text=("transcript",),
            speaker_of=lambda row, lang: "mana",
            keep=("file name", "match quality", "CER"),
            hours=50.0,
            rank=("cer",),
        ),
        Corpus(
            name="tatar-tts",
            repo="issai/TatarTTS",
            folder="tatar-tts",
            langs={"tt": ""},
            files=r"TatarTTS_split\.(z\d\d|zip)",
            kind="tatar",
        ),
        Corpus(
            name="dialogs-ru",
            repo="langswap/dialogs-ru-emotional-conversations",
            folder="dialogs-ru",
            langs={"ru": ""},
            files=r"train\.csv",
            kind="files",
            login=True,
            audio=("audio_path",),
            speaker=("speaker_id",),
            keep=("emotion", "accent_text"),
        ),
        Corpus(
            name="feruza-speech",
            repo="k2speech/FeruzaSpeech",
            folder="feruza-speech",
            langs={"uz": ""},
            files=r"train\.tsv",
            kind="files",
            gated=True,
            text=("text_latin",),
            speaker_of=lambda row, lang: "feruza",
            sidon_below=SIDON_BELOW,
            tree="train",
            delimiter="\t",
            quoted=True,
        ),
        Corpus(
            name="bu-tts",
            repo="techiaith/bu-tts-cy-en",
            folder="bu-tts",
            langs={"cy": ""},
            files=r"(talentau-llais|data-2024)/train-\d{5}-of-\d{5}\.parquet",
            gated=True,
            text=("text", "sentence", "transcription", "transcript", "normalized_text"),
            speaker=("speaker", "speaker_id", "client_id", "voice", "talent", "name"),
            keep=("language", "lang", "locale", "iaith"),
            refuse=not_welsh,
        ),
    ]
}


def protocol_schema(corpus: Corpus) -> pa.Schema:
    return pa.schema(
        [
            ("path", pa.string()),
            ("lang", pa.string()),
            ("split", pa.string()),
            ("speaker", pa.string()),
            ("source_duration", pa.float32()),
            ("source_rate", pa.int32()),
        ]
        + [(column_name(name), pa.string()) for name in corpus.keep]
        + [("text", pa.string())]
    )


def row_schema(corpus: Corpus) -> pa.Schema:
    """What `fetch` writes of the clips of one file."""
    return pa.schema(
        [("name", pa.string())]
        + [
            f
            for f in protocol_schema(corpus)
            if f.name not in ("path", "lang", "split")
        ]
    )


@dataclass(frozen=True)
class Shard:
    name: str  # a file of the repository
    size: int

    @property
    def stem(self) -> str:
        """The folder of its clips: its name without the suffix, as one word."""
        return re.sub(r"[^0-9A-Za-z-]+", "_", self.name.rsplit(".", 1)[0]).strip("_")


def token_of(corpus: Corpus) -> Any:
    """The token a repository is read with: the one of the login for a gated one,
    and for one with more files than the Hub hands out without a login."""
    return None if corpus.gated or corpus.login else False


def files_re(corpus: Corpus, lang: str) -> "re.Pattern[str]":
    return re.compile("^" + corpus.files.replace("{name}", corpus.langs[lang]) + "$")


def remote_shards(corpus: Corpus, lang: str) -> Tuple[str, List[Shard]]:
    """The revision of the repository and the train files of a language."""
    from huggingface_hub import HfApi

    api = HfApi(token=token_of(corpus))
    revision = api.dataset_info(corpus.repo).sha
    wanted = files_re(corpus, lang)
    folder = corpus.files.replace("{name}", corpus.langs[lang]).rsplit("/", 1)
    shards = [
        Shard(file.path, int(getattr(file, "size", 0) or 0))
        for file in api.list_repo_tree(
            corpus.repo,
            path_in_repo=folder[0] if len(folder) == 2 and "(" not in folder[0] else "",
            repo_type="dataset",
            revision=revision,
            recursive=len(folder) == 2 and "(" in folder[0],
        )
        if wanted.match(file.path)
    ]
    return revision, sorted(shards, key=lambda s: s.name)


def corpus_shards(
    corpus: Corpus, lang: str, out_dir: Path, limit: int = 0
) -> Tuple[str, List[Shard]]:
    """
    The revision and the files of the run. They are kept in `listing.json`, so every
    step of a run - and the rerun after a stop - works on the same files.
    """
    listing = out_dir / "listing.json"
    wanted = files_re(corpus, lang)
    if listing.exists():
        with open(listing) as f:
            saved = json.load(f)
        shards = [Shard(**entry) for entry in saved["shards"]]
        strangers = [s.name for s in shards if not wanted.match(s.name)]
        if strangers:
            raise SystemExit(f"{listing} names {strangers[0]}, not a train file")
        return saved["revision"], shards
    revision, shards = remote_shards(corpus, lang)
    if not shards:
        raise SystemExit(f"{corpus.repo} has no file like {wanted.pattern}")
    if limit:
        shards = shards[:limit]
    # the folders of the clips; the parts of one archive (TatarTTS) share a name
    folders = stems(corpus, shards)
    if len(set(folders)) != len(folders):
        raise SystemExit(f"two files of {corpus.repo} have one name")
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = {
        "repo": corpus.repo,
        "revision": revision,
        "lang": lang,
        "shards": [asdict(s) for s in shards],
    }
    with open(listing, "w") as f:
        json.dump(saved, f, indent=1)
    return revision, shards


def download(corpus: Corpus, name: str, revision: str, raw: Path) -> Path:
    """A file of the repository under `raw`, fetched again after a broken transfer."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
    for attempt in range(RETRIES):
        try:
            hf_hub_download(
                corpus.repo,
                name,
                repo_type="dataset",
                revision=revision,
                local_dir=raw,
                token=token_of(corpus),
            )
            break
        except Exception as exc:
            refused = getattr(getattr(exc, "response", None), "status_code", 0)
            if attempt == RETRIES - 1 or refused in (401, 403, 404):
                raise
            if refused != 429:
                (raw / name).unlink(missing_ok=True)
            # too many requests are counted over five minutes
            time.sleep(300 if refused == 429 else 30 * (attempt + 1))
    return raw / name


# ---------------------------------------------------------------------------
# fetch: Parquet shards with the audio inside
# ---------------------------------------------------------------------------


def first_of(names: Sequence[str], have: Sequence[str]) -> Optional[str]:
    return next((name for name in names if name in have), None)


def clean_text(value: Any) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def speaker_name(value: Any) -> str:
    """A speaker label as one word of the protocol."""
    name = SPEAKER_RE.sub("_", str(value if value is not None else "")).strip("_")
    return name[:64] or "unknown"


def sound(data: bytes) -> Tuple[Optional[float], Optional[int]]:
    """The length in seconds and the sample rate of an audio file in memory."""
    import soundfile as sf

    try:
        info = sf.info(io.BytesIO(data))
    except Exception:
        return None, None
    if not info.samplerate or info.frames <= 0:
        return None, None
    return info.frames / info.samplerate, int(info.samplerate)


def samples_of(column: pa.Array, k: int) -> Optional[np.ndarray]:
    """Row `k` of a column of sample arrays, without a Python list in between."""
    if not column[k].is_valid:
        return None
    start, end = column.offsets[k].as_py(), column.offsets[k + 1].as_py()
    values = column.values.slice(start, end - start)
    return values.to_numpy(zero_copy_only=False)


def write_samples(target: Path, samples: np.ndarray, rate: int) -> None:
    import soundfile as sf

    tmp = target.with_name(target.name + ".tmp")
    audio = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    sf.write(tmp, audio, rate, format="WAV", subtype="PCM_16")
    tmp.replace(target)


def unpack(
    corpus: Corpus, lang: str, archive: Path, target: Path
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Unpack a shard: the audio of its rows into `target`, the rest into rows.

    A clip is written under its place in the shard, `{row:06d}`, never under a name the
    shard gives. A row is left out when its audio is not what the corpus is said to
    have, or when `refuse` says so.
    """
    target.mkdir(parents=True, exist_ok=True)
    shard = pq.ParquetFile(archive)
    have = shard.schema_arrow.names
    audio_name = first_of(corpus.audio, have)
    text_name = first_of(corpus.text, have)
    if audio_name is None or text_name is None:
        raise SystemExit(
            f"{archive.name} has the columns {', '.join(have)}: no audio among "
            f"{corpus.audio} or no text among {corpus.text}"
        )
    audio_type = shard.schema_arrow.field(audio_name).type
    in_bytes = pa.types.is_struct(audio_type) and "bytes" in [
        f.name for f in audio_type
    ]
    rate_name = first_of(corpus.rate, have)
    meta = [
        n
        for n in have
        if n != audio_name and not pa.types.is_nested(shard.schema_arrow.field(n).type)
    ]
    speaker_column = first_of(corpus.speaker, have)
    rows: List[Dict[str, Any]] = []
    left = {"no_audio": 0, "refused": 0}
    row = -1
    # a few rows at a time: a clip is up to some megabytes, more as samples
    for batch in shard.iter_batches(batch_size=16, columns=[audio_name] + meta):
        records = batch.select(meta).to_pylist()
        column = batch.column(audio_name)
        for k, record in enumerate(records):
            row += 1
            name = f"{row:06d}"
            record["text"] = clean_text(record.get(text_name))
            if in_bytes:
                item = column[k].as_py() or {}
                data = item.get("bytes")
                record["audio_path"] = item.get("path")
                if not isinstance(data, bytes) or not data.startswith(
                    MAGIC[corpus.suffix]
                ):
                    left["no_audio"] += 1
                    continue
                seconds, rate = sound(data)
            else:
                if pa.types.is_struct(audio_type):
                    samples = samples_of(column.field("array"), k)
                    rate = column.field("sampling_rate")[k].as_py()
                else:
                    samples = samples_of(column, k)
                    rate = record.get(rate_name) if rate_name else None
                if samples is None or not len(samples) or not rate:
                    left["no_audio"] += 1
                    continue
                rate = int(rate)
                seconds = len(samples) / rate
            if seconds is None or rate is None:
                left["no_audio"] += 1
                continue
            if corpus.refuse is not None and corpus.refuse(record, lang):
                left["refused"] += 1
                continue
            if in_bytes:
                tmp = target / f"{name}{corpus.suffix}.tmp"
                tmp.write_bytes(data)
                tmp.replace(target / f"{name}{corpus.suffix}")
            else:
                write_samples(target / f"{name}{corpus.suffix}", samples, rate)
            if corpus.speaker_of is not None:
                speaker = corpus.speaker_of(record, lang)
            else:
                speaker = record.get(speaker_column) if speaker_column else None
            rows.append(
                {
                    "name": name,
                    "speaker": speaker_name(speaker),
                    "source_duration": seconds,
                    "source_rate": rate,
                    "text": record["text"],
                    **{
                        column_name(n): (
                            None if record.get(n) is None else str(record[n])
                        )
                        for n in corpus.keep
                    },
                }
            )
    return rows, left


def write_rows(corpus: Corpus, out_dir: Path, stem: str, rows: List[Dict]) -> None:
    marker = out_dir / "fetch" / f"{stem}.parquet"
    marker.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=row_schema(corpus))
    tmp = marker.with_name(marker.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(marker)  # the file is unpacked from here on


def fetch_shard(job: Tuple[str, str, str, str, str]) -> Tuple[str, int, Dict[str, int]]:
    """Download one shard, unpack it, write its rows, delete it."""
    corpus_name, lang, name, revision, root = job
    corpus, out_dir = CORPORA[corpus_name], Path(root)
    stem = Shard(name, 0).stem
    archive = download(corpus, name, revision, out_dir / "raw")
    rows, left = unpack(corpus, lang, archive, out_dir / "audio" / stem)
    write_rows(corpus, out_dir, stem, rows)
    archive.unlink(missing_ok=True)
    return name, len(rows), left


def fetch_parquet(
    corpus: Corpus,
    lang: str,
    out_dir: Path,
    revision: str,
    shards: List[Shard],
    jobs: int,
) -> None:
    todo = [s for s in shards if not (out_dir / "fetch" / f"{s.stem}.parquet").exists()]
    if not todo:
        log(f"fetch: all {len(shards)} files are unpacked")
        return
    total = sum(s.size for s in todo)
    # the audio, the files in flight, and room for the output
    need = 2 * total + jobs * max(s.size for s in todo) + 20 * GIB
    out_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    if free < need:
        raise SystemExit(
            f"fetch needs about {need / GIB:.0f} GiB and {out_dir} has "
            f"{free / GIB:.0f} GiB free"
        )
    log(
        f"fetch: {len(todo)} of {len(shards)} files, {total / GIB:.1f} GiB, "
        f"{jobs} at a time"
    )
    size = {s.name: s.size for s in todo}
    done, clips, t0 = 0, 0, time.perf_counter()
    left = {"no_audio": 0, "refused": 0}
    with ProcessPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(
                fetch_shard, (corpus.name, lang, s.name, revision, str(out_dir))
            )
            for s in todo
        ]
        try:
            for n, future in enumerate(as_completed(futures), 1):
                name, count, out = future.result()
                done += size[name]
                clips += count
                for key, value in out.items():
                    left[key] += value
                if n % 10 == 0 or n == len(todo):
                    rate = done / 2**20 / max(time.perf_counter() - t0, 1e-9)
                    log(
                        f"  [{n}/{len(todo)}] {clips:,} clips; "
                        f"{done / GIB:.1f}/{total / GIB:.1f} GiB, {rate:.0f} MiB/s"
                    )
        except BaseException as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise SystemExit(
                f"fetch failed: {type(exc).__name__}: {exc}\n"
                + (
                    f"If access was refused: ask for access to {corpus.repo} on its "
                    "Hugging Face page and log in (`hf auth login`, or HF_TOKEN).\n"
                    if corpus.gated
                    else ""
                )
                + "Run the command again, the files that are unpacked are kept."
            ) from exc
    log(
        f"fetch: {clips:,} clips in {(time.perf_counter() - t0) / 60:.1f} min; left "
        f"out: {left['no_audio']:,} without audio, {left['refused']:,} refused"
    )


# ---------------------------------------------------------------------------
# fetch: TatarTTS, a zip inside a split zip
# ---------------------------------------------------------------------------


class Parts(io.RawIOBase):
    """
    The parts of a split archive as one file, or a stretch of it: `start` and `length`
    are those of the stretch in the parts put end to end.
    """

    def __init__(
        self, paths: Sequence[Path], start: int = 0, length: Optional[int] = None
    ) -> None:
        super().__init__()
        self.files = [open(path, "rb") for path in paths]
        self.sizes = [os.path.getsize(path) for path in paths]
        self.start = start
        self.length = sum(self.sizes) - start if length is None else length
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = (0, self.position, self.length)[whence] + offset
        return self.position

    def read(self, count: int = -1) -> bytes:
        if count < 0:
            count = self.length - self.position
        count = max(0, min(count, self.length - self.position))
        at = self.start + self.position
        self.position += count
        out = []
        for file, size in zip(self.files, self.sizes):
            if not count:
                break
            if at < size:
                take = min(count, size - at)
                file.seek(at)
                out.append(file.read(take))
                count -= take
                at = 0
            else:
                at -= size
        return b"".join(out)

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def close(self) -> None:
        for file in self.files:
            file.close()
        super().close()


def stored_member(paths: Sequence[Path]) -> Tuple[int, int]:
    """
    Where the one member of a split zip lies in its parts put end to end: its start and
    its length. The member is stored without compression, so it can be read in place.
    """
    whole = Parts(paths)
    try:
        head = whole.read(4 + 30)
        if head[:4] != b"PK\x07\x08" or head[4:8] != b"PK\x03\x04":
            raise SystemExit(f"{paths[0].name} does not open a split zip")
        _, _, _, method, _, _, _, packed, length, name_size, extra_size = struct.unpack(
            "<IHHHHHIIIHH", head[4:34]
        )
        whole.seek(34 + name_size)
        extra = whole.read(extra_size)
    finally:
        whole.close()
    if method != 0:
        raise SystemExit(f"the member of {paths[0].name} is compressed")
    at = 0
    while at + 4 <= len(extra):
        header, size = struct.unpack("<HH", extra[at : at + 4])
        if header == 1 and size >= 16:  # the sizes of a member over 4 GiB
            length, packed = struct.unpack("<QQ", extra[at + 4 : at + 20])
        at += 4 + size
    if length != packed or length >= 0xFFFFFFFF and at == 0:
        raise SystemExit(f"the member of {paths[0].name} has no plain length")
    return 34 + name_size + extra_size, length


TATAR_SPEAKERS = ("female", "male")


def fetch_tatar(
    corpus: Corpus, out_dir: Path, revision: str, shards: List[Shard], jobs: int
) -> None:
    todo = [
        w for w in TATAR_SPEAKERS if not (out_dir / "fetch" / f"{w}.parquet").exists()
    ]
    if not todo:
        log("fetch: both speakers are unpacked")
        return
    total = sum(s.size for s in shards)
    out_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    if free < 2 * total + 20 * GIB:
        raise SystemExit(
            f"fetch needs about {(2 * total + 20 * GIB) / GIB:.0f} GiB and {out_dir} "
            f"has {free / GIB:.0f} GiB free"
        )
    log(f"fetch: {len(shards)} parts, {total / GIB:.1f} GiB")
    raw = out_dir / "raw"
    with ThreadPoolExecutor(min(jobs, len(shards))) as pool:
        list(pool.map(lambda s: download(corpus, s.name, revision, raw), shards))
    # the parts in the order they are read in: .z01, .z02, ..., .zip
    paths = sorted(
        (raw / s.name for s in shards), key=lambda p: (p.suffix == ".zip", p.name)
    )
    start, length = stored_member(paths)
    inner = Parts(paths, start, length)
    with zipfile.ZipFile(io.BufferedReader(inner, 1 << 20)) as archive:
        members = {info.filename: info for info in archive.infolist()}
        for who in todo:
            listing = archive.read(f"TatarTTS/{who}/metadata.csv").decode("utf-8")
            rows = []
            for line in listing.splitlines():
                clip, _, text = line.partition("|")
                info = members.get(f"TatarTTS/{who}/wav/{clip.strip()}.wav")
                if not clip.strip().isdigit() or info is None:
                    continue
                data = archive.read(info)
                seconds, rate = sound(data)
                if seconds is None or rate is None:
                    continue
                name = f"{int(clip):06d}"
                target = out_dir / "audio" / who / f"{name}{corpus.suffix}"
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(target)
                rows.append(
                    {
                        "name": name,
                        "speaker": who,
                        "source_duration": seconds,
                        "source_rate": rate,
                        "text": clean_text(text),
                    }
                )
            write_rows(corpus, out_dir, who, rows)
            log(f"  {who}: {len(rows):,} clips")
    inner.close()
    shutil.rmtree(raw, ignore_errors=True)


# ---------------------------------------------------------------------------
# fetch: loose audio files and a table of them
# ---------------------------------------------------------------------------


def fetch_files(
    corpus: Corpus,
    out_dir: Path,
    revision: str,
    shards: List[Shard],
    jobs: int,
    limit: int = 0,
) -> None:
    """
    The files that the train table of the repository names. They are under the folder
    `tree`, in folders of their own or not, and are written to `audio/{tree}` under
    the name of the file alone, which no two of them may share. `limit` takes the
    files of the first folders alone, for a trial.
    """
    from huggingface_hub import HfApi, snapshot_download

    tree = corpus.tree
    if (out_dir / "fetch" / f"{tree}.parquet").exists():
        log("fetch: the files are here")
        return
    raw = out_dir / "raw"
    table = download(corpus, shards[0].name, revision, raw)
    quoting = csv.QUOTE_MINIMAL if corpus.quoted else csv.QUOTE_NONE
    with open(table, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=corpus.delimiter, quoting=quoting)
        records = list(reader)
        header = list(reader.fieldnames or [])
    audio = first_of(corpus.audio, header)
    text = first_of(corpus.text, header)
    speaker = first_of(corpus.speaker, header)
    if audio is None or text is None:
        raise SystemExit(
            f"{shards[0].name} has no column of {corpus.audio} or of {corpus.text}: "
            f"its columns are {header}"
        )
    api = HfApi(token=token_of(corpus))
    listed = {
        file.path
        for file in api.list_repo_tree(
            corpus.repo,
            path_in_repo=tree,
            repo_type="dataset",
            revision=revision,
            recursive=True,
        )
    }

    def name_of(record: Dict[str, Any]) -> Optional[str]:
        """The name a clip is written under, None if its file is not one to take."""
        path = record.get(audio) or ""
        if path not in listed or not path.startswith(f"{tree}/"):
            return None
        if ".." in path.split("/") or not path.endswith(".wav"):
            return None
        name = path.rsplit("/", 1)[1][: -len(".wav")]
        return name if NAME_RE.match(name) else None

    wanted = [r for r in records if name_of(r) is not None]
    log(
        f"fetch: {len(records):,} clips in {shards[0].name}, {len(wanted):,} of them "
        "with a file in the repository"
    )
    folders = sorted({r[audio].rsplit("/", 1)[0] for r in wanted})
    if limit:
        folders = folders[:limit]
        wanted = [r for r in wanted if r[audio].rsplit("/", 1)[0] in folders]
        log(f"fetch: a trial, the {len(wanted):,} clips of {', '.join(folders)}")
    names = [name_of(r) for r in wanted]
    if len(set(names)) != len(names):
        raise SystemExit(f"two files under {tree}/ of {corpus.repo} have one name")
    for attempt in range(3 * RETRIES):
        try:
            snapshot_download(
                corpus.repo,
                repo_type="dataset",
                revision=revision,
                local_dir=raw,
                # `*` is any path under a folder
                allow_patterns=(
                    [f"{folder}/*.wav" for folder in folders]
                    if limit
                    else [f"{tree}/*.wav"]
                ),
                max_workers=jobs,
                token=token_of(corpus),
            )
            break
        except Exception as exc:
            refused = getattr(getattr(exc, "response", None), "status_code", 0)
            if refused != 429 or attempt == 3 * RETRIES - 1:
                raise SystemExit(
                    f"fetch failed: {type(exc).__name__}: {exc}\n"
                    "Log in to Hugging Face (`hf auth login`, or HF_TOKEN) and run the "
                    "command again, the files that are here are kept."
                ) from exc
            # too many requests are counted over five minutes; what is here stays
            log("  the Hub asks to slow down: waiting five minutes")
            time.sleep(300)
    rows = []
    folder = out_dir / "audio" / tree
    folder.mkdir(parents=True, exist_ok=True)
    lang = next(iter(corpus.langs))
    for record, name in zip(wanted, names):
        source = raw / record[audio]
        if not source.is_file():
            continue
        seconds, rate = sound(source.read_bytes())
        if seconds is None or rate is None:
            continue
        shutil.move(str(source), folder / f"{name}{corpus.suffix}")
        if corpus.speaker_of is not None:
            who = corpus.speaker_of(record, lang)
        else:
            who = record.get(speaker) if speaker else None
        rows.append(
            {
                "name": name,
                "speaker": speaker_name(who),
                "source_duration": seconds,
                "source_rate": rate,
                "text": clean_text(record.get(text)),
                **{column_name(n): record.get(n) for n in corpus.keep},
            }
        )
    write_rows(corpus, out_dir, tree, rows)
    shutil.rmtree(raw, ignore_errors=True)
    log(f"fetch: {len(rows):,} clips")


def stems(corpus: Corpus, shards: List[Shard]) -> List[str]:
    """The folders the clips of a corpus are in, under `audio/`."""
    if corpus.kind == "tatar":
        return list(TATAR_SPEAKERS)
    if corpus.kind == "files":
        return [corpus.tree]
    return [shard.stem for shard in shards]


# ---------------------------------------------------------------------------
# protocol: the clips that are taken
# ---------------------------------------------------------------------------


def protocol(
    corpus: Corpus,
    lang: str,
    out_dir: Path,
    shards: List[Shard],
    hours: Optional[float],
) -> None:
    schema = protocol_schema(corpus)
    columns: Dict[str, List[Any]] = {name: [] for name in schema.names}
    column, excluded = corpus.exclude(lang) if corpus.exclude else ("", set())
    no_text = no_file = known = 0
    for stem in stems(corpus, shards):
        marker = out_dir / "fetch" / f"{stem}.parquet"
        if not marker.exists():
            raise SystemExit(f"{stem} is not unpacked; run the fetch step first")
        folder = out_dir / "audio" / stem
        on_disk = set()
        if folder.is_dir():
            on_disk = {
                e.name[: -len(corpus.suffix)]
                for e in os.scandir(folder)
                if e.name.endswith(corpus.suffix)
            }
        for row in pq.read_table(marker).to_pylist():
            if not row["text"]:
                no_text += 1
            elif row["name"] not in on_disk:
                no_file += 1
            elif excluded and row.get(column) in excluded:
                known += 1
            else:
                columns["path"].append(f"{stem}/{row['name']}")
                columns["lang"].append(lang)
                columns["split"].append(SPLIT)
                for name in schema.names[3:]:
                    columns[name].append(row[name])
    table = pa.table(columns, schema=schema)
    if not table.num_rows:
        raise SystemExit("no clip has both a text and a file")
    strangers = [p for p in columns["path"] if not PATH_RE.match(p)]
    if strangers:
        raise SystemExit(f"protocol: {strangers[0]!r} is not the path of a clip")
    said = f"{no_text:,} without a text, {no_file:,} without a file"
    if excluded:
        said += f", {known:,} that another corpus has"
    if hours:
        seconds = np.array(
            [np.nan if d is None else d for d in columns["source_duration"]],
            dtype=float,
        )
        values = []
        for name in corpus.rank:
            values.append(
                np.array(
                    [float(v) if v not in (None, "") else np.nan for v in columns[name]]
                )
            )
        mask, report = select(seconds, values, [False] * len(values), hours)
        report.update(hours_asked=hours, by=list(corpus.rank))
        table = table.filter(pa.array(mask))
        tmp = out_dir / "select.json.tmp"
        with open(tmp, "w") as f:
            json.dump(report, f, indent=1)
        tmp.replace(out_dir / "select.json")
        said += (
            f"; the best {report['kept_hours']:.1f} of {report['hours']:.1f} h by "
            f"{', '.join(corpus.rank)} (limits {report['limits']})"
        )
    tmp = out_dir / "protocol.parquet.tmp"
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_dir / "protocol.parquet")
    kept = table.column("source_duration").to_pylist()
    log(
        f"protocol: {table.num_rows:,} clips, {sum(d or 0.0 for d in kept) / 3600:.1f} h, "
        f"{len(set(table.column('speaker').to_pylist())):,} speakers; left out: {said}"
    )


# ---------------------------------------------------------------------------
# enhance, process, verify
# ---------------------------------------------------------------------------


def restored(corpus: Corpus, out_dir: Path, args) -> bool:
    """True if the pipeline of this run reads the audio that Sidon restored."""
    return corpus.sidon_below is not None and not args.no_sidon


def audio_of(corpus: Corpus, out_dir: Path, args) -> List[str]:
    """The audio the pipeline reads, as its arguments."""
    if restored(corpus, out_dir, args):
        return ["-a", str(out_dir / SIDON_FOLDER), "--audio-suffix", SIDON_SUFFIX]
    return ["-a", str(out_dir / "audio"), "--audio-suffix", corpus.suffix]


def enhance(corpus: Corpus, out_dir: Path, args) -> None:
    run(
        "enhance",
        [sys.executable, "-m", "voxtream.utils.dataset.pipeline.sidon_restore"]
        + ["-m", str(out_dir / "protocol.parquet"), "-a", str(out_dir / "audio")]
        + ["--audio-suffix", corpus.suffix, "-o", str(out_dir / SIDON_FOLDER)]
        + ["--below", str(corpus.sidon_below), "--gpu", str(args.gpu)]
        + ["--workers", str(max(1, args.threads - 2))],
    )


def process(corpus: Corpus, out_dir: Path, args) -> None:
    workers = max(1, args.threads // args.procs - 1)
    run(
        "process",
        pipeline_command(out_dir)
        + audio_of(corpus, out_dir, args)
        + ["--aligner-root", args.aligner_root, "--gpus", str(args.gpu)]
        + ["--procs-per-gpu", str(args.procs), "-nw", str(workers), "--threads", "1"],
    )


def verify(corpus: Corpus, out_dir: Path, args) -> None:
    run(
        "verify",
        [sys.executable, "-m", "voxtream.utils.dataset.pipeline.utterance_check"]
        + ["-m", str(out_dir / "protocol.parquet"), "-o", str(out_dir)]
        + audio_of(corpus, out_dir, args)
        + ["--gpu", str(args.gpu), "-n", str(args.verify_samples)],
    )


def check_access(corpus: Corpus) -> None:
    """Stop with exit code 3 when a gated repository does not let this login in."""
    if not corpus.gated:
        return
    from huggingface_hub import HfApi

    try:
        HfApi().auth_check(corpus.repo, repo_type="dataset")
    except Exception as exc:
        print(
            f"{corpus.repo}: no access ({type(exc).__name__}). Ask for it on its "
            "Hugging Face page and log in (`hf auth login`, or HF_TOKEN).",
            file=sys.stderr,
        )
        raise SystemExit(3) from exc


def show_corpora() -> None:
    for corpus in CORPORA.values():
        gated = " (gated)" if corpus.gated else ""
        print(f"{corpus.name:18} {' '.join(corpus.langs):12} {corpus.repo}{gated}")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("corpus", nargs="?", help="a name of --list")
    p.add_argument(
        "lang", nargs="?", help="a language of the corpus, if it has several"
    )
    p.add_argument("--list", action="store_true", help="show the corpora and exit")
    p.add_argument("-o", "--root", help="output: `{root}/{corpus folder}/{lang}`")
    p.add_argument("--aligner-root", help="checkout that holds aligners/seamless")
    p.add_argument("--no-sidon", action="store_true", help="leave `enhance` out")
    p.add_argument("--gpu", type=int, default=0, help="the one GPU the run uses")
    p.add_argument("--hours", type=float, help="the best hours kept; 0 keeps all")
    p.add_argument(
        "--shards",
        type=int,
        default=0,
        help="first files (folders of loose files) alone, for a trial",
    )
    p.add_argument("--threads", type=int, default=10, help="CPU threads of the run")
    p.add_argument("--procs", type=int, default=2, help="pipeline processes on the GPU")
    p.add_argument("--jobs", type=int, default=4, help="files fetched at a time")
    p.add_argument("--steps", default=",".join(STEPS), help="comma-separated")
    p.add_argument("--keep-audio", action="store_true", help="do not run `clean`")
    p.add_argument("--verify-samples", type=int, default=100)
    args = p.parse_args()

    if args.list:
        show_corpora()
        return
    if args.corpus not in CORPORA:
        raise SystemExit(f"the corpora are {', '.join(CORPORA)}")
    corpus = CORPORA[args.corpus]
    lang = args.lang or (next(iter(corpus.langs)) if len(corpus.langs) == 1 else None)
    if lang not in corpus.langs:
        raise SystemExit(
            f"the languages of {corpus.name} are {', '.join(corpus.langs)}"
        )
    if not args.root:
        raise SystemExit("-o is required")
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
    hours = corpus.hours if args.hours is None else args.hours
    if hours and not corpus.rank:
        raise SystemExit(f"{corpus.name} has nothing to choose its best hours by")
    missing = missing_modules()
    if missing and {"process", "verify"} & set(steps):
        raise SystemExit(
            f"{sys.executable} has no {', '.join(missing)}: this is not the conda env "
            "of the data pipeline"
        )

    out_dir = Path(args.root) / corpus.folder / lang
    if verified(out_dir) and not (out_dir / "audio").is_dir():
        log(f"done, see {out_dir}; delete the directory to redo it")
        return
    check_access(corpus)
    merged = (out_dir / "meta.json").exists()
    revision, shards = corpus_shards(corpus, lang, out_dir, args.shards)
    size = sum(s.size for s in shards) / GIB
    log(
        f"{corpus.repo} at {revision[:12]}: {len(shards)} files, {size:.1f} GiB "
        f"-> {out_dir}"
    )

    t0 = time.perf_counter()
    jobs = max(1, min(args.jobs, args.threads))
    if "fetch" in steps and not merged:
        if corpus.kind == "tatar":
            fetch_tatar(corpus, out_dir, revision, shards, jobs)
        elif corpus.kind == "files":
            fetch_files(corpus, out_dir, revision, shards, jobs, args.shards)
        else:
            fetch_parquet(corpus, lang, out_dir, revision, shards, jobs)
    if "protocol" in steps and not (out_dir / "protocol.parquet").exists():
        protocol(corpus, lang, out_dir, shards, hours)
    if "enhance" in steps and not merged and restored(corpus, out_dir, args):
        if not (out_dir / SIDON_FOLDER / "sidon.json").exists():
            enhance(corpus, out_dir, args)
    if "process" in steps and not merged:
        process(corpus, out_dir, args)
    if "merge" in steps and not merged:
        run("merge", pipeline_command(out_dir) + ["--merge"])
    if "verify" in steps and not verified(out_dir):
        verify(corpus, out_dir, args)
    if "clean" in steps:
        clean(out_dir)
        if (out_dir / SIDON_FOLDER).is_dir():
            log(f"clean: deleting {out_dir / SIDON_FOLDER}")
            shutil.rmtree(out_dir / SIDON_FOLDER)
    log(f"{', '.join(steps)} in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
