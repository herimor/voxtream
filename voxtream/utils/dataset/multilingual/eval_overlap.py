"""
Training utterances that overlap with the evaluation data.

FLEURS-R and Common Voice are also what test sets are made of: FLEURS-Multilingual-102
draws its prompts and sentences from the dev and test splits of FLEURS, the MiniMax set
and Seed-TTS test-en take their prompts from Common Voice, and CV3-Eval has sentences of
Common Voice. An utterance of the training data is left out if

    split   it is of a split that is not for training (FLEURS-R: dev and test),
    audio   its recording is the prompt of a test item,
    text    its transcript is the text of a test item or the transcript of a prompt,
            whoever reads it - unless the text is of one or two words ("no",
            "Firefox": Common Voice has thousands of recordings of such a word, and
            another voice saying it gives nothing of the test away), or
    speaker it is of the speaker of a test prompt (Common Voice): the speaker label of
            a prompt recording that is in the data, and what the speaker embeddings of
            the prompts match - a label whose utterances are as close as
            `SPEAKER_MEAN` to a prompt on average (the same voice under another
            label) and any utterance as close as `SPEAKER_CLIP` (a label that mixes
            voices).

Texts are compared by their letters and digits alone (`text_key`): case, punctuation
and spaces do not count. The embeddings are those of the pipeline (`spk_emb.npy`,
ReDimNet2-B3 of the first 3 s), and a prompt is prepared as the pipeline prepares an
utterance. Of the speakers of a language, one in a thousand is as close as 0.52 to a
prompt on average, and the labelled speaker of a prompt is at 0.5 to 0.76; the limits
are set above that, so what they add is little and sure.

    # 1. the texts and the prompt recordings of the evaluation sets under DATASETS
    python -m voxtream.utils.dataset.multilingual.eval_overlap collect -d DATASETS -w WORK
    # 2. the speaker embeddings of the prompts (on a GPU)
    python -m voxtream.utils.dataset.multilingual.eval_overlap speakers -d DATASETS -w WORK --gpu 0
    # 3. the verdict for every part of the sources that are checked
    python -m voxtream.utils.dataset.multilingual.eval_overlap mark -d DATASETS -w WORK

`collect` writes `WORK/eval_overlap/items.parquet` (`kind`, `key`, `set`), `speakers`
`WORK/eval_overlap/prompts.npz` (the prompts of the MiniMax set and of CV3-Eval;
without it `mark` knows the speakers by their labels alone). A prompt of CV3-Eval
names a speaker only where its own recording is found - an utterance with its
transcript that is as close as `SPEAKER_CLIP` - since each of its hundreds of prompts
has look-alikes among thousands of speakers. `mark` writes
`WORK/parts/{part}/eval_overlap.parquet`, row-aligned with the metadata of the part
(`keep`, `reason`), and `WORK/eval_overlap.csv` with the hours every reason takes per
source and language. `multilingual_alignment_filter.py apply` reads the verdict: such
an utterance gets the reason `evaluation` there, after the limits of its language were
set, so nothing else changes for the utterances that stay.

The evaluation sets are read where `voxtream/utils/test/run.py` reads them: CV3-Eval
(every `text` and `prompt_text`), Seed-TTS (`*.lst`), the MiniMax set (`text/*.txt` and
the prompt files) and FLEURS-Multilingual-102 (its `jsonl`, downloaded into the Hugging Face
cache unless `--fleurs-102` names it).
LibriSpeech is English read speech, which neither source has, and is not read.
"""

import argparse
import csv
import json
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import regex

from voxtream.utils.dataset.multilingual.multilingual_corpus import (
    Part,
    find_parts,
    write_atomic,
)

# the sources that are checked, and the splits of a source that are for training
# (a source that is not named here has no split to leave out)
SOURCES = ("fleurs-r", "commonvoice22-sidon")
TRAIN_SPLITS: Dict[str, Tuple[str, ...]] = {"fleurs-r": ("train",)}
REASONS = ("", "split", "audio", "text", "speaker")
# the sources the prompts of test sets are taken from: their speakers are looked for
SPEAKER_SOURCES = ("commonvoice22-sidon",)
SPEAKER_MEAN = 0.55  # mean cosine similarity of the utterances of a label to a prompt
SPEAKER_CLIP = 0.70  # cosine similarity of one utterance to a prompt

ITEMS = "eval_overlap/items.parquet"
PROMPTS = "eval_overlap/prompts.npz"
VERDICT = "eval_overlap.parquet"

# the folders of the MiniMax set, by the codes of `languages.py`
MINIMAX_LANGUAGES = {
    "arabic": "ar",
    "cantonese": "yue",
    "chinese": "cmn",
    "czech": "cs",
    "dutch": "nl",
    "english": "en",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hindi": "hi",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "spanish": "es",
    "thai": "th",
    "turkish": "tr",
    "ukrainian": "uk",
    "vietnamese": "vi",
}

_NOT_TEXT_RE = regex.compile(r"[^\p{L}\p{M}\p{N}]+")
# a text of this many words or fewer is no overlap by itself
SHORT_WORDS = 2
# scripts that write no spaces between words: there the words cannot be counted
_UNSPACED_RE = regex.compile(
    r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Thai}\p{Lao}\p{Khmer}\p{Myanmar}]"
)
_FLEURS_AUDIO_RE = regex.compile(r"fleurs_([a-z]+(?:_[a-z]+)+)_(\d+)\.wav$")


def text_key(text: str) -> str:
    """The letters and digits of a text, folded: what two spellings of it share."""
    return _NOT_TEXT_RE.sub("", unicodedata.normalize("NFKC", text).casefold())


def is_short(text: str) -> bool:
    """True for a text of at most `SHORT_WORDS` words, in a script that spaces them."""
    if _UNSPACED_RE.search(text):
        return False
    return sum(1 for word in text.split() if text_key(word)) <= SHORT_WORDS


def fleurs_audio_key(config: str, stem: str) -> str:
    return f"fleurs/{config}/{stem}"


# ---------------------------------------------------------------------------
# The evaluation sets
# ---------------------------------------------------------------------------

Items = List[Tuple[str, str, str]]  # kind ("text", "audio"), key, set


def _lines(path: Path) -> List[str]:
    return path.read_text(encoding="utf8", errors="replace").splitlines()


def cv3_eval(root: Path) -> Items:
    out: Items = []
    for path in sorted(root.rglob("*")):
        if path.name in ("text", "prompt_text") and path.is_file():
            for line in _lines(path):
                _, _, text = line.partition(" ")
                out.append(("text", text, "cv3-eval"))
    return out


def seedtts(root: Path) -> Items:
    """`id|prompt transcript|prompt file|text`; the English ids are Common Voice clips."""
    out: Items = []
    for path in sorted(root.rglob("*.lst")):
        for line in _lines(path):
            fields = line.split("|")
            if len(fields) < 4:
                continue
            out.append(("text", fields[1], "seedtts"))
            out.append(("text", fields[3], "seedtts"))
            out.append(("audio", Path(fields[2]).stem, "seedtts"))
    return out


def minimax(root: Path) -> Items:
    out: Items = []
    for path in sorted((root / "text").glob("*.txt*")):
        for line in _lines(path):
            _, _, text = line.partition("|")
            out.append(("text", text, "minimax"))
    for path in sorted((root / "speaker").rglob("*")):
        if path.suffix.lower() in (".mp3", ".wav", ".flac"):
            out.append(("audio", path.stem, "minimax"))
    return out


def fleurs_102(path: Path) -> Items:
    out: Items = []
    for line in _lines(path):
        if not line.strip():
            continue
        item = json.loads(line)
        out.append(("text", item["text"], "fleurs-102"))
        out.append(("text", item.get("ref_text") or "", "fleurs-102"))
        match = _FLEURS_AUDIO_RE.search(item["ref_audio"])
        if match:
            out.append(("audio", fleurs_audio_key(match[1], match[2]), "fleurs-102"))
    return out


def collect(datasets: Path, fleurs_102_path: Optional[Path] = None) -> pa.Table:
    """The texts (as keys) and the prompt recordings of the evaluation sets."""
    datasets = Path(datasets)
    items: Items = []
    readers = (
        ("cv3-eval", cv3_eval),
        ("seedtts_testset", seedtts),
        ("minimax-multilingual-tts", minimax),
    )
    for folder, reader in readers:
        if (datasets / folder).is_dir():
            items += reader(datasets / folder)
        else:
            print(f"{folder}: not under {datasets}, not read")
    if fleurs_102_path is None:
        from voxtream.utils.test.fleurs import PROTOCOL_FILE, prepare_fleurs

        fleurs_102_path = prepare_fleurs() / PROTOCOL_FILE
    items += fleurs_102(Path(fleurs_102_path))

    seen: Set[Tuple[str, str, str]] = set()
    for kind, value, name in items:
        if kind == "text" and is_short(value):
            continue
        key = text_key(value) if kind == "text" else value
        if key:
            seen.add((kind, key, name))
    rows = sorted(seen)
    return pa.table(
        {
            "kind": [row[0] for row in rows],
            "key": [row[1] for row in rows],
            "set": [row[2] for row in rows],
        }
    )


def load_items(work: Path) -> Tuple[Set[str], Set[str]]:
    """The text keys and the audio keys of `collect`."""
    path = Path(work) / ITEMS
    if not path.exists():
        raise SystemExit(f"{path} is not there; run `collect` first")
    table = pq.read_table(path)
    kinds = table.column("kind").to_pylist()
    keys = table.column("key").to_pylist()
    texts = {key for kind, key in zip(kinds, keys) if kind == "text"}
    audio = {key for kind, key in zip(kinds, keys) if kind == "audio"}
    return texts, audio


# ---------------------------------------------------------------------------
# The speakers of the prompts
# ---------------------------------------------------------------------------


# the languages of CV3-Eval that Common Voice has in the training data
CV3_LANGUAGES = ("de", "es", "fr", "it", "ja", "ko", "ru")
_HANGUL_RE = regex.compile(r"\p{Hangul}")
_KANA_RE = regex.compile(r"[\p{Hiragana}\p{Katakana}]")


class Prompt(NamedTuple):
    lang: str
    key: str  # what the recording is known by
    path: Path
    text: str  # the key of its transcript, "" if the set gives none
    free: bool  # its speaker is also looked for by the embedding alone


def prompt_files(datasets: Path) -> List[Prompt]:
    """
    The prompts whose speakers are looked for. Those of the MiniMax set, two a
    language, are matched by their embeddings alone (`free`). CV3-Eval has hundreds a
    language, and among thousands of speakers each of them has a look-alike: there a
    speaker is taken only where the recording of the prompt itself is found, by its
    transcript and its embedding. The prompts of its cross-lingual subsets are of the
    language their script says (Japanese and Korean; the others have no part).
    """
    datasets = Path(datasets)
    out: List[Prompt] = []
    root = datasets / "minimax-multilingual-tts" / "speaker"
    for path in sorted(root.glob("*/*/*")):
        lang = MINIMAX_LANGUAGES.get(path.parent.parent.name)
        if lang and path.suffix.lower() in (".mp3", ".wav", ".flac"):
            out.append(Prompt(lang, path.stem, path, "", True))
    root = datasets / "cv3-eval"
    for scp in sorted(root.rglob("prompt_wav.scp")):
        folder = scp.parent
        texts = dict(
            line.split(" ", 1) for line in _lines(folder / "prompt_text") if " " in line
        )
        of_folder = folder.name if folder.parent.name == "zero_shot" else None
        for line in _lines(scp):
            name, _, rel = line.partition(" ")
            path = root / rel.replace("//", "/")
            text = texts.get(name, "")
            lang = of_folder
            if lang is None:
                lang = "ko" if _HANGUL_RE.search(text) else None
                lang = lang or ("ja" if _KANA_RE.search(text) else None)
            if lang in CV3_LANGUAGES and path.exists() and text_key(text):
                key = str(path.relative_to(datasets))
                out.append(Prompt(lang, key, path, text_key(text), False))
    return out


PROMPT_RATE, ENCODER_RATE, PROMPT_SECONDS, PROMPT_LUFS = 24000, 16000, 3.0, -23.0
_TRIMMER = None  # of a worker process


def prepare_prompt(path: str) -> np.ndarray:
    """
    The head of a prompt file as the speaker encoder takes it, prepared as
    `utterance_pipeline` prepares an utterance: mono, 24 kHz, silence trimmed,
    -23 LUFS, then the first 3 s at 16 kHz (zeros after a shorter one).
    """
    global _TRIMMER
    import soundfile as sf
    import torch
    import torchaudio

    from voxtream.utils.dataset.audio import loudness_gain, measure_loudness
    from voxtream.utils.dataset.pipeline.vad import SilenceTrimmer, TrimConfig

    torch.set_num_threads(1)
    if _TRIMMER is None:
        _TRIMMER = SilenceTrimmer(TrimConfig())
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != PROMPT_RATE:
        audio = torchaudio.functional.resample(
            torch.from_numpy(audio), sr, PROMPT_RATE
        ).numpy()
    trimmed, _ = _TRIMMER(audio, PROMPT_RATE)
    if trimmed is not None:  # the VAD hears no speech in a few prompts: as they are
        audio = trimmed
    loudness = measure_loudness(audio, PROMPT_RATE)
    if loudness is not None:
        audio = audio * np.float32(loudness_gain(loudness, PROMPT_LUFS))
    wav = torchaudio.functional.resample(
        torch.from_numpy(audio), PROMPT_RATE, ENCODER_RATE
    ).numpy()
    out = np.zeros(int(PROMPT_SECONDS * ENCODER_RATE), dtype=np.float32)
    out[: min(len(out), len(wav))] = wav[: len(out)]
    return out


def embed_prompts(files: Sequence[Path], device: str, jobs: int = 16) -> np.ndarray:
    """
    Speaker embeddings [n, 192] of prompt files (ReDimNet2-B3 of `prepare_prompt`).
    The files are prepared by `jobs` processes; the encoder runs on `device`.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    import torch

    from voxtream.utils.dataset.emilia_speaker_encoder import encode_batch, load_model

    paths = [str(path) for path in files]
    if jobs > 1 and len(paths) > 1:
        # fresh processes: the VAD session and torch are not safe to share over a fork
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(min(jobs, len(paths)), mp_context=context) as pool:
            heads = list(pool.map(prepare_prompt, paths, chunksize=8))
    else:
        heads = [prepare_prompt(path) for path in paths]
    batch = torch.from_numpy(np.stack(heads))
    model = load_model(device, "none")
    out = [
        encode_batch(model, batch[start : start + 256].to(device), device)
        for start in range(0, len(paths), 256)
    ]
    return np.concatenate(out).astype(np.float32)


def run_speakers(datasets: Path, work: Path, device: str, jobs: int = 16) -> None:
    files = prompt_files(datasets)
    if not files:
        print("no prompt whose speaker is looked for: nothing written")
        return
    embeddings = embed_prompts([prompt.path for prompt in files], device, jobs)
    path = Path(work) / PROMPTS
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.npz")
    np.savez(
        tmp,
        embedding=embeddings,
        lang=np.asarray([prompt.lang for prompt in files]),
        key=np.asarray([prompt.key for prompt in files]),
        text=np.asarray([prompt.text for prompt in files]),
        free=np.asarray([prompt.free for prompt in files]),
    )
    tmp.replace(path)
    print(f"{len(files)} prompts of {len({prompt.lang for prompt in files})} languages")


class Prompts(NamedTuple):
    """The prompts of a language: embeddings [n, 192], transcript keys, `free`."""

    vectors: np.ndarray
    texts: List[str]
    free: np.ndarray


def load_prompts(work: Path) -> Dict[str, Prompts]:
    """The prompts of `speakers` per language; none if it did not run."""
    path = Path(work) / PROMPTS
    if not path.exists():
        return {}
    with np.load(path) as data:
        langs, vectors = data["lang"], data["embedding"].astype(np.float32)
        texts, free = data["text"], data["free"].astype(bool)
    out = {}
    for lang in np.unique(langs):
        of = langs == lang
        out[str(lang)] = Prompts(vectors[of], [str(t) for t in texts[of]], free[of])
    return out


def of_prompt_speakers(
    part: Part,
    labels: np.ndarray,
    langs: np.ndarray,
    keys: Sequence[str],
    prompt_rows: np.ndarray,
    prompts: Dict[str, Prompts],
) -> np.ndarray:
    """
    The utterances of a part that are of the speaker of a test prompt.

    Args:
        labels: the speaker label of every utterance
        langs: its language
        keys: the key of its transcript
        prompt_rows: true where the recording is known to be a prompt
        prompts: the prompts per language
    """
    out = np.zeros(len(labels), dtype=bool)
    found = prompt_rows.copy()  # the recordings of prompts
    path = part.file("spk_emb.npy")
    for lang in np.unique(langs):
        of_lang = prompts.get(str(lang))
        if of_lang is None or not path.exists():
            continue
        rows = np.flatnonzero(langs == lang)
        vectors = np.asarray(np.load(path, mmap_mode="r")[rows], np.float32)
        _, inverse, counts = np.unique(
            labels[rows], return_inverse=True, return_counts=True
        )
        by_text: Dict[str, List[int]] = defaultdict(list)
        wanted = set(of_lang.texts) - {""}
        for index, row in enumerate(rows):
            if keys[row] in wanted:
                by_text[keys[row]].append(index)
        close = np.zeros(len(rows), dtype=bool)
        for start in range(0, len(of_lang.texts), 64):
            similarity = vectors @ of_lang.vectors[start : start + 64].T
            for k in range(similarity.shape[1]):
                column = similarity[:, k]
                # the recording itself: the transcript of the prompt, in its voice
                same = np.asarray(by_text.get(of_lang.texts[start + k], []), dtype=int)
                found[rows[same[column[same] >= SPEAKER_CLIP]]] = True
                if of_lang.free[start + k]:
                    mean = np.bincount(inverse, weights=column) / counts
                    close |= (mean >= SPEAKER_MEAN)[inverse] | (column >= SPEAKER_CLIP)
        out[rows[close]] = True
    return out | np.isin(labels, np.unique(labels[found]))


# ---------------------------------------------------------------------------
# The verdict of a part
# ---------------------------------------------------------------------------


def audio_keys(part: Part, table: pa.Table) -> List[str]:
    """What a recording of the part is known by in an evaluation set."""
    if part.source.folder == "fleurs-r":
        # `{config}/{split}/{name}`
        return [
            fleurs_audio_key(path.split("/")[0], path.rsplit("/", 1)[-1])
            for path in table.column("path").to_pylist()
        ]
    if "clip" in table.schema.names:
        return table.column("clip").to_pylist()
    return [path.rsplit("/", 1)[-1] for path in table.column("path").to_pylist()]


def verdict(
    part: Part,
    texts: Set[str],
    audio: Set[str],
    prompts: Optional[Dict[str, Prompts]] = None,
) -> np.ndarray:
    """The reason of every utterance of the part, as an index of `REASONS`; 0 keeps."""
    names = pq.read_schema(part.file("metadata.parquet")).names
    # the transcript as the dataset gives it; the normalized one where there is no other
    text_column = "text" if "text" in names else "text_norm"
    label = part.source.speaker if part.source.folder in SPEAKER_SOURCES else None
    wanted = ("path", "clip", "split", "lang", label)
    columns = [name for name in wanted if name and name in names]
    table = pq.read_table(
        part.file("metadata.parquet"), columns=[*columns, text_column]
    )
    reason = np.zeros(len(table), dtype=np.int8)

    # a look-up per utterance: numpy would lay millions of transcripts out at the
    # width of the longest
    keys = [text_key(text or "") for text in table.column(text_column).to_pylist()]
    of_text = [key in texts for key in keys]
    reason[np.asarray(of_text, dtype=bool)] = REASONS.index("text")
    of_audio = np.asarray([key in audio for key in audio_keys(part, table)], dtype=bool)
    if label and label in table.schema.names:
        speakers = of_prompt_speakers(
            part,
            np.asarray(table.column(label).to_pylist()),
            np.asarray(table.column("lang").to_pylist()),
            keys,
            of_audio,
            prompts or {},
        )
        reason[speakers & (reason == 0)] = REASONS.index("speaker")
    reason[of_audio] = REASONS.index("audio")
    train = TRAIN_SPLITS.get(part.source.folder)
    if train and "split" in table.schema.names:
        other = [split not in train for split in table.column("split").to_pylist()]
        reason[np.asarray(other, dtype=bool)] = REASONS.index("split")
    return reason


def run_mark(
    datasets: Path, work: Path, sources: Sequence[str] = SOURCES
) -> List[Dict[str, object]]:
    """Write the verdict of every part of `sources` and the table of what it takes."""
    work = Path(work)
    texts, audio = load_items(work)
    prompts = load_prompts(work)
    summary: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    for part in find_parts(datasets, sources):
        reason = verdict(part, texts, audio, prompts)
        table = pa.table(
            {
                "keep": reason == 0,
                "reason": pa.DictionaryArray.from_arrays(
                    pa.array(reason, type=pa.int8()), pa.array(list(REASONS))
                ),
            }
        )
        write_atomic(
            part.work(work, VERDICT),
            lambda tmp, table=table: pq.write_table(table, tmp, compression="zstd"),
        )
        meta = pq.read_table(
            part.file("metadata.parquet"), columns=["lang", "duration"]
        )
        langs = np.asarray(meta.column("lang").to_pylist())
        hours = meta.column("duration").to_numpy() / 3600.0
        # the utterances the other filters keep, if they have run
        kept = np.ones(len(reason), dtype=bool)
        if part.work(work, "filter.parquet").exists():
            other = pq.read_table(part.work(work, "filter.parquet"))
            names = np.asarray(other.column("reason").to_pylist())
            kept = (names == "") | (names == "evaluation")
        for lang in np.unique(langs):
            rows = langs == lang
            entry = summary[(part.source.folder, str(lang))]
            entry["utterances"] += int(rows.sum())
            entry["hours"] += float(hours[rows].sum())
            for code, name in enumerate(REASONS[1:], start=1):
                of = rows & (reason == code)
                entry[f"utterances_{name}"] += int(of.sum())
                entry[f"hours_{name}"] += float(hours[of].sum())
                entry["hours_lost"] += float(hours[of & kept].sum())
            entry["hours_left"] += float(hours[rows & kept & (reason == 0)].sum())

    out = []
    for (source, lang), entry in sorted(summary.items()):
        row: Dict[str, object] = {"source": source, "lang": lang}
        row["utterances"] = int(entry["utterances"])
        row["hours"] = round(entry["hours"], 2)
        for name in REASONS[1:]:
            row[f"utterances_{name}"] = int(entry[f"utterances_{name}"])
            row[f"hours_{name}"] = round(entry[f"hours_{name}"], 2)
        # of what the other filters keep: what goes and what stays
        row["hours_lost"] = round(entry["hours_lost"], 2)
        row["hours_left"] = round(entry["hours_left"], 2)
        out.append(row)
    if out:
        with open(work / "eval_overlap.csv", "w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)
    touched = [row for row in out if row["hours_lost"]]
    print(
        f"evaluation overlap: {len(touched)} of {len(out)} stores lose "
        f"{sum(float(str(row['hours_lost'])) for row in out):,.1f} h; "
        + ", ".join(
            f"{name} {sum(int(str(row[f'utterances_{name}'])) for row in out):,}"
            for name in REASONS[1:]
        )
        + " utterances"
    )
    return out


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["collect", "speakers", "mark"])
    parser.add_argument("-d", "--datasets", type=Path, required=True)
    parser.add_argument("-w", "--work", type=Path, required=True)
    parser.add_argument(
        "--fleurs-102", type=Path, default=None, help="fleurs_multilingual_102.jsonl"
    )
    parser.add_argument(
        "--sources", default=",".join(SOURCES), help="folders of the sources to check"
    )
    parser.add_argument("--gpu", type=int, default=0, help="for `speakers`")
    parser.add_argument(
        "-j", "--jobs", type=int, default=16, help="processes that prepare the prompts"
    )
    args = parser.parse_args(argv)

    if args.command == "collect":
        table = collect(args.datasets, args.fleurs_102)
        write_atomic(
            args.work / ITEMS,
            lambda tmp: pq.write_table(table, tmp, compression="zstd"),
        )
        kinds = table.column("kind").to_pylist()
        sets = table.column("set").to_pylist()
        for name in sorted(set(sets)):
            n_text = sum(k == "text" and s == name for k, s in zip(kinds, sets))
            n_audio = sum(k == "audio" and s == name for k, s in zip(kinds, sets))
            print(f"{name}: {n_text:,} texts, {n_audio:,} prompt recordings")
    elif args.command == "speakers":
        run_speakers(args.datasets, args.work, f"cuda:{args.gpu}", args.jobs)
    else:
        run_mark(args.datasets, args.work, [s for s in args.sources.split(",") if s])


if __name__ == "__main__":
    main()
