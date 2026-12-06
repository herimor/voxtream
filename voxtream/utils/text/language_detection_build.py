"""
Builds and evaluates the counts of `language_detection.py` from text on this machine.

    python -m voxtream.utils.text.language_detection_build build --datasets DATASETS
    python -m voxtream.utils.text.language_detection_build evaluate \
        --config /path/to/model/config.json [--per-language]

`build` reads the transcripts of the processed corpora (`metadata.parquet` of each
dataset folder under `--datasets`), counts the features of `word_features` per language
and writes `assets/language_detection/language_detector.npz`. Only corpora whose text
may be redistributed in a derived model are read:

  FLEURS-R (train split)          CC BY 4.0      71 languages
  FLEURS-Multilingual-102         CC BY 4.0      the languages the model does not speak
  Common Voice 22 (Sidon)         CC0 1.0        71 languages, plus Latgalian, Setswana
  Common Voice English            CC0 1.0        the English of the Seed-TTS test set
  LibriSpeech-PC                  CC BY 4.0      English
  CML-TTS                         CC BY 4.0      de es fr it nl pl pt
  IndicVoices-R, Rasa             CC BY 4.0      Indic languages
  KazakhTTS2, ClArTTS, YO-CPT-ru  CC BY 4.0      kk, ar, ru
  CoRal-TTS, ManaTTS              CC0 1.0        da, fa
  EuroSpeech, TatarTTS, Webinars  MIT            15 languages, tt, ru
  AkylAI                          Apache 2.0     ky
  WAXAL, OpenSLR 32               CC BY-SA 4.0   am om ti, af

Emilia, WorldSpeech, viVoice, Nord-Parl-TTS, FeruzaSpeech and SASPEECH (non-commercial
licences) are left out.

Held out, never counted: every text of FLEURS-Multilingual-102 for the languages of the
model, 30 % of its texts (by a hash of the text) for the languages it does not speak,
the sentences of the demo prompts, and 2 % of every corpus (by hash). `evaluate` reads
them: the language found for each held-out sentence and whether a piece of another
language was found in it, and the hand-made texts that switch language of
`CODE_SWITCH_CASES`.
"""

import argparse
import glob
import json
import os
import random
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import regex

from voxtream.utils.text import language_detection
from voxtream.utils.text.language_detection import (
    DEFAULT_MODEL_PATH,
    SCRIPT_LANGUAGES,
    UNSUPPORTED,
    DecodingCosts,
    LanguageDetector,
    find_words,
    word_features,
)

# the demo prompts, whose sentences are held out
PROMPTS_REPO = "herimor/voxtream3-prompts"
# the held-out texts `build` sets aside for `evaluate` (outside the repository)
HELD_OUT = Path.home() / ".cache" / "voxtream" / "language_detection_held_out.json"

# dataset folders under --datasets with `{lang}/metadata.parquet`
SOURCES = (
    "commonvoice22-sidon",
    "cml-tts",
    "coral-tts",
    "eurospeech",
    "indicvoices-r",
    "kazakh-tts",
    "mana-tts",
    "rasa",
    "tatar-tts",
    "waxal",
    "webinars",
    "yo-cpt-ru",
    "clartts",
    "akylai",
    "openslr-32",
)
# FLEURS-102 codes that are not those of the detector
FLEURS_CODES = {"arb": "ar", "zh": "cmn", "npi": "ne", "ory": "or"}
# characters of text per language, and the share of each corpus held out
CHAR_BUDGET = 150_000  # per script the counts model the language in
COLLECT_BUDGET = 1_500_000  # what `collect` keeps of a language
HELD_OUT_PERCENT = 2
HELD_OUT_MAX = 200
UNSUPPORTED_EVAL_TENTHS = 3

_LETTERS = regex.compile(r"[^\p{L}]+")


def text_key(text: str) -> str:
    """A text compared without case, punctuation and spaces."""
    return _LETTERS.sub("", text).lower()


def text_hash(text: str) -> int:
    return zlib.crc32(text_key(text).encode("utf-8"))


def classes() -> List[str]:
    """Every language of the detector, in a fixed order."""
    out: List[str] = []
    for codes in SCRIPT_LANGUAGES.values():
        out.extend(c for c in codes if c not in out)
    return out


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------


def fleurs_102(path: Path) -> Dict[str, List[str]]:
    """The texts of FLEURS-Multilingual-102 per language (item and prompt texts)."""
    texts: Dict[str, List[str]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            code = FLEURS_CODES.get(item["language_id"], item["language_id"])
            for text in (item["text"], item["ref_text"]):
                if text not in texts[code]:
                    texts[code].append(text)
    return dict(texts)


def fleurs_protocol() -> Path:
    """The protocol of FLEURS-Multilingual-102, downloaded on first use."""
    from voxtream.utils.test.fleurs import PROTOCOL_FILE, prepare_fleurs

    return prepare_fleurs() / PROTOCOL_FILE


def demo_prompts() -> Path:
    """metadata.jsonl of the demo prompts, downloaded on first use."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(PROMPTS_REPO, "metadata.jsonl", repo_type="dataset"))


def prompt_texts(path: Path) -> Dict[str, List[str]]:
    texts: Dict[str, List[str]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            texts[item["language"]].append(item["text"])
    return dict(texts)


def corpus_texts(root: Path) -> Iterator[Tuple[str, str, List[str]]]:
    """(source, language, texts) of every corpus of `SOURCES`, FLEURS-R and English."""
    fleurs_r = root / "fleurs-r" / "metadata.parquet"
    if fleurs_r.exists():
        df = pd.read_parquet(fleurs_r, columns=["lang", "split", "text"])
        df = df[df["split"] == "train"]
        for lang, group in df.groupby("lang"):
            yield "fleurs-r", str(lang), group["text"].dropna().tolist()
    for source in SOURCES:
        for path in sorted(glob.glob(str(root / source / "*" / "metadata.parquet"))):
            lang = Path(path).parent.name.split("-")[0]  # kk-2 is kk
            df = pd.read_parquet(path, columns=["text"])
            yield source, lang, df["text"].dropna().tolist()
    english: List[str] = []
    seed = root / "seedtts_testset" / "en" / "meta.lst"
    if seed.exists():
        for line in seed.read_text(encoding="utf-8").splitlines():
            fields = line.split("|")
            english.extend(fields[i] for i in (1, 3) if len(fields) > 3)
    yield "common-voice-en", "en", english
    libri = root / "LibriSpeech" / "meta_pc.csv"
    if libri.exists():
        df = pd.read_csv(libri)
        yield "librispeech-pc", "en", df["prompt"].tolist() + df["ref_text"].tolist()


def collect(
    root: Path, fleurs_path: Path, prompts_path: Path
) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, List[str]]]]:
    """
    The training texts per language, and the held-out texts per evaluation set and
    language.
    """
    known = set(classes())
    fleurs = fleurs_102(fleurs_path)
    prompts = prompt_texts(prompts_path)
    held_out: Dict[str, Dict[str, List[str]]] = {
        "fleurs102": {},
        "prompts": prompts,
        "corpus": defaultdict(list),
    }
    excluded: Set[str] = set()
    for texts in prompts.values():
        excluded.update(text_key(t) for t in texts)
    unsupported_train: Dict[str, List[str]] = defaultdict(list)
    for code, texts in fleurs.items():
        if code not in known:
            continue
        if code in UNSUPPORTED:
            evaluation = [
                t for t in texts if text_hash(t) % 10 < UNSUPPORTED_EVAL_TENTHS
            ]
            unsupported_train[code] = [t for t in texts if t not in evaluation]
        else:
            evaluation = texts
        held_out["fleurs102"][code] = evaluation
        excluded.update(text_key(t) for t in evaluation)

    by_source: Dict[str, Dict[str, List[str]]] = defaultdict(dict)
    for source, lang, texts in corpus_texts(root):
        if lang not in known:
            continue
        keep = []
        for text in texts:
            key = text_key(text)
            if not key or key in excluded:
                continue
            if text_hash(text) % 100 < HELD_OUT_PERCENT:
                if len(held_out["corpus"][lang]) < HELD_OUT_MAX:
                    held_out["corpus"][lang].append(text)
                excluded.add(key)
                continue
            keep.append(text)
        by_source[lang][source] = keep
    for code, texts in unsupported_train.items():
        by_source[code]["fleurs102"] = texts

    # up to COLLECT_BUDGET characters per language, taken from its corpora in turn
    train: Dict[str, List[str]] = {}
    for lang, sources in by_source.items():
        rng = random.Random(lang)
        pools = []
        for name in sorted(sources):
            texts = list(dict.fromkeys(sources[name]))
            rng.shuffle(texts)
            pools.append(texts)
        chosen: List[str] = []
        size = 0
        index = 0
        while size < COLLECT_BUDGET and any(index < len(p) for p in pools):
            for pool in pools:
                if index < len(pool):
                    chosen.append(pool[index])
                    size += len(pool[index])
            index += 1
        train[lang] = chosen
    return train, {k: dict(v) for k, v in held_out.items()}


def modelled_scripts(lang: str) -> List[str]:
    """The scripts in which the counts tell `lang` from other languages."""
    return [
        s for s, codes in SCRIPT_LANGUAGES.items() if len(codes) > 1 and lang in codes
    ] or ["-"]


def trim(texts: List[str], budget: int) -> List[str]:
    """The first texts of a language's list, up to `budget` characters."""
    size = 0
    for i, text in enumerate(texts):
        size += len(text)
        if size >= budget:
            return texts[: i + 1]
    return texts


# ---------------------------------------------------------------------------
# Counts
# ---------------------------------------------------------------------------


def han_fold() -> Tuple[str, str]:
    """Traditional Chinese characters and their simplified forms, one for one
    (from zhconv)."""
    import zhconv

    path = Path(zhconv.__file__).parent / "zhcdict.json"
    with open(path, encoding="utf-8") as f:
        table = json.load(f)["zh2Hans"]
    pairs = [
        (k, v)
        for k, v in sorted(table.items())
        if len(k) == 1 and len(v) == 1 and k != v and regex.match(r"\p{Han}", k)
    ]
    return "".join(k for k, _ in pairs), "".join(v for _, v in pairs)


def han_simplified() -> str:
    """The simplified Chinese characters that Taiwan and Hong Kong write otherwise
    ("们", "饭"; not "吃" or "台", which zhconv folds to simplified too)."""
    import zhconv

    path = Path(zhconv.__file__).parent / "zhcdict.json"
    with open(path, encoding="utf-8") as f:
        table = json.load(f)
    to_traditional = table["zh2Hant"]
    simplified = set(han_fold()[1])
    return "".join(
        sorted(
            c
            for c in simplified
            if all(
                table[region].get(c, to_traditional.get(c, c)) != c
                for region in ("zh2TW", "zh2HK")
            )
        )
    )


def count_language(
    args: Tuple[str, List[str], Tuple[str, str]],
) -> Tuple[str, Counter, Dict[str, int]]:
    """The feature counts of one language, from the words of its scripts, and the
    number of features counted in each script."""
    lang, texts, (fold_from, fold_to) = args
    fold = str.maketrans(fold_from, fold_to)
    scripts = {s for s, codes in SCRIPT_LANGUAGES.items() if lang in codes}
    counts: Counter = Counter()
    totals: Counter = Counter()
    for text in texts:
        for word in find_words(text, fold):
            if word.script == "Kana" and "Han" in scripts:
                # the kanji of a Japanese word, as a Han word would come
                for run in regex.findall(r"\p{Han}+", word.form):
                    features = word_features(run, "Han")
                    counts.update(features)
                    totals["Han"] += len(features)
                continue
            if word.script not in scripts:
                continue
            features = word_features(word.form, word.script)
            counts.update(features)
            totals[word.script] += len(features)
    return lang, counts, dict(totals)


def build(
    train: Dict[str, List[str]],
    output: Path,
    min_total: int = 3,
    min_entry: int = 2,
    small_language: int = 200_000,
    workers: int = 8,
) -> None:
    """
    Counts the features and writes the model: the features kept are those seen
    `min_total` times in all; a language keeps the ones it saw `min_entry` times (once,
    for a language with fewer than `small_language` features in all).
    """
    codes = classes()
    # languages of one script alone need no counts
    multi = {c for s, cs in SCRIPT_LANGUAGES.items() if len(cs) > 1 for c in cs}
    fold = han_fold()
    jobs = [(c, train.get(c, []), fold) for c in codes if c in multi]
    scripts = [s for s, cs in SCRIPT_LANGUAGES.items() if len(cs) > 1]
    counts: Dict[str, Counter] = {}
    # (scripts, languages): the features of each language in each script
    totals = np.zeros((len(scripts), len(codes)))
    with ProcessPoolExecutor(workers) as pool:
        for lang, counter, by_script in pool.map(count_language, jobs):
            counts[lang] = counter
            for script, total in by_script.items():
                if script in scripts:
                    totals[scripts.index(script), codes.index(lang)] = total
            print(
                f"  {lang}: {len(train.get(lang, []))} texts, "
                f"{sum(by_script.values()):,} features {by_script}"
            )
    overall: Counter = Counter()
    for counter in counts.values():
        overall.update(counter)
    # a feature must be kept by some language
    kept_somewhere: Set[str] = set()
    for lang, counter in counts.items():
        floor = 1 if totals[:, codes.index(lang)].sum() < small_language else min_entry
        kept_somewhere.update(f for f, c in counter.items() if c >= floor)
    features = sorted(
        f for f, c in overall.items() if c >= min_total and f in kept_somewhere
    )
    index = {f: i for i, f in enumerate(features)}
    rows: List[np.ndarray] = []
    langs: List[np.ndarray] = []
    values: List[np.ndarray] = []
    for lang, counter in counts.items():
        floor = 1 if totals[:, codes.index(lang)].sum() < small_language else min_entry
        kept = [(index[f], c) for f, c in counter.items() if c >= floor and f in index]
        if not kept:
            continue
        ids, cs = zip(*kept)
        rows.append(np.asarray(ids, dtype=np.int64))
        langs.append(np.full(len(ids), codes.index(lang), dtype=np.uint8))
        values.append(np.minimum(np.asarray(cs), 65535).astype(np.uint16))
    row = np.concatenate(rows)
    order = np.argsort(row, kind="stable")
    row, lang_ids, value = (
        row[order],
        np.concatenate(langs)[order],
        np.concatenate(values)[order],
    )
    indptr = np.zeros(len(features) + 1, dtype=np.int64)
    np.add.at(indptr, row + 1, 1)
    indptr = np.cumsum(indptr)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        languages=np.array(codes),
        features=np.frombuffer("\n".join(features).encode("utf-8"), dtype=np.uint8),
        indptr=indptr.astype(np.int32),
        entry_language=lang_ids,
        entry_count=value,
        totals=totals,
        scripts=np.array(scripts),
        han_fold_from=np.array(fold[0]),
        han_fold_to=np.array(fold[1]),
        han_simplified=np.array(han_simplified()),
    )
    print(
        f"{len(features):,} features, {len(row):,} entries -> {output} "
        f"({output.stat().st_size / 2**20:.1f} MiB)"
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

# A piece of another language: (language, words), without the punctuation after them
Piece = Tuple[str, str]
# (text, prior, language of the text, the pieces of other languages, or the lists of
# them that are right); None for a language: an error
CODE_SWITCH_CASES: List[
    Tuple[
        str, Optional[str], Optional[str], Union[List[Piece], Tuple[List[Piece], ...]]
    ]
] = [
    # a piece in another script
    (
        "Вчера смотрел матч Golden State Warriors, а сегодня пойду в кино.",
        None,
        "ru",
        [("en", "Golden State Warriors")],
    ),
    (
        "мне нравится Rolling Stones",
        None,
        "ru",
        [("en", "Rolling Stones")],
    ),
    (
        "मैंने कल office में एक important meeting attend की।",
        None,
        "hi",
        [("en", "office"), ("en", "important meeting attend")],
    ),
    (
        "昨日はStarbucksでコーヒーを飲みました。",
        None,
        "ja",
        [("en", "Starbucks")],
    ),
    (
        "我今天去了Starbucks买咖啡。",
        None,
        "cmn",
        [("en", "Starbucks")],
    ),
    ("佢話佢唔得閒，聽日先嚟。", None, "yue", []),
    # traditional characters: Cantonese, unless the prompt is Mandarin (Taiwan)
    ("我們今天去公園散步，天氣很好。", None, "yue", []),
    ("我們今天去公園散步，天氣很好。", "cmn", "cmn", []),
    ("我们今天去公园散步，天气很好。", None, "cmn", []),
    (
        "ذهبت إلى Starbucks مع أصدقائي.",
        None,
        "ar",
        [("en", "Starbucks")],
    ),
    ("קניתי iPhone חדש אתמול.", None, "he", [("en", "iPhone")]),
    (
        "어제 Netflix에서 영화를 봤어요.",
        None,
        "ko",
        [("en", "Netflix")],
    ),
    (
        "Χθες είδα το Breaking Bad στο Netflix.",
        None,
        "el",
        [("en", "Breaking Bad"), ("en", "Netflix")],
    ),
    ("ฉันชอบดู Netflix ทุกวัน", None, "th", [("en", "Netflix")]),
    (
        "My favourite Russian word is спасибо, it means thank you.",
        None,
        "en",
        [("ru", "спасибо")],
    ),
    (
        "The menu said 寿司 and ramen, so we ordered both.",
        "en",
        "en",
        [("ja", "寿司")],
    ),
    # a piece in the same script
    (
        "Ayer fui al concierto y la banda tocó Sweet Child of Mine, que es mi canción "
        "favorita.",
        None,
        "es",
        [("en", "Sweet Child of Mine")],
    ),
    (
        "Wir haben das Treffen verschoben, because the client was not ready.",
        None,
        "de",
        [("en", "because the client was not ready")],
    ),
    (
        "Il m'a dit simplement « Ich weiß es nicht » et il est parti.",
        None,
        "fr",
        [("de", "Ich weiß es nicht")],
    ),
    (
        "She greeted us with a cheerful bonjour tout le monde and sat down.",
        None,
        "en",
        [("fr", "bonjour tout le monde")],
    ),
    (
        # as many English words as Polish ones: the prompt decides
        "Wczoraj obejrzałem film The Lord of the Rings w kinie.",
        "pl",
        "pl",
        (
            [("en", "The Lord of the Rings")],
            # "film" is English too
            [("en", "film The Lord of the Rings")],
        ),
    ),
    (
        "O meu filme favorito é The Godfather, sem dúvida.",
        None,
        "pt",
        [("en", "The Godfather")],
    ),
    (
        "Hij zei alleen maar c'est la vie en ging weg.",
        None,
        "nl",
        [("fr", "c'est la vie")],
    ),
    (
        "Я сказав йому, а він відповів: «Я не понимаю, о чём ты говоришь».",
        None,
        "uk",
        (
            [("ru", "Я не понимаю, о чём ты говоришь")],
            # "Я не" is Ukrainian too
            [("ru", "понимаю, о чём ты говоришь")],
        ),
    ),
    (
        "Bonjour à tous, merci d'être venus. Guten Abend, meine Damen und Herren.",
        None,
        "fr",
        [("de", "Guten Abend, meine Damen und Herren")],
    ),
    # one text, one language: no piece
    ("Привет, как дела?", None, "ru", []),
    ("Hello, how are you today?", None, "en", []),
    ("Он открыл зам+ок ключом.", None, "ru", []),
    (
        "We need to rec+ord the song again.",
        None,
        "en",
        [],
    ),
    (
        "Él vive en Nueva York desde 2015.",
        None,
        "es",
        [],
    ),
    # the prompt's language decides between close languages
    ("Dobar dan, kako ste danas?", "hr", "hr", []),
    ("Dobar dan, kako ste danas?", "sr", "sr", []),
    ("Dobar dan, kako ste danas?", "bs", "bs", []),
    ("你好，谢谢。", "yue", "yue", []),
    ("你好，谢谢。", "cmn", "cmn", []),
    # languages the model does not speak
    (
        "Se non está afeito a conducir por estradas secundarias, manteña a calma.",
        None,
        "es",
        [],
    ),
    ("ខ្ញុំស្រលាញ់អ្នក", None, None, []),
    ("I love you, ខ្ញុំស្រលាញ់អ្នក.", None, None, []),
]


# the punctuation that goes with the piece before it (`text_pieces`)
TRAILING_PUNCT = ".,!?;:…。，、！？；：،؛۔।"


def tuning_half(text: str) -> bool:
    """Whether a held-out text of a language the model does not speak is for tuning."""
    return text_hash(text) // 10 % 2 == 0


def reads_right(result, lang: str, expected: Optional[str]) -> bool:
    """Whether a text of `lang` is read in `expected`; for a language the model does
    not speak, with the warning that names it (an error if `expected` is None)."""
    if result.language != expected:
        return False
    if expected is None or expected == lang:
        return True
    name = UNSUPPORTED[lang][0]
    return any(warning.startswith(f"{name} ") for warning in result.warnings)


def same_script_switch(result) -> bool:
    """Whether a piece of another language is in a script of the text's language
    (a piece in another script is no mistake)."""
    if result.language is None:
        return False
    scripts = {s for s, codes in SCRIPT_LANGUAGES.items() if result.language in codes}
    if "Han" in scripts:
        scripts.add("Kana")
    return any(
        word.script in scripts
        for code, piece in result.spans
        if code != result.language
        for word in find_words(piece)
    )


def model_languages(path: Path) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return list(json.load(f)["languages"])


def evaluate(
    detector: LanguageDetector,
    held_out: Dict[str, Dict[str, List[str]]],
    per_language: bool = False,
) -> Dict[str, Dict[str, Tuple[int, int, int]]]:
    """
    For each evaluation set and language: (texts, texts read in the right language,
    texts with a piece of another language in the script of the text). The right
    language of a language the model does not speak is the one `UNSUPPORTED` reads it
    as with a warning that names it, or an error (`reads_right`); of those, only the
    texts `tune` does not see are read.
    """
    results: Dict[str, Dict[str, Tuple[int, int, int]]] = {}
    for name, sets in held_out.items():
        results[name] = {}
        for lang, texts in sorted(sets.items()):
            if lang in detector.model_languages:
                expected: Optional[str] = lang
            elif lang in UNSUPPORTED:
                expected = UNSUPPORTED[lang][1]
            else:
                continue
            if name == "fleurs102" and lang in UNSUPPORTED:
                texts = [t for t in texts if not tuning_half(t)]
            right = switched = 0
            for text in texts:
                result = detector.detect(text)
                right += reads_right(result, lang, expected)
                switched += same_script_switch(result)
            results[name][lang] = (len(texts), right, switched)
        total = sum(n for n, _, _ in results[name].values())
        right = sum(r for _, r, _ in results[name].values())
        switched = sum(s for _, _, s in results[name].values())
        if total:
            print(
                f"{name}: {total} texts, language right {right / total:.2%}, "
                f"with a switch {switched / total:.2%}"
            )
            rows = sorted(results[name].items(), key=lambda kv: kv[1][1] / kv[1][0])
            shown = rows if per_language else rows[:12]
            print(
                "  "
                + ", ".join(
                    f"{lang} {r / n:.0%}/{s / n:.0%}" for lang, (n, r, s) in shown
                )
            )
    return results


def other_pieces(result) -> List[Piece]:
    """The pieces of another language than the text's, without the punctuation after
    them."""
    return [
        (code, piece.strip().rstrip(TRAILING_PUNCT).strip())
        for code, piece in result.spans
        if code != result.language
    ]


def case_passes(result, language, pieces) -> bool:
    if result.language != language:
        return False
    right = (pieces,) if isinstance(pieces, list) else pieces
    return language is None or other_pieces(result) in right


def evaluate_code_switch(detector: LanguageDetector) -> int:
    failures = 0
    for text, prior, language, pieces in CODE_SWITCH_CASES:
        result = detector.detect(text, prior=prior)
        ok = case_passes(result, language, pieces)
        failures += not ok
        if not ok:
            print(f"  FAIL {text!r} (prior {prior})")
            print(f"    want {language}: {pieces!r}")
            print(
                f"    got  {result.language}: {other_pieces(result)!r} {result.error}"
            )
    print(f"code switch: {len(CODE_SWITCH_CASES) - failures}/{len(CODE_SWITCH_CASES)}")
    return failures


def latency(detector: LanguageDetector, texts: Sequence[str]) -> None:
    start = time.perf_counter()
    for text in texts:
        detector.detect(text)
    elapsed = (time.perf_counter() - start) / max(len(texts), 1)
    print(
        f"latency: {elapsed * 1000:.1f} ms per text of "
        f"{np.mean([len(t) for t in texts]):.0f} characters"
    )


_TUNE: Dict[str, object] = {}


def _tune_init(languages: List[str], model_path: Path, texts, cases) -> None:
    detector = LanguageDetector(languages, model_path=model_path)
    detector.load()
    _TUNE.update(detector=detector, texts=texts, cases=cases)


def _tune_point(
    costs: DecodingCosts,
) -> Tuple[DecodingCosts, float, float, float, float]:
    """Language right, texts with a switch, texts of a language the model speaks with
    a warning or an error (held-out) and code-switch cases right."""
    detector = _TUNE["detector"]
    assert isinstance(detector, LanguageDetector)
    detector.costs = costs
    right = switched = warned = supported = 0
    texts = _TUNE["texts"]
    assert isinstance(texts, list)
    for lang, expected, text in texts:
        result = detector.detect(text)
        right += reads_right(result, lang, expected)
        switched += same_script_switch(result)
        if lang in detector.model_languages:
            supported += 1
            warned += bool(result.warnings or result.error)
    cases = _TUNE["cases"]
    assert isinstance(cases, list)
    passed = 0
    for text, prior, language, pieces in cases:
        result = detector.detect(text, prior=prior)
        passed += case_passes(result, language, pieces)
    return (
        costs,
        right / len(texts),
        switched / len(texts),
        warned / supported,
        passed / len(cases),
    )


def tune(
    languages: List[str],
    model_path: Path,
    held_out: Dict[str, Dict[str, List[str]]],
    grid: List[DecodingCosts],
    workers: int,
    per_language: int = 25,
) -> None:
    """Scores each point of `grid` on the corpus held-out texts and the cases."""
    texts = []
    for lang, items in sorted(held_out["corpus"].items()):
        if lang in languages:
            expected: Optional[str] = lang
        elif lang in UNSUPPORTED:
            expected = UNSUPPORTED[lang][1]
        else:
            continue
        texts.extend((lang, expected, t) for t in items[:per_language])
    # half of the held-out FLEURS-102 texts of the languages the model does not speak
    # (`TUNING_HALF`); `evaluate` reports the other half apart
    for lang, items in sorted(held_out["fleurs102"].items()):
        if lang in UNSUPPORTED and lang not in languages:
            texts.extend(
                (lang, UNSUPPORTED[lang][1], t) for t in items if tuning_half(t)
            )
    with ProcessPoolExecutor(
        workers,
        initializer=_tune_init,
        initargs=(languages, model_path, texts, CODE_SWITCH_CASES),
    ) as pool:
        results = list(pool.map(_tune_point, grid))
    for costs, right, switched, warned, passed in sorted(
        results, key=lambda r: r[1] - r[2] - r[3] + 0.5 * r[4], reverse=True
    ):
        print(
            f"right {right:.3f} switched {switched:.3f} warned {warned:.4f} "
            f"cases {passed:.3f} | {costs}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("build", "evaluate", "all", "tune"))
    parser.add_argument("--grid", help="tune: JSON list of DecodingCosts fields to try")
    parser.add_argument(
        "--datasets",
        type=Path,
        help="build: the root of the processed corpora (a folder a corpus)",
    )
    parser.add_argument(
        "--fleurs102",
        type=Path,
        help="build: the protocol .jsonl of FLEURS-Multilingual-102 (default: the "
        "copy of `voxtream.utils.test.fleurs`, downloaded on first use)",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        help=f"build: metadata.jsonl of the demo prompts (default: that of "
        f"{PROMPTS_REPO}, downloaded)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="evaluate, tune: config.json of the model, whose `languages` are tested",
    )
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--per-language", action="store_true")
    parser.add_argument("--smoothing", type=float, help="evaluate/tune: SMOOTHING")
    parser.add_argument(
        "--char-budget",
        type=int,
        default=CHAR_BUDGET,
        help="characters of text per language (at most CHAR_BUDGET)",
    )
    parser.add_argument(
        "--cache", type=Path, help="JSON of the collected texts, read if it exists"
    )
    parser.add_argument(
        "--held-out", type=Path, help="JSON of the held-out texts (written by build)"
    )
    args = parser.parse_args()
    building = args.command in ("build", "all") and not (
        args.cache and args.cache.exists()
    )
    if building and args.datasets is None:
        parser.error(f"{args.command} needs --datasets")
    if args.command in ("evaluate", "all", "tune") and args.config is None:
        parser.error(f"{args.command} needs --config")
    held_out_path = args.held_out or HELD_OUT
    if args.smoothing:
        language_detection.SMOOTHING = args.smoothing

    if args.command in ("build", "all"):
        if args.cache and args.cache.exists():
            with open(args.cache, encoding="utf-8") as f:
                train, held_out = json.load(f)
        else:
            train, held_out = collect(
                args.datasets,
                args.fleurs102 or fleurs_protocol(),
                args.prompts or demo_prompts(),
            )
            if args.cache:
                with open(args.cache, "w", encoding="utf-8") as f:
                    json.dump([train, held_out], f, ensure_ascii=False)
        train = {
            lang: trim(texts, args.char_budget * len(modelled_scripts(lang)))
            for lang, texts in train.items()
        }
        print(f"{sum(len(t) for t in train.values()):,} training texts")
        build(train, args.output, workers=args.workers)
        held_out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(held_out_path, "w", encoding="utf-8") as f:
            json.dump(held_out, f, ensure_ascii=False)
    if args.command == "tune":
        with open(held_out_path, encoding="utf-8") as f:
            held_out = json.load(f)
        grid = [DecodingCosts(**point) for point in json.loads(args.grid)]
        tune(model_languages(args.config), args.output, held_out, grid, args.workers)
    if args.command in ("evaluate", "all"):
        with open(held_out_path, encoding="utf-8") as f:
            held_out = json.load(f)
        detector = LanguageDetector(
            model_languages(args.config), model_path=args.output
        )
        start = time.perf_counter()
        detector.load()
        print(f"load: {time.perf_counter() - start:.2f} s")
        evaluate(detector, held_out, args.per_language)
        evaluate_code_switch(detector)
        texts = [t for ts in held_out["fleurs102"].values() for t in ts][::10]
        latency(detector, texts)


if __name__ == "__main__":
    main()
