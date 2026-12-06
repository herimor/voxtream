"""
Transcript filter of the multilingual corpus: utterances whose text cannot be what the
audio says.

Four tests, each per language with the utterances of all its datasets pooled:

    rate        characters per second of audio: too few is a transcript that misses
                speech (or music, or a long silence), too many one that has more than
                was said
    words       unique words per second: a recognizer that loops ("the the the the")
                or a text far too long for its audio
    word length the longest word: text glued together, a URL, a spelled-out code, or
                nothing but one-letter words
    script      a letter of another writing system than the language's, or of its own
                but not of its alphabet ("ø" in German): a word of another language,
                which the phonemizer of this one reads by the wrong rules

The first three are cut where the tails of their histograms begin. The body of a
histogram is close to a normal curve on a log scale, skewed, so each side gets its own
width: the distance from the median to the 16th or 84th percentile is one sigma of
that side, and the limit is `--sigmas` (3.5) of them out. A clean language loses a few
utterances in ten thousand that way and a language with a tail of errors loses the
tail. `thresholds` draws every histogram with its limits (`histograms/{lang}.png`) and
writes the limits to `transcript_thresholds.json`; a language entry with `"fixed":
true` in that file is kept as it is when the step runs again, which is how a limit is
set by hand.

The script test counts, per language, the utterances every letter occurs in. A writing
system is the language's own if `--script-share` (5 %) of its utterances have it; a
letter of an alphabet is in the alphabet of the language if `--letter-share` (0.05 %)
of its utterances have it. Han, Hangul and the two kana are not alphabets: every
character of them is taken. Digits and punctuation are never tested - whether a digit
was read is the business of the alignment filter (`unread`).

A word of another writing system is no fault where the front end of the language reads
it by the rules of the language. The Japanese one does: "NPO" comes out as "enupiio",
"World" as "waarudo". So Latin letters are taken in a Japanese utterance, unless a word
of it fell through to the English rules of espeak-ng (`foreign` of the metadata, as in
"The flowers are blooming"). `TRANSLITERATED` names such languages; no other front end
does it - espeak-ng switches to its English voice, which is not how a Korean or a
Russian speaker says the word.

    python -m voxtream.utils.dataset.multilingual.transcript_filter stats      -d DATASETS -w WORK
    python -m voxtream.utils.dataset.multilingual.transcript_filter thresholds -w WORK
    python -m voxtream.utils.dataset.multilingual.transcript_filter apply      -d DATASETS -w WORK

`stats` writes `transcript.parquet` for every part (`multilingual_corpus.py`): `lang`,
`duration`, `chars`, `words`, `unique` and `max_word` of every utterance, and the
letter counts of the part. The characters are the letters, marks and digits of
`text_norm`; the words are those of the alignment, so a language written without spaces
is counted in the words its phonemizer cut it into. `apply` writes
`transcript_filter.parquet`: `keep`, one column per test, and the letters that failed
the script test. `transcript_filter.csv` in the work root has the share every test
drops per language and source.
"""

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voxtream.utils.dataset.multilingual.multilingual_corpus import (
    Part,
    find_parts,
    pool_map,
    ready,
    single_thread,
    write_atomic,
)

SIGMAS = 3.5
SCRIPT_SHARE = 0.05
LETTER_SHARE = 5e-4
# below this many utterances a language has no histogram to speak of: nothing is cut
MIN_UTTERANCES = 200
FEATURES = ("rate", "words", "word_length")
# writing systems whose characters are not an alphabet to be learned from the data
OPEN_SCRIPTS = frozenset({"Han", "Hangul", "Hiragana", "Katakana"})
_SCRIPT_NAMES = {
    "CJK": "Han",
    "IDEOGRAPHIC": "Han",
    "KANGXI": "Han",
    "HALFWIDTH": "Katakana",
    "KATAKANA-HIRAGANA": "Katakana",
}

# ---------------------------------------------------------------------------
# characters
# ---------------------------------------------------------------------------

_KIND: Dict[str, str] = {}
_SCRIPT: Dict[str, str] = {}


def kind(ch: str) -> str:
    """ "L" for a letter or a mark, "N" for a digit, "" for anything else."""
    known = _KIND.get(ch)
    if known is None:
        major = unicodedata.category(ch)[0]
        known = _KIND[ch] = "L" if major in "LM" else "N" if major == "N" else ""
    return known


def script(ch: str) -> str:
    """
    The writing system of a letter: "Latin", "Cyrillic", "Han", ...; "" for a mark
    that belongs to whatever letter it sits on (a combining accent, a modifier).
    """
    known = _SCRIPT.get(ch)
    if known is None:
        head = unicodedata.name(ch, "").split(" ")[0]
        if head in ("COMBINING", "MODIFIER", ""):
            known = ""
        else:
            known = _SCRIPT_NAMES.get(head, head.capitalize())
        _SCRIPT[ch] = known
    return known


def fold(text: str) -> str:
    """Full-width forms and ligatures as their letters, without case."""
    return unicodedata.normalize("NFKC", text).casefold()


def letter_counts(text: str) -> Tuple[Dict[str, int], int]:
    """(tokens of every letter and mark of a text, its letters, marks and digits)."""
    letters: Dict[str, int] = {}
    total = 0
    for ch, count in Counter(fold(text)).items():
        what = kind(ch)
        if what:
            total += count
            if what == "L":
                letters[ch] = count
    return letters, total


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------

STATS_SCHEMA = pa.schema(
    [
        ("lang", pa.dictionary(pa.int16(), pa.string())),
        ("duration", pa.float32()),
        ("chars", pa.int32()),
        ("words", pa.int32()),
        ("unique", pa.int32()),
        ("max_word", pa.int32()),
    ]
)


def stats_part(task: Tuple[Part, Path, bool]) -> Tuple[str, int]:
    """Features and letter counts of one part; skipped if they are there."""
    part, work, force = task
    out = part.work(work, "transcript.parquet")
    counts_path = part.work(work, "letters.json")
    meta = pq.ParquetFile(part.file("metadata.parquet"))
    if not force and out.exists() and counts_path.exists():
        if pq.ParquetFile(out).metadata.num_rows == meta.metadata.num_rows:
            return part.key, 0
    single_thread()
    table = meta.read(columns=["lang", "duration", "text_norm"])
    langs = table.column("lang").to_pylist()
    durations = table.column("duration").to_numpy()
    texts = table.column("text_norm").to_pylist()
    alignment = pq.ParquetFile(part.file("alignment.parquet"))
    if alignment.metadata.num_rows != len(langs):
        raise SystemExit(f"{part.path}: alignment and metadata differ in rows")

    n = len(langs)
    chars = np.zeros(n, dtype=np.int32)
    words = np.zeros(n, dtype=np.int32)
    unique = np.zeros(n, dtype=np.int32)
    max_word = np.zeros(n, dtype=np.int32)
    utterances: Dict[str, Counter] = defaultdict(Counter)
    tokens: Dict[str, Counter] = defaultdict(Counter)
    row = 0
    for batch in alignment.iter_batches(batch_size=20_000, columns=["word"]):
        for word_list in batch.column(0).to_pylist():
            letters, chars[row] = letter_counts(texts[row] or "")
            lang = langs[row]
            utterances[lang].update(letters.keys())
            tokens[lang].update(letters)
            if word_list:
                words[row] = len(word_list)
                unique[row] = len({fold(word) for word in word_list})
                max_word[row] = max(len(word) for word in word_list)
            row += 1

    result = pa.table(
        {
            "lang": pa.array(langs, type=pa.string()).dictionary_encode(),
            "duration": pa.array(durations, type=pa.float32()),
            "chars": chars,
            "words": words,
            "unique": unique,
            "max_word": max_word,
        }
    ).cast(STATS_SCHEMA)
    write_atomic(out, lambda tmp: pq.write_table(result, tmp, compression="zstd"))
    per_lang = Counter(langs)
    payload = {
        lang: {
            "utterances": per_lang[lang],
            "in_utterances": dict(utterances[lang]),
            "tokens": dict(tokens[lang]),
        }
        for lang in per_lang
    }
    write_atomic(
        counts_path,
        lambda tmp: tmp.write_text(json.dumps(payload, ensure_ascii=False)),
    )
    return part.key, n


def run_stats(parts: Sequence[Part], work: Path, jobs: int, force: bool) -> None:
    # the largest parts first, so that the pool does not end on one of them
    sized = sorted(
        parts,
        key=lambda p: -pq.ParquetFile(p.file("metadata.parquet")).metadata.num_rows,
    )
    done = 0
    for _, n in pool_map(
        stats_part, [(p, work, force) for p in sized], jobs, "transcript stats"
    ):
        done += n
    print(f"transcript stats: {done:,} utterances read, {len(parts):,} parts")


# ---------------------------------------------------------------------------
# thresholds
# ---------------------------------------------------------------------------


def load_stats(parts: Sequence[Part], work: Path) -> Dict[str, np.ndarray]:
    """The features of every part, concatenated, with the part of every row."""
    columns: Dict[str, List[np.ndarray]] = defaultdict(list)
    for index, part in enumerate(parts):
        table = pq.read_table(part.work(work, "transcript.parquet"))
        columns["lang"].append(
            np.asarray(table.column("lang").cast(pa.string()).to_pylist(), dtype=object)
        )
        for name in ("duration", "chars", "words", "unique", "max_word"):
            columns[name].append(table.column(name).to_numpy())
        columns["part"].append(np.full(len(table), index, dtype=np.int32))
    return {name: np.concatenate(blocks) for name, blocks in columns.items()}


def feature_values(stats: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """The three tested values of every utterance."""
    duration = np.maximum(stats["duration"].astype(np.float64), 1e-3)
    return {
        "rate": stats["chars"] / duration,
        "words": stats["unique"] / duration,
        "word_length": stats["max_word"].astype(np.float64),
    }


def first_valley(distance: np.ndarray, limit: float) -> float:
    """
    Where a second hump of a histogram begins, on one side of its median.

    `distance` is how far every value is from the median, in the widths of that side.
    A histogram with two humps - the Mandarin of Emilia has English sentences in it, at
    three times the characters per second - has no tail to speak of between them, and
    the width of the first hump would put the limit in the middle of the second. The
    lowest point between the two is the limit then. Returns `limit` if there is none
    within it.
    """
    step = 0.25
    edges = np.arange(0.0, limit + 4.0 + step, step)
    counts = np.histogram(distance, edges)[0].astype(np.float64)
    smooth = np.convolve(counts, [0.25, 0.5, 0.25], mode="same")
    peak = smooth.max() if len(smooth) else 0.0
    for i in range(int(1.0 / step), int(limit / step)):
        later = smooth[i + 1 :]
        if not len(later) or smooth[i] > 0.2 * peak:
            continue
        top = float(later.max())
        # a rise that is not the noise of a few utterances
        if top >= 1.5 * smooth[i] and top - smooth[i] >= 4.0 * np.sqrt(top) + 1:
            j = i + 1 + int(later.argmax())
            lowest = i + int(smooth[i:j].argmin())
            return float(min(limit, edges[lowest] + 0.5 * step))
    return limit


def tail_limits(
    values: np.ndarray, sigmas: float = SIGMAS, whole: bool = False
) -> Optional[Tuple[float, float]]:
    """
    Where the tails of a histogram begin: `sigmas` one-sided widths from the median on
    a log scale, or the valley before a second hump if that comes first. `whole`
    values are counts: each is spread over its unit before the percentiles are taken,
    and the limits are whole numbers again. None if there are too few values.
    """
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < MIN_UTTERANCES:
        return None
    if whole:
        # a fixed pattern, so the limits of a language do not change from run to run
        x = np.sort(x) + (np.arange(len(x)) * 0.6180339887) % 1.0 - 0.5
    y = np.log(x)
    low, mid, high = np.quantile(y, [0.1587, 0.5, 0.8413])
    limits = []
    for side, width in ((-1.0, mid - low), (1.0, high - mid)):
        width = max(float(width), 1e-6)
        reach = first_valley(side * (y - mid) / width, sigmas)
        limits.append(float(np.exp(mid + side * reach * width)))
    lo, hi = limits
    if whole:
        return float(max(1, round(lo))), float(max(round(hi), round(lo)))
    return lo, hi


# ---------------------------------------------------------------------------
# scripts and alphabets
# ---------------------------------------------------------------------------

# the writing systems of every language of the plan; a language that is not here
# takes the ones that half of its utterances have
SCRIPTS: Dict[str, Tuple[str, ...]] = {
    **{
        lang: ("Latin",)
        for lang in (
            "af az bs ca cs cy da de en es et eu fi fr ga gn haw hr hu id is it ku lb "
            "lt ltg lv mi ms mt nb nl om pl pt ro sk sl sq sv sw tn tr uz vi"
        ).split()
    },
    **{lang: ("Cyrillic",) for lang in "ba be bg kk ky mk mn ru tt uk".split()},
    "sr": ("Cyrillic", "Latin"),
    **{lang: ("Arabic",) for lang in "ar fa ug ur".split()},
    # Pakistan writes Sindhi in Arabic letters (Common Voice), India in Devanagari (Rasa)
    "sd": ("Arabic", "Devanagari"),
    **{lang: ("Devanagari",) for lang in "hi kok mr ne".split()},
    **{lang: ("Bengali",) for lang in "as bn".split()},
    **{lang: ("Ethiopic",) for lang in "am ti".split()},
    **{lang: ("Han",) for lang in "cmn yue".split()},
    "ja": ("Han", "Hiragana", "Katakana"),
    "ko": ("Hangul",),
    "el": ("Greek",),
    "gu": ("Gujarati",),
    "he": ("Hebrew",),
    "hy": ("Armenian",),
    "ka": ("Georgian",),
    "kn": ("Kannada",),
    "ml": ("Malayalam",),
    "my": ("Myanmar",),
    "or": ("Oriya",),
    "pa": ("Gurmukhi",),
    "si": ("Sinhala",),
    "ta": ("Tamil",),
    "te": ("Telugu",),
    "th": ("Thai",),
}


# languages whose front end reads the words of another writing system by its own rules
TRANSLITERATED: Dict[str, Tuple[str, ...]] = {"ja": ("Latin",)}


def language_letters(
    lang: str,
    utterances: int,
    in_utterances: Dict[str, int],
    script_share: float = SCRIPT_SHARE,
    letter_share: float = LETTER_SHARE,
) -> Tuple[List[str], str]:
    """
    (writing systems of a language, its alphabet): the letters of its alphabetic
    writing systems that `letter_share` of its utterances have. `in_utterances` is the
    number of utterances every letter occurs in.
    """
    scripts = list(SCRIPTS.get(lang, ()))
    if not scripts:
        best: Dict[str, int] = {}
        for ch, count in in_utterances.items():
            name = script(ch)
            if name:
                best[name] = max(best.get(name, 0), count)
        # a writing system is in use if its most frequent letter is this common
        scripts = sorted(
            name for name, count in best.items() if count >= 0.5 * utterances
        ) or sorted(
            name for name, count in best.items() if count >= script_share * utterances
        )
    closed = set(scripts) - OPEN_SCRIPTS
    alphabet = sorted(
        (ch for ch, count in in_utterances.items() if script(ch) in closed),
        key=lambda ch: (-in_utterances[ch], ch),
    )
    floor = letter_share * utterances
    return scripts, "".join(ch for ch in alphabet if in_utterances[ch] >= floor)


def foreign_letters(
    text: str, scripts: Sequence[str], alphabet: Any, free: Sequence[str] = ()
) -> str:
    """
    The letters of a text that are not of the language, in the order of the text.
    `free` are writing systems taken whole, whatever the letter.
    """
    out = []
    for ch in dict.fromkeys(fold(text)):
        if kind(ch) != "L":
            continue
        name = script(ch)
        if not name or name in free:
            continue
        if name not in scripts or (name not in OPEN_SCRIPTS and ch not in alphabet):
            out.append(ch)
    return "".join(out)


# set before the workers are forked: lang -> (scripts, alphabet as a set, the writing
# systems its front end reads by its own rules)
LETTERS: Dict[str, Tuple[Tuple[str, ...], frozenset, Tuple[str, ...]]] = {}


def script_part(part: Part) -> List[str]:
    """The foreign letters of every utterance of a part ("" where there are none)."""
    single_thread()
    file = pq.ParquetFile(part.file("metadata.parquet"))
    columns = ["lang", "text_norm"]
    if "foreign" in file.schema_arrow.names:
        columns.append("foreign")
    table = file.read(columns=columns)
    rows = len(table)
    foreign = table.column("foreign").to_pylist() if len(columns) == 3 else [0] * rows
    out = []
    for lang, text, fell_through in zip(
        table.column("lang").to_pylist(), table.column("text_norm").to_pylist(), foreign
    ):
        entry = LETTERS.get(lang)
        if not entry:
            out.append("")
            continue
        scripts, alphabet, read = entry
        out.append(
            foreign_letters(text or "", scripts, alphabet, () if fell_through else read)
        )
    return out


def set_letters(languages: Dict[str, Dict[str, Any]]) -> None:
    global LETTERS
    LETTERS = {
        lang: (
            tuple(entry["scripts"]),
            frozenset(entry["alphabet"]),
            tuple(entry.get("transliterated", ())),
        )
        for lang, entry in languages.items()
    }


def load_letter_counts(
    parts: Sequence[Part], work: Path
) -> Tuple[Counter, Dict[str, Counter]]:
    utterances: Counter = Counter()
    in_utterances: Dict[str, Counter] = defaultdict(Counter)
    for part in parts:
        for lang, entry in json.loads(
            part.work(work, "letters.json").read_text()
        ).items():
            utterances[lang] += entry["utterances"]
            in_utterances[lang].update(entry["in_utterances"])
    return utterances, in_utterances


# ---------------------------------------------------------------------------
# thresholds
# ---------------------------------------------------------------------------


def thresholds_path(work: Path) -> Path:
    return Path(work) / "transcript_thresholds.json"


def load_thresholds(work: Path) -> Dict[str, Any]:
    return json.loads(thresholds_path(work).read_text())


def run_thresholds(
    parts: Sequence[Part],
    work: Path,
    jobs: int,
    sigmas: float = SIGMAS,
    script_share: float = SCRIPT_SHARE,
    letter_share: float = LETTER_SHARE,
    plots: bool = True,
) -> Dict[str, Any]:
    """Fit the limits and the alphabets of every language; write them down."""
    work = Path(work)
    parts = ready(parts, work, "transcript.parquet")
    previous: Dict[str, Any] = {}
    if thresholds_path(work).exists():
        previous = load_thresholds(work).get("languages", {})

    utterances, in_utterances = load_letter_counts(parts, work)
    languages: Dict[str, Dict[str, Any]] = {}
    for lang in sorted(utterances):
        scripts, alphabet = language_letters(
            lang, utterances[lang], in_utterances[lang], script_share, letter_share
        )
        languages[lang] = {
            "utterances": int(utterances[lang]),
            "scripts": scripts,
            "alphabet": alphabet,
            "transliterated": list(TRANSLITERATED.get(lang, ())),
        }
        if previous.get(lang, {}).get("fixed"):
            languages[lang].update(
                {
                    k: previous[lang][k]
                    for k in ("scripts", "alphabet", "transliterated")
                    if k in previous[lang]
                }
            )

    # the limits are those of the utterances written in the language: a hump of
    # English sentences is not what its speaking rate looks like
    set_letters(languages)
    foreign = np.concatenate(
        [
            np.array([bool(found) for found in result], dtype=bool)
            for result in pool_map(script_part, parts, jobs, "scripts", ordered=True)
        ]
    )
    stats = load_stats(parts, work)
    values = feature_values(stats)
    if len(foreign) != len(stats["lang"]):
        raise SystemExit("the statistics are not those of these parts; run `stats`")
    lang_of = stats["lang"].astype(str)
    for lang, entry in languages.items():
        rows = lang_of == lang
        clean = rows & ~foreign
        entry["hours"] = round(float(stats["duration"][rows].sum() / 3600), 2)
        entry["script_drop_pct"] = round(100 * float(foreign[rows].mean()), 3)
        for name in FEATURES:
            limits = tail_limits(
                values[name][clean], sigmas, whole=name == "word_length"
            )
            entry[name] = [round(v, 3) for v in limits] if limits else None
        if previous.get(lang, {}).get("fixed"):
            entry["fixed"] = True
            for name in FEATURES:
                entry[name] = previous[lang].get(name)
        if plots:
            plot_language(
                work / "histograms" / f"{lang}.png",
                lang,
                {name: values[name][clean] for name in FEATURES},
                entry,
            )

    payload = {
        "settings": {
            "sigmas": sigmas,
            "script_share": script_share,
            "letter_share": letter_share,
            "min_utterances": MIN_UTTERANCES,
        },
        "languages": languages,
    }
    write_atomic(
        thresholds_path(work),
        lambda tmp: tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1)),
    )
    print(
        f"transcript thresholds: {len(languages)} languages -> {thresholds_path(work)}"
    )
    return payload


UNITS = {
    "rate": "characters per second",
    "words": "unique words per second",
    "word_length": "longest word, characters",
}
_INK, _MUTED, _SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
_TICKS = [m * 10.0**e for e in range(-3, 4) for m in (1, 2, 5)]
_KEPT, _CUT = "#2a78d6", "#b7d3f6"


def plot_language(
    path: Path, lang: str, values: Dict[str, np.ndarray], entry: Dict[str, Any]
) -> None:
    """The three histograms of a language, with what its limits leave out."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=110, facecolor=_SURFACE)
    for ax, name in zip(axes, FEATURES):
        x = values[name]
        x = x[np.isfinite(x) & (x > 0)]
        ax.set_facecolor(_SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b0afa8")
        ax.tick_params(colors=_MUTED, length=0, labelsize=8)
        ax.yaxis.grid(True, color="#e6e5e0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel(UNITS[name], color=_MUTED, fontsize=9)
        limits = entry.get(name)
        if not len(x):
            continue
        if name == "word_length":
            top = int(min(x.max(), np.quantile(x, 0.9995) * 1.5 + 2))
            edges = np.arange(0.5, top + 1.5)
        else:
            low, high = np.quantile(x, [0.0005, 0.9995])
            edges = np.geomspace(max(low * 0.7, 1e-3), high * 1.4, 90)
            ax.set_xscale("log")
            ticks = [t for t in _TICKS if edges[0] <= t <= edges[-1]]
            ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
            ax.set_xticks([], minor=True)
        counts, _ = np.histogram(x, edges)
        centres = 0.5 * (edges[:-1] + edges[1:])
        kept = np.ones(len(centres), dtype=bool)
        if limits:
            kept = (centres >= limits[0]) & (centres <= limits[1])
        ax.bar(
            edges[:-1],
            counts,
            width=np.diff(edges),
            align="edge",
            color=np.where(kept, _KEPT, _CUT),
            linewidth=0,
        )
        ax.set_yscale("log")
        title = name.replace("_", " ")
        if limits:
            share = 100 * float(((x < limits[0]) | (x > limits[1])).mean())
            for limit in limits:
                ax.axvline(limit, color=_INK, linewidth=1, linestyle=(0, (4, 3)))
            title += f": {limits[0]:g} to {limits[1]:g}, {share:.2f} % outside"
        else:
            title += ": no limits (too few utterances)"
        ax.set_title(title, loc="left", fontsize=10, color=_INK)
    axes[0].set_ylabel("utterances (log scale)", color=_MUTED, fontsize=9)
    fig.suptitle(
        f"{lang}: {entry['utterances']:,} utterances, {entry.get('hours', 0):,.0f} h; "
        "those written in the language. Dark bars are kept, light bars are outside "
        "the dashed limits",
        x=0.01,
        ha="left",
        fontsize=11,
        color=_INK,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=_SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------

FILTER_SCHEMA = pa.schema(
    [
        ("keep", pa.bool_()),
        ("rate_ok", pa.bool_()),
        ("words_ok", pa.bool_()),
        ("word_length_ok", pa.bool_()),
        ("script_ok", pa.bool_()),
        ("foreign_letters", pa.string()),
    ]
)
THRESHOLDS: Dict[str, Any] = {}


def within(values: np.ndarray, limits: Optional[Sequence[float]]) -> np.ndarray:
    if not limits:
        return np.ones(len(values), dtype=bool)
    return (values >= limits[0]) & (values <= limits[1])


def apply_part(task: Tuple[Part, Path]) -> List[Dict[str, Any]]:
    """Write the verdict of a part; returns what every test drops, per language."""
    part, work = task
    foreign = script_part(part)
    table = pq.read_table(part.work(work, "transcript.parquet"))
    if len(table) != len(foreign):
        raise SystemExit(f"{part.key}: the statistics are stale; run `stats --force`")
    stats = {
        name: table.column(name).to_numpy()
        for name in ("duration", "chars", "words", "unique", "max_word")
    }
    langs = np.asarray(table.column("lang").cast(pa.string()).to_pylist(), dtype=object)
    values = feature_values(stats)
    ok = {name: np.ones(len(langs), dtype=bool) for name in FEATURES}
    for lang in set(langs.tolist()):
        rows = langs == lang
        entry = THRESHOLDS.get(lang, {})
        for name in FEATURES:
            ok[name][rows] = within(values[name][rows], entry.get(name))
    script_ok = np.array([not found for found in foreign], dtype=bool)
    keep = script_ok & ok["rate"] & ok["words"] & ok["word_length"]
    result = pa.table(
        {
            "keep": keep,
            "rate_ok": ok["rate"],
            "words_ok": ok["words"],
            "word_length_ok": ok["word_length"],
            "script_ok": script_ok,
            "foreign_letters": pa.array(foreign, type=pa.string()),
        }
    ).cast(FILTER_SCHEMA)
    write_atomic(
        part.work(work, "transcript_filter.parquet"),
        lambda tmp: pq.write_table(result, tmp, compression="zstd"),
    )
    rows_out = []
    for lang in sorted(set(langs.tolist())):
        rows = langs == lang
        hours = stats["duration"][rows].astype(np.float64)
        rows_out.append(
            {
                "lang": lang,
                "source": part.source.folder,
                "utterances": int(rows.sum()),
                "hours": float(hours.sum() / 3600),
                "kept": int(keep[rows].sum()),
                "kept_hours": float(hours[keep[rows]].sum() / 3600),
                "rate": int((~ok["rate"][rows]).sum()),
                "words": int((~ok["words"][rows]).sum()),
                "word_length": int((~ok["word_length"][rows]).sum()),
                "script": int((~script_ok[rows]).sum()),
            }
        )
    return rows_out


SUMMARY_COUNTS = ("utterances", "hours", "kept", "kept_hours", *FEATURES, "script")


def run_apply(parts: Sequence[Part], work: Path, jobs: int) -> List[Dict[str, Any]]:
    """Apply the limits of `transcript_thresholds.json`; write the summary table."""
    global THRESHOLDS
    work = Path(work)
    parts = ready(parts, work, "transcript.parquet")
    THRESHOLDS = load_thresholds(work)["languages"]
    set_letters(THRESHOLDS)
    totals: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    for rows in pool_map(
        apply_part, [(p, work) for p in parts], jobs, "transcript filter"
    ):
        for row in rows:
            for key in ((row["lang"], row["source"]), (row["lang"], "all")):
                for name in SUMMARY_COUNTS:
                    totals[key][name] += row[name]

    table = []
    for (lang, source), entry in sorted(totals.items()):
        n = max(entry["utterances"], 1)
        table.append(
            {
                "lang": lang,
                "source": source,
                "utterances": int(entry["utterances"]),
                "hours": round(entry["hours"], 2),
                "kept_hours": round(entry["kept_hours"], 2),
                "dropped_pct": round(100 * (1 - entry["kept"] / n), 3),
                **{
                    f"{name}_pct": round(100 * entry[name] / n, 3)
                    for name in (*FEATURES, "script")
                },
            }
        )
    import csv

    with open(work / "transcript_filter.csv", "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    everything = [row for row in table if row["source"] == "all"]
    n = sum(row["utterances"] for row in everything)
    hours = sum(row["hours"] for row in everything)
    kept = sum(row["kept_hours"] for row in everything)
    print(
        f"transcript filter: {n:,} utterances, {hours:,.0f} h; "
        f"{kept:,.0f} h kept ({100 * kept / max(hours, 1e-9):.2f} %)"
    )
    return table


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["stats", "thresholds", "apply"])
    parser.add_argument("-d", "--datasets", required=True, help="datasets root")
    parser.add_argument("-w", "--work", required=True, help="work root")
    parser.add_argument("--sources", nargs="*", help="only these source folders")
    parser.add_argument("-j", "--jobs", type=int, default=10)
    parser.add_argument(
        "--sigmas",
        type=float,
        default=SIGMAS,
        help="one-sided widths from the median to a limit",
    )
    parser.add_argument(
        "--script-share",
        type=float,
        default=SCRIPT_SHARE,
        help="share of the utterances that makes a writing system the language's own, "
        "for a language that is not in the table of this module",
    )
    parser.add_argument(
        "--letter-share",
        type=float,
        default=LETTER_SHARE,
        help="share of the utterances a letter needs to be in the alphabet",
    )
    parser.add_argument(
        "--no-plots", action="store_true", help="do not draw the histograms"
    )
    parser.add_argument("--force", action="store_true", help="redo what is there")
    args = parser.parse_args(argv)

    parts = find_parts(Path(args.datasets), args.sources)
    if not parts:
        raise SystemExit(f"no processed dataset under {args.datasets}")
    work = Path(args.work)
    if args.step == "stats":
        run_stats(parts, work, args.jobs, args.force)
    elif args.step == "thresholds":
        run_thresholds(
            parts,
            work,
            args.jobs,
            args.sigmas,
            args.script_share,
            args.letter_share,
            plots=not args.no_plots,
        )
    else:
        run_apply(parts, work, args.jobs)


if __name__ == "__main__":
    main()
