"""
The language of each word of a text, for a text whose language is not given.

The "Auto" language of the demo page reads a text in whatever language it is written,
and switches language inside it where a piece of another language comes: a Russian text
that names "Golden State Warriors", a Hindi sentence with English words in it. The
detector finds those pieces and gives the text as the pieces of each language, which is
how `SpeechGenerator.generate_stream` takes a text that switches language:

    "на матч Golden State Warriors, а сегодня"
    -> language "ru",
       [("ru", "на матч "), ("en", "Golden State Warriors,"), ("ru", " а сегодня")]

It works in four steps, all of them on the text alone:

  - script: a word is a run of letters of one script, so a change of script splits a
    word ("我今天去了Starbucks" is two). Many scripts are a language by themselves
    (Greek, Hangul, kana, Tamil, ...); a script no language of the model writes is
    an error at once (Khmer, Lao, ...),
  - words: inside a script with several languages (Latin, Cyrillic, Arabic, Devanagari,
    Bengali, Ethiopic, Han) a naive Bayes model of the character 1- to 4-grams and the
    whole word gives each language a log-likelihood of the word, smoothed towards
    the counts of all languages (a language with little text looks average where it
    saw nothing), plus a fixed cost for each letter outside the language's alphabet
    ("ы" is not Bulgarian), and for Galician, which has too little text for its
    n-grams to tell it from Spanish and Portuguese, a bonus for words only it writes
    (`MARKER_WORDS`). Chinese characters are folded to simplified ones first, and
    Mandarin or Cantonese is chosen once for the whole text: by the prompt if it is
    one of them (written Chinese reads in either), else by traditional or simplified
    characters and the characters of colloquial Cantonese (`_CANTONESE`); Chinese
    characters are Japanese only in a text with kana in it. The counts are in
    `assets/language_detection/language_detector.npz` (3 MB), built by
    `python -m voxtream.utils.text.language_detection_build build`,
  - pieces: the language of the text is the one that explains the words best with the
    fewest pieces of other languages. A piece costs `DecodingCosts.switch` (less at
    the start of a sentence) and a word leaves the language of the text by no more
    than `word_cap`, so a single ambiguous word or name stays in the language of the
    text while "Golden State Warriors" or a word in another script makes a piece of
    its own (Viterbi decoding over the words, one pass for each candidate language of
    the text). A piece is cheaper after a comma or a colon, and a word as good in
    both languages at the edge of a piece joins it ("no dejes para mañana"). Latin
    words in a text that is a quarter in another script are decoded as the foreign
    ones, and as English but for strong evidence ("Python" in a Chinese text),
  - the language of the text, which the generator gives the prompt, `[EOS]` and
    every row of a piece of its own, so that it colours every piece: the language of most of the
    words of the pieces found, or the prompt's (`prior`) if its share is close
    (`DecodingCosts.main_margin`); a French text quoting Arabic is French. The
    prompt also breaks ties between close languages (bs/hr/sr, ms/id, nb/da) and
    decides between Mandarin and Cantonese.

The detector knows ~30 languages the model does not speak (from FLEURS), so that it can
name them as the language of a whole text. `UNSUPPORTED` gives each one the language of
the model whose front end reads its text best: the text is read in that language, with
a warning. A language without one (Zulu, Pashto, Yoruba, ...) and a script no language
of the model writes (Khmer, ...) are an error that stops the generation. A piece inside
a text is always in a language of the model (a name in a Swahili text is not Xhosa),
but for those scripts.

A "+" before a vowel (written stress) is left in the text and ignored by the detection,
and so is the stress accent U+0301.

Measured on held-out text (`language_detection_build.py evaluate`): the language of
98.0 % of 7,624 FLEURS-Multilingual-102 sentences of 102 languages (a language the
model does not speak counts only with the warning that names it; 99.96 % of those of
the model's languages with their own language as the prior), a piece of another
language in the same script in 0.5 % of them (mostly names: "Recep Tayyip
Erdoğan", "FIC West"), ~3 ms for 100 characters.
Galician is named in about half of its sentences; the rest read as Spanish (or
Portuguese) without the warning.

The counts come from text of FLEURS(-R) (CC BY 4.0), Common Voice 22 (CC0 1.0) and
other corpora under CC BY 4.0, MIT, Apache 2.0 and CC BY-SA 4.0 licences;
`language_detection_build.py` lists them.
"""

import logging
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import regex

from voxtream.resources import resource_path
from voxtream.utils.text.languages import get_language

DEFAULT_MODEL_PATH = resource_path(
    Path("assets") / "language_detection" / "language_detector.npz"
)

# ---------------------------------------------------------------------------
# Scripts and languages
# ---------------------------------------------------------------------------

# The languages the detector tells apart, by the script a word is in. "Han" is a run
# of Chinese characters alone, "Kana" a run with kana in it (Japanese).
SCRIPT_LANGUAGES: Dict[str, Tuple[str, ...]] = {
    "Latin": (
        # the model's
        "af",
        "az",
        "bs",
        "ca",
        "cs",
        "cy",
        "da",
        "de",
        "en",
        "es",
        "et",
        "eu",
        "fi",
        "fr",
        "ga",
        "gn",
        "hr",
        "hu",
        "id",
        "is",
        "it",
        "ku",
        "lt",
        "lv",
        "mi",
        "ms",
        "mt",
        "nb",
        "nl",
        "om",
        "pl",
        "pt",
        "ro",
        "sk",
        "sl",
        "sq",
        "sr",
        "sv",
        "sw",
        "tr",
        "uz",
        "vi",
        # not the model's
        "ast",
        "ceb",
        "ff",
        "fil",
        "gl",
        "ha",
        "ig",
        "jv",
        "kam",
        "kea",
        "lb",
        "lg",
        "ln",
        "ltg",
        "luo",
        "nso",
        "ny",
        "oc",
        "sn",
        "so",
        "tn",
        "umb",
        "wo",
        "xh",
        "yo",
        "zu",
    ),  # fmt: skip
    "Cyrillic": (
        "ba",
        "be",
        "bg",
        "kk",
        "ky",
        "mk",
        "mn",
        "ru",
        "sr",
        "tt",
        "uk",
        "tg",
    ),
    "Arabic": ("ar", "fa", "sd", "ug", "ur", "ckb", "ps"),
    "Devanagari": ("hi", "mr", "ne"),
    "Bengali": ("bn", "as"),
    "Ethiopic": ("am", "ti"),
    "Han": ("cmn", "yue", "ja"),
    "Kana": ("ja",),
    "Hangul": ("ko",),
    "Greek": ("el",),
    "Armenian": ("hy",),
    "Georgian": ("ka",),
    "Hebrew": ("he",),
    "Gurmukhi": ("pa",),
    "Gujarati": ("gu",),
    "Oriya": ("or",),
    "Tamil": ("ta",),
    "Telugu": ("te",),
    "Kannada": ("kn",),
    "Malayalam": ("ml",),
    "Thai": ("th",),
    "Sinhala": ("si",),
    "Lao": ("lo",),
    "Khmer": ("km",),
    "Myanmar": ("my",),
}

# Languages the model does not speak: (name, the language that reads its text instead).
# "Instead" means that the front end of that language reads the text acceptably: same
# script, close spelling, checked on FLEURS sentences with the front ends of
# `voxtream.utils.text.g2p`. None: no language of the model reads it, an error.
UNSUPPORTED: Dict[str, Tuple[str, Optional[str]]] = {
    # Romance and Germanic
    "gl": ("Galician", "es"),  # Spanish-based spelling; pt-br reduces "se" to [sy]
    "ast": ("Asturian", "es"),
    "oc": ("Occitan", "ca"),
    "kea": ("Kabuverdianu", "pt"),  # a Portuguese creole
    "lb": ("Luxembourgish", "de"),
    "ltg": ("Latgalian", "lv"),
    # Austronesian: "ng", "y", "c" as in Indonesian
    "jv": ("Javanese", "id"),
    "ceb": ("Cebuano", "id"),
    "fil": ("Filipino", "id"),
    # Bantu languages with Swahili-like spelling
    "lg": ("Ganda", "sw"),
    "ln": ("Lingala", "sw"),
    "kam": ("Kamba", "sw"),
    "ny": ("Chichewa", "sw"),
    "sn": ("Shona", "sw"),
    "umb": ("Umbundu", "sw"),
    "nso": ("Northern Sotho", "sw"),
    "tn": ("Setswana", "sw"),
    # Cushitic, as Oromo; "x" and "c" are other sounds
    "so": ("Somali", "om"),
    # no language of the model reads these
    "zu": ("Zulu", None),  # clicks (c, q, x)
    "xh": ("Xhosa", None),
    "ha": ("Hausa", None),
    "ig": ("Igbo", None),
    "yo": ("Yoruba", None),
    "wo": ("Wolof", None),
    "ff": ("Fulah", None),
    "luo": ("Luo", None),
    # letters the front ends of the script spell out by name
    "tg": ("Tajik", None),  # Cyrillic with ҳ ҷ қ ӣ ӯ
    "ps": ("Pashto", None),  # Arabic script with ټ ډ ړ ښ ږ ځ څ
    "ckb": ("Central Kurdish", None),  # Arabic script; the model's Kurdish is Latin
    # scripts no language of the model writes
    "si": ("Sinhala", None),
    "lo": ("Lao", None),
    "km": ("Khmer", None),
    "my": ("Burmese", None),
}

# Words only one language writes, for a language with too little text in the counts
# to tell it from its neighbours by the n-grams alone: Galician has ~70 FLEURS
# sentences, Spanish and Portuguese hundreds of thousands. Each one is its weight
# times `DecodingCosts.marker_word` for its language. None of them is in the Spanish
# or Portuguese text of the counts (`language_detection_build.py`), nor (as far as
# its ~70 sentences tell) Asturian; "non" is in Italian, French and Asturian, and
# weighs half.
MARKER_WORDS: Dict[str, Dict[str, float]] = {
    "gl": {
        **dict.fromkeys(
            """
            ademais algunha algunhas alguén algúns aínda cando catro chamo chuvia
            chámome coa coas concello cun decembro deica despois dicir dixen dunha
            durmir dúas entón estiven febreiro fillo fixen galega grazas gústame houbo
            hoxe igrexa imos irmá irmán mañá mentres miña moita moitas moito moitos máis
            mércores ningunha ningures ninguén noso nunha ollos onte polas puiden quixen
            rapaza sodes súa tamén teñen teño tiven traballar traballo tódalas tódolos
            túa unha veciños venres vexo vostede vostedes xaneiro xeito xeral xeración
            xestión xogar xornal xoves xullo xunto xuntos xustiza xuño
            """.split(),
            1.0,
        ),
        "non": 0.5,
    },
}
# and endings: "interaccións" (es "-ciones", pt "-ções"), "psicoloxía" ("-logía",
# "-logia"), "paisaxe" ("-aje", "-agem")
MARKER_ENDINGS: Dict[str, regex.Pattern] = {
    "gl": regex.compile(r"(?:[cs]ións|oxías?|[^i]axes?)$"),
}

# the scripts of the regular expression of a word, in the order they are tried
_REGEX_SCRIPTS = [
    s for s in SCRIPT_LANGUAGES if s not in ("Han", "Kana")
]  # Han and kana are one group, split after the match


@dataclass
class DecodingCosts:
    """
    The costs of the decoding, in units of a word's (scaled) log-likelihood. Tuned on
    held-out sentences (no switch in a text of one language) and on hand-made texts
    that switch (`language_detection_build.py tune`).
    """

    # the n-gram log-likelihood of a word is scaled by this: naive Bayes counts every
    # n-gram as if it were independent evidence, which it is not
    temperature: float = 0.05
    # the most a word counts against a language as a reason to leave the language
    # of the text, and against the language of the text
    word_cap: float = 4.0
    main_cap: float = 10.0
    # each letter of a word the language does not write
    foreign_letter: float = 2.0
    # a piece of another language, and one that starts a sentence
    switch: float = 6.0
    sentence_switch: float = 3.0
    # and one after a comma, colon, dash or quote ("..., pero el equipo")
    clause_switch: float = 4.5
    # each word of a piece of another language
    foreign_word: float = 0.3
    # the language of the voice prompt as the language of the text
    prior: float = 3.5
    # a language the model does not speak as the language of the text (or a piece in
    # a script no language of the model writes), and for each word of the text: the
    # detector has only ~70 sentences of most of them, which makes them likelier than
    # the others for names
    unsupported: float = 2.0
    unsupported_word: float = 0.2
    # and more for one that no language of the model reads instead, which stops the
    # generation (a script no language of the model writes aside)
    unreadable: float = 3.0
    # a text of fewer words is too short to be called a language the model does not
    # speak
    unsupported_min_words: int = 3
    # the language of the text is the one with the largest share of the words, or
    # the prompt's if its share is within this share of the text of it
    main_margin: float = 0.2
    # and without the prompt's, the decoding's choice stays within this share (it
    # saw which language holds the sentence together; "Wir haben das Treffen
    # verschoben, because the client was not ready" is German)
    main_keep: float = 0.1
    # a word next to a piece of another language joins it if its score in that
    # language is at least its score in the language of the text less this
    edge_margin: float = 0.0
    # each word of `MARKER_WORDS`, for its language
    marker_word: float = 5.0
    # a piece of another language is most often English, and more so in a script the
    # language of the text does not write (a name or a brand in a Chinese or Russian
    # text: "Python" is not Welsh)
    foreign_bonus: Dict[str, float] = field(default_factory=lambda: {"en": 1.5})
    foreign_script_bonus: Dict[str, float] = field(default_factory=lambda: {"en": 4.0})
    # Mandarin or Cantonese, for all the Chinese characters of a text at once
    # (`LanguageDetector._chinese`; the prior decides if it is one of them): a text of
    # more traditional than simplified characters is Cantonese (Hong Kong; Taiwan's
    # Mandarin takes the prior), one of more simplified ones Mandarin, and each
    # character only colloquial Cantonese writes ("嘅", "咗", "哋", ...) leans to
    # Cantonese. The words themselves do not count: the counts have Mandarin of
    # FLEURS alone (news), so that any colloquial word looks Cantonese
    han_traditional: float = 4.0
    han_simplified: float = 4.0
    cantonese_char: float = 3.0


# the share of the letters of a text in scripts other than Latin that makes the
# decoding take its Latin words as the foreign ones (the language of the text is
# chosen after it, by the share of the words)
MAIN_SCRIPT_SHARE = 0.25
# a letter is in a language's alphabet if it is this share of its letters
ALPHABET_SHARE = 2e-5
# Dirichlet smoothing of the counts towards the counts of all languages together: a
# language with little text (the ones the model does not speak have ~70 sentences)
# looks like the average of its script where it saw nothing
SMOOTHING = 20_000.0

_APOSTROPHES = "'’ʼʻ‘`´"
_STRESS = "+"
# U+0301 / U+0300: a stress accent over a vowel ("замо́к")
_ACCENTS = {0x301: None, 0x300: None}
_SENTENCE_END = regex.compile(r"[.!?。！？…؟।॥።\n]")
_CLAUSE_END = regex.compile(r"[,;:،؛、，；：\"«»“”„()\[\]—–]")
_ANY_LETTER = regex.compile(r"\p{L}")
# as `voxtream.utils.generator.text` has it
_LEADING_PUNCT_RE = regex.compile(r"\s*[.,!?;:…。，、！？；：،؛۔।]+")
_HAN = regex.compile(r"\p{Han}")
_KANA = regex.compile(r"[\p{Hiragana}\p{Katakana}ー]")
# characters of colloquial Cantonese that Mandarin does not write (or hardly: "唔" is
# an interjection in it), in traditional and simplified form
_CANTONESE = "嘅咗哋唔冇佢喺嚟啲嘢咁噉乜嗰睇畀啱咩嘞啫攞搵揾諗谂瞓攰冚乸嘥喐㗎喎啩嚿餸"


def _word_pattern() -> regex.Pattern:
    inner = "[" + regex.escape(_APOSTROPHES + _STRESS) + "]"
    groups = []
    for script in _REGEX_SCRIPTS:
        letter = rf"[\p{{{script}}}&&[\p{{L}}\p{{M}}]]"
        # marks of no script, and the Arabic tatweel (a stretched joining line)
        body = rf"(?:{letter}|\p{{Zinh}}|\u0640)"
        groups.append(rf"(?P<{script}>\+?{letter}(?:(?:{body}|{inner})*{body})?)")
    han = r"[\p{Han}\p{Hiragana}\p{Katakana}ー々〆ヶ]"
    groups.append(rf"(?P<Han>{han}+)")
    # letters of any other script
    groups.append(r"(?P<Other>\+?\p{L}[\p{L}\p{M}]*)")
    return regex.compile("|".join(groups), regex.V1)


_WORD_RE = _word_pattern()


@dataclass
class Word:
    start: int
    end: int
    script: str  # a key of SCRIPT_LANGUAGES, or "Other:<script name>"
    form: str  # normalized for the model


def normalize_word(form: str) -> str:
    """A word as the model counts it: NFKC, lower case, no stress marks, one kind of
    apostrophe."""
    form = form.replace(_STRESS, "")
    for apostrophe in _APOSTROPHES[1:]:
        form = form.replace(apostrophe, "'")
    form = unicodedata.normalize("NFKC", form).lower()
    return form.translate(_ACCENTS)


def script_name(char: str) -> str:
    """The script of a letter, from its Unicode name ("TIBETAN LETTER KA": Tibetan)."""
    try:
        return unicodedata.name(char).split()[0].title()
    except ValueError:
        return "Unknown"


def find_words(text: str, han_fold: Optional[Dict[int, str]] = None) -> List[Word]:
    """
    The words of a text: runs of letters of one script. `han_fold` maps traditional
    Chinese characters to simplified ones (`_Model.han_fold`), so that Mandarin and
    Cantonese are told apart by their words, not by the characters they are written in.
    """
    words = []
    for match in _WORD_RE.finditer(text):
        script = match.lastgroup or "Other"
        form = match.group()
        if script == "Han":
            script = "Kana" if _KANA.search(form) else "Han"
            if han_fold:
                form = form.translate(han_fold)
        elif script == "Other":
            letter = form.lstrip(_STRESS)[:1]
            name = script_name(letter)
            script = name if name in SCRIPT_LANGUAGES else "Other:" + name
        words.append(Word(match.start(), match.end(), script, normalize_word(form)))
    return words


# the letters of an average word in the scripts written without spaces between
# words (a run of them is one `Word`)
_LETTERS_PER_WORD = {"Han": 1.5, "Kana": 1.5, "Thai": 4.0}


def word_count(word: Word) -> float:
    """
    How many words a `Word` is: one, but for a run of a script written without
    spaces. The share of a language in a text is its share of the words: the
    function words that make a sentence one language's are short ("मैंने कल office
    में एक important meeting attend की" is Hindi), so letters would favour the
    other.
    """
    per_word = _LETTERS_PER_WORD.get(word.script)
    if per_word is None:
        return 1.0
    return max(1.0, sum(1 for c in word.form if c.isalpha()) / per_word)


def word_features(form: str, script: str) -> List[str]:
    """
    The features of a word: its character n-grams (1 to 4, 1 to 3 for Han) with a
    space on each side, and the word itself ("\\t" before it) when it is longer than 2.
    """
    padded = f" {form} "
    top = 3 if script in ("Han", "Kana") else 4
    features = [c for c in form]
    for n in range(2, top + 1):
        features.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    if len(form) > 2 and script not in ("Han", "Kana"):
        features.append("\t" + form)
    return features


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class LanguageDetection:
    # main language of the text, a model language; None if error
    language: Optional[str]
    # (language, piece) in order, the whole text, as detected (after mapping): the
    # text that `SpeechGenerator.generate_stream` takes
    spans: List[Tuple[str, str]] = field(default_factory=list)
    # human-readable, e.g. "Galician is not supported: read as Spanish (es)"
    warnings: List[str] = field(default_factory=list)
    # set when an unsupported language has no similar supported one; generation must
    # not run
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class _Model:
    """The n-gram counts: for each feature, the languages that have it and how often."""

    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            self.languages: List[str] = [str(c) for c in data["languages"]]
            features = bytes(data["features"]).decode("utf-8").split("\n")
            self.indptr = data["indptr"].astype(np.int64)
            self.entry_language = data["entry_language"].astype(np.int64)
            counts = data["entry_count"].astype(np.float32)
            # features counted per language and script: Serbian in Latin and Cyrillic
            totals = data["totals"].astype(np.float64)
            self.scripts: List[str] = [str(s) for s in data["scripts"]]
            traditional = str(data["han_fold_from"])
            folded = str(data["han_fold_to"])
            # the simplified characters Taiwan and Hong Kong write otherwise
            simplified = (
                str(data["han_simplified"]) if "han_simplified" in data else folded
            )
        self.han_fold = str.maketrans(traditional, folded)
        self.traditional = frozenset(traditional)
        self.simplified = frozenset(simplified) - self.traditional
        self.cantonese = frozenset(_CANTONESE.translate(self.han_fold))
        self.index = {f: i for i, f in enumerate(features)}
        # log P(f | L) = log(c + b P(f)) - log(N_L + b), P(f) the share of f in the
        # counts of all languages. The part log(b P(f)) is the same in every language
        # and left out: what is left is the part of a feature the language has never
        # seen (one row per script), and what a seen one adds to it.
        self.unseen = (-np.log(totals + SMOOTHING)).astype(np.float32)
        self.script_row = {script: i for i, script in enumerate(self.scripts)}
        lengths = np.diff(self.indptr)
        feature_total = np.add.reduceat(np.append(counts, 0), self.indptr[:-1])
        feature_total *= lengths > 0
        background = SMOOTHING * feature_total / counts.sum()
        self.gain = np.log1p(counts / np.repeat(background, lengths)).astype(np.float32)
        self.position = {code: i for i, code in enumerate(self.languages)}
        self._alphabets(features, counts)

    def _alphabets(self, features: List[str], counts: np.ndarray) -> None:
        """
        The letters each language writes: those it has at least `ALPHABET_SHARE` of
        its letters (once for a Chinese character), so that a few foreign words in
        its text do not count.
        """
        letters = [i for i, f in enumerate(features) if len(f) == 1 and f.isalpha()]
        self.letter_row = {features[i]: row for row, i in enumerate(letters)}
        self.alphabet = np.zeros((len(letters), len(self.languages)), dtype=bool)
        seen = np.zeros_like(self.alphabet, dtype=np.float64)
        for row, i in enumerate(letters):
            span = slice(self.indptr[i], self.indptr[i + 1])
            seen[row, self.entry_language[span]] = counts[span]
        han = np.array([_HAN.match(features[i]) is not None for i in letters])
        share = np.maximum(ALPHABET_SHARE * seen[~han].sum(axis=0), 1.0)
        self.alphabet[~han] = seen[~han] >= share
        self.alphabet[han] = seen[han] >= 1

    def strangers(self, words: List[Word]) -> np.ndarray:
        """The letters of each word outside each language's alphabet."""
        out = np.zeros((len(words), len(self.languages)), dtype=np.float32)
        for row, word in enumerate(words):
            rows = [self.letter_row[c] for c in word.form if c in self.letter_row]
            if rows:
                out[row] = (~self.alphabet[rows]).sum(axis=0)
        return out

    def scores(self, words: List[Word]) -> np.ndarray:
        """The log-likelihood of each word in each language, (words, languages)."""
        rows: List[int] = []
        ids: List[int] = []
        for row, word in enumerate(words):
            for feature in word_features(word.form, word.script):
                i = self.index.get(feature)
                if i is not None:
                    rows.append(row)
                    ids.append(i)
        if not ids:
            return np.zeros((len(words), len(self.languages)), dtype=np.float32)
        id_array = np.asarray(ids, dtype=np.int64)
        row_array = np.asarray(rows, dtype=np.int64)
        found = np.bincount(row_array, minlength=len(words)).astype(np.float32)
        script_rows = [self.script_row.get(w.script, 0) for w in words]
        out = found[:, None] * self.unseen[script_rows]
        starts = self.indptr[id_array]
        lengths = self.indptr[id_array + 1] - starts
        total = int(lengths.sum())
        if total:
            offsets = np.repeat(starts - np.cumsum(lengths) + lengths, lengths)
            entries = offsets + np.arange(total)
            np.add.at(
                out,
                (np.repeat(row_array, lengths), self.entry_language[entries]),
                self.gain[entries],
            )
        return out


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


def _language_name(code: str) -> str:
    if code in UNSUPPORTED:
        return UNSUPPORTED[code][0]
    try:
        return get_language(code).name
    except KeyError:
        return code


def _quote(piece: str, limit: int = 40) -> str:
    piece = " ".join(piece.split())
    return piece if len(piece) <= limit else piece[: limit - 1] + "…"


class LanguageDetector:
    """
    The language of each word of a text, among the languages of a model.

    Args:
        model_languages: `ModelConfig.languages`; the detection names no other language
        logger: where the loading of the model is logged
        model_path: the counts (`DEFAULT_MODEL_PATH` if not given); loaded at the first
            `detect`, once, under a lock
    """

    def __init__(
        self,
        model_languages: Sequence[str],
        logger=None,
        model_path: Optional[str] = None,
    ):
        self.model_languages = list(model_languages)
        self.logger = logger or logging.getLogger(__name__)
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.costs = DecodingCosts()
        self._model: Optional[_Model] = None
        self._lock = threading.Lock()

    # -- set-up ---------------------------------------------------------------

    def load(self) -> None:
        """Load the counts now rather than at the first `detect`."""
        self._get_model()

    def _get_model(self) -> _Model:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    start = time.perf_counter()
                    model = _Model(self.model_path)
                    self._setup(model)
                    self._model = model
                    self.logger.info(
                        f"Language detector: {len(model.languages)} languages, "
                        f"{len(model.index):,} features, loaded in "
                        f"{time.perf_counter() - start:.2f} s"
                    )
        return self._model

    def _setup(self, model: _Model) -> None:
        languages = model.languages
        count = len(languages)
        self._script_mask: Dict[str, np.ndarray] = {}
        for script, codes in SCRIPT_LANGUAGES.items():
            mask = np.zeros(count, dtype=bool)
            for code in codes:
                if code in model.position:
                    mask[model.position[code]] = True
            self._script_mask[script] = mask
        self._supported = np.array([c in self.model_languages for c in languages])
        # languages of a script no language of the model writes (Khmer, Lao, ...)
        written = {
            script
            for script, codes in SCRIPT_LANGUAGES.items()
            if any(c in self.model_languages for c in codes)
        }
        self._unreadable_script = np.array(
            [
                not any(
                    c in codes for s, codes in SCRIPT_LANGUAGES.items() if s in written
                )
                for c in languages
            ]
        )
        # what each language is read as, None: an error
        self._read_as: Dict[str, Optional[str]] = {}
        for code in languages:
            if code in self.model_languages:
                self._read_as[code] = code
            elif code in UNSUPPORTED and UNSUPPORTED[code][1] in self.model_languages:
                self._read_as[code] = UNSUPPORTED[code][1]
            else:
                self._read_as[code] = None

    # -- detection ------------------------------------------------------------

    def _resolve(self, code: Optional[str]) -> Optional[str]:
        if not code:
            return None
        try:
            code = get_language(code).code
        except KeyError:
            pass
        return code if code in self.model_languages else None

    def _default_language(self, prior: Optional[str]) -> Optional[str]:
        if prior:
            return prior
        if "en" in self.model_languages:
            return "en"
        return self.model_languages[0] if self.model_languages else None

    def detect(self, text: str, prior: Optional[str] = None) -> LanguageDetection:
        """
        The language of each word of `text`.

        Args:
            text: the text as the user wrote it
            prior: the language of the voice prompt, which wins a tie

        Returns:
            the language of the text, its pieces, the warnings for languages the model
            reads as another one, and an error for a language it cannot read
        """
        model = self._get_model()
        prior = self._resolve(prior)
        words = list(find_words(text, model.han_fold))
        if not words:
            return self._assemble(text, self._default_language(prior), [], [])
        labels, main = self._decode(model, text, words, prior)
        return self._result(model, text, words, labels, main)

    def _chinese(
        self,
        model: _Model,
        text: str,
        words: List[Word],
        prior: Optional[str],
    ) -> Optional[str]:
        """
        Mandarin or Cantonese for the Chinese characters of the text (None: there are
        none). Written Chinese reads in either, so the prompt decides if it is in one
        of them; otherwise traditional or simplified characters and the characters of
        colloquial Cantonese do (`DecodingCosts.han_traditional`).
        """
        han = [w for w in words if w.script == "Han"]  # kana: Japanese
        spoken = [c for c in ("cmn", "yue") if c in self.model_languages]
        if not han or not spoken:
            return None
        if len(spoken) == 1:
            return spoken[0]
        if prior in spoken:
            return prior
        costs = self.costs
        chars = "".join(text[w.start : w.end] for w in han)
        traditional = sum(c in model.traditional for c in chars)
        simplified = sum(c in model.simplified for c in chars)
        score = costs.cantonese_char * sum(
            c in model.cantonese for w in han for c in w.form
        )
        if traditional > simplified:
            score += costs.han_traditional
        elif simplified > traditional:
            score -= costs.han_simplified
        return "yue" if score > 0 else "cmn"

    def _decode(
        self,
        model: _Model,
        text: str,
        words: List[Word],
        prior: Optional[str],
    ) -> Tuple[np.ndarray, int]:
        """The language of each word (an index of `model.languages`) and of the text."""
        costs = self.costs
        count = len(model.languages)
        strange = model.strangers(words)
        scores = (
            model.scores(words) * costs.temperature - strange * costs.foreign_letter
        )
        for code, markers in MARKER_WORDS.items():
            if code in model.position:
                endings = MARKER_ENDINGS.get(code)
                for i, word in enumerate(words):
                    weight = markers.get(word.form, 0.0)
                    if endings and endings.search(word.form):
                        weight = 1.0
                    scores[i, model.position[code]] += costs.marker_word * weight
        emission = np.full((len(words), count), -np.inf, dtype=np.float64)
        unknown = -1
        # one of Mandarin and Cantonese for all the Chinese characters of the text
        chinese = self._chinese(model, text, words, prior)
        han_mask = self._script_mask["Han"].copy()
        for code in ("cmn", "yue"):
            if chinese and code != chinese and code in model.position:
                han_mask[model.position[code]] = False
        # and a text of Chinese characters is Japanese only with kana in it (or with
        # a Japanese prompt); a few in a text of another script may be ("寿司")
        han_letters = sum(len(w.form) for w in words if w.script == "Han")
        if (
            chinese
            and prior != "ja"
            and "ja" in model.position
            and not any(w.script == "Kana" for w in words)
            and han_letters >= MAIN_SCRIPT_SHARE * sum(len(w.form) for w in words)
        ):
            han_mask[model.position["ja"]] = False
        for i, word in enumerate(words):
            mask = self._script_mask.get(word.script)
            if word.script == "Han":
                mask = han_mask
            if mask is None or not mask.any():
                continue  # a script no language has: left -inf, reported later
            if mask.sum() == 1:
                emission[i, mask] = 0.0
            else:
                # against the word's best language
                emission[i, mask] = scores[i, mask] - scores[i, mask].max()
        # the cost of a piece that starts at each word
        cost = np.full(len(words), costs.switch)
        for i in range(1, len(words)):
            between = text[words[i - 1].end : words[i].start]
            if _SENTENCE_END.search(between):
                cost[i] = costs.sentence_switch
            elif _CLAUSE_END.search(between):
                cost[i] = costs.clause_switch

        known = np.isfinite(emission).any(axis=1)
        if not known.any():
            return np.full(len(words), unknown), unknown

        # candidates for the language of the text: the best of each script.
        # Latin words in a text of another script are most often the foreign ones:
        # with a quarter of its letters in other scripts, the language of the text is
        # one of theirs
        letters: Dict[str, int] = {}
        for word, k in zip(words, known):
            if k:
                letters[word.script] = letters.get(word.script, 0) + len(word.form)
        scripts = set(letters)
        if (
            "Latin" in scripts
            and len(scripts) > 1
            and sum(letters.values()) - letters["Latin"]
            >= MAIN_SCRIPT_SHARE * sum(letters.values())
        ):
            scripts.discard("Latin")
        candidates = set()
        for script in scripts:
            rows = [i for i, w in enumerate(words) if w.script == script]
            total = emission[rows].sum(axis=0)
            top = np.argsort(-total)[:3]
            candidates.update(int(t) for t in top if np.isfinite(total[t]))
            # and the best language of the model
            spoken = np.where(self._supported, total, -np.inf)
            if np.isfinite(spoken.max()):
                candidates.add(int(np.argmax(spoken)))
        prior_index = model.position.get(prior) if prior else None
        if prior_index is not None and any(
            prior in SCRIPT_LANGUAGES[script] for script in scripts
        ):
            candidates.add(prior_index)

        # only the languages of the scripts of the text take part
        active = np.flatnonzero(np.isfinite(emission[known]).any(axis=0))
        position = {int(c): i for i, c in enumerate(active)}
        # a piece of another language is one the model speaks, but in a script none
        # of them writes: the languages the model does not speak compete only as the
        # language of the whole text (a name in a Swahili text is not Xhosa)
        entry_bonus = np.where(self._supported, 0.0, -np.inf)
        entry_bonus[self._unreadable_script] = -costs.unsupported
        for code, bonus in costs.foreign_bonus.items():
            if code in model.position:
                entry_bonus[model.position[code]] += bonus
        relative = emission[known][:, active]
        # (a language that does not write a word's script stays -inf for it: a piece
        # in Cantonese does not swallow the English words between its words)
        capped = np.where(
            np.isfinite(relative), np.maximum(relative, -costs.word_cap), -np.inf
        )
        # English as a piece in a script the language of the text does not write,
        # where that script is the minor one (Latin words in a Chinese text)
        minor = np.array([w.script not in scripts for w, k in zip(words, known) if k])
        script_bonus = np.zeros(len(active))
        for code, bonus in costs.foreign_script_bonus.items():
            if code in model.position and int(model.position[code]) in position:
                script_bonus[position[int(model.position[code])]] = bonus
        # letters outside the alphabet of the language of the text count in full ("não"
        # in a Spanish text)
        alphabet_cap = (strange[known][:, active] * costs.foreign_letter).astype(float)

        def decode(main: int) -> Tuple[float, np.ndarray]:
            """The labelling with `main` as the language of the text, and its score."""
            column = position[main]
            # a word counts in full against the language of the text, but leaves it
            # for another language by no more than `word_cap`
            own = relative[:, column : column + 1]
            fits = np.isfinite(own)
            own = np.where(fits, own, 0.0)
            cap = costs.word_cap + alphabet_cap[:, column : column + 1]
            this = np.where(fits, own + np.minimum(relative - own, cap), capped)
            this -= costs.foreign_word
            this[:, column] = np.maximum(relative[:, column], -costs.main_cap)
            bonus = entry_bonus[active] + np.where(
                minor[:, None] & ~fits, script_bonus, 0.0
            )
            score, labels = self._viterbi(this, cost[known], column, bonus)
            return score, active[labels]

        best: Optional[Tuple[float, int, np.ndarray]] = None
        for main in sorted(candidates):
            if main not in position:
                continue
            unsupported = (
                not self._supported[main] and not self._unreadable_script[main]
            )
            if unsupported and len(words) < costs.unsupported_min_words:
                continue
            score, labels = decode(main)
            # the prior, and a language the model does not speak that is read in it
            # (a Galician text with a Spanish prompt is Spanish to the prompt)
            if prior_index == main or (
                unsupported and prior and self._read_as[model.languages[main]] == prior
            ):
                score += costs.prior
            if unsupported:
                score -= costs.unsupported + costs.unsupported_word * len(words)
                if self._read_as[model.languages[main]] is None:
                    score -= costs.unreadable
            if best is None or score > best[0]:
                best = (score, main, labels)
        if best is None:  # a short text in a language of the model's scripts alone
            return np.full(len(words), unknown), unknown
        _, main, found = best

        # the language of the text is the one most of it is spoken in, and the
        # prompt's when it is close (the decoding above makes Latin words the
        # foreign ones in a text a quarter in another script, which is right for
        # "Python" in a Chinese text but not for a French text quoting Arabic)
        chosen = self._main_by_share(
            model, [w for w, k in zip(words, known) if k], found, main, prior
        )
        if chosen != main and chosen in position:
            main = chosen
            found = decode(main)[1]
        labels = np.full(len(words), unknown)
        labels[known] = found
        self._absorb_edges(model, text, words, labels, main, scores)
        return labels, main

    def _main_by_share(
        self,
        model: _Model,
        words: List[Word],
        labels: np.ndarray,
        main: int,
        prior: Optional[str],
    ) -> int:
        """
        The language with the largest share of the words among the labels
        (`word_count`), or the prompt's if its share is within `main_margin` of it,
        or else `main`'s if within `main_keep`. A language the model does not speak
        stays (it is the whole text).
        """
        if not self._supported[main]:
            return main
        share: Dict[int, float] = {}
        for word, label in zip(words, labels):
            share[int(label)] = share.get(int(label), 0.0) + word_count(word)
        if len(share) < 2:
            return main
        total = sum(share.values())
        best = max(share, key=lambda k: (share[k], k == main))
        prior_index = model.position.get(prior) if prior else None
        if (
            prior_index is not None
            and prior_index in share
            and share[prior_index] >= share[best] - self.costs.main_margin * total
        ):
            return prior_index
        if share[main] >= share[best] - self.costs.main_keep * total:
            return main
        return best

    def _absorb_edges(
        self,
        model: _Model,
        text: str,
        words: List[Word],
        labels: np.ndarray,
        main: int,
        scores: np.ndarray,
    ) -> None:
        """
        A word of the language of the text next to a piece of another language in
        its script joins the piece if it fits the piece's language about as well
        (`edge_margin`): "no" before "dejes para mañana", "let me" before "know if
        you have any". Not across the end of a sentence, nor across a comma after the
        piece.
        """
        margin = self.costs.edge_margin
        changed = True
        while changed:
            changed = False
            for i in range(len(words)):
                if labels[i] != main:
                    continue
                for j in (i - 1, i + 1):
                    if not 0 <= j < len(words):
                        continue
                    piece = int(labels[j])
                    if piece in (main, -1) or words[j].script != words[i].script:
                        continue
                    if not self._supported[piece]:
                        continue
                    a, b = sorted((i, j))
                    between = text[words[a].end : words[b].start]
                    # ("non, il faut": a word before a piece may end in a comma)
                    if _SENTENCE_END.search(between) or (
                        j < i and _CLAUSE_END.search(between)
                    ):
                        continue
                    if scores[i, piece] >= scores[i, main] - margin:
                        labels[i] = piece
                        changed = True
                        break

    @staticmethod
    def _viterbi(
        emission: np.ndarray, cost: np.ndarray, main: int, entry_bonus: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """
        The best labelling of the words for `main` as the language of the text: a
        piece of another language costs `cost` at its first word (less the language's
        `entry_bonus` there, (words, languages)), the way back to `main` is free.
        """
        steps, count = emission.shape
        bonus = entry_bonus.copy()
        bonus[:, main] = 0.0
        back = np.zeros((steps, count), dtype=np.int64)
        value = emission[0] + bonus[0] - cost[0]
        value[main] = emission[0, main]
        others = np.arange(count) != main
        for t in range(1, steps):
            # the best and second best of the other languages
            masked = np.where(others, value, -np.inf)
            first = int(np.argmax(masked))
            first_value = masked[first]
            masked[first] = -np.inf
            second = int(np.argmax(masked))
            second_value = masked[second]
            # come from main or from another language other than itself
            from_other = np.full(count, first_value)
            from_other_index = np.full(count, first)
            from_other[first] = second_value
            from_other_index[first] = second
            enter = np.maximum(value[main], from_other) - cost[t] + bonus[t]
            enter_index = np.where(value[main] >= from_other, main, from_other_index)
            stay = value
            new = np.where(stay >= enter, stay, enter)
            back[t] = np.where(stay >= enter, np.arange(count), enter_index)
            # main: stay, or come back from any language for free
            if first_value > value[main]:
                new[main] = first_value
                back[t, main] = first
            else:
                new[main] = value[main]
                back[t, main] = main
            value = new + emission[t]
        labels = np.zeros(steps, dtype=np.int64)
        labels[-1] = int(np.argmax(value))
        score = float(value[labels[-1]])
        for t in range(steps - 1, 0, -1):
            labels[t - 1] = back[t, labels[t]]
        return score, labels

    # -- result ---------------------------------------------------------------

    def _result(
        self,
        model: _Model,
        text: str,
        words: List[Word],
        labels: np.ndarray,
        main: int,
    ) -> LanguageDetection:
        warnings: List[str] = []
        errors: List[str] = []
        detected: List[Optional[str]] = [
            model.languages[label] if label >= 0 else None for label in labels
        ]

        def read_as(code: Optional[str], piece: str) -> Optional[str]:
            if code is None:
                return None
            target = self._read_as.get(code)
            name = _language_name(code)
            if target is None:
                errors.append(
                    f"{name} is not supported, and no language of the model reads it "
                    f'("{_quote(piece)}")'
                )
            elif target != code:
                message = (
                    f"{name} is not supported: read as "
                    f"{_language_name(target)} ({target})"
                )
                if message not in warnings:
                    warnings.append(message)
            return target

        # runs of words with the same detected language
        runs: List[Tuple[Optional[str], int, int]] = []  # language, first, last word
        for i, code in enumerate(detected):
            if runs and runs[-1][0] == code and code is not None:
                runs[-1] = (code, runs[-1][1], i)
            else:
                runs.append((code, i, i))
        main_code = model.languages[main] if main >= 0 else None
        main_text = " ".join(
            text[words[a].start : words[b].end] for c, a, b in runs if c == main_code
        )
        language = read_as(main_code, main_text) if main_code else None
        pieces: List[Tuple[str, int, int]] = []
        for code, a, b in runs:
            piece = text[words[a].start : words[b].end]
            if code is None:
                script = words[a].script.split(":")[-1]
                errors.append(
                    f"The {script} script is not supported: no language of the model "
                    f'is written in it ("{_quote(piece)}")'
                )
                continue
            if code == main_code:
                continue
            target = read_as(code, piece)
            if target is not None and target != language:
                pieces.append((target, words[a].start, words[b].end))
        if errors:
            spans = [
                (code or words[a].script, text[words[a].start : words[b].end])
                for code, a, b in runs
            ]
            return LanguageDetection(None, spans, warnings, "; ".join(errors))
        # pieces of the same language with no letter between them are one
        merged: List[Tuple[str, int, int]] = []
        for piece in pieces:
            if (
                merged
                and merged[-1][0] == piece[0]
                and not _ANY_LETTER.search(text[merged[-1][2] : piece[1]])
            ):
                merged[-1] = (piece[0], merged[-1][1], piece[2])
            else:
                merged.append(piece)
        return self._assemble(text, language, merged, warnings)

    @staticmethod
    def _assemble(
        text: str,
        language: Optional[str],
        pieces: List[Tuple[str, int, int]],
        warnings: List[str],
    ) -> LanguageDetection:
        """
        The spans of the text: the detected pieces, and the rest of the text between
        them in the language of the text.
        """
        segments: List[Tuple[int, int, str]] = []
        at = 0
        for code, start, end in pieces:
            if start > at:
                segments.append((at, start, language or ""))
            segments.append((start, end, code))
            at = end
        if len(text) > at:
            segments.append((at, len(text), language or ""))
        spans: List[Tuple[str, str]] = []
        for start, end, code in segments:
            piece = text[start:end]
            # the punctuation after a piece goes with it, as in `text_pieces`
            lead = _LEADING_PUNCT_RE.match(piece)
            if lead and spans and spans[-1][0] != code:
                spans[-1] = (spans[-1][0], spans[-1][1] + lead.group())
                piece = piece[lead.end() :]
            if not piece.strip():
                if spans:
                    spans[-1] = (spans[-1][0], spans[-1][1] + piece)
                continue
            if spans and spans[-1][0] == code:
                spans[-1] = (code, spans[-1][1] + piece)
            else:
                spans.append((code, piece))
        return LanguageDetection(language, spans, warnings, None)
