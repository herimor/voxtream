"""
Text normalization for the languages of the data plan.

`english_normalizer` spells everything out itself: numbers, times, abbreviations, symbols.
Doing that for eighty languages would mean eighty number grammars, so the split here is
different. This module does what is the same in every language and what espeak-ng cannot
do because it never sees it:

  - one punctuation alphabet. The model knows `. , ? !` plus the apostrophe and the
    hyphen inside a word; every script's own marks are folded onto those (`。` `।` `۔`
    `።` `։` are a full stop, `؟` `፧` and the Greek `;` a question mark, ...), and
    quotes, brackets and decoration are dropped,
  - one digit alphabet: digits of any script become ASCII digits,
  - characters that are invisible or only typographic: directional marks, soft hyphens,
    no-break and thin spaces, full-width forms, emoji,
  - a few context rules that keep a number in one piece ("10 000", "3:30", "1990-1995").

What is left to espeak-ng (or to the front end of a language espeak cannot read) is what
depends on the language: reading the numbers, expanding abbreviations and symbols such as
`%`. espeak-ng reads numbers in every language of the plan but Nepali. Russian numbers
are the exception: they are written in words here (`ru/numbers.py`), in the form
the words around them ask for ("в 2017 году": "в две тысячи семнадцатом году"), so that
they take their stress like any other word.

Like `english_normalizer`, `normalize_text` works on a chunk of a text stream: pass
`strip_edges=False` and a pause at the edge of the chunk survives.
"""

import re
import unicodedata
from typing import Dict, Optional

import regex

from voxtream.utils.text.normalizer import english_normalizer
from voxtream.utils.text.ru.numbers import (
    expand_short as expand_russian_short,
    spell_numbers as spell_russian_numbers,
)

# ---------------------------------------------------------------------------
# Character folds
# ---------------------------------------------------------------------------

_FULL_STOPS = "。．｡۔।॥։።။។៕܁\u09f7"
_COMMAS = "、，､﹑،՝፣፥፤፦၊෴"
_QUESTIONS = "？؟፧⁇‽"
_EXCLAMATIONS = "！‼"
# a dash of any length is the same dash; U+05BE is the Hebrew maqaf
_DASHES = "—–―‒‑−﹣－־─"
# apostrophe lookalikes, among them the letters Uzbek and Hawaiian write with (U+02BB)
_APOSTROPHES = "‘’‚‛ʼʻʹ＇`´"
# silent in speech; a space rather than nothing, so "word(aside)" stays two words
_DROPPED = (
    '"“”„‟«»‹›「」『』《》〈〉⟨⟩【】〔〕〖〗（）［］｛｝()[]{}<>'
    "*#•†‡‖§¶©®™|~^_\\/@¡¿〜～・‧"
)
# invisible: soft hyphen, zero-width space, word joiner, BOM, directional marks, the
# emoji variation selector and the Arabic tatweel (a stretched joining line)
_INVISIBLE = "­​⁠﻿‎‏‪‫‬‭‮⁦⁧⁨⁩️ـ"
_SPACES = "               　፡"

_CHAR_MAP: Dict[int, Optional[str]] = {}
for _chars, _to in (
    (_FULL_STOPS, "."),
    (_COMMAS, ","),
    (_QUESTIONS, "?"),
    (_EXCLAMATIONS, "!"),
    (_DASHES, "-"),
    (_APOSTROPHES, "'"),
    (_DROPPED, " "),
    (_SPACES, " "),
):
    for _c in _chars:
        _CHAR_MAP[ord(_c)] = _to
for _c in _INVISIBLE:
    _CHAR_MAP[ord(_c)] = None
_CHAR_MAP.update(
    {
        ord("："): ":",
        ord("；"): ";",
        ord("؛"): ";",
        ord("…"): "...",
        ord("⋯"): "...",
        ord("‥"): "..",
        ord("⁈"): "?",
        ord("⁉"): "!",
        # the middle dot is punctuation everywhere but in Catalan, where it is a letter
        # ("col·lecció"); `normalize_text` puts it back there
        ord("·"): " ",
        ord("·"): " ",
    }
)

# Zero-width joiners shape the letters around them in the Indic scripts and are part of
# the spelling in Persian ("می‌خواهم"); elsewhere they are left over from emoji
_JOINER_LANGS = frozenset(
    "ar fa ur sd ps ug ckb hi mr ne bn as gu pa or ta te kn ml si kok".split()
)
_JOINERS = {0x200C: None, 0x200D: None}

# Unicode excludes these letters from composition, so NFC takes them apart, and espeak-ng
# reads the parts as a letter followed by the name of a diacritic
_RECOMPOSE = {
    "ড়": "ড়",  # Bengali / Assamese
    "ঢ়": "ঢ়",
    "য়": "য়",
}

# a joiner shapes the letters on both sides of it; one at the edge of a word shapes nothing
_STRAY_JOINER_RE = regex.compile(
    r"(?<!\p{L}|\p{M})[\u200c\u200d]+|[\u200c\u200d]+(?!\p{L})"
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_EMOJI_RE = regex.compile(r"[\p{Extended_Pictographic}\p{Emoji_Presentation}]")
_FOREIGN_DIGIT_RE = regex.compile(r"[^\P{Nd}0-9]")
_FULLWIDTH_RE = re.compile(r"[！-～￠-￦]")

# ---------------------------------------------------------------------------
# Context rules
# ---------------------------------------------------------------------------

_RULES = [
    # a run of dots is a pause
    (re.compile(r"\.{2,}"), ", "),
    # a colon between digits joins a time or a score, read as two numbers ("3:30");
    # any other colon is a pause
    (re.compile(r"(?<=\d):(?=\d)"), " "),
    (re.compile(r":"), ","),
    (re.compile(r";"), ","),
    # a run of dashes is a pause
    (re.compile(r"\s*-{2,}\s*"), " - "),
    # a dash between digits is a range, read as two numbers ("1990-1995")
    (re.compile(r"(?<=\d)\s*-\s*(?=\d)"), " "),
    # a dash right before a stop is dropped, so the stop survives
    (re.compile(r"\s*-\s*(?=[.!?](?!\d))"), ""),
]

_CLOSING_DASH_RE = re.compile(r"\s*-+\s*$")
_OPENING_PAUSE_RE = re.compile(r"^(?:\s*(?:[,!?]|\.(?!\d)))+\s*")

_PAUSE_RULES = [
    # a dash that does not join two word characters is a pause; the sign of a number
    # ("-4") is kept
    (re.compile(r"(?<!\w)-(?!\d)|-(?!\w)"), ", "),
    # repeated terminals: "!!!" -> "!", "?!" -> "?"
    (re.compile(r"([!?])[!?]+"), r"\1"),
    # no whitespace before a pause or a stop (a decimal point is neither)
    (re.compile(r"\s+([,!?]|\.(?!\d))"), r"\1"),
    # stacked pause punctuation, even across spaces: the first mark wins
    (re.compile(r"([.,!?])(?:\s*(?:,(?!\d)|\.(?!\d)))+"), r"\1"),
    # a mark is followed by a space, unless it sits inside a number ("1,000", "3.5")
    (re.compile(r"([,.])(?=[^\s\d.,!?'\-])"), r"\1 "),
    (re.compile(r"([!?])(?=[^\s.,!?'\-])"), r"\1 "),
    (re.compile(r"(?<=[^\s\d])([,.])(?=\d)"), r"\1 "),
]

# "10 000": digit groups written with a space are one number
_GROUPED_NUMBER_RE = re.compile(r"(?<![\d.,])(\d{1,3})((?: \d{3})+)(?![\d])")
# an apostrophe counts only inside a word
_LOOSE_APOSTROPHE_RE = regex.compile(r"(?<!\p{L})'|'(?!\p{L})")
# "J. K. Rowling": the dot of an initial is not a stop
_INITIAL_RE = regex.compile(r"(?:(?<=\s)|^)(\p{Lu})\.\s*(?=\p{L})")
# "www.example.com": a dot between letters separates
_INNER_DOT_RE = regex.compile(r"(\p{L}{2,})\.(?=\p{Ll}{2,})")
# only letters that have a case: an unspaced run of CJK characters is not one word
_WORD_RE = regex.compile(r"(?<![\p{Lu}\p{Ll}\p{N}])[\p{Lu}\p{Ll}][\p{Lu}\p{Ll}\p{N}]*")
_WHITESPACE_RE = re.compile(r"\s+")

# Hebrew writes the geresh and the gershayim, which are part of the word ("ג׳ורג׳",
# "ארה״ב"), with the apostrophe and the quotation mark of the keyboard
_HE_GERESH_RE = re.compile("(?<=[\u05d0-\u05ea])['’‘`´]")
_HE_GERSHAYIM_RE = re.compile('(?<=[\u05d0-\u05ea])["”“](?=[\u05d0-\u05ea])')

# Armenian puts its question and exclamation marks on the stressed vowel of the word they
# belong to, and writes the full stop as `։` or, typed on a Latin keyboard, as a colon
_HY_QUESTION = "՞"
_HY_EXCLAMATION = "՜"
_HY_EMPHASIS = "՛՚՟"
_HY_SENTENCE_RE = re.compile(r"[^.։:]*[.։:]?")


def _armenian(text: str) -> str:
    out = []
    for sentence in _HY_SENTENCE_RE.findall(text):
        if not sentence:
            continue
        mark = None
        if _HY_QUESTION in sentence:
            mark = "?"
        elif _HY_EXCLAMATION in sentence:
            mark = "!"
        sentence = sentence.replace(_HY_QUESTION, "").replace(_HY_EXCLAMATION, "")
        for symbol in _HY_EMPHASIS:
            sentence = sentence.replace(symbol, "")
        if sentence[-1:] in ".։:":
            # a colon between digits is a time, not a stop
            if sentence[-1] == ":" and sentence[-2:-1].isdigit():
                out.append(sentence)
                continue
            sentence = sentence[:-1] + (mark or ".")
        elif mark:
            sentence = sentence.rstrip() + mark
        out.append(sentence)
    return "".join(out)


def _lower_inner_capitals(match: "regex.Match[str]") -> str:
    """ "VoXtream" -> "Voxtream"; a word in capitals ("NATO") is left for espeak to spell."""
    word = match.group(0)
    rest = word[1:]
    if word.isupper() or rest == rest.lower():
        return word
    return word[0] + rest.lower()


def normalize_text(text: str, lang: str = "en", strip_edges: bool = True) -> str:
    """
    `text` in the punctuation and digit alphabet the phonemizers and the model share.

    `lang` is the language code of the data plan. English keeps `english_normalizer`,
    which the released models were trained with. `strip_edges` drops a pause opening the
    text and a dash closing it; pass False for a chunk of a text stream.
    """
    lang = lang.lower().replace("_", "-").split("-")[0]
    if lang == "en":
        return english_normalizer(text, strip_edges=strip_edges)

    text = unicodedata.normalize("NFC", _CONTROL_RE.sub(" ", text))
    for parts, letter in _RECOMPOSE.items():
        text = text.replace(parts, letter)
    text = _EMOJI_RE.sub("", text)
    text = _FULLWIDTH_RE.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), text)
    text = _FOREIGN_DIGIT_RE.sub(lambda m: str(unicodedata.decimal(m.group(0))), text)

    if lang == "el":
        # the Greek question mark is a semicolon, its semicolon a raised dot
        text = text.replace(";", "?").replace(";", "?")
        text = text.replace("·", ",").replace("·", ",")
    elif lang == "hy":
        text = _armenian(text)
    elif lang == "ca":
        text = re.sub(r"(?<=[lL])[··](?=[lL])", "\x00", text)
    elif lang == "he":
        text = _HE_GERESH_RE.sub("\u05f3", text)
        text = _HE_GERSHAYIM_RE.sub("\u05f4", text)

    text = text.translate(_CHAR_MAP)
    if lang not in _JOINER_LANGS:
        text = text.translate(_JOINERS)
    else:
        text = _STRAY_JOINER_RE.sub("", text)
    if lang == "ca":
        text = text.replace("\x00", "·")

    for pattern, repl in _RULES:
        text = pattern.sub(repl, text)
    if lang == "ru":
        # "в 2017 г., когда", "5 г., не больше": written out before the full stop of
        # the short word can take the place of the comma after it
        text = expand_russian_short(text)
    text = _INITIAL_RE.sub(r"\1 ", text)
    text = _INNER_DOT_RE.sub(r"\1 ", text)
    if strip_edges:
        text = _CLOSING_DASH_RE.sub("", text)
    for pattern, repl in _PAUSE_RULES:
        text = pattern.sub(repl, text)
    text = _LOOSE_APOSTROPHE_RE.sub("", text)
    if lang != "ja":
        # Open JTalk has readings for names as they are written ("iPhone")
        text = _WORD_RE.sub(_lower_inner_capitals, text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    text = _GROUPED_NUMBER_RE.sub(lambda m: m.group(0).replace(" ", ""), text)
    if lang == "ru":
        text = spell_russian_numbers(text)
    if strip_edges:
        text = _OPENING_PAUSE_RE.sub("", text)
    return text
