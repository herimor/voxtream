"""
Stand-ins: the languages of a multilingual test set that VoXtream3 does not speak, read
by the closest language it does.

A benchmark that runs every model on all of its languages (Higgs-Multilingual-Eval,
FLEURS-Multilingual-102) scores what a model says in a language it does not list; a
language left out counts as 100% error (Higgs) or is missing from the average (FLEURS).
So a language the model does not speak is read by the closest one it does (`STAND_INS`):
by family where the script allows it, else by script and sound. A letter its stand-in
has no reading for is written as the stand-in's letter for the same sound
(`STAND_IN_LETTERS`, `STAND_IN_MARKS`); Khmer and Burmese, whose scripts no language of
the model reads, are written in Latin letters (`ROMANIZED`). Lao has none
(`NO_STAND_IN`). Only the text the model reads is rewritten: a scorer
compares what it recognises with the text of the set, in the language of the set.

The codes are those of the sets (`jw` and `jv` are both Javanese, `tl` and `fil`
Tagalog/Filipino). Only the standard library is imported at the top, so that the scorers,
which run in environments of their own, can read the tables.
"""

import unicodedata
from functools import lru_cache

# By family where the script allows it: Galician and Kabuverdianu as Portuguese, Asturian
# as Spanish, Occitan as Catalan, Luxembourgish as German, Haitian Creole as French, Latin
# as Italian, the Philippine languages and Javanese as Indonesian, Somali and Hausa
# (Afro-Asiatic) as Oromo, the Bantu and other languages of Africa south of the Sahara as
# Swahili, the one Bantu language of the model. Else by script and sound: Esperanto as
# Croatian, which writes its consonants the same way; Kabyle as Maltese; Meadow Mari and
# Tajik as Tatar, a Cyrillic alphabet with their letters; Sorani and Pashto as Persian.
# Khmer and Burmese are romanised (`ROMANIZED`) and read as Malay, whose spelling of
# Latin letters is close to their sound.
STAND_INS = {
    "ast": "es",
    "ceb": "id",
    "ckb": "fa",
    "eo": "hr",
    "ff": "sw",
    "fil": "id",
    "gl": "pt",
    "ha": "om",
    "ht": "fr",
    "ig": "sw",
    "jv": "id",
    "jw": "id",
    "kab": "mt",
    "kam": "sw",
    "kea": "pt",
    "km": "ms",
    "la": "it",
    "lb": "de",
    "lg": "sw",
    "ln": "sw",
    "luo": "sw",
    "mhr": "tt",
    "my": "ms",
    "nso": "sw",
    "ny": "sw",
    "oc": "ca",
    "ps": "fa",
    "rw": "sw",
    "sn": "sw",
    "so": "om",
    "tg": "tt",
    "tl": "id",
    "umb": "sw",
    "wo": "sw",
    "xh": "sw",
    "yo": "sw",
    "zu": "sw",
}

# Letters of a language its stand-in has no reading for (it spells the word out by the
# names of its letters), as the letter of the stand-in for the same sound; the capitals
# follow. Sorani writes the vowel a with ە, which is h in Persian: it becomes the
# Persian fatha.
STAND_IN_LETTERS = {
    "ckb": {"ێ": "ی", "ڵ": "ل", "ڕ": "ر", "ۆ": "و", "ە": "\u064e", "ڤ": "و"},
    "eo": {"ĉ": "č", "ĝ": "dž", "ĥ": "h", "ĵ": "ž", "ŝ": "š", "ŭ": "u"},
    "ig": {"ọ": "o", "ụ": "u", "ị": "i", "ṅ": "n"},
    "mhr": {"ӱ": "ү", "ӧ": "ө", "ҥ": "ң", "ӹ": "ы", "ӓ": "ә"},
    "ps": {
        "ې": "ی",
        "ۍ": "ی",
        "ڼ": "ن",
        "ږ": "ژ",
        "ړ": "ر",
        "ګ": "گ",
        "ښ": "ش",
        "ځ": "ز",
        "ډ": "د",
        "څ": "س",
        "ټ": "ت",
    },
    "tg": {"ҷ": "җ", "ҳ": "һ", "қ": "к", "ғ": "г", "ӣ": "и", "ӯ": "ө"},
    "yo": {"ṣ": "sh", "ẹ": "e", "ọ": "o"},
}
_TONES = "\u0300\u0301\u0304"  # grave, acute, macron: tones, not letters
# combining marks dropped before the letters are rewritten: the tones of Igbo and Yoruba
STAND_IN_MARKS = {"ig": _TONES, "yo": _TONES}

# The languages whose script no language of the model reads, written in Latin letters
# by uroman, by its ISO 639-3 code of the language
ROMANIZED = {"km": "khm", "my": "mya"}


# The languages left out rather than read by a stand-in. Lao is closest to Thai, but the
# recogniser writes Thai speech in Thai letters, so a CER against the Lao script would
# not measure what was said.
NO_STAND_IN = ("lo",)


def is_native(code: str) -> bool:
    """Whether VoXtream3 speaks a language of a set itself (by the code of the set)."""
    return code not in STAND_INS and code not in NO_STAND_IN


@lru_cache(maxsize=1)
def _uroman():
    import uroman

    return uroman.Uroman()


def romanize(code: str, text: str) -> str:
    """A text of a language of `ROMANIZED` in Latin letters, a word at a time where
    uroman fails on the whole (it raises on a few strings it takes for a number)."""
    lcode = ROMANIZED[code]
    try:
        return _uroman().romanize_string(text, lcode=lcode)
    except Exception:  # noqa: BLE001
        words = []
        for word in text.split():
            try:
                words.append(_uroman().romanize_string(word, lcode=lcode))
            except Exception:  # noqa: BLE001
                continue
        return " ".join(words)


def stand_in_text(code: str, text: str) -> str:
    """A text of a language of a set as its stand-in (`STAND_INS`) is to read it."""
    if code in ROMANIZED:
        return romanize(code, text)

    marks = STAND_IN_MARKS.get(code, "")
    if marks:
        # the tones first, so that a letter with a tone (ọ́) is the letter (ọ)
        text = "".join(
            ch for ch in unicodedata.normalize("NFD", text) if ch not in marks
        )
    text = unicodedata.normalize("NFC", text)
    letters = STAND_IN_LETTERS.get(code, {})
    table = dict(letters)
    table.update({k.upper(): v[:1].upper() + v[1:] for k, v in letters.items()})

    return "".join(table.get(ch, ch) for ch in text)


def with_stand_ins(rows: list[dict], spoken: list[str]) -> list[dict]:
    """
    The rows of a set (with `subset`, the code of the set, and `language`, the code of
    the data plan), those of a language the model does not speak given to its stand-in
    (`STAND_INS`), if the model speaks that: `language` is the stand-in and `text` the
    text as it reads it; `subset`, and with it where the audio goes, stays the language
    of the set. A language without a stand-in keeps its rows as they are.
    """
    out = []
    for row in rows:
        stand_in = STAND_INS.get(row["subset"])
        if row["language"] not in spoken and stand_in in spoken:
            text = stand_in_text(row["subset"], row["text"])
            row = dict(row, language=stand_in, text=text)
        out.append(row)

    return out
