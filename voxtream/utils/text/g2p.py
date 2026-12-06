"""
Text to words and phonemes, for every language of the data plan.

`build_g2p(code)` returns the front end of a language; calling it on a transcript gives a
`Phonemized`: the normalized text, its words, the phonemes of every word and the
punctuation between the words. That is everything the aligners and the alignment store
take from the text, so a language is added by adding a front end here and a row to
`languages.py`.

Most languages are read by espeak-ng alone (`EspeakG2P`). The ones it cannot read - no
dictionary for the script, or one that is too wrong to train on - have a front end of
their own in `g2p_frontends.py`, registered under the `g2p` name of the language row.
"""

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from voxtream.utils.text.languages import Language, get_language
from voxtream.utils.text.multilingual import normalize_text
from voxtream.utils.text.phonemizer import _LibESpeak

PUNCTUATION = ".,?!"
SEP = "|"

# what espeak-ng prints when it reads a word with the rules of another language:
# "(en)pəsˈɛnt(ko)"
_FLAG_RE = re.compile(r"\(([a-z]{2,3}(?:-[a-z0-9-]+)?)\)", re.IGNORECASE)


@dataclass
class Phonemized:
    """A transcript, ready for alignment."""

    text: str  # normalized text
    words: List[str] = field(default_factory=list)  # punctuation stripped
    phones: List[List[str]] = field(default_factory=list)  # per word
    # (mark, number of words before it): the insertion position of the mark in `words`
    punct: List[Tuple[str, int]] = field(default_factory=list)
    # words read with the rules of another language (espeak fell back to English: a
    # symbol or a number the language has no reading for, a word in another script)
    foreign: int = 0
    # words of the text that came back without a phoneme (a symbol or a number the
    # language has no reading for); they are left out of `words`
    unread: int = 0


def finish(
    text: str,
    words: List[str],
    phones: List[List[str]],
    punct: List[Tuple[str, int]],
    foreign: int = 0,
) -> Phonemized:
    """
    Build a `Phonemized`, leaving out the words that have no phonemes.

    Nothing can be aligned to such a word, and one that stayed in the list would count
    as a word the aligner lost. The punctuation after it moves to the word before it.
    """
    keep = [bool(p) for p in phones]
    if all(keep):
        return Phonemized(text, words, phones, punct, foreign)
    # number of kept words before every position of the full list
    before = [0]
    for flag in keep:
        before.append(before[-1] + int(flag))
    moved: List[Tuple[str, int]] = []
    for mark, pos in punct:
        pos = before[pos]
        if pos and not (moved and moved[-1][1] == pos):
            moved.append((mark, pos))
    return Phonemized(
        text,
        [w for w, flag in zip(words, keep) if flag],
        [p for p, flag in zip(phones, keep) if flag],
        moved,
        foreign,
        len(keep) - sum(keep),
    )


def split_words(
    text: str, soft_dot: Optional[Callable[[str, str], bool]] = None
) -> Tuple[List[str], List[str], List[Tuple[str, int]]]:
    """
    Cut normalized text into words and the punctuation after them.

    Returns the words without punctuation, the form of every word to hand to the
    phonemizer, and the punctuation as `(mark, insertion position)`. The two word lists
    differ where a dot belongs to the word and not to the sentence: `soft_dot(word,
    next_word)` says so for an abbreviation or an ordinal ("Dr. med", "am 3. Mai"), and
    the phonemizer then gets the dot while the punctuation list does not.
    """
    words: List[str] = []
    forms: List[str] = []
    punct: List[Tuple[str, int]] = []
    tokens = text.split()
    for i, token in enumerate(tokens):
        core = token.rstrip(PUNCTUATION)
        marks = token[len(core) :]
        core = core.lstrip(PUNCTUATION)
        if not core:
            # punctuation on its own belongs to the word before it
            if marks and words and not (punct and punct[-1][1] == len(words)):
                punct.append((marks[0], len(words)))
            continue
        form = core
        if (
            marks == "."
            and soft_dot is not None
            and i + 1 < len(tokens)
            and soft_dot(core, tokens[i + 1])
        ):
            form, marks = core + ".", ""
        words.append(core)
        forms.append(form)
        if marks:
            punct.append((marks[0], len(words)))
    return words, forms, punct


def clause_spans(num_words: int, punct: List[Tuple[str, int]]) -> List[Tuple[int, int]]:
    """Word ranges between punctuation marks."""
    cuts = sorted({pos for _, pos in punct if 0 < pos < num_words})
    bounds = [0] + cuts + [num_words]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


class G2P:
    """A front end: transcript in, `Phonemized` out."""

    def __init__(self, language: Language):
        self.language = language

    def __call__(self, text: str) -> Phonemized:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# espeak-ng
# ---------------------------------------------------------------------------

# Languages whose espeak-ng voice reads a number and a dot as an ordinal ("3. Mai"). It
# does so only when it sees the dot, so the dot stays on the word.
ORDINAL_DOT = frozenset("de hu lv da nb nl".split())

STRESS = "ˈˌ"

# espeak-ng prints its own phoneme mnemonic where a voice gives a phoneme no IPA name.
# Whole phonemes first, then the marks a mnemonic carries after its base letter.
_MNEMONICS = {
    "S": "ʃ",
    "Z": "ʒ",
    "N": "ŋ",
    "X": "χ",
    "A": "ɑ",
    "tS": "tʃ",
    "dZ": "dʒ",
    "oe": "ø",
    "r.": "ɽ",
    'u"': "ʉ",
    'u"ː': "ʉː",
    "ʦ": "ts",
}
_MARKS = {
    "#": "\u0325",  # voiceless (Icelandic sonorants)
    "^": "ʲ",  # palatalized
    "[": "\u032a",  # dental
    ":": "ː",
    "?": "ʔ",
    "+": "˦",  # Punjabi high tone
}
# Vietnamese tones, printed as the number of the tone after the vowel (3 as `ɜ`)
_VI_TONES = {
    "1": "",
    "7": "",
    "2": "˨˩",
    "3": "˧˥",
    "ɜ": "˧˥",
    "4": "˧˩˧",
    "5": "˧ˀ˥",
    "6": "˨˩ˀ",
}
_VOWELS = set("aeiouyɑɐɒæəɘɚɛɜɝɞɨɪɔøœɶʉʊʌɯɤʏ")

# Phonemes a voice prints otherwise than the language has them. Oromo: the ejective
# of "ph" comes out as the mnemonic "Φ" (an unknown phoneme of the vocabulary), and the
# implosive of "dh" as "ð", a sound Oromo does not have otherwise.
_RESPELL = {"om": {"Φ": "pʼ", "ð": "ɗ"}}

# The Korean voice spells two of its aspirated stops with an "h".
_KO_ASPIRATED = {"kh": "kʰ", "ph": "pʰ"}
# The phonemes of the Korean voice as it prints them, before `clean_phone`. Where the
# voice runs two words together it prints the last phoneme of the first and the first
# of the second with nothing between them ("ʌtɕ" for "ʌ", "tɕ"): a token that is not
# of this list and is a sequence of its members is taken apart (`unglue`).
_GLUED = {
    "ko": frozenset(
        "ɐ n i ʌ ɯ o q j h m ɾ s d e ɡ ɫ u tɕ ɛ t- p ŋ w dʑ s- tʃ kh t b ph q- k- l "
        "p- d- r hʲ k".split()
    )
}
# Languages whose voice prints the glide a word-initial "e" starts with as a phoneme
# of its own, "ʲ". It is a palatal onset of the vowel, written here as the mark on it.
_ONGLIDE = frozenset({"ta", "ml", "te"})
PALATAL = "ʲ"
GLOTTAL_STOP = "ʔ"
STOD = "ˀ"


def clean_phone(phone: str, lang: str = "") -> str:
    """A phoneme of espeak-ng in IPA; the empty string for a token that is not one."""
    stress = ""
    while phone[:1] in STRESS and phone[:1]:
        stress, phone = phone[0], phone[1:]
    if phone in _MNEMONICS:
        return stress + _MNEMONICS[phone]
    if phone.isascii() and phone.isdigit():
        # Persian prints a bare "1" between some consonants and their vowel
        return ""
    if lang == "vi":
        phone = phone.replace("-", "")
        if phone[-1:] in _VI_TONES and len(phone) > 1:
            phone = phone[:-1] + _VI_TONES[phone[-1]]
    elif lang == "ko" and phone.endswith("-"):
        # tense consonants; `q-` is the tense velar between vowels
        phone = ("k" if phone[0] == "q" else phone[:-1]) + "\u0348"
    if phone.endswith("-"):
        phone = phone[:-1]
    if "`" in phone:
        # an ejective after a consonant (Amharic, Oromo), an accent after a vowel
        phone = phone.replace("`", "" if phone[:1] in _VOWELS else "ʼ")
    for mark, ipa in _MARKS.items():
        if mark in phone:
            phone = phone.replace(mark, ipa)
    return stress + respell(phone, lang) if phone else ""


def respell(phone: str, lang: str) -> str:
    """
    A phoneme (without its stress mark) in the spelling the vocabulary splits.

    Danish: the voice prints the stød of a vowel as a glottal stop before it ("ʔɑ");
    it is the glottalization of that vowel, "ɑˀ". Korean: "kh", "ph" are "kʰ", "pʰ".
    A phoneme that is spelled that way already is returned as it is.
    """
    if lang == "da" and phone[:1] == GLOTTAL_STOP and len(phone) > 1:
        return phone[1:] + STOD
    if lang == "ko":
        return _KO_ASPIRATED.get(phone, phone)
    table = _RESPELL.get(lang)
    if table:
        base = phone.rstrip("ː")
        if base in table:
            return table[base] + phone[len(base) :]
    return phone


def merge_onglides(phones: List[str], lang: str) -> List[Tuple[int, int]]:
    """
    The phonemes of a word as spans of `phones`, an on-glide with the vowel after it.

    `[(0, 2), (2, 3)]` says the first two phonemes are one. In Tamil, Malayalam and
    Telugu a "ʲ" before a vowel is that vowel's palatal onset (`with_onglide`); every
    other phoneme, and every phoneme of another language, is a span of its own.
    """
    spans, k = [], 0
    while k < len(phones):
        glide = (
            lang in _ONGLIDE
            and phones[k].lstrip(STRESS) == PALATAL
            and k + 1 < len(phones)
        )
        spans.append((k, k + 2 if glide else k + 1))
        k = spans[-1][1]
    return spans


def with_onglide(glide: str, vowel: str) -> str:
    """ "ʲ" and "ˈe" as one phoneme, "ˈeʲ"; the stress of the glide if the vowel has none."""
    stress = "" if vowel[:1] in STRESS and vowel[:1] else glide[: -len(PALATAL)][:1]
    return stress + vowel + PALATAL


def merged_onglides(phones: List[str], lang: str) -> List[str]:
    return [
        phones[a] if b - a == 1 else with_onglide(phones[a], phones[a + 1])
        for a, b in merge_onglides(phones, lang)
    ]


def _pieces(token: str, known: frozenset, limit: int = 3) -> Optional[List[str]]:
    """`token` as the fewest phonemes of `known`, each with or without a stress mark."""
    best: List[Optional[List[str]]] = [None] * (len(token) + 1)
    best[0] = []
    for end in range(1, len(token) + 1):
        for start in range(end):
            head = best[start]
            if head is None or token[start:end].lstrip(STRESS) not in known:
                continue
            if best[end] is None or len(head) + 1 < len(best[end] or []):
                best[end] = head + [token[start:end]]
    found = best[len(token)]
    return found if found is not None and 2 <= len(found) <= limit else None


def unglue(raw: str, lang: str, voice: str) -> str:
    """
    The output of espeak-ng with the phonemes it printed as one taken apart.

    Only what the voice of the language itself said is looked at: between "(en)" and
    "(ko)" the phonemes are those of another voice.
    """
    known = _GLUED.get(lang)
    if known is None:
        return raw
    out, native = [], True
    for k, part in enumerate(_FLAG_RE.split(raw)):
        if k % 2:  # the name of a voice
            native = part.lower().split("-")[0] == voice.lower().split("-")[0]
            out.append(f"({part})")
            continue
        if not native:
            out.append(part)
            continue
        words = []
        for word in part.split(" "):
            tokens = []
            for token in word.split("_"):
                pieces = None
                if token and token.lstrip(STRESS) not in known:
                    pieces = _pieces(token, known)
                tokens.extend(pieces or [token])
            words.append("_".join(tokens))
        out.append(" ".join(words))
    return "".join(out)


def _base(phone: str) -> str:
    """A phoneme without stress and length, for comparing two readings of a word."""
    return phone.lstrip(STRESS).rstrip("ː")


def project_words(clause: List[str], alone: List[List[str]]) -> List[List[str]]:
    """
    Cut the phonemes of a clause into words, guided by the words read one at a time.

    `clause` is what espeak-ng said for the clause as a whole, `alone` what it said for
    every word on its own. The two readings differ - stress, assimilation across a word
    boundary, a one-letter word read as the name of its letter - but they are the same
    words in the same order, so an edit-distance alignment of the two phoneme strings
    carries the word boundaries of `alone` over to `clause`. A phoneme of the clause that
    has no counterpart goes to the word of the phoneme before it.
    """
    owners = [w for w, phones in enumerate(alone) for _ in phones]
    ref = [_base(ph) for phones in alone for ph in phones]
    hyp = [_base(ph) for ph in clause]
    n, m = len(hyp), len(ref)
    out: List[List[str]] = [[] for _ in alone]
    if not n or not m:
        return out

    # cost[i][j]: hyp[:i] against ref[:j]
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        row, prev, h = cost[i], cost[i - 1], hyp[i - 1]
        for j in range(1, m + 1):
            sub = prev[j - 1] + (0 if h == ref[j - 1] else 1)
            row[j] = min(sub, prev[j] + 1, row[j - 1] + 1)

    word_of = [-1] * n
    i, j = n, m
    while i > 0 and j > 0:
        here = cost[i][j]
        if here == cost[i - 1][j - 1] + (0 if hyp[i - 1] == ref[j - 1] else 1):
            word_of[i - 1] = owners[j - 1]
            i, j = i - 1, j - 1
        elif here == cost[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1

    # phonemes without a counterpart: the word before them, or the first word after
    last = -1
    for k in range(n):
        if word_of[k] < 0:
            word_of[k] = last
        last = word_of[k]
    nxt = next((w for w in word_of if w >= 0), 0)
    for k in range(n):
        if word_of[k] < 0:
            word_of[k] = nxt
        # an alignment never goes back a word
        if k and word_of[k] < word_of[k - 1]:
            word_of[k] = word_of[k - 1]
        out[word_of[k]].append(clause[k])
    return out


# What a voice cannot read as it is written, rewritten for the phonemizer only: the word
# list keeps the spelling of the transcript.
_ASCII_DIGITS = "0123456789"
_FORM_REWRITES = {
    # the Nepali voice reads Devanagari digits and has no reading for ASCII ones
    "ne": str.maketrans(_ASCII_DIGITS, "०१२३४५६७८९"),
    # the Assamese voice does not know the Bengali ra or the dotted letters, which
    # Assamese pronounces as its own ra
    "as": {0x09B0: "\u09f0", 0x09DC: "\u09f0", 0x09DD: "\u09f0"},
    # the Odia voice does not know the letter wa (U+0B71), which Odia writes for /w/
    # (ସ୍ୱ, ଦ୍ୱ, ତ୍ୱ): it spells every word with it by the names of its letters ("halant",
    # "letter ...", 40 phonemes for ସ୍ୱରୂପ). The older va (U+0B35) it reads as /w/.
    "or": {0x0B71: "\u0b35"},
    # the Macedonian voice does not know the letters with a grave accent, which mark
    # the words сѐ ("everything") and ѝ ("her"), and spells them by their code point
    # ("буква четири пет нула"); the accent does not change the sound
    "mk": {0x0450: "е", 0x0400: "Е", 0x045D: "и", 0x040D: "И"},
    # the Serbian voice does not know them either; Serbian writes the grave accent on
    # these two letters to tell a word from its homograph
    "sr": {0x0450: "е", 0x0400: "Е", 0x045D: "и", 0x040D: "И"},
    # the Amharic and Tigrinya voices spell a few rare syllables by their code point
    # ("letter 12CF"): the texts write ዏ (WOA) for ዋ (ቆመዏል), ዯ (YOA) for ዮ, ጏ (GOA)
    # for ጓ and ፇ (TZOA) for ጿ; Amharic writes ቐ only in Tigrinya names (መቐለ, said
    # with ቀ). The combining gemination marks (U+135D-135F) are read as a foreign
    # word; the voices do not mark gemination, so they go.
    "am": {
        0x12CF: "ዋ",
        0x12EF: "ዮ",
        0x130F: "ጓ",
        0x1347: "ጿ",
        0x1250: "ቀ",
        0x135D: None,
        0x135E: None,
        0x135F: None,
    },
    "ti": {
        0x12CF: "ዋ",
        0x12EF: "ዮ",
        0x130F: "ጓ",
        0x1347: "ጿ",
        0x135D: None,
        0x135E: None,
        0x135F: None,
    },
}

# Ethiopic numerals, which the voices skip: in digits (`geez_number`).
_GEEZ_UNITS = {chr(0x1369 + k): k + 1 for k in range(9)}
_GEEZ_TENS = {chr(0x1372 + k): 10 * (k + 1) for k in range(9)}
_GEEZ_HUNDRED, _GEEZ_MYRIAD = "\u137b", "\u137c"
_GEEZ_RE = re.compile("[\u1369-\u137c]+")


def geez_number(numeral: str) -> str:
    """An Ethiopic numeral in digits: ፲፱፻፹፭ is 1985, ፻፼ is 1000000."""
    total = myriad = part = 0
    for char in numeral:
        if char == _GEEZ_HUNDRED:
            myriad += (part or 1) * 100
            part = 0
        elif char == _GEEZ_MYRIAD:
            total = (total + myriad + part or 1) * 10000
            myriad = part = 0
        else:
            part += _GEEZ_UNITS.get(char) or _GEEZ_TENS[char]
    return str(total + myriad + part)


# Cyrillic words with Latin letters that look the same ("тoрa", "булсa"), typed so in
# Tatar texts: the voice reads the Latin ones as English, by their names.
_HOMOGLYPHS = str.maketrans("aceopxyAEKMHOPCTXBk", "асеорхуАЕКМНОРСТХВк")
_HOMOGLYPH_LANGS = frozenset({"tt"})
_CYRILLIC_RE = re.compile("[\u0400-\u04ff]")
_LATIN_RE = re.compile("[A-Za-z]")


def cyrillic_word(form: str) -> str:
    """A word of Cyrillic letters and Latin ones that look like them, in Cyrillic."""
    if _CYRILLIC_RE.search(form) and _LATIN_RE.search(form):
        return form.translate(_HOMOGLYPHS)
    return form


# The apostrophe of Oromo is a letter, the glottal stop (ta'e, bu'aa); the voice says
# nothing for it, so a "ʔ" goes in after the phonemes of the letters before it.
_GLOTTAL_APOSTROPHE = frozenset({"om"})

# Words of one vowel letter that the voice reads as the name of the letter ("hrɔsso i"
# for ই, the Assamese "this"; the Bengali voice reads it so as well): read as the vowel.
_VOWEL_WORDS = {
    "as": {
        "ই": "ˈi",
        "ঈ": "ˈi",
        "উ": "ˈu",
        "ঊ": "ˈu",
    },
    "bn": {
        "ই": "ˈi",
        "ঈ": "ˈi",
        "উ": "ˈu",
        "ঊ": "ˈu",
    },
    "or": {
        "ଇ": "ˈi",
        "ଈ": "ˈi",
        "ଉ": "ˈu",
        "ଊ": "ˈu",
    },
}

# Clitics that are written with a leading apostrophe, which the normalizer drops with
# the quotation marks. Without it espeak-ng spells the letter: the Afrikaans article
# "'n" comes out as "en" where it is a schwa.
_WORD_REWRITES = {
    "af": {"n": "'n", "t": "'t"},
    "nl": {"n": "'n", "t": "'t"},
}

_PLAIN_WORD_RE = re.compile(r"[^\W\d_]+(?:['\-][^\W\d_]+)*")

# Sindhi in Devanagari, as India writes it (Common Voice has the Arabic letters of
# Pakistan). The voice reads the script but for the dot under a letter, the nukta: it
# says the name of the dot and of the vowel sign after it ("सफ़ीर" comes back as
# "sapha nuktaa iikaar ra"). So the dot is taken off the form the voice reads and put
# back on the phoneme that the letter made - the sounds Sindhi took from Persian and
# Arabic, as the voice reads them from Arabic letters, and its flaps. (The voice reads
# Devanagari with its rules for Nepali: the short vowels are those that are written,
# where the Arabic letters of Sindhi leave them out and the voice with them.)
_SD_NUKTA = "\u093c"
# the letters Unicode has with the dot on them, U+0958 to U+095F
_SD_COMPOSED = str.maketrans(
    {chr(0x0958 + k): base + _SD_NUKTA for k, base in enumerate("कखगजडढफय")}
)
# a letter that takes the dot: the phoneme it makes, and the one it makes with the dot
_SD_DOTTED = {
    "क": ("k", "q"),
    "ख": ("kʰ", "x"),
    "ग": ("ɡ", "ɣ"),
    "ज": ("ɟ", "z"),
    "फ": ("pʰ", "f"),
    "ड": ("ɖ", "ɽ"),
    "ढ": ("ɖʰ", "ɽʰ"),
}


def sindhi_plain(form: str) -> str:
    """A Sindhi word in Devanagari without the dots under its letters."""
    return form.translate(_SD_COMPOSED).replace(_SD_NUKTA, "")


def sindhi_dotted(word: str, phones: List[str]) -> List[str]:
    """
    The phonemes of a Sindhi word that was read without its dots (`sindhi_plain`), with
    the dotted letters as they sound.

    The letters that take a dot make one phoneme each, in the order they stand in, so
    the n-th "ज" of the word is the n-th "ɟ" of its phonemes. A letter whose count does
    not agree with the phonemes - a doubled consonant that the voice wrote as one long
    one - is left as the voice read it.
    """
    word = word.translate(_SD_COMPOSED)
    if _SD_NUKTA not in word:
        return phones
    out = list(phones)
    for letter, (plain, dotted) in _SD_DOTTED.items():
        dots = [
            word[k + 1 : k + 2] == _SD_NUKTA
            for k, ch in enumerate(word)
            if ch == letter
        ]
        if not any(dots):
            continue
        places = [k for k, phone in enumerate(out) if phone.lstrip(STRESS) == plain]
        if len(places) != len(dots):
            continue
        for place, dot in zip(places, dots):
            if dot:
                stress = out[place][: len(out[place]) - len(plain)]
                out[place] = stress + dotted
    return out


class EspeakG2P(G2P):
    """
    espeak-ng on whole clauses, with the phonemes handed back word by word.

    A clause is phonemized in one call, so every word is read in its context: a Russian
    "в" is a consonant in a sentence and a letter name on its own. espeak-ng returns one
    group of phonemes per word it *spoke*, which is not always one per word it was given
    - a number becomes several words, a preposition is glued to the word after it (most
    clauses of Bulgarian, a quarter of the Czech ones). So a clause is trusted to come
    back word for word only when the counts agree and every word reads as one group on
    its own; any other clause is cut by `project_words`, which keeps the in-context
    phonemes and takes only the word boundaries from the stand-alone readings.
    """

    def __init__(self, language: Language, cache_size: int = 200_000):
        super().__init__(language)
        self.code = language.code
        self.voice = language.voice or language.code
        # the espeak-ng 1.52 of the `espeakng-loader` wheel, which reads languages the
        # library of the system may not; that one is left to the English phonemizer
        self.lib = _LibESpeak.bundled() or _LibESpeak.shared()
        self.ordinal_dot = language.code in ORDINAL_DOT
        self.rewrite = _FORM_REWRITES.get(language.code)
        self.word_rewrite = _WORD_REWRITES.get(language.code)
        self._cache: Dict[str, Tuple[List[List[str]], int]] = {}
        self._cache_size = cache_size
        # how the clauses of this front end were mapped onto their words
        self.stats = {"direct": 0, "projected": 0}

    def _soft_dot(self, word: str, next_word: str) -> bool:
        if word.isdigit():
            return self.ordinal_dot
        # "approx. five": a dot before a lower-case word does not end a sentence
        return word[-1:].isalpha() and next_word[:1].islower()

    def _phonemize(self, text: str) -> Tuple[List[List[str]], int]:
        """Phoneme groups of `text`, one per spoken word, and the foreign-word count."""
        hit = self._cache.get(text)
        if hit is not None:
            return hit
        raw = self.lib.text_to_phonemes(text, voice=self.voice)
        raw = unglue(raw, self.code, self.voice)
        flags = _FLAG_RE.findall(raw)
        # a detour is two flags, there and back; one left open ends the clause
        foreign = (len(flags) + 1) // 2
        if self.code == "sd":
            # the Sindhi voice reads Devanagari with its rules for Nepali and says so
            # with a flag: that is the script of the text, not a foreign word
            foreign = sum(flag.lower() not in ("sd", "ne") for flag in flags)
        groups = []
        for group in _FLAG_RE.sub("", raw).split():
            phones = [clean_phone(ph, self.code) for ph in group.split("_")]
            phones = [ph for ph in phones if ph and ph not in STRESS]
            if phones:
                groups.append(phones)
        if len(self._cache) >= self._cache_size:
            self._cache.clear()
        self._cache[text] = (groups, foreign)
        return groups, foreign

    def _glottal_stops(self, word: str, phones: List[str]) -> List[str]:
        """
        `phones` of a word with a "ʔ" where it has an apostrophe between letters: after
        as many phonemes as the letters before it have read alone, if those are the
        first phonemes of the word, or if both end on a vowel (the vowel is read a little
        otherwise in the word: "mi" alone "m i", in mi'oota "m ɪ"). Otherwise nothing
        goes in (2 % of the Oromo words with an apostrophe without the second rule,
        0.1 % with it).
        """
        if "'" not in word.strip("'"):
            return phones
        bare = [phone.lstrip(STRESS) for phone in phones]
        places = []
        for k in range(1, len(word) - 1):
            if word[k] != "'":
                continue
            head = [ph.lstrip(STRESS) for g in self._phonemize(word[:k])[0] for ph in g]
            n = len(head)
            if not n or n > len(bare) or GLOTTAL_STOP in bare[n - 1 : n + 1]:
                continue
            ends_on_vowels = bare[n - 1][:1] in _VOWELS and head[-1][:1] in _VOWELS
            if bare[:n] == head or ends_on_vowels:
                places.append(n)
        out = list(phones)
        for n in sorted(set(places), reverse=True):
            out.insert(n, GLOTTAL_STOP)
        return out

    def _clause(self, forms: List[str]) -> Tuple[List[List[str]], int]:
        """Phonemes of every word of a clause."""
        groups, foreign = self._phonemize(" ".join(forms))
        if len(groups) == len(forms) and all(
            _PLAIN_WORD_RE.fullmatch(form) for form in forms
        ):
            self.stats["direct"] += 1
            return groups, foreign

        alone = [self._phonemize(form)[0] for form in forms]
        if len(groups) == len(forms) and all(len(g) == 1 for g in alone):
            self.stats["direct"] += 1
            return groups, foreign

        self.stats["projected"] += 1
        return (
            project_words(
                [ph for group in groups for ph in group],
                [[ph for group in word for ph in group] for word in alone],
            ),
            foreign,
        )

    def __call__(self, text: str) -> Phonemized:
        norm = normalize_text(text, self.language.code)
        words, forms, punct = split_words(norm, self._soft_dot)
        if self.rewrite:
            forms = [form.translate(self.rewrite) for form in forms]
        if self.word_rewrite:
            forms = [self.word_rewrite.get(form, form) for form in forms]
        if self.code == "sd":
            forms = [sindhi_plain(form) for form in forms]
        if self.code in ("am", "ti"):
            forms = [_GEEZ_RE.sub(lambda m: geez_number(m.group()), f) for f in forms]
        if self.code in _HOMOGLYPH_LANGS:
            forms = [cyrillic_word(form) for form in forms]
        if self.code == "de":
            # espeak-ng takes a dot before a capital for the end of a sentence, and every
            # German noun has one: "3. Mai" is an ordinal only as "3. mai"
            for i in range(len(forms) - 1):
                if forms[i][:-1].isdigit() and forms[i].endswith("."):
                    forms[i + 1] = forms[i + 1][:1].lower() + forms[i + 1][1:]

        phones: List[List[str]] = []
        foreign = 0
        for start, end in clause_spans(len(words), punct):
            clause_phones, clause_foreign = self._clause(forms[start:end])
            phones.extend(clause_phones)
            foreign += clause_foreign
        if self.code in _GLOTTAL_APOSTROPHE and len(phones) == len(words):
            phones = [
                self._glottal_stops(word, word_phones)
                for word, word_phones in zip(words, phones)
            ]
        vowel_words = _VOWEL_WORDS.get(self.code)
        if vowel_words and len(phones) == len(words):
            phones = [
                [vowel_words[word]] if word in vowel_words else word_phones
                for word, word_phones in zip(words, phones)
            ]
        if self.code in _ONGLIDE:
            phones = [merged_onglides(word, self.code) for word in phones]
        if self.code == "sd" and len(phones) == len(words):
            phones = [sindhi_dotted(word, ph) for word, ph in zip(words, phones)]
        return finish(norm, words, phones, punct, foreign)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_FRONTENDS: Dict[str, Callable[[Language], G2P]] = {"espeak": EspeakG2P}


def register(name: str) -> Callable:
    """Register a front end under the `g2p` name of its language rows."""

    def wrap(factory: Callable[[Language], G2P]) -> Callable[[Language], G2P]:
        _FRONTENDS[name] = factory
        return factory

    return wrap


def build_g2p(code: str) -> G2P:
    """The front end of a language of the data plan."""
    language = get_language(code)
    if language.g2p not in _FRONTENDS:
        # the front ends pull in their own packages, so they load on first use
        import voxtream.utils.text.g2p_frontends  # noqa: F401
    if language.g2p not in _FRONTENDS:
        raise KeyError(f"no front end {language.g2p!r} for language {code!r}")
    return _FRONTENDS[language.g2p](language)
