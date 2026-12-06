"""
Phoneme vocabulary for the multi-stream phoneme input.

Every phoneme of the alignment is split into tokens that the model embeds separately
and sums. A vocabulary of English alone, as the English models were trained, has five
streams:

    root    the phoneme itself, stress and length stripped ("ˈɔː" -> "ɔ")
    prefix  the stress mark that was stripped ("ˈ", "ˌ"; "ˊ" in Russian, see below)
    suffix  the length mark that was stripped ("ː")
    punct   the punctuation that follows the word this phoneme ends (". , ? !")
    eow     set on the last phoneme of every word

and a vocabulary of many languages - the extended split - two more, after them:

    tone    the tone of the syllable ("˥˩"; Mandarin, Cantonese, Vietnamese, Thai, ...)
    mark    what else is written on the letters of the phoneme: palatalized ("ʲ"),
            aspirated ("ʰ"), nasalized, syllabic, ... - one token for the marks of a
            phoneme together ("raised+voiceless")

Streams that have nothing to say carry their own PAD token, so a plain
word-internal phoneme is `(root, PAD, PAD, PAD, PAD)`. Punctuation is not a token
of the sequence: it rides on the phoneme that precedes it, which keeps the phoneme
indices of the alignment and the token sequence one to one. The first five streams are the same in both, so
whatever reads the punctuation or the end of a word reads it at the same place.

The root vocabulary is read from a frequency table of already normalized roots
(`valid_phoneme_vocab.json`, `{root: count}`); `normalize()` maps a raw espeak
phoneme onto it:

  1. a leading or trailing "." / "," is a tokenizer artifact and is dropped,
  2. a run of length marks collapses to one ("ːː" -> "ː"),
  3. a leading "ˈ" / "ˌ" becomes the prefix token,
  4. a trailing "ː" becomes the suffix token,
  5. a root that is its own repetition collapses ("ææ" -> "æ"), as long as the
     collapsed form is the one in the vocabulary,
  6. anything left out of the vocabulary becomes UNK with PAD prefix/suffix.

Note that a length mark inside the root is part of the root ("ɔːɹ" stays whole),
only a trailing one is a suffix.

The extended split (`split`, used when the vocabulary has tones or marks) goes on the
same way with what the other languages write on a phoneme:

  - the stress mark is taken wherever it stands, not only in front,
  - the tone letters "˥˦˧˨˩", and the glottal mark "ˀ" among them, are the tone,
  - the marks of `MARKS` are taken off the letters, and are the mark token,
  - a tie bar ("t͡s") is dropped and a look-alike letter ("ε", "g") is the usual one,
  - a doubled root is the root, long ("ss" -> "s" and the suffix; in Italian a long
    "s", where step 5 above drops what in English is a slip),
  - a mark that stands alone is a root of its own.

A tone or a combination of marks the vocabulary does not have is not a reason to lose
the phoneme: the tone is then PAD, and the marks are the first mark of the phoneme that
the vocabulary has alone, or PAD.

The stress marks belong to the vocabulary: `STRESS_TOKENS` for a vocabulary of English
alone, `MULTILINGUAL_STRESS_TOKENS` for one that has Russian in it. Russian has a mark
of its own, `RU_STRESS` ("ˊ"), and no other: its stress comes from RUAccent
(`voxtream.utils.text.ru.stress.mark_stress`), not from espeak-ng, whose marks mean
something else. A vocabulary file says which marks, tones and mark tokens it has, and
one written before there were any is read as English, five streams.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Stream layout
# ---------------------------------------------------------------------------

NUM_STREAMS = 5
ROOT, PREFIX, SUFFIX, PUNCT, EOW = range(NUM_STREAMS)
STREAM_NAMES = ("root", "prefix", "suffix", "punct", "eow")
# the streams of the extended split, after the five every vocabulary has
TONE, MARK = NUM_STREAMS, NUM_STREAMS + 1
NUM_EXTENDED_STREAMS = NUM_STREAMS + 2
EXTENDED_STREAM_NAMES = STREAM_NAMES + ("tone", "mark")

# root stream: specials first, then the phonemes of the vocabulary
ROOT_PAD = 0
ROOT_BOS = 1
ROOT_EOS = 2
ROOT_UNK = 3
ROOT_PROMPT = 4  # a frame of the acoustic prompt, whose text is masked
NUM_ROOT_SPECIAL = 5

# prefix stream
PREFIX_PAD = 0
STRESS_TOKENS = {"ˈ": 1, "ˌ": 2}  # primary, secondary
PREFIX_VOCAB_SIZE = 1 + len(STRESS_TOKENS)
# the stress of Russian, placed by RUAccent: a token no other language has
RU_STRESS = "ˊ"
MULTILINGUAL_STRESS_TOKENS = {**STRESS_TOKENS, RU_STRESS: 3}

# suffix stream
SUFFIX_PAD = 0
SUFFIX_LONG = 1
SUFFIX_VOCAB_SIZE = 2

# punctuation stream
PUNCT_PAD = 0
PUNCT_TOKENS = {".": 1, ",": 2, "?": 3, "!": 4}
PUNCT_VOCAB_SIZE = 1 + len(PUNCT_TOKENS)
# a word may carry several symbols ("?!", '."'); the strongest one wins
PUNCT_PRIORITY = {"?": 4, "!": 3, ".": 2, ",": 1}
TERMINAL_PUNCT = frozenset({".", "?", "!"})
TERMINAL_PUNCT_TOKENS = frozenset(PUNCT_TOKENS[s] for s in TERMINAL_PUNCT)

# end-of-word stream
EOW_PAD = 0
EOW_SET = 1
EOW_VOCAB_SIZE = 2

# tone and mark streams
TONE_PAD = 0
MARK_PAD = 0

LENGTH_MARK = "ː"
_EDGE_ARTIFACTS = ".,"

# ---------------------------------------------------------------------------
# The extended split
# ---------------------------------------------------------------------------

STRESS_MARKS = "".join(MULTILINGUAL_STRESS_TOKENS)
TONE_LETTERS = "˥˦˧˨˩"
GLOTTAL = "ˀ"
TIE = "͡"
# what is written on a letter, and the name of the mark it is
MARKS = {
    "ʲ": "palatalized",
    "ʰ": "aspirated",
    "ʷ": "labialized",
    "ˤ": "pharyngealized",
    "ʼ": "ejective",
    GLOTTAL: "glottalized",
    "̃": "nasalized",
    "̩": "syllabic",
    "̍": "syllabic",
    "̯": "non-syllabic",
    "̥": "voiceless",
    "̊": "voiceless",
    "̪": "dental",
    "̻": "laminal",
    "̺": "apical",
    "̝": "raised",
    "͈": "tense",
    "̆": "extra-short",
}
MARK_SEPARATOR = "+"
# letters that are written as another letter by some front end
ALIASES = {"ε": "ɛ", "g": "ɡ"}


class Parts(NamedTuple):
    """A phoneme, split: `marks` is the names of its marks, sorted, "+" between them."""

    root: str
    stress: str = ""
    length: str = ""
    tone: str = ""
    marks: str = ""


def halved(root: str) -> str:
    """ "aa" -> "a", "aaaa" -> "a"; anything that is not a repetition is kept."""
    while len(root) >= 2 and len(root) % 2 == 0:
        half = len(root) // 2
        if root[:half] != root[half:]:
            break
        root = root[:half]
    return root


def letters(phone: str) -> Parts:
    """The letters of a phoneme, with its length marks, and what was written on them."""
    ph = phone.strip().strip(_EDGE_ARTIFACTS)
    stress = next((ch for ch in ph if ch in STRESS_MARKS), "")
    tone = ""
    if any(ch in TONE_LETTERS for ch in ph):
        tone = "".join(ch for ch in ph if ch in TONE_LETTERS or ch == GLOTTAL)
    marks = sorted({MARKS[ch] for ch in ph if ch in MARKS and ch not in tone})
    ph = "".join(
        ALIASES.get(ch, ch)
        for ch in ph
        if ch not in STRESS_MARKS and ch not in tone and ch not in MARKS and ch != TIE
    )
    while LENGTH_MARK * 2 in ph:
        ph = ph.replace(LENGTH_MARK * 2, LENGTH_MARK)
    return Parts(ph, stress, "", tone, MARK_SEPARATOR.join(marks))


def split(phone: str) -> Parts:
    """A phoneme with everything that is written on its letters taken off them."""
    ph, stress, length, tone, marks = letters(phone)
    if not ph.strip(LENGTH_MARK):
        # a mark that stands alone is a phoneme of its own
        bare = "".join(ch for ch in phone.strip() if ch not in STRESS_MARKS)
        return Parts(bare, stress)
    if ph.endswith(LENGTH_MARK):
        length, ph = LENGTH_MARK, ph[: -len(LENGTH_MARK)]
    half = halved(ph)
    if half != ph:
        ph, length = half, LENGTH_MARK
    return Parts(ph, stress, length, tone, marks)


@dataclass
class PhonemeVocab:
    """Root vocabulary plus the attribute streams."""

    roots: List[str]
    # stress mark -> prefix token; PREFIX_PAD is the phoneme without one
    stress: Dict[str, int] = field(default_factory=lambda: dict(STRESS_TOKENS))
    # the extended split: the tones and the mark tokens ("aspirated",
    # "raised+voiceless"), the most frequent first; a vocabulary without them is one
    # of English alone, with five streams
    tones: List[str] = field(default_factory=list)
    marks: List[str] = field(default_factory=list)
    root_to_id: Dict[str, int] = field(init=False)
    tone_to_id: Dict[str, int] = field(init=False)
    mark_to_id: Dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        if sorted(self.stress.values()) != list(range(1, len(self.stress) + 1)):
            raise ValueError(f"stress tokens {self.stress} are not 1..n")
        self.root_to_id = {
            root: NUM_ROOT_SPECIAL + i for i, root in enumerate(self.roots)
        }
        self.tone_to_id = {tone: 1 + i for i, tone in enumerate(self.tones)}
        self.mark_to_id = {mark: 1 + i for i, mark in enumerate(self.marks)}
        for name, values in (("tones", self.tones), ("marks", self.marks)):
            if len(set(values)) != len(values) or "" in values:
                raise ValueError(f"{name} repeat or are empty: {values}")
        # the stored streams are uint8, and so are the attribute offsets added to them
        if self.root_vocab_size > 255 or sum(self.vocab_sizes[1:]) > 255:
            raise ValueError(
                f"{self.root_vocab_size} roots and {sum(self.vocab_sizes[1:])} "
                "attribute tokens do not fit the uint8 phoneme streams"
            )

    # -- construction -------------------------------------------------------

    @classmethod
    def from_counts(
        cls,
        path: Path,
        stress: Optional[Dict[str, int]] = None,
        attributes: Optional[Path] = None,
    ) -> "PhonemeVocab":
        """
        Build from `{root: count}`, most frequent root first.

        `attributes` is the file of the values the other parts may take
        (`valid_phoneme_attributes.json` of `phoneme_stats.py`): with it the
        vocabulary is one of the extended split, with the tones and the mark tokens
        of the file and - unless `stress` says otherwise - the Russian stress mark if
        the file has it.
        """
        with open(path, encoding="utf8") as f:
            counts = json.load(f)
        roots = [r for r, _ in sorted(counts.items(), key=lambda kv: -kv[1])]
        if attributes is None:
            return cls(roots=roots, stress=dict(stress or STRESS_TOKENS))
        with open(attributes, encoding="utf8") as f:
            valid = json.load(f)
        if stress is None:
            russian = RU_STRESS in valid.get("stress", {}).get("valid", {})
            stress = MULTILINGUAL_STRESS_TOKENS if russian else STRESS_TOKENS
        return cls(
            roots=roots,
            stress=dict(stress),
            tones=list(valid["tone"]["valid"]),
            marks=list(valid["mark_combinations"]["valid"]),
        )

    @classmethod
    def load(cls, path: Path) -> "PhonemeVocab":
        with open(path, encoding="utf8") as f:
            data = json.load(f)
        return cls(
            roots=list(data["roots"]),
            stress=dict(data.get("stress", STRESS_TOKENS)),
            tones=list(data.get("tones", [])),
            marks=list(data.get("marks", [])),
        )

    def save(self, path: Path) -> None:
        """Write the vocabulary the dataset was built with, for inference."""
        payload = {
            "roots": self.roots,
            "vocab_sizes": list(self.vocab_sizes),
            "streams": list(self.stream_names),
            "specials": {
                "pad": ROOT_PAD,
                "bos": ROOT_BOS,
                "eos": ROOT_EOS,
                "unk": ROOT_UNK,
                "prompt": ROOT_PROMPT,
            },
            "stress": self.stress,
            "punct": PUNCT_TOKENS,
            "tones": self.tones,
            "marks": self.marks,
        }
        with open(path, "w", encoding="utf8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    # -- layout ---------------------------------------------------------------

    @property
    def extended(self) -> bool:
        """Whether phonemes are split the extended way: tone and marks off the root."""
        return bool(self.tones or self.marks)

    @property
    def num_streams(self) -> int:
        return NUM_EXTENDED_STREAMS if self.extended else NUM_STREAMS

    @property
    def stream_names(self) -> Tuple[str, ...]:
        return EXTENDED_STREAM_NAMES if self.extended else STREAM_NAMES

    @property
    def root_vocab_size(self) -> int:
        return NUM_ROOT_SPECIAL + len(self.roots)

    @property
    def vocab_sizes(self) -> Tuple[int, ...]:
        """Tokens of every stream; the model's root size and attribute sizes."""
        sizes: Tuple[int, ...] = (
            self.root_vocab_size,
            1 + len(self.stress),
            SUFFIX_VOCAB_SIZE,
            PUNCT_VOCAB_SIZE,
            EOW_VOCAB_SIZE,
        )
        if self.extended:
            sizes += (1 + len(self.tones), 1 + len(self.marks))
        return sizes

    # -- encoding -----------------------------------------------------------

    def normalize(self, phoneme: str) -> Tuple[int, int, int]:
        """Map a raw espeak phoneme onto `(root, prefix, suffix)` token ids."""
        if self.extended:
            row = self.row(phoneme)
            return row[ROOT], row[PREFIX], row[SUFFIX]
        ph = phoneme.strip().strip(_EDGE_ARTIFACTS)

        # "ːː" and longer runs mean the same as a single mark
        while LENGTH_MARK * 2 in ph:
            ph = ph.replace(LENGTH_MARK * 2, LENGTH_MARK)

        prefix = PREFIX_PAD
        if ph[:1] in self.stress:
            prefix = self.stress[ph[0]]
            ph = ph[1:]

        suffix = SUFFIX_PAD
        if ph.endswith(LENGTH_MARK):
            suffix = SUFFIX_LONG
            ph = ph[: -len(LENGTH_MARK)]

        # "ææ" is a doubled "æ"; prefer whichever form the vocabulary holds
        for candidate in (_collapse_repetition(ph), ph):
            root = self.root_to_id.get(candidate)
            if root is not None:
                return root, prefix, suffix

        return ROOT_UNK, PREFIX_PAD, SUFFIX_PAD

    def mark_token(self, marks: str) -> int:
        """The token of the marks of a phoneme: all of them, or the first it has alone."""
        if not marks:
            return MARK_PAD
        token = self.mark_to_id.get(marks)
        if token is not None:
            return token
        alone = set(marks.split(MARK_SEPARATOR))
        return next((self.mark_to_id[m] for m in self.marks if m in alone), MARK_PAD)

    def row(self, phoneme: str) -> List[int]:
        """
        The tokens of a phoneme, one per stream of this vocabulary; the punctuation
        and the end of the word, which are not the phoneme's own, are PAD.
        """
        if not self.extended:
            root, prefix, suffix = self.normalize(phoneme)
            return [root, prefix, suffix, PUNCT_PAD, EOW_PAD]
        row = [ROOT_UNK] + [0] * (NUM_EXTENDED_STREAMS - 1)
        parts = split(phoneme)
        root = self.root_to_id.get(parts.root)
        if root is None:
            return row  # as now: an unknown phoneme has nothing on it
        row[ROOT] = root
        row[PREFIX] = self.stress.get(parts.stress, PREFIX_PAD)
        row[SUFFIX] = SUFFIX_LONG if parts.length else SUFFIX_PAD
        row[TONE] = self.tone_to_id.get(parts.tone, TONE_PAD)
        row[MARK] = self.mark_token(parts.marks)
        return row

    def special(self, root: int) -> Tuple[int, ...]:
        """A token for BOS/EOS/PROMPT on every stream, PAD everywhere but the root."""
        return (root,) + (0,) * (self.num_streams - 1)

    def prompt_tokens(self, num_rows: int) -> np.ndarray:
        """
        `[num_rows, streams]` tokens of the masked prompt: `[BOS]`, then one `[PROMPT]`
        per prompt frame, the sequence the crop of a training sample starts with.
        """
        rows = np.zeros((num_rows, self.num_streams), dtype=np.int64)
        rows[:, ROOT] = ROOT_PROMPT
        rows[0, ROOT] = ROOT_BOS
        return rows


def _collapse_repetition(root: str) -> str:
    """ "aa" -> "a", "aaaa" -> "a"; anything that is not a repetition is kept."""
    return halved(root)


def punct_token(symbols: str) -> int:
    """The strongest punctuation token of a run of symbols, PAD if there is none."""
    best, best_rank = PUNCT_PAD, 0
    for symbol in symbols:
        rank = PUNCT_PRIORITY.get(symbol, 0)
        if rank > best_rank:
            best, best_rank = PUNCT_TOKENS[symbol], rank
    return best
