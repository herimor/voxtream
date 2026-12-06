"""
Front ends for the languages espeak-ng cannot read.

Every class here is registered under the `g2p` name of its rows in `languages.py` and
returns the same `Phonemized` as `EspeakG2P`, in the same phoneme alphabet:

  - one token per phoneme; an affricate is one token without a tie bar (`tɕ`, `tsʰ`), a
    diphthong is one token (`ai`, `ou`), a long vowel or a geminate carries `ː`,
  - stress, where the tool gives it, is a `ˈ` in front of the vowel token,
  - a tone is written in Chao tone letters at the end of the nucleus token of its
    syllable (`a˥˩`), the way `clean_phone` writes the tones of Vietnamese.

  cmn  `pypinyin`   pypinyin readings, jieba words, tone sandhi, pinyin -> IPA
  yue  `jyutping`   ToJyutping readings, words by maximum matching on the word list of
                    pycantonese, Jyutping -> IPA
  ja   `openjtalk`  the words and readings of the Open JTalk front end, kana -> IPA
  th   `pythainlp`  newmm words, the thaig2p model word by word
  he   `renikud`    the renikud model on the sentence
  ar   `catt`       CATT diacritics, then espeak-ng on the diacritized text
  mt mn my `epitran`  Epitran letter-to-sound tables (`Language.voice` is the code);
                    Burmese syllable by syllable, with its tones read off the spelling

Numbers are read where the language makes it cheap: in Chinese numerals (cmn, yue), by
Open JTalk (ja), in Thai and Maltese words (th, mt), by espeak-ng (ar). In Hebrew,
Mongolian and Burmese a number stays unread.

The packages and the models are loaded on the first call, not on import and not when
the front end is built, so a front end can be built before a DataLoader forks its
workers (the Arabic one opens the espeak-ng library when it is built, as `EspeakG2P`
does). The models run on the CPU with one thread.

A word in another script ("iPhone" in a Chinese sentence) is read by the English voice
of espeak-ng and counted in `Phonemized.foreign`; a word nothing can read (a number in
Hebrew, a stray symbol) gets no phonemes and `finish` counts it in `unread`.
"""

import dataclasses
import logging
import re
import unicodedata
import warnings
from typing import (
    Callable,
    ClassVar,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
)

import regex

from voxtream.utils.text.g2p import (
    G2P,
    PUNCTUATION,
    EspeakG2P,
    Phonemized,
    clause_spans,
    finish,
    register,
    split_words,
)
from voxtream.utils.text.languages import Language, get_language
from voxtream.utils.text.multilingual import normalize_text

# words, their phonemes and the number of foreign words among them
Reading = Tuple[List[str], List[List[str]], int]

# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------

# an IPA letter, then letters, modifiers (`ː ʰ ʲ`, tone letters) and combining marks
_IPA_LETTER = "a-zæçðøħŋœβθχ\u0250-\u02af\u1d00-\u1dbf"
_IPA_RE = re.compile(f"[ˈˌ]?[{_IPA_LETTER}][{_IPA_LETTER}\u02b0-\u02ff\u0300-\u036f]*")
_TIES = {0x361: None, 0x35C: None}
_CACHE_SIZE = 200_000


def is_ipa(token: str) -> bool:
    """Whether `token` is written in the phoneme alphabet of the front ends."""
    return _IPA_RE.fullmatch(token) is not None


def _tidy(tokens: Iterable[str]) -> List[str]:
    """Tokens of a tool in the shared alphabet; one that is not IPA is dropped."""
    out = []
    for token in tokens:
        token = token.translate(_TIES).replace("g", "ɡ")
        if is_ipa(token):
            out.append(token)
    return out


def _table(text: str) -> Dict[str, Tuple[str, ...]]:
    """A table written as "key=a,b key=c": every key with the tuple of its values."""
    pairs = (item.split("=") for item in text.split())
    return {key: tuple(value.split(",")) if value else () for key, value in pairs}


def _pairs(text: str) -> Dict[str, str]:
    """A table written as "key=value key=value"."""
    return dict(item.split("=") for item in text.split())


_english_g2p: Optional[EspeakG2P] = None


def _english(word: str) -> List[str]:
    """A word in Latin letters, read by the English voice of espeak-ng."""
    global _english_g2p
    if _english_g2p is None:
        _english_g2p = EspeakG2P(get_language("en"))
    groups, _ = _english_g2p._phonemize(word)
    return [phone for group in groups for phone in group]


def _onnx_session(path: str):
    """An onnxruntime session on the CPU with one thread, safe to use after a fork."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def _remember(cache: Dict, key, value):
    if len(cache) >= _CACHE_SIZE:
        cache.clear()
    cache[key] = value
    return value


def _batches(
    sizes: Sequence[int], stops: Sequence[bool], limit: int
) -> List[Tuple[int, int]]:
    """
    Ranges of consecutive words of `limit` characters at most, for a model that reads
    a text of limited length. `sizes` are the lengths of the words and `stops` says
    which ones a punctuation mark follows: a range ends behind one if it can.
    """
    out = []
    start = 0
    while start < len(sizes):
        end, size, stop = start, 0, start
        while end < len(sizes) and (end == start or size + sizes[end] < limit):
            size += sizes[end] + 1
            end += 1
            if stops[end - 1]:
                stop = end
        if end < len(sizes) and stop > start:
            end = stop
        out.append((start, end))
        start = end
    return out


_NUMBER = r"(?:(?<![^\s])-)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
_NUMBER_RE = re.compile(_NUMBER)


def _run_re(native: str) -> "regex.Pattern[str]":
    """
    Cuts a clause of a script written without spaces into runs of one kind: `native`
    (the characters of the script), `number`, `foreign` (letters of another script),
    `skip` (spaces, the marks that join words and punctuation the normalizer does not
    know) and `symbol` (anything else: `%`, `+`, `°`).
    """
    return regex.compile(
        rf"(?P<native>[{native}]+)"
        rf"|(?P<number>{_NUMBER})"
        rf"|(?P<foreign>(?:(?![{native}])[\p{{L}}\p{{M}}])+)"
        r"|(?P<skip>[\s\p{P}]+)"
        r"|(?P<symbol>.)"
    )


class _ClauseG2P(G2P):
    """
    A front end that reads a clause - the text between two punctuation marks - at a time
    and finds the words itself: the script has no spaces between its words, and a space
    that the transcript has is not a reliable word boundary.
    """

    def _clause(self, text: str) -> Reading:
        raise NotImplementedError

    def __call__(self, text: str) -> Phonemized:
        norm = normalize_text(text, self.language.code)
        chunks, _, punct = split_words(norm)
        words: List[str] = []
        phones: List[List[str]] = []
        foreign = 0
        # number of words in the chunks before every chunk boundary a mark stands at
        ends = [0] * (len(chunks) + 1)
        for start, end in clause_spans(len(chunks), punct):
            clause_words, clause_phones, clause_foreign = self._clause(
                " ".join(chunks[start:end])
            )
            words.extend(clause_words)
            phones.extend(clause_phones)
            foreign += clause_foreign
            ends[end] = len(words)
        return finish(
            norm, words, phones, [(mark, ends[pos]) for mark, pos in punct], foreign
        )


# ---------------------------------------------------------------------------
# Chinese: Mandarin and Cantonese
# ---------------------------------------------------------------------------

_HAN = r"\p{Han}"
_HAN_DIGITS = "零一二三四五六七八九"


class _ChineseNumbers:
    """Numbers written in digits, in the numerals they are read with."""

    def __init__(
        self,
        big: Sequence[str],
        point: str,
        minus: str,
        pair: str,
        pair_units: bool,
        counters: str,
    ):
        self.big = big  # the names of 10^4, 10^8 and 10^12
        self.point = point
        self.minus = minus
        self.pair = pair  # the 2 of a quantity: 两 / 兩
        self.pair_units = pair_units  # ... also in front of 千, 万 and 亿 (Mandarin)
        self.counters = counters  # ... and, for a bare 2, in front of these

    def spell(self, digits: str) -> str:
        return "".join(_HAN_DIGITS[int(d)] for d in digits)

    def _section(self, n: int) -> str:
        """0 < n < 10000."""
        out, gap = "", False
        for power, unit in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
            digit, n = divmod(n, power)
            if not digit:
                gap = bool(out)
                continue
            if gap:
                out += "零"
                gap = False
            name = _HAN_DIGITS[digit]
            if digit == 2 and unit == "千" and self.pair_units:
                name = self.pair
            out += name + unit
        return out

    def integer(self, digits: str) -> str:
        # a number with a leading zero ("08", "0230") or a very long one is an
        # identifier, read digit by digit
        if len(digits) > 16 or (len(digits) > 1 and digits[0] == "0"):
            return self.spell(digits)
        n = int(digits)
        if n == 0:
            return _HAN_DIGITS[0]
        sections = []
        while n:
            n, rest = divmod(n, 10000)
            sections.append(rest)
        out, gap = "", False
        for i in range(len(sections) - 1, -1, -1):
            section = sections[i]
            if not section:
                gap = bool(out)
                continue
            if out and (gap or section < 1000):
                out += "零"
            gap = False
            name = self._section(section)
            if section == 2 and i and self.pair_units:
                name = self.pair
            out += name + self.big[i]
        return out[1:] if out.startswith("一十") else out

    def read(self, token: str, after: str = "") -> str:
        """`token` as numerals; `after` is the text that follows it."""
        percent = token.endswith("%")
        negative = token.startswith("-")
        whole, _, fraction = token.strip("-%").replace(",", "").partition(".")
        if not fraction and len(whole) == 4 and whole[0] in "12" and after[:1] == "年":
            out = self.spell(whole)  # a year
        elif (
            whole == "2"
            and not fraction
            and not percent
            and after[:1] in self.counters
            and after[:2] not in ("年级", "年級")
        ):
            out = self.pair
        else:
            out = self.integer(whole)
            if fraction:
                out += self.point + self.spell(fraction)
        if percent:
            out = "百分之" + out
        return self.minus + out if negative else out


class _ChineseG2P(_ClauseG2P):
    """
    A clause of Chinese: the characters go to a word segmenter, a number is read out in
    numerals, and the readings of both are looked up together, so that a reading (and a
    tone) can depend on the characters around it.
    """

    numbers: _ChineseNumbers

    def __init__(self, language: Language):
        super().__init__(language)
        self._runs = _run_re(_HAN)
        self._spaces = regex.compile(rf"(?<=[{_HAN}])\s+(?=[{_HAN}])")
        self._han = regex.compile(rf"[{_HAN}]+")

    def _segment(self, run: str) -> List[str]:
        raise NotImplementedError

    def _read(self, words: List[str], readings: List[str]) -> List[List[str]]:
        """Phonemes of consecutive words; `readings` are the characters they are read as."""
        raise NotImplementedError

    def _clause(self, text: str) -> Reading:
        # A space between characters is where the normalizer took a quote or a bracket
        # out, and a boundary for the segmenter - unless the transcript is spaced by
        # character ("土 耳 其"), which leaves it nothing to segment.
        runs = [chunk for chunk in text.split() if self._han.fullmatch(chunk)]
        if len(runs) > 3 and sum(map(len, runs)) <= 1.2 * len(runs):
            text = self._spaces.sub("", text)
        words: List[str] = []
        phones: List[List[str]] = []
        foreign = 0
        pending: Tuple[List[str], List[str]] = ([], [])

        def flush() -> None:
            if pending[0]:
                words.extend(pending[0])
                phones.extend(self._read(*pending))
                pending[0].clear()
                pending[1].clear()

        for match in self._runs.finditer(text):
            kind, run = match.lastgroup, match.group()
            if kind == "native":
                for word in self._segment(run):
                    pending[0].append(word)
                    pending[1].append(word)
            elif kind == "number":
                pending[0].append(run)
                pending[1].append(self.numbers.read(run, text[match.end() :].lstrip()))
            elif kind != "skip":
                flush()
                words.append(run)
                phones.append(_english(run) if kind == "foreign" else [])
                foreign += kind == "foreign"
        flush()
        return words, phones, foreign


# -- Mandarin ---------------------------------------------------------------

_PINYIN_INITIALS = _pairs(
    "b=p p=pʰ m=m f=f d=t t=tʰ n=n l=l g=k k=kʰ h=x j=tɕ q=tɕʰ x=ɕ "
    "zh=ʈʂ ch=ʈʂʰ sh=ʂ r=ʐ z=ts c=tsʰ s=s"
)
# final -> medial, nucleus, coda (`-` for none)
_PINYIN_FINALS = {
    final: tuple(part.strip("-") for part in parts)
    for final, parts in _table(
        "a=-,a,- o=-,o,- e=-,ɤ,- ê=-,ɛ,- ai=-,ai,- ei=-,ei,- ao=-,au,- ou=-,ou,- "
        "an=-,a,n en=-,ə,n ang=-,ɑ,ŋ eng=-,ə,ŋ ong=-,ʊ,ŋ er=-,ɚ,- "
        "i=-,i,- ia=j,a,- ie=j,ɛ,- io=j,o,- iao=j,au,- iu=j,ou,- iou=j,ou,- "
        "ian=j,ɛ,n in=-,i,n iang=j,ɑ,ŋ ing=-,i,ŋ iong=j,ʊ,ŋ "
        "u=-,u,- ua=w,a,- uo=w,o,- uai=w,ai,- ui=w,ei,- uei=w,ei,- "
        "uan=w,a,n un=w,ə,n uen=w,ə,n uang=w,ɑ,ŋ ueng=w,ə,ŋ "
        "ü=-,y,- üe=ɥ,ɛ,- üan=ɥ,ɛ,n ün=-,y,n"
    ).items()
}
# interjections without a vowel: onset, syllabic consonant
_PINYIN_SYLLABIC = {
    "m": ("", "m\u0329"),
    "n": ("", "n\u0329"),
    "ng": ("", "ŋ\u030d"),
    "hm": ("x", "m\u0329"),
    "hn": ("x", "n\u0329"),
    "hng": ("x", "ŋ\u030d"),
}
_MANDARIN_TONES = {"1": "˥", "2": "˧˥", "3": "˨˩˦", "4": "˥˩", "5": ""}
# 儿 at the end of these is a syllable of its own (the child of 女儿), not a suffix
_ER_WORDS = frozenset(
    "女儿 婴儿 幼儿 胎儿 孤儿 男儿 健儿 少儿 小儿 生儿 血儿 宠儿 弃儿 患儿 妻儿 产儿 "
    "能儿 运儿 侄儿 孙儿 病儿".split()
)
_HAN_NUMERALS = frozenset("零〇一二三四五六七八九十百千万亿两第")


def _pinyin_phones(syllable: str, tone: str, erhua: bool = False) -> List[str]:
    """
    A pinyin syllable without its tone number ("zhong") as IPA tokens, the tone letters
    on the nucleus. With `erhua` the syllable takes the r of a following 儿.
    """
    syllable = syllable.replace("v", "ü").replace("u:", "ü")
    letters = _MANDARIN_TONES.get(tone, "")
    if syllable in _PINYIN_SYLLABIC:
        onset, nucleus = _PINYIN_SYLLABIC[syllable]
        return ([onset] if onset else []) + [nucleus + letters]

    initial = syllable[:2] if syllable[:2] in ("zh", "ch", "sh") else syllable[:1]
    if initial in ("y", "w"):
        # y and w spell a medial, or nothing in front of the vowel they stand for
        final = syllable[1:]
        if initial == "y":
            if final.startswith("u"):
                final = "ü" + final[1:]
            elif not final.startswith("i"):
                final = "i" + final
        elif final != "u":
            final = "u" + final
        initial = ""
    elif initial in _PINYIN_INITIALS:
        final = syllable[len(initial) :]
        if initial in "jqx" and final.startswith("u"):
            final = "ü" + final[1:]
    else:
        initial, final = "", syllable
    if final not in _PINYIN_FINALS:
        return []

    medial, nucleus, coda = _PINYIN_FINALS[final]
    if final == "i" and initial in ("z", "c", "s"):
        nucleus = "ɹ̩"
    elif final == "i" and initial in ("zh", "ch", "sh", "r"):
        nucleus = "ɻ̩"
    elif final == "o" and initial in ("b", "p", "m", "f"):
        medial = "w"
    if erhua:
        if nucleus in ("ɹ̩", "ɻ̩"):
            nucleus, coda = "ɚ", ""
        else:
            # the r replaces the coda and the glide a diphthong ends in
            nucleus, coda = {"ai": "a", "ei": "ə"}.get(nucleus, nucleus), "ɻ"
    tokens = [_PINYIN_INITIALS.get(initial, ""), medial, nucleus + letters, coda]
    return [token for token in tokens if token]


def _mandarin_sandhi(
    text: str, tones: List[str], feet: List[Tuple[int, int]], words: List[int]
) -> None:
    """
    Tone sandhi over the syllables of a clause, in place.

    `tones[i]` is the tone of character `text[i]`, `words[i]` the number of its word and
    `feet` the syllable ranges the third-tone rule applies in first: two-syllable feet
    inside a word. The rules are the ones every description of Mandarin gives:

      - 一 is yi2 before a fourth tone and yi4 before any other, but keeps yi1 at the
        end of a word and in a number or an ordinal (第一, 十一, 一九九零),
      - 不 is bu2 before a fourth tone,
      - both lose their tone between the two halves of a reduplication (看一看, 是不是),
      - a third tone before a third tone is a second tone: first inside a foot, then
        between the feet of a word and at last between words, each time from the end
        backwards, so 我很好 is 3 2 3 and 展览馆 is 2 2 3.
    """
    n = len(tones)
    for i, char in enumerate(text):
        if char not in "一不" or not tones[i]:
            continue
        after = tones[i + 1] if i + 1 < n else ""
        if 0 < i < n - 1 and text[i - 1] == text[i + 1]:
            tones[i] = "5"
        elif char == "不":
            if after == "4":
                tones[i] = "2"
        else:
            single = (i == 0 or words[i - 1] != words[i]) and (
                i + 1 == n or words[i + 1] != words[i]
            )
            counted = (i > 0 and text[i - 1] in _HAN_NUMERALS) or (
                i + 1 < n and text[i + 1] in "零〇一二三四五六七八九十"
            )
            ends_word = i + 1 == n or (words[i + 1] != words[i] and not single)
            if counted or ends_word or not after or text[i + 1] in "月号楼级等流":
                tones[i] = "1"
            elif after == "4" or (after == "5" and text[i + 1] in "个個"):
                tones[i] = "2"
            else:
                tones[i] = "4"

    for start, end in feet:
        if end - start == 2 and tones[start] == "3" and tones[start + 1] == "3":
            tones[start] = "2"
    for inside in (True, False):
        for k in range(len(feet) - 1, 0, -1):
            left, right = feet[k - 1][1] - 1, feet[k][0]
            if (
                (words[left] == words[right]) == inside
                and tones[left] == "3"
                and tones[right] == "3"
            ):
                tones[left] = "2"


@register("pypinyin")
class MandarinG2P(_ChineseG2P):
    """
    Mandarin: pypinyin for the readings, jieba for the words.

    pypinyin reads the whole run of characters with its own phrase table, which is what
    disambiguates 银行 from 行长; jieba only says where the words are. pypinyin's own
    `tone_sandhi` option is not used: it leaves 一 before a fourth tone at yi1 and looks
    at the last run of third tones of a phrase only, so the sandhi is done here.
    """

    numbers = _ChineseNumbers(
        big=("", "万", "亿", "兆"),
        point="点",
        minus="负",
        pair="两",
        pair_units=True,
        counters="个位次天种名只条张件岁人倍年家周秒分点块本支辆架艘座所间场项类国口头匹颗"
        "套把台部份对双道门片篇首幅栋枚层吨米克升",
    )

    def __init__(self, language: Language):
        super().__init__(language)
        self._jieba = None
        self._pinyin: Optional[Callable[[str], List[str]]] = None

    def _load(self) -> None:
        import jieba
        from pypinyin import Style, lazy_pinyin

        jieba.setLogLevel(logging.WARNING)
        jieba.initialize()
        self._jieba = jieba

        def pinyin(text: str) -> List[str]:
            return lazy_pinyin(
                text,
                style=Style.TONE3,
                neutral_tone_with_five=True,
                # a character without a reading keeps its place in the list
                errors=lambda chars: [""] * len(chars),
            )

        self._pinyin = pinyin

    def _segment(self, run: str) -> List[str]:
        if self._jieba is None:
            self._load()
        return self._jieba.lcut(run)

    def _feet(self, reading: str, start: int) -> List[Tuple[int, int]]:
        """Feet of a word: pairs from the left, or 1 + 2 where the word is built so."""
        n = len(reading)
        if n == 3:
            freq = self._jieba.dt.FREQ
            if freq.get(reading[1:], 0) > 0 and not freq.get(reading[:2], 0):
                return [(start, start + 1), (start + 1, start + 3)]
        return [(start + i, start + min(i + 2, n)) for i in range(0, n, 2)]

    def _read(self, words: List[str], readings: List[str]) -> List[List[str]]:
        if self._pinyin is None:
            self._load()
        text = "".join(readings)
        pinyin = self._pinyin(text)
        if len(pinyin) != len(text):
            # the phrase table moved a syllable: read the characters one at a time
            pinyin = [(self._pinyin(char) or [""])[0] for char in text]
        # a character is read as one syllable; the few that are read as two keep both
        syllables = [item.split() or [""] for item in pinyin]
        bases = [[s.rstrip("12345") for s in item] for item in syllables]
        tones = [item[-1][-1:] if item[-1][-1:].isdigit() else "" for item in syllables]

        owner: List[int] = []
        feet: List[Tuple[int, int]] = []
        for index, reading in enumerate(readings):
            feet.extend(self._feet(reading, len(owner)))
            owner.extend([index] * len(reading))
        _mandarin_sandhi(text, tones, feet, owner)

        out: List[List[str]] = []
        pos = 0
        for reading in readings:
            end = pos + len(reading)
            # 花儿: the suffix is the r of the syllable before it
            erhua = (
                end - pos > 1
                and reading[-1] == "儿"
                and bases[end - 1] == ["er"]
                and reading[-2:] not in _ER_WORDS
                and bool(bases[end - 2][-1])
            )
            phones: List[str] = []
            last = end - 1 if erhua else end
            for i in range(pos, last):
                for k, base in enumerate(bases[i]):
                    final = k + 1 == len(bases[i])
                    tone = tones[i] if final else syllables[i][k][-1:]
                    phones.extend(
                        _pinyin_phones(base, tone, erhua and final and i + 1 == last)
                    )
            out.append(phones)
            pos = end
        return out


# -- Cantonese --------------------------------------------------------------

_JYUTPING_RE = re.compile(
    r"([gk]w?|ng|[bpmfdtnlhwzcsj]?)(aa?|oe|eo|yu|[eiou])(ng|[iumnptk]?)([1-6])"
)
_JYUTPING_ONSETS = _pairs(
    "b=p p=pʰ m=m f=f d=t t=tʰ n=n l=l g=k k=kʰ ng=ŋ h=h gw=kʷ kw=kʷʰ w=w "
    "z=ts c=tsʰ s=s j=j"
)
_JYUTPING_NUCLEI = _pairs("aa=aː a=ɐ e=ɛː i=iː o=ɔː u=uː oe=œː eo=ɵ yu=yː")
# the rimes whose vowel is not the vowel of the open syllable: nucleus, coda
_JYUTPING_RIMES = {
    "ei": ("ei", ""),
    "ou": ("ou", ""),
    "eoi": ("ɵy", ""),
    "ing": ("ɪ", "ŋ"),
    "ik": ("ɪ", "k"),
    "ung": ("ʊ", "ŋ"),
    "uk": ("ʊ", "k"),
}
_JYUTPING_CODAS = {"m": "m", "n": "n", "ng": "ŋ", "p": "p", "t": "t", "k": "k"}
_JYUTPING_SYLLABIC = {
    "m": ("", "m̩"),
    "ng": ("", "ŋ̍"),
    "hm": ("h", "m̩"),
    "hng": ("h", "ŋ̍"),
}
_CANTONESE_TONES = {"1": "˥", "2": "˧˥", "3": "˧", "4": "˨˩", "5": "˩˧", "6": "˨"}


def _jyutping_phones(syllable: str) -> List[str]:
    """A Jyutping syllable ("gwong2") as IPA tokens, the tone letters on the nucleus."""
    tone = _CANTONESE_TONES.get(syllable[-1:], "")
    base = syllable.rstrip("123456")
    if base in _JYUTPING_SYLLABIC:
        onset, nucleus = _JYUTPING_SYLLABIC[base]
        return ([onset] if onset else []) + [nucleus + tone]
    match = _JYUTPING_RE.fullmatch(syllable)
    if match is None:
        return []
    onset, vowel, coda, _ = match.groups()
    if vowel + coda in _JYUTPING_RIMES:
        nucleus, coda = _JYUTPING_RIMES[vowel + coda]
    elif coda in ("i", "u"):
        nucleus, coda = _JYUTPING_NUCLEI[vowel] + coda, ""
    else:
        nucleus, coda = _JYUTPING_NUCLEI[vowel], _JYUTPING_CODAS.get(coda, "")
    tokens = [_JYUTPING_ONSETS.get(onset, ""), nucleus + tone, coda]
    return [token for token in tokens if token]


@register("jyutping")
class CantoneseG2P(_ChineseG2P):
    """
    Cantonese: ToJyutping for the readings, the word list of pycantonese for the words.

    ToJyutping reads a run of characters with its phrase table and gives one Jyutping
    syllable per character, but it does not say where the words are. They are found by
    maximum matching against the rime-cantonese word list that pycantonese ships, which
    knows the words of written Chinese and of colloquial Cantonese alike: the longest
    word from the end backwards and from the start forwards, and of the two results the
    one with fewer words. The statistical segmenter of pycantonese is trained on
    conversations and glues the words of a written sentence together ("的國民",
    "消遣每七").
    """

    MAX_WORD = 7

    numbers = _ChineseNumbers(
        big=("", "萬", "億", "兆"),
        point="點",
        minus="負",
        pair="兩",
        pair_units=False,
        counters="個位次天種名隻條張件歲人倍年家週秒分點塊本支輛架艘座所間場項類國口頭匹顆"
        "套把台部份對雙道門片篇首幅棟枚層噸米克升",
    )

    def __init__(self, language: Language):
        super().__init__(language)
        self._lexicon: Optional[frozenset] = None
        self._jyutping: Optional[Callable] = None

    def _load(self) -> None:
        import ToJyutping
        from pycantonese.data.rime_cantonese import CHARS_TO_JYUTPING

        self._lexicon = frozenset(
            word for word in CHARS_TO_JYUTPING if 1 < len(word) <= self.MAX_WORD
        )
        self._jyutping = ToJyutping.get_jyutping_list

    def _segment(self, run: str) -> List[str]:
        if self._lexicon is None:
            self._load()
        backward: List[str] = []
        end = len(run)
        while end:
            for size in range(min(self.MAX_WORD, end), 0, -1):
                if size == 1 or run[end - size : end] in self._lexicon:
                    backward.append(run[end - size : end])
                    end -= size
                    break
        backward.reverse()
        forward: List[str] = []
        start = 0
        while start < len(run):
            for size in range(min(self.MAX_WORD, len(run) - start), 0, -1):
                if size == 1 or run[start : start + size] in self._lexicon:
                    forward.append(run[start : start + size])
                    start += size
                    break

        def cost(words: List[str]) -> Tuple[int, int]:
            return len(words), sum(len(word) == 1 for word in words)

        return forward if cost(forward) < cost(backward) else backward

    def _read(self, words: List[str], readings: List[str]) -> List[List[str]]:
        if self._jyutping is None:
            self._load()
        text = "".join(readings)
        pairs = self._jyutping(text)
        if len(pairs) != len(text):
            pairs = [pair for char in text for pair in self._jyutping(char)[:1]]
        out: List[List[str]] = []
        pos = 0
        for reading in readings:
            phones: List[str] = []
            for _, jyutping in pairs[pos : pos + len(reading)]:
                for syllable in (jyutping or "").split():
                    phones.extend(_jyutping_phones(syllable))
            out.append(phones)
            pos += len(reading)
        return out


# ---------------------------------------------------------------------------
# Japanese
# ---------------------------------------------------------------------------


def _kana_table() -> Dict[str, Tuple[str, ...]]:
    """Katakana morae -> IPA tokens."""
    vowels = "aiɯeo"
    table: Dict[str, Tuple[str, ...]] = {}
    rows = _pairs(
        "k=カキクケコ ɡ=ガギグゲゴ s=サシスセソ z=ザジズゼゾ t=タチツテト d=ダヂヅデド "
        "n=ナニヌネノ h=ハヒフヘホ b=バビブベボ p=パピプペポ m=マミムメモ ɾ=ラリルレロ"
    )
    for consonant, kana in rows.items():
        for char, vowel in zip(kana, vowels):
            table[char] = (consonant, vowel)
    table.update((char, (vowel,)) for char, vowel in zip("アイウエオ", vowels))
    # the consonants that are another sound before i and u, and the rest of the table
    table.update(
        _table(
            "シ=ɕ,i ジ=dʑ,i チ=tɕ,i ヂ=dʑ,i ツ=ts,ɯ ヅ=z,ɯ ニ=ɲ,i ヒ=ç,i フ=ɸ,ɯ "
            "ヤ=j,a ユ=j,ɯ ヨ=j,o ワ=w,a ヰ=i ヱ=e ヲ=o ン=ɴ ヴ=b,ɯ"
        )
    )
    # a kana of the i row with a small ya, yu, yo or e
    palatal = _pairs(
        "キ=kʲ ギ=ɡʲ シ=ɕ ジ=dʑ チ=tɕ ヂ=dʑ ニ=ɲ ヒ=ç ビ=bʲ ピ=pʲ ミ=mʲ リ=ɾʲ "
        "テ=tʲ デ=dʲ フ=ɸʲ ヴ=bʲ"
    )
    for char, consonant in palatal.items():
        for small, vowel in zip("ャュョェ", "aɯoe"):
            table[char + small] = (consonant, vowel)
    # the sounds of loanwords: a kana with a small vowel
    loans = _table(
        "フ=ɸ ヴ=b ツ=ts ウ=w ク=k,w グ=ɡ,w ス=s ズ=z テ=t デ=d ト=t ド=d イ=j"
    )
    for char, consonants in loans.items():
        for small, vowel in zip("ァィゥェォ", vowels):
            table.setdefault(char + small, consonants + (vowel,))
    table["クヮ"] = ("k", "w", "a")
    table["グヮ"] = ("ɡ", "w", "a")
    # a small kana on its own
    table.update((small, (vowel,)) for small, vowel in zip("ァィゥェォ", vowels))
    table.update((small, ("j", vowel)) for small, vowel in zip("ャュョ", "aɯo"))
    table["ヮ"] = ("w", "a")
    return table


_KANA = _kana_table()
_JA_VOWELS = frozenset("aiɯeo")
_DEVOICED = "\u0325"
# what the front end makes of a number: numerals, or the digits one at a time
_JA_NUMERAL_RE = re.compile(r"[〇一二三四五六七八九十百千万億兆\d.,]+")
_JA_LATIN_RE = regex.compile(r"[\p{Latin}]+")
_PUNCT_RE = regex.compile(r"\p{P}+")
# what the Open JTalk front end writes a character of the text as
_JA_WIDTH = {0x2212: "-", 0x2019: "'", 0x201D: '"', 0xFFE5: "¥"}
_JA_WIDTH.update({code: chr(code - 0xFEE0) for code in range(0xFF01, 0xFF5F)})


def _kana_phones(pron: str, geminate: bool) -> Tuple[List[str], bool]:
    """
    The pronunciation Open JTalk gives a word, in katakana, as IPA tokens.

    `ー` makes the vowel before it long, `’` marks the mora before it as devoiced
    (`i̥`, `ɯ̥`) and `ッ` doubles the consonant after it. The consonant can be the first
    one of the next word (行っ + た), so a `ッ` that is still open comes in and goes out
    as `geminate`; before a vowel or a pause it is a glottal stop.
    """
    phones: List[str] = []
    i = 0
    while i < len(pron):
        char = pron[i]
        mora = _KANA.get(pron[i : i + 2])
        if mora is not None:
            i += 2
        else:
            mora = _KANA.get(char)
            i += 1
        if mora is not None:
            if geminate:
                if mora[0][0] in _JA_VOWELS or mora[0] == "ɴ":
                    phones.append("ʔ")
                else:
                    mora = (mora[0] + "ː",) + mora[1:]
                geminate = False
            phones.extend(mora)
        elif char == "ッ":
            geminate = True
        elif char == "ー":
            if phones and phones[-1][0] in _JA_VOWELS and not phones[-1].endswith("ː"):
                phones[-1] += "ː"
        elif char == "’":
            if phones and phones[-1][0] in _JA_VOWELS and _DEVOICED not in phones[-1]:
                phones[-1] = phones[-1][0] + _DEVOICED + phones[-1][1:]
    return phones, geminate


@register("openjtalk")
class JapaneseG2P(_ClauseG2P):
    """
    Japanese: the words and the readings of the Open JTalk front end (pyopenjtalk).

    Open JTalk reads a clause as a whole - it knows that は is "wa" after a noun and
    that 3本 is "sanbon" - and returns its words with their pronunciation in katakana.
    It also rewrites what it reads: digits come back as numerals, half-width letters as
    full-width ones. The words are therefore matched back onto the text of the clause,
    and a stretch the front end rewrote (a number, most of the time) is one word that
    takes the readings of everything the front end made of it.

    A word in Latin letters keeps the Japanese reading when the dictionary has one
    (Google, Wi-Fi) and when it is an acronym the front end spells out (NHK); any other
    is read by the English voice of espeak-ng and counted as foreign. The pitch accent
    is left out.
    """

    # how far behind the rewritten stretch the next word of the front end is looked for
    WINDOW = 40

    def __init__(self, language: Language):
        super().__init__(language)
        self._frontend: Optional[Callable[[str], List[dict]]] = None

    def _nodes(self, text: str) -> List[Tuple[str, str, bool]]:
        """Words of the front end: the string, the pronunciation, whether it was spelled."""
        if self._frontend is None:
            import pyopenjtalk

            self._frontend = pyopenjtalk.run_frontend
        nodes = []
        for node in self._frontend(text):
            string = node["string"].translate(_JA_WIDTH)
            # an unknown word in Latin letters is spelled out letter by letter
            spelled = node["pos"] in ("フィラー", "記号")
            nodes.append((string, node["pron"], spelled))
        return nodes

    def _resume(
        self, text: str, start: int, nodes: List[Tuple[str, str, bool]], first: int
    ) -> Tuple[int, int]:
        """
        The first word from `nodes[first]` on that stands in the text as it is, at
        `start` or a little behind it, and its place; the ends if there is none.
        """
        while start < len(text) and text[start].isspace():
            start += 1
        # a numeral is what a number was rewritten to, never the word after it
        anchors = [
            k
            for k in range(first, len(nodes))
            if nodes[k][0] and not _JA_NUMERAL_RE.fullmatch(nodes[k][0])
        ]
        for k in anchors:
            if text.startswith(nodes[k][0], start):
                return k, start
        for k in anchors:
            found = text.find(nodes[k][0], start, start + self.WINDOW)
            if found >= 0:
                return k, found
        return len(nodes), len(text)

    def _clause(self, text: str) -> Reading:
        nodes = self._nodes(text)
        words: List[str] = []
        phones: List[List[str]] = []
        foreign = 0
        geminate = False

        def close() -> None:
            # a っ nothing follows
            nonlocal geminate
            if geminate and phones and phones[-1]:
                phones[-1].append("ʔ")
            geminate = False

        def read(prons: Sequence[str]) -> List[str]:
            nonlocal geminate
            out: List[str] = []
            for pron in prons:
                tokens, geminate = _kana_phones(pron, geminate)
                out.extend(tokens)
            return out

        def emit(surface: str, prons: Sequence[str], spelled: bool) -> None:
            nonlocal foreign
            pieces = surface.split()
            if not pieces:
                # nothing of the text is left for these readings: the word before
                if phones:
                    phones[-1].extend(read(prons))
                return
            if len(pieces) > 1:
                # a rewritten stretch over several pieces of text: share the readings
                share = max(1, len(prons) // len(pieces))
                for k, piece in enumerate(pieces):
                    last = k + 1 == len(pieces)
                    part = (
                        prons[k * share :]
                        if last
                        else prons[k * share : (k + 1) * share]
                    )
                    emit(piece, part, spelled)
                return
            if (
                spelled
                and _JA_LATIN_RE.fullmatch(surface)
                and not (surface.isupper() and len(surface) <= 6)
            ):
                close()
                words.append(surface)
                phones.append(_english(surface))
                foreign += 1
                return
            if (
                prons
                and prons[0][:1] == "ー"
                and phones
                and phones[-1]
                and not geminate
            ):
                # the long vowel of the word before, written as a word (行こ + う)
                vowel = phones[-1][-1]
                if vowel[0] in _JA_VOWELS and not vowel.endswith("ː"):
                    phones[-1][-1] = vowel + "ː"
                prons = [prons[0][1:], *prons[1:]]
                before = pos - len(words[-1])
                if not any(prons) and text.startswith(words[-1] + surface, before):
                    words[-1] += surface
                    return
            tokens = read(prons)
            if tokens or not _PUNCT_RE.fullmatch(surface):
                words.append(surface)
                phones.append(tokens)

        def rewritten(surface: str, group: List[Tuple[str, str, bool]]) -> None:
            surface = surface.rstrip()
            # "1日2回": a number at the end of the stretch takes the numerals at the end
            numbers = list(_NUMBER_RE.finditer(surface))
            if len(numbers) > 1 and numbers[-1].end() == len(surface):
                k = len(group)
                while k > 1 and _JA_NUMERAL_RE.fullmatch(group[k - 1][0]):
                    k -= 1
                if k < len(group):
                    rewritten(surface[: numbers[-1].start()], group[:k])
                    surface, group = surface[numbers[-1].start() :], group[k:]
            emit(surface, [node[1] for node in group], False)

        pos = 0
        i = 0
        while i < len(nodes):
            while pos < len(text) and text[pos].isspace():
                pos += 1
            string, pron, spelled = nodes[i]
            number = _NUMBER_RE.match(text, pos)
            if number is None and string and text.startswith(string, pos):
                # a Latin word the front end cut into letters is one word
                run = _JA_LATIN_RE.match(text, pos)
                j = i + 1
                end = pos + len(string)
                if run is not None and run.end() > end and spelled:
                    while (
                        j < len(nodes)
                        and nodes[j][0]
                        and end < run.end()
                        and text.startswith(nodes[j][0], end)
                    ):
                        end += len(nodes[j][0])
                        j += 1
                emit(text[pos:end], [node[1] for node in nodes[i:j]], spelled)
                pos, i = end, j
                continue
            # a number, or something else the front end rewrote: one word up to the
            # next word it left alone
            start = number.end() if number is not None else min(pos + 1, len(text))
            j, end = self._resume(text, start, nodes, i + 1)
            rewritten(text[pos:end], nodes[i:j])
            pos, i = end, j
        # text the front end made nothing of
        for piece in text[pos:].split():
            emit(piece, [], False)
        close()
        return words, phones, foreign


# ---------------------------------------------------------------------------
# Thai
# ---------------------------------------------------------------------------

_THAI = "\u0e01-\u0e3a\u0e40-\u0e4e"
_THAI_WORD_RE = re.compile(f"[{_THAI}]+")
# mid, low, falling, high, rising; the model at times writes the rising tone short
_THAI_TONES = {"˧": "˧", "˨˩": "˨˩", "˥˩": "˥˩", "˦˥": "˦˥", "˩˩˦": "˩˩˦", "˩˦": "˩˩˦"}
_THAI_TONE_LETTERS = frozenset("˥˦˧˨˩")
_THAI_CONSONANTS = frozenset("p pʰ b t tʰ d k kʰ ʔ tɕ tɕʰ f s h m n ŋ l r j w".split())
_THAI_VOWELS = frozenset("a aː i iː ɯ ɯː u uː e eː ɛ ɛː o oː ɔ ɔː ɤ ɤː".split())
_THAI_MARKS = {0x361: None, 0x31A: None}  # the tie bar and the unreleased stop
_NONSYLLABIC = "\u032f"
_THAI_DIGITS = "ศูนย์ หนึ่ง สอง สาม สี่ ห้า หก เจ็ด แปด เก้า".split()

Syllables = List[List[str]]


def _thai_syllables(ipa: str) -> Optional[Syllables]:
    """
    The output of thaig2p ("kʰ ɔː ŋ ˩˩˦ . w a t̚ ˦˥") as the tokens of its syllables: the
    tone letters of a syllable move onto its vowel, and the second half of a diphthong
    (`u a̯`) joins the first.

    The model is a small sequence-to-sequence network and slips: a syllable without a
    vowel or a tone, a phoneme Thai does not have. None is returned for such an answer.
    """
    out: Syllables = []
    for syllable in ipa.split("."):
        tokens: List[str] = []
        tone = ""
        nucleus = -1
        for token in syllable.split():
            if all(char in _THAI_TONE_LETTERS for char in token):
                if tone or token not in _THAI_TONES:
                    return None
                tone = _THAI_TONES[token]
                continue
            token = token.translate(_THAI_MARKS)
            if (
                token == "a" + _NONSYLLABIC
                and 0 <= nucleus == len(tokens) - 1
                and tokens[-1][:1] in ("i", "ɯ", "u")
            ):
                tokens[-1] = tokens[-1][0] + "a"
            elif token in _THAI_VOWELS and nucleus < 0 and not tone:
                nucleus = len(tokens)
                tokens.append(token)
            elif token in _THAI_CONSONANTS and not tone:
                tokens.append(token)
            else:
                return None
        if not tokens and not tone:
            continue  # the dot the model closes a word with
        if nucleus < 0 or not tone:
            return None
        tokens[nucleus] += tone
        out.append(tokens)
    return out or None


def _circles(syllables: Syllables) -> bool:
    """The same syllable three times over: a model going round in a circle."""
    return any(
        syllables[k] == syllables[k + 1] == syllables[k + 2]
        for k in range(len(syllables) - 2)
    )


def _thai_phones(ipa: str) -> List[str]:
    """`_thai_syllables` in one list; empty for an answer that is not Thai."""
    return [token for syllable in _thai_syllables(ipa) or [] for token in syllable]


# thaig2p v2 of PyThaiNLP, a transformer on Hugging Face, pinned to the revision checked
THAI_G2P_V2 = "pythainlp/thaig2p-v2.0"
THAI_G2P_V2_REVISION = "208e1806a07c7294d109cf9f1206f276285c6808"
_THAI_V2_ASPIRATED = {"kh": "kʰ", "th": "tʰ", "ph": "pʰ", "tɕh": "tɕʰ"}
_THAI_V2_LIQUID_RE = re.compile("([lr])(ɯː?)")
_THAI_V2_DIPHTHONG_RE = re.compile(f"([iuɯ])(a{_NONSYLLABIC})")


def thai_v2_ipa(ipa: str) -> str:
    """
    The output of thaig2p v2 ("t͡ɕh ia̯ ŋ ˧ . h aj ˥˩") written as thaig2p writes it, the
    input of `_thai_syllables` ("t͡ɕʰ i a̯ ŋ ˧ . h a j ˥˩"): aspiration as "ʰ", a
    diphthong in its two halves, a final glide or glottal stop and the vowel of ฤ and
    ฦ ("rɯ") as phonemes of their own.
    """
    out: List[str] = []
    for token in ipa.split():
        token = _THAI_V2_ASPIRATED.get(token.replace("͡", ""), token)
        if token == "." or all(char in _THAI_TONE_LETTERS for char in token):
            out.append(token)
            continue
        liquid = _THAI_V2_LIQUID_RE.fullmatch(token)
        if liquid is not None:
            out.extend(liquid.groups())
            continue
        glide = ""
        if len(token) > 1 and token[-1] in "jwʔ":
            token, glide = token[:-1], token[-1]
        diphthong = _THAI_V2_DIPHTHONG_RE.fullmatch(token)
        out.extend(diphthong.groups() if diphthong is not None else [token])
        if glide:
            out.append(glide)
    return " ".join(out)


@register("pythainlp")
class ThaiG2P(_ClauseG2P):
    """
    Thai: the newmm word tokenizer and the thaig2p v2 model of PyThaiNLP, word by word,
    with the first thaig2p model where v2 fails.

    Both models read a word well and a sentence not at all, so every word goes through
    them on its own, and the answer is kept per word. v2 (`THAI_G2P_V2`, a transformer)
    reads the words of a clause in one batch, about 40 ms a word on the CPU.

    v2 can garble a compound. A word longer than `SHORT` letters that is a compound of
    the dictionary is also read as its dictionary words, and that reading is taken when
    it has as many syllables as the whole; with another count the whole is kept. A v2
    answer that is not Thai (`_thai_syllables`) or that repeats a syllable three times
    over is read by the first thaig2p, a small sequence-to-sequence model trained on
    dictionary words.

    That model garbles a compound and keeps its number of syllables (ย้อนกลับ
    "j ɔː n . k a k", อยู่แล้ว "j uː . h uː", ส่วนหนึ่ง "... n ua n"). The longer the word,
    the more often it drops its end or falls into repeating a syllable (PyThaiNLP then
    cuts the answer off in the middle of one), and newmm returns the longest words its
    dictionary has - compounds. So a word is read a second way when the model fails on
    it, and when it is longer than `SHORT` letters: as the dictionary words it is made
    of or, failing that, syllable by syllable. The second reading is taken when the
    first is broken, or has fewer syllables: a compound read as a whole can have more
    syllables than its parts (a linking vowel: เทศกาล), never fewer.
    """

    SHORT = 6
    BATCH = 64  # words of one call of v2

    def __init__(self, language: Language):
        super().__init__(language)
        self._runs = _run_re(_THAI)
        self._tokenize: Optional[Callable[[str], List[str]]] = None
        self._parts: Optional[Callable[[str], List[str]]] = None
        self._dictionary_parts: Optional[Callable[[str], List[str]]] = None
        self._g2p: Optional[Callable[[str], str]] = None
        self._v2: Optional[Callable[[List[str]], List[str]]] = None

    # the reading of a word, and that of the first model: the same for every instance,
    # so that the words read ahead for a dataset (`prefetch_texts`) serve them all
    _cache: ClassVar[Dict[str, Syllables]] = {}
    _whole: ClassVar[Dict[str, Syllables]] = {}  # v2 on the word as it is
    _first: ClassVar[Dict[str, Syllables]] = {}

    def _load_v2(self) -> None:
        from transformers import pipeline

        with warnings.catch_warnings():
            # Its Marian tokenizer asks for sacremoses, whose punctuation normalizer
            # has nothing to do here: the model is only given words of Thai letters.
            warnings.filterwarnings("ignore", "Recommended: pip install sacremoses")
            pipe = pipeline(
                "text2text-generation",
                model=THAI_G2P_V2,
                revision=THAI_G2P_V2_REVISION,
                device="cpu",
            )

        def v2(words: List[str]) -> List[str]:
            import torch

            with torch.no_grad():
                out = pipe(words, batch_size=self.BATCH, max_new_tokens=128)
            return [answer["generated_text"] for answer in out]

        self._v2 = v2

    def _read_v2(self, words: Sequence[str]) -> None:
        """The answers of v2 for `words` that it has not read, in batches."""
        assert self._v2 is not None
        todo = sorted({w for w in words if w not in self._whole})
        for start in range(0, len(todo), self.BATCH):
            batch = todo[start : start + self.BATCH]
            for word, ipa in zip(batch, self._v2(batch)):
                read = _thai_syllables(thai_v2_ipa(ipa)) or []
                _remember(self._whole, word, [] if _circles(read) else read)

    def prefetch(self, words: Iterable[str]) -> None:
        """Read the words that are not read yet, v2 in batches."""
        todo = sorted(
            {w for w in words if w not in self._cache and _THAI_WORD_RE.fullmatch(w)}
        )
        if not todo:
            return
        if self._g2p is None:
            self._load()
        assert self._dictionary_parts is not None
        parts = {w: self._dictionary_parts(w) for w in todo if len(w) > self.SHORT}
        self._read_v2(todo + [part for found in parts.values() for part in found])
        for word in todo:
            read = self._whole.get(word, [])
            pieces = [self._whole.get(part, []) for part in parts.get(word, [])]
            if pieces and all(pieces):
                joined = [syllable for piece in pieces for syllable in piece]
                # v2 garbles a compound and keeps its syllables (ออกคำสั่ง "ʔɔːk sam
                # ŋaŋ"), where its dictionary words read alone are right. A count
                # that differs is mostly the parts that are wrong: read alone, a
                # word gets the linking vowel it has in a compound (ภาพ "pʰaːp pʰa")
                if not read or len(read) == len(joined):
                    read = joined
            _remember(self._cache, word, read or self._first_syllables(word))

    def prefetch_texts(
        self, texts: Iterable[str], log: Optional[Callable[[str], None]] = None
    ) -> None:
        """Read the Thai words of many texts with v2 before they are phonemized: a
        dataset in large batches rather than a clause at a time."""
        if self._g2p is None:
            self._load()
        assert self._tokenize is not None
        words = set()
        for text in texts:
            for match in self._runs.finditer(normalize_text(text, self.language.code)):
                if match.lastgroup == "native":
                    words.update(w.rstrip("ๆฯ") for w in self._tokenize(match.group()))
        todo = sorted(w for w in words if w not in self._cache)
        step = self.BATCH * 50
        for start in range(0, len(todo), step):
            self.prefetch(todo[start : start + step])
            if log is not None:
                log(
                    f"  thaig2p v2: {min(start + step, len(todo)):,}/{len(todo):,} words"
                )

    def _load(self) -> None:
        import torch
        from pythainlp.corpus.common import thai_words
        from pythainlp.tokenize import syllable_tokenize, word_tokenize
        from pythainlp.util import Trie

        # the module picks its device when it is imported and loads the model there;
        # a forked worker must not touch the GPU of its parent
        available = torch.cuda.is_available
        torch.cuda.is_available = lambda: False
        try:
            from pythainlp.transliterate import thaig2p
        finally:
            torch.cuda.is_available = available
        if thaig2p.device.type != "cpu":
            thaig2p.device = torch.device("cpu")
            thaig2p._THAI_G2P._network.to(thaig2p.device)

        def g2p(word: str) -> str:
            threads = torch.get_num_threads()
            if threads != 1:
                torch.set_num_threads(1)
            try:
                with torch.no_grad():
                    return thaig2p.transliterate(word)
            finally:
                if threads != 1:
                    torch.set_num_threads(threads)

        self._g2p = g2p
        # newmm takes the path with the fewest words and, between two as short, the
        # first one: แล้วจะ ("and then will") comes out as the rare แล้ + วจะ
        words = frozenset(thai_words()) - {"แล้", "วจะ"}
        trie = Trie(words)
        self._tokenize = lambda text: word_tokenize(
            text, engine="newmm", custom_dict=trie, keep_whitespace=False
        )

        def dictionary_parts(word: str) -> List[str]:
            """The dictionary words a dictionary word is made of; [] if none."""
            if word in words:
                trie.remove(word)
                try:
                    pieces = self._tokenize(word)
                finally:
                    trie.add(word)
                if len(pieces) > 1 and all(piece in words for piece in pieces):
                    return pieces
            return []

        def parts(word: str) -> List[str]:
            """The dictionary words `word` is made of, or its syllables; [] if neither."""
            pieces = dictionary_parts(word)
            if pieces:
                return pieces
            pieces = syllable_tokenize(word, engine="dict", keep_whitespace=False)
            return pieces if len(pieces) > 1 and "".join(pieces) == word else []

        self._parts = parts
        self._dictionary_parts = dictionary_parts
        self._load_v2()

    def _syllables(self, word: str) -> Syllables:
        """Syllables of a word in Thai letters; none if neither model can read it."""
        hit = self._cache.get(word)
        if hit is None:
            self.prefetch([word])
            hit = self._cache.get(word, [])
        return hit

    def _first_syllables(self, word: str) -> Syllables:
        """The reading of the first thaig2p model, whole or by its parts."""
        hit = self._first.get(word)
        if hit is not None:
            return hit
        assert self._g2p is not None and self._parts is not None
        whole = _thai_syllables(self._g2p(word)) or []
        if _circles(whole):
            whole = []
        if not whole or len(word) > self.SHORT:
            pieces = [self._first_syllables(part) for part in self._parts(word)]
            if pieces and all(pieces) and sum(map(len, pieces)) > len(whole):
                whole = [syllable for piece in pieces for syllable in piece]
        return _remember(self._first, word, whole)

    def _word(self, word: str) -> List[str]:
        """Phonemes of a word of a Thai run."""
        if len(word) > 1 and word[-1] == "ๆ":
            # the repetition mark: the word, said twice
            return self._word(word[:-1]) * 2
        if len(word) > 1 and word[-1] == "ฯ":
            # an abbreviation is read as far as it is written: สหรัฐฯ
            word = word[:-1]
        if not _THAI_WORD_RE.fullmatch(word) or set(word) & set("ฯๆ"):
            return []
        return [token for syllable in self._syllables(word) for token in syllable]

    def _number(self, token: str) -> List[str]:
        from pythainlp.util import num_to_thaiword

        percent = token.endswith("%")
        negative = token.startswith("-")
        whole, _, fraction = token.strip("-%").replace(",", "").partition(".")
        spelled = len(whole) > 15 or (len(whole) > 1 and whole[0] == "0")
        text = (
            "".join(_THAI_DIGITS[int(d)] for d in whole)
            if spelled
            else num_to_thaiword(int(whole))
        )
        if fraction:
            text += "จุด" + "".join(_THAI_DIGITS[int(d)] for d in fraction)
        if percent:
            text += "เปอร์เซ็นต์"
        if negative:
            text = "ลบ" + text
        return [phone for word in self._tokenize(text) for phone in self._word(word)]

    def _clause(self, text: str) -> Reading:
        if self._g2p is None:
            self._load()
        assert self._tokenize is not None
        words: List[str] = []
        phones: List[List[str]] = []
        foreign = 0
        runs = [(m.lastgroup, m.group()) for m in self._runs.finditer(text)]
        tokens = {
            i: self._tokenize(run)
            for i, (kind, run) in enumerate(runs)
            if kind == "native"
        }
        # the words of the clause in one batch of v2 (ๆ and ฯ come off as `_word` does)
        self.prefetch(w.rstrip("ๆฯ") for found in tokens.values() for w in found)
        for i, (kind, run) in enumerate(runs):
            if kind == "native":
                for k, word in enumerate(tokens[i]):
                    if word == "ๆ" and words and phones[-1]:
                        # the repetition mark on its own: the word before it again
                        if k and _THAI_WORD_RE.fullmatch(words[-1]):
                            words[-1] += word
                            phones[-1] = phones[-1] * 2
                        else:
                            words.append(word)
                            phones.append(list(phones[-1]))
                        continue
                    words.append(word)
                    phones.append(self._word(word))
            elif kind == "number":
                words.append(run)
                phones.append(self._number(run))
            elif kind != "skip":
                words.append(run)
                phones.append(_english(run) if kind == "foreign" else [])
                foreign += kind == "foreign"
        return words, phones, foreign


# ---------------------------------------------------------------------------
# Hebrew
# ---------------------------------------------------------------------------

_HE_LETTERS = "\u05d0-\u05ea"
_HE_POINTS_RE = re.compile("[\u0591-\u05bd\u05bf-\u05c7]")
_HE_PART_RE = re.compile(f"[{_HE_LETTERS}'\"\u05f3\u05f4]+")
_HE_PHONE_RE = re.compile(r"dʒ|tʃ|ts|ˈ?[aeiou]|[bdfhjklmnpstvwzɡʁʃʒʔχ]|(.)")
_LETTERS_RE = regex.compile(r"[\p{L}\p{M}']+")


def _hebrew_phones(ipa: str) -> Optional[List[str]]:
    """The IPA string renikud gives a word as tokens; None when it is not all IPA."""
    out = []
    for match in _HE_PHONE_RE.finditer(ipa):
        if match.group(1) is None:
            out.append(match.group())
        elif match.group(1) != "ˈ":  # a stress mark on a vowel the model left out
            return None
    return out


@register("renikud")
class HebrewG2P(G2P):
    """
    Hebrew: the renikud model, which reads an unpointed sentence into IPA with stress.

    The model sees the sentence as a whole (the vowels of a Hebrew word depend on what
    it does in the sentence) and answers character by character, leaving what is not a
    Hebrew letter as it is, so its answer splits into the words of the text. A word in
    Latin letters goes to the English voice of espeak-ng; a number stays unread, and so
    does the word it is written into ("ב-2019").
    """

    # the model is a character transformer; a longer text is read in pieces
    MAX_CHARS = 400

    def __init__(self, language: Language):
        super().__init__(language)
        self._model = None
        self._cache: Dict[str, List[str]] = {}

    def _load(self) -> None:
        import onnxruntime
        import renikud_onnx
        from huggingface_hub import hf_hub_download

        repo, name = renikud_onnx.HF_REPO_ID, renikud_onnx.HF_MODEL_FILENAME
        try:
            path = hf_hub_download(repo, name, token=False, local_files_only=True)
        except Exception:
            path = hf_hub_download(repo, name, token=False)
        # the package opens its session with the default options, a thread per core,
        # and has no way to pass others: it is handed a session made here
        session = _onnx_session(path)
        original = onnxruntime.InferenceSession
        onnxruntime.InferenceSession = lambda *_, **__: session
        try:
            self._model = renikud_onnx.G2P(path)
        finally:
            onnxruntime.InferenceSession = original

    def _phonemize(self, tokens: List[str]) -> List[str]:
        """The model's reading of every token of a text, one string per token."""
        text = " ".join(tokens)
        hit = self._cache.get(text)
        if hit is not None:
            return hit
        if self._model is None:
            self._load()
        out = self._model.phonemize(text).split()
        if len(out) != len(tokens):
            # a token came back empty: read them one at a time
            out = [self._model.phonemize(token).strip() for token in tokens]
        return _remember(self._cache, text, out)

    def _word(self, word: str, ipa: str) -> Tuple[List[str], int]:
        """Phonemes of a word and the number of foreign words in it."""
        parts, readings = word.split("-"), ipa.split("-")
        if len(parts) != len(readings):
            return [], 0
        phones: List[str] = []
        foreign = 0
        for part, reading in zip(parts, readings):
            if _HE_PART_RE.fullmatch(part):
                tokens = _hebrew_phones(reading)
                if tokens is None:
                    return [], 0
                phones.extend(tokens)
            elif _LETTERS_RE.fullmatch(part):
                phones.extend(_english(part))
                foreign += 1
            elif part:
                return [], 0
        return phones, foreign

    def __call__(self, text: str) -> Phonemized:
        norm = normalize_text(text, self.language.code)
        words, _, punct = split_words(norm)
        # the model is trained on unpointed text and hands points back as they are
        tokens = [_HE_POINTS_RE.sub("", token) for token in norm.split()]
        tokens = [token for token in tokens if token.strip(PUNCTUATION)]
        readings: List[str] = []
        stops = [token[-1] in PUNCTUATION for token in tokens]
        for start, end in _batches(list(map(len, tokens)), stops, self.MAX_CHARS):
            readings.extend(self._phonemize(tokens[start:end]))

        phones: List[List[str]] = []
        foreign = 0
        for word, reading in zip(words, readings):
            word_phones, word_foreign = self._word(
                _HE_POINTS_RE.sub("", word), reading.strip(PUNCTUATION)
            )
            phones.append(word_phones)
            foreign += word_foreign
        phones.extend([] for _ in range(len(words) - len(phones)))
        return finish(norm, words, phones, punct, foreign)


# ---------------------------------------------------------------------------
# Arabic
# ---------------------------------------------------------------------------

# the letters CATT knows, with the diacritics a transcript may already carry
_AR_WORD_RE = re.compile("[\u0621-\u063a\u0641-\u064a\u064b-\u0652\u0670]+")
_AR_DIACRITICS_RE = re.compile("[\u064b-\u0652\u0670]")
# a short vowel and the doubling mark after it: Unicode orders the two that way, and
# espeak-ng reads the vowel only when the doubling mark comes first, as CATT writes it
_AR_VOWEL_SHADDA_RE = re.compile("([\u064b-\u0650\u0652])\u0651")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+(?:['\-][A-Za-z]+)*")
# phonemes the `ar` voice prints under its own names: the vowels next to an emphatic
# consonant (only the /a/ is another vowel there), a doubled emphatic d, and an ain
# it writes twice
_AR_PHONES = {"a.": "ɑ", "i.": "i", "u.": "u", "dˤdˤ": "dˤː", "ʕʕ": "ʕ"}
_AR_PHONE_RE = re.compile("|".join(map(re.escape, _AR_PHONES)))


@register("catt")
class ArabicG2P(EspeakG2P):
    """
    Arabic: the CATT model writes the short vowels, espeak-ng reads the result.

    Arabic is written without its short vowels, and espeak-ng reads what is written:
    consonants. CATT restores the diacritics from the sentence, and the `ar` voice
    reads a diacritized text well. The diacritized words stand in for the words of the
    transcript only on the way to espeak-ng; `words` keeps the transcript's spelling.
    A word CATT has no letters for (a digit, a Latin word, a Persian letter) goes to
    espeak-ng as it is, which reads numbers in Arabic. So does a word that comes with
    its short vowels written (`_voweled`): a text that was diacritized by hand - a
    corpus for speech synthesis, a word the writer wanted read one way - is read as
    written, where CATT would put its own guess in place of the vowels that are there.
    """

    # CATT takes 1024 characters; shorter pieces keep one call under 100 ms
    MAX_CHARS = 600

    def __init__(self, language: Language, cache_size: int = 200_000):
        super().__init__(language, cache_size)
        self._catt = None
        self._diacritized: Dict[str, List[str]] = {}

    def _load(self) -> None:
        from catt_tashkeel import CATTEncoderOnly

        class OneThread(CATTEncoderOnly):
            def _load_onnx_sessions(self, encoder_path, decoder_path):
                self.encoder_session = _onnx_session(encoder_path)
                self.decoder_session = _onnx_session(decoder_path)

        self._catt = OneThread()

    def _tashkeel(self, words: List[str]) -> List[str]:
        """`words` with their diacritics, or as they are when CATT loses one."""
        text = " ".join(words)
        hit = self._diacritized.get(text)
        if hit is not None:
            return hit
        if self._catt is None:
            self._load()
        out = self._catt.do_tashkeel(text, verbose=False).split()
        if len(out) != len(words):
            out = words
        return _remember(self._diacritized, text, out)

    @staticmethod
    def _voweled(form: str) -> bool:
        """True if a word has its diacritics: a mark for every second letter or more."""
        marks = len(_AR_DIACRITICS_RE.findall(form))
        return marks > 0 and 2 * marks >= len(form) - marks

    def _diacritize(self, forms: List[str], punct: List[Tuple[str, int]]) -> List[str]:
        """The words CATT can read, with their diacritics; the others as they are."""
        forms = list(forms)
        arabic = [
            i
            for i, form in enumerate(forms)
            if _AR_WORD_RE.fullmatch(form)
            and _AR_DIACRITICS_RE.sub("", form)
            and not self._voweled(form)
        ]
        for i, form in enumerate(forms):
            if i not in arabic and _AR_WORD_RE.fullmatch(form):
                forms[i] = _AR_VOWEL_SHADDA_RE.sub("\u0651\\1", form)
        marked = {pos - 1 for _, pos in punct}
        sizes = [len(forms[i]) for i in arabic]
        stops = [i in marked for i in arabic]
        for start, end in _batches(sizes, stops, self.MAX_CHARS):
            group = arabic[start:end]
            for i, form in zip(group, self._tashkeel([forms[i] for i in group])):
                forms[i] = form
        return forms

    def __call__(self, text: str) -> Phonemized:
        norm = normalize_text(text, self.language.code)
        words, forms, punct = split_words(norm, self._soft_dot)
        forms = self._diacritize(forms, punct)
        phones: List[List[str]] = []
        foreign = 0
        for start, end in clause_spans(len(words), punct):
            clause_phones, clause_foreign = self._clause(forms[start:end])
            phones.extend(clause_phones)
            foreign += clause_foreign
        for k, word in enumerate(words):
            if _LATIN_WORD_RE.fullmatch(word):
                # the voice reads it as British English; the other front ends, and
                # the English data, have the American reading
                phones[k] = _english(word) or phones[k]
            else:
                phones[k] = [
                    _AR_PHONE_RE.sub(lambda m: _AR_PHONES[m.group()], phone)
                    for phone in phones[k]
                ]
        return finish(norm, words, phones, punct, foreign)


# ---------------------------------------------------------------------------
# Epitran: Maltese, Mongolian, Burmese
# ---------------------------------------------------------------------------

_VOWEL_LETTERS = frozenset("aeiouyɑɐɒæəɘɛɜɞɨɪɔøœɵʉʊʌɯɤʏ")
# marks Epitran can leave on their own: length belongs to a vowel, the rest to the
# consonant before
_LOOSE_MARK_RE = re.compile("[\u02b0-\u02ff\u0300-\u036f]+")
_DIGIT_RE = re.compile(r"\d")

_MALTESE_LETTERS = frozenset("abċdefġghħijklmnopqrstuvwxżz'")
# letters Maltese does not have, in the words it borrows; and the h Epitran leaves
# at the end of a word, where it is said as ħ ("fih")
_MALTESE_LOANS = {"c": "k", "y": "j", "h": "ħ"}
# a number inside a word, and what stands around it: "90ijiet", "5G"
_NUMBER_PIECE_RE = re.compile(r"\d+(?:[.,]\d+)*%?|\D+")

# the phonemes of the `mt` voice of espeak-ng, which reads the numbers
_MALTESE_ESPEAK = _pairs(
    "a=ɐ e=ɛ i=ɪ o=ɔ u=ʊ ə=ɐ ɹ=r ɾ=r ai=ɐ,j au=ɐ,w ei=ɛ,j iu=ɪ,w ui=ʊ,j"
)


_MT_UNITS = (
    "żero wieħed tnejn tlieta erbgħa ħamsa sitta sebgħa tmienja disgħa għaxra".split()
)
_MT_TEENS = "ħdax tnax tlettax erbatax ħmistax sittax sbatax tmintax dsatax".split()
_MT_TENS = "għoxrin tletin erbgħin ħamsin sittin sebgħin tmenin disgħin".split()
_MT_HUNDREDS = (
    "mija,mitejn,tliet mija,erba' mija,ħames mija,sitt mija,seba' mija,tmien mija,"
    "disa' mija"
).split(",")
_MT_THOUSANDS = (
    "elf,elfejn,tlett elef,erbat elef,ħamest elef,sitt elef,sebat elef,tmint elef,"
    "disat elef,għaxart elef"
).split(",")


def _maltese_count(n: int) -> List[str]:
    """0 <= n < 1,000,000 in Maltese words: 1998 is "elf disa' mija tmienja u disgħin"."""
    if n < 11:
        return [_MT_UNITS[n]]
    if n < 20:
        return [_MT_TEENS[n - 11]]
    if n < 100:
        tens, unit = divmod(n, 10)
        return ([_MT_UNITS[unit], "u"] if unit else []) + [_MT_TENS[tens - 2]]
    if n < 1000:
        count, rest = divmod(n, 100)
        words = _MT_HUNDREDS[count - 1].split()
    else:
        count, rest = divmod(n, 1000)
        if count <= 10:
            words = _MT_THOUSANDS[count - 1].split()
        elif count < 20:
            words = [_MT_TEENS[count - 11], "il", "elf"]
        else:
            words = _maltese_count(count)
            if words[-1] == "mija":
                words[-1] = "mitt"
            words.append("elf")
    if rest:
        tail = _maltese_count(rest)
        # "u" joins the last part, once: elfejn u dsatax, elf disa' mija u ħamsin
        words += tail if "u" in tail else ["u"] + tail
    return words


def _maltese_number(token: str) -> List[str]:
    """A number as the Maltese words it is read with; [] for one that is not written out."""
    percent = token.endswith("%")
    negative = token.startswith("-")
    whole, _, fraction = token.strip("-%").replace(",", "").partition(".")
    if not (whole + fraction).isdecimal() or not whole:
        return []
    if len(whole) > 1 and whole[0] == "0":
        words = [_MT_UNITS[int(digit)] for digit in whole]
    elif len(whole) <= 6:
        words = _maltese_count(int(whole))
    else:
        return []
    if fraction:
        words += ["punt"] + [_MT_UNITS[int(digit)] for digit in fraction]
    if percent:
        words += ["fil", "mija"]
    return ["minus"] + words if negative else words


def _maltese_letter(char: str) -> str:
    """A letter without an accent Maltese does not write: the è of "kafè"."""
    if char in _MALTESE_LETTERS:
        return char
    return "".join(
        c for c in unicodedata.normalize("NFD", char) if not unicodedata.combining(c)
    )


# Burmese
_MY = "\u1000-\u103f\u104c-\u104f\u1050-\u109f"
_MY_ASAT, _MY_VIRAMA, _MY_DOT, _MY_VISARGA = "\u103a", "\u1039", "\u1037", "\u1038"
# a syllable starts at a consonant that neither closes the syllable before it (asat),
# nor stacks under (virama before) or over (virama after) another one, and at a word sign
_MY_BREAK_RE = re.compile(
    f"(?<!{_MY_VIRAMA})(?=[\u1000-\u1021](?!{_MY_DOT}?[{_MY_ASAT}{_MY_VIRAMA}]))"
    "|(?=[\u1023-\u1027\u1029\u102a\u104c-\u104f])"
)
# independent vowels and word signs, spelled with the letters they are read as
_MY_SPELLINGS = {
    "\u1023": "\u1021\u102d",  # ဣ -> အိ
    "\u1024": "\u1021\u102e",  # ဤ -> အီ
    "\u1025": "\u1021\u102f",  # ဥ -> အု
    "\u1026": "\u1021\u1030",  # ဦ -> အူ
    "\u1027": "\u1021\u1031",  # ဧ -> အေ
    "\u1029": "\u1021\u1031\u102c",  # ဩ -> အော
    "\u102a": "\u1021\u1031\u102c\u103a",  # ဪ -> အော်
    "\u102b": "\u102c",  # the tall aa is the aa
    "\u103f": "\u1010\u103a\u101e",  # ဿ -> တ်သ
    "\u104c": "\u1014\u103e\u102d\u102f\u1000\u103a",  # ၌ -> နှိုက်
    "\u104d": "\u101b\u103d\u1031\u1037",  # ၍ -> ရွေ့
    "\u104e\u1004\u103a\u1038": "\u101c\u100a\u103a\u1038\u1000\u1031\u102c\u1004\u103a\u1038",
    "\u104f": "\u1021\u102d",  # ၏ -> အိ
    "\u1027\u100a\u1037\u103a": "\u1021\u1032\u1037",  # ဧည့် -> အဲ့
    "\u1014\u103a\u102f": "\u1014\u102f",  # ကျွန်ုပ်: the န opens the last syllable
    "\u1000\u103a\u103b": "\u1000\u103a\u1000\u103b",  # ယောက်ျား: က် and ကျ
    "\u103d\u103e": "\u103e\u103d",  # wa + ha: the ha belongs to the consonant
    "\u101c\u103b\u103e": "\u101b\u103e",  # လျှ is ရှ
}
_MY_SPELLING_RE = re.compile("|".join(sorted(_MY_SPELLINGS, key=len, reverse=True)))
# a syllable is closed by one of a few consonants; any other one - on top of a stack, or
# in a word from Pali or English - closes it the way the final of its class does
_MY_FINALS = {}
for _final, _letters in (
    ("\u1000", "\u1000\u1001\u1002\u1003"),  # က
    ("\u1005", "\u1005\u1006\u1007\u1008"),  # စ
    ("\u1009", "\u1009\u100a"),  # ဉ
    ("\u1010", "\u100b\u100c\u100d\u100e\u1010\u1011\u1012\u1013\u101e"),  # တ
    ("\u1015", "\u1015\u1016\u1017\u1018"),  # ပ
    ("\u1014", "\u100f\u1014"),  # န
    ("\u1019", "\u1019"),  # မ
    ("\u1004", "\u1004"),  # င
):
    for _letter in _letters:
        _MY_FINALS[_letter] = _final
_MY_STACK_RE = re.compile(f"([\u1000-\u1021]){_MY_ASAT}?{_MY_VIRAMA}")
# ... but not ည် and ယ်, which are vowels, nor ရ် လ် ဟ် and a second final in a row (the
# s of ဘတ်စ် "bus"), which are silent
_MY_FINAL_RE = re.compile(f"([\u1000-\u1021])({_MY_DOT}?{_MY_ASAT})")
_MY_OWN_FINALS = "\u100a\u101a"
_MY_SILENT_FINALS = "\u101b\u101c\u101f\u1020"
_MY_SECOND_FINAL_RE = re.compile(f"(?<={_MY_ASAT})[\u1000-\u1021]{_MY_DOT}?{_MY_ASAT}")
_MY_STOP_RE = re.compile(f"[\u1000\u1005\u1010\u1015]{_MY_ASAT}")
_MY_VELAR = "\u1000" + _MY_ASAT  # က်
# the rimes of က် that the table of Epitran has under another spelling
_MY_VELAR_RIMES = (
    ("\u1031\u102c" + _MY_VELAR, "\u1031\u102c" + _MY_ASAT),  # ောက် aʊʔ
    ("\u102d\u102f" + _MY_VELAR, "\u102d\u102f" + _MY_ASAT),  # ိုက် aɪʔ
    ("\u102f" + _MY_VELAR, "\u102f\u1010" + _MY_ASAT),  # ုက် oʊʔ
)
# rimes the table does not have, spelled as the rime it has for the same sound; the
# table would read the vowel sign and the final one after the other
_MY_RIMES = [
    (re.compile(pattern), spelling)
    for pattern, spelling in (
        (f"[{_MY_DOT}{_MY_VISARGA}]", ""),  # the tone is read off the spelling here
        ("\u1031\u102c\u103a", "\u1031\u102c"),  # ော် ɔ
        ("\u102d\u102f\u101a\u103a", "\u102d\u102f"),  # ိုယ် o
        ("(?<!\u1031)\u102c(?=[\u1000-\u1021]\u103a)", ""),  # ာတ် aʔ, ာန် aɴ, ာယ် ɛ
        ("\u1031[\u1010\u1015]\u103a", "\u1005\u103a"),  # ေတ် ɪʔ
        ("\u102d\u1004\u103a", "\u102d\u1014\u103a"),  # ိင် eɪɴ
        ("\u102d\u1005\u103a", "\u102d\u1010\u103a"),  # ိစ် eɪʔ
        ("(?<!\u102d)\u102f\u1004\u103a", "\u102f\u1014\u103a"),  # ုင် oʊɴ
        ("(?<!\u102d)\u102f\u1005\u103a", "\u102f\u1010\u103a"),  # ုစ် oʊʔ
    )
]
_MY_DIPHTHONGS = {
    ("e", "ɪ"): "ei",
    ("o", "ʊ"): "ou",
    ("a", "ɪ"): "ai",
    ("a", "ʊ"): "au",
}
_MY_LOW, _MY_HIGH, _MY_CREAKY, _MY_CHECKED = "˩", "˥", "˥˧ˀ", "˥˧"


def _burmese_syllables(cluster: str) -> List[str]:
    """
    The syllables of a cluster of Burmese letters, spelled the plain way: a stacked
    consonant is the final of one syllable and the first letter of the next.
    """
    cluster = _MY_SPELLING_RE.sub(lambda m: _MY_SPELLINGS[m.group()], cluster)
    cluster = _MY_STACK_RE.sub(lambda m: m.group(1) + _MY_ASAT, cluster)
    cluster = _MY_SECOND_FINAL_RE.sub("", cluster)

    def final(match: "re.Match[str]") -> str:
        letter, marks = match.groups()
        if letter in _MY_OWN_FINALS:
            return match.group()
        if letter in _MY_SILENT_FINALS:
            return ""
        return _MY_FINALS.get(letter, letter) + marks

    cluster = _MY_FINAL_RE.sub(final, cluster)
    return [syllable for syllable in _MY_BREAK_RE.split(cluster) if syllable]


def _burmese_tone(syllable: str) -> str:
    """
    The tone the spelling of a syllable gives it; the empty string for a syllable that
    has only its inherent vowel.

    A final stop checks the syllable; the dot below makes it creaky and the visarga
    high; a syllable closed by a nasal, and one with a long vowel sign, is low; ဲ and
    ော are high as they are, the short ိ and ု creaky.
    """
    if _MY_STOP_RE.search(syllable):
        return _MY_CHECKED
    if _MY_DOT in syllable:
        return _MY_CREAKY
    if _MY_VISARGA in syllable:
        return _MY_HIGH
    if _MY_ASAT in syllable or "\u1036" in syllable:
        return _MY_LOW
    if "\u1032" in syllable or "\u1031\u102c" in syllable:
        return _MY_HIGH
    if regex.search("[\u102c\u102e\u1030\u1031]|\u102d\u102f", syllable):
        return _MY_LOW
    if "\u102d" in syllable or "\u102f" in syllable:
        return _MY_CREAKY
    return ""


@register("epitran")
class EpitranG2P(_ClauseG2P):
    """
    Maltese, Mongolian and Burmese: the letter-to-sound tables of Epitran.

    `Language.voice` is the Epitran code. `trans_list` gives one IPA segment per
    phoneme; what it leaves over is tidied here - a length mark on its own joins its
    vowel, a doubled consonant is one long consonant, a character the table does not
    know is dropped. Epitran marks no stress.

    Maltese and Mongolian are read word by word. A Maltese number is written out in
    words first (`_maltese_number`); a Mongolian or Burmese one stays unread, and a
    word in Latin letters inside their text goes to the English voice of espeak-ng.

    Burmese is written without spaces inside a phrase and its table reads a syllable,
    so the words are syllables (with a stacked consonant, the two syllables it joins),
    and the table gets help: see `_burmese`.
    """

    def __init__(self, language: Language):
        super().__init__(language)
        self._epitran = None
        self._espeak: Optional[EspeakG2P] = None
        self._cache: Dict[str, List[str]] = {}
        self._runs = _run_re(_MY)

    def _segments(self, text: str) -> List[str]:
        if self._epitran is None:
            import epitran

            self._epitran = epitran.Epitran(self.language.voice)
        return self._epitran.trans_list(text)

    # -- words of a script with spaces --------------------------------------

    def _clean(self, segments: List[str]) -> List[str]:
        """The segments of Epitran in the shared alphabet (see the class)."""
        pieces: List[str] = []
        for segment in segments:
            segment = segment.translate(_TIES).replace("g", "ɡ")
            if self.language.code == "mt":
                segment = _MALTESE_LOANS.get(segment, segment)
                if "ˤ" in segment:
                    # għ: silent in the standard language, it lengthens the vowel next
                    # to it. Epitran writes it on the segment before it, vowel or not.
                    base = segment.replace("ˤ", "").replace("ː", "")
                    if base[:1] in _VOWEL_LETTERS and base:
                        pieces.append(base + "ː")
                    else:
                        pieces.extend(piece for piece in (base, "ː") if piece)
                    continue
            pieces.append(segment)

        out: List[str] = []
        loose = ""
        for segment in pieces:
            if not segment:
                continue
            if _LOOSE_MARK_RE.fullmatch(segment):
                if segment == "ː" and not (out and out[-1][0] in _VOWEL_LETTERS):
                    loose = segment  # the vowel after it
                elif out and not out[-1].endswith(segment):
                    out[-1] += segment
                continue
            if not is_ipa(segment):
                continue
            if loose and segment[0] in _VOWEL_LETTERS and not segment.endswith(loose):
                segment += loose
            loose = ""
            if out and out[-1] == segment and segment[0] not in _VOWEL_LETTERS:
                out[-1] += "ː"  # a doubled consonant
            else:
                out.append(segment)
        return out

    def _number(self, token: str) -> List[str]:
        """
        Phonemes of a number: Maltese only. A number below a million is written out and
        read like any word; the `mt` voice of espeak-ng reads the rest, in sounds that
        are close to the letters Epitran writes.
        """
        if self.language.code != "mt":
            return []
        words = _maltese_number(token)
        if words:
            return [phone for word in words for phone in self._letters(word)]
        if self._espeak is None:
            self._espeak = EspeakG2P(
                dataclasses.replace(self.language, g2p="espeak", voice="mt")
            )
        groups, _ = self._espeak._phonemize(token)
        phones: List[str] = []
        for group in groups:
            for phone in group:
                # the table of Epitran has other letters for the vowels, and no stress
                phone = phone.lstrip("ˈˌ")
                phones.extend(_MALTESE_ESPEAK.get(phone.rstrip("ː"), phone).split(","))
        return phones

    def _word(self, word: str) -> Tuple[List[str], int]:
        """Phonemes of a word of Maltese or Mongolian and its foreign parts."""
        if _NUMBER_RE.fullmatch(word):
            return self._number(word), 0  # with its sign, which is no hyphen
        phones: List[str] = []
        foreign = 0
        for part in word.split("-"):
            if not part:
                continue
            if _DIGIT_RE.search(part):
                reading = []
                for piece in _NUMBER_PIECE_RE.findall(part):
                    number = piece[0].isdigit()
                    if number and not self._number(piece):
                        return [], 0
                    reading += self._number(piece) if number else self._letters(piece)
            elif self.language.code == "mn" and regex.search(r"\p{Latin}", part):
                reading = _english(part)
                foreign += 1
            else:
                reading = self._letters(part)
            phones.extend(reading)
        return phones, foreign

    def _letters(self, part: str) -> List[str]:
        """Phonemes of a word, or of a part of a hyphenated one, in the table's letters."""
        reading = self._cache.get(part)
        if reading is None:
            text = part.lower()
            if self.language.code == "mt":
                text = "".join(map(_maltese_letter, text))
            reading = _remember(self._cache, part, self._clean(self._segments(text)))
        return reading

    # -- Burmese ------------------------------------------------------------

    def _burmese(self, cluster: str, last: bool) -> List[str]:
        """
        Phonemes of a cluster of Burmese letters; `last` says that it ends its phrase.

        The table of Epitran reads most rimes, and gets help with the rest:

          - the cluster is cut into syllables and every syllable is read on its own;
            a stacked consonant becomes the final of the first syllable,
          - the rimes the table does not have (those of the final က်, which it reads
            as a k, and a dozen more) are respelled with rimes it has,
          - a medial (ျ ြ ွ) comes out behind the vowel of the bare consonant, which
            is taken out again,
          - a syllable of a bare consonant has the inherent vowel: a schwa inside a
            phrase, where such a syllable is mostly a weak one, and a full creaky /a/
            at the end of one,
          - the table has no tones: `_burmese_tone` reads them off the spelling.
        """
        key = cluster + ("." if last else "")
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        phones: List[str] = []
        syllables = _burmese_syllables(cluster)
        for k, syllable in enumerate(syllables):
            tone = _burmese_tone(syllable)
            spelling = syllable
            for pattern, known in _MY_RIMES:
                spelling = pattern.sub(known, spelling)
            checked = False
            for rime, known in _MY_VELAR_RIMES:
                if rime in spelling:
                    spelling = spelling.replace(rime, known)
                    break
            else:
                if _MY_VELAR in spelling:
                    # က် is ɛʔ: the ɛ of ယ်, then the stop
                    spelling = spelling.replace(_MY_VELAR, "\u101a" + _MY_ASAT)
                    checked = True
            tokens = _tidy(self._segments(spelling))
            tokens = [
                token
                for i, token in enumerate(tokens)
                if not (token == "ə" and i + 1 < len(tokens) and tokens[i + 1] in "jw")
            ]
            merged: List[str] = []
            for token in tokens:
                if merged and (merged[-1], token) in _MY_DIPHTHONGS:
                    merged[-1] = _MY_DIPHTHONGS[merged[-1], token]
                else:
                    merged.append(token)
            if checked:
                merged.append("ʔ")
            vowels = [i for i, token in enumerate(merged) if token[0] in _VOWEL_LETTERS]
            nucleus = next((i for i in vowels if merged[i] != "ə"), None)
            if nucleus is not None:
                merged[nucleus] += tone
            elif merged and not vowels:
                weak = not (last and k + 1 == len(syllables))
                merged.append("ə" if weak else "a" + _MY_CREAKY)
            phones.extend(merged)
        return _remember(self._cache, key, phones)

    def _clause(self, text: str) -> Reading:
        words: List[str] = []
        phones: List[List[str]] = []
        foreign = 0
        if self.language.code != "my":
            for word in text.split():
                word_phones, word_foreign = self._word(word)
                words.append(word)
                phones.append(word_phones)
                foreign += word_foreign
            return words, phones, foreign

        for chunk in text.split():
            for match in self._runs.finditer(chunk):
                kind, run = match.lastgroup, match.group()
                if kind == "native":
                    clusters = [c for c in _MY_BREAK_RE.split(run) if c]
                    for k, cluster in enumerate(clusters):
                        last = k + 1 == len(clusters) and match.end() == len(chunk)
                        words.append(cluster)
                        phones.append(list(self._burmese(cluster, last)))
                elif kind != "skip":
                    words.append(run)
                    phones.append(_english(run) if kind == "foreign" else [])
                    foreign += kind == "foreign"
        return words, phones, foreign
