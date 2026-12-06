"""Sindhi in Devanagari and Arabic with its vowels written: what the voice is given."""

import pytest

from voxtream.utils.text.g2p import sindhi_dotted, sindhi_plain

NUKTA = "़"


def test_the_dot_of_a_sindhi_letter_is_taken_off_the_word_that_is_read():
    # the two ways Unicode writes a dotted letter give one plain word
    assert sindhi_plain("सफ" + NUKTA + "ीर") == "सफीर"
    assert sindhi_plain("सफ़ीर") == "सफीर"
    assert sindhi_plain("दरॿार") == "दरॿार"  # the letters of Sindhi itself stay


@pytest.mark.parametrize(
    "word, read, said",
    [
        ("सफ" + NUKTA + "ीर", ["s", "ə", "pʰ", "ˈɪː", "ɾ", "ə"], ["s", "ə", "f", "ˈɪː", "ɾ", "ə"]),
        ("सफ़ीर", ["s", "ə", "pʰ", "ˈɪː", "ɾ"], ["s", "ə", "f", "ˈɪː", "ɾ"]),
        ("ज" + NUKTA + "ोरज", ["ɟ", "ˈoː", "ɾ", "ə", "ɟ", "ˌə"], ["z", "ˈoː", "ɾ", "ə", "ɟ", "ˌə"]),
        ("जज" + NUKTA, ["ɟ", "ˈʌ", "ɟ"], ["ɟ", "ˈʌ", "z"]),
        ("ख" + NUKTA + "ुशी", ["kʰ", "ˈu", "ʃ", "i"], ["x", "ˈu", "ʃ", "i"]),
        ("क" + NUKTA + "लम", ["k", "ˈʌ", "l", "ə", "m"], ["q", "ˈʌ", "l", "ə", "m"]),
        ("ग" + NUKTA + "रीब", ["ɡ", "ə", "ɾ", "ˈɪː", "b"], ["ɣ", "ə", "ɾ", "ˈɪː", "b"]),
        ("लड" + NUKTA + "ाई", ["l", "ə", "ɖ", "ˈaː", "i"], ["l", "ə", "ɽ", "ˈaː", "i"]),
        ("पढ" + NUKTA + "ाई", ["p", "ə", "ɖʰ", "ˈaː", "i"], ["p", "ə", "ɽʰ", "ˈaː", "i"]),
    ],
)  # fmt: skip
def test_the_dotted_letters_of_sindhi_get_their_sounds_back(word, read, said):
    assert sindhi_dotted(word, read) == said


def test_a_sindhi_word_is_left_alone_when_its_letters_cannot_be_placed():
    # no dot: nothing to do
    assert sindhi_dotted("जमीन", ["ɟ", "ə", "m", "ˈɪː", "n"]) == [
        "ɟ",
        "ə",
        "m",
        "ˈɪː",
        "n",
    ]
    # two letters and one phoneme: the voice wrote a long consonant
    doubled = ["ʌ", "ɟː", "ə"]
    assert sindhi_dotted("अज" + NUKTA + "ज" + NUKTA, doubled) == doubled
    # the dot of a letter that has no other sound stays without effect
    assert sindhi_dotted("य" + NUKTA + "ा", ["j", "ˈaː"]) == ["j", "ˈaː"]


def test_an_arabic_word_with_its_vowels_is_read_as_it_is_written():
    frontends = pytest.importorskip("voxtream.utils.text.g2p_frontends")
    voweled = frontends.ArabicG2P._voweled
    assert voweled("يَرَى") and voweled("السَّفَهِ") and voweled("مِنْ")
    # a doubling mark or an ending alone is not the vowels of a word
    assert not voweled("يرى") and not voweled("السّفه") and not voweled("كتاباً")
    # espeak-ng reads the vowel of a doubled letter when the doubling mark is first
    fatha, shadda = "َ", "ّ"
    swapped = frontends._AR_VOWEL_SHADDA_RE.sub(shadda + r"\1", "ثُم" + fatha + shadda)
    assert swapped == "ثُم" + shadda + fatha
    assert frontends._AR_VOWEL_SHADDA_RE.sub(shadda + r"\1", "ثُمّ") == "ثُمّ"


def _espeak(code: str):
    from voxtream.utils.text.g2p import _LibESpeak, build_g2p

    if _LibESpeak.bundled() is None:
        pytest.skip("the espeak-ng of espeakng-loader is not installed")
    return build_g2p(code)


def _too_long(code: str, text: str) -> list:
    """The words of `text` read with more than five phonemes a letter: a spelled word."""
    out = _espeak(code)(text)
    return [w for w, p in zip(out.words, out.phones) if len(p) > 2 * len(w) + 4]


def test_the_odia_letter_wa_is_read_and_not_spelled():
    # espeak-ng spelled ସ୍ୱରୂପ letter by letter: "halant", "letter ..."
    assert _too_long("or", "ଉଦାହରଣ ସ୍ୱରୂପ ଦ୍ୱୀପପୁଞ୍ଜ ଗୁରୁତ୍ୱପୂର୍ଣ୍ଣ ୱେଷ୍ଟ") == []
    out = _espeak("or")("ସ୍ୱତନ୍ତ୍ର")
    assert out.phones[0][:2] == ["s", "w"]
    # the text keeps its letter: only the voice reads the older one
    assert "ୱ" in out.text


@pytest.mark.parametrize("code", ["mk", "sr"])
def test_the_cyrillic_letters_with_a_grave_accent_are_read(code):
    out = _espeak(code)("Сѐ што ѝ рече. СЀ Ѝ")
    assert [phones for word, phones in zip(out.words, out.phones) if word != "што"][
        :2
    ] == {"mk": [["s", "e"], ["i"]], "sr": [["s", "ˈɛ"], ["ɪ"]]}[code]
    assert _too_long(code, "Сѐ што ѝ рече. СЀ Ѝ") == []


@pytest.mark.parametrize(
    "code, text, word, vowel",
    [
        ("as", "ই কথা", "ই", "ˈi"),
        ("as", "উ", "উ", "ˈu"),
        ("or", "ଇ ଘର", "ଇ", "ˈi"),
        ("bn", "তুমি ই কথা", "ই", "ˈi"),
    ],
)
def test_a_word_of_one_vowel_letter_is_the_vowel(code, text, word, vowel):
    out = _espeak(code)(text)
    assert dict(zip(out.words, out.phones))[word] == [vowel]


def test_oromo_ejective_implosive_and_glottal_stop():
    out = _espeak("om")("kophee dhufe ta'e mi'oota salphaa")
    read = dict(zip(out.words, out.phones))
    assert "pʼ" in read["kophee"] and "pʼ" in read["salphaa"]
    assert read["dhufe"][0] == "ɗ"
    assert [p.lstrip("ˈˌ") for p in read["ta'e"]] == ["t", "a", "ʔ", "e"]
    assert [p.lstrip("ˈˌ") for p in read["mi'oota"]][2] == "ʔ"
    assert not any("Φ" in p or "ð" in p for p in out.phones for p in p)


def test_rare_ethiopic_letters_and_numerals_are_read():
    from voxtream.utils.text.g2p import geez_number

    assert geez_number("፲፱፻፹፭") == "1985" and geez_number("፻፼") == "1000000"
    assert geez_number("፲፪፼፫፻") == "120300" and geez_number("፩") == "1"
    assert _too_long("am", "ቆመዏል በመቐለ ጏደኛ") == []
    out = _espeak("am")("፫ ሰዎች")
    assert out.words == ["፫", "ሰዎች"] and out.phones[0] and not out.unread
    out = _espeak("ti")("ብፇትን ልበ፟፟ወለድ")
    assert _too_long("ti", "ብፇትን") == [] and not out.foreign


def test_latin_letters_in_a_tatar_word_are_read_as_cyrillic():
    from voxtream.utils.text.g2p import cyrillic_word

    assert cyrillic_word("тoрa") == "тора" and cyrillic_word("New") == "New"
    out = _espeak("tt")("тoрa булсa New")
    assert out.phones[0] == _espeak("tt")("тора").phones[0]
    assert out.phones[1] == _espeak("tt")("булса").phones[0]
