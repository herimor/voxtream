"""The front ends of the languages espeak-ng cannot read (`g2p_frontends`).

A language is skipped when the package of its front end is not installed, or when its
model is neither on disk nor downloadable."""

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from voxtream.utils.text.g2p import PUNCTUATION, build_g2p
from voxtream.utils.text.g2p_frontends import (
    CantoneseG2P,
    MandarinG2P,
    _burmese_syllables,
    _burmese_tone,
    _hebrew_phones,
    _jyutping_phones,
    _kana_phones,
    _maltese_number,
    _mandarin_sandhi,
    _pinyin_phones,
    _thai_phones,
    is_ipa,
)

# language -> the packages its front end imports, a sentence all of whose words can be
# read, and the number of words in Latin letters it has
SENTENCES = {
    "cmn": (("pypinyin", "jieba"), "你好，我们在2023年买了3个iPhone，花了8,999元。", 1),
    "yue": (("ToJyutping", "pycantonese"), "我哋今日去咗香港，買咗3本書，平咗30%！", 0),
    "ja": (
        ("pyopenjtalk",),
        "私は学校へ行った。値段は3,500円で、Googleで買おうと思う。",
        0,
    ),
    "th": (("pythainlp", "torch"), "สวัสดีครับ วันนี้อากาศดีมาก ราคา 24 บาท", 0),
    "he": (
        ("renikud_onnx", "onnxruntime"),
        "שלום, מה שלומך היום? קניתי iPhone חדש.",
        1,
    ),
    "ar": (("catt_tashkeel", "onnxruntime"), "مرحبا، كيف حالك اليوم؟ عندي 3 كتب.", 0),
    "mt": (("epitran",), "Il-ġurnata t-tajba, kif int illum? Għandi 25 ktieb.", 0),
    "mn": (("epitran",), "Сайн байна уу? Өнөөдөр цаг агаар сайхан байна.", 0),
    "my": (("epitran",), "မင်္ဂလာပါ၊ နေကောင်းလား။ ကျွန်တော် စာအုပ်ဖတ်နေသည်။", 0),
}


def read(code: str, text: str):
    """The front end of `code` on `text`; the test is skipped if it cannot be loaded."""
    for package in SENTENCES[code][0]:
        if importlib.util.find_spec(package) is None:
            pytest.skip(f"{package} is not installed")
    try:
        return build_g2p(code)(text)
    except OSError as error:  # a model that is not on disk and cannot be fetched
        pytest.skip(f"the model of {code} is not available: {error}")


@pytest.mark.parametrize("code", sorted(SENTENCES))
def test_every_word_is_read(code):
    _, text, latin = SENTENCES[code]
    out = read(code, text)

    assert out.words, "no words"
    assert len(out.words) == len(out.phones)
    assert out.unread == 0
    assert out.foreign == latin
    for word, phones in zip(out.words, out.phones):
        assert phones, f"{word!r} has no phonemes"
        assert all(is_ipa(phone) for phone in phones), (word, phones)
        # a word is a piece of the normalized text, without spaces; a mark can only
        # stand inside it ("8,999")
        assert word in out.text
        assert not any(char.isspace() for char in word)
        assert word[0] not in PUNCTUATION and word[-1] not in PUNCTUATION

    # the marks stand behind a word, in the order of the text
    positions = [pos for _, pos in out.punct]
    assert positions == sorted(set(positions))
    assert all(0 < pos <= len(out.words) for pos in positions)
    assert all(mark in PUNCTUATION for mark, _ in out.punct)
    if out.text[-1] in PUNCTUATION:
        assert positions[-1] == len(out.words)


@pytest.mark.parametrize("code", sorted(SENTENCES))
def test_empty_text(code):
    out = read(code, "")
    assert (out.words, out.phones, out.punct, out.unread) == ([], [], [], 0)


@pytest.mark.parametrize(
    "code, text, unread",
    [
        ("cmn", "温度是30°", 1),
        ("he", "נולד ב-1995 בחיפה", 1),
        ("mn", "Би 25 настай", 1),
        ("my", "၂၀၁၀ ခုနှစ်", 1),
    ],
)
def test_unread_words_are_left_out(code, text, unread):
    out = read(code, text)
    assert out.unread == unread
    assert len(out.words) == len(out.phones) and all(out.phones)


def test_punctuation_follows_the_words():
    out = read("cmn", "你好，世界！")
    assert out.words == ["你好", "世界"]
    assert out.punct == [(",", 1), ("!", 2)]

    out = read("ja", "はい、そうです。")
    assert out.punct == [(",", 1), (".", len(out.words))]


# -- tables and rules, without the packages -----------------------------------


@pytest.mark.parametrize(
    "syllable, tone, expected",
    [
        ("hao", "3", ["x", "au˨˩˦"]),
        ("zhong", "1", ["ʈʂ", "ʊ˥", "ŋ"]),
        ("shi", "4", ["ʂ", "ɻ̩˥˩"]),
        ("si", "1", ["s", "ɹ̩˥"]),
        ("yuan", "2", ["ɥ", "ɛ˧˥", "n"]),
        ("xue", "2", ["ɕ", "ɥ", "ɛ˧˥"]),
        ("lv", "4", ["l", "y˥˩"]),
        ("wo", "3", ["w", "o˨˩˦"]),
        ("you", "3", ["j", "ou˨˩˦"]),
        ("er", "2", ["ɚ˧˥"]),
        ("de", "5", ["t", "ɤ"]),
        ("ng", "2", ["ŋ̍˧˥"]),
        ("xyz", "1", []),
    ],
)
def test_pinyin(syllable, tone, expected):
    assert _pinyin_phones(syllable, tone) == expected


def test_pinyin_erhua():
    assert _pinyin_phones("hua", "1", erhua=True) == ["x", "w", "a˥", "ɻ"]
    assert _pinyin_phones("dian", "3", erhua=True) == ["t", "j", "ɛ˨˩˦", "ɻ"]
    assert _pinyin_phones("hai", "2", erhua=True) == ["x", "a˧˥", "ɻ"]
    assert _pinyin_phones("shi", "4", erhua=True) == ["ʂ", "ɚ˥˩"]


@pytest.mark.parametrize(
    "words, tones, expected",
    [
        (["你好"], "33", "23"),
        (["我", "很", "好"], "333", "323"),
        (["展览馆"], "333", "223"),
        (["一", "个"], "14", "24"),
        (["一", "天"], "11", "41"),
        (["第一"], "41", "41"),
        (["统一"], "31", "31"),
        (["十一", "个"], "214", "214"),
        (["看一看"], "414", "454"),
        (["不", "是"], "44", "24"),
        (["不", "好"], "43", "43"),
    ],
)
def test_mandarin_sandhi(words, tones, expected):
    text = "".join(words)
    tones = list(tones)
    owner = [k for k, word in enumerate(words) for _ in word]
    feet, start = [], 0
    for word in words:
        feet += [
            (start + i, start + min(i + 2, len(word))) for i in range(0, len(word), 2)
        ]
        start += len(word)
    _mandarin_sandhi(text, tones, feet, owner)
    assert "".join(tones) == expected


@pytest.mark.parametrize(
    "numbers, token, after, expected",
    [
        (MandarinG2P.numbers, "37", "位", "三十七"),
        (MandarinG2P.numbers, "10", "", "十"),
        (MandarinG2P.numbers, "105", "", "一百零五"),
        (MandarinG2P.numbers, "8,999", "元", "八千九百九十九"),
        (MandarinG2P.numbers, "20000", "", "两万"),
        (MandarinG2P.numbers, "100000", "", "十万"),
        (MandarinG2P.numbers, "10050", "", "一万零五十"),
        (MandarinG2P.numbers, "2023", "年", "二零二三"),
        (MandarinG2P.numbers, "2023", "个", "两千零二十三"),
        (MandarinG2P.numbers, "3.14", "", "三点一四"),
        (MandarinG2P.numbers, "30%", "", "百分之三十"),
        (MandarinG2P.numbers, "-4", "度", "负四"),
        (MandarinG2P.numbers, "2", "个", "两"),
        (MandarinG2P.numbers, "2", "月", "二"),
        (MandarinG2P.numbers, "08", "", "零八"),
        (CantoneseG2P.numbers, "2000", "", "二千"),
        (CantoneseG2P.numbers, "35000", "", "三萬五千"),
        (CantoneseG2P.numbers, "1.5", "", "一點五"),
    ],
)
def test_chinese_numbers(numbers, token, after, expected):
    assert numbers.read(token, after) == expected


@pytest.mark.parametrize(
    "syllable, expected",
    [
        ("ngo5", ["ŋ", "ɔː˩˧"]),
        ("gwong2", ["kʷ", "ɔː˧˥", "ŋ"]),
        ("dei6", ["t", "ei˨"]),
        ("jat1", ["j", "ɐ˥", "t"]),
        ("sik6", ["s", "ɪ˨", "k"]),
        ("heoi3", ["h", "ɵy˧"]),
        ("caau2", ["tsʰ", "aːu˧˥"]),
        ("m4", ["m̩˨˩"]),
        ("zzz1", []),
    ],
)
def test_jyutping(syllable, expected):
    assert _jyutping_phones(syllable) == expected


@pytest.mark.parametrize(
    "pron, expected",
    [
        ("ガッコー", ["ɡ", "a", "kː", "oː"]),
        ("キョー", ["kʲ", "oː"]),
        ("シンブン", ["ɕ", "i", "ɴ", "b", "ɯ", "ɴ"]),
        ("デス’", ["d", "e", "s", "ɯ̥"]),
        ("ファイル", ["ɸ", "a", "i", "ɾ", "ɯ"]),
        ("ティーチャー", ["t", "iː", "tɕ", "aː"]),
        ("アッ", ["a"]),
    ],
)
def test_kana(pron, expected):
    assert _kana_phones(pron, False)[0] == expected


def test_kana_gemination_crosses_words():
    phones, open_ = _kana_phones("イッ", False)
    assert (phones, open_) == (["i"], True)
    assert _kana_phones("タ", open_) == (["tː", "a"], False)
    assert _kana_phones("アオ", True) == (["ʔ", "a", "o"], False)


def test_thai_syllables():
    assert _thai_phones("kʰ ɔː ŋ ˩˩˦ . w a t̚ ˦˥") == [
        "kʰ",
        "ɔː˩˩˦",
        "ŋ",
        "w",
        "a˦˥",
        "t",
    ]
    assert _thai_phones("t͡ɕʰ u a̯ ˥˩ . m oː ŋ ˧") == ["tɕʰ", "ua˥˩", "m", "oː˧", "ŋ"]
    # the dot the model closes a word with
    assert _thai_phones("d iː ˧ . ") == ["d", "iː˧"]
    # slips of the model: a syllable without a vowel or a tone, a phoneme Thai lacks
    assert _thai_phones("w o ˦˥ . ˧") == []
    assert _thai_phones("r ɔː ŋ ˦˥ . kʰ ɔː") == []
    assert _thai_phones("k aː n ˧ . n͡ɕ aː ˧") == []


def test_hebrew_tokens():
    assert _hebrew_phones("ʃalˈom") == ["ʃ", "a", "l", "ˈo", "m"]
    assert _hebrew_phones("tsˈaʁtʃ") == ["ts", "ˈa", "ʁ", "tʃ"]
    assert _hebrew_phones("be2019") is None


@pytest.mark.parametrize(
    "cluster, syllables, tones",
    [
        ("မြန်မာ", ["မြန်", "မာ"], ["˩", "˩"]),
        ("ကောင်း", ["ကောင်း"], ["˥"]),
        ("ဖြင့်", ["ဖြင့်"], ["˥˧ˀ"]),
        ("ထုတ်", ["ထုတ်"], ["˥˧"]),
        ("အတ္တ", ["အတ်", "တ"], ["˥˧", ""]),
        ("မင်္ဂ", ["မင်", "ဂ"], ["˩", ""]),
        # finals that are not spoken: the l of a loanword, a second final
        ("ဂြိုလ်", ["ဂြို"], ["˩"]),
        ("ဘတ်စ်", ["ဘတ်"], ["˥˧"]),
    ],
)
def test_burmese_syllables(cluster, syllables, tones):
    assert _burmese_syllables(cluster) == syllables
    assert [_burmese_tone(syllable) for syllable in syllables] == tones


@pytest.mark.parametrize(
    "token, expected",
    [
        ("7", "sebgħa"),
        ("25", "ħamsa u għoxrin"),
        ("120", "mija u għoxrin"),
        ("1998", "elf disa' mija tmienja u disgħin"),
        ("2019", "elfejn u dsatax"),
        ("11000", "ħdax il elf"),
        ("3.5", "tlieta punt ħamsa"),
        ("30%", "tletin fil mija"),
        ("5G", ""),
    ],
)
def test_maltese_numbers(token, expected):
    assert " ".join(_maltese_number(token)) == expected


@pytest.mark.parametrize(
    "v2, expected",
    [
        ("t͡ɕh ia̯ ŋ ˧ . h aj ˥˩", ["tɕʰ", "ia˧", "ŋ", "h", "a˥˩", "j"]),
        ("th ia̯w ˥˩", ["tʰ", "ia˥˩", "w"]),
        ("k l a p̚ ˨˩", ["k", "l", "a˨˩", "p"]),
        ("ph ɔʔ ˦˥", ["pʰ", "ɔ˦˥", "ʔ"]),
        # ฤ and ฦ, the vowel written with the consonant
        ("rɯ ˦˥ . d uː ˧", ["r", "ɯ˦˥", "d", "uː˧"]),
        # a slip of the model: a syllable without its vowel
        ("r  m ˧", []),
    ],
)
def test_thai_v2_is_written_as_the_first_model(v2, expected):
    from voxtream.utils.text.g2p_frontends import thai_v2_ipa

    assert _thai_phones(thai_v2_ipa(v2)) == expected
