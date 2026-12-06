import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from voxtream.utils.text.g2p import (
    Phonemized,
    clause_spans,
    clean_phone,
    finish,
    project_words,
    split_words,
)
from voxtream.utils.text.multilingual import normalize_text


@pytest.mark.parametrize(
    "lang, text, expected",
    [
        # every script's sentence punctuation folds onto . , ? !
        ("hi", "यह १२ बजे है। क्या हाल है?", "यह 12 बजे है. क्या हाल है?"),
        ("ar", "مرحبا، كيف حالك؟", "مرحبا, كيف حالك?"),
        ("ur", "یہ کیا ہے؟ ٹھیک ہے۔", "یہ کیا ہے? ٹھیک ہے."),
        ("am", "ሰላም፡ እንዴት ነህ፧ ደህና ነኝ።", "ሰላም እንዴት ነህ? ደህና ነኝ."),
        ("my", "မင်္ဂလာပါ။", "မင်္ဂလာပါ."),
        # the Greek question mark is a semicolon
        ("el", "Τι κάνεις; Καλά· εσύ;", "Τι κάνεις? Καλά, εσύ?"),
        # Armenian marks sit on the stressed vowel of the word
        ("hy", "Ի՞նչ է սա։ Լավ է:", "Ինչ է սա? Լավ է."),
        # quotes and brackets go, dashes and colons are pauses
        ("de", "Er sagte – „ja“ (leise): gut.", "Er sagte, ja leise, gut."),
        (
            "fr",
            "L’ami : « c’est 3,5 % » ; n'est-ce pas ?",
            "L'ami, c'est 3,5 %, n'est-ce pas?",
        ),
        # numbers stay in one piece
        ("de", "Es kostet 10 000 Euro.", "Es kostet 10000 Euro."),
        ("uk", "О 3:30, у 1990-1995.", "О 3 30, у 1990 1995."),
        ("bg", "Това е 1,5 и 2.5, а -4?", "Това е 1,5 и 2.5, а -4?"),
        # ... and Russian ones are written in words
        (
            "ru",
            "Это 1,5 и 2.5, а -4?",
            "Это один и пять десятых и два и пять десятых, а минус четыре?",
        ),
        # the Catalan middle dot is a letter
        ("ca", "La col·lecció.", "La col·lecció."),
        # edges
        ("ru", "  - Привет...  Как дела ?", "Привет, Как дела?"),
        ("es", "¿Qué tal? ¡Bien!", "Qué tal? Bien!"),
        ("uz", "Oʻzbekiston gʻalaba qildi.", "O'zbekiston g'alaba qildi."),
    ],
)
def test_normalize_text(lang, text, expected):
    assert normalize_text(text, lang) == expected


def test_normalize_text_keeps_chunk_edges():
    assert normalize_text(", und dann -", "de", strip_edges=False).startswith(",")
    assert normalize_text(", und dann", "de") == "und dann"


def test_english_keeps_its_normalizer():
    assert normalize_text("It costs $5.", "en") == "It costs five dollars."


def test_split_words_and_soft_dot():
    words, forms, punct = split_words("Am 3. Mai kam Dr. med. Schmidt, oder?")
    assert words == ["Am", "3", "Mai", "kam", "Dr", "med", "Schmidt", "oder"]
    assert punct == [(".", 2), (".", 5), (".", 6), (",", 7), ("?", 8)]

    def soft(word, nxt):
        return word.isdigit() or nxt[:1].islower()

    words2, forms2, punct2 = split_words("Am 3. Mai kam Dr. med. Schmidt, oder?", soft)
    assert words2 == words
    # the dot stays on the form the phonemizer sees, and is no punctuation
    assert forms2[1] == "3." and forms2[4] == "Dr."
    assert punct2 == [(".", 6), (",", 7), ("?", 8)]
    assert clause_spans(len(words2), punct2) == [(0, 6), (6, 7), (7, 8)]


def test_finish_drops_unread_words():
    out = finish(
        "a ¥ b.",
        ["a", "¥", "b"],
        [["a"], [], ["b"]],
        [(",", 2), (".", 3)],
    )
    assert isinstance(out, Phonemized)
    assert out.words == ["a", "b"] and out.unread == 1
    # the comma after the unread word moves to the word before it
    assert out.punct == [(",", 1), (".", 2)]


def test_project_words_glued_and_expanded():
    # "v praze": the clause glues the preposition, alone it is a letter name
    clause = ["f", "p", "r", "ˈa", "z", "e"]
    alone = [["v", "ˈeː"], ["p", "r", "ˈa", "z", "e"]]
    assert project_words(clause, alone) == [["f"], ["p", "r", "ˈa", "z", "e"]]
    # a number reads as several groups, the words around it keep theirs
    clause = ["v", "d", "v", "ˈa", "p", "j", "ˈa", "tʲ", "l", "ˈe", "t"]
    alone = [["v", "ˈe"], ["d", "v", "ˈa", "p", "j", "ˈa", "tʲ"], ["l", "ˈe", "t"]]
    assert [len(p) for p in project_words(clause, alone)] == [1, 7, 3]


@pytest.mark.parametrize(
    "phone, lang, expected",
    [
        ("ˈS", "", "ˈʃ"),
        ("r.", "hi", "ɽ"),
        ("n#", "is", "n̥"),
        ("k`", "am", "kʼ"),
        ("ˈaː2", "vi", "ˈaː˨˩"),
        ("ˈiɛɜ", "vi", "ˈiɛ˧˥"),
        ("p-", "ko", "p͈"),
        ("ə-", "fr", "ə"),
        ("1", "fa", ""),
        ("u:", "ky", "uː"),
    ],
)
def test_clean_phone(phone, lang, expected):
    assert clean_phone(phone, lang) == expected


_ESPEAK_CHECK = """
from voxtream.utils.text.g2p import build_g2p

out = build_g2p("ru")("В 1984 году он пришёл к нам.")
# the year is in words before espeak reads it (`ru/numbers.py`)
year = ["тысяча", "девятьсот", "восемьдесят", "четвёртом"]
assert out.words == ["В", *year, "году", "он", "пришёл", "к", "нам"], out.words
assert len(out.phones) == len(out.words) and all(out.phones)
# the prepositions are consonants, not letter names ("в" before a "т" is [f])
assert out.phones[0] == ["f"] and out.phones[8] == ["k"], out.phones
assert out.punct == [(".", 10)], out.punct

# the numbers of another language are read by espeak, as one word
out = build_g2p("uk")("У 1984 році.")
assert out.words == ["У", "1984", "році"] and len(out.phones[1]) > 10, out.words

# Ukrainian is not in the espeak-ng 1.50 of Ubuntu 22.04
out = build_g2p("uk")("М’ясо коштує 30 гривень.")
assert all(out.phones) and out.unread == 0

# Nepali reads digits only in its own script
assert build_g2p("ne")("25 जना।").foreign == 0

# the Afrikaans article is a schwa, with or without the apostrophe the normalizer drops
out = build_g2p("af")("Dit is ’n boek.")
assert out.words[2].lstrip("'") == "n" and out.phones[2] == ["ə"], (out.words, out.phones)
out = build_g2p("nl")("Ik zie 't huis en 'n boom.")
assert out.phones[2] == ["ə", "t"] and out.phones[5] == ["ə", "n"], out.phones
"""


@pytest.mark.skipif(
    importlib.util.find_spec("espeakng_loader") is None,
    reason="espeakng-loader is not installed",
)
def test_espeak_front_end_reads_words_in_context():
    # in a process of its own: the front end switches the process to the espeak-ng of
    # the wheel, and the library cannot be switched back for the tests that follow
    result = subprocess.run(
        [sys.executable, "-c", _ESPEAK_CHECK],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
