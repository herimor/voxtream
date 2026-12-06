import threading
import time

import pytest
import regex

from voxtream.utils.text.language_detection import (
    DEFAULT_MODEL_PATH,
    SCRIPT_LANGUAGES,
    UNSUPPORTED,
    LanguageDetector,
    find_words,
)

# the languages of the released multilingual model (VoXtream3)
MODEL_LANGUAGES = (
    "af am ar as az ba be bg bn bs ca cmn cs cy da de el en es et eu fa fi fr ga gn "
    "gu he hi hr hu hy id is it ja ka kk kn ko ku ky lt lv mi mk ml mn mr ms mt nb ne "
    "nl om or pa pl pt ro ru sd sk sl sq sr sv sw ta te th ti tr tt ug uk ur uz vi yue"
).split()

pytestmark = pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.exists(), reason="no language detection model"
)


@pytest.fixture(scope="module")
def detector():
    return LanguageDetector(MODEL_LANGUAGES)


def other_pieces(result):
    """The pieces of another language than the text's, without the punctuation after
    them."""
    return [
        (code, piece.strip().rstrip(".,!?;:…。，、！？；：،؛۔।").strip())
        for code, piece in result.spans
        if code != result.language
    ]


def test_lazy_load():
    detector = LanguageDetector(MODEL_LANGUAGES)
    assert detector._model is None
    detector.detect("hello")
    assert detector._model is not None


def test_tables_are_consistent():
    known = {c for codes in SCRIPT_LANGUAGES.values() for c in codes}
    for code, (_, target) in UNSUPPORTED.items():
        assert code in known
        assert code not in MODEL_LANGUAGES
        assert target is None or target in MODEL_LANGUAGES
    for code in MODEL_LANGUAGES:
        assert code in known, code
    for code in known - set(MODEL_LANGUAGES):
        assert code in UNSUPPORTED, code


def test_words_split_at_script_changes():
    words = find_words("我今天去了Starbucks买咖啡, зам+ок")
    assert [w.script for w in words] == ["Han", "Latin", "Han", "Cyrillic"]
    assert words[-1].form == "замок"


@pytest.mark.parametrize(
    "text, language",
    [
        ("Привет, как дела? Сегодня очень хорошая погода.", "ru"),
        ("Hello, how are you today? The weather is lovely.", "en"),
        ("Wie geht es dir heute? Das Wetter ist schön.", "de"),
        ("Comment allez-vous aujourd'hui ? Il fait beau.", "fr"),
        ("Як справи? Сьогодні гарна погода.", "uk"),
        ("今日はとても良い天気ですね。", "ja"),
        ("오늘 날씨가 정말 좋네요.", "ko"),
        ("आज मौसम बहुत अच्छा है।", "hi"),
        ("Bugün hava çok güzel.", "tr"),
        ("Ο καιρός είναι πολύ ωραίος σήμερα.", "el"),
    ],
)
def test_one_language(detector, text, language):
    result = detector.detect(text)
    assert result.language == language
    assert result.spans == [(language, text)]
    assert not result.warnings and result.error is None


@pytest.mark.parametrize(
    "text, language, pieces",
    [
        (
            "Вчера смотрел матч Golden State Warriors, а сегодня пойду в кино.",
            "ru",
            [("en", "Golden State Warriors")],
        ),
        (
            "昨日はStarbucksでコーヒーを飲みました。",
            "ja",
            [("en", "Starbucks")],
        ),
        ("我今天去了Starbucks买咖啡。", "cmn", [("en", "Starbucks")]),
        (
            "Ayer la banda tocó Sweet Child of Mine, que es mi canción favorita.",
            "es",
            [("en", "Sweet Child of Mine")],
        ),
        (
            "My favourite Russian word is спасибо, it means thank you.",
            "en",
            [("ru", "спасибо")],
        ),
    ],
)
def test_code_switch(detector, text, language, pieces):
    result = detector.detect(text)
    assert result.language == language
    assert other_pieces(result) == pieces
    assert "".join(piece for _, piece in result.spans) == text


def test_hindi_with_english(detector):
    result = detector.detect("मैंने कल office में एक important meeting attend की।")
    assert result.language == "hi"
    assert other_pieces(result) == [
        ("en", "office"),
        ("en", "important meeting attend"),
    ]


_LATIN = regex.compile(r"\p{Latin}")
_HAN_OR_KANA = regex.compile(r"[\p{Han}\p{Hiragana}\p{Katakana}]")

MANDARIN_WITH_ENGLISH = [
    "我今天用 iPhone 给 John 打电话，然后去 Starbucks 喝咖啡。",
    "这个周末我想在家看 Netflix，不想出门。",
    "他昨天买了一台新的 MacBook Pro，花了一万多块钱。",
    "他用 Python 写了一个小程序，每天自动发邮件。",
    "我刚下载了 TikTok，里面的视频太好玩了。",
    "周末我和朋友去 IKEA 买了一张桌子。",
    "你知道 Taylor Swift 下个月要来上海开演唱会吗？",
]
CANTONESE_WITH_ENGLISH = [
    "我哋今日去咗 Starbucks 飲咖啡，好開心。",
    "呢部 iPhone 好貴，我唔會買。",
    "我啱啱同 Peter 傾完電話。",
    "你睇咗 Netflix 嗰套新劇未？",
    "我哋今日去咗 Starbucks 饮咖啡，好开心。",  # in simplified characters
]
JAPANESE_WITH_ENGLISH = [
    "今日は iPhone で John に電話しました。",
    "明日は Starbucks でコーヒーを飲みます。",
    "新しい MacBook Pro を買いました。",
    "彼は Google で働いています。",
]


def _check_pieces(result, language):
    """The text is `language` but for English pieces, and no piece of a Chinese or
    Japanese language holds a Latin letter (nor an English one a Chinese character)."""
    assert result.language == language and result.error is None
    assert not result.warnings
    for code, piece in result.spans:
        assert code in (language, "en"), result.spans
        if code == "en":
            assert not _HAN_OR_KANA.search(piece), result.spans
        else:
            assert not _LATIN.search(piece), result.spans


@pytest.mark.parametrize("text", MANDARIN_WITH_ENGLISH)
@pytest.mark.parametrize("prior", [None, "cmn", "en"])
def test_mandarin_with_english(detector, text, prior):
    _check_pieces(detector.detect(text, prior=prior), "cmn")


def test_mandarin_with_english_reported():
    # Mandarin with English words is neither taken for Cantonese nor, with the prior
    # "cmn", read as one Cantonese piece that takes the English words in
    detector = LanguageDetector(MODEL_LANGUAGES)
    text = MANDARIN_WITH_ENGLISH[0]
    for prior in (None, "cmn"):
        result = detector.detect(text, prior=prior)
        assert other_pieces(result) == [
            ("en", "iPhone"),
            ("en", "John"),
            ("en", "Starbucks"),
        ]
        assert result.language == "cmn"


@pytest.mark.parametrize(
    "text",
    [
        "我妈妈让我下班以后去超市买点鸡蛋和牛奶。",
        "喝咖啡吗？我请你。",
        "我觉得这部电影特别好看，你一定要去看看。",
    ],
)
def test_colloquial_mandarin(detector, text):
    for prior in (None, "cmn", "en"):
        result = detector.detect(text, prior=prior)
        assert result.language == "cmn" and result.spans == [("cmn", text)]


@pytest.mark.parametrize("text", CANTONESE_WITH_ENGLISH)
def test_cantonese_with_english(detector, text):
    for prior in (None, "yue"):
        _check_pieces(detector.detect(text, prior=prior), "yue")


@pytest.mark.parametrize("text", JAPANESE_WITH_ENGLISH)
def test_japanese_with_english(detector, text):
    for prior in (None, "ja", "cmn"):
        _check_pieces(detector.detect(text, prior=prior), "ja")


def test_chinese_prompt_decides_chinese(detector):
    # written Chinese reads in Mandarin and in Cantonese: a Mandarin prompt reads
    # every Chinese text in Mandarin, a Cantonese one in Cantonese
    for text in MANDARIN_WITH_ENGLISH + CANTONESE_WITH_ENGLISH:
        _check_pieces(detector.detect(text, prior="cmn"), "cmn")
        _check_pieces(detector.detect(text, prior="yue"), "yue")
    # traditional characters are Cantonese without a prompt (Taiwan's Mandarin needs
    # its prompt), simplified ones Mandarin
    assert detector.detect("我們今天去公園散步，天氣很好。").language == "yue"
    assert detector.detect("我们今天去公园散步，天气很好。").language == "cmn"
    # and without kana, Chinese characters alone are not Japanese
    assert detector.detect("工場製冰").language == "yue"


@pytest.mark.parametrize(
    "text",
    [
        "Onte fomos á praia e non había ninguén.",
        "Ola, chámome Xoán e vivo en Santiago de Compostela.",
        "Bos días, como estás? Eu estou moi ben, grazas.",
        "A miña nai traballa nunha escola de Vigo.",
        "Hoxe fai moito frío e está a chover.",
        "Tamén quero mercar unha camisola nova.",
        "Despois de comer, imos dar un paseo pola praia.",
    ],
)
def test_galician_is_named(detector, text):
    # with no prompt, or a Spanish one (the language Galician is read in)
    for prior in (None, "es"):
        result = detector.detect(text, prior=prior)
        assert result.language == UNSUPPORTED["gl"][1]
        assert result.warnings == ["Galician is not supported: read as Spanish (es)"]
        assert result.spans == [(result.language, text)]


@pytest.mark.parametrize(
    "text, language",
    [
        ("Ontem fomos à praia e não havia ninguém.", "pt"),
        ("Olá, chamo-me João e moro em Lisboa.", "pt"),
        ("Também quero comprar uma camisola nova.", "pt"),
        ("Ayer fuimos a la playa y no había nadie.", "es"),
        ("Hola, me llamo Juan y vivo en Santiago de Compostela.", "es"),
        ("Non au dopage", "fr"),
        ("Non lo so, forse domani.", "it"),
    ],
)
def test_neighbours_of_galician_are_not_galician(detector, text, language):
    result = detector.detect(text)
    assert result.language == language
    assert not result.warnings and result.error is None


@pytest.mark.parametrize(
    "text, prior, pieces",
    [
        # the language of the text is the one of most of its words, not the
        # non-Latin script's
        (
            "My Russian neighbor always greets me with доброе утро, как у тебя дела, "
            "and I still answer in English.",
            "en",
            [("ru", "доброе утро, как у тебя дела")],
        ),
        (
            "Ma grand-mère m'appelait toujours en disant يا حبيبتي، كيف حالك اليوم، et "
            "elle riait à chaque fois.",
            "fr",
            [("ar", "يا حبيبتي، كيف حالك اليوم")],
        ),
        # a piece of a close language in the same script
        (
            "Mi amiga brasileña siempre me dice não se preocupe, tudo vai dar certo, "
            "y la verdad es que casi siempre tiene razón.",
            "es",
            [("pt", "não se preocupe, tudo vai dar certo")],
        ),
        (
            "Durante la riunione il nostro capo ha detto the numbers look great this "
            "quarter, pero el equipo de ventas no estaba de acuerdo, e la discussione "
            "è durata un'ora.",
            "it",
            [
                ("en", "the numbers look great this"),
                ("es", "pero el equipo de ventas no estaba de acuerdo"),
            ],
        ),
        # a word as good in both languages at the edge of a piece joins it
        (
            "The best advice my grandmother ever gave me was no dejes para mañana lo "
            "que puedes hacer hoy, and I still ignore it every day.",
            "en",
            [("es", "no dejes para mañana lo que puedes hacer hoy")],
        ),
        (
            "In Geneva our German partner said das machen wir nächste Woche, while "
            "the French client replied non, il faut le faire aujourd'hui.",
            "en",
            [
                ("de", "das machen wir nächste Woche"),
                ("fr", "non, il faut le faire aujourd'hui"),
            ],
        ),
        (
            "Mon collègue américain termine toujours ses mails par let me know if you "
            "have any questions.",
            "fr",
            [("en", "let me know if you have any")],
        ),
    ],
)
def test_code_switch_with_prompt(detector, text, prior, pieces):
    result = detector.detect(text, prior=prior)
    assert result.language == prior
    assert other_pieces(result) == pieces


def test_short_latin_runs_stay_pieces(detector):
    # a few Latin words in a text of another script are pieces, not the language
    # of the text, whatever the prompt
    for prior in (None, "en"):
        result = detector.detect(
            "他用 Python 写了一个小程序，每天自动发邮件。", prior=prior
        )
        assert result.language == "cmn"
        result = detector.detect(
            "Вчера смотрел матч Golden State Warriors, а сегодня пойду в кино.",
            prior=prior,
        )
        assert result.language == "ru"


def test_stress_marks_are_kept(detector):
    text = "Он открыл зам+ок ключом, а потом зам+ок закрыли."
    result = detector.detect(text)
    assert result.spans == [("ru", text)]
    text = "We need to rec+ord the song again."
    assert detector.detect(text).spans == [("en", text)]


def test_prior_breaks_ties(detector):
    text = "Dobar dan, kako ste danas?"
    for prior in ("hr", "sr", "bs"):
        assert detector.detect(text, prior=prior).language == prior
    assert detector.detect("你好，谢谢。", prior="yue").language == "yue"
    # but does not outweigh the text
    assert detector.detect("Hello, how are you today?", prior="ru").language == "en"


def test_unsupported_language_is_read_as_a_close_one(detector):
    text = (
        "Elementer ewéi Kalzium a Kalium gëllen als Metaller. Natierlech existéieren "
        "och Metaller ewéi Sëlwer a Gold."
    )
    result = detector.detect(text)
    assert result.language == "de"
    assert result.error is None
    assert result.warnings == ["Luxembourgish is not supported: read as German (de)"]
    assert result.spans == [("de", text)]


def test_unsupported_language_without_a_close_one_is_an_error(detector):
    for text in (
        "ខ្ញុំស្រលាញ់អ្នក",
        "I love you, ខ្ញុំស្រលាញ់អ្នក.",
        "བཀྲ་ཤིས་བདེ་ལེགས།",
        "Ngiyabonga kakhulu ngokungisiza namuhla, ngizokubona kusasa ekuseni.",
    ):
        result = detector.detect(text)
        assert result.language is None
        assert result.error
    assert "Khmer" in detector.detect("ខ្ញុំស្រលាញ់អ្នក").error
    assert "Tibetan" in detector.detect("བཀྲ་ཤིས་བདེ་ལེགས།").error


def test_names_are_not_an_unsupported_language(detector):
    # a name a small model of a language the model does not speak likes best stays a
    # piece of a language of the model
    for text in (
        "Baadaye alihamishiwa Hospitalini Addenbrooke katika Cambridge.",
        "Tangazo lilifanywa baada ya Trump kuwa na mazungumzo ya simu na Rais wa "
        "Uturuki Recep Tayyip Erdogan.",
    ):
        result = detector.detect(text)
        assert result.language == "sw"
        assert not result.warnings and result.error is None


def test_arabic_tatweel(detector):
    result = detector.detect("قولنا والعمـل في سبيل الكمال")
    assert result.language == "ar" and result.error is None


def test_only_model_languages(detector):
    small = LanguageDetector(["ru", "de"])
    result = small.detect("Привет, как дела? Сегодня очень хорошая погода.")
    assert result.language == "ru"
    # English is not among its languages, and nothing reads it instead
    result = small.detect("Hello, how are you today? The weather is lovely.")
    assert result.error and result.language is None
    # Luxembourgish is read as German
    result = small.detect(
        "Elementer ewéi Kalzium a Kalium gëllen als Metaller. Natierlech existéieren "
        "och Metaller ewéi Sëlwer a Gold."
    )
    assert result.language == "de"


def test_text_without_letters(detector):
    result = detector.detect("123, 456!", prior="de")
    assert result.language == "de"
    assert result.spans == [("de", "123, 456!")]
    assert detector.detect("").language == "en"


def test_threads_share_one_load():
    detector = LanguageDetector(MODEL_LANGUAGES)
    results = []

    def run():
        results.append(detector.detect("Привет, как дела?").language)

    threads = [threading.Thread(target=run) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == ["ru"] * 8


def test_fast(detector):
    text = (
        "Вчера вечером мы смотрели матч Golden State Warriors против Los Angeles "
        "Lakers, и это была очень напряжённая игра. После этого мы пошли в кафе на "
        "углу, где подают отличный кофе и свежие круассаны, а потом гуляли по "
        "набережной до самой ночи, обсуждая планы на выходные и новый сезон баскетбола."
    )
    assert len(text) > 290
    detector.detect(text)
    start = time.perf_counter()
    for _ in range(10):
        detector.detect(text)
    assert (time.perf_counter() - start) / 10 < 0.05
