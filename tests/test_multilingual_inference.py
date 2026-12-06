"""The text side of a multilingual model at inference: which library reads a language,
the language of a stream, the tokens of a text and the page of the demo."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from voxtream.utils.dataset.phoneme_vocab import (
    EOW,
    EOW_SET,
    MULTILINGUAL_STRESS_TOKENS,
    PREFIX,
    PUNCT,
    PUNCT_TOKENS,
    PhonemeVocab,
)
from voxtream.utils.generator.text import (
    ENGLISH,
    LanguageFrontends,
    build_text_progress_metadata,
    frontend_words,
    language_tokens,
    plain_text,
    read_text,
    resolve_language,
    spoken_words,
    text_pieces,
    text_to_phone_tokens,
)
from voxtream.utils.text.languages import LANGUAGES
from voxtream.utils.text.phonemizer import ESpeak, _LibESpeak

pytestmark = pytest.mark.skipif(
    not ESpeak.is_available(), reason="espeak / espeak-ng not installed"
)

CONFIG = SimpleNamespace(text_context=" context", text_context_length=18)
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def frontends():
    return LanguageFrontends()


@pytest.fixture(scope="module")
def english():
    return ESpeak(library="espeak-lib")


def vocab_of(words) -> PhonemeVocab:
    """A vocabulary of the extended split that holds every phoneme of `words`."""
    from voxtream.utils.dataset.phoneme_vocab import split

    roots = []
    for phones, _ in words:
        for phone in phones:
            root = split(phone).root
            if root not in roots:
                roots.append(root)
    return PhonemeVocab(
        roots=roots,
        stress=dict(MULTILINGUAL_STRESS_TOKENS),
        tones=["˥"],
        marks=["aspirated"],
    )


# ---------------------------------------------------------------------------
# two espeak-ng libraries in one process
# ---------------------------------------------------------------------------


def test_front_ends_bind_the_wheel_and_leave_the_system_library_to_english(
    frontends, english
):
    bundled = _LibESpeak.bundled()
    if bundled is None:
        pytest.skip("espeakng-loader is not installed")
    before = english.phonemize("four more words", language="en-us")
    g2p = frontends.g2p("de")
    assert g2p.lib is bundled
    out = g2p("Guten Morgen")
    assert out.words == ["Guten", "Morgen"] and len(out.phones) == 2
    # English is read by the library it was read by before, with the same result
    assert english._lib is _LibESpeak.shared()
    assert english.phonemize("four more words", language="en-us") == before
    if bundled is not _LibESpeak.shared():
        assert bundled.path != _LibESpeak.shared().path
        # one after the other, each with its own voice
        assert bundled.text_to_phonemes("guten Morgen", "de")
        assert english.phonemize("four", language="en-us") in before


# ---------------------------------------------------------------------------
# the language of a stream
# ---------------------------------------------------------------------------


def test_language_of_a_multilingual_model():
    languages = ["de", "en", "pt", "cmn"]
    assert resolve_language(None, languages) == "en"
    assert resolve_language("de", languages) == "de"
    assert resolve_language("pt-br", languages) == "pt"  # a region is ignored
    assert resolve_language("en-us", languages) == "en"
    assert resolve_language("PT_BR", languages) == "pt"
    assert resolve_language(None, ["de", "fr"]) == "de"  # no English: the first
    with pytest.raises(ValueError, match="no language 'fr'"):
        resolve_language("fr", languages)
    with pytest.raises(ValueError, match="no language 'xx'"):
        resolve_language("xx", languages)


def test_a_model_of_english_alone_takes_english_only():
    for languages in (None, []):
        assert resolve_language(None, languages) is None
        assert resolve_language("en", languages) is None
        assert resolve_language("en-us", languages) is None
        with pytest.raises(ValueError, match="English only"):
            resolve_language("de", languages)


# ---------------------------------------------------------------------------
# text to tokens
# ---------------------------------------------------------------------------


def test_a_language_with_a_front_end_is_tokenized_as_the_data_was(frontends):
    text = "Guten Morgen, wie geht es dir?"
    words, plain, carry = frontend_words(text, "de", frontends)
    assert plain == ["Guten", "Morgen", "wie", "geht", "es", "dir"] and carry == ""
    assert [symbols for _, symbols in words] == ["", ",", "", "", "", "?"]
    reference = frontends.g2p("de")(text)
    assert [phones for phones, _ in words] == reference.phones

    vocab = vocab_of(words)
    tokens, carry, phones = text_to_phone_tokens(
        text,
        CONFIG,
        vocab,
        None,
        language="de",
        frontends=frontends,
        return_phonemes=True,
    )
    assert phones == [p for word in reference.phones for p in word]
    assert tokens.shape == (len(phones), 7) and carry == ""
    expected = np.array([vocab.row(p) for p in phones])
    ends = np.cumsum([len(word) for word in reference.phones]) - 1
    expected[ends, EOW] = EOW_SET
    expected[ends[1], PUNCT] = PUNCT_TOKENS[","]
    expected[ends[-1], PUNCT] = PUNCT_TOKENS["?"]
    assert (tokens == expected).all()
    assert (tokens[:, 0] >= 5).all()  # every phoneme is in the vocabulary


def test_english_of_a_multilingual_model_is_read_as_english_always_was(
    frontends, english
):
    from voxtream.utils.text.normalizer import english_normalizer

    text = "Dr. Smith paid three dollars, didn't he?"
    spoken = english.phonemize(english_normalizer(text), language="en-us")
    phones = [p.rstrip(".,?!") for word in spoken.split() for p in word.split("|")]
    vocab = vocab_of([([p for p in phones if p], "")])
    a = text_to_phone_tokens(text, CONFIG, vocab, english, return_phonemes=True)
    b = text_to_phone_tokens(
        text,
        CONFIG,
        vocab,
        english,
        language=ENGLISH,
        frontends=frontends,
        return_phonemes=True,
    )
    assert a[2] == b[2] and (a[0] == b[0]).all() and a[1] == b[1]
    assert len(a[2]) > 20 and (a[0][:, 0] >= 5).all()


def test_a_chunk_of_a_stream_is_read_as_it_stands(frontends):
    words, _, _ = frontend_words("Guten Morgen, wie geht", "de", frontends)
    vocab = vocab_of(words)
    whole = text_to_phone_tokens(
        "Guten",
        CONFIG,
        vocab,
        None,
        language="de",
        frontends=frontends,
        full_streaming=True,
        return_phonemes=True,
    )
    assert whole[2] == frontends.g2p("de")("Guten").phones[0] and whole[1] == ""
    assert whole[0][-1, EOW] == EOW_SET
    # punctuation alone belongs to the phoneme sent before it
    tokens, carry = text_to_phone_tokens(
        ",",
        CONFIG,
        vocab,
        None,
        language="de",
        frontends=frontends,
        full_streaming=True,
    )
    assert tokens.shape == (0, 7) and carry == ","


def test_a_chunk_of_a_stream_is_read_after_the_word_before_it(frontends, monkeypatch):
    from voxtream.utils.generator.text import stream_chunk_words

    monkeypatch.setattr(frontends, "russian_stress", lambda text, words: None)

    def read(text, before=""):
        words, plain, carry = stream_chunk_words(text, "ru", frontends, before)
        return [" ".join(phones) + symbols for phones, symbols in words], plain, carry

    text = "Кошка сидит в доме с садом."
    whole = [
        " ".join(phones) + symbols
        for phones, symbols in frontend_words(text, "ru", frontends)[0]
    ]
    # alone, the prepositions are the names of their letters
    alone = [frontend_words(word, "ru", frontends)[0][0][0] for word in text.split()]
    assert " ".join(alone[2]) != whole[2] and " ".join(alone[4]) != whole[4]
    chunks, before, plain = [], "", []
    for word in text.split():
        got, words, carry = read(word, before)
        chunks += got
        plain += words
        before = word
        assert carry == ""
    assert chunks == whole  # the full stop of the last chunk included
    assert plain == ["Кошка", "сидит", "в", "доме", "с", "садом"]
    # a chunk of several words, and one that is punctuation alone
    assert read("в доме", "сидит")[0] == whole[2:4]
    assert read(",", "сидит") == ([], [], ",")

    # the tokens of a chunk are those of that reading
    words, _, _ = frontend_words(text, "ru", frontends)
    vocab = vocab_of(words)
    tokens, carry, phones = text_to_phone_tokens(
        "в",
        CONFIG,
        vocab,
        None,
        language="ru",
        frontends=frontends,
        full_streaming=True,
        stream_text="Кошка сидит",
        return_phonemes=True,
    )
    assert phones == ["v"] and tokens[-1, EOW] == EOW_SET


def test_russian_takes_the_stress_of_ruaccent_or_that_of_espeak(frontends, monkeypatch):
    text = "Привет, как дела?"
    monkeypatch.setattr(frontends, "russian_stress", lambda text, words: None)
    words, plain, _ = frontend_words(text, "ru", frontends)
    assert plain == ["Привет", "как", "дела"]
    flat = [p for phones, _ in words for p in phones]
    assert not any(ch in p for p in flat for ch in "ˈˌ")  # its own mark, no other
    assert sum(p.startswith("ˊ") for p in words[0][0]) == 1

    # RUAccent stresses the first vowel of "дела", espeak-ng the second
    monkeypatch.setattr(
        frontends, "russian_stress", lambda text, words: ["Прив+ет", "как", "д+ела"]
    )
    marked, _, _ = frontend_words(text, "ru", frontends)
    last = marked[2][0]
    vowels = [k for k, p in enumerate(last) if any(c in p for c in "aeiouɑɐəɪʌ")]
    assert [k for k, p in enumerate(last) if p.startswith("ˊ")] == [vowels[0]]
    assert not any(p.startswith("ˊ") for p in marked[1][0])  # "как": no stress given

    vocab = vocab_of(marked)
    tokens, _ = text_to_phone_tokens(
        text, CONFIG, vocab, None, language="ru", frontends=frontends
    )
    assert (tokens[:, PREFIX] == MULTILINGUAL_STRESS_TOKENS["ˊ"]).sum() == 2
    assert not np.isin(tokens[:, PREFIX], [1, 2]).any()


def test_a_stress_written_in_a_russian_text_goes_before_any_other(
    frontends, monkeypatch
):
    def spoken(text):
        words, plain, _ = frontend_words(text, "ru", frontends)
        return [phones for phones, _ in words], plain

    def stressed(word):
        return [k for k, p in enumerate(word) if p.startswith("ˊ")]

    # espeak-ng alone, then RUAccent with a stress of its own on the first vowel
    for forms in (None, ["к+ошка", "сид+ит"]):
        monkeypatch.setattr(
            frontends, "russian_stress", lambda text, words, forms=forms: forms
        )
        plain_phones, plain = spoken("кошка сидит")
        marked_phones, words = spoken("кошк+а сидит")
        # the mark is not read: the same words and phonemes, the stress moved
        assert words == plain == ["кошка", "сидит"]
        assert [[p.lstrip("ˊ") for p in w] for w in marked_phones] == [
            [p.lstrip("ˊ") for p in w] for w in plain_phones
        ]
        assert stressed(plain_phones[0]) == [1]
        assert stressed(marked_phones[0]) == [len(marked_phones[0]) - 1]
        assert marked_phones[1] == plain_phones[1]
    # RUAccent is asked about the text without the marks
    asked = []
    monkeypatch.setattr(
        frontends, "russian_stress", lambda text, words: asked.append((text, words))
    )
    spoken("Это мой зам+ок, а 2 + 2 четыре.")
    assert asked[0][0].startswith("Это мой замок") and "замок" in asked[0][1]
    assert "+" in asked[0][1]  # a plus that is no stress mark is still read


def test_text_progress_of_a_language_with_a_front_end(frontends):
    meta = build_text_progress_metadata(
        "Guten Morgen, wie geht es dir?",
        CONFIG,
        None,
        language="de",
        frontends=frontends,
    )
    assert [w.text for w in meta.words] == [
        "Guten",
        "Morgen,",
        "wie",
        "geht",
        "es",
        "dir?",
    ]
    assert meta.words[0].start == 0 and meta.words[-1].end == len(meta.phones)
    assert [w.end for w in meta.words[:-1]] == [w.start for w in meta.words[1:]]
    assert meta.vowel_prefix[-1] >= 6  # a vowel in every word


# ---------------------------------------------------------------------------
# a text that switches language
# ---------------------------------------------------------------------------

MODEL_LANGUAGES = ["de", "en", "es", "ru", "sv"]
# a text as `LanguageDetector.detect` gives it (`LanguageDetection.spans`)
SWITCHING = [
    ("ru", "Вчера мы собирались пойти на матч "),
    ("en", "Golden State Warriors"),
    ("ru", ", а сегодня мы встречаемся в Мадриде в "),
    ("es", "Puente de Vallecas"),
    ("ru", " примерно в полдень."),
]


def test_the_pieces_of_a_text():
    assert text_pieces(SWITCHING, "ru", MODEL_LANGUAGES) == [
        ("ru", "Вчера мы собирались пойти на матч "),
        # the comma after the piece is that of its last word
        ("en", "Golden State Warriors,"),
        ("ru", " а сегодня мы встречаемся в Мадриде в "),
        ("es", "Puente de Vallecas"),
        ("ru", " примерно в полдень."),
    ]
    assert plain_text(SWITCHING) == (
        "Вчера мы собирались пойти на матч Golden State Warriors, а сегодня мы "
        "встречаемся в Мадриде в Puente de Vallecas примерно в полдень."
    )
    # a string is a piece of the language of the text, a pair a chunk of a stream
    assert text_pieces("Wir gehen", "de", MODEL_LANGUAGES) == [("de", "Wir gehen")]
    assert text_pieces(("en", "Star"), "de", MODEL_LANGUAGES) == [("en", "Star")]
    # a region is ignored; neighbours of one language are one piece; empty ones go
    pieces = [("de", "a "), ("en-US", "b"), ("en", " c"), ("es", " "), ("de", " d")]
    assert text_pieces(pieces, "de", MODEL_LANGUAGES) == [
        ("de", "a "),
        ("en", "b c"),
        ("de", " d"),
    ]
    with pytest.raises(ValueError, match="allons.*no language 'fr'"):
        text_pieces([("de", "Wir "), ("fr", "allons")], "de", MODEL_LANGUAGES)


def test_every_piece_is_read_by_its_language(frontends, english, monkeypatch):
    monkeypatch.setattr(frontends, "russian_stress", lambda text, words: None)
    words = spoken_words(
        text_pieces(SWITCHING, "ru", MODEL_LANGUAGES), CONFIG, english, frontends
    )
    assert [word.text for word in words] == (
        "Вчера мы собирались пойти на матч Golden State Warriors, а сегодня мы "
        "встречаемся в Мадриде в Puente de Vallecas примерно в полдень."
    ).split()
    assert [word.language for word in words] == (
        ["ru"] * 6 + ["en"] * 3 + ["ru"] * 7 + ["es"] * 3 + ["ru"] * 3
    )
    by_text = {word.text: word for word in words}
    # English as the English model reads it, with the comma on its last word
    spoken = english.phonemize("Golden State Warriors", language="en-us")
    assert [word.phones for word in words[6:9]] == [
        [phone for phone in phones.split("|") if phone] for phones in spoken.split()
    ]
    assert by_text["Warriors,"].symbols == "," and by_text["State"].symbols == ""
    # Spanish by its front end, as the data was read
    assert [word.phones for word in words[16:19]] == (
        frontends.g2p("es")("Puente de Vallecas").phones
    )
    # a piece is not a sentence: the "в" before the Spanish words is the preposition,
    # where a "в" that ends a text is the name of the letter
    assert words[15].text == "в" and words[15].phones == ["v"]
    assert frontend_words("в Мадриде в", "ru", frontends)[0][-1][0] != ["v"]
    # the words of the text in its own language are those of the text without the
    # others, but for the sounds at the seams
    plain, _, _ = frontend_words(
        "Вчера мы собирались пойти на матч, а сегодня мы встречаемся в Мадриде в "
        "примерно в полдень.",
        "ru",
        frontends,
    )
    russian = [word.phones for word in words if word.language == "ru"]
    assert len(russian) == len(plain)
    assert sum(a == b for a, (b, _) in zip(russian, plain)) >= len(plain) - 2

    vocab = vocab_of([(word.phones, "") for word in words])
    tokens, carry, languages = language_tokens(words, vocab)
    assert carry == "" and tokens.shape == (len(languages), 7)
    assert languages == [word.language for word in words for _ in word.phones]
    ends = np.cumsum([len(word.phones) for word in words]) - 1
    assert (tokens[ends, EOW] == EOW_SET).all() and tokens[:, EOW].sum() == len(words)
    assert tokens[ends[8], PUNCT] == PUNCT_TOKENS[","]
    assert tokens[ends[-1], PUNCT] == PUNCT_TOKENS["."]
    assert (tokens[:, 0] >= 5).all()

    # a text of English with words of other languages in it
    pieces = [("en", "We went to the "), ("ru", "Большой театр"), ("en", " twice.")]
    words = spoken_words(
        text_pieces(pieces, "en", MODEL_LANGUAGES), CONFIG, english, frontends
    )
    assert [word.language for word in words] == ["en"] * 4 + ["ru"] * 2 + ["en"]
    # "to the" before a word to come, not at the end of a sentence
    whole = english.phonemize("We went to the theatre twice", language="en-us")
    assert [word.phones for word in words[:4]] == [
        [phone for phone in phones.split("|") if phone] for phones in whole.split()[:4]
    ]
    assert words[-1].symbols == "." and words[4].phones[0] == "b"


def stream_context(frontends, english, vocab, language="de", **more):
    """A context of the generator without its models: what `read_text` asks of it."""
    from voxtream.utils.generator.context import GenerationContext

    rows = []
    config = SimpleNamespace(
        text_context=" context",
        text_context_length=18,
        max_phone_tokens=more.pop("max_phone_tokens", 1000),
        cfg_gamma=None,
    )
    ctx = GenerationContext(
        config=config,
        logger=SimpleNamespace(warning=lambda message: None),
        device="cpu",
        dtype=None,
        batch_size=1,
        extract_phone_embeddings=lambda tokens, **kwargs: tokens.float(),
        phonemizer=english,
        vocab=vocab,
        phoneme_index_map={},
        mimi_prompt=None,
        spk_enc=None,
        sidon_se=None,
        vad=None,
        frontends=frontends,
        languages=MODEL_LANGUAGES,
        set_row_languages=lambda start, languages: rows.append((start, languages)),
    )
    ctx.start_stream(language)
    return ctx, rows


GERMAN = [
    ("de", "Wir sehen "),
    ("en", "Star Wars"),
    ("de", ", dann essen wir in "),
    ("es", "Puente de Vallecas"),
    ("de", "."),
]


def german_words(english, frontends):
    pieces = text_pieces(GERMAN, "de", MODEL_LANGUAGES)
    return spoken_words(pieces, CONFIG, english, frontends)


def test_a_text_of_one_language_is_read_as_one(frontends, english):
    text = "Guten Morgen, wie geht es dir?"
    words, _, _ = frontend_words(text, "de", frontends)
    vocab = vocab_of(words)
    ctx, rows = stream_context(frontends, english, vocab)
    tokens, carry, languages = read_text(text, ctx)
    expected = text_to_phone_tokens(
        text, CONFIG, vocab, None, language="de", frontends=frontends
    )
    assert languages is None and carry == expected[1]
    assert (tokens == expected[0]).all()
    # pieces all of the language of the stream are that text
    pieces = [("de", "Guten Morgen, "), ("de", "wie geht es dir?")]
    tokens, _, languages = read_text(pieces, ctx)
    assert languages is None and (tokens == expected[0]).all()
    # and so is a text of a model of English alone: it has no languages to name
    ctx.start_stream(None)
    ctx.languages = ()
    english_vocab = vocab_of(
        [(word.split("|"), "") for word in "s|t|ɑːɹ|w|ɔːɹ|z|ɛ|n".split()]
    )
    ctx.vocab = english_vocab
    tokens, _, languages = read_text([("en", "Star Wars")], ctx)
    assert languages is None and len(tokens) == 6
    assert (tokens == read_text("Star Wars", ctx)[0]).all()


def test_the_rows_of_a_text_get_the_languages_of_its_words(frontends, english):
    import torch

    from voxtream.utils.generator.text import prepare_non_streaming_text

    words = german_words(english, frontends)
    vocab = vocab_of([(word.phones, "") for word in words])
    expected = [word.language for word in words for _ in word.phones]
    assert set(expected) == {"de", "en", "es"}

    ctx, rows = stream_context(frontends, english, vocab)
    prompt = torch.zeros(1, 4, 7, dtype=torch.int64)
    tokens, _, length = prepare_non_streaming_text(GERMAN, prompt, 4, ctx)
    # after the rows of the prompt, and none for the [EOS] that closes the text
    assert rows == [(4, expected)]
    assert (
        tokens.shape == (1, 4 + len(expected) + 1, 7) and length == tokens.shape[1] - 1
    )

    # a text that is cut off: so are its languages
    ctx, rows = stream_context(frontends, english, vocab, max_phone_tokens=20)
    tokens, _, _ = prepare_non_streaming_text(GERMAN, prompt, 4, ctx)
    assert tokens.shape[1] == 20 and rows == [(4, expected[:15])]


def test_a_text_stream_switches_language_with_its_pieces(frontends, english):
    import torch

    from voxtream.utils.generator import text_generator
    from voxtream.utils.generator.text import prepare_streaming_text

    words = german_words(english, frontends)
    vocab = vocab_of([(word.phones, "") for word in words])

    def stream(chunks):
        ctx, rows = stream_context(frontends, english, vocab)
        tokens = torch.zeros(1, 4, 7, dtype=torch.int64)
        text, done = iter(chunks), False
        while not done:
            tokens, _, _, done = prepare_streaming_text(text, tokens, False, 4, 0, ctx)
        languages = ["de"] * (tokens.shape[1] - 5)
        for start, codes in rows:
            languages[start - 4 : start - 4 + len(codes)] = codes
        return tokens[0, 4:-1], languages, ctx

    # word by word, as the page sends a text
    tokens, languages, ctx = stream(text_generator(GERMAN))
    spoken = [word for word in words if word.phones]
    assert languages == [word.language for word in spoken for _ in word.phones]
    assert ctx.stream_text_language == "de"
    # the comma after the piece is on the last phoneme of the English words
    ends = np.cumsum([len(word.phones) for word in spoken]) - 1
    assert tokens[ends[3], PUNCT] == PUNCT_TOKENS[","]
    assert tokens[ends[-1], PUNCT] == PUNCT_TOKENS["."]
    assert (tokens[ends, EOW] == EOW_SET).all()
    # the words of the other languages are those of the text read whole
    whole, _, _ = language_tokens(words, vocab)
    foreign = np.array([code != "de" for code in languages])
    assert (tokens.numpy()[foreign][:, 0] == whole[foreign][:, 0]).all()

    # a stream that ends inside a piece
    _, languages, ctx = stream([("de", "Wir sehen"), ("en", "Star"), ("en", "Wars")])
    assert ctx.stream_text_language == "en" and ctx.stream_text == "Wars"
    assert languages[-1] == "en" and languages[0] == "de"


def test_text_progress_of_a_text_that_switches_language(frontends, english):
    meta = build_text_progress_metadata(
        GERMAN,
        CONFIG,
        english,
        language="de",
        frontends=frontends,
        languages=MODEL_LANGUAGES,
    )
    # the words as they are spoken
    assert [word.text for word in meta.words] == (
        "Wir sehen Star Wars, dann essen wir in Puente de Vallecas."
    ).split()
    words = german_words(english, frontends)
    assert meta.phones == [phone for word in words for phone in word.phones]
    assert meta.words[-1].end == len(meta.phones) and meta.words[2].start > 0


# ---------------------------------------------------------------------------
# the demo page
# ---------------------------------------------------------------------------


def write_voices(root: Path, rows) -> Path:
    import soundfile as sf

    with open(root / "metadata.jsonl", "w", encoding="utf8") as f:
        for language, gender in rows:
            path = root / language / f"{gender}.flac"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, np.zeros(1600, dtype=np.int16), 16000)
            row = {
                "file_name": f"{language}/{gender}.flac",
                "language": language,
                "gender": gender,
                "text": "...",
            }
            f.write(json.dumps(row) + "\n")
    return root


def test_built_in_voices_of_the_model(tmp_path):
    pytest.importorskip("gradio")
    from voxtream.app import language_choices
    from voxtream.utils.app import BuiltinVoices

    root = write_voices(
        tmp_path, [("en", "male"), ("en", "female"), ("de", "male"), ("xx", "male")]
    )
    voices = BuiltinVoices.load(str(root), ["de", "en"])
    # the languages of the model alone
    assert voices.languages() == ["de", "en"] and len(voices) == 3
    assert voices.get("en", "female").path == root / "en" / "female.flac"
    assert voices.get("en", "male").name == "en_male"
    # a language with one voice gives it for either gender; none for an unknown one
    assert voices.get("de", "female").gender == "male"
    assert voices.get("fr", "male") is None
    assert language_choices(["de", "en", "cmn", "xx"]) == [
        ("English (en)", "en"),
        ("German (de)", "de"),
        ("Mandarin (cmn)", "cmn"),
        ("xx (xx)", "xx"),
    ]


def test_each_demo_takes_models_of_its_kind():
    pytest.importorskip("gradio")
    from voxtream.utils.app_demo import require_model

    config = SimpleNamespace(model_repo="model")
    multilingual = SimpleNamespace(languages=("de", "en"), config=config)
    english = SimpleNamespace(languages=(), config=config)
    require_model(multilingual, multilingual=True)
    require_model(english, multilingual=False)
    with pytest.raises(SystemExit, match="voxtream-app"):
        require_model(multilingual, multilingual=False)
    with pytest.raises(SystemExit, match="voxtream2-app"):
        require_model(english, multilingual=True)


def test_a_cpu_demo_takes_gguf_stacks_only():
    pytest.importorskip("gradio")
    from voxtream.utils.app_demo import (
        prompt_enhancement_available,
        require_fast_backend,
    )

    def generator(gguf, device, config_gguf):
        return SimpleNamespace(
            gguf=gguf,
            ctx=SimpleNamespace(device=device),
            config=SimpleNamespace(model_repo="model", gguf=config_gguf),
        )

    gpu = generator(None, "cuda", True)
    cpu_gguf = generator({"dir": None, "threads": 4}, "cpu", True)
    require_fast_backend(gpu)
    require_fast_backend(cpu_gguf)
    assert prompt_enhancement_available(gpu)
    assert not prompt_enhancement_available(cpu_gguf)
    # VoXtream2 / 2.1: no GGUF stacks
    with pytest.raises(SystemExit, match="need a GPU"):
        require_fast_backend(generator(None, "cpu", False))
    # GGUF asked for, llama-cpp-python missing
    with pytest.raises(SystemExit, match="llama-cpp-python"):
        require_fast_backend(generator(None, "cpu", True))


def test_the_english_examples_are_of_prompts_that_exist():
    with open(REPO / "assets" / "examples.json", encoding="utf8") as f:
        examples = json.load(f)["examples"]
    assert examples
    for audio, text in examples:
        assert (REPO / audio).exists(), audio
        assert text.strip()


def test_the_stress_note_shows_with_russian_alone():
    from voxtream.app import AUTO_LANGUAGE, STRESS_INFO, text_info

    assert text_info("ru") == STRESS_INFO
    for code in ("en", "uk", AUTO_LANGUAGE, None):
        assert text_info(code) == ""


def test_default_texts_are_read_without_a_foreign_word(frontends):
    from voxtream.utils.app import load_default_texts

    texts = load_default_texts(REPO / "assets" / "default_texts.json")
    assert len(texts) >= 80 and ENGLISH in texts
    assert load_default_texts(REPO / "assets" / "default_texts.json", ["de"]) == {
        "de": texts["de"]
    }
    for code, text in texts.items():
        assert code in LANGUAGES, code
        if code != ENGLISH and LANGUAGES[code].g2p == "espeak":
            out = frontends.g2p(code)(text)
            assert out.unread == 0 and out.foreign == 0, (code, text)
