import re
from dataclasses import dataclass
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from voxtream.config import SpeechGeneratorConfig
from voxtream.utils.dataset.phoneme_vocab import (
    EOW,
    EOW_SET,
    NUM_ROOT_SPECIAL,
    NUM_STREAMS,
    PUNCT,
    PUNCT_TOKENS,
    ROOT_EOS,
    ROOT_UNK,
    PhonemeVocab,
    punct_token,
)
from voxtream.utils.generator.context import GenerationContext
from voxtream.utils.text.languages import get_language
from voxtream.utils.text.normalizer import english_normalizer
from voxtream.utils.text.ru.stress import (
    mark_stress,
    merge_forms,
    split_written_stress,
    written_forms,
)

PUNCT_STREAM, EOW_STREAM = PUNCT, EOW

VOWEL_PHONEME_SYMBOLS = set("aeiouæɑɒɔəɚɛɜɝɪɨʊʌøœɐɞɘɵɤɯyʉ")

# The language whose text the generator reads itself, as the English model was trained:
# `english_normalizer` and the espeak-ng of the system. Every other language of a
# multilingual model is read by its front end of the data pipeline (`LanguageFrontends`).
ENGLISH = "en"


def resolve_language(
    language: Optional[str], model_languages: Optional[Sequence[str]]
) -> Optional[str]:
    """
    The language of a text as the model knows it.

    Args:
        language: a code of the data plan (`languages.py`), with or without a region
            ("de", "pt-br", "en-us"); None is the language a model speaks by default
        model_languages: `ModelConfig.languages`; None for a model of English alone

    Returns:
        the code among `model_languages`; None for a model without languages, which
        takes English and nothing else
    """
    if not model_languages:
        if language is not None and get_language(language).code != ENGLISH:
            raise ValueError(
                f"the model speaks English only, not {language!r}: its config lists "
                "no languages"
            )
        return None
    if language is None:
        # English where the model has it, else the first language it lists
        return ENGLISH if ENGLISH in model_languages else model_languages[0]
    try:
        code = get_language(language).code
    except KeyError:
        code = language
    if code not in model_languages:
        raise ValueError(
            f"the model has no language {language!r}; it has "
            + ", ".join(model_languages)
        )
    return code


class LanguageFrontends:
    """
    The text front ends of the languages of a multilingual model: `g2p.build_g2p`, the
    ones the training data was phonemized with, built when a language is first asked
    for. Russian words also get their stress from RUAccent, as in the data, when the
    package is installed; without it the stress stays where espeak-ng puts it. A stress
    written in the text ("к+ошка") goes before both.
    """

    def __init__(self, logger: Any = None) -> None:
        self.logger = logger
        self._g2p: Dict[str, Any] = {}
        self._accent: Any = None
        self._accent_looked_up = False

    def g2p(self, language: str):
        if language not in self._g2p:
            from voxtream.utils.text.g2p import build_g2p

            self._g2p[language] = build_g2p(language)
        return self._g2p[language]

    def russian_stress(self, text: str, words: List[str]) -> Optional[List[str]]:
        """The words as RUAccent stresses them (`ru.stress.stress`), None without it."""
        if not self._accent_looked_up:
            self._accent_looked_up = True
            try:
                from voxtream.utils.text.ru import stress as ru_stress

                self._accent = ru_stress.load()
            except ImportError:
                if self.logger is not None:
                    self.logger.warning(
                        "ruaccent is not installed: Russian words are stressed where "
                        "espeak-ng puts the stress, which is a guess"
                    )
        if self._accent is None or not words:
            return None
        from voxtream.utils.text.ru.stress import stress

        return stress(self._accent, text, words)[1]


def frontend_words(
    text: str, language: str, frontends: LanguageFrontends
) -> Tuple[List[Tuple[List[str], str]], List[str], str]:
    """
    A text of a language with a front end, as `text_to_phone_tokens` takes it.

    Returns:
        per word that has phonemes, its phonemes and the punctuation after it;
        the words themselves; and the punctuation of a text without words
    """
    marked = None
    if language == "ru":
        # a stress the writer set ("к+ошка") is taken out of what is read
        text, marked = split_written_stress(text)
    out = frontends.g2p(language)(text)
    words: List[Tuple[List[str], str]] = [(list(phones), "") for phones in out.phones]
    for mark, position in out.punct:
        if 1 <= position <= len(words):
            phones, symbols = words[position - 1]
            words[position - 1] = (phones, symbols + mark)
    if marked is not None:
        spoken = [phones for phones, _ in words]
        forms = merge_forms(
            spoken,
            written_forms(marked, list(out.words)),
            frontends.russian_stress(out.text, out.words),
        )
        stressed = mark_stress(spoken, forms)
        words = [(phones, symbols) for phones, (_, symbols) in zip(stressed, words)]
    carry = ""
    if not words:
        # a chunk of a text stream that is punctuation alone: the front end drops a
        # mark no word stands before
        from voxtream.utils.text.multilingual import normalize_text

        kept = normalize_text(text, language, strip_edges=False)
        carry = "".join(ch for ch in kept if ch in PUNCT_TOKENS)
    return words, list(out.words), carry


def stream_chunk_words(
    text: str, language: str, frontends: LanguageFrontends, before: str = ""
) -> Tuple[List[Tuple[List[str], str]], List[str], str]:
    """
    `frontend_words` of a chunk of a text stream, read in a context.

    A word read on its own is not the word of a sentence: a Russian "в" is the name of
    the letter, a Spanish "b" after a vowel is another sound, a function word gets a
    stress. The text that follows a chunk is not there yet, so the chunk is read
    between the word sent before it (`before`, the text of the stream so far) and its
    own last word once more, and the phonemes of those two are left out. Of the words
    of FLEURS-R sentences in 64 languages, 89.7% are read alone as in their sentence,
    97.0% this way.

    Only the phonemes are taken from that reading: the punctuation of the chunk is
    its own (a full stop before the repeated word reads as that of an abbreviation).
    A chunk whose words cannot be counted off in that reading is read alone.
    """
    alone = frontend_words(text, language, frontends)
    pieces = text.split()
    count = len(alone[0])
    if not count or not pieces:
        return alone

    def num_words(piece: str) -> int:
        if language == "ru":
            piece = split_written_stress(piece)[0]
        return len(frontends.g2p(language)(piece).phones)

    left, right = before.split()[-1:], pieces[-1:]
    start = num_words(left[0]) if left else 0
    words, plain, _ = frontend_words(
        " ".join(left + [text] + right), language, frontends
    )
    if len(words) != start + count + num_words(right[0]):
        return alone
    words = [
        (phones, symbols)
        for (phones, _), (_, symbols) in zip(words[start : start + count], alone[0])
    ]
    return words, alone[1], ""


# ---------------------------------------------------------------------------
# A text that switches language
# ---------------------------------------------------------------------------

# A text that switches language: its pieces in order, each with its language
# (`LanguageDetection.spans`); None is the language a model speaks by default
Pieces = List[Tuple[Optional[str], str]]
# A text as the generator takes it: of the language of the stream, or in pieces. A
# chunk of a text stream is a text or one piece.
Text = Union[str, Tuple[Optional[str], str], Pieces]

# the punctuation after a piece belongs to the last word of the piece
_LEADING_PUNCT_RE = re.compile(r"\s*[.,!?;:…。，、！？；：،؛۔।]+")


def text_pieces(
    text: Text, language: Optional[str], model_languages: Sequence[str]
) -> Pieces:
    """
    The pieces of a text, each with its language as the model knows it.

        [("ru", "на матч "), ("en", "Golden State Warriors"), ("ru", ", а сегодня")]
        -> [("ru", "на матч "), ("en", "Golden State Warriors,"), ("ru", " а сегодня")]

    A string is one piece of `language`. The punctuation that opens a piece is that of
    the last word of the piece before it, so it goes with that piece; neighbours of one
    language are joined and empty pieces dropped.

    Raises:
        ValueError: a piece of a language the model does not have
    """
    if isinstance(text, str):
        return [(language, text)] if text.strip() else []
    if isinstance(text, tuple):
        text = [text]
    out: Pieces = []
    for code, piece in text:
        try:
            code = resolve_language(code, model_languages)
        except ValueError as error:
            raise ValueError(
                f'the piece "{piece.strip()}" of the text: {error}'
            ) from None
        lead = _LEADING_PUNCT_RE.match(piece)
        if lead and out and out[-1][0] != code:
            out[-1] = (out[-1][0], out[-1][1].rstrip() + lead[0].strip())
            piece = piece[lead.end() :]
        if not piece.strip():
            continue
        if out and out[-1][0] == code:
            out[-1] = (code, out[-1][1] + piece)
        else:
            out.append((code, piece))
    return out


def plain_text(text: Text) -> str:
    """The words of a text, without the languages of its pieces."""
    if isinstance(text, str):
        return text
    if isinstance(text, tuple):
        return text[1]
    return "".join(piece for _, piece in text)


@dataclass
class SpokenWord:
    """A word of a text as it is spoken: its phonemes, the punctuation after it, the
    word as it is shown and the language that read it. Punctuation that stands alone
    has no phonemes."""

    phones: List[str]
    symbols: str
    text: str
    language: str


def spoken_words(
    pieces: Pieces,
    config: SpeechGeneratorConfig,
    phonemizer,
    frontends: "LanguageFrontends",
    normalize: bool = True,
    full_streaming: bool = False,
    stream_text: str = "",
    stream_language: Optional[str] = None,
) -> List[SpokenWord]:
    """
    The words of a text that switches language (`text_pieces`), every piece read by
    its own language: English as the English model reads it, any other one by its
    front end, as `text_to_phone_tokens` reads a text of one language.

    A piece is not a sentence: another language follows it, and a word read last is
    not the word before a word to come (a Russian "в" alone is the name of the
    letter). A piece that is followed by another is therefore read the way a chunk of
    a text stream is: an English one with `config.text_context` after it, any other
    one with its own last word once more (`stream_chunk_words`). The last piece of a
    text is read as it stands. With `full_streaming` the text is itself a chunk of a
    stream and every piece is read that way; the first one after `stream_text`, the
    chunk before it, if that was of the same language (`stream_language`).
    """
    words: List[SpokenWord] = []
    for index, (code, piece) in enumerate(pieces):
        last = index == len(pieces) - 1
        if code == ENGLISH:
            read = _espeak_words(
                piece,
                config,
                phonemizer,
                normalize,
                "en-us",
                full_streaming or not last,
            )
            shown = (english_normalizer(piece) if normalize else piece).split()
            for k, (phones, symbols) in enumerate(read):
                name = shown[k] if k < len(shown) else "".join(phones) + symbols
                words.append(SpokenWord(phones, symbols, name, code))
            continue
        if full_streaming:
            before = stream_text if index == 0 and stream_language == code else ""
            read, plain, carry = stream_chunk_words(piece, code, frontends, before)
        elif last:
            read, plain, carry = frontend_words(piece, code, frontends)
        else:
            read, plain, carry = stream_chunk_words(piece, code, frontends)
        for (phones, symbols), word in zip(read, plain, strict=True):
            words.append(SpokenWord(phones, symbols, word + symbols, code))
        if carry:
            words.append(SpokenWord([], carry, carry, code))
    return words


def language_tokens(
    words: List[SpokenWord], vocab: PhonemeVocab
) -> Tuple[np.ndarray, str, List[str]]:
    """
    The tokens of the words of `spoken_words`, as `text_to_phone_tokens` builds them,
    and the language of every row.

    Returns:
        `[n_phonemes, streams]` tokens; the punctuation that stood before the first
        phoneme and found none to ride on; and the language of each row
    """
    rows: List[List[int]] = []
    languages: List[str] = []
    carry = ""
    for word in words:
        if not word.phones:
            # punctuation alone: it belongs to the phoneme before it
            if rows:
                rows[-1][PUNCT_STREAM] = (
                    punct_token(word.symbols) or rows[-1][PUNCT_STREAM]
                )
                rows[-1][EOW_STREAM] = EOW_SET
            else:
                carry += word.symbols
            continue
        for phone in word.phones:
            rows.append(vocab.row(phone))
            languages.append(word.language)
        rows[-1][PUNCT_STREAM] = punct_token(word.symbols)
        rows[-1][EOW_STREAM] = EOW_SET
    tokens = np.asarray(rows, dtype=np.int64).reshape(-1, vocab.num_streams)
    return tokens, carry, languages


def read_text(
    text: Text, ctx: GenerationContext, full_streaming: bool = False
) -> Tuple[np.ndarray, str, Optional[List[str]]]:
    """
    The tokens of a text, or of a chunk of a text stream, for the stream `ctx` is on.

    A text of a multilingual model with a piece of another language than that of the
    stream is read piece by piece (`spoken_words`); any other text as one
    (`text_to_phone_tokens`).

    Returns:
        `[n_phonemes, streams]` tokens; the punctuation that found no phoneme to ride
        on; and the language of every row, None if all are of the language of the
        stream
    """
    pieces = (
        text_pieces(text, ctx.language, ctx.languages)
        if ctx.language is not None
        else []
    )
    if all(code == ctx.language for code, _ in pieces):
        text = plain_text(text)
        tokens, carry = text_to_phone_tokens(
            text=text,
            config=ctx.config,
            vocab=ctx.vocab,
            phonemizer=ctx.phonemizer,
            full_streaming=full_streaming,
            **ctx.language_kwargs(),
            **(
                dict(stream_text=ctx.stream_text)
                if full_streaming
                and ctx.language is not None
                and ctx.stream_text_language in (None, ctx.language)
                else {}
            ),
        )
        if full_streaming and text.split():
            ctx.stream_text, ctx.stream_text_language = text, ctx.language
        return tokens, carry, None

    words = spoken_words(
        pieces,
        ctx.config,
        ctx.phonemizer,
        ctx.frontends,
        full_streaming=full_streaming,
        stream_text=ctx.stream_text,
        stream_language=ctx.stream_text_language,
    )
    if full_streaming:
        # what the next chunk is read after: the last piece, and its language
        ctx.stream_text_language, ctx.stream_text = pieces[-1]
    return language_tokens(words, ctx.vocab)


@dataclass
class WordPhoneSpan:
    text: str
    start: int
    end: int


@dataclass
class TextProgressMetadata:
    words: List[WordPhoneSpan]
    phones: List[str]
    vowel_prefix: List[int]


def is_vowel_phone(phone: str) -> bool:
    """Approximate whether an IPA phoneme contains a vowel nucleus."""
    return any(ch in VOWEL_PHONEME_SYMBOLS for ch in phone.lower())


def build_text_progress_metadata(
    text: Text,
    config: SpeechGeneratorConfig,
    phonemizer,
    normalize: bool = True,
    language: str = "en-us",
    max_phone_tokens: int | None = None,
    frontends: Optional[LanguageFrontends] = None,
    languages: Sequence[str] = (),
) -> TextProgressMetadata:
    """
    Build word spans and vowel counts in phoneme-token coordinates.

    With `frontends`, `language` is a language of a multilingual model
    (`resolve_language`) and any but English is read by its front end. With the
    `languages` of that model as well, a text that switches language (`text_pieces`)
    is read as the generator reads it.
    """
    punct_symbols = tuple(PUNCT_TOKENS)
    pieces = text_pieces(text, language, languages) if frontends and languages else []
    if len({code for code, _ in pieces}) == 1:
        language = pieces[0][0]  # one language, whichever the pieces name
    text = plain_text(text)
    if len({code for code, _ in pieces}) > 1:
        switched = spoken_words(pieces, config, phonemizer, frontends, normalize)
        # punctuation that stands alone has no row of its own
        switched = [word for word in switched if word.phones]
        groups = [word.phones for word in switched]
        display_words = [word.text for word in switched]
        phoneme_words = display_words
    elif frontends is not None and language != ENGLISH:
        spoken, plain, _ = frontend_words(text, language, frontends)
        groups = [word_phones for word_phones, _ in spoken]
        display_words = [
            word + symbols for word, (_, symbols) in zip(plain, spoken, strict=True)
        ]
        phoneme_words = display_words
    else:
        if frontends is not None:
            language = "en-us"
        if normalize:
            text = english_normalizer(text)

        display_words = text.split()
        phonemes = phonemizer.phonemize(text, language=language)
        phoneme_words = phonemes.split()
        groups = []
        for phoneme_word in phoneme_words:
            word_phones = [ph for ph in phoneme_word.split("|") if ph]
            if word_phones and word_phones[-1].endswith(punct_symbols):
                phone = word_phones.pop()
                if phone[:-1]:
                    word_phones.append(phone[:-1])
            groups.append(word_phones)

    phones: List[str] = []
    words: List[WordPhoneSpan] = []
    truncated = False

    for idx, (phoneme_word, word_phones) in enumerate(
        zip(phoneme_words, groups, strict=True)
    ):
        start = len(phones)
        for ph in word_phones:
            phones.append(ph)
            if max_phone_tokens is not None and len(phones) >= max_phone_tokens:
                truncated = True
                break

        end = len(phones)
        display_word = display_words[idx] if idx < len(display_words) else phoneme_word
        words.append(WordPhoneSpan(text=display_word, start=start, end=end))

        if max_phone_tokens is not None and len(phones) >= max_phone_tokens:
            break

    if not truncated and len(display_words) > len(words):
        for word in display_words[len(words) :]:
            words.append(WordPhoneSpan(text=word, start=len(phones), end=len(phones)))

    vowel_prefix = [0]
    for phone in phones:
        vowel_prefix.append(vowel_prefix[-1] + int(is_vowel_phone(phone)))

    return TextProgressMetadata(words=words, phones=phones, vowel_prefix=vowel_prefix)


def text_to_phone_tokens(
    text: str,
    config: SpeechGeneratorConfig,
    vocab: PhonemeVocab,
    phonemizer,
    normalize: bool = True,
    return_phonemes: bool = False,
    language: str = "en-us",
    full_streaming: bool = False,
    stress_words: Optional[List[str]] = None,
    frontends: Optional[LanguageFrontends] = None,
    stream_text: str = "",
):
    """
    Encode text as `[n_phonemes, streams]` tokens: root, prefix, suffix, punctuation
    and end of word, and the tone and the marks if the vocabulary has them.

    Without `frontends` the text is normalized as English and read by `phonemizer` with
    the espeak-ng voice `language`. With them `language` is a language of a
    multilingual model (`resolve_language`): English is read as without them, with the voice
    "en-us", and every other language by its front end of the data pipeline, which
    normalizes the text itself. A chunk of a text stream (`full_streaming`) is read
    after the last word of `stream_text`, the text of the stream before it
    (`stream_chunk_words`), where an English one gets `config.text_context`.

    Russian (`language` "ru") has a stress token of its own. `stress_words` are the
    words of the text as RUAccent stressed them ("зам+ок"), one per word that has
    phonemes: the token goes where RUAccent put the stress. Without them it goes where
    espeak-ng put its primary stress (`ru.stress.mark_stress`). The front end of
    Russian asks RUAccent itself.

    Punctuation is not a token of its own: it rides on the last phoneme of the word it
    follows, together with the end-of-word mark, so the sequence stays one row per
    phoneme and the frame pointer indexes it directly.

    Returns the `[n_phonemes, streams]` tokens and the punctuation that found no phoneme to
    ride on, which happens when a stream chunk is punctuation alone (", " between two
    word chunks): it belongs to the last phoneme of the chunk before it.
    """
    carry = ""
    if frontends is not None and language != ENGLISH:
        if full_streaming:
            words, _, carry = stream_chunk_words(text, language, frontends, stream_text)
        else:
            words, _, carry = frontend_words(text, language, frontends)
    else:
        if frontends is not None:
            language = "en-us"
        words = _espeak_words(
            text, config, phonemizer, normalize, language, full_streaming
        )
        if language.split("-")[0] == "ru":
            spoken = [k for k, (word_phones, _) in enumerate(words) if word_phones]
            marked = mark_stress([words[k][0] for k in spoken], stress_words)
            for k, word_phones in zip(spoken, marked):
                words[k] = (word_phones, words[k][1])

    rows: List[List[int]] = []
    phones: List[str] = []
    for word_phones, symbols in words:
        if not word_phones:
            # nothing but punctuation; it belongs to the phoneme before it
            carry += symbols
            continue

        for ph in word_phones:
            rows.append(vocab.row(ph))
            phones.append(ph)
        rows[-1][PUNCT_STREAM] = punct_token(symbols)
        rows[-1][EOW_STREAM] = EOW_SET

    if carry and rows:
        rows[-1][PUNCT_STREAM] = punct_token(carry)
        rows[-1][EOW_STREAM] = EOW_SET
        carry = ""

    tokens = np.asarray(rows, dtype=np.int64).reshape(-1, vocab.num_streams)
    return (tokens, carry, phones) if return_phonemes else (tokens, carry)


def _espeak_words(
    text: str,
    config: SpeechGeneratorConfig,
    phonemizer,
    normalize: bool,
    language: str,
    full_streaming: bool,
) -> List[Tuple[List[str], str]]:
    """
    The phonemes of every word of a text read by `phonemizer` and the punctuation after
    it; no phonemes where the punctuation stands alone.
    """
    if normalize:
        # a stream chunk keeps the pauses at its edges ("Wait" / "-" / "what")
        text = english_normalizer(text, strip_edges=not full_streaming)

    if full_streaming:
        text += config.text_context

    phonemes = phonemizer.phonemize(text, language=language)

    if full_streaming:
        phonemes = phonemes[: -config.text_context_length]

    words: List[Tuple[List[str], str]] = []
    for word in phonemes.split():
        word_phones = [ph for ph in word.split("|") if ph]
        if not word_phones:
            continue

        # espeak hangs the punctuation off the last phoneme of the word ("n." , "n?!")
        symbols, last = "", word_phones[-1]
        while last and last[-1] in PUNCT_TOKENS:
            symbols = last[-1] + symbols
            last = last[:-1]
        if symbols:
            word_phones.pop()
            if last:
                word_phones.append(last)
        words.append((word_phones, symbols))
    return words


def special_rows(roots: List[int], num_streams: int = NUM_STREAMS) -> np.ndarray:
    """`[n, streams]` rows for BOS/EOS/PROMPT, PAD on every attribute stream."""
    rows = np.zeros((len(roots), num_streams), dtype=np.int64)
    rows[:, 0] = roots
    return rows


def _as_batch(tokens: np.ndarray, ctx: GenerationContext) -> torch.Tensor:
    """`[1, L, streams]`, with an all-UNK copy alongside it when CFG is on."""

    def to_tensor(rows):
        return (
            torch.from_numpy(rows).unsqueeze(0).to(dtype=torch.int64, device=ctx.device)
        )

    batch = to_tensor(tokens)
    if ctx.config.cfg_gamma is not None:
        unknown = special_rows([ROOT_UNK] * len(tokens), tokens.shape[1])
        batch = torch.cat([batch, to_tensor(unknown)])
    return batch


def prepare_non_streaming_text(
    text: Text,
    prompt_phone_tokens: torch.Tensor,
    prompt_len: int,
    ctx: GenerationContext,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Prepare phone embeddings for non-streaming mode."""
    tokens, _, languages = read_text(text, ctx)

    # one row is reserved for the [EOS] appended below
    max_len = ctx.config.max_phone_tokens - prompt_phone_tokens.shape[1] - 1
    if len(tokens) > max_len:
        ctx.logger.warning(
            f"Input text exceeds max_phone_tokens ({ctx.config.max_phone_tokens}); trimming."
        )
        tokens = tokens[:max_len]
    if languages is not None and ctx.set_row_languages is not None:
        # a text that switches language: the rows of each word, before any is encoded
        ctx.set_row_languages(prompt_phone_tokens.shape[1], languages[:max_len])

    # the pointer holds the last phoneme through the closing release and then steps onto
    # [EOS], which is where training leaves it and where generation ends
    tokens = np.concatenate([tokens, special_rows([ROOT_EOS], tokens.shape[1])])
    phone_tokens = torch.cat([prompt_phone_tokens, _as_batch(tokens, ctx)], dim=1)

    # the pointer starts at the end of the prompt and the whole text is already there
    phone_emb = ctx.extract_phone_embeddings(
        phone_tokens, prompt_len=prompt_len, look_ahead_phones=len(tokens)
    )
    # stop once the pointer would step off the last phoneme onto [EOS]
    phone_seq_len = phone_emb.shape[1] - 1

    return phone_tokens, phone_emb, phone_seq_len


def prepare_streaming_text(
    text_gen: Generator[str | Tuple[str, str] | None, None, None],
    phone_tokens: torch.Tensor,
    empty_text_stream: bool,
    prompt_len: int,
    pointer: int,
    ctx: GenerationContext,
) -> tuple[torch.Tensor, torch.Tensor, int, bool] | None:
    """
    Fetch next text chunk from generator and update phone tokens/embeddings.

    `pointer` is the phoneme row the frame loop has reached. What lies between it and the
    end of the sequence is the look-ahead the phoneme transformer can actually use, and
    the mask is chosen to match: at the head of a stream that is only a few phonemes, so
    the first frame does not wait for text that would only be encoded against a sequence
    about to grow. That is the full-sequence encoder (`phone_kv_cache: false`); the
    KV-cached one encodes the new rows under the largest mask and re-encodes the rows
    near the end as more text arrives.
    """
    try:
        text_chunk = next(text_gen)
        if text_chunk is None:
            return None
    except StopIteration:
        empty_text_stream = True

    carry = ""
    languages = None
    if empty_text_stream:
        tokens = special_rows([ROOT_EOS], ctx.vocab.num_streams)
    else:
        tokens, carry, languages = read_text(text_chunk, ctx, full_streaming=True)
    # the chunk was punctuation alone: hang it on the phoneme already sent, unless all
    # that has been sent is the prompt, whose masked rows carry nothing
    if carry and phone_tokens[0, -1, 0].item() >= NUM_ROOT_SPECIAL:
        phone_tokens = phone_tokens.clone()
        phone_tokens[:, -1, PUNCT_STREAM] = punct_token(carry)
        phone_tokens[:, -1, EOW_STREAM] = EOW_SET

    max_len = ctx.config.max_phone_tokens - phone_tokens.shape[1]
    if len(tokens) > max_len and not empty_text_stream:
        ctx.logger.warning(
            f"Input text stream is too long; trimming to fit max_phone_tokens ({ctx.config.max_phone_tokens})."
        )
        tokens = np.concatenate(
            [
                tokens[: max(max_len - 1, 0)],
                special_rows([ROOT_EOS], tokens.shape[1]),
            ]
        )
        languages = languages[: max(max_len - 1, 0)] if languages else languages
        empty_text_stream = True

    if languages is not None and ctx.set_row_languages is not None:
        ctx.set_row_languages(phone_tokens.shape[1], languages)
    phone_tokens = torch.cat([phone_tokens, _as_batch(tokens, ctx)], dim=1)

    phone_seq_len = phone_tokens.shape[1]
    if empty_text_stream:
        phone_seq_len -= 1
    phone_emb = ctx.extract_phone_embeddings(
        phone_tokens,
        prompt_len=prompt_len,
        look_ahead_phones=max(0, phone_seq_len - int(pointer)),
    )

    return phone_tokens, phone_emb, phone_seq_len, empty_text_stream
