from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Protocol, Sequence

import torch

from voxtream.config import SpeechGeneratorConfig
from voxtream.utils.dataset.phoneme_vocab import PhonemeVocab

if TYPE_CHECKING:
    from voxtream.utils.generator.flat_text import FlatPhonemeVocab


class PhonemeEmbeddingExtractor(Protocol):
    def __call__(
        self,
        phone_tokens: torch.Tensor,
        input_pos: torch.Tensor | None = ...,
        phoneme_embedding_indices: torch.Tensor | None = ...,
        prompt_len: int | None = ...,
        look_ahead_phones: int | None = ...,
        punct_del_indices: torch.Tensor | None = ...,
    ) -> torch.Tensor: ...


@dataclass
class GenerationContext:
    config: SpeechGeneratorConfig
    logger: Any
    device: str
    dtype: torch.dtype
    batch_size: int
    extract_phone_embeddings: PhonemeEmbeddingExtractor
    phonemizer: Any
    vocab: "PhonemeVocab | FlatPhonemeVocab"
    phoneme_index_map: Dict
    mimi_prompt: Any
    spk_enc: Any
    sidon_se: Any
    vad: Any
    # A multilingual model: the front ends of its languages (`LanguageFrontends`) and
    # the language of the stream being generated, a code of `ModelConfig.languages`
    # (`resolve_language`). None for a model of English alone.
    frontends: Any = None
    language: str | None = None
    # the last chunk of the text stream that had a word: a chunk is read after it
    stream_text: str = ""
    # A text may switch language (`text_pieces`): the languages of the model, which its
    # pieces name, and what gives the rows of such words their language
    # (`Model.set_row_languages`: the first row and a language a row from there on).
    languages: Sequence[str] = ()
    set_row_languages: Optional[Callable[[int, Sequence[Optional[str]]], None]] = None
    # the language of `stream_text`
    stream_text_language: Optional[str] = None

    def start_stream(self, language: Optional[str]) -> None:
        """A new stream of text in `language`: nothing of the one before is left."""
        self.language = language
        self.stream_text = ""
        self.stream_text_language = None

    def language_kwargs(self) -> Dict[str, Any]:
        """The arguments of `text_to_phone_tokens` that say what reads the text."""
        if self.language is None:
            return {}
        return dict(language=self.language, frontends=self.frontends)

    def encode_kwargs(
        self, enhance_prompt: bool, apply_vad: bool, normalize_loudness: bool
    ) -> Dict[str, Any]:
        """The arguments of `encode_prompt_audio`."""
        kwargs = self.prompt_kwargs(enhance_prompt, apply_vad, normalize_loudness)
        del kwargs["batch_size"], kwargs["vocab"]
        return kwargs

    def prompt_kwargs(
        self, enhance_prompt: bool, apply_vad: bool, normalize_loudness: bool
    ) -> Dict[str, Any]:
        """The arguments of `prepare_prompt`."""
        return dict(
            config=self.config,
            logger=self.logger,
            device=self.device,
            dtype=self.dtype,
            batch_size=self.batch_size,
            vocab=self.vocab,
            mimi_prompt=self.mimi_prompt,
            spk_enc=self.spk_enc,
            sidon_se=self.sidon_se,
            vad=self.vad,
            enhance_prompt=enhance_prompt,
            apply_vad=apply_vad,
            normalize_loudness=normalize_loudness,
        )


@dataclass
class FrameState:
    phone_emb_indices: torch.Tensor
    phone_emb_max_idx: int
    eos_idx: int
    state_counter: Dict
    # consecutive forced pointer steps, and the pointer before the first of them; see
    # `stall_kicks`
    kicks: int = 0
    stall_anchor: int = -1
    # the frame the first sound of the utterance was decoded at, None while every frame
    # so far is silent; the hold of the last phoneme is counted from it (see
    # `final_phone_hold_frames`)
    speech_onset_idx: Optional[int] = None

    def spoken_for(self, idx: int, frames: int) -> bool:
        """Whether sound began at least `frames` frames before frame `idx`."""
        return (
            self.speech_onset_idx is not None and idx - self.speech_onset_idx >= frames
        )
