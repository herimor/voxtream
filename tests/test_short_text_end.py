"""Short texts ("А?", "krk"): the hold of the last phoneme counts from the first sound,
and a draw that ends silent is drawn again rather than handed over as no audio."""

from types import SimpleNamespace

import numpy as np
import torch

from voxtream.generator import SpeechGenerator
from voxtream.utils.generator import flat_text
from voxtream.utils.generator.context import FrameState
from voxtream.utils.generator.runtime import (
    restart_from_stall,
    update_indices_and_tokens,
)

HOLD_FRAMES, REPEAT = 4, 25
CTX = SimpleNamespace(
    batch_size=1,
    phoneme_index_map={"0": [0, 1], "1": [0, 2], "2": [1, 1], "3": [1, 2]},
    config=SimpleNamespace(
        final_phone_hold_frames=HOLD_FRAMES,
        frame_repeat_counter=REPEAT,
        num_phones_per_frame=2,
    ),
)
HOLD, STEP = torch.tensor(0), torch.tensor(2)
FRAME = torch.zeros(1, 4, dtype=torch.int64)
# a text of one phoneme after the prompt: row 126, `[EOS]` at 127
LAST, SEQ_LEN, MAX_ROW = 126, 127, 127


def on_last_row(onset=None) -> FrameState:
    return FrameState(
        phone_emb_indices=torch.tensor([[[LAST, LAST]]]),
        phone_emb_max_idx=LAST,
        eos_idx=10_000,
        state_counter={},
        speech_onset_idx=onset,
    )


def hold_until_step(state: FrameState, sound_at=None, update=update_indices_and_tokens):
    """Hold the last row frame after frame, sound starting at frame `sound_at` (as
    `_stream_once` records it); the frame the pointer was stepped off at, or None."""
    for idx in range(60):
        if sound_at is not None and idx == sound_at:
            state.speech_onset_idx = idx
        _, state = update(HOLD, FRAME, idx, SEQ_LEN, MAX_ROW, state, CTX)
        if state.phone_emb_max_idx > LAST or state.eos_idx <= idx:
            return idx
    return None


def test_silence_on_a_single_phoneme_does_not_end_the_text():
    # before: stepped off after 4 silent frames, nothing said. Now only the stall kick
    # moves it, which the retry of the opening catches long before
    assert hold_until_step(on_last_row()) == REPEAT + 1


def test_the_hold_counts_from_the_first_sound():
    # sound from frame 10: four frames of it are held before the step
    assert hold_until_step(on_last_row(), sound_at=10) == 10 + HOLD_FRAMES


def test_an_utterance_that_sounded_long_ago_ends_as_before():
    assert hold_until_step(on_last_row(onset=-100)) == HOLD_FRAMES


def test_the_onset_survives_steps_and_restarts():
    s = on_last_row(onset=3)
    _, s = update_indices_and_tokens(STEP, FRAME, 5, 200, 200, s, CTX)
    assert s.speech_onset_idx == 3
    s.stall_anchor = LAST
    assert restart_from_stall(s, CTX).speech_onset_idx == 3


def test_flat_vocabulary_waits_for_sound_too():
    def flat(*args):
        return flat_text.update_indices_and_tokens(*args)

    # the flat rule applies from the second-to-last phoneme (sil, then EOS): row 126 of
    # a sequence of 128
    def run(onset=None, sound_at=None):
        s = on_last_row(onset)
        for idx in range(60):
            if sound_at is not None and idx == sound_at:
                s.speech_onset_idx = idx
            _, s = flat(HOLD, FRAME, idx, LAST + 2, 0, s, CTX)
            if s.phone_emb_max_idx > LAST:
                return idx
        return None

    assert run(onset=-100) == HOLD_FRAMES
    assert run(sound_at=10) == 10 + HOLD_FRAMES
    assert run() == REPEAT + 1


SILENT = np.zeros(1920, dtype=np.float32)
LOUD = np.full(1920, 0.1, dtype=np.float32)


def stub_generator(draws, budget=12, attempts=3, lead_in=1):
    """A SpeechGenerator whose `_stream_once` hands out the frames of `draws` in turn
    (the last one again once they run out); `calls` counts the draws taken."""
    calls = []

    def stream_once(text, **_):
        frames = draws[min(len(calls), len(draws) - 1)]
        calls.append(text)
        for frame in frames:
            yield frame, 0.0

    gen = SimpleNamespace(
        config=SimpleNamespace(
            start_retry_frames=budget,
            start_retry_attempts=attempts,
            start_lead_in_frames=lead_in,
        ),
        logger=SimpleNamespace(debug=lambda *a, **k: None),
        languages=[],
        _stream_once=stream_once,
    )
    return gen, calls


def generate(gen, text="А?"):
    out = SpeechGenerator.generate_stream(
        gen, prompt_audio_path=None, text=text, prompt_encoding=object()
    )
    return [frame for frame, _ in out]


def test_a_draw_that_ends_silent_is_drawn_again():
    gen, calls = stub_generator([[SILENT] * 3, [SILENT, SILENT, LOUD, LOUD]])
    out = generate(gen)
    assert len(calls) == 2
    # one frame of lead-in, then the sound
    assert len(out) == 3 and not out[0].any() and out[1].any() and out[2].any()


def test_when_every_draw_is_silent_the_audio_is_still_handed_over():
    gen, calls = stub_generator([[SILENT] * 3])
    out = generate(gen)
    # three draws, then the first again, kept: the stream is not empty
    assert len(calls) == 4
    assert len(out) == 3


def test_a_draw_with_sound_is_streamed_at_once():
    gen, calls = stub_generator([[SILENT, LOUD, SILENT]])
    out = generate(gen)
    assert len(calls) == 1 and len(out) == 3
