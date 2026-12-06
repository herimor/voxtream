"""
Silence trimming with Silero VAD, the first step every utterance goes through.

The point is to take dead air out without touching the rhythm of the speech:

  - a file in which the detector finds no speech is dropped,
  - the silence before the first and after the last speech segment is cut down to
    `edge` seconds,
  - a pause inside the utterance is left exactly as it is up to `max_pause` seconds; a
    longer one is shortened to `max_pause`, half of it kept after the speech that ends
    and half before the speech that starts, joined with a short crossfade.

The detector runs with a low threshold and no minimum on the pauses it reports, so quiet
onsets and weak syllables count as speech. That is the safe direction here: what it
calls speech is never cut, and what it calls silence is cut only where there is more of
it than the limits allow.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torchaudio

VAD_RATE = 16000


@dataclass
class TrimConfig:
    max_pause: float = 1.0  # seconds of an inner pause that are kept
    edge: float = 0.2  # seconds of silence kept before and after the speech
    threshold: float = 0.35  # speech probability that opens a segment
    min_speech: float = 0.1  # seconds; shorter bursts are not speech
    min_silence: float = 0.1  # seconds; shorter dips do not end a segment
    crossfade: float = 0.01  # seconds, at the joins of a shortened pause


@dataclass
class TrimStats:
    orig_duration: float
    duration: float
    speech: float  # seconds the detector called speech
    lead_cut: float  # seconds removed before the speech
    tail_cut: float  # seconds removed after it
    pauses_cut: int  # inner pauses that were shortened


class SilenceTrimmer:
    """Silero VAD on the CPU; build one per process, after the fork."""

    def __init__(self, config: Optional[TrimConfig] = None, onnx: bool = True):
        from silero_vad import load_silero_vad

        self.config = config or TrimConfig()
        self.model = load_silero_vad(onnx=onnx)
        self._resamplers: dict = {}

    def speech_segments(self, audio: np.ndarray, sample_rate: int) -> List[List[int]]:
        """Speech segments as `[start, end]` in samples of `audio`."""
        from silero_vad import get_speech_timestamps

        wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        if sample_rate != VAD_RATE:
            if sample_rate not in self._resamplers:
                self._resamplers[sample_rate] = torchaudio.transforms.Resample(
                    sample_rate, VAD_RATE
                )
            wav = self._resamplers[sample_rate](wav)
        cfg = self.config
        stamps = get_speech_timestamps(
            wav,
            self.model,
            sampling_rate=VAD_RATE,
            threshold=cfg.threshold,
            min_speech_duration_ms=int(cfg.min_speech * 1000),
            min_silence_duration_ms=int(cfg.min_silence * 1000),
            speech_pad_ms=0,
        )
        scale = sample_rate / VAD_RATE
        n = len(audio)
        return [
            [min(n, int(s["start"] * scale)), min(n, int(s["end"] * scale))]
            for s in stamps
        ]

    def __call__(
        self, audio: np.ndarray, sample_rate: int
    ) -> Tuple[Optional[np.ndarray], TrimStats]:
        """
        `audio` (mono float32) without its long silences, or None if it has no speech.
        """
        cfg = self.config
        n = len(audio)
        segments = self.speech_segments(audio, sample_rate)
        stats = TrimStats(n / sample_rate, 0.0, 0.0, 0.0, 0.0, 0)
        if not segments:
            return None, stats

        edge = int(cfg.edge * sample_rate)
        half = int(0.5 * cfg.max_pause * sample_rate)
        limit = int(cfg.max_pause * sample_rate)
        start = max(0, segments[0][0] - edge)
        end = min(n, segments[-1][1] + edge)

        # the stretches of the file that stay
        spans: List[Tuple[int, int]] = []
        cursor = start
        for (_, seg_end), (next_start, _) in zip(segments[:-1], segments[1:]):
            if next_start - seg_end > limit:
                spans.append((cursor, seg_end + half))
                cursor = next_start - half
        spans.append((cursor, end))

        stats.speech = sum(e - s for s, e in segments) / sample_rate
        stats.lead_cut = start / sample_rate
        stats.tail_cut = (n - end) / sample_rate
        stats.pauses_cut = len(spans) - 1

        out = audio[spans[0][0] : spans[0][1]]
        fade = int(cfg.crossfade * sample_rate)
        for s, e in spans[1:]:
            part = audio[s:e]
            k = min(fade, len(out), len(part))
            if k > 0:
                ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)
                joint = out[-k:] * (1.0 - ramp) + part[:k] * ramp
                out = np.concatenate([out[:-k], joint, part[k:]])
            else:
                out = np.concatenate([out, part])
        out = np.ascontiguousarray(out, dtype=np.float32)
        stats.duration = len(out) / sample_rate
        return out, stats
