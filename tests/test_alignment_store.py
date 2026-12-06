import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from voxtream.utils.aligner.mms import _ctc_viterbi
from voxtream.utils.dataset.pipeline.alignment_store import (
    ALIGNMENT_COLUMNS,
    AlignmentStore,
    resolve_overlaps,
    rows_to_table,
    to_legacy,
    write_table,
)
from voxtream.utils.dataset.pipeline.utterance_pipeline import make_shards
from voxtream.utils.dataset.pipeline.vad import SilenceTrimmer, TrimConfig


def _row(path, shift=0):
    return {
        "path": path,
        "text_norm": "Hello, world.",
        "word": ["Hello", "world"],
        "word_start": [20 + shift, 440 + shift],
        "word_end": [340 + shift, 810 + shift],
        "word_score": [200, 255],
        "word_nph": [4, 4],
        "phone": ["h", "ə", "l", "ˈoʊ", "w", "ˈɜː", "l", "d"],
        "phone_start": [x + shift for x in (20, 80, 140, 200, 440, 500, 620, 700)],
        "phone_end": [x + shift for x in (80, 140, 200, 340, 500, 620, 700, 810)],
        "punct": [",", "."],
        "punct_pos": [1, 2],
    }


def test_alignment_store_round_trip(tmp_path):
    schema = pa.schema(
        [("path", pa.string()), ("text_norm", pa.string())] + ALIGNMENT_COLUMNS
    )
    rows = [_row(f"a/{i}", shift=i) for i in range(50)]
    path = tmp_path / "alignment.parquet"
    write_table(rows_to_table(rows, schema), path)

    store = AlignmentStore(path)
    assert len(store) == 50
    assert store[17] == rows[17]
    assert [row["path"] for row in store] == [row["path"] for row in rows]

    legacy = to_legacy(store[0])
    assert legacy["punctuation"] == [[",", 1], [".", 2]]
    assert legacy["words"][1] == {
        "text": "world",
        "start": 0.44,
        "end": 0.81,
        "phonemes": [
            ["w", 0.44, 0.5],
            ["ˈɜː", 0.5, 0.62],
            ["l", 0.62, 0.7],
            ["d", 0.7, 0.81],
        ],
    }


def test_resolve_overlaps_meets_halfway():
    # two words of two phonemes; the second starts 60 ms before the first one ends
    starts, ends = [0, 100, 140, 300], [100, 200, 300, 400]
    assert resolve_overlaps(starts, ends, [2, 2]) == 1
    assert (starts, ends) == ([0, 100, 170, 300], [100, 170, 300, 400])
    assert resolve_overlaps(starts, ends, [2, 2]) == 0
    # a word that starts before the last phoneme of the one before it is moved up
    starts, ends = [0, 400, 100, 150], [400, 500, 150, 600]
    resolve_overlaps(starts, ends, [2, 2])
    assert (starts, ends) == ([0, 400, 400, 400], [400, 400, 400, 600])


def test_make_shards_never_cross_a_language():
    langs = ["af"] * 5 + ["de"] * 3 + ["uk"] * 4
    assert make_shards(langs, 2) == [
        (0, 2),
        (2, 4),
        (4, 5),
        (5, 7),
        (7, 8),
        (8, 10),
        (10, 12),
    ]
    assert make_shards(langs, 100) == [(0, 5), (5, 8), (8, 12)]


def test_ctc_viterbi_places_every_character():
    # 3 characters over 10 frames: each is likely on its own stretch
    T, blank = 10, 0
    log_probs = np.full((T, 5), -10.0, dtype=np.float32)
    log_probs[:, blank] = -2.0
    for char, frames in ((1, (1, 2)), (2, (4,)), (3, (7, 8))):
        for t in frames:
            log_probs[t, char] = -0.01
    path = _ctc_viterbi(log_probs, np.array([1, 2, 3], dtype=np.int32), blank)
    assert [int(np.flatnonzero(path == 2 * k + 1)[0]) for k in range(3)] == [1, 4, 7]
    # a repeated character needs a blank between its two copies
    path = _ctc_viterbi(log_probs, np.array([1, 1], dtype=np.int32), blank)
    first, second = np.flatnonzero(path == 1), np.flatnonzero(path == 3)
    assert second[0] - first[-1] >= 2
    # more characters than frames do not fit
    assert _ctc_viterbi(log_probs[:2], np.array([1, 2, 3], dtype=np.int32), 0).size == 0


class _FakeTrimmer(SilenceTrimmer):
    """`SilenceTrimmer` with the speech segments given instead of detected."""

    def __init__(self, segments, config):
        self.config = config
        self._segments = segments

    def speech_segments(self, audio, sample_rate):
        return [[int(s * sample_rate), int(e * sample_rate)] for s, e in self._segments]


def test_trimmer_cuts_edges_and_long_pauses_only():
    sr = 1000
    audio = np.arange(10 * sr, dtype=np.float32)
    config = TrimConfig(max_pause=1.0, edge=0.2, crossfade=0.0)
    # speech 2.0-3.0, a 0.5 s pause, 3.5-4.0, a 3 s pause, 7.0-8.0
    trimmer = _FakeTrimmer([(2.0, 3.0), (3.5, 4.0), (7.0, 8.0)], config)
    out, stats = trimmer(audio, sr)
    # 0.2 s edge + 2.0 s kept up to the long pause + 0.5 s of it, 0.5 s + speech + edge
    expected = np.concatenate([audio[1800:4500], audio[6500:8200]])
    assert np.array_equal(out, expected)
    assert stats.pauses_cut == 1
    assert abs(stats.lead_cut - 1.8) < 1e-6 and abs(stats.tail_cut - 1.8) < 1e-6
    assert abs(stats.duration - 4.4) < 1e-6 and abs(stats.speech - 2.5) < 1e-6

    out, stats = _FakeTrimmer([], config)(audio, sr)
    assert out is None
