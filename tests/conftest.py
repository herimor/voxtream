"""
Test ordering.

The multilingual front ends load the espeak-ng of the `espeakng-loader` wheel next to
the library of the system (`_LibESpeak.bundled`). The modules that do so run
last, so the English phonemizer tests, which compare the system library against the
command-line tool, run in a process that has loaded nothing else.
"""

BUNDLED_ESPEAK_MODULES = ("test_g2p_frontends",)


def pytest_collection_modifyitems(items):
    last = [item for item in items if item.module.__name__ in BUNDLED_ESPEAK_MODULES]
    first = [
        item for item in items if item.module.__name__ not in BUNDLED_ESPEAK_MODULES
    ]
    items[:] = first + last


# ---------------------------------------------------------------------------
# a small processed corpus, for the tests of the multilingual filters and stores
# ---------------------------------------------------------------------------

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import pytest  # noqa: E402


class Corpus:
    """Writes parts in the layout of the utterance pipeline under `root`."""

    PHONE_MS = 60
    FRAME_MS = 80
    CODEBOOKS = 32
    DIM = 192

    def __init__(self, root):
        self.root = root
        self.rng = np.random.default_rng(0)
        self.voices = {}

    def voice(self, name):
        """A unit vector per speaker; its utterances are small steps away from it."""
        if name not in self.voices:
            centre = self.rng.normal(size=self.DIM)
            self.voices[name] = centre / np.linalg.norm(centre)
        vector = self.voices[name] + 0.02 * self.rng.normal(size=self.DIM)
        return vector / np.linalg.norm(vector)

    def utterance(self, lang, words, speaker="a", text=None, gaps=None, **extra):
        """
        An utterance of `words`, `(word, [phonemes])` each: 200 ms of silence, the
        phonemes 60 ms each, `gaps[i]` ms of pause after word `i`, 200 ms of silence.
        `extra` goes into the metadata (`unread`, `duration`, ...) or the alignment
        (`phone_end`, `punct`, ...).
        """
        gaps = gaps or [0] * len(words)
        at, flat, starts, ends, w_start, w_end = 200, [], [], [], [], []
        for (_, phones), gap in zip(words, gaps):
            w_start.append(at)
            for phone in phones:
                flat.append(phone)
                starts.append(at)
                at += self.PHONE_MS
                ends.append(at)
            w_end.append(at)
            at += gap
        duration = (at - (gaps[-1] if gaps else 0) + 200) / 1000
        alignment = {
            "text_norm": text or " ".join(word for word, _ in words) + ".",
            "word": [word for word, _ in words],
            "word_start": w_start,
            "word_end": w_end,
            "word_score": [200] * len(words),
            "word_nph": [len(phones) for _, phones in words],
            "phone": flat,
            "phone_start": starts,
            "phone_end": ends,
            "punct": ["."],
            "punct_pos": [len(words)],
        }
        meta = {
            "lang": lang,
            "speaker": speaker,
            "duration": duration,
            "n_words_text": len(words),
            "n_words": len(words),
            "n_phones": len(flat),
            "unread": 0,
        }
        for key, value in extra.items():
            (alignment if key in alignment else meta)[key] = value
        return meta, alignment

    def write(self, key, utterances, speaker_column="speaker"):
        """Write the part `key` (its path under the root) out of `utterance` results."""
        folder = self.root / key
        folder.mkdir(parents=True, exist_ok=True)
        metas, alignments, codes, embeddings, start = [], [], [], [], 0
        for index, (meta, alignment) in enumerate(utterances):
            frames = -(-round(meta["duration"] * 1000) // self.FRAME_MS)
            path = f"{key}/{index:05d}"
            row = {
                "path": path,
                "text_norm": alignment["text_norm"],
                "num_frames": frames,
                "code_start": start,
                **meta,
            }
            if speaker_column != "speaker":
                row[speaker_column] = row.pop("speaker")
            if speaker_column is None:
                row.pop("speaker", None)
            metas.append(row)
            alignments.append({"path": path, **alignment})
            codes.append(
                self.rng.integers(0, 2048, size=(frames, self.CODEBOOKS)).astype(
                    np.uint16
                )
            )
            embeddings.append(self.voice(meta["speaker"]).astype(np.float16))
            start += frames
        pq.write_table(pa.Table.from_pylist(metas), folder / "metadata.parquet")
        pq.write_table(pa.Table.from_pylist(alignments), folder / "alignment.parquet")
        np.save(folder / "mimi_codes.npy", np.concatenate(codes))
        np.save(folder / "spk_emb.npy", np.stack(embeddings))
        return folder


@pytest.fixture
def corpus(tmp_path):
    return Corpus(tmp_path / "datasets")
