"""
Word alignment with the MMS forced aligner, for the languages Seamless does not cover.

The model is the wav2vec 2.0 CTC aligner of MMS ("Scaling Speech Technology to 1,000+
Languages"), trained on 1,130 languages with their text romanized by uroman, so its
whole vocabulary is `a-z` and the apostrophe and it aligns any script that uroman can
romanize. The checkpoint is the `transformers` conversion `MahmoudAshraf/mms-300m-1130-
forced-aligner` of the torchaudio `MMS_FA` weights (CC-BY-NC 4.0).

A file is aligned in two steps: one batched forward pass gives the frame-wise character
log-probabilities (20 ms frames), and a Viterbi pass over the CTC lattice of the
romanized words places every character. A word with nothing to romanize - a number
written in digits, a symbol - becomes a `*` token that matches any frame at no cost
(`STAR_LOG_PROB`), so it takes the stretch between the words around it. It has to be
free: a CTC model emits blanks between its character spikes, speech or not, and a
wildcard with any price loses every frame to them.

The spans are spike to spike - a word starts at the frame of its first character and
ends after the frame of its last - so they sit inside the word rather than around it.
The phoneme aligner that runs on them keeps more of the audio between two words than it
does for Seamless (`--pad-mms` of `utterance_pipeline.py`) and finds the real edges.
"""

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from numba import njit

MMS_REPO = "MahmoudAshraf/mms-300m-1130-forced-aligner"
SAMPLE_RATE = 16000
STAR_LOG_PROB = 0.0
_KEEP_RE = re.compile(r"[^a-z']")

# (start, end, score) of a word: seconds, and the geometric mean of the probability of
# its characters over the frames they hold
Span = Tuple[float, float, float]


@njit(cache=True)
def _ctc_viterbi(log_probs: np.ndarray, targets: np.ndarray, blank: int) -> np.ndarray:
    """
    The best CTC path of `targets` through `log_probs` [T, V].

    Returns the state of every frame; state `2 * k + 1` is target `k`, the even states
    are the blanks between them. An empty array means the targets do not fit.
    """
    T = log_probs.shape[0]
    L = targets.shape[0]
    S = 2 * L + 1
    if L == 0 or T < L:
        return np.zeros(0, dtype=np.int32)

    neg = -1e30
    score = np.full(S, neg)
    back = np.zeros((T, S), dtype=np.int8)
    score[0] = log_probs[0, blank]
    score[1] = log_probs[0, targets[0]]
    for t in range(1, T):
        new = np.full(S, neg)
        # a state is reachable only if enough frames are left for what follows it
        lo = max(0, S - 2 * (T - t))
        hi = min(S, 2 * (t + 1))
        for s in range(lo, hi):
            best, step = score[s], 0
            if s > 0 and score[s - 1] > best:
                best, step = score[s - 1], 1
            if (
                s > 1
                and s % 2 == 1
                and targets[s // 2] != targets[s // 2 - 1]
                and score[s - 2] > best
            ):
                best, step = score[s - 2], 2
            if best > neg:
                emit = blank if s % 2 == 0 else targets[s // 2]
                new[s] = best + log_probs[t, emit]
                back[t, s] = step
        score = new

    s = S - 1 if score[S - 1] >= score[S - 2] else S - 2
    if score[s] <= neg:
        return np.zeros(0, dtype=np.int32)
    path = np.zeros(T, dtype=np.int32)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= back[t, s]
    return path


class MMSAligner:
    """MMS CTC forced aligner; words in, `(start, end, score)` per word out."""

    def __init__(
        self,
        device: str = "cuda",
        repo: str = MMS_REPO,
        dtype: torch.dtype = torch.float16,
        max_batch_seconds: float = 240.0,
    ):
        import uroman
        from transformers import AutoTokenizer, Wav2Vec2ForCTC

        self.device = device
        self.dtype = dtype
        self.model = Wav2Vec2ForCTC.from_pretrained(repo, dtype=dtype)
        self.model = self.model.to(device).eval()
        vocab = AutoTokenizer.from_pretrained(repo).get_vocab()
        self.vocab = {ch: i for ch, i in vocab.items() if len(ch) == 1}
        self.blank = vocab["<blank>"]
        self.star = len(vocab)  # an extra column, appended to the emissions
        self.max_batch_seconds = max_batch_seconds
        self._uroman = uroman.Uroman()
        self._romanized: Dict[Tuple[str, str], str] = {}
        # compile the lattice search before the first file
        _ctc_viterbi(np.zeros((2, 3), dtype=np.float32), np.ones(1, dtype=np.int32), 0)

    def romanize(self, word: str, lang: str) -> str:
        """`word` in the characters of the model; empty if nothing of it is left."""
        key = (word, lang)
        if key not in self._romanized:
            try:
                text = self._uroman.romanize_string(word, lcode=lang)
            except Exception:
                # uroman raises on a few strings it takes for a number ("百分之");
                # letter by letter it reads them, and what it cannot read is left out
                text = ""
                for char in word:
                    try:
                        text += self._uroman.romanize_string(char, lcode=lang)
                    except Exception:
                        pass
            self._romanized[key] = _KEEP_RE.sub("", text.lower())
        return self._romanized[key]

    @torch.inference_mode()
    def emissions(self, wavs: Sequence[torch.Tensor]) -> List[np.ndarray]:
        """
        Character log-probabilities [frames, vocab + 1] of every waveform.

        `wavs` are mono 16 kHz tensors on the device. They are batched by length, a
        batch holding at most `max_batch_seconds` of padded audio.
        """
        order = sorted(range(len(wavs)), key=lambda i: wavs[i].shape[0])
        out: List[Optional[np.ndarray]] = [None] * len(wavs)
        budget = int(self.max_batch_seconds * SAMPLE_RATE)
        start = 0
        while start < len(order):
            end = start + 1
            longest = wavs[order[start]].shape[0]
            while end < len(order):
                longest_next = wavs[order[end]].shape[0]
                if longest_next * (end - start + 1) > budget:
                    break
                longest, end = longest_next, end + 1
            idx = order[start:end]
            batch = torch.zeros(len(idx), longest, device=self.device)
            mask = torch.zeros(len(idx), longest, device=self.device, dtype=torch.long)
            for row, i in enumerate(idx):
                wav = wavs[i].float()
                # the feature extractor of the checkpoint: zero mean, unit variance
                wav = (wav - wav.mean()) / (wav.std() + 1e-7)
                batch[row, : wav.shape[0]] = wav
                mask[row, : wav.shape[0]] = 1
            logits = self.model(batch.to(self.dtype), attention_mask=mask).logits
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            star = log_probs.new_full(
                (log_probs.shape[0], log_probs.shape[1], 1), STAR_LOG_PROB
            )
            log_probs = torch.cat([log_probs, star], dim=-1).cpu().numpy()
            lengths = self.model._get_feat_extract_output_lengths(
                torch.tensor([wavs[i].shape[0] for i in idx])
            )
            for row, i in enumerate(idx):
                out[i] = log_probs[row, : int(lengths[row])]
            start = end
        return out  # type: ignore[return-value]

    def align_emissions(
        self, log_probs: np.ndarray, words: Sequence[str], lang: str, duration: float
    ) -> Optional[List[Span]]:
        """Word spans from the emissions of one file; None if the words do not fit."""
        targets: List[int] = []
        owners: List[int] = []
        for w, word in enumerate(words):
            chars = self.romanize(word, lang)
            ids = [self.vocab[ch] for ch in chars if ch in self.vocab] or [self.star]
            targets.extend(ids)
            owners.extend([w] * len(ids))
        if not targets:
            return None

        path = _ctc_viterbi(
            np.ascontiguousarray(log_probs, dtype=np.float32),
            np.asarray(targets, dtype=np.int32),
            self.blank,
        )
        if path.shape[0] == 0:
            return None

        frame = duration / log_probs.shape[0]
        first = [-1] * len(words)
        last = [-1] * len(words)
        total = [0.0] * len(words)
        count = [0] * len(words)
        for t, state in enumerate(path):
            if state % 2 == 0:
                continue
            k = state // 2
            w = owners[k]
            if first[w] < 0:
                first[w] = t
            last[w] = t
            total[w] += float(log_probs[t, targets[k]])
            count[w] += 1
        spans: List[Span] = []
        for w in range(len(words)):
            if first[w] < 0:
                return None
            spans.append(
                (
                    first[w] * frame,
                    (last[w] + 1) * frame,
                    float(np.exp(total[w] / count[w])),
                )
            )
        return spans

    def align(
        self, wavs: Sequence[torch.Tensor], words: Sequence[Sequence[str]], lang: str
    ) -> List[Optional[List[Span]]]:
        """Align a batch of files of one language (`lang` is its ISO 639-3 code)."""
        results: List[Optional[List[Span]]] = []
        for wav, log_probs, file_words in zip(wavs, self.emissions(wavs), words):
            try:
                spans = self.align_emissions(
                    log_probs, file_words, lang, wav.shape[0] / SAMPLE_RATE
                )
            except Exception:
                # one file that cannot be aligned must not take its batch with it
                spans = None
            results.append(spans)
        return results
