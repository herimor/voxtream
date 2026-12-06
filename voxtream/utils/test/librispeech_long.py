"""
The long-form protocol of Lim et al. (arXiv:2610.19553) on LibriSpeech-Long
(https://github.com/google-deepmind/librispeech-long), which `run.py -d
librispeech-long` generates and `long_form.py` scores.

The recordings of a split of at least 30 s (dev-clean: 281 files, 15.89 h). The opening
speech up to the first sentence end past 3 s is the acoustic prompt, and the rest of
the transcript is the target text. A prompt that would run past 20 s is cut after the
last word that ends before then. The sentence ends are located by CTC forced alignment
(torchaudio MMS_FA) of the opening sentences. The rest of a long recording is absorbed
by the star token.

LibriSpeech-Long writes its transcripts in capitals; the texts are put in sentence case
(the first word of a sentence and "I" capitalised).

    python -m voxtream.utils.test.librispeech_long -r /path/to/librispeech-long

writes `meta_longform_<split>.csv` into the root and the prompts into
`prompts/<split>/<speaker>/<chapter>/<id>.flac` under it.
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
import torchaudio

SR = 16000
MIN_PROMPT_SEC = 3.0  # the training prompts are 3-10 s
MAX_PROMPT_SEC = 20.0  # `max_prompt_sec` of the generator
PAD_SEC = 0.25
# a recording longer than this is aligned on its opening only: the words up to the
# first sentence end at or after ALIGN_WORDS words, the rest of it the star token
ALIGN_SEC = 90.0
ALIGN_WORDS = 70


def sentence_case(words: list[str]) -> str:
    """The words of a transcript in capitals as a text in sentence case."""
    out, start = [], True
    for w in words:
        w = w.lower()
        if w == "i" or w.startswith("i'"):
            w = "I" + w[1:]
        if start:
            w = w[0].upper() + w[1:]
        start = w.endswith(".")
        out.append(w)
    return " ".join(out)


def sentence_ends(words: list[str]) -> list[int]:
    """The indices of the words that end a sentence, the last word always among them."""
    ends = [i for i, w in enumerate(words) if w.endswith(".")]
    if not ends or ends[-1] != len(words) - 1:
        ends.append(len(words) - 1)
    return ends


def opening_words(ends: list[int], n_words: int) -> int:
    """The number of words of the opening sentences, at least `ALIGN_WORDS` of them."""
    for i in ends:
        if i + 1 >= ALIGN_WORDS:
            return i + 1
    return n_words


def prompt_cut(
    bounds: list[tuple[float, float]], ends: list[int]
) -> tuple[int, float, float, bool]:
    """
    The prompt of a recording from the start and end (s) of its aligned words.

    Returns:
        the index of the last word of the prompt, the start and end (s) of the prompt
        audio, and whether it ends inside a sentence
    """
    n = len(bounds)
    last = next((i for i in ends if i < n and bounds[i][1] >= MIN_PROMPT_SEC), None)
    mid_sentence = last is None or bounds[last][1] > MAX_PROMPT_SEC
    if mid_sentence:
        # cut inside the sentence, on the last word ending before the cap
        last = [i for i in range(n) if bounds[i][1] <= MAX_PROMPT_SEC - PAD_SEC][-1]
    end = bounds[last][1]
    if last + 1 < n:
        end += min(PAD_SEC, 0.5 * (bounds[last + 1][0] - end))
    else:
        end += PAD_SEC
    start = max(0.0, bounds[0][0] - PAD_SEC)
    return last, start, end, mid_sentence


class Aligner:
    """CTC forced alignment of words with torchaudio MMS_FA."""

    def __init__(self, device: str):
        bundle = torchaudio.pipelines.MMS_FA
        self.device = device
        self.model = bundle.get_model(with_star=True).to(device).eval()
        self.dict = bundle.get_dict(star="*")

    @torch.inference_mode()
    def __call__(
        self, audio, words: list[str], star: bool
    ) -> list[tuple[float, float]]:
        """The start and end (s) of each of `words` (a-z and ') in `audio`; `star`:
        the audio goes on past the words."""
        toks = [self.dict[c] for w in words for c in w]
        if star:
            toks.append(self.dict["*"])
        emission, _ = self.model(torch.from_numpy(audio).unsqueeze(0).to(self.device))
        emission = torch.log_softmax(emission, dim=-1)
        ali, scores = torchaudio.functional.forced_align(
            emission,
            torch.tensor([toks], dtype=torch.int32, device=self.device),
            blank=0,
        )
        spans = torchaudio.functional.merge_tokens(ali[0], scores[0].exp())
        ratio = len(audio) / emission.size(1) / SR
        bounds, j = [], 0
        for w in words:
            s = spans[j : j + len(w)]
            j += len(w)
            bounds.append((s[0].start * ratio, s[-1].end * ratio))
        return bounds


def main(root: Path, split: str = "dev-clean", min_sec: float = 30.0, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    aligner = Aligner(device)
    durs = pd.read_csv(
        root / split / "durations.tsv", sep="\t", header=None, names=["id", "dur"]
    )
    durs = durs[durs.dur >= min_sec].sort_values("id")
    rows = []
    for rec_id, dur in durs.values:
        spk, chap, name = rec_id.split("/")
        words = (root / split / f"{rec_id}.txt").read_text().split()
        clean = [re.sub(r"[^a-z']", "", w.lower()) for w in words]
        if not all(clean):
            raise ValueError(f"{rec_id}: a word without letters")
        ends = sentence_ends(words)

        wav, sr = sf.read(root / split / f"{rec_id}.flac", dtype="float32")
        if sr != SR:
            raise ValueError(f"{rec_id}: {sr} Hz, expected {SR}")
        n_align = opening_words(ends, len(words))
        star = n_align < len(words) and len(wav) > ALIGN_SEC * SR
        audio = wav[: int(ALIGN_SEC * SR)] if star else wav
        if not star:
            n_align = len(words)
        bounds = aligner(audio, clean[:n_align], star)
        last, start, end, mid_sentence = prompt_cut(bounds, ends)

        prompt_rel = Path("prompts") / split / spk / chap / name
        out = root / prompt_rel.with_suffix(".flac")
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, wav[int(start * SR) : int(end * SR)], SR)
        rows.append(
            dict(
                path=f"{split}/{rec_id}",
                file_name=str(prompt_rel),
                text=sentence_case(words[last + 1 :]),
                prompt_text=sentence_case(words[: last + 1]),
                prompt_duration=round(end - start, 3),
                duration=float(dur),
                target_duration=round(float(dur) - end, 3),
                mid_sentence=int(mid_sentence),
            )
        )
    meta = pd.DataFrame(rows)
    meta.to_csv(root / f"meta_longform_{split}.csv", index=False)
    print(meta.describe())
    print("mid-sentence prompts:", meta.mid_sentence.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "-r", "--root", type=Path, required=True, help="LibriSpeech-Long directory"
    )
    parser.add_argument("-s", "--split", default="dev-clean")
    parser.add_argument(
        "--min-sec", type=float, default=30.0, help="Shortest recording, in seconds"
    )
    parser.add_argument(
        "--device", default=None, help="Default: cuda when available, else cpu"
    )
    args = parser.parse_args()
    main(args.root, args.split, args.min_sec, args.device)
