"""
From audio and transcripts to everything training needs, in one pass over the audio.

The English pipeline walks a dataset once per stage and keeps the audio around between
them. For a hundred thousand hours in eighty languages the audio cannot stay, so here
every utterance is read once and everything is taken from it while it is in memory:

  loader workers (CPU)
    1. decode, mix down, resample to 24 kHz
    2. cut the long silences with Silero VAD (`vad.py`); no speech -> dropped
    3. normalize the loudness to `--lufs`
    4. normalize and phonemize the transcript (`voxtream.utils.text.g2p`)
  GPU process
    5. word alignment: Seamless for the languages it knows, the MMS aligner for the rest
    6. phoneme alignment with Clap-IPA inside the word spans (as `phoneme_align.py`)
    7. speaker embedding of the first 3 s (ReDimNet2-B3, as `emilia_speaker_encoder.py`)
    8. Mimi codes of the whole utterance

The word aligner is what loads the GPU and Clap-IPA what loads the CPU (its chunks are
cut in the loader of the stand-alone stage), so the two share a process and a card.

Input is a protocol parquet: `path` (relative, no extension), `lang` (a code of
`voxtream.utils.text.languages`), `text`, and any other columns, which are carried
through. The rows are cut into shards - at most `--shard-size` rows, never across a
language - that the GPU processes take from a queue. A shard is written as

    {out}/parts/part-00012.parquet      metadata and alignment of the utterances kept
    {out}/parts/part-00012.spk.npy      float16 [kept, 192]
    {out}/parts/part-00012.codes.npy    uint16  [frames of the shard, codebooks]
    {out}/parts/part-00012.dropped.parquet

the parquet last, so a shard that has one is complete and a rerun skips it. `--merge`
turns the parts into the dataset:

    {out}/metadata.parquet     one row per utterance kept, in protocol order
    {out}/alignment.parquet    the same rows, see `alignment_store.py`
    {out}/spk_emb.npy          float16 [rows, 192]
    {out}/mimi_codes.npy       uint16  [total frames, codebooks]; an utterance is
                               rows `code_start : code_start + num_frames`
    {out}/dropped.parquet      what was left out, and why

Every timestamp is on the timeline of the processed audio, which is the timeline of the
codes. Nothing is written back next to the audio, so the audio can be deleted once the
merge is done.

Example:
    python -m voxtream.utils.dataset.pipeline.utterance_pipeline \
        -m fleurs-r/protocol.parquet -a fleurs-r/audio --audio-suffix .wav \
        -o fleurs-r/out --aligner-root /path/to/forced-aligners-bench \
        --gpus 0,1,2,3 --procs-per-gpu 2 -nw 4
    python -m voxtream.utils.dataset.pipeline.utterance_pipeline \
        -m fleurs-r/protocol.parquet -o fleurs-r/out --merge
"""

import argparse
import contextlib
import json
import os
import queue as queue_module
import random
import re
import sys
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.multiprocessing as mp
import torchaudio
from torch.utils.data import DataLoader, Dataset

from voxtream.utils.dataset.audio import loudness_gain, measure_loudness
from voxtream.utils.dataset.paths import audio_path, check_protocol
from voxtream.utils.dataset.pipeline.alignment_store import (
    ALIGNMENT_COLUMNS,
    resolve_overlaps,
    write_table,
)
from voxtream.utils.dataset.pipeline.vad import SilenceTrimmer, TrimConfig, TrimStats

warnings.filterwarnings("ignore")

SR = 24000  # Mimi
ALIGN_SR = 16000  # the aligners and the speaker encoder
FRAME = 1920  # samples of a Mimi frame
PEAK_CEILING = 0.99
EMBEDDING_DIM = 192
MIMI_REPO = "kyutai/moshiko-pytorch-bf16"
MIMI_WEIGHT = "tokenizer-e351c8d8-checkpoint125.safetensors"
# The phoneme count of a word is stored in a byte (`word_nph`). A longer "word" is a
# transcript gone wrong - one character repeated a few hundred times, by an automatic
# transcriber - and its utterance is dropped as `long_word`.
MAX_WORD_PHONES = 255

# Clap-IPA aligns phonemes, not tones: its tokenizer has no tone letters
_TONES_RE = re.compile("[˥˦˧˨˩]+")
# a word that is not spelled out: it holds a digit, or no letter at all ("%")
_UNSPELLED_RE = re.compile(r"\d|^[\W_]+$")

# what a part adds to the protocol columns, before the alignment lists
STAT_COLUMNS = [
    ("text_norm", pa.string()),
    ("orig_duration", pa.float32()),
    ("duration", pa.float32()),
    ("speech_duration", pa.float32()),
    ("lead_cut", pa.float32()),
    ("tail_cut", pa.float32()),
    ("pauses_cut", pa.int16()),
    ("loudness", pa.float32()),
    ("peak_scaled", pa.bool_()),
    ("num_frames", pa.int32()),
    ("aligner", pa.string()),
    ("n_words_text", pa.int16()),
    ("n_words", pa.int16()),
    ("n_phones", pa.int16()),
    ("foreign", pa.int16()),
    ("unread", pa.int16()),
    ("score_mean", pa.float32()),
]


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


@dataclass
class Item:
    """An utterance out of the loader: processed audio and phonemized text."""

    row: int  # protocol row
    lang: str
    audio: Any  # float32 at SR; its length while it travels in the collated tensor
    text_norm: str
    words: List[str]
    phones: List[List[str]]
    punct: List[Tuple[str, int]]
    foreign: int
    unread: int
    stats: TrimStats
    loudness: float
    peak_scaled: bool


@dataclass
class Dropped:
    row: int
    reason: str


class UtteranceDataset(Dataset):
    """Steps 1-4 for one protocol row; everything here runs on the CPU."""

    def __init__(self, rows: List[Tuple[int, str, str, str]], args) -> None:
        self.rows = rows  # (protocol row, path, lang, text)
        self.args = args
        self._trimmer: Optional[SilenceTrimmer] = None
        self._g2p: Dict[str, Any] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _front_end(self, lang: str):
        # espeak and the VAD session are not safe to share across a fork
        if lang not in self._g2p:
            from voxtream.utils.text.g2p import build_g2p

            self._g2p[lang] = build_g2p(lang)
        return self._g2p[lang]

    def __getitem__(self, i: int):
        row, path, lang, text = self.rows[i]
        args = self.args
        try:
            audio, sr = sf.read(
                audio_path(path, args.audio_dir, args.audio_suffix),
                dtype="float32",
                always_2d=True,
            )
            audio = audio.mean(axis=1)
            if sr != SR:
                audio = torchaudio.functional.resample(
                    torch.from_numpy(audio), sr, SR
                ).numpy()
        except Exception:
            return Dropped(row, "unreadable")

        if self._trimmer is None:
            self._trimmer = SilenceTrimmer(
                TrimConfig(
                    max_pause=args.max_pause,
                    edge=args.edge,
                    threshold=args.vad_threshold,
                )
            )
        try:
            audio, stats = self._trimmer(audio, SR)
        except Exception:
            return Dropped(row, "vad_error")
        if audio is None:
            return Dropped(row, "no_speech")
        if stats.duration > args.max_duration:
            return Dropped(row, "too_long")

        loudness = measure_loudness(audio, SR)
        if loudness is None:
            return Dropped(row, "unmeasurable_loudness")
        audio = audio * np.float32(loudness_gain(loudness, args.lufs))
        peak = float(np.abs(audio).max())
        peak_scaled = peak > PEAK_CEILING
        if peak_scaled:
            audio = audio * np.float32(PEAK_CEILING / peak)

        try:
            ph = self._front_end(lang)(text)
        except Exception:
            return Dropped(row, "g2p_error")
        if not ph.words:
            return Dropped(row, "no_words")
        if max(len(phones) for phones in ph.phones) > MAX_WORD_PHONES:
            return Dropped(row, "long_word")

        return Item(
            row=row,
            lang=lang,
            audio=np.ascontiguousarray(audio, dtype=np.float32),
            text_norm=ph.text,
            words=ph.words,
            phones=ph.phones,
            punct=ph.punct,
            foreign=ph.foreign,
            unread=ph.unread,
            stats=stats,
            loudness=float(loudness),
            peak_scaled=peak_scaled,
        )


def collate(items: List[Any]) -> Tuple[List[Any], torch.Tensor]:
    """
    The audio of all items as one flat tensor, which crosses to the main process through
    shared memory instead of being pickled through the worker pipe.
    """
    audios = [item.audio for item in items if isinstance(item, Item)]
    flat = np.concatenate(audios) if audios else np.zeros(0, dtype=np.float32)
    for item in items:
        if isinstance(item, Item):
            item.audio = len(item.audio)
    return items, torch.from_numpy(flat)


def uncollate(packed: Tuple[List[Any], torch.Tensor]) -> List[Any]:
    items, flat = packed
    flat = flat.numpy()
    pos = 0
    for item in items:
        if isinstance(item, Item):
            n = item.audio
            item.audio = flat[pos : pos + n]
            pos += n
    return items


def init_loader_worker(_: int) -> None:
    torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# GPU side
# ---------------------------------------------------------------------------


class Models:
    """The models of one GPU process; the word aligners load on first use."""

    def __init__(self, args, device: str) -> None:
        from huggingface_hub import hf_hub_download
        from moshi.models import loaders

        from voxtream.utils.aligner.clap_ipa import ClapIPA
        from voxtream.utils.dataset.emilia_speaker_encoder import load_model

        self.args = args
        self.device = device
        self.clap = ClapIPA(sample_rate=ALIGN_SR)
        self.speaker = load_model(device, "none")
        mimi = loaders.get_mimi(
            filename=hf_hub_download(repo_id=MIMI_REPO, filename=MIMI_WEIGHT),
            device=device,
            num_codebooks=args.num_codebooks,
        ).eval()
        self.mimi = mimi.half() if args.mimi_half else mimi
        self.resample = torchaudio.transforms.Resample(SR, ALIGN_SR).to(device)
        self._seamless = None
        self._mms = None

    @property
    def seamless(self):
        if self._seamless is None:
            root = Path(self.args.aligner_root) / "aligners/seamless"
            sys.path.insert(0, str(root))
            sys.path.insert(0, str(root / "seamless_unity_aligner/deps"))
            from seamless_unity_aligner import SeamlessUnityAligner

            from voxtream.utils.dataset.emilia_seamless_align import _install_numba_mas

            _install_numba_mas()
            self._seamless = SeamlessUnityAligner(device=torch.device(self.device))
        return self._seamless

    @property
    def mms(self):
        if self._mms is None:
            from voxtream.utils.aligner.mms import MMSAligner

            self._mms = MMSAligner(self.device)
        return self._mms


def seamless_align(models: Models, wav: torch.Tensor, tokens: List[str], retries=3):
    """Word spans of one file from Seamless, or None when it returns other words."""
    for attempt in range(retries + 1):
        try:
            df, _ = models.seamless(audio=wav, transcript=" ".join(tokens))
            break
        except torch.OutOfMemoryError:
            # two processes on a card can both reach a long file at once
            if attempt == retries:
                return None
            torch.cuda.empty_cache()
            time.sleep((2**attempt) * (0.5 + random.random()))
        except Exception:
            return None
    if len(df) != len(tokens):
        return None
    return [(float(r.start), float(r.end), float(r.score)) for r in df.itertuples()]


def word_alignment(models: Models, group: List[Item], wavs: List[torch.Tensor]):
    """`(spans, aligner name)` per item; spans are None where no aligner placed the words."""
    from voxtream.utils.text.languages import get_language

    results: List[Tuple[Optional[list], str]] = [(None, "")] * len(group)
    for_mms: Dict[str, List[int]] = {}
    for k, (item, wav) in enumerate(zip(group, wavs)):
        language = get_language(item.lang)
        # A number in digits is spoken as words the aligner never sees. Seamless gives
        # the digits the time of a few characters and leaves the rest of the number in
        # a gap, which the phoneme aligner then cuts out as a pause; the MMS aligner has
        # a wildcard for such a word, so a transcript with one goes there.
        if language.aligner == "seamless" and not any(
            _UNSPELLED_RE.search(word) for word in item.words
        ):
            marks = {pos: mark for mark, pos in item.punct}
            tokens = [w + marks.get(i + 1, "") for i, w in enumerate(item.words)]
            spans = seamless_align(models, wav, tokens)
            if spans is not None:
                results[k] = (spans, "seamless")
                continue
        # the MMS aligner reads any script, so it is also where a Seamless miss goes
        for_mms.setdefault(language.iso3, []).append(k)

    for iso3, idx in for_mms.items():
        try:
            spans_list = models.mms.align(
                [wavs[k] for k in idx], [group[k].words for k in idx], iso3
            )
        except Exception:
            spans_list = [None] * len(idx)
        for k, spans in zip(idx, spans_list):
            results[k] = (spans, "mms")
    return results


def phoneme_alignment(
    models: Models, group: List[Item], spans_list: List[list], pads: List[float]
):
    """
    Clap-IPA inside the word spans. Returns per item the aligned words, each a tuple
    `(word index, [(start, end) per phoneme])`, in order.

    `pads` is, per item, how much of a pause between two words stays in the audio the
    aligner sees. Seamless spans cover the words, and 0.1 s around them is enough. MMS
    spans run from the first to the last character spike of a word and miss its edges;
    with 0.3 s the phoneme aligner has the room to find them, and the word boundaries of
    the two paths then agree to 0 ms in the median and 10-20 ms on average (measured on
    German and Bulgarian, where both aligners work).
    """
    from voxtream.utils.dataset.phoneme_align import (
        FileBatch,
        Word,
        align_chunks,
        assemble_chunk,
        build_chunks,
        build_tokens,
        postprocess_chunk,
    )

    args = models.args
    files = []
    index: List[List[List[int]]] = []  # item -> chunk -> word indices
    for item, spans, pad in zip(group, spans_list, pads):
        duration = len(item.audio) / SR
        words, owners = [], []
        for w, (phones, (start, end, _)) in enumerate(zip(item.phones, spans)):
            end = min(end, duration)
            if not phones or start >= duration or end <= start:
                continue
            words.append(
                Word(
                    text=item.words[w],
                    start=start,
                    end=end,
                    phones=[_TONES_RE.sub("", ph) or ph for ph in phones],
                )
            )
            owners.append(w)
        chunks, skipped = build_chunks(
            words, max_dur=args.chunk_duration, max_single=29.0, pad=pad
        )
        audios, tokens, token_owners, offsets = [], [], [], []
        chunk_index, pos = [], 0
        for chunk in chunks:
            waveform, chunk_offsets = assemble_chunk(
                item.audio,
                chunk,
                sample_rate=SR,
                pad=pad,
                target_dur=args.chunk_duration,
            )
            chunk_tokens, chunk_owners = build_tokens(chunk, "[SIL]")
            audios.append(waveform)
            offsets.append(chunk_offsets)
            tokens.append(chunk_tokens)
            token_owners.append(chunk_owners)
            # a word longer than the encoder window is not in any chunk
            ids = []
            for word in chunk:
                while words[pos] is not word:
                    pos += 1
                ids.append(owners[pos])
            chunk_index.append(ids)
        index.append(chunk_index)
        files.append(
            (
                FileBatch(
                    rel_path="",
                    out_path=Path(""),
                    duration=duration,
                    chunks=chunks,
                    audios=audios,
                    tokens=tokens,
                    owners=token_owners,
                    offsets=offsets,
                    skipped=skipped,
                ),
                SR,
            )
        )

    alignments = align_chunks(models.clap, files, args.clap_batch_size)

    results = []
    for (batch, _), times_list, chunk_index in zip(files, alignments, index):
        aligned = []
        for chunk, owners, offsets, waveform, times, ids in zip(
            batch.chunks,
            batch.owners,
            batch.offsets,
            batch.audios,
            times_list,
            chunk_index,
        ):
            out = postprocess_chunk(
                chunk=chunk,
                owners=owners,
                offsets=offsets,
                times=times,
                chunk_dur=len(waveform) / SR,
                file_dur=batch.duration,
            )
            for w, result in zip(ids, out):
                if result is not None:
                    aligned.append((w, [(ph[1], ph[2]) for ph in result["phonemes"]]))
        results.append(aligned)
    return results


@torch.no_grad()
def speaker_embeddings(models: Models, wavs: List[torch.Tensor]) -> np.ndarray:
    """Embeddings [n, 192] of the first seconds of every 16 kHz waveform, float16."""
    from voxtream.utils.dataset.emilia_speaker_encoder import encode_batch

    length = int(models.args.speaker_seconds * ALIGN_SR)
    batch = torch.zeros(len(wavs), length, device=models.device)
    for i, wav in enumerate(wavs):
        n = min(length, wav.shape[0])
        batch[i, :n] = wav[:n]
    out = []
    for start in range(0, len(wavs), 256):
        out.append(
            encode_batch(models.speaker, batch[start : start + 256], models.device)
        )
    return np.concatenate(out)


@contextlib.contextmanager
def exact_convolutions():
    """
    float32 convolutions in float32. On Ampere and later GPUs cuDNN runs them in TF32
    unless told otherwise, with 10 bits of mantissa, and which kernel it picks depends on
    the shape of the batch: the Mimi codes of an utterance then depend on what it was
    batched with (3% of them, 6% in codebooks 16-31). Without TF32 it is 0.01%.
    """
    previous = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = previous


@torch.no_grad()
def mimi_codes(models: Models, wavs: List[torch.Tensor]) -> List[np.ndarray]:
    """Codes [frames, codebooks] of every 24 kHz waveform, uint16."""
    args = models.args
    frames = [-(-wav.shape[0] // FRAME) for wav in wavs]
    order = sorted(range(len(wavs)), key=lambda i: frames[i])
    out: List[Optional[np.ndarray]] = [None] * len(wavs)
    budget = int(args.mimi_batch_seconds * SR / FRAME)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and frames[order[end]] * (end - start + 1) <= budget:
            end += 1
        idx = order[start:end]
        longest = frames[idx[-1]] * FRAME
        batch = torch.zeros(len(idx), 1, longest, device=models.device)
        for row, i in enumerate(idx):
            batch[row, 0, : wavs[i].shape[0]] = wavs[i]
        # the encoder is causal, so the zeros after an utterance do not reach its frames
        with exact_convolutions():
            codes = models.mimi.encode(batch.half() if args.mimi_half else batch)
        codes = codes[:, : args.num_codebooks].cpu().numpy()
        for row, i in enumerate(idx):
            out[i] = np.ascontiguousarray(
                codes[row, :, : frames[i]].T.astype(np.uint16)
            )
        start = end
    return out  # type: ignore[return-value]


def process_group(models: Models, group: List[Item]):
    """Steps 5-8 for a group of items. Returns `(rows, embeddings, codes, dropped)`."""
    device = models.device
    wavs24 = [torch.from_numpy(item.audio).to(device) for item in group]
    wavs16 = [models.resample(wav) for wav in wavs24]

    rows: List[Dict[str, Any]] = []
    dropped: List[Dropped] = []
    aligned_words = word_alignment(models, group, wavs16)
    ok = [k for k, (spans, _) in enumerate(aligned_words) if spans is not None]
    dropped.extend(
        Dropped(group[k].row, "word_alignment")
        for k in range(len(group))
        if aligned_words[k][0] is None
    )
    if not ok:
        return rows, np.zeros((0, EMBEDDING_DIM), np.float16), [], dropped

    phones = phoneme_alignment(
        models,
        [group[k] for k in ok],
        [aligned_words[k][0] for k in ok],
        [
            models.args.pad_mms if aligned_words[k][1] == "mms" else models.args.pad
            for k in ok
        ],
    )
    kept = []
    for k, aligned in zip(ok, phones):
        item = group[k]
        spans, aligner = aligned_words[k]
        if not aligned:
            dropped.append(Dropped(item.row, "phoneme_alignment"))
            continue
        # position of every text word among the aligned ones
        position = {w: n for n, (w, _) in enumerate(aligned)}
        before, n = [], 0
        for w in range(len(item.words)):
            before.append(n)
            n += w in position
        before.append(n)
        punct, punct_pos = [], []
        for mark, pos in item.punct:
            at = before[pos]
            # a mark whose word was lost moves to the word before it
            if at and not (punct_pos and punct_pos[-1] == at):
                punct.append(mark)
                punct_pos.append(at)
        scores = [spans[w][2] for w, _ in aligned]
        word_nph = [len(times) for _, times in aligned]
        phone_start = [int(round(s * 1000)) for _, times in aligned for s, _ in times]
        phone_end = [int(round(e * 1000)) for _, times in aligned for _, e in times]
        resolve_overlaps(phone_start, phone_end, word_nph)
        rows.append(
            dict(
                _row=item.row,
                text_norm=item.text_norm,
                orig_duration=item.stats.orig_duration,
                duration=item.stats.duration,
                speech_duration=item.stats.speech,
                lead_cut=item.stats.lead_cut,
                tail_cut=item.stats.tail_cut,
                pauses_cut=item.stats.pauses_cut,
                loudness=item.loudness,
                peak_scaled=item.peak_scaled,
                num_frames=-(-len(item.audio) // FRAME),
                aligner=aligner,
                n_words_text=len(item.words) + item.unread,
                n_words=len(aligned),
                n_phones=sum(len(times) for _, times in aligned),
                foreign=item.foreign,
                unread=item.unread,
                score_mean=float(np.mean(scores)),
                word=[item.words[w] for w, _ in aligned],
                word_start=[int(round(spans[w][0] * 1000)) for w, _ in aligned],
                word_end=[int(round(spans[w][1] * 1000)) for w, _ in aligned],
                word_score=[
                    int(round(255 * min(max(score, 0.0), 1.0))) for score in scores
                ],
                word_nph=word_nph,
                phone=[ph for w, _ in aligned for ph in item.phones[w]],
                phone_start=phone_start,
                phone_end=phone_end,
                punct=punct,
                punct_pos=punct_pos,
            )
        )
        kept.append(k)

    if not kept:
        return rows, np.zeros((0, EMBEDDING_DIM), np.float16), [], dropped
    embeddings = speaker_embeddings(models, [wavs16[k] for k in kept])
    codes = mimi_codes(models, [wavs24[k] for k in kept])
    return rows, embeddings, codes, dropped


# ---------------------------------------------------------------------------
# Shards
# ---------------------------------------------------------------------------


def part_paths(out_dir: Path, shard: int) -> Dict[str, Path]:
    stem = out_dir / "parts" / f"part-{shard:05d}"
    return {
        "table": stem.with_suffix(".parquet"),
        "spk": Path(str(stem) + ".spk.npy"),
        "codes": Path(str(stem) + ".codes.npy"),
        "dropped": Path(str(stem) + ".dropped.parquet"),
    }


def make_shards(langs: List[str], shard_size: int) -> List[Tuple[int, int]]:
    """Row ranges of at most `shard_size` rows that never cross a language."""
    shards, start = [], 0
    for i in range(1, len(langs) + 1):
        if i == len(langs) or langs[i] != langs[start] or i - start == shard_size:
            shards.append((start, i))
            start = i
    return shards


def save_array(path: Path, array: np.ndarray) -> None:
    tmp = Path(str(path) + ".tmp.npy")
    np.save(tmp, array)
    tmp.replace(path)


def write_part(
    out_dir: Path,
    shard: int,
    protocol: pa.Table,
    rows: List[Dict[str, Any]],
    embeddings: List[np.ndarray],
    codes: List[np.ndarray],
    dropped: List[Dropped],
    num_codebooks: int,
) -> None:
    paths = part_paths(out_dir, shard)
    paths["table"].parent.mkdir(parents=True, exist_ok=True)

    order = np.argsort([row["_row"] for row in rows], kind="stable")
    rows = [rows[i] for i in order]
    spk = (
        np.concatenate(embeddings)[order]
        if rows
        else np.zeros((0, EMBEDDING_DIM), np.float16)
    )
    codes = [codes[i] for i in order]
    save_array(paths["spk"], spk)
    save_array(
        paths["codes"],
        np.concatenate(codes) if codes else np.zeros((0, num_codebooks), np.uint16),
    )

    dropped = sorted(dropped, key=lambda d: d.row)
    dropped_table = protocol.take(pa.array([d.row for d in dropped], pa.int64()))
    dropped_table = dropped_table.append_column(
        "reason", pa.array([d.reason for d in dropped], pa.string())
    )
    write_table(dropped_table, paths["dropped"])

    table = protocol.take(pa.array([row["_row"] for row in rows], pa.int64()))
    for name, dtype in STAT_COLUMNS + ALIGNMENT_COLUMNS:
        table = table.append_column(
            name, pa.array([row[name] for row in rows], type=dtype)
        )
    # the table goes last: it is what says the shard is done
    write_table(table, paths["table"])


def run_shard(
    rank: int, shard: int, dataset: UtteranceDataset, models: Models, args, progress
):
    """Process one shard. Returns `(rows, embeddings, codes, dropped)`."""
    loader = DataLoader(
        dataset,
        batch_size=args.files_per_item,
        num_workers=args.num_workers,
        collate_fn=collate,
        prefetch_factor=4 if args.num_workers > 0 else None,
        worker_init_fn=init_loader_worker if args.num_workers > 0 else None,
        # this process is spawned; its workers never touch CUDA and can be forked
        multiprocessing_context="fork" if args.num_workers > 0 else None,
    )
    rows: List[Dict[str, Any]] = []
    embeddings: List[np.ndarray] = []
    codes: List[np.ndarray] = []
    dropped: List[Dropped] = []
    pending: List[Item] = []

    def flush() -> None:
        if not pending:
            return
        try:
            g_rows, g_emb, g_codes, g_dropped = process_group(models, pending)
        except Exception:
            print(
                f"[w{rank}] shard {shard}: a group of {len(pending)} failed\n"
                f"{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            g_rows, g_emb, g_codes = [], np.zeros((0, EMBEDDING_DIM), np.float16), []
            g_dropped = [Dropped(item.row, "pipeline_error") for item in pending]
            torch.cuda.empty_cache()
        rows.extend(g_rows)
        embeddings.append(g_emb)
        codes.extend(g_codes)
        dropped.extend(g_dropped)
        with progress.get_lock():
            progress[0] += len(pending)
            progress[1] += int(sum(len(item.audio) for item in pending) / SR)
            progress[2] += len(g_rows)
        pending.clear()

    for packed in loader:
        for item in uncollate(packed):
            if isinstance(item, Dropped):
                dropped.append(item)
                with progress.get_lock():
                    progress[0] += 1
            else:
                pending.append(item)
        if len(pending) >= args.group_size:
            flush()
    flush()
    return rows, embeddings, codes, dropped


def run_worker(rank: int, gpu: int, args, shards, tasks, progress) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.cuda.set_device(gpu)
    torch.set_num_threads(args.threads)
    device = f"cuda:{gpu}"
    out_dir = Path(args.out_dir)

    protocol = pq.read_table(args.meta_path)
    paths = protocol.column("path").to_pylist()
    langs = protocol.column("lang").to_pylist()
    texts = protocol.column("text").to_pylist()
    models = Models(args, device)

    while True:
        try:
            shard = tasks.get_nowait()
        except queue_module.Empty:
            break
        start, end = shards[shard]
        t0 = time.perf_counter()
        dataset = UtteranceDataset(
            [(r, paths[r], langs[r], texts[r]) for r in range(start, end)], args
        )
        rows, embeddings, codes, dropped = run_shard(
            rank, shard, dataset, models, args, progress
        )
        write_part(
            out_dir,
            shard,
            protocol,
            rows,
            embeddings,
            codes,
            dropped,
            args.num_codebooks,
        )
        hours = sum(row["duration"] for row in rows) / 3600
        el = time.perf_counter() - t0
        print(
            f"[w{rank} gpu{gpu}] shard {shard} ({langs[start]}, rows {start}-{end}): "
            f"{len(rows)} kept, {len(dropped)} dropped, {hours:.2f} h in {el:.0f} s "
            f"-> {hours * 3600 / max(el, 1e-9):.0f}xRT",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------


def merge(args, shards: List[Tuple[int, int]], langs: List[str]) -> None:
    out_dir = Path(args.out_dir)
    present = [
        s for s in range(len(shards)) if part_paths(out_dir, s)["table"].exists()
    ]
    missing = len(shards) - len(present)
    if missing and not args.allow_missing:
        raise SystemExit(
            f"{missing} of {len(shards)} shards have no part yet; run the pipeline to "
            "the end or pass --allow-missing"
        )

    tables, dropped, spk = [], [], []
    for s in present:
        paths = part_paths(out_dir, s)
        tables.append(pq.read_table(paths["table"]))
        dropped.append(pq.read_table(paths["dropped"]))
        spk.append(np.load(paths["spk"]))
    table = pa.concat_tables(tables, promote_options="default")

    # parts written before `process_group` resolved the overlaps itself
    starts = table.column("phone_start").to_pylist()
    ends = table.column("phone_end").to_pylist()
    counts = table.column("word_nph").to_pylist()
    moved = sum(resolve_overlaps(s, e, c) for s, e, c in zip(starts, ends, counts))
    if moved:
        print(f"{moved:,} word boundaries with overlapping phonemes resolved")
        for name, values in (("phone_start", starts), ("phone_end", ends)):
            table = table.set_column(
                table.schema.get_field_index(name),
                name,
                pa.array(values, type=pa.list_(pa.int32())),
            )
    num_frames = table.column("num_frames").to_numpy()
    total_frames = int(num_frames.sum())
    code_start = np.concatenate([[0], np.cumsum(num_frames)[:-1]]).astype(np.int64)

    codes = np.lib.format.open_memmap(
        out_dir / "mimi_codes.npy",
        mode="w+",
        dtype=np.uint16,
        shape=(total_frames, args.num_codebooks),
    )
    pos = 0
    for s in present:
        part = np.load(part_paths(out_dir, s)["codes"])
        codes[pos : pos + len(part)] = part
        pos += len(part)
    assert (
        pos == total_frames
    ), f"{pos} frames in the parts, {total_frames} in the tables"
    codes.flush()
    del codes

    embeddings = np.concatenate(spk)
    assert len(embeddings) == table.num_rows
    np.save(out_dir / "spk_emb.npy", embeddings)

    alignment_names = [name for name, _ in ALIGNMENT_COLUMNS]
    meta = table.drop_columns(alignment_names)
    meta = meta.append_column("code_start", pa.array(code_start, pa.int64()))
    write_table(meta, out_dir / "metadata.parquet")
    write_table(
        table.select(["path", "text_norm"] + alignment_names),
        out_dir / "alignment.parquet",
    )
    dropped_table = pa.concat_tables(dropped, promote_options="default")
    write_table(dropped_table, out_dir / "dropped.parquet")

    hours = float(np.sum(table.column("duration").to_numpy())) / 3600
    summary = {
        "utterances": table.num_rows,
        "dropped": dropped_table.num_rows,
        "hours": round(hours, 2),
        "frames": total_frames,
        "num_codebooks": args.num_codebooks,
        "frame_rate": SR / FRAME,
        "sample_rate": SR,
        "lufs": args.lufs,
        "max_pause": args.max_pause,
        "edge": args.edge,
        "vad_threshold": args.vad_threshold,
        "speaker_seconds": args.speaker_seconds,
        "speaker_encoder": "PalabraAI/redimnet2 b3 vb2+vox2+cnc2_v0 lm",
        "mimi_repo": MIMI_REPO,
        "mimi_weight": MIMI_WEIGHT,
        "mimi_dtype": "float16" if args.mimi_half else "float32",
        "mimi_tf32": False,
        "shards": len(shards),
        "shards_merged": len(present),
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-m", "--meta-path", required=True, help="protocol parquet")
    p.add_argument("-a", "--audio-dir", help="root of the audio: `{audio_dir}/{path}`")
    p.add_argument("--audio-suffix", default=".wav")
    p.add_argument("-o", "--out-dir", required=True)
    p.add_argument("--aligner-root", help="checkout that holds aligners/seamless")
    p.add_argument("--gpus", default="0", help="comma-separated GPU ids")
    p.add_argument("--procs-per-gpu", type=int, default=2)
    p.add_argument("-nw", "--num-workers", type=int, default=4, help="per process")
    p.add_argument("--threads", type=int, default=2, help="torch threads per process")
    p.add_argument("--shard-size", type=int, default=2000, help="rows per shard")
    p.add_argument(
        "--langs", default=None, help="only these languages, comma-separated"
    )
    p.add_argument("--lufs", type=float, default=-23.0)
    p.add_argument("--max-pause", type=float, default=1.0)
    p.add_argument("--edge", type=float, default=0.2)
    p.add_argument("--vad-threshold", type=float, default=0.35)
    p.add_argument("--max-duration", type=float, default=40.0, help="after trimming")
    p.add_argument("-cb", "--num-codebooks", type=int, default=32)
    p.add_argument("--mimi-half", action="store_true", help="encode in float16")
    p.add_argument("--mimi-batch-seconds", type=float, default=90.0)
    p.add_argument("--speaker-seconds", type=float, default=3.0)
    p.add_argument("--group-size", type=int, default=48, help="files per GPU pass")
    p.add_argument("--files-per-item", type=int, default=4)
    p.add_argument("--clap-batch-size", type=int, default=128)
    p.add_argument("--chunk-duration", type=float, default=5.0)
    p.add_argument(
        "--pad",
        type=float,
        default=0.1,
        help="seconds of a pause between two words the phoneme aligner sees (Seamless)",
    )
    p.add_argument("--pad-mms", type=float, default=0.3, help="the same after MMS")
    p.add_argument("--merge", action="store_true", help="merge the parts and exit")
    p.add_argument("--allow-missing", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()

    out_dir = Path(args.out_dir)
    protocol = pq.read_table(args.meta_path, columns=["path", "lang"])
    check_protocol(protocol.column("path")[0].as_py())
    langs = protocol.column("lang").to_pylist()
    shards = make_shards(langs, args.shard_size)

    (out_dir / "parts").mkdir(parents=True, exist_ok=True)
    layout = {"rows": len(langs), "shard_size": args.shard_size, "shards": shards}
    layout_path = out_dir / "shards.json"
    if layout_path.exists():
        with open(layout_path) as f:
            old = json.load(f)
        if old["rows"] != layout["rows"] or old["shards"] != [list(s) for s in shards]:
            raise SystemExit(
                f"{layout_path} was written for another protocol or shard size; the "
                "parts in this directory do not belong to this run"
            )
    else:
        with open(layout_path, "w") as f:
            json.dump(layout, f)

    if args.merge:
        merge(args, shards, langs)
        return

    if not args.audio_dir or not args.aligner_root:
        raise SystemExit("--audio-dir and --aligner-root are required to process audio")
    args.audio_dir = os.path.abspath(args.audio_dir)
    wanted = set(args.langs.split(",")) if args.langs else None
    todo = [
        s
        for s, (start, _) in enumerate(shards)
        if (wanted is None or langs[start] in wanted)
        and not part_paths(out_dir, s)["table"].exists()
    ]
    rows_todo = sum(shards[s][1] - shards[s][0] for s in todo)
    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    slots = [gpu for gpu in gpus for _ in range(args.procs_per_gpu)]
    print(
        f"{len(langs):,} rows in {len(shards)} shards; {len(todo)} to do "
        f"({rows_todo:,} rows) on {len(slots)} processes x {args.num_workers} workers",
        flush=True,
    )
    if not todo:
        return

    ctx = mp.get_context("spawn")
    tasks = ctx.Queue()
    # the big shards first, so the processes finish together
    for s in sorted(todo, key=lambda s: shards[s][0] - shards[s][1]):
        tasks.put(s)
    progress = ctx.Array("q", [0, 0, 0])  # files seen, seconds processed, rows kept
    procs = [
        ctx.Process(target=run_worker, args=(rank, gpu, args, shards, tasks, progress))
        for rank, gpu in enumerate(slots)
    ]
    for proc in procs:
        proc.start()

    t0 = time.perf_counter()
    last = t0
    while any(proc.is_alive() for proc in procs):
        time.sleep(5)
        now = time.perf_counter()
        if now - last >= args_log_interval():
            last = now
            files, seconds, kept = progress[0], progress[1], progress[2]
            print(
                f"[{(now - t0) / 60:6.1f} min] {files:,}/{rows_todo:,} files, "
                f"{kept:,} kept, {seconds / 3600:.1f} h of audio, "
                f"{seconds / max(now - t0, 1e-9):.0f}xRT",
                flush=True,
            )
    for proc in procs:
        proc.join()
    failed = [proc.exitcode for proc in procs if proc.exitcode != 0]
    left = [s for s in todo if not part_paths(out_dir, s)["table"].exists()]
    print(
        f"done in {(time.perf_counter() - t0) / 60:.1f} min: {progress[0]:,} files, "
        f"{progress[2]:,} kept, {progress[1] / 3600:.1f} h; {len(left)} shards left"
        + (f"; {len(failed)} processes failed" if failed else ""),
        flush=True,
    )
    if left:
        raise SystemExit(1)


def args_log_interval() -> float:
    """Seconds between progress lines: often on a terminal, rarely in a log file."""
    return 10.0 if sys.stdout.isatty() else 60.0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
