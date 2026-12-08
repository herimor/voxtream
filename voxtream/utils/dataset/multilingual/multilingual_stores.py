"""
Training stores of the multilingual corpus: one store (`store.py`) per source and
language, built from the entries of `multilingual_entries.py` without any audio.

The English stores are made in three stages - a crop plan, the phoneme arrays, and the
Mimi codes of the audio of every entry laid end to end. The audio of the multilingual
corpus is gone; what is kept of an utterance is its alignment and its Mimi codes
(`alignment.parquet`, `mimi_codes.npy`). So an entry is laid out in whole frames:

  - Every utterance of an entry goes in whole, one after the other, each starting on a
    frame. The pipeline has already cut the silence around an utterance to 0.2 s and
    its pauses to 1.0 s, which is what the crop plan does for the English data.
  - The entry ends as an English one does (`emilia_crop_plan.choose_end`): at the last
    word that fits in `--target-sec` and is followed by a pause of `--min-end-pause`,
    keeping `--max-end-pause` of it. The utterance that straddles the end is cut there.
  - The codes of the entry are the codes of its utterances, frame for frame, and the
    codes of digital silence from the end of the speech to the end of the entry, which
    the dataloader masks. The encoder is causal: a frame depends on the audio before
    it. In an English store that is the previous utterance of the entry, here it is
    the start of the utterance, so the first frames after a join are encoded with less
    context than they would have had. They hold the 0.2 s of silence an utterance
    starts with.
  - Phonemes, word borders and the frame alignment are made by the code of the English
    builder (`emilia_train_arrays.assemble_entry`).

The phonemes are split by the vocabulary of many languages (`phoneme_vocab.py`, seven
streams with `--attributes-path`). A phoneme whose root the vocabulary does not have
is the unknown token, and so is a phoneme the alignment filter found too long
(`outliers` of `filter.parquet`): the utterance stays, the model is not taught a wrong
duration for the phoneme.

    python -m voxtream.utils.dataset.multilingual.multilingual_stores -d DATASETS -w WORK -o STORES \
        -v valid_phoneme_vocab.json --attributes-path valid_phoneme_attributes.json -j 8

A store is `{stores}/{source}/{lang}`, with the files of an English store and

    entries.parquet   the utterances of every entry as they were laid out: `entry`
                      (the row of the store), `order`, `part`, `row`, `dst_frame`,
                      `frames`
    meta.json         also `source`, `lang` and the hours of speech

`stores.csv` and `stores.yaml` in the stores root list them; the second is the
`dataset.datasets` block of a training config. Run `silence_tokens.py` on every store
before training. A store that is there is
skipped; `--force` builds it again, and `--groups cml-tts/de ...` names the stores to
build. `--data-time` is written into `meta.json` as `data_time`: the moment the
datasets were taken as they were, to hold against their dates later.
"""

import argparse
import csv
import errno
import json
import resource
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voxtream.utils.dataset.emilia_crop_plan import choose_end
from voxtream.utils.dataset.emilia_train_arrays import NpyWriter, assemble_entry
from voxtream.utils.dataset.multilingual.multilingual_alignment_filter import flat_list
from voxtream.utils.dataset.multilingual.multilingual_corpus import (
    SOURCE_BY_FOLDER,
    Part,
    find_parts,
    pool_map,
    single_thread,
    write_atomic,
)
from voxtream.utils.dataset.multilingual.multilingual_entries import entries_dir
from voxtream.utils.dataset.phoneme_vocab import (
    PUNCT_PAD,
    PUNCT_PRIORITY,
    ROOT_UNK,
    PhonemeVocab,
    punct_token,
)
from voxtream.utils.dataset.store import build_offsets, raise_file_limit

FRAME_MS = 80
CODEBOOKS_PER_FILE = 16
MIMI_REPO = "kyutai/moshiko-pytorch-bf16"
MIMI_WEIGHT = "tokenizer-e351c8d8-checkpoint125.safetensors"


class Settings:
    """What the layout of an entry depends on, in milliseconds and frames."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.frame_ms = FRAME_MS
        self.num_frames = round(args.target_sec * 1000 / FRAME_MS)
        # `choose_end` works in whatever unit these are in
        self.total = self.num_frames * FRAME_MS
        self.min_end_pause = round(args.min_end_pause * 1000)
        self.max_end_pause = round(args.max_end_pause * 1000)
        self.min_speech = round(args.min_speech_sec * 1000)
        self.min_phonemes = args.min_phonemes
        self.codebooks = args.codebooks


# ---------------------------------------------------------------------------
# one part, as flat arrays
# ---------------------------------------------------------------------------


def flat_numbers(column: pa.ChunkedArray) -> Tuple[np.ndarray, np.ndarray]:
    """The values of a list column of numbers and the offsets of its rows in them."""
    values, offsets, base = [], [np.zeros(1, dtype=np.int64)], 0
    for chunk in column.chunks:
        flat, own = flat_list(chunk)
        values.append(flat.to_numpy(zero_copy_only=False))
        offsets.append(own[1:] + base)
        base += len(flat)
    if not values:
        return np.zeros(0, dtype=np.int64), offsets[0]
    return np.concatenate(values), np.concatenate(offsets)


def flat_strings(column: pa.ChunkedArray) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """
    A list column of strings as numbers: the index of every value in the list of the
    distinct ones, that list, and the offsets of the rows. Chunk by chunk, since the
    strings of a large part do not fit one Arrow array.
    """
    names: Dict[str, int] = {}
    ids, offsets, base = [], [np.zeros(1, dtype=np.int64)], 0
    for chunk in column.chunks:
        flat, own = flat_list(chunk)
        coded = flat.dictionary_encode()
        remap = np.array(
            [
                names.setdefault(name, len(names))
                for name in coded.dictionary.to_pylist()
            ]
            + [0],
            dtype=np.int32,
        )
        ids.append(remap[coded.indices.to_numpy(zero_copy_only=False)])
        offsets.append(own[1:] + base)
        base += len(flat)
    if not ids:
        return np.zeros(0, dtype=np.int32), [], offsets[0]
    return np.concatenate(ids), list(names), np.concatenate(offsets)


class PartArrays:
    """
    What the layout needs of a part, read once: per phoneme its tokens and its start,
    per word its span and the punctuation after it, per utterance its frames and where
    its codes are.
    """

    def __init__(self, part: Part, work: Path, vocab: PhonemeVocab) -> None:
        meta = pq.read_table(
            part.file("metadata.parquet"), columns=["num_frames", "code_start"]
        )
        self.num_frames = meta.column("num_frames").to_numpy().astype(np.int64)
        self.code_start = meta.column("code_start").to_numpy().astype(np.int64)
        self.codes = np.load(part.file("mimi_codes.npy"), mmap_mode="r")
        self.embeddings = np.load(part.file("spk_emb.npy"), mmap_mode="r")

        table = pq.read_table(
            part.file("alignment.parquet"),
            columns=[
                "word_nph",
                "phone",
                "phone_start",
                "phone_end",
                "punct",
                "punct_pos",
            ],
        )
        rows = len(table)
        if rows != len(self.num_frames):
            raise SystemExit(f"{part.path}: alignment and metadata differ in rows")

        def column(name: str) -> Tuple[np.ndarray, np.ndarray]:
            return flat_numbers(table.column(name))

        ids, names, self.phone_offsets = flat_strings(table.column("phone"))
        token_table = np.array(
            [vocab.row(name) for name in names] + [vocab.special(ROOT_UNK)],
            dtype=np.uint8,
        )
        self.tokens = token_table[ids]
        self.unknown_roots = int((self.tokens[:, 0] == ROOT_UNK).sum())
        self.phone_start = column("phone_start")[0].astype(np.int32)
        phone_end = column("phone_end")[0].astype(np.int32)

        nph, self.word_offsets = column("word_nph")
        nph = nph.astype(np.int64)
        num_words = np.diff(self.word_offsets)
        word_utt = np.repeat(np.arange(rows), num_words)
        before = np.concatenate([[0], np.cumsum(nph)])
        first = (
            self.phone_offsets[word_utt]
            + before[:-1]
            - before[self.word_offsets[word_utt]]
        )
        total = len(self.phone_start)
        first = np.clip(first, 0, max(total - 1, 0))
        last = np.clip(first + nph - 1, 0, max(total - 1, 0))
        self.word_nph = nph
        self.word_start = self.phone_start[first] if total else first.astype(np.int32)
        self.word_end = phone_end[last] if total else first.astype(np.int32)

        # the punctuation after every word: several marks on a word, the strongest
        mark, kinds, mark_offsets = flat_strings(table.column("punct"))
        position = column("punct_pos")[0].astype(np.int64)
        mark_utt = np.repeat(np.arange(rows), np.diff(mark_offsets))
        token_of = np.array([punct_token(kind) for kind in kinds] + [0], dtype=np.uint8)
        rank_of = np.array(
            [max((PUNCT_PRIORITY.get(s, 0) for s in kind), default=0) for kind in kinds]
            + [0]
        )
        valid = (position >= 1) & (position <= num_words[mark_utt])
        word = self.word_offsets[mark_utt] + position - 1
        order = np.argsort(rank_of[mark], kind="stable")
        order = order[valid[order]]
        self.punct = np.full(len(nph), PUNCT_PAD, dtype=np.uint8)
        self.punct[word[order]] = token_of[mark[order]]  # the strongest is written last

        # phonemes that are too long become the unknown token
        self.outliers = 0
        path = part.work(work, "filter.parquet")
        if path.exists():
            index, offsets = flat_numbers(
                pq.read_table(path, columns=["outliers"]).column("outliers")
            )
            if len(offsets) - 1 != rows:
                raise SystemExit(f"{path} is not of this part")
            index = index.astype(np.int64)
            utt = np.repeat(np.arange(rows), np.diff(offsets))
            ok = index < np.diff(self.phone_offsets)[utt]
            where = self.phone_offsets[utt[ok]] + index[ok]
            self.tokens[where] = np.array(vocab.special(ROOT_UNK), dtype=np.uint8)
            self.outliers = int(len(where))


# ---------------------------------------------------------------------------
# one entry
# ---------------------------------------------------------------------------


class Layout:
    """An entry: the arrays of the store and the utterances as they were laid out."""

    def __init__(self, entry, codes, embedding, spans) -> None:
        self.entry = entry
        self.codes = codes
        self.embedding = embedding
        self.spans = spans  # (part index, row, dst_frame, frames)


def lay_out(
    members: Sequence[Tuple[int, int]],
    parts: Sequence[PartArrays],
    cfg: Settings,
    silence: np.ndarray,
) -> Optional[Layout]:
    """
    Lay the utterances `members`, as `(part index, row)`, end to end and build the
    entry; None if they do not make one.
    """
    starts, owners, tokens = [], [], []
    word_start, word_end, punct, closes = [], [], [], []
    placed: List[Tuple[int, int, int, int]] = []
    dst, num_words = 0, 0
    for part_index, row in members:
        part = parts[part_index]
        frames = int(part.num_frames[row])
        p0, p1 = part.phone_offsets[row], part.phone_offsets[row + 1]
        w0, w1 = part.word_offsets[row], part.word_offsets[row + 1]
        if frames <= 0 or p1 <= p0 or w1 <= w0:
            continue
        offset = dst * cfg.frame_ms
        starts.append(part.phone_start[p0:p1].astype(np.int64) + offset)
        owners.append(np.repeat(np.arange(w1 - w0), part.word_nph[w0:w1]) + num_words)
        tokens.append(part.tokens[p0:p1])
        word_start.append(part.word_start[w0:w1].astype(np.int64) + offset)
        word_end.append(part.word_end[w0:w1].astype(np.int64) + offset)
        punct.append(part.punct[w0:w1])
        last = np.zeros(w1 - w0, dtype=bool)
        last[-1] = True
        closes.append(last)
        placed.append((part_index, row, dst, frames))
        num_words += w1 - w0
        dst += frames
        # the kept tail of this utterance is the start of the pause after its last word
        if dst * cfg.frame_ms >= cfg.total + cfg.max_end_pause:
            break
    if not placed:
        return None

    start_ms = np.concatenate(starts)
    owner = np.concatenate(owners)
    token = np.concatenate(tokens)
    w_start, w_end = np.concatenate(word_start), np.concatenate(word_end)
    w_punct, w_close = np.concatenate(punct), np.concatenate(closes)
    if len(owner) != len(start_ms):
        return None  # words that do not add up to the phonemes of an utterance

    available = dst * cfg.frame_ms
    pauses = np.maximum(np.r_[w_start[1:], available] - w_end, 0)
    speech_end = choose_end(w_end, pauses, available, cfg)
    if speech_end < cfg.min_speech:
        return None
    num_speech = min(speech_end // cfg.frame_ms, cfg.num_frames)

    # the words past the end go, and the last one left closes its utterance
    keep_word = w_end <= speech_end
    if not keep_word.any():
        return None
    past = np.flatnonzero(~keep_word)
    if len(past):
        keep_word[past[0] :] = False
    w_close = w_close.copy()
    w_close[np.flatnonzero(keep_word)[-1]] = True
    keep_phone = keep_word[owner]
    renumber = np.cumsum(keep_word) - 1
    entry = assemble_entry(
        start_ms[keep_phone],
        renumber[owner[keep_phone]],
        np.array(token[keep_phone], dtype=np.uint8),
        w_start[keep_word],
        w_end[keep_word],
        w_punct[keep_word],
        w_close[keep_word],
        num_speech,
        cfg,
    )
    if entry is None:
        return None

    codes = np.empty((cfg.num_frames, cfg.codebooks), dtype=np.uint16)
    codes[:] = silence[: cfg.codebooks]
    spans, embeddings = [], []
    for part_index, row, at, frames in placed:
        take = min(frames, entry.num_speech_frames - at)
        if take <= 0:
            break
        part = parts[part_index]
        begin = int(part.code_start[row])
        codes[at : at + take] = part.codes[begin : begin + take, : cfg.codebooks]
        spans.append((part_index, row, at, take))
        embeddings.append(np.asarray(part.embeddings[row], dtype=np.float32))
    # the median over the utterances, skipping the zero rows the speaker encoder
    # leaves behind for audio it could not read
    stack = np.stack(embeddings)
    stack = stack[np.linalg.norm(stack, axis=1) > 0.5]
    if not len(stack):
        return None
    embedding = np.median(stack, axis=0)
    norm = np.linalg.norm(embedding)
    if not np.isfinite(norm) or norm <= 0:
        return None
    return Layout(
        entry,
        np.ascontiguousarray(codes.T),
        (embedding / norm).astype(np.float16),
        spans,
    )


# ---------------------------------------------------------------------------
# one store
# ---------------------------------------------------------------------------

PARTS: Dict[str, Part] = {}
VOCAB: Optional[PhonemeVocab] = None
CFG: Optional[Settings] = None
SILENCE: Optional[np.ndarray] = None

WORD_ARRAYS = (
    ("word_phone_start", np.uint16),
    ("word_start_frame", np.uint16),
    ("word_end_frame", np.uint16),
    ("word_pause_after", np.uint8),
    ("word_pause_before", np.uint8),
    ("word_flags", np.uint8),
)


def code_file(first_codebook: int) -> str:
    return (
        "mimi_codes.npy" if not first_codebook else f"mimi_codes_{first_codebook}.npy"
    )


def build_store(
    task: Tuple[str, str, Path, Path, bool, Optional[float]],
) -> Dict[str, Any]:
    """Build the store of one source and language; returns its line of `stores.csv`."""
    source, lang, work, stores, force, data_time = task
    vocab, cfg, silence = VOCAB, CFG, SILENCE
    assert vocab is not None and cfg is not None and silence is not None
    out = Path(stores) / source / lang
    if (out / "meta.json").exists() and not force:
        return {**json.loads((out / "meta.json").read_text()), "built": False}
    single_thread()
    started = time.time()
    plan = pq.read_table(entries_dir(work, source, lang) / "entries.parquet")
    keys = plan.column("part").combine_chunks().dictionary.to_pylist()
    part_index = plan.column("part").combine_chunks().indices.to_numpy()
    rows = plan.column("row").to_numpy()
    entry_of = plan.column("entry").to_numpy()
    try:
        arrays = [PartArrays(PARTS[key], work, vocab) for key in keys]
    except OSError as error:
        if error.errno != errno.EMFILE:
            raise
        limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        raise RuntimeError(
            f"{source}/{lang}: its {len(keys)} parts need about {2 * len(keys) + 64} "
            f"open files and this process may have {limit}; raise the limit "
            "(`ulimit -n`) and run again"
        ) from error

    tmp = out.with_name(f".{out.name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    dim = arrays[0].embeddings.shape[1] if arrays else 192
    writers = {
        "phone_tokens": NpyWriter(
            tmp / "phone_tokens.values.npy", np.uint8, (vocab.num_streams,)
        ),
        **{
            name: NpyWriter(tmp / f"{name}.values.npy", dtype)
            for name, dtype in WORD_ARRAYS
        },
        "frame_state": NpyWriter(tmp / "frame_state.npy", np.uint8, (cfg.num_frames,)),
        "num_speech_frames": NpyWriter(tmp / "num_speech_frames.npy", np.uint16),
        "spk_emb": NpyWriter(tmp / "spk_emb.npy", np.float16, (dim,)),
        "cluster_id": NpyWriter(tmp / "cluster_id.npy", np.int32),
    }
    code_writers = [
        NpyWriter(
            tmp / code_file(first),
            np.uint16,
            (min(CODEBOOKS_PER_FILE, cfg.codebooks - first), cfg.num_frames),
        )
        for first in range(0, cfg.codebooks, CODEBOOKS_PER_FILE)
    ]
    phone_lengths: List[int] = []
    word_lengths: List[int] = []
    laid: List[Tuple[int, int, int, int, int, int]] = []
    speech_frames = 0
    unknown = 0

    bounds = np.flatnonzero(np.r_[True, entry_of[1:] != entry_of[:-1], True])
    for start, stop in zip(bounds[:-1], bounds[1:]):
        members = list(zip(part_index[start:stop].tolist(), rows[start:stop].tolist()))
        layout = lay_out(members, arrays, cfg, silence)
        if layout is None:
            continue
        entry, index = layout.entry, len(phone_lengths)
        writers["phone_tokens"].append(entry.phone_tokens)
        for (name, _), values in zip(WORD_ARRAYS, entry.word_arrays):
            writers[name].append(values)
        writers["frame_state"].append(entry.frame_state[None])
        writers["num_speech_frames"].append(
            np.array([entry.num_speech_frames], dtype=np.uint16)
        )
        writers["spk_emb"].append(layout.embedding[None])
        writers["cluster_id"].append(np.array([entry_of[start]], dtype=np.int32))
        for k, writer in enumerate(code_writers):
            first = k * CODEBOOKS_PER_FILE
            writer.append(layout.codes[None, first : first + CODEBOOKS_PER_FILE])
        phone_lengths.append(len(entry.phone_tokens))
        word_lengths.append(len(entry.word_arrays[0]))
        speech_frames += entry.num_speech_frames
        unknown += int((entry.phone_tokens[:, 0] == ROOT_UNK).sum())
        for order, (part, row, at, frames) in enumerate(layout.spans):
            laid.append((index, order, part, row, at, frames))

    for writer in (*writers.values(), *code_writers):
        writer.close()
    num_entries = len(phone_lengths)
    line: Dict[str, Any] = {
        "source": source,
        "lang": lang,
        "num_entries": num_entries,
        "planned_entries": int(len(bounds) - 1),
        "hours": round(speech_frames * FRAME_MS / 3.6e6, 2),
        "num_phonemes": int(sum(phone_lengths)),
        "unknown_phonemes": unknown,
        "seconds": round(time.time() - started, 1),
    }
    if not num_entries:
        shutil.rmtree(tmp, ignore_errors=True)
        return {**line, "built": False}

    np.save(tmp / "phone_tokens.offsets.npy", build_offsets(phone_lengths))
    np.save(tmp / "words.offsets.npy", build_offsets(word_lengths))
    vocab.save(tmp / "phoneme_vocab.json")
    used = np.array(laid, dtype=np.int64)
    pq.write_table(
        pa.table(
            {
                "entry": used[:, 0].astype(np.int32),
                "order": used[:, 1].astype(np.int16),
                "part": pa.DictionaryArray.from_arrays(
                    pa.array(used[:, 2], type=pa.int32()), pa.array(keys)
                ),
                "row": used[:, 3].astype(np.int32),
                "dst_frame": used[:, 4].astype(np.int16),
                "frames": used[:, 5].astype(np.int16),
            }
        ),
        tmp / "entries.parquet",
        compression="zstd",
    )
    meta = {
        **{k: v for k, v in line.items() if k != "seconds"},
        "num_frames": cfg.num_frames,
        "mimi_tps": 1000 / FRAME_MS,
        "sample_rate": 24000,
        "phone_streams": vocab.num_streams,
        "vocab_sizes": list(vocab.vocab_sizes),
        "spk_emb_dim": int(dim),
        "num_codebooks": cfg.codebooks,
        "outlier_phonemes_in_parts": int(sum(a.outliers for a in arrays)),
    }
    if data_time is not None:
        meta["data_time"] = data_time
        meta["data_date"] = time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(data_time)
        )
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return {**line, "built": True}


# ---------------------------------------------------------------------------
# silence
# ---------------------------------------------------------------------------


def silence_codes(path: Path, codebooks: int, device: str = "cpu") -> np.ndarray:
    """
    The Mimi codes of a frame of digital silence, `[codebooks]`: what an English store
    holds after the speech of an entry. Encoded once and kept in `path`.
    """
    path = Path(path)
    if path.exists():
        codes = np.load(path)
        if len(codes) >= codebooks:
            return codes[:codebooks]
    import torch
    from huggingface_hub import hf_hub_download
    from moshi.models import loaders

    mimi = loaders.get_mimi(
        filename=hf_hub_download(repo_id=MIMI_REPO, filename=MIMI_WEIGHT),
        device=device,
        num_codebooks=codebooks,
    ).eval()
    with torch.no_grad():
        codes = mimi.encode(torch.zeros(1, 1, 24000 * 4, device=device))
    frame = codes[0, :codebooks, -1].cpu().numpy().astype(np.uint16)

    def save(tmp: Path) -> None:
        with open(tmp, "wb") as f:
            np.save(f, frame)

    write_atomic(path, save)
    return frame


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def planned(work: Path) -> List[Tuple[str, str, int]]:
    """`(source, lang, utterances)` of every entries table under the work root."""
    out = []
    for path in sorted((Path(work) / "entries").glob("*/*/entries.parquet")):
        rows = pq.ParquetFile(path).metadata.num_rows
        if rows:
            out.append((path.parent.parent.name, path.parent.name, rows))
    return out


def write_lists(stores: Path) -> List[Dict[str, Any]]:
    """`stores.csv` and `stores.yaml` of every store under the root."""
    lines = []
    for path in sorted(Path(stores).glob("*/*/meta.json")):
        meta = json.loads(path.read_text())
        lines.append(
            {
                "store": f"{path.parent.parent.name}/{path.parent.name}",
                "source": getattr(
                    SOURCE_BY_FOLDER.get(meta["source"]), "name", meta["source"]
                ),
                "lang": meta["lang"],
                "entries": meta["num_entries"],
                "hours": meta["hours"],
                "phonemes": meta["num_phonemes"],
                "unknown_phonemes": meta["unknown_phonemes"],
                "silence_tokens": (path.parent / "silence_tokens.json").exists(),
            }
        )
    if not lines:
        return lines
    with open(Path(stores) / "stores.csv", "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    with open(Path(stores) / "stores.yaml", "w", encoding="utf8") as f:
        f.write(
            "# dataset.datasets of a training config, paths under the stores root\n"
        )
        for line in lines:
            name = line["store"].replace("/", "_").replace("-", "_")
            f.write(f"{name}: {line['store']}\n")
    return lines


def load_vocab(path: Path, attributes: Optional[str] = None) -> PhonemeVocab:
    """
    The vocabulary of the stores: from the count files of `phoneme_stats.py`, or the
    `phoneme_vocab.json` a model was trained with (fine-tuning a release).
    """
    with open(path, encoding="utf8") as f:
        if "roots" in json.load(f):
            return PhonemeVocab.load(path)
    return PhonemeVocab.from_counts(
        path, attributes=Path(attributes) if attributes else None
    )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-d", "--datasets", required=True, help="datasets root")
    parser.add_argument("-w", "--work", required=True, help="work root")
    parser.add_argument("-o", "--stores", required=True, help="where the stores go")
    parser.add_argument(
        "-v",
        "--vocab-path",
        required=True,
        help="`valid_phoneme_vocab.json`, or the `phoneme_vocab.json` of a model "
        "(then without --attributes-path)",
    )
    parser.add_argument(
        "--attributes-path",
        help="`valid_phoneme_attributes.json`: the tones and marks of the vocabulary",
    )
    parser.add_argument("--sources", nargs="*", help="only these source folders")
    parser.add_argument("--langs", nargs="*", help="only these languages")
    parser.add_argument(
        "--groups", nargs="*", help="only these stores, as `source/lang`"
    )
    parser.add_argument(
        "--groups-file", help="the same, in a file: one `source/lang` a line"
    )
    parser.add_argument(
        "--data-time",
        type=float,
        help="seconds since the epoch at which the datasets were taken as they "
        "were, for `data_time` of meta.json",
    )
    parser.add_argument("-j", "--jobs", type=int, default=8)
    parser.add_argument("--target-sec", type=float, default=80.0, help="entry length")
    parser.add_argument(
        "--min-speech-sec",
        type=float,
        default=25.0,
        help="drop an entry whose speech is shorter than this",
    )
    parser.add_argument("--min-end-pause", type=float, default=0.20)
    parser.add_argument("--max-end-pause", type=float, default=0.30)
    parser.add_argument(
        "--min-phonemes",
        type=int,
        default=100,
        help="drop an entry with fewer phonemes than this",
    )
    parser.add_argument("--codebooks", type=int, default=32)
    parser.add_argument(
        "--list", action="store_true", help="only write stores.csv and stores.yaml"
    )
    parser.add_argument(
        "--force", action="store_true", help="build again what is there"
    )
    args = parser.parse_args(argv)

    stores = Path(args.stores)
    if args.list:
        print(f"{len(write_lists(stores))} stores under {stores}")
        return

    global PARTS, VOCAB, CFG, SILENCE
    raise_file_limit()  # the workers are forked: they have it too
    PARTS = {part.key: part for part in find_parts(Path(args.datasets), args.sources)}
    VOCAB = load_vocab(Path(args.vocab_path), args.attributes_path)
    CFG = Settings(args)
    stores.mkdir(parents=True, exist_ok=True)
    SILENCE = silence_codes(stores / "silence_codes.npy", args.codebooks)

    groups: Optional[set] = None
    if args.groups is not None or args.groups_file:
        groups = set(args.groups or [])
        if args.groups_file:
            groups.update(Path(args.groups_file).read_text().split())
    tasks = [
        (source, lang, Path(args.work), stores, args.force, args.data_time)
        for source, lang, _ in sorted(planned(Path(args.work)), key=lambda t: -t[2])
        if (not args.sources or source in args.sources)
        and (not args.langs or lang in args.langs)
        and (groups is None or f"{source}/{lang}" in groups)
    ]
    if not tasks:
        if groups is not None:
            print("no entries for the stores that were named: nothing to build")
            write_lists(stores)
            return
        raise SystemExit("no entries to build stores from; run multilingual_entries")
    print(
        f"{len(tasks)} stores, {CFG.num_frames} frames an entry, "
        f"{VOCAB.num_streams} phoneme streams {list(VOCAB.vocab_sizes)}"
    )
    built = [line for line in pool_map(build_store, tasks, args.jobs, "stores")]
    new = [line for line in built if line.get("built")]
    print(
        f"{len(new)} stores built: {sum(line['num_entries'] for line in new):,} entries, "
        f"{sum(line['hours'] for line in new):,.0f} h of speech"
    )
    empty = [line for line in built if not line.get("num_entries")]
    for line in empty:
        print(f"  no entry could be built for {line['source']}/{line['lang']}")
    write_lists(stores)


if __name__ == "__main__":
    main()
