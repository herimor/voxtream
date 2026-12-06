"""
Check and summarize an output directory of `utterance_pipeline.py`, after `--merge`.

    python -m voxtream.utils.dataset.pipeline.utterance_check -m D/protocol.parquet -o D \
        -a D/audio --audio-suffix .flac --gpu 0

  accounting   every protocol row was either kept or dropped, once, and the rows kept
               are in protocol order
  structure    the arrays hold the rows and frames the metadata says; every alignment
               has the phonemes its words say it has, times that do not run backwards
               and that end inside the utterance
  re-encoding  with `-a`, while the audio is there: `-n` random utterances go through
               the loader and the encoders again and have to give the text, the
               duration, the codes and the speaker embedding that were stored

It writes `summary.json` (hours, losses and quality counters, in total and per language
and split) and `verify.json`, and exits with 1 if a check failed. The audio is then the
only way to find out why, and should stay.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CARDINALITY = 2048  # codes of a Mimi codebook
WORD_LISTS = ("word_start", "word_end", "word_score", "word_nph")
PHONE_LISTS = ("phone_start", "phone_end")
# what a re-encoded sample has to reach; float16 codes depend on the batch they were in
MIN_FIRST_CODEBOOK = 0.99
MIN_ALL_CODEBOOKS = {"float32": 0.97, "float16": 0.80}
MIN_COSINE = 0.98


def accounting(
    protocol_path: str, meta: pd.DataFrame, dropped: pd.DataFrame
) -> Tuple[Dict[str, int], List[str]]:
    paths = pq.read_table(protocol_path, columns=["path"]).column("path").to_pylist()
    counts = {"protocol": len(paths), "kept": len(meta), "dropped": len(dropped)}
    index = {path: row for row, path in enumerate(paths)}
    problems = []
    if len(index) != len(paths):
        problems.append(f"{len(paths) - len(index)} protocol paths repeat")
    try:
        kept = np.fromiter((index[p] for p in meta["path"]), np.int64, len(meta))
        lost = np.fromiter((index[p] for p in dropped["path"]), np.int64, len(dropped))
    except KeyError as exc:
        return counts, problems + [f"{exc} is not a path of the protocol"]
    seen = np.bincount(np.concatenate([kept, lost]), minlength=len(paths))
    if (seen != 1).any():
        problems.append(
            f"{int((seen == 0).sum())} protocol rows are neither kept nor dropped and "
            f"{int((seen > 1).sum())} are there more than once"
        )
    if len(kept) > 1 and (np.diff(kept) <= 0).any():
        problems.append("the rows kept are not in protocol order")
    return counts, problems


def flat(column: pa.Array) -> Tuple[np.ndarray, np.ndarray]:
    """The values of a list column of a batch and the offset of every row in them."""
    offsets = column.offsets.to_numpy()
    values = column.values.slice(offsets[0], offsets[-1] - offsets[0])
    return values.to_numpy(zero_copy_only=False), offsets - offsets[0]


def alignment_faults(out_dir: Path, meta: pd.DataFrame) -> Dict[str, int]:
    """Utterances of `alignment.parquet` that fail a consistency check, per check."""
    faults = dict.fromkeys(
        (
            "rows",
            "paths",
            "word_lists",
            "phone_lists",
            "phones_of_words",
            "times_backwards",
            "times_past_the_end",
            "punctuation",
        ),
        0,
    )
    file = pq.ParquetFile(out_dir / "alignment.parquet")
    if file.metadata.num_rows != len(meta):
        faults["rows"] = abs(file.metadata.num_rows - len(meta))
        return faults
    paths = meta["path"].to_numpy()
    n_words = meta["n_words"].to_numpy(np.int64)
    n_phones = meta["n_phones"].to_numpy(np.int64)
    end_ms = meta["duration"].to_numpy(np.float64) * 1000.0 + 1.0
    row = 0
    for batch in file.iter_batches(batch_size=50_000):
        rows = slice(row, row + batch.num_rows)
        row += batch.num_rows
        column = {name: batch.column(name) for name in batch.schema.names}
        faults["paths"] += int(
            (column["path"].to_numpy(zero_copy_only=False) != paths[rows]).sum()
        )
        length = {
            name: np.diff(column[name].offsets.to_numpy())
            for name in ("word", "phone") + WORD_LISTS + PHONE_LISTS
        }
        words, phones = length["word"], length["phone"]
        bad_words = (words != n_words[rows]) | (words == 0)
        for name in WORD_LISTS:
            bad_words |= length[name] != words
        bad_phones = (phones != n_phones[rows]) | (phones == 0)
        for name in PHONE_LISTS:
            bad_phones |= length[name] != phones
        faults["word_lists"] += int(bad_words.sum())
        faults["phone_lists"] += int(bad_phones.sum())
        if bad_words.any() or bad_phones.any():
            continue  # the reductions below need rows of the lengths just checked

        counts, word_at = flat(column["word_nph"])
        faults["phones_of_words"] += int(
            (np.add.reduceat(counts.astype(np.int64), word_at[:-1]) != phones).sum()
        )
        starts, phone_at = flat(column["phone_start"])
        ends, _ = flat(column["phone_end"])
        backwards = ends < starts
        backwards[1:] |= starts[1:] < starts[:-1]
        # the first phoneme of an utterance has none before it
        backwards[phone_at[:-1]] = (ends < starts)[phone_at[:-1]]
        faults["times_backwards"] += int(
            np.logical_or.reduceat(backwards, phone_at[:-1]).sum()
        )
        faults["times_past_the_end"] += int(
            (np.maximum.reduceat(ends, phone_at[:-1]) > end_ms[rows]).sum()
        )
        position, mark_at = flat(column["punct_pos"])
        limit = np.repeat(words, np.diff(mark_at))
        faults["punctuation"] += int(((position < 1) | (position > limit)).sum())
    return faults


def structure(
    out_dir: Path, meta: pd.DataFrame, settings: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[str]]:
    problems = []
    sample_rate = settings["sample_rate"]
    frame = round(sample_rate / settings["frame_rate"])
    codes = np.load(out_dir / "mimi_codes.npy", mmap_mode="r")
    spk = np.load(out_dir / "spk_emb.npy", mmap_mode="r")
    frames = meta["num_frames"].to_numpy(np.int64)
    report: Dict[str, Any] = {"frames": int(codes.shape[0])}

    if spk.shape[0] != len(meta):
        problems.append(f"{spk.shape[0]} speaker embeddings for {len(meta)} rows")
    if codes.shape != (int(frames.sum()), settings["num_codebooks"]):
        problems.append(
            f"mimi_codes.npy is {codes.shape}, the metadata says "
            f"({int(frames.sum())}, {settings['num_codebooks']})"
        )
    start = np.concatenate([[0], np.cumsum(frames)[:-1]])
    if (meta["code_start"].to_numpy(np.int64) != start).any():
        problems.append("code_start is not the running sum of num_frames")
    samples = np.round(meta["duration"].to_numpy(np.float64) * sample_rate)
    if (frames != np.ceil(samples / frame)).any():
        problems.append("num_frames does not follow from duration")

    largest, off_norm = 0, 0
    for at in range(0, codes.shape[0], 1 << 22):
        largest = max(largest, int(codes[at : at + (1 << 22)].max(initial=0)))
    for at in range(0, spk.shape[0], 1 << 18):
        norm = np.linalg.norm(spk[at : at + (1 << 18)].astype(np.float32), axis=1)
        off_norm += int((np.abs(norm - 1.0) > 1e-2).sum())
    if largest >= CARDINALITY:
        problems.append(f"a code of {largest}, the codebooks have {CARDINALITY}")
    if off_norm:
        problems.append(f"{off_norm} speaker embeddings are not of unit length")

    report["alignment_faults"] = alignment_faults(out_dir, meta)
    for name, count in report["alignment_faults"].items():
        if count:
            problems.append(f"alignment check `{name}` fails for {count} utterances")
    return report, problems


def reencode(
    args, meta: pd.DataFrame, settings: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[str]]:
    """Random utterances once more from their audio, against what is stored."""
    import torch

    import voxtream.utils.dataset.pipeline.utterance_pipeline as up

    torch.set_num_threads(1)
    out_dir = Path(args.out_dir)
    pipe = up.build_parser().parse_args(
        ["-m", args.meta_path, "-o", args.out_dir, "-a", args.audio_dir]
    )
    pipe.audio_dir = os.path.abspath(args.audio_dir)
    pipe.audio_suffix = args.audio_suffix
    for key in ("lufs", "max_pause", "edge", "vad_threshold", "speaker_seconds"):
        setattr(pipe, key, settings[key])
    pipe.num_codebooks = settings["num_codebooks"]
    pipe.mimi_half = settings.get("mimi_dtype") == "float16"
    pipe.max_duration = float("inf")  # whatever the limit was, these rows passed it

    rng = np.random.default_rng(args.seed)
    count = min(args.num_samples, len(meta))
    rows = np.sort(rng.choice(len(meta), size=count, replace=False))
    paths, langs, texts = (meta[k].to_numpy() for k in ("path", "lang", "text"))
    dataset = up.UtteranceDataset(
        [(int(r), paths[r], langs[r], texts[r]) for r in rows], pipe
    )
    device = f"cuda:{args.gpu}"
    models = up.Models(pipe, device)
    codes = np.load(out_dir / "mimi_codes.npy", mmap_mode="r")
    spk = np.load(out_dir / "spk_emb.npy", mmap_mode="r")
    # One column and the rows of the sample. `AlignmentStore[row]` decodes the row group
    # of the row into Python objects, and a merged output is one row group: minutes and
    # gigabytes for a large dataset, to compare a hundred strings.
    text_norm = (
        pq.read_table(out_dir / "alignment.parquet", columns=["text_norm"])
        .column("text_norm")
        .take(pa.array(rows, pa.int64()))
        .to_pylist()
    )
    code_start = meta["code_start"].to_numpy(np.int64)
    num_frames = meta["num_frames"].to_numpy(np.int64)
    duration = meta["duration"].to_numpy(np.float64)

    first, every, cosine = [], [], []
    not_kept, text_differs, length_differs = [], 0, 0
    for k, r in enumerate(rows):
        item = dataset[k]
        if not isinstance(item, up.Item):
            not_kept.append(f"{paths[r]}: {item.reason}")
            continue
        text_differs += int(item.text_norm != text_norm[k])
        stored = np.asarray(codes[code_start[r] : code_start[r] + num_frames[r]])
        wav = torch.from_numpy(item.audio).to(device)
        fresh = up.mimi_codes(models, [wav])[0]
        if (
            abs(len(item.audio) / up.SR - duration[r]) > 1e-3
            or fresh.shape != stored.shape
        ):
            length_differs += 1
            continue
        first.append(float((fresh[:, 0] == stored[:, 0]).mean()))
        every.append(float((fresh == stored).mean()))
        embedding = up.speaker_embeddings(models, [models.resample(wav)])[0]
        cosine.append(float(embedding.astype(np.float32) @ spk[r].astype(np.float32)))

    report = {
        "utterances": int(count),
        "first_codebook_identical": round(float(np.mean(first)), 5) if first else 0.0,
        "all_codebooks_identical": round(float(np.mean(every)), 5) if every else 0.0,
        "speaker_cosine_mean": round(float(np.mean(cosine)), 5) if cosine else 0.0,
        "speaker_cosine_min": round(float(np.min(cosine)), 5) if cosine else 0.0,
        "text_differs": text_differs,
        "length_differs": length_differs,
        "not_kept": not_kept[:20],
    }
    problems = []
    floor = MIN_ALL_CODEBOOKS["float16" if pipe.mimi_half else "float32"]
    if not_kept:
        problems.append(f"{len(not_kept)} of the sample are dropped by a fresh run")
    if text_differs:
        problems.append(f"the normalized text of {text_differs} of the sample differs")
    if length_differs:
        problems.append(f"the length of {length_differs} of the sample differs")
    if report["first_codebook_identical"] < MIN_FIRST_CODEBOOK:
        problems.append("the first codebook of the sample does not match the store")
    if report["all_codebooks_identical"] < floor:
        problems.append("the codes of the sample do not match the store")
    if report["speaker_cosine_min"] < MIN_COSINE:
        problems.append("a speaker embedding of the sample does not match the store")
    return report, problems


def statistics(meta: pd.DataFrame, dropped: pd.DataFrame) -> Dict[str, Any]:
    if not len(meta):
        return {"utterances": 0, "dropped": int(len(dropped))}
    words_text = meta["n_words_text"].to_numpy(np.int64)
    words = meta["n_words"].to_numpy(np.int64)
    unread = meta["unread"].to_numpy(np.int64)
    total = max(int(words_text.sum()), 1)
    speech = meta["speech_duration"].to_numpy(np.float64)
    rate = meta["n_phones"].to_numpy(np.float64) / np.clip(speech, 0.1, None)
    out: Dict[str, Any] = {
        "utterances": int(len(meta)),
        "dropped": int(len(dropped)),
        "dropped_by_reason": {
            str(k): int(v) for k, v in dropped["reason"].value_counts().items()
        },
        "hours_raw": float(meta["orig_duration"].sum()) / 3600,
        "hours": float(meta["duration"].sum()) / 3600,
        "hours_speech": float(speech.sum()) / 3600,
        "pauses_shortened_pct": 100 * float((meta["pauses_cut"] > 0).mean()),
        "aligner_mms_pct": 100 * float((meta["aligner"] == "mms").mean()),
        "word_score_mean": float(meta["score_mean"].mean()),
        "words_lost_pct": 100 * float((words_text - words - unread).sum()) / total,
        "words_unread_pct": 100 * float(unread.sum()) / total,
        "utterances_with_foreign_words_pct": 100 * float((meta["foreign"] > 0).mean()),
        "phones_per_second_median": float(np.median(rate)),
    }
    # the speaker of a clip: `client_id` in Common Voice, `speaker` elsewhere
    for column in ("client_id", "speaker"):
        if column in meta.columns:
            out["speakers"] = int(meta[column].nunique())
            break
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}


def summarize(meta: pd.DataFrame, dropped: pd.DataFrame) -> Dict[str, Any]:
    summary = {"total": statistics(meta, dropped), "by_language": {}}
    keys = ["lang"] + (["split"] if "split" in meta.columns else [])
    for lang in sorted(set(meta["lang"]) | set(dropped["lang"])):
        kept, lost = meta[meta["lang"] == lang], dropped[dropped["lang"] == lang]
        entry = statistics(kept, lost)
        if len(keys) == 2:
            entry["by_split"] = {
                split: statistics(
                    kept[kept["split"] == split], lost[lost["split"] == split]
                )
                for split in sorted(set(kept["split"]) | set(lost["split"]))
            }
        summary["by_language"][lang] = entry
    return summary


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-m", "--meta-path", required=True, help="protocol parquet")
    p.add_argument("-o", "--out-dir", required=True, help="merged pipeline output")
    p.add_argument(
        "-a", "--audio-dir", help="the audio; without it nothing is re-encoded"
    )
    p.add_argument("--audio-suffix", default=".wav")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("-n", "--num-samples", type=int, default=100, help="to re-encode")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    with open(out_dir / "meta.json") as f:
        settings = json.load(f)
    meta = pq.read_table(out_dir / "metadata.parquet").to_pandas()
    dropped = pq.read_table(out_dir / "dropped.parquet").to_pandas()

    report: Dict[str, Any] = {}
    report["accounting"], problems = accounting(args.meta_path, meta, dropped)
    report["structure"], found = structure(out_dir, meta, settings)
    problems += found
    report["reencoding"] = {"utterances": 0}
    if args.audio_dir and len(meta):
        report["reencoding"], found = reencode(args, meta, settings)
        problems += found
    report["problems"] = problems
    report["ok"] = not problems

    summary = summarize(meta, dropped)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(out_dir / "verify.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary["total"], indent=2))
    print(json.dumps(report, indent=2))
    if problems:
        print("FAILED: " + "; ".join(problems), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
