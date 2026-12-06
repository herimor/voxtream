"""
Training entries of the multilingual corpus: which utterances go into one entry.

An entry is ~80 s of one voice, as in the English stores: utterances that passed the
filters (`filter.parquet` of `multilingual_alignment_filter.py`), of one language and
one dataset, grouped by their speaker embeddings (`spk_emb.npy`) and cut into pieces of
`--target-duration` seconds. This is `emilia_speaker_clusters.py` for a corpus of many
datasets, some with speaker labels and some without (`multilingual_corpus.SOURCES`):

  - A dataset with speaker labels (Common Voice, CML-TTS, IndicVoices-R, KazakhTTS2,
    SASPEECH, Emilia): the utterances of every label are clustered - agglomerative,
    cosine similarity, merged while the average similarity is >= `--threshold` - and
    every cluster is cut, in the order of the dataset, into contiguous pieces within
    [`--min-duration`, `--max-duration`]. An entry never crosses a label.
  - A dataset without labels (FLEURS-R, Webinars, Nord-Parl-TTS, WorldSpeech,
    EuroSpeech, viVoice): the utterances of the language are cut into buckets of similar
    embeddings with spherical k-means, and every bucket is clustered and cut the same
    way with the stricter `--pool-threshold`, since nothing but the embedding says two
    utterances share a speaker. What is left goes through new buckets, `--rounds`
    times, as a speaker split by a bucket border deserves another chance.
  - A label with more utterances than a bucket holds is cut into buckets as well.
  - Emilia's labels come from the diarization of one recording, so a speaker has many
    of them, most too short for an entry (half of the Korean hours). What its labels
    cannot place is pooled over the labels and grouped as a dataset without labels is,
    which is what the English Emilia pipeline does. `--pool-leftovers` names the
    datasets treated this way; no other dataset is.

Stage 3 makes shorter entries of what is still left: clusters between `--min-short`
and `--min-duration` seconds, inside a label where there are labels. A crop of the
dataloader needs about 25 s, and a language of twenty hours of Common Voice has many
speakers who recorded less than a minute. `--min-short 0` turns it off.

    python -m voxtream.utils.dataset.multilingual.multilingual_entries -d DATASETS -w WORK -j 10

Output, per source and language, in `{work}/entries/{source}/{lang}/`:

    entries.parquet   one row per utterance used, ordered by entry and place in it:
                      `entry`, `order`, `part` (key of the part), `row` (its row
                      there), `duration`, `stage` (1 inside a label or a bucket, 2
                      pooled leftovers, 3 a short entry)
    summary.json      hours and entries per stage, and what was left out

and `entries.csv` in the work root, one line per source and language.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from voxtream.utils.dataset.emilia_speaker_clusters import (
    agglomerate,
    spherical_kmeans,
    split_durations,
)
from voxtream.utils.dataset.multilingual.multilingual_corpus import (
    Part,
    Source,
    find_parts,
    pool_map,
    ready,
    single_thread,
    write_atomic,
)


class Settings:
    def __init__(self, args: argparse.Namespace) -> None:
        self.target = args.target_duration
        self.min = args.min_duration
        self.max = args.max_duration
        self.min_short = args.min_short
        self.threshold = args.threshold
        self.pool_threshold = args.pool_threshold
        self.linkage = args.linkage
        self.rounds = args.rounds
        self.bucket_size = args.bucket_size
        self.max_bucket_size = args.max_bucket_size
        self.pool_leftovers = set(args.pool_leftovers)
        self.seed = args.seed


class Group:
    """The kept utterances of one source and one language, over its parts."""

    def __init__(self, source: Source, lang: str) -> None:
        self.source = source
        self.lang = lang
        self.parts: List[Part] = []
        self._part: List[np.ndarray] = []
        self._row: List[np.ndarray] = []
        self._duration: List[np.ndarray] = []
        self._speaker: List[np.ndarray] = []
        self.total_seconds = 0.0  # of the language in these parts, before the filters
        self.total_rows = 0

    def add(
        self,
        part: Part,
        rows: np.ndarray,
        durations: np.ndarray,
        speakers: Optional[np.ndarray],
    ) -> None:
        index = len(self.parts)
        self.parts.append(part)
        self._part.append(np.full(len(rows), index, dtype=np.int32))
        self._row.append(rows.astype(np.int64))
        self._duration.append(durations.astype(np.float32))
        if speakers is not None:
            self._speaker.append(speakers)

    def freeze(self) -> None:
        self.part = np.concatenate(self._part)
        self.row = np.concatenate(self._row)
        self.duration = np.concatenate(self._duration)
        self.speaker: Optional[np.ndarray] = None
        if self._speaker:
            names = np.concatenate(self._speaker).astype(str)
            self.speaker = np.unique(names, return_inverse=True)[1]
        self._embeddings: Dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.row)

    def embeddings(self, index: np.ndarray) -> np.ndarray:
        """float32 embeddings of the utterances `index`, read part by part."""
        out = np.empty((len(index), 0), dtype=np.float32)
        order = np.lexsort((self.row[index], self.part[index]))
        parts = self.part[index][order]
        for part in np.unique(parts):
            if part not in self._embeddings:
                self._embeddings[part] = np.load(
                    self.parts[part].file("spk_emb.npy"), mmap_mode="r"
                )
            table = self._embeddings[part]
            if out.shape[1] == 0:
                out = np.empty((len(index), table.shape[1]), dtype=np.float32)
            where = order[parts == part]
            out[where] = table[self.row[index[where]]]
        return out


def load_groups(
    parts: Sequence[Part], work: Path, langs: Optional[Sequence[str]] = None
) -> List[Group]:
    """The groups of the corpus, with the utterances `filter.parquet` keeps."""
    groups: Dict[Tuple[str, str], Group] = {}
    for part in ready(parts, work, "filter.parquet"):
        columns = ["lang", "duration"]
        if part.source.speaker:
            columns.append(part.source.speaker)
        meta = pq.read_table(part.file("metadata.parquet"), columns=columns)
        keep = pq.read_table(part.work(work, "filter.parquet"), columns=["keep"])
        keep = keep.column("keep").to_numpy().astype(bool)
        if len(keep) != len(meta):
            raise SystemExit(f"{part.key}: filter.parquet is not of this part")
        lang = np.asarray(meta.column("lang").to_pylist(), dtype=object)
        duration = meta.column("duration").to_numpy()
        speaker = None
        if part.source.speaker:
            speaker = np.asarray(
                meta.column(part.source.speaker).to_pylist(), dtype=object
            )
        for code in sorted(set(lang.tolist())):
            if langs and code not in langs:
                continue
            of_lang = lang == code
            rows = np.flatnonzero(of_lang & keep)
            key = (part.source.folder, code)
            if key not in groups:
                groups[key] = Group(part.source, code)
            group = groups[key]
            group.total_seconds += float(duration[of_lang].sum())
            group.total_rows += int(of_lang.sum())
            if len(rows):
                group.add(
                    part,
                    rows,
                    duration[rows],
                    None if speaker is None else speaker[rows],
                )
    out = []
    for group in groups.values():
        if group.parts:
            group.freeze()
            out.append(group)
    return out


# ---------------------------------------------------------------------------
# clustering
# ---------------------------------------------------------------------------

Pieces = List[np.ndarray]


def cluster_rows(
    group: Group, index: np.ndarray, threshold: float, low: float, cfg: Settings
) -> Tuple[Pieces, np.ndarray]:
    """
    Cluster the utterances `index` (in the order of the dataset) and cut every cluster
    into pieces of [`low`, `cfg.max`] seconds.

    Returns
    -------
    Tuple[Pieces, np.ndarray]
        The utterances of every piece, in order, and the utterances left out.
    """
    durations = group.duration[index]
    if not len(index) or durations.sum() < low:
        return [], index
    embeddings = group.embeddings(index)
    # an utterance the speaker encoder could not read has an all-zero embedding
    valid = np.linalg.norm(embeddings, axis=1) > 0.5
    labels = np.full(len(index), -1, dtype=np.int64)
    if valid.any():
        labels[valid] = agglomerate(embeddings[valid], threshold, cfg.linkage)

    pieces: Pieces = []
    left = [index[~valid]]
    order = np.argsort(labels, kind="stable")  # keeps the order of the dataset
    order = order[labels[order] >= 0]
    bounds = np.flatnonzero(np.diff(labels[order])) + 1
    for members in np.split(order, bounds):
        if not len(members):
            continue
        taken = np.zeros(len(members), dtype=bool)
        for start, stop in split_durations(
            durations[members], cfg.target, low, cfg.max
        ):
            pieces.append(index[members[start:stop]])
            taken[start:stop] = True
        left.append(index[members[~taken]])
    return pieces, np.concatenate(left)


def buckets(
    group: Group, index: np.ndarray, cfg: Settings, rng: np.random.Generator
) -> List[np.ndarray]:
    """`index` cut into buckets of similar embeddings, of at most a bucket's size."""
    if len(index) <= cfg.max_bucket_size:
        return [index]
    embeddings = group.embeddings(index)
    out, pending = [], [np.arange(len(index))]
    while pending:
        members = pending.pop()
        if len(members) <= cfg.max_bucket_size:
            out.append(np.sort(index[members]))
            continue
        k = max(2, round(len(members) / cfg.bucket_size))
        labels = spherical_kmeans(embeddings[members], k, rng)
        order = np.argsort(labels, kind="stable")
        splits = np.split(members[order], np.flatnonzero(np.diff(labels[order])) + 1)
        if len(splits) == 1:
            # identical embeddings, k-means cannot split them: arbitrary chunks
            splits = np.array_split(members, math.ceil(len(members) / cfg.bucket_size))
        pending.extend(splits)
    return out


def cluster_pool(
    group: Group,
    index: np.ndarray,
    threshold: float,
    low: float,
    cfg: Settings,
    rng: np.random.Generator,
) -> Tuple[Pieces, np.ndarray]:
    """`cluster_rows` over `index` however many utterances it has: bucket by bucket."""
    if len(index) <= cfg.max_bucket_size:
        return cluster_rows(group, index, threshold, low, cfg)
    pieces: Pieces = []
    for _ in range(max(cfg.rounds, 1)):
        if group.duration[index].sum() < low:
            break
        left = []
        for bucket in buckets(group, index, cfg, rng):
            found, rest = cluster_rows(group, bucket, threshold, low, cfg)
            pieces.extend(found)
            left.append(rest)
        index = np.sort(np.concatenate(left))
    return pieces, index


def by_speaker(group: Group, index: np.ndarray) -> List[np.ndarray]:
    """`index` split by speaker label, each in the order of the dataset."""
    assert group.speaker is not None
    labels = group.speaker[index]
    order = np.argsort(labels, kind="stable")
    return np.split(index[order], np.flatnonzero(np.diff(labels[order])) + 1)


def build_entries(group: Group, cfg: Settings) -> Tuple[Pieces, np.ndarray, np.ndarray]:
    """
    The entries of a group.

    Returns
    -------
    Tuple[Pieces, np.ndarray, np.ndarray]
        (utterances of every entry, stage of every entry, utterances left out)
    """
    rng = np.random.default_rng(cfg.seed)
    everything = np.arange(len(group))
    labelled = group.speaker is not None
    pieces: Pieces = []
    stages: List[int] = []

    def run(index: np.ndarray, pooled: bool, low: float, stage: int) -> np.ndarray:
        """One pass over `index`; returns what it left out."""
        if not len(index):
            return index
        left = []
        units = [index] if pooled else by_speaker(group, index)
        threshold = cfg.pool_threshold if pooled else cfg.threshold
        for unit in units:
            found, rest = cluster_pool(group, unit, threshold, low, cfg, rng)
            pieces.extend(found)
            stages.extend([stage] * len(found))
            left.append(rest)
        return np.sort(np.concatenate(left))

    left = run(everything, not labelled, cfg.min, 1)
    if labelled and group.source.folder in cfg.pool_leftovers:
        left = run(left, True, cfg.min, 2)
    if cfg.min_short and cfg.min_short < cfg.min:
        left = run(left, not labelled, cfg.min_short, 3)
    return pieces, np.asarray(stages, dtype=np.int8), left


# ---------------------------------------------------------------------------
# one group
# ---------------------------------------------------------------------------

GROUPS: List[Group] = []
CFG: Optional[Settings] = None


def entries_dir(work: Path, source: str, lang: str) -> Path:
    return Path(work) / "entries" / source / lang


def run_group(task: Tuple[int, Path]) -> Dict[str, Any]:
    index, work = task
    group, cfg = GROUPS[index], CFG
    assert cfg is not None
    single_thread()
    started = time.time()
    with threadpool_limits(1):
        pieces, stages, left = build_entries(group, cfg)

    out = entries_dir(work, group.source.folder, group.lang)
    members = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.int64)
    sizes = np.array([len(piece) for piece in pieces], dtype=np.int64)
    entry = np.repeat(np.arange(len(pieces)), sizes)
    order = np.concatenate([np.arange(n) for n in sizes]) if len(sizes) else members
    keys = [part.key for part in group.parts]
    table = pa.table(
        {
            "entry": entry.astype(np.int32),
            "order": order.astype(np.int32),
            "part": pa.DictionaryArray.from_arrays(
                pa.array(group.part[members], type=pa.int32()), pa.array(keys)
            ),
            "row": group.row[members].astype(np.int32),
            "duration": group.duration[members],
            "stage": np.repeat(stages, sizes).astype(np.int8),
        }
    )
    write_atomic(
        out / "entries.parquet",
        lambda tmp: pq.write_table(table, tmp, compression="zstd"),
    )

    seconds = np.array([group.duration[piece].sum() for piece in pieces])
    summary: Dict[str, Any] = {
        "source": group.source.folder,
        "lang": group.lang,
        "labels": group.speaker is not None,
        "hours_before_filters": round(group.total_seconds / 3600, 2),
        "hours_filtered": round(float(group.duration.sum()) / 3600, 2),
        "utterances": len(group),
        "entries": len(pieces),
        "hours_in_entries": round(float(seconds.sum()) / 3600, 2),
        "hours_left_out": round(float(group.duration[left].sum()) / 3600, 2),
    }
    for stage in (1, 2, 3):
        of_stage = stages == stage
        summary[f"entries_stage{stage}"] = int(of_stage.sum())
        summary[f"hours_stage{stage}"] = round(float(seconds[of_stage].sum()) / 3600, 2)
    if len(seconds):
        summary["entry_seconds_p01_p50_p99"] = (
            np.percentile(seconds, [1, 50, 99]).round(1).tolist()
        )
    summary["seconds"] = round(time.time() - started, 1)
    write_atomic(
        out / "summary.json", lambda tmp: tmp.write_text(json.dumps(summary, indent=1))
    )
    return summary


def run(
    parts: Sequence[Part],
    work: Path,
    cfg: Settings,
    jobs: int,
    langs: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    global GROUPS, CFG
    GROUPS = sorted(load_groups(parts, work, langs), key=len, reverse=True)
    CFG = cfg
    if not GROUPS:
        raise SystemExit("no utterance passed the filters; is `filter.parquet` there?")
    print(
        f"{len(GROUPS)} groups, {sum(len(g) for g in GROUPS):,} utterances, "
        f"{sum(float(g.duration.sum()) for g in GROUPS) / 3600:,.0f} h after the filters"
    )
    rows = list(
        pool_map(run_group, [(i, work) for i in range(len(GROUPS))], jobs, "entries")
    )
    rows.sort(key=lambda row: (row["lang"], row["source"]))
    names: List[str] = []
    for row in rows:
        names.extend(name for name in row if name not in names)
    with open(Path(work) / "entries.csv", "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    total = sum(row["hours_filtered"] for row in rows)
    used = sum(row["hours_in_entries"] for row in rows)
    print(
        f"entries: {sum(row['entries'] for row in rows):,} of {used:,.0f} h, "
        f"{100 * used / max(total, 1e-9):.1f} % of the {total:,.0f} h that passed the "
        "filters; "
        + ", ".join(
            f"stage {s}: {sum(row[f'hours_stage{s}'] for row in rows):,.0f} h"
            for s in (1, 2, 3)
        )
    )
    return rows


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-d", "--datasets", required=True, help="datasets root")
    parser.add_argument("-w", "--work", required=True, help="work root")
    parser.add_argument("--sources", nargs="*", help="only these source folders")
    parser.add_argument("--langs", nargs="*", help="only these languages")
    parser.add_argument("-j", "--jobs", type=int, default=10)
    parser.add_argument("--target-duration", type=float, default=80.0)
    parser.add_argument("--min-duration", type=float, default=68.0)
    parser.add_argument("--max-duration", type=float, default=92.0)
    parser.add_argument(
        "--min-short",
        type=float,
        default=30.0,
        help="shortest entry of stage 3, seconds; 0 for no short entries",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="cosine similarity threshold inside a speaker label",
    )
    parser.add_argument(
        "--pool-threshold",
        type=float,
        default=0.6,
        help="cosine similarity threshold where no label says who speaks",
    )
    parser.add_argument(
        "--linkage",
        choices=["average", "complete", "single", "weighted"],
        default="average",
    )
    parser.add_argument("--rounds", type=int, default=2, help="rounds of new buckets")
    parser.add_argument("--bucket-size", type=int, default=4000)
    parser.add_argument("--max-bucket-size", type=int, default=8000)
    parser.add_argument(
        "--pool-leftovers",
        nargs="*",
        default=["emilia"],
        help="source folders whose label leftovers are pooled over the labels",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    assert args.min_duration <= args.target_duration <= args.max_duration

    parts = find_parts(Path(args.datasets), args.sources)
    run(parts, Path(args.work), Settings(args), args.jobs, args.langs)


if __name__ == "__main__":
    main()
