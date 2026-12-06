"""
Alignment filter of the multilingual corpus: `emilia_alignment_filter.py` for the
outputs of the utterance pipeline, with the utterances of a language pooled over its
datasets.

Three steps, each over every part (`multilingual_corpus.py`):

    durations   per language, the duration of every phoneme off the edges of its word
                (`parse_phoneme_alignment.py` says why the edges are left out), as a
                histogram in Clap-IPA frames, and from it the median and the spread of
                its log-duration: `duration_model.json`. Only utterances that passed
                the transcript filter are counted. A phoneme seen fewer than
                `MIN_COUNT` times takes the model of its letters without stress and
                tone, then that of the language.
    score       the four features of the English filter for every utterance -
                `stretch` (share of phonemes far longer than expected at the tempo of
                the utterance), `squash` (share squashed to one frame), `rate`
                (phonemes per second), `aligner_off` (share of words whose centre is
                more than `OFF_MAX` from where the word aligner, Seamless or MMS, put
                it) - and the phonemes that are too long one by one: `outliers`, their
                places in the utterance.
    apply       per language, each feature becomes the share of the utterances at
                least as bad on it and the score is the sum of the negative logs; the
                `--drop` share with the highest score is left out.

An utterance is left out before any of that, as a failed alignment, when the text had
a word the phonemizer could not read or the aligner lost (`unread`, `n_words` under
`n_words_text`): the audio then holds speech that no phoneme stands for.

A phoneme that is too long - its log-duration more than `--outlier` (5) spreads over
the median of its utterance - does not cost the utterance: `multilingual_stores.py`
writes the unknown token in its place, as it does for a phoneme the vocabulary does not
have. The model then learns nothing false about that phoneme and the audio under it is
still an example of the voice.

    python -m voxtream.utils.dataset.multilingual.multilingual_alignment_filter durations -d DATASETS -w WORK
    python -m voxtream.utils.dataset.multilingual.multilingual_alignment_filter score     -d DATASETS -w WORK
    python -m voxtream.utils.dataset.multilingual.multilingual_alignment_filter apply     -d DATASETS -w WORK

`apply` writes `filter.parquet` for every part, row-aligned with its metadata: `keep`
(the verdict of both filters and of the language selection), `reason` (what left the
utterance out, empty if kept), `score` and `outliers`. An utterance that overlaps with
the evaluation data (`eval_overlap.parquet` of `eval_overlap.py`, if the part has one)
is left out with the reason `evaluation`, after the cut of its language was made. `filter.csv` in the work root
has the hours every reason costs per language and source. `--min-hours` leaves out a
language that has less than that left after both filters, over all its datasets: its
remaining utterances get the reason `language`, so no entry and no store is made of it.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voxtream.utils.dataset.multilingual.multilingual_corpus import (
    Part,
    find_parts,
    pool_map,
    ready,
    single_thread,
    write_atomic,
)
from voxtream.utils.dataset.parse_phoneme_alignment import FRAME, N_BINS, hist_stats
from voxtream.utils.dataset.phoneme_vocab import letters

FRAME_MS = round(FRAME * 1000)
GAP_MS = 5  # words further apart than this have a pause, or a chunk border, between
Z_MAX = 3.0  # stretch threshold on the tempo-normalised log-duration z-score
Z_OUTLIER = 5.0  # a single phoneme this far over the tempo of its utterance is unknown
OFF_MAX_MS = 200  # between the Clap-IPA and the word aligner centre of a word
MIN_PHONEMES = 10  # below that, stretch and squash are too noisy and stay NaN
MIN_COUNT = 1000  # rarer phonemes back off
DROP = 0.02
# feature -> True if higher is worse
FEATURES = {"stretch": True, "squash": True, "rate": False, "aligner_off": True}
# "evaluation": the utterance overlaps with a test set (`eval_overlap.py`)
REASONS = ("", "language", "transcript", "failed_alignment", "alignment", "evaluation")

Model = Dict[str, Dict[str, Any]]  # lang -> {"fallback": (mu, sigma), "phonemes": {}}
# set before the workers are forked
MODEL: Optional[Model] = None

# ---------------------------------------------------------------------------
# geometry of a batch of alignments
# ---------------------------------------------------------------------------


def flat_list(column: pa.Array) -> Tuple[pa.Array, np.ndarray]:
    """The values of a list column and the offsets of its rows in them."""
    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks()
    offsets = column.offsets.to_numpy().astype(np.int64)
    return column.flatten(), offsets - offsets[0]


class Geometry:
    """
    A batch of alignment rows as flat arrays: phonemes with the utterance they are in,
    their duration in frames and whether they stand off the edges of their word.
    """

    COLUMNS = [
        "word_start",
        "word_end",
        "word_nph",
        "phone",
        "phone_start",
        "phone_end",
    ]

    def __init__(self, batch: pa.RecordBatch) -> None:
        def column(name: str) -> pa.Array:
            return batch.column(batch.schema.get_field_index(name))

        self.n = batch.num_rows
        self.phones, po = flat_list(column("phone"))
        ps = flat_list(column("phone_start"))[0].to_numpy().astype(np.int64)
        pe = flat_list(column("phone_end"))[0].to_numpy().astype(np.int64)
        nph, wo = flat_list(column("word_nph"))
        nph = nph.to_numpy().astype(np.int64)
        ws = flat_list(column("word_start"))[0].to_numpy().astype(np.int64)
        we = flat_list(column("word_end"))[0].to_numpy().astype(np.int64)
        num_phones, num_words = np.diff(po), np.diff(wo)
        total = len(ps)

        self.phone_offsets = po
        self.num_phones = num_phones
        self.utterance = np.repeat(np.arange(self.n), num_phones)  # of every phoneme
        word_utt = np.repeat(np.arange(self.n), num_words)
        self.word_utterance = word_utt
        before = np.concatenate([[0], np.cumsum(nph)])
        # an utterance whose words do not add up to its phonemes cannot be read
        self.consistent = (
            (before[wo[1:]] - before[wo[:-1]] == num_phones)
            & (num_words > 0)
            & (num_phones > 0)
        )
        good = self.consistent[word_utt] & (nph > 0)
        first = po[word_utt] + before[:-1] - before[wo[word_utt]]
        first = np.clip(first, 0, max(total - 1, 0))
        last = np.clip(first + nph - 1, 0, max(total - 1, 0))
        if total:
            start, end = ps[first], pe[last]  # of every word, from its phonemes
        else:
            start = end = np.zeros(0, dtype=np.int64)
        self.word_good = good
        self.word_off = 0.5 * np.abs(start + end - ws - we) > OFF_MAX_MS

        opens = np.zeros(len(nph), dtype=bool)
        closes = np.zeros(len(nph), dtype=bool)
        some = num_words > 0
        opens[wo[:-1][some]] = True
        closes[wo[1:][some] - 1] = True
        edge_left = opens | (np.abs(start - np.r_[0, end[:-1]]) > GAP_MS)
        edge_right = closes | (np.abs(np.r_[start[1:], 0] - end) > GAP_MS)
        edge = np.zeros(total, dtype=bool)
        edge[first[edge_left & good]] = True
        edge[last[edge_right & good]] = True
        # the phonemes that are their own: not next to a pause or an utterance edge
        self.body = ~edge & self.consistent[self.utterance]
        self.frames = np.clip(np.rint((pe - ps) / FRAME_MS), 0, N_BINS - 1).astype(
            np.int64
        )

    def phone_ids(self) -> Tuple[np.ndarray, List[str]]:
        """The phonemes as indices into the list of the distinct ones of the batch."""
        coded = self.phones.dictionary_encode()
        return coded.indices.to_numpy().astype(np.int64), coded.dictionary.to_pylist()


def keep_mask(part: Part, work: Path, name: str, rows: int) -> np.ndarray:
    """The `keep` column of a table of the work root; all true if it is not there."""
    path = part.work(work, name)
    if not path.exists():
        return np.ones(rows, dtype=bool)
    keep = pq.read_table(path, columns=["keep"]).column("keep").to_numpy()
    if len(keep) != rows:
        raise SystemExit(f"{path} has {len(keep)} rows, the part has {rows}")
    return np.asarray(keep, dtype=bool)


def batches(part: Part, columns: List[str], size: int = 20_000):
    """`(first row, record batch)` over the alignment of a part."""
    file = pq.ParquetFile(part.file("alignment.parquet"))
    row = 0
    for batch in file.iter_batches(batch_size=size, columns=columns):
        yield row, batch
        row += batch.num_rows


def part_langs(part: Part) -> Tuple[np.ndarray, List[str]]:
    """The language of every row of a part, as indices into a list."""
    column = pq.read_table(part.file("metadata.parquet"), columns=["lang"]).column(0)
    coded = column.combine_chunks().dictionary_encode()
    return coded.indices.to_numpy().astype(np.int64), coded.dictionary.to_pylist()


# ---------------------------------------------------------------------------
# durations
# ---------------------------------------------------------------------------


def count_part(task: Tuple[Part, Path]) -> Dict[Tuple[str, str], np.ndarray]:
    """Frame histograms of the body phonemes of a part, per language and phoneme."""
    part, work = task
    single_thread()
    lang_ids, langs = part_langs(part)
    keep = keep_mask(part, work, "transcript_filter.parquet", len(lang_ids))
    counts: Dict[Tuple[str, str], np.ndarray] = {}
    for row, batch in batches(part, Geometry.COLUMNS):
        geo = Geometry(batch)
        ids, names = geo.phone_ids()
        rows = row + geo.utterance
        use = geo.body & keep[rows]
        if not use.any():
            continue
        key = (lang_ids[rows[use]] * len(names) + ids[use]) * N_BINS + geo.frames[use]
        for value, count in zip(*np.unique(key, return_counts=True)):
            rest, frames = divmod(int(value), N_BINS)
            lang, phone = divmod(rest, len(names))
            hist = counts.setdefault(
                (langs[lang], names[phone]), np.zeros(N_BINS, dtype=np.int64)
            )
            hist[frames] += count
    return counts


def backoff(phone: str) -> str:
    """A phoneme without its stress and tone: what its duration is mostly made of."""
    parts = letters(phone)
    plain = "".join(ch for ch in phone if ch not in parts.stress + parts.tone)
    return plain or phone


def fit_model(counts: Dict[Tuple[str, str], np.ndarray]) -> Model:
    """(mu, sigma) of the log-duration of every phoneme of every language."""

    def fit(hist: Optional[np.ndarray]) -> Optional[Tuple[float, float]]:
        if hist is None or hist.sum() < MIN_COUNT:
            return None
        stats = hist_stats(hist)
        if not stats or stats["mu"] is None or not stats["sigma"]:
            return None
        return stats["mu"], stats["sigma"]

    everything = np.zeros(N_BINS, dtype=np.int64)
    per_lang: Dict[str, Dict[str, np.ndarray]] = defaultdict(dict)
    for (lang, phone), hist in counts.items():
        per_lang[lang][phone] = hist
        everything += hist
    overall = fit(everything) or (math.log(0.06), 0.4)

    model: Model = {}
    for lang, phones in sorted(per_lang.items()):
        total = np.sum(list(phones.values()), axis=0)
        fallback = fit(total) or overall
        plain: Dict[str, np.ndarray] = {}
        for phone, hist in phones.items():
            key = backoff(phone)
            plain[key] = plain.get(key, 0) + hist
        table = {}
        for phone, hist in phones.items():
            mu, sigma = fit(hist) or fit(plain[backoff(phone)]) or fallback
            table[phone] = [round(mu, 5), round(sigma, 5), int(hist.sum())]
        model[lang] = {
            "fallback": [round(fallback[0], 5), round(fallback[1], 5)],
            "phonemes": dict(sorted(table.items(), key=lambda item: -item[1][2])),
        }
    return model


def run_durations(parts: Sequence[Part], work: Path, jobs: int) -> Model:
    counts: Dict[Tuple[str, str], np.ndarray] = {}
    parts = ready(parts, work, "transcript_filter.parquet")
    for result in pool_map(
        count_part, [(p, work) for p in parts], jobs, "phoneme durations"
    ):
        for key, hist in result.items():
            if key in counts:
                counts[key] += hist
            else:
                counts[key] = hist
    model = fit_model(counts)
    write_atomic(
        Path(work) / "duration_model.json",
        lambda tmp: tmp.write_text(json.dumps(model, ensure_ascii=False, indent=1)),
    )
    total = sum(int(hist.sum()) for hist in counts.values())
    print(f"duration model: {len(model)} languages, {total:,} phonemes counted")
    return model


def load_model(work: Path) -> Model:
    return json.loads((Path(work) / "duration_model.json").read_text())


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

SCORE_SCHEMA = pa.schema(
    [
        ("n_phonemes", pa.int32()),
        ("stretch", pa.float32()),
        ("squash", pa.float32()),
        ("rate", pa.float32()),
        ("aligner_off", pa.float32()),
        ("failed", pa.bool_()),
        ("outliers", pa.list_(pa.uint16())),
    ]
)


def batch_features(
    geo: Geometry,
    lang_ids: np.ndarray,
    langs: List[str],
    durations: np.ndarray,
    model: Model,
    z_outlier: float = Z_OUTLIER,
) -> Dict[str, Any]:
    """
    The features of the utterances of a batch; `lang_ids` and `durations` are those of
    its rows.

    Returns
    -------
    Dict[str, Any]
        `n_phonemes` (off the edges), `stretch`, `squash`, `rate`, `aligner_off` per
        utterance, and `outlier_utterance` / `outlier_index`: the utterance and the
        place in it of every phoneme that is too long.
    """
    n = geo.n
    ids, names = geo.phone_ids()
    mu = np.zeros((len(langs), len(names)))
    sigma = np.ones((len(langs), len(names)))
    for k in np.unique(lang_ids):
        entry = model.get(langs[k]) or {"fallback": [math.log(0.06), 0.4]}
        table = entry.get("phonemes", {})
        for j, name in enumerate(names):
            mu[k, j], sigma[k, j] = (table.get(name) or entry["fallback"])[:2]

    body = np.flatnonzero(geo.body)
    utt = geo.utterance[body]
    lang = lang_ids[utt]
    # zero frames only come from clamping at the end of the audio
    seconds = np.maximum(geo.frames[body], 0.5) * FRAME
    z = (np.log(seconds) - mu[lang, ids[body]]) / sigma[lang, ids[body]]

    count = np.bincount(utt, minlength=n)
    order = np.lexsort((z, utt))
    start = np.cumsum(count) - count
    some = count > 0
    median = np.zeros(n)
    if len(z):
        ranked = z[order]
        low = ranked[np.minimum(start + (count - 1) // 2, len(z) - 1)]
        high = ranked[np.minimum(start + count // 2, len(z) - 1)]
        median[some] = 0.5 * (low + high)[some]
    # the utterance median is its speaking rate: fast and slow speakers are not
    # outliers, phonemes far off their own speaker's tempo are
    over = z - median[utt]
    enough = count >= MIN_PHONEMES
    stretch = np.full(n, np.nan)
    squash = np.full(n, np.nan)
    stretch[enough] = (
        np.bincount(utt[over > Z_MAX], minlength=n) / np.maximum(count, 1)
    )[enough]
    squash[enough] = (
        np.bincount(utt[geo.frames[body] <= 1], minlength=n) / np.maximum(count, 1)
    )[enough]

    rate = np.where(durations > 0, geo.num_phones / np.maximum(durations, 1e-6), np.nan)
    words = np.bincount(geo.word_utterance[geo.word_good], minlength=n)
    off = np.bincount(geo.word_utterance[geo.word_good & geo.word_off], minlength=n)
    aligner_off = np.where(words > 0, off / np.maximum(words, 1), np.nan)

    too_long = (over > z_outlier) & enough[utt]
    for values in (stretch, squash, rate, aligner_off):
        values[~geo.consistent] = np.nan
    return {
        "n_phonemes": count,
        "stretch": stretch,
        "squash": squash,
        "rate": rate,
        "aligner_off": aligner_off,
        "outlier_utterance": utt[too_long],
        "outlier_index": body[too_long] - geo.phone_offsets[utt[too_long]],
    }


def score_part(task: Tuple[Part, Path, float, bool]) -> Tuple[str, int]:
    part, work, z_outlier, force = task
    out = part.work(work, "alignment_scores.parquet")
    meta = pq.read_table(
        part.file("metadata.parquet"),
        columns=["duration", "n_words_text", "n_words", "unread"],
    )
    rows = len(meta)
    if not force and out.exists() and pq.ParquetFile(out).metadata.num_rows == rows:
        return part.key, 0
    single_thread()
    assert MODEL is not None, "the duration model is not loaded"
    lang_ids, langs = part_langs(part)
    durations = meta.column("duration").to_numpy().astype(np.float64)
    failed = (
        meta.column("n_words").to_numpy() < meta.column("n_words_text").to_numpy()
    ) | (meta.column("unread").to_numpy() > 0)

    columns: Dict[str, List[np.ndarray]] = defaultdict(list)
    outlier_rows: List[np.ndarray] = []
    outlier_index: List[np.ndarray] = []
    for row, batch in batches(part, Geometry.COLUMNS):
        geo = Geometry(batch)
        span = slice(row, row + geo.n)
        feats = batch_features(
            geo, lang_ids[span], langs, durations[span], MODEL, z_outlier
        )
        failed[span] |= ~geo.consistent
        for name in ("n_phonemes", *FEATURES):
            columns[name].append(feats[name])
        outlier_rows.append(feats["outlier_utterance"] + row)
        outlier_index.append(feats["outlier_index"])

    where = np.concatenate(outlier_rows) if outlier_rows else np.zeros(0, np.int64)
    index = np.concatenate(outlier_index) if outlier_index else np.zeros(0, np.int64)
    order = np.lexsort((index, where))
    offsets = np.concatenate([[0], np.cumsum(np.bincount(where, minlength=rows))])
    outliers = pa.ListArray.from_arrays(
        pa.array(offsets, type=pa.int32()),
        pa.array(np.minimum(index[order], 65535), type=pa.uint16()),
    )
    table = pa.table(
        {
            "n_phonemes": np.concatenate(columns["n_phonemes"]).astype(np.int32),
            **{
                name: np.concatenate(columns[name]).astype(np.float32)
                for name in FEATURES
            },
            "failed": failed,
            "outliers": outliers,
        }
    ).cast(SCORE_SCHEMA)
    write_atomic(out, lambda tmp: pq.write_table(table, tmp, compression="zstd"))
    return part.key, rows


def run_score(
    parts: Sequence[Part], work: Path, jobs: int, z_outlier: float, force: bool
) -> None:
    global MODEL
    MODEL = load_model(work)
    parts = ready(parts, work, "transcript_filter.parquet")
    sized = sorted(
        parts,
        key=lambda p: -pq.ParquetFile(p.file("metadata.parquet")).metadata.num_rows,
    )
    done = sum(
        n
        for _, n in pool_map(
            score_part,
            [(p, work, z_outlier, force) for p in sized],
            jobs,
            "alignment scores",
        )
    )
    print(f"alignment scores: {done:,} utterances scored, {len(parts):,} parts")


# ---------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------


def tail_probability(x: np.ndarray, higher_is_worse: bool) -> np.ndarray:
    """Share of the finite values at least as bad as each value; 1 for NaN."""
    ok = np.isfinite(x)
    ref = np.sort(x[ok] if higher_is_worse else -x[ok])
    v = x if higher_is_worse else -x
    p = np.ones_like(x, dtype=np.float64)
    p[ok] = 1.0 - np.searchsorted(ref, v[ok], side="left") / max(len(ref), 1)
    return p


def fisher_score(features: Dict[str, np.ndarray]) -> np.ndarray:
    """Sum of the negative log tail probabilities of the features (higher is worse)."""
    out = np.zeros(len(next(iter(features.values()))))
    for name, higher_is_worse in FEATURES.items():
        out -= np.log(
            tail_probability(features[name].astype(np.float64), higher_is_worse)
        )
    return out


FILTER_SCHEMA = pa.schema(
    [
        ("keep", pa.bool_()),
        ("reason", pa.dictionary(pa.int8(), pa.string())),
        ("score", pa.float32()),
        ("outliers", pa.list_(pa.uint16())),
    ]
)


def run_apply(
    parts: Sequence[Part], work: Path, drop: float, min_hours: float
) -> List[Dict[str, Any]]:
    """Pool the scores per language, decide, and write `filter.parquet` per part."""
    work = Path(work)
    parts = ready(parts, work, "alignment_scores.parquet")
    blocks: Dict[str, List[np.ndarray]] = defaultdict(list)
    sizes: List[int] = []
    for part in parts:
        meta = pq.read_table(
            part.file("metadata.parquet"), columns=["lang", "duration"]
        )
        scores = pq.read_table(
            part.work(work, "alignment_scores.parquet"),
            columns=[*FEATURES, "failed"],
        )
        if len(scores) != len(meta):
            raise SystemExit(f"{part.key}: scores and metadata differ in rows")
        blocks["lang"].append(np.asarray(meta.column("lang").to_pylist(), dtype=object))
        blocks["duration"].append(meta.column("duration").to_numpy().astype(np.float64))
        blocks["transcript"].append(
            keep_mask(part, work, "transcript_filter.parquet", len(meta))
        )
        blocks["evaluation"].append(
            keep_mask(part, work, "eval_overlap.parquet", len(meta))
        )
        blocks["failed"].append(scores.column("failed").to_numpy().astype(bool))
        for name in FEATURES:
            blocks[name].append(scores.column(name).to_numpy())
        sizes.append(len(meta))
    data = {name: np.concatenate(parts_) for name, parts_ in blocks.items()}
    total = len(data["lang"])

    reason = np.zeros(total, dtype=np.int8)
    score = np.full(total, np.nan, dtype=np.float32)
    langs, lang_id = np.unique(data["lang"].astype(str), return_inverse=True)
    reason[(reason == 0) & ~data["transcript"]] = REASONS.index("transcript")
    reason[(reason == 0) & data["failed"]] = REASONS.index("failed_alignment")
    for k in range(len(langs)):
        rows = np.flatnonzero((lang_id == k) & (reason == 0))
        if not len(rows):
            continue
        value = fisher_score({name: data[name][rows] for name in FEATURES})
        score[rows] = value
        if drop > 0:
            cut = np.quantile(value, 1.0 - drop)
            reason[rows[value > cut]] = REASONS.index("alignment")

    # what overlaps with the evaluation data goes last: the limits of a language are
    # those of all its utterances, so nothing changes for the ones that stay
    reason[(reason == 0) & ~data["evaluation"]] = REASONS.index("evaluation")

    # a language with too little left after the filters is not trained on
    left = (
        np.bincount(
            lang_id, weights=data["duration"] * (reason == 0), minlength=len(langs)
        )
        / 3600.0
    )
    small = left < min_hours
    reason[small[lang_id] & (reason == 0)] = REASONS.index("language")
    if small.any():
        print(
            f"under {min_hours:g} h after the filters, left out: "
            + ", ".join(f"{langs[k]} ({left[k]:.1f} h)" for k in np.flatnonzero(small))
        )

    # per part
    summary: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    start = 0
    for part, size in zip(parts, sizes):
        span = slice(start, start + size)
        start += size
        outliers = pq.read_table(
            part.work(work, "alignment_scores.parquet"), columns=["outliers"]
        ).column("outliers")
        codes = reason[span]
        table = pa.table(
            {
                "keep": codes == 0,
                "reason": pa.DictionaryArray.from_arrays(
                    pa.array(codes, type=pa.int8()), pa.array(list(REASONS))
                ),
                "score": score[span],
                "outliers": outliers,
            }
        ).cast(FILTER_SCHEMA)
        write_atomic(
            part.work(work, "filter.parquet"),
            lambda tmp, table=table: pq.write_table(table, tmp, compression="zstd"),
        )
        for lang in np.unique(lang_id[span]):
            rows = np.flatnonzero(lang_id[span] == lang)
            entry = summary[(part.source.folder, str(langs[lang]))]
            seconds = data["duration"][span][rows]
            entry["utterances"] += len(rows)
            entry["hours"] += seconds.sum() / 3600
            for code, name in enumerate(REASONS):
                entry[f"hours_{name or 'kept'}"] += (
                    seconds[codes[rows] == code].sum() / 3600
                )

    rows_out = []
    for (source, lang), entry in sorted(
        summary.items(), key=lambda kv: (kv[0][1], kv[0][0])
    ):
        rows_out.append(
            {
                "lang": lang,
                "source": source,
                "utterances": int(entry["utterances"]),
                "hours": round(entry["hours"], 2),
                **{
                    f"hours_{name or 'kept'}": round(
                        entry[f"hours_{name or 'kept'}"], 2
                    )
                    for name in REASONS
                },
                "kept_pct": round(
                    100 * entry["hours_kept"] / max(entry["hours"], 1e-9), 2
                ),
            }
        )
    with open(work / "filter.csv", "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    kept = float(data["duration"][reason == 0].sum() / 3600)
    print(
        f"filter: {total:,} utterances, {data['duration'].sum() / 3600:,.0f} h; kept "
        f"{int((reason == 0).sum()):,}, {kept:,.0f} h"
    )
    for code, name in enumerate(REASONS[1:], start=1):
        lost = data["duration"][reason == code].sum() / 3600
        print(
            f"  {name:17s} {int((reason == code).sum()):>10,} utterances {lost:>9,.1f} h"
        )
    return rows_out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["durations", "score", "apply"])
    parser.add_argument("-d", "--datasets", required=True, help="datasets root")
    parser.add_argument("-w", "--work", required=True, help="work root")
    parser.add_argument("--sources", nargs="*", help="only these source folders")
    parser.add_argument("-j", "--jobs", type=int, default=10)
    parser.add_argument(
        "--outlier",
        type=float,
        default=Z_OUTLIER,
        help="spreads over the tempo of its utterance from which a phoneme is unknown",
    )
    parser.add_argument(
        "--drop",
        type=float,
        default=DROP,
        help="share of the scored utterances of a language to leave out",
    )
    parser.add_argument(
        "--min-hours",
        type=float,
        default=0.0,
        help="leave out a language with fewer hours than this left after the filters",
    )
    parser.add_argument("--force", action="store_true", help="redo what is there")
    args = parser.parse_args(argv)

    parts = find_parts(Path(args.datasets), args.sources)
    if not parts:
        raise SystemExit(f"no processed dataset under {args.datasets}")
    work = Path(args.work)
    if args.step == "durations":
        run_durations(parts, work, args.jobs)
    elif args.step == "score":
        run_score(parts, work, args.jobs, args.outlier, args.force)
    else:
        run_apply(parts, work, args.drop, args.min_hours)


if __name__ == "__main__":
    main()
