"""
Alignments in Parquet: one row per utterance, words, phonemes and punctuation together.

The per-utterance JSON pair of the English pipeline (`{name}.seamless.json` for the word
aligner, `{name}.json` for the phonemes) costs two inodes and ~7 kB per 10 s of speech.
Here an utterance is one row of list columns:

    path         string        protocol path of the utterance
    text_norm    string        normalized transcript the phonemes were made from
    word         list<string>  the aligned words, punctuation stripped
    word_start   list<int32>   ms, from the word aligner (Seamless / MMS)
    word_end     list<int32>   ms
    word_score   list<uint8>   word aligner confidence, 0..255 for 0..1
    word_nph     list<uint8>   phonemes of every word
    phone        list<string>  all phonemes of the utterance, flat
    phone_start  list<int32>   ms, from Clap-IPA
    phone_end    list<int32>   ms
    punct        list<string>  punctuation marks
    punct_pos    list<uint16>  number of words before each mark (`np.insert` position)

Times are integer milliseconds on the timeline of the processed audio - after the silence
trimming - which is the timeline of the Mimi codes: frame = ms // 80. Words the aligners
lost are not in the lists; `n_words_text` of the metadata says how many the text had.

Timestamps are delta-coded and the strings dictionary-coded before zstd, which is where
the size goes: about a tenth of the JSON pair. `to_legacy` rebuilds the dictionary the
JSON held, for the stages that still read that layout.
"""

from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

import pyarrow as pa
import pyarrow.parquet as pq

ALIGNMENT_COLUMNS = [
    ("word", pa.list_(pa.string())),
    ("word_start", pa.list_(pa.int32())),
    ("word_end", pa.list_(pa.int32())),
    ("word_score", pa.list_(pa.uint8())),
    ("word_nph", pa.list_(pa.uint8())),
    ("phone", pa.list_(pa.string())),
    ("phone_start", pa.list_(pa.int32())),
    ("phone_end", pa.list_(pa.int32())),
    ("punct", pa.list_(pa.string())),
    ("punct_pos", pa.list_(pa.uint16())),
]
ALIGNMENT_NAMES = [name for name, _ in ALIGNMENT_COLUMNS]
_DELTA = ("word_start", "word_end", "phone_start", "phone_end")


def write_table(table: pa.Table, path: Union[str, Path]) -> None:
    """Write `table`, timestamps delta-coded, everything else dictionary-coded."""
    names = set(table.schema.names)
    delta = {f"{name}.list.element": "DELTA_BINARY_PACKED" for name in _DELTA}
    delta = {k: v for k, v in delta.items() if k.split(".")[0] in names}
    plain = [name for name in table.schema.names if name not in _DELTA]
    tmp = Path(str(path) + ".tmp")
    pq.write_table(
        table,
        tmp,
        compression="zstd",
        compression_level=9,
        use_dictionary=plain,
        column_encoding=delta or None,
    )
    tmp.replace(path)


def rows_to_table(rows: Sequence[Dict[str, Any]], schema: pa.Schema) -> pa.Table:
    """A table of `schema` out of row dictionaries; missing keys become nulls."""
    columns = {
        field.name: pa.array([row.get(field.name) for row in rows], type=field.type)
        for field in schema
    }
    return pa.table(columns, schema=schema)


def resolve_overlaps(starts: List[int], ends: List[int], word_nph: List[int]) -> int:
    """
    Make the phoneme times of an utterance non-decreasing across words, in place.

    Clap-IPA aligns chunks of a few words, each cut with some audio around it, and where
    two neighbouring words fall into different chunks that audio is the same stretch
    seen twice: the last phoneme of one word can end after the first phoneme of the next
    one starts. The two are made to meet halfway, and whatever of the next word still
    starts before that point is moved up to it. Returns how many word boundaries were
    moved; a second call moves none.
    """
    moved, pos = 0, 0
    for count in word_nph[:-1]:
        pos += count
        last, first = pos - 1, pos  # of the word, of the word after it
        if starts[first] >= ends[last]:
            continue
        # halfway, but never before the last phoneme of the word has started
        floor = max((ends[last] + starts[first]) // 2, starts[last])
        ends[last] = floor
        k = first
        while k < len(starts) and starts[k] < floor:
            starts[k] = floor
            ends[k] = max(ends[k], floor)
            floor = ends[k]
            k += 1
        moved += 1
    return moved


def to_legacy(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    A row as the `{name}.json` of the English pipeline:

        {"words": [{"text", "start", "end", "phonemes": [[phone, start, end], ...]}],
         "punctuation": [[mark, position], ...]}

    in seconds. A word runs from its first phoneme to its last, as it does there.
    """
    words: List[Dict[str, Any]] = []
    pos = 0
    for text, count in zip(row["word"], row["word_nph"]):
        phonemes = [
            [
                row["phone"][k],
                row["phone_start"][k] / 1000.0,
                row["phone_end"][k] / 1000.0,
            ]
            for k in range(pos, pos + count)
        ]
        pos += count
        words.append(
            {
                "text": text,
                "start": phonemes[0][1],
                "end": phonemes[-1][2],
                "phonemes": phonemes,
            }
        )
    punctuation = [[m, int(p)] for m, p in zip(row["punct"], row["punct_pos"])]
    return {"words": words, "punctuation": punctuation}


class AlignmentStore:
    """Read access to an `alignment.parquet`, by row or in order."""

    def __init__(self, path: Union[str, Path]):
        self.file = pq.ParquetFile(path)
        self.num_rows = self.file.metadata.num_rows
        self._starts = [0]
        for g in range(self.file.num_row_groups):
            self._starts.append(
                self._starts[-1] + self.file.metadata.row_group(g).num_rows
            )
        self._group: Optional[int] = None
        self._rows: List[Dict[str, Any]] = []

    def __len__(self) -> int:
        return self.num_rows

    def __getitem__(self, row: int) -> Dict[str, Any]:
        """Row `row`; the row group it lives in is decoded once and kept."""
        if not 0 <= row < self.num_rows:
            raise IndexError(row)
        lo, hi = 0, len(self._starts) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self._starts[mid] <= row:
                lo = mid
            else:
                hi = mid
        if self._group != lo:
            self._rows = self.file.read_row_group(lo).to_pylist()
            self._group = lo
        return self._rows[row - self._starts[lo]]

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        for batch in self.file.iter_batches(batch_size=4096):
            yield from batch.to_pylist()
