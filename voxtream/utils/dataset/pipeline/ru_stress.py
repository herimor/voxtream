"""
Word stress of the Russian utterances of a processed dataset, placed with RUAccent.

    python -m voxtream.utils.dataset.pipeline.ru_stress DATASET_DIR --gpu 4

reads `alignment.parquet` of a pipeline output (and `metadata.parquet` for the language
of a row) and writes, next to them and without touching them,

    stress.parquet   path, text_stressed, word_stressed
    stress.json      what was run and what came of it

(or into `--output`, for a trial).

`word_stressed` has one form per word of the `word` column of `alignment.parquet`, in
the same order: the word with a `+` before its stressed vowel and with its `ё`
restored ("все" -> "вс+ё"). A word RUAccent leaves without a stress (a preposition, a
particle, a word in Latin letters) is given back as it is.

A dataset that comes with its stresses marked needs no RUAccent: `--column NAME` takes
them from the column `NAME` of `metadata.parquet`, the text of the utterance with a `+`
before every stressed vowel ("Прив+ет, м+ир!"), which a driver carried through from
its protocol (`text_stress` of YO-CPT-ru). The two files are the same, the forms are
those of that text, and `stress.json` names the column in place of the model. It runs
on a CPU in the environment of the pipeline.

That text writes a number in digits, and the normalizer spells numbers out before
anything is stressed, so the words of a number are not in it. RUAccent reads the
normalized text of such an utterance - as it does for a dataset without marks and at
inference - and its forms are taken for those words alone (`fill_absent`); the other
words keep the stress of the dataset. `stress.json` counts them under `absent_words`.
Without the `ruaccent` package they have the empty form, and `--place` leaves them
the stress of espeak-ng.

RUAccent is run as `voxtream/utils/text/stress.py` sets it up, the same way as at
inference. On a GPU it needs `onnxruntime-gpu`, which cannot be installed next to the
`onnxruntime` of the pipeline environment, so this step has an environment of its own
(see the README). The parts are written under `stress/` as they are finished and a
stopped run goes on from them.

    python -m voxtream.utils.dataset.pipeline.ru_stress DATASET_DIR --place

puts the stress of `stress.parquet` on the Russian phonemes of `alignment.parquet`:
the Russian mark (`stress.RU_STRESS`) where the form has the stress, none of the
marks of espeak-ng (`stress.place_stress`). Only the marks change - not the
phonemes, their number or their times. The first `alignment.parquet` is kept as
`alignment.before-stress.parquet`, the alignment checks of `utterance_check` are run
on the result, and `stress.json` gets a record of the run under `placed`.
"""

import argparse
import json
import multiprocessing
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

from voxtream.utils.text.ru import stress
from voxtream.utils.text.ru.stress import MARK, MODEL

LANG = "ru"
CHUNK = 1000
BATCH = 2000  # alignment rows a batch, for `place`
BACKUP = "alignment.before-stress.parquet"

SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("text_stressed", pa.string()),
        ("word_stressed", pa.list_(pa.string())),
    ]
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# RUAccent, one copy per worker process
_ACCENT = None


def _start(model: str, device: str, workdir: Optional[str]) -> None:
    global _ACCENT
    _ACCENT = stress.load(model, device, workdir, threads=1)


def _work(job: Tuple[int, List[Tuple[str, str, List[str]]]]):
    index, rows = job
    out, total = [], {"missing": 0, "retried": 0, "failed": 0}
    for path, text, words in rows:
        stressed, forms, counts = stress.stress(_ACCENT, text, words)
        out.append((path, stressed, forms))
        for name, value in counts.items():
            total[name] += value
    return index, out, total


# ---------------------------------------------------------------------------
# A dataset
# ---------------------------------------------------------------------------


def russian_rows(folder: Path, lang: str = LANG) -> List[Tuple[str, str, List[str]]]:
    """(path, text, words) of the utterances of `lang`, in the order of the alignment."""
    meta = pq.read_table(folder / "metadata.parquet", columns=["path", "lang"])
    wanted = {
        path
        for path, code in zip(
            meta.column("path").to_pylist(), meta.column("lang").to_pylist()
        )
        if code == lang
    }
    rows = []
    source = pq.ParquetFile(folder / "alignment.parquet")
    for batch in source.iter_batches(50_000, columns=["path", "text_norm", "word"]):
        for path, text, words in zip(
            batch.column("path").to_pylist(),
            batch.column("text_norm").to_pylist(),
            batch.column("word").to_pylist(),
        ):
            if path in wanted:
                rows.append((path, text or "", list(words or [])))
    return rows


def column_rows(
    folder: Path, column: str, lang: str = LANG
) -> List[Tuple[str, str, List[str]]]:
    """(path, text with its stresses, words) of the utterances of `lang`: the text is
    that of the column `column` of the metadata, the words those of the alignment."""
    meta = pq.ParquetFile(folder / "metadata.parquet")
    if column not in meta.schema_arrow.names:
        raise SystemExit(f"{folder}: metadata.parquet has no column {column!r}")
    table = meta.read(columns=["path", "lang", column])
    marked = {
        path: text or ""
        for path, code, text in zip(
            table.column("path").to_pylist(),
            table.column("lang").to_pylist(),
            table.column(column).to_pylist(),
        )
        if code == lang
    }
    return [
        (path, marked[path], words) for path, _, words in russian_rows(folder, lang)
    ]


def accent_forms(
    rows: List[Tuple[str, str, List[str]]],
    model: str = MODEL,
    models: Optional[str] = None,
    workers: int = 4,
) -> Tuple[Dict[str, Tuple[str, List[str]]], Dict[str, int]]:
    """
    RUAccent on the CPU for a few utterances, `rows` as `russian_rows` gives them: the
    stressed text and the forms by path, and the counts of `stress.stress`.
    """
    import importlib.util

    if importlib.util.find_spec("ruaccent") is None:
        raise ImportError("ruaccent is not installed")
    # every process has a part to read
    size = max(1, min(CHUNK, -(-len(rows) // max(workers, 1))))
    jobs = [
        (index, rows[start : start + size])
        for index, start in enumerate(range(0, len(rows), size))
    ]
    fresh: Dict[str, Tuple[str, List[str]]] = {}
    totals = {"missing": 0, "retried": 0, "failed": 0}
    context = multiprocessing.get_context("spawn")
    with context.Pool(
        min(max(workers, 1), len(jobs)),
        initializer=_start,
        initargs=(model, "CPU", models),
    ) as pool:
        for _, out, counts in pool.imap_unordered(_work, jobs):
            for path, stressed, forms in out:
                fresh[path] = (stressed, forms)
            for name, value in counts.items():
                totals[name] += value
    return fresh, totals


def absent(forms: List[str], words: List[str]) -> List[int]:
    """Which words have no form and can be read by RUAccent: a Cyrillic vowel in them."""
    if len(forms) != len(words):
        return []
    return [
        k
        for k, (form, word) in enumerate(zip(forms, words))
        if not form and any(ch in stress.VOWEL_LETTERS for ch in word)
    ]


Stressed = Tuple[str, str, List[str]]


def fill_absent(
    out: List[Stressed], folder: Path, args: argparse.Namespace
) -> Tuple[List[Stressed], Dict]:
    """
    RUAccent for the words the text of a dataset does not have.

    The text with the stress marks of a dataset writes a number in digits, and the
    normalizer spells it out: "В 12 лет" has no stress for "двенадцать". RUAccent reads
    the normalized text of such an utterance, as it does for a dataset without marks
    and at inference, and its forms are taken for those words alone; every other word
    keeps the stress of the dataset.

    Args:
        out: (path, text with marks, forms) of the utterances, "" the form of a word
            that text did not have
        folder: the pipeline output they are of
    Returns:
        the same with those forms filled in, and what was done, for `stress.json`
    """
    counts: Dict = {"utterances": 0, "words": 0}
    if not any("" in forms for _, _, forms in out):
        return out, counts
    texts = {
        path: (text, words) for path, text, words in russian_rows(folder, args.lang)
    }
    gaps = {
        path: absent(forms, texts[path][1]) for path, _, forms in out if path in texts
    }
    todo = [(path, *texts[path]) for path, where in gaps.items() if where]
    counts = {"utterances": len(todo), "words": sum(map(len, gaps.values()))}
    if not todo:
        return out, counts
    log(
        f"{folder}: {counts['words']:,} words of {len(todo):,} utterances are not in "
        "the text of the dataset; RUAccent reads them"
    )
    try:
        fresh, totals = accent_forms(todo, args.model, args.models, args.workers)
    except ImportError:
        log("ruaccent is not installed: those words keep the stress of espeak-ng")
        return out, dict(counts, tool="espeak")
    filled = []
    for path, marked, forms in out:
        where = gaps.get(path)
        if where:
            read = fresh[path][1]
            forms = [read[k] if k in where else form for k, form in enumerate(forms)]
        filled.append((path, marked, forms))
    counts.update(
        tool="ruaccent",
        homograph_model=args.model,
        words_not_found=totals["missing"],
        utterances_read_in_pieces=totals["retried"],
        words_not_read=totals["failed"],
    )
    return filled, counts


def write_column(folder: Path, out: List[Stressed]) -> Dict:
    """The rows as `stress.parquet`, and their counts."""
    table = pa.Table.from_arrays(
        [pa.array(column) for column in zip(*out)], schema=SCHEMA
    )
    part = folder / "stress.column.parquet"
    pq.write_table(table, part)
    counts = summary(folder, [part])
    part.unlink()
    return counts


def read_absent(folder: Path, args: argparse.Namespace) -> Dict:
    """
    `fill_absent` for a folder that has the stresses of its dataset in `stress.parquet`
    already. Returns what was done; "words" is 0 when there was nothing to do.
    """
    table = pq.read_table(folder / "stress.parquet")
    out = list(zip(*(table.column(name).to_pylist() for name in SCHEMA.names)))
    filled, counts = fill_absent(out, folder, args)
    if counts.get("tool") != "ruaccent":
        return counts
    path = folder / "stress.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    record.update(write_column(folder, filled))
    record["absent_words"] = dict(counts, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return counts


def from_column(args: argparse.Namespace) -> None:
    """The stresses a dataset marked in its own text, as the labels of this step."""
    source = Path(args.folder)
    folder = Path(args.output or args.folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "stress.json").exists() and not args.force:
        log(f"{folder}: stress.json is there, nothing to do")
        return
    rows = column_rows(source, args.column, args.lang)
    if not rows:
        raise SystemExit(f"{source}: no utterances of {args.lang!r}")
    if args.limit:
        rows = rows[: args.limit]
    out, missing, unmarked = [], 0, 0
    for path, marked, words in rows:
        # the marks of the text and no other "+": "2+2" is not a stress
        _, marked = stress.split_written_stress(marked)
        # a word the text does not have - a number it writes in digits, which the
        # normalizer spelled out - gets no form here, where a form without a mark
        # would say that it has no stress: RUAccent reads those below
        forms, lost = stress.stressed_words(marked, words, absent="")
        out.append((path, marked, forms))
        missing += lost
        unmarked += MARK not in marked
    out, absent_words = fill_absent(out, source, args)
    record = {
        "lang": args.lang,
        "tool": "dataset",
        "column": args.column,
        "mark": MARK,
        **write_column(folder, out),
        "words_not_found": missing,
        "utterances_without_a_mark": unmarked,
        "absent_words": absent_words,
    }
    (folder / "stress.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    )
    log(f"{folder}: {json.dumps(record, ensure_ascii=False)}")


def summary(folder: Path, parts: List[Path]) -> Dict:
    """The parts as one table, and the counts of what is in it."""
    table = pa.concat_tables([pq.read_table(part) for part in parts])
    pq.write_table(table, folder / "stress.parquet.tmp", compression="zstd")
    os.replace(folder / "stress.parquet.tmp", folder / "stress.parquet")
    words = marked = restored = 0
    for forms in table.column("word_stressed").to_pylist():
        words += len(forms)
        marked += sum(MARK in form for form in forms)
        restored += sum("ё" in form.lower() for form in forms)
    return {
        "utterances": table.num_rows,
        "words": words,
        "words_with_a_stress": marked,
        "words_with_yo": restored,
    }


def run(args: argparse.Namespace) -> None:
    source = Path(args.folder)
    folder = Path(args.output or args.folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "stress.json").exists() and not args.force:
        log(f"{folder}: stress.json is there, nothing to do")
        return
    rows = russian_rows(source, args.lang)
    if not rows:
        raise SystemExit(f"{source}: no utterances of {args.lang!r}")
    if args.limit:
        rows = rows[: args.limit]
    jobs = [
        (index, rows[start : start + CHUNK])
        for index, start in enumerate(range(0, len(rows), CHUNK))
    ]
    parts_dir = folder / "stress"
    parts_dir.mkdir(exist_ok=True)

    def part(index: int) -> Path:
        return parts_dir / f"part-{index:05d}.parquet"

    todo = [job for job in jobs if not part(job[0]).exists()]
    log(
        f"{folder}: {len(rows):,} utterances in {len(jobs)} parts, "
        f"{len(jobs) - len(todo)} done"
    )

    device = "CPU"
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        device = "CUDA"
    totals = {"missing": 0, "retried": 0, "failed": 0}
    counts_file = parts_dir / "counts.json"
    if counts_file.exists():
        totals = json.loads(counts_file.read_text())
    started, done = time.time(), 0
    if todo:
        context = multiprocessing.get_context("spawn")
        with context.Pool(
            args.workers, initializer=_start, initargs=(args.model, device, args.models)
        ) as pool:
            for index, out, counts in pool.imap_unordered(_work, todo):
                table = pa.Table.from_arrays(
                    [pa.array(column) for column in zip(*out)], schema=SCHEMA
                )
                pq.write_table(table, part(index).with_suffix(".tmp"))
                os.replace(part(index).with_suffix(".tmp"), part(index))
                for name, value in counts.items():
                    totals[name] += value
                counts_file.write_text(json.dumps(totals))
                done += 1
                if done % 10 == 0 or done == len(todo):
                    rate = done * CHUNK / (time.time() - started)
                    left = (len(todo) - done) * CHUNK / max(rate, 1e-9) / 60
                    log(
                        f"{done}/{len(todo)} parts, {rate:.0f} utterances/s, "
                        f"about {left:.0f} min left"
                    )

    from importlib.metadata import version

    import onnxruntime
    import ruaccent  # noqa: F401

    record = {
        "lang": args.lang,
        "tool": "ruaccent",
        "ruaccent": version("ruaccent"),
        "onnxruntime": onnxruntime.__version__,
        "homograph_model": args.model,
        "use_dictionary": True,
        "tiny_mode": False,
        "fixed_words": stress.FIXED,
        "mark": MARK,
        **summary(folder, [part(index) for index, _ in jobs]),
        "words_not_found": totals["missing"],
        "utterances_read_in_pieces": totals["retried"],
        "words_not_read": totals["failed"],
    }
    (folder / "stress.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    )
    shutil.rmtree(parts_dir)
    log(f"{folder}: {json.dumps(record, ensure_ascii=False)}")


def _placed(row: Dict, forms: Optional[List[str]], counts: Dict[str, int]) -> Dict:
    """An alignment row with the Russian stress mark where `forms` put it."""
    if forms is not None and len(forms) != len(row["word"]):
        forms = None
    counts["utterances"] += 1
    counts["without_forms"] += forms is None
    phones, at = [], 0
    for k, size in enumerate(row["word_nph"]):
        word = row["phone"][at : at + size]
        at += size
        new, source = stress.place_stress(word, forms[k] if forms else None)
        counts["words"] += 1
        counts[source] += 1
        before = [j for j, ph in enumerate(word) if ph[:1] in ("ˈ", stress.RU_STRESS)]
        after = [j for j, ph in enumerate(new) if ph[:1] == stress.RU_STRESS]
        counts["moved"] += source == "ruaccent" and before != after
        phones.extend(new)
    return row if phones == row["phone"] else dict(row, phone=phones)


def place(folder: Path, lang: str = LANG) -> Dict[str, int]:
    """The Russian stress mark on the phonemes of `folder`, where `stress.parquet` puts
    it; the counts of where the marks came from."""
    from voxtream.utils.dataset.pipeline import utterance_check
    from voxtream.utils.dataset.pipeline.alignment_store import write_table

    folder = Path(folder)
    meta = pq.read_table(folder / "metadata.parquet", columns=["path", "lang"])
    stored = pq.read_table(folder / "alignment.parquet", columns=["path"])
    if stored.column("path").to_pylist() != meta.column("path").to_pylist():
        raise SystemExit(f"{folder}: alignment and metadata are not the same rows")
    langs = meta.column("lang").to_pylist()
    table = pq.read_table(folder / "stress.parquet", columns=["path", "word_stressed"])
    forms = dict(
        zip(table.column("path").to_pylist(), table.column("word_stressed").to_pylist())
    )
    counts = dict.fromkeys(
        ("utterances", "words", "ruaccent", "unstressed", "espeak"), 0
    )
    counts.update(without_forms=0, moved=0)

    # a batch without an utterance of the language is never turned into Python objects
    parts, row = [], 0
    for batch in pq.ParquetFile(folder / "alignment.parquet").iter_batches(BATCH):
        here = langs[row : row + batch.num_rows]
        row += batch.num_rows
        chunk = pa.Table.from_batches([batch])
        if lang in here:
            rows = chunk.to_pylist()
            for k, code in enumerate(here):
                if code == lang:
                    rows[k] = _placed(rows[k], forms.get(rows[k]["path"]), counts)
            chunk = pa.Table.from_pylist(rows, schema=chunk.schema)
        parts.append(chunk)
    if not counts["utterances"]:
        raise SystemExit(f"{folder}: no utterances of {lang}")

    if not (folder / BACKUP).exists():
        shutil.copy2(folder / "alignment.parquet", folder / BACKUP)
    write_table(pa.concat_tables(parts), folder / "alignment.parquet")
    frame = pq.read_table(folder / "metadata.parquet").to_pandas()
    faults = utterance_check.alignment_faults(folder, frame)
    if any(faults.values()):
        raise SystemExit(f"{folder}: the alignment checks fail after placing: {faults}")
    path = folder / "stress.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    record.setdefault("placed", []).append(
        dict(counts, mark=stress.RU_STRESS, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    )
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    log(f"{folder}: {json.dumps(counts)}")
    return counts


def placed(folder: Path) -> bool:
    """True if the stress of `stress.json` has been put on the phonemes of `folder`."""
    path = Path(folder) / "stress.json"
    return path.exists() and bool(json.loads(path.read_text()).get("placed"))


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", help="a pipeline output with alignment.parquet")
    parser.add_argument("--lang", default=LANG)
    parser.add_argument("--model", default=MODEL, help="RUAccent homograph model")
    parser.add_argument("--models", help="folder of the RUAccent model files")
    parser.add_argument("--gpu", type=int, help="GPU to run on; CPU without it")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("-o", "--output", help="where to write; the folder itself")
    parser.add_argument("--limit", type=int, default=0, help="first utterances only")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--column",
        help="take the stresses the dataset marked in this column of the metadata, "
        "not those of RUAccent",
    )
    parser.add_argument(
        "--place",
        action="store_true",
        help="put the stress of stress.parquet on the phonemes of alignment.parquet",
    )
    args = parser.parse_args(argv)
    if args.place:
        place(Path(args.folder), args.lang)
        return
    if args.limit and not args.output:
        parser.error("--limit is for a trial: give it an --output of its own")
    if args.column:
        from_column(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
