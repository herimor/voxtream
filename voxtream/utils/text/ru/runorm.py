"""
Russian transcripts spelled out with RUNorm (https://github.com/Den4ikAI/runorm) before
they reach the phonemizer:

    python -m voxtream.utils.text.ru.runorm -m /data/webinars/ru/protocol.parquet --gpu 0

rewrites the `text` column of a protocol and keeps what it was in `source_text`.

An automatic transcript writes numbers in digits ("139 задач", "2 в 6 степени") and
keeps Latin words and abbreviations as they are. espeak-ng reads a number without its
context - always the nominative cardinal - so the phonemes of such a word are often not
what was said, and the pipeline sends every utterance with a digit to the MMS aligner.
RUNorm reads a sentence with three small models (a tagger, a T5 that inflects numbers
and expands abbreviations, a T5 that writes Latin words in Cyrillic) and returns it in
words: "сто тридцать девять задач", "задание восемнадцатое".

It is not always right. Seen on webinar transcripts with the `small` model: an ordinal
where a cardinal was said ("в 6 раз" as "в шестой раз"), two numbers around a comma
read as one decimal, and, in a long sentence with many numbers, the reading of another
number. The last is caught here: `guard_numbers` takes the model's reading of an integer
only if it spells that integer, and keeps the plain cardinal otherwise. The `big` model
is 2.5 times slower and changed numbers as well, so `small` is the default. RUNorm also
lowercases a sentence but for its first letter.

The models run on one GPU in `--procs` processes of one thread each (0.5 s a segment of
25 s in one process). The work is done in chunks kept in `normalize/` next to the
protocol, so a run that stopped continues; the directory is removed at the end. A text
RUNorm fails on stays as it was.

Needs `pip install --no-deps runorm razdel`. The models are public and are downloaded
without a token.
"""

import argparse
import os
import re
import shutil
import time
import warnings
from pathlib import Path
from typing import Any, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

MODEL_SIZE = "small"
SOURCE_COLUMN = "source_text"
CHUNK_ROWS = 500

_normalizer: Any = None


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def model_repos(size: str) -> List[str]:
    return [
        "RUNorm/RUNorm-tagger",
        "RUNorm/RUNorm-kirillizator",
        f"RUNorm/RUNorm-normalizer-{size}",
    ]


# Endings of an ordinal ("пятый", "пятого", "пятой" ...).
_E = "(?:ый|ий|ой|ая|ое|ого|ому|ую|ым|ом|ые|ых|ыми|ою|ей|ье|ья|ью|ьего|ьей|ьих|ьим)"
# A numeral in any of its forms, cardinal or ordinal -> its value.
_NUMERALS = [
    (0, r"нол\w*|нул\w*"),
    (1, r"один|одн\w+|перв\w+"),
    (2, r"два|две|двух|двум|двумя|втор\w+"),
    (3, r"три|тр[её]х|тр[её]м|тремя|трет\w+"),
    (4, r"четыре|четыр[её]х|четыр[её]м|четырьмя|четв[её]рт\w+"),
    (5, rf"пять|пяти|пятью|пят{_E}"),
    (6, rf"шесть|шести|шестью|шест{_E}"),
    (7, r"семь|семи|семью|седьм\w+"),
    (8, rf"восемь|восьми|восемью|восьмью|восьм{_E}"),
    (9, rf"девять|девяти|девятью|девят{_E}"),
    (10, rf"десять|десяти|десятью|десят{_E}"),
    (11, r"одиннадцат\w+"),
    (12, r"двенадцат\w+"),
    (13, r"тринадцат\w+"),
    (14, r"четырнадцат\w+"),
    (15, r"пятнадцат\w+"),
    (16, r"шестнадцат\w+"),
    (17, r"семнадцат\w+"),
    (18, r"восемнадцат\w+"),
    (19, r"девятнадцат\w+"),
    (20, r"двадцат\w+"),
    (30, r"тридцат\w+"),
    (40, r"сорок|сорока|сороков\w+"),
    (50, r"пят(?:ь|и)десят\w*"),
    (60, r"шест(?:ь|и)десят\w*"),
    (70, r"сем(?:ь|и)десят\w*"),
    (80, r"(?:восемь|восьми)десят\w*"),
    (90, r"девяност\w+"),
    (100, rf"сто|ста|сот{_E}"),
    (200, r"двести|двухсот\w*|двумстам|двумястами|двухстах"),
    (300, r"триста|тр[её]хсот\w*|тр[её]мстам|тремястами|тр[её]хстах"),
    (400, r"четыреста|четыр[её]хсот\w*|четыр[её]мстам|четырьмястами|четыр[её]хстах"),
    (500, r"пят(?:ь|и|ью)(?:сот\w*|стам|стами|стах)"),
    (600, r"шест(?:ь|и|ью)(?:сот\w*|стам|стами|стах)"),
    (700, r"сем(?:ь|и|ью)(?:сот\w*|стам|стами|стах)"),
    (800, r"(?:восемь|восьми|восемью|восьмью)(?:сот\w*|стам|стами|стах)"),
    (900, r"девят(?:ь|и|ью)(?:сот\w*|стам|стами|стах)"),
    (1000, r"тысяч\w*"),
    (10**6, r"миллион\w*"),
    (10**9, r"миллиард\w*"),
]
_NUMERAL_RES = [(value, re.compile(pattern)) for value, pattern in _NUMERALS]
_SLOT_RE = re.compile(r"\[([^\]]+)\]<extra_id_(\d+)>")
_PREDICTION_RE = re.compile(r"\<extra_id_(\d+)\>(.+?)(?=\<extra_id_\d+\>|</s>)")


def spoken_value(words: str) -> Optional[int]:
    """The integer that `words` spell, in any case or as an ordinal; None if none."""
    total = current = 0
    tokens = words.lower().split()
    if not tokens:
        return None
    for token in tokens:
        values = [v for v, pattern in _NUMERAL_RES if pattern.fullmatch(token)]
        if not values:
            return None
        value = values[0]
        if value >= 1000:
            total += max(current, 1) * value
            current = 0
        else:
            current += value
    return total + current


def guard_numbers(normalizer) -> None:
    """
    Make `normalizer` keep the value of a number.

    RUNorm marks a number in the sentence as `[its cardinal reading]<extra_id_N>` and
    takes the model's answer for slot N. In a long sentence with many numbers the model
    now and then answers with the number of another slot. Here an answer is taken only
    if it spells the value of its slot; otherwise the cardinal reading stays, which is
    what espeak-ng would have said. `normalizer.restored` counts those.
    """
    normalizer.restored = 0

    def construct_answer(prompt: str, prediction: str) -> str:
        answers = {
            match[1]: match[2].strip()
            for match in _PREDICTION_RE.finditer(prediction.replace("\n", " "))
        }
        while True:
            slot = _SLOT_RE.search(prompt)
            if not slot:
                return prompt
            answer = answers.get(slot[2], slot[1])
            value = spoken_value(slot[1])
            if value is not None and spoken_value(answer) != value:
                answer = slot[1]
                normalizer.restored += 1
            prompt = prompt[: slot.start()] + answer + prompt[slot.end() :]

    normalizer.construct_answer = construct_answer


def load(device: str, size: str = MODEL_SIZE, cache: Optional[str] = None):
    """A RUNorm normalizer on `device`, with `guard_numbers`."""
    import transformers
    from runorm import RUNorm

    warnings.filterwarnings("ignore")
    transformers.logging.set_verbosity_error()
    normalizer = RUNorm()
    normalizer.load(model_size=size, device=device, workdir=cache)
    guard_numbers(normalizer)
    return normalizer


def normalize(normalizer, text: str) -> Tuple[str, bool, int]:
    """
    `text` spelled out, whether RUNorm did it, and how many numbers were put back as
    cardinals by `guard_numbers`. A text RUNorm fails on is returned as it is.
    """
    before = getattr(normalizer, "restored", 0)
    try:
        out = " ".join(normalizer.norm(text).split())
    except Exception:
        return text, False, 0
    restored = getattr(normalizer, "restored", 0) - before
    return (out, True, restored) if out else (text, False, 0)


def is_normalized(protocol_path: Path) -> bool:
    return SOURCE_COLUMN in pq.read_schema(protocol_path).names


def _init_worker(gpu: int, size: str, cache: str) -> None:
    import torch

    global _normalizer
    torch.set_num_threads(1)
    _normalizer = load(f"cuda:{gpu}", size, cache)


def _normalize_chunk(job: Tuple[int, List[str], str]) -> Tuple[int, int, int]:
    index, texts, part_path = job
    results = [normalize(_normalizer, text) for text in texts]
    table = pa.table(
        {
            "text": pa.array([r[0] for r in results], pa.string()),
            "ok": pa.array([r[1] for r in results], pa.bool_()),
            "restored": pa.array([r[2] for r in results], pa.int32()),
        }
    )
    tmp = Path(part_path + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(part_path)
    return index, len(texts), sum(not r[1] for r in results)


def normalize_protocol(
    protocol_path: Path, gpu: int, procs: int, size: str = MODEL_SIZE
) -> None:
    """Spell out the `text` column of a protocol; the original goes to `source_text`."""
    import multiprocessing

    from huggingface_hub import constants, snapshot_download

    protocol_path = Path(protocol_path)
    if is_normalized(protocol_path):
        log("normalize: the protocol is normalized already")
        return
    table = pq.read_table(protocol_path)
    texts = table.column("text").to_pylist()
    parts_dir = protocol_path.parent / "normalize"
    parts_dir.mkdir(exist_ok=True)
    chunks = [
        (i, texts[start : start + CHUNK_ROWS], str(parts_dir / f"part-{i:05d}.parquet"))
        for i, start in enumerate(range(0, len(texts), CHUNK_ROWS))
    ]
    todo = [job for job in chunks if not Path(job[2]).exists()]
    log(
        f"normalize: {len(texts):,} texts with RUNorm ({size}), {len(todo)} of "
        f"{len(chunks)} chunks to do, {procs} processes on GPU {gpu}"
    )
    if todo:
        cache = str(constants.HF_HUB_CACHE)
        for repo in model_repos(size):
            snapshot_download(repo, cache_dir=cache, token=False)
        # the workers find the models in the cache and do not go to the network
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        done, failed, t0 = 0, 0, time.perf_counter()
        context = multiprocessing.get_context("spawn")
        with context.Pool(
            min(procs, len(todo)), _init_worker, (gpu, size, cache)
        ) as pool:
            for n, (_, count, bad) in enumerate(
                pool.imap_unordered(_normalize_chunk, todo), 1
            ):
                done += count
                failed += bad
                if n % 20 == 0 or n == len(todo):
                    elapsed = time.perf_counter() - t0
                    log(
                        f"  [{n}/{len(todo)}] {done:,} texts, {failed:,} left as "
                        f"they were, {done / elapsed:.1f} texts/s"
                    )

    normalized: List[str] = []
    kept = restored = 0
    for _, chunk, part_path in chunks:
        part = pq.read_table(part_path)
        if part.num_rows != len(chunk):
            raise SystemExit(f"{part_path} does not match the protocol; delete it")
        normalized.extend(part.column("text").to_pylist())
        kept += part.num_rows - sum(part.column("ok").to_pylist())
        restored += sum(part.column("restored").to_pylist())
    position = table.schema.get_field_index("text")
    table = table.set_column(position, SOURCE_COLUMN, table.column("text"))
    table = table.append_column("text", pa.array(normalized, pa.string()))
    tmp = Path(str(protocol_path) + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(protocol_path)  # the protocol is normalized from here on
    shutil.rmtree(parts_dir)
    changed = sum(a != b for a, b in zip(normalized, texts))
    log(
        f"normalize: {changed:,} of {len(texts):,} texts changed, {kept:,} left as "
        f"they were because RUNorm failed on them; {restored:,} numbers kept as "
        "cardinals because the model wrote another number"
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "-m", "--protocol", required=True, help="protocol.parquet to rewrite"
    )
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--procs", type=int, default=10, help="processes, a thread each")
    p.add_argument("--size", default=MODEL_SIZE, choices=("small", "medium", "big"))
    args = p.parse_args()
    normalize_protocol(Path(args.protocol), args.gpu, args.procs, args.size)


if __name__ == "__main__":
    main()
