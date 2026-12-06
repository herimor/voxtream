"""
Phoneme statistics of the processed datasets, for the design of a multilingual
phoneme vocabulary.

    python -m voxtream.utils.dataset.multilingual.phoneme_stats -d /data \
        --english valid_phoneme_vocab.json -o meta

counts the phonemes of every `alignment.parquet` under the dataset roots (per source
and language; a language done shard by shard is counted over the shards that passed
their check), splits every phoneme two ways and writes the tables listed at the end of
this text.

`current` is what `phoneme_vocab.PhonemeVocab.normalize` does, without its vocabulary:
an edge "." or "," is dropped, a run of length marks is one, a leading stress mark is
the prefix, a trailing length mark the suffix, and a root that is its own repetition
("ææ") is its half where the language has the half.

`extended` goes on the same way for what the other languages add - it is the split
of `phoneme_vocab.split`, which a vocabulary with tones and marks uses. A phoneme is

    root     the letters that are left
    stress   "ˈ" or "ˌ", wherever it stands
    length   "ː" at the end of what is left, or a doubled root ("ss" is a long "s")
    tone     the tone letters "˥˦˧˨˩", with the glottal mark "ˀ" among them (Mandarin,
             Cantonese, Vietnamese, Thai, Burmese, Punjabi)
    marks    what else is written on a letter: palatalized "ʲ" (the Slavic soft
             consonants), aspirated "ʰ", nasalized, syllabic, voiceless, dental, ...

and a tie bar ("t͡s") and two letters that are another letter's look-alike ("ε", "g")
are spelled the usual way. A length mark inside a root ("ɔːɹ") stays, as it does now.

The tables are of the languages that have at least `--min-hours` in the table of
hours (`--hours`, `lang` and `hours_total`), of the languages named with `--always`,
and of English. English is not in the datasets: its roots and counts are those of
`--english`, split the extended way too, and it is a language like the others in the
tables of roots. It has no stored phonemes, so `attributes.csv`, `raw_phonemes.csv`,
`datasets.csv` and `raw_counts.csv` are without it.

The vocabulary is the extended roots that are worth a token: the roots of English,
and every root that has at least `--vocab-min-count` tokens in the other languages
together (10,000: enough left to learn from if half of the data is filtered out later)
and is at least `--vocab-min-share` of the tokens of one of them (0.1 %: a phoneme of
that language, not a slip). The values of the tone and of the marks are held to the
same count.

    valid_phoneme_vocab.json       {root: tokens}, most frequent first, as the English
                                   file `PhonemeVocab.from_counts` reads
    valid_phoneme_attributes.json  the stress marks, tones, marks and combinations of
                                   marks that are kept, and those that are not
    vocab_candidates.csv           every root, where it is most at home, and why it is
                                   in the vocabulary or not

Tables (CSV, most frequent first):

    phonemes_pooled.csv           the extended roots of all languages together
    phonemes_pooled_current.csv   the same for the current roots
    phonemes_by_language.csv      the extended roots of every language
    phonemes_by_language_current.csv
    english_overlap.csv           what every language shares with the English roots
    attributes.csv                stress, length, tone and marks: values and counts
    raw_phonemes.csv              every phoneme as stored, and how it is split
    languages.csv, datasets.csv   sizes per language and per source and language
    raw_counts.csv                the counts everything is made of
"""

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from voxtream.utils.dataset.phoneme_vocab import (
    LENGTH_MARK as LENGTH,
    STRESS_MARKS as STRESS,
    Parts,
    halved,
    letters,
    split as extended,
)

EDGE_ARTIFACTS = ".,"
# a phoneme of a language is one of its inventory from this share of its tokens on:
# below it are slips of the phonemizers, a few tokens each
MIN_SHARE = 1e-4
ENGLISH = "en"
# a root of the vocabulary has this many tokens outside English, and is this share of
# the tokens of at least one language
VOCAB_MIN_COUNT = 10_000
VOCAB_MIN_SHARE = 1e-3

SOURCES = [
    ("FLEURS-R", "fleurs-r"),
    ("Common Voice 22", "commonvoice22-sidon"),
    ("Emilia", "emilia"),
    ("Webinars", "webinars"),
    ("CML-TTS", "cml-tts"),
    ("IndicVoices-R", "indicvoices-r"),
    ("Nord-Parl-TTS", "nord-parl-tts"),
    ("WorldSpeech", "worldspeech"),
    ("KazakhTTS2", "kazakh-tts"),
    ("EuroSpeech", "eurospeech"),
    ("viVoice", "vivoice"),
    ("SASPEECH", "saspeech"),
    ("Rasa", "rasa"),
    ("Amharic TTS Clean", "amharic-tts-clean"),
    ("AkylAI", "akylai"),
    ("ClArTTS", "clartts"),
    ("OpenSLR 32", "openslr-32"),
    ("CoRal-TTS", "coral-tts"),
    ("WAXAL", "waxal"),
    ("ManaTTS", "mana-tts"),
    ("TatarTTS", "tatar-tts"),
    ("Dialogs", "dialogs-ru"),
    ("BU-TTS", "bu-tts"),
    ("FeruzaSpeech", "feruza-speech"),
    ("YO-CPT-ru", "yo-cpt-ru"),
]


def current(phone: str) -> Parts:
    """A phoneme as `PhonemeVocab.normalize` splits it, before its vocabulary."""
    ph = phone.strip().strip(EDGE_ARTIFACTS)
    while LENGTH * 2 in ph:
        ph = ph.replace(LENGTH * 2, LENGTH)
    stress = ""
    if ph[:1] and ph[:1] in STRESS:
        stress, ph = ph[0], ph[1:]
    length = ""
    if ph.endswith(LENGTH):
        length, ph = LENGTH, ph[: -len(LENGTH)]
    return Parts(ph, stress, length)


def extended_roots(phones: Dict[str, int]) -> Counter:
    roots: Counter = Counter()
    for phone, count in phones.items():
        roots[extended(phone).root] += count
    return roots


def current_roots(phones: Dict[str, int]) -> Counter:
    """The current roots of a language, a repetition as its half where that is one."""
    roots: Counter = Counter()
    for phone, count in phones.items():
        roots[current(phone).root] += count
    out: Counter = Counter()
    for root, count in roots.items():
        half = halved(root)
        out[half if half in roots else root] += count
    return out


# ---------------------------------------------------------------------------
# counting
# ---------------------------------------------------------------------------


def folders(root: Path) -> Iterator[Path]:
    """The outputs under a dataset root: itself, its languages, their checked shards."""
    if (root / "alignment.parquet").exists():
        yield root
    for entry in sorted(root.iterdir()):
        # folders of re-aligned copies of utterances inside a dataset: not a
        # dataset of their own
        if not entry.is_dir() or entry.name in ("renormalize", "rephonemize"):
            continue
        if (entry / "alignment.parquet").exists():
            yield entry
        elif (entry / "shards").is_dir():
            for shard in sorted((entry / "shards").iterdir()):
                report = shard / "verify.json"
                if (
                    report.exists()
                    and json.loads(report.read_text()).get("ok")
                    and (shard / "alignment.parquet").exists()
                ):
                    yield shard


def count(datasets: Path, threads: int = 4) -> List[Dict[str, Any]]:
    """Phoneme counts, utterances and hours of every source and language."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pa.set_cpu_count(threads)
    pa.set_io_thread_count(threads)
    counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    sizes: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    started = time.time()
    for source, name in SOURCES:
        if not (datasets / name).is_dir():
            continue
        for folder in folders(datasets / name):
            meta = pq.read_table(
                folder / "metadata.parquet", columns=["lang", "duration"]
            )
            langs = meta.column("lang").to_pylist()
            seconds = meta.column("duration").to_numpy()
            file = pq.ParquetFile(folder / "alignment.parquet")
            if file.metadata.num_rows != len(langs):
                raise SystemExit(f"{folder}: alignment and metadata differ in rows")
            row = 0
            for batch in file.iter_batches(batch_size=50_000, columns=["phone"]):
                column, at = batch.column(0), 0
                while at < batch.num_rows:  # a run of one language
                    lang, end = langs[row + at], at + 1
                    while end < batch.num_rows and langs[row + end] == lang:
                        end += 1
                    key = (source, lang)
                    phones = pc.list_flatten(column.slice(at, end - at))
                    for item in pc.value_counts(phones).to_pylist():
                        counts[key][item["values"]] += item["counts"]
                    sizes[key]["utterances"] += end - at
                    sizes[key]["seconds"] += float(seconds[row + at : row + end].sum())
                    at = end
                row += batch.num_rows
            print(f"[{time.time() - started:5.0f}s] {source}: {folder}", flush=True)
    return [
        {
            "source": source,
            "lang": lang,
            "utterances": sizes[source, lang]["utterances"],
            "hours": round(sizes[source, lang]["seconds"] / 3600, 2),
            "phones": dict(phones),
        }
        for (source, lang), phones in counts.items()
    ]


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------


def write(path: Path, header: List[str], rows: List[List[Any]]) -> None:
    with open(path, "w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.4f}" if whole else ""


def leading(by_lang: Dict[str, int], limit: int = 6) -> str:
    """The languages a thing is most frequent in, with their counts."""
    top = sorted(by_lang.items(), key=lambda kv: -kv[1])[:limit]
    return " ".join(f"{lang}:{count}" for lang, count in top)


def inventory(roots: Counter) -> List[str]:
    """The roots of a language that are no slips, most frequent first."""
    floor = MIN_SHARE * sum(roots.values())
    return [root for root, count in roots.most_common() if count >= floor and root]


def pooled_table(
    per_lang: Dict[str, Counter], english: Dict[str, int]
) -> List[List[Any]]:
    total: Counter = Counter()
    langs: Dict[str, Dict[str, int]] = defaultdict(dict)
    regular: Counter = Counter()
    for lang, roots in per_lang.items():
        for root, tokens in roots.items():
            total[root] += tokens
            langs[root][lang] = tokens
        for root in inventory(roots):
            regular[root] += 1
    tokens_all, running, rows = sum(total.values()), 0, []
    for rank, (root, tokens) in enumerate(total.most_common(), 1):
        running += tokens
        rows.append(
            [rank, root, tokens, pct(tokens, tokens_all), pct(running, tokens_all)]
            + [len(langs[root]), regular[root], leading(langs[root])]
            + [int(root in english), english.get(root, 0)]
            + [tokens - langs[root].get(ENGLISH, 0)]
        )
    return rows


POOLED_HEADER = [
    "rank",
    "phoneme",
    "tokens",
    "share_pct",
    "cumulative_pct",
    "languages",
    "languages_regular",
    "top_languages",
    "in_english",
    "english_tokens",
    "tokens_without_english",
]


def vocabulary(
    per_lang: Dict[str, Counter],
    english: Dict[str, int],
    min_count: int = VOCAB_MIN_COUNT,
    min_share: float = VOCAB_MIN_SHARE,
) -> List[Dict[str, Any]]:
    """
    Every extended root with what decides whether it is of the vocabulary.

    `per_lang` are the roots of the languages but English. A root is valid if it is a
    root of English, or has `min_count` tokens in `per_lang` together and `min_share`
    of the tokens of one of its languages. Most frequent first, English counted in.
    """
    totals = {lang: sum(roots.values()) for lang, roots in per_lang.items()}
    count: Counter = Counter()
    for roots in per_lang.values():
        count.update(roots)
    rows = []
    for root in set(count) | set(english):
        if not root:
            continue
        share, home = max(
            (
                (roots.get(root, 0) / totals[lang], lang)
                for lang, roots in per_lang.items()
            ),
            default=(0.0, ""),
        )
        at_home = sum(
            roots.get(root, 0) >= min_share * totals[lang]
            for lang, roots in per_lang.items()
        )
        if root in english:
            valid, why = True, "a root of English"
        elif count[root] < min_count:
            valid, why = False, f"under {min_count} tokens"
        elif share < min_share:
            valid, why = False, f"under {100 * min_share:g} % of every language"
        else:
            valid, why = True, f"{100 * share:.2f} % of {home}"
        rows.append(
            {
                "phoneme": root,
                "tokens": count[root] + english.get(root, 0),
                "tokens_without_english": count[root],
                "top_language": home if share else "",
                "top_share_pct": f"{100 * share:.4f}",
                "languages_at_share": at_home,
                "in_english": int(root in english),
                "valid": int(valid),
                "why": why,
            }
        )
    rows.sort(key=lambda row: (-row["tokens"], row["phoneme"]))
    return rows


def kept_values(
    values: Dict[Tuple[str, str], Dict[str, int]], kind: str, min_count: int
) -> Dict[str, Dict[str, int]]:
    """The values of an attribute with their tokens: those of the count, and the rest."""
    counts = {
        value: sum(by.values())
        for (name, value), by in values.items()
        if name == kind and value != "none"
    }
    ordered = sorted(counts.items(), key=lambda kv: -kv[1])
    return {
        "valid": {value: n for value, n in ordered if n >= min_count},
        "dropped": {value: n for value, n in ordered if n < min_count},
    }


def tables(
    counted: List[Dict[str, Any]],
    english_path: Path,
    names: Dict[str, str],
    out: Path,
    english_hours: float = 0.0,
    vocab_min_count: int = VOCAB_MIN_COUNT,
    vocab_min_share: float = VOCAB_MIN_SHARE,
) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    with open(english_path, encoding="utf8") as f:
        english_now: Dict[str, int] = json.load(f)
    # the English roots, split the extended way like everything else
    english_ext: Counter = Counter()
    for root, tokens in english_now.items():
        english_ext[extended(root).root] += tokens

    raw: Dict[str, Counter] = defaultdict(Counter)
    hours: Counter = Counter()
    for entry in counted:
        raw[entry["lang"]].update(entry["phones"])
        hours[entry["lang"]] += entry["hours"]
    now = {lang: current_roots(phones) for lang, phones in raw.items()}
    ext = {lang: extended_roots(phones) for lang, phones in raw.items()}
    # English: a language of the tables of roots, with the counts of its vocabulary
    now[ENGLISH] = Counter(english_now)
    ext[ENGLISH] = english_ext
    hours[ENGLISH] = english_hours
    order = sorted(now, key=lambda lang: -sum(now[lang].values()))
    stored = [lang for lang in order if lang != ENGLISH]

    def name(lang: str) -> str:
        return names.get(lang, lang)

    write(out / "phonemes_pooled.csv", POOLED_HEADER, pooled_table(ext, english_ext))
    write(
        out / "phonemes_pooled_current.csv",
        POOLED_HEADER,
        pooled_table(now, english_now),
    )
    for file, per_lang, english in (
        ("phonemes_by_language.csv", ext, english_ext),
        ("phonemes_by_language_current.csv", now, english_now),
    ):
        rows = []
        for lang in order:
            tokens_lang = sum(per_lang[lang].values())
            for rank, (root, tokens) in enumerate(per_lang[lang].most_common(), 1):
                rows.append(
                    [lang, name(lang), rank, root, tokens, pct(tokens, tokens_lang)]
                    + [int(root in english)]
                )
        write(
            out / file,
            ["lang", "language", "rank", "phoneme", "tokens", "share_pct"]
            + ["in_english"],
            rows,
        )

    # --- overlap with English --------------------------------------------
    rows = []
    for lang in stored:
        tokens_lang = sum(raw[lang].values())
        row: List[Any] = [lang, name(lang), round(hours[lang], 1), tokens_lang]
        for per_lang, english in ((ext, english_ext), (now, english_now)):
            roots = per_lang[lang]
            own = inventory(roots)
            shared = [root for root in own if root in english]
            covered = sum(tokens for root, tokens in roots.items() if root in english)
            union = len(set(own) | set(english))
            row += [len(own), len(shared), pct(len(shared), len(own))]
            row += [pct(len(shared), len(english)), pct(len(shared), union)]
            row += [pct(covered, tokens_lang)]
            if per_lang is ext:
                missing = [root for root in own if root not in english]
                row.append(" ".join(missing))
        rows.append(row)
    rows.sort(key=lambda r: (-float(r[6]), -float(r[9])))
    columns = ["phonemes", "shared", "overlap_pct", "english_covered_pct"]
    columns += ["jaccard_pct", "tokens_covered_pct"]
    write(
        out / "english_overlap.csv",
        ["lang", "language", "hours", "tokens"]
        + columns
        + ["not_in_english"]
        + [f"{column}_current" for column in columns],
        rows,
    )

    # --- attributes, raw phonemes ----------------------------------------
    values: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    split: Dict[str, Dict[str, int]] = defaultdict(dict)
    for lang, phones in raw.items():
        for phone, tokens in phones.items():
            parts = extended(phone)
            split[phone][lang] = tokens
            values["stress", parts.stress or "none"][lang] += tokens
            values["length", parts.length or "none"][lang] += tokens
            values["tone", parts.tone or "none"][lang] += tokens
            values["marks", parts.marks or "none"][lang] += tokens
            for mark in filter(None, parts.marks.split("+")):
                values["mark", mark][lang] += tokens
            spelled = letters(phone).root.rstrip(LENGTH)
            if halved(spelled) != spelled:
                values["doubled", parts.root][lang] += tokens
    tokens_all = sum(sum(phones.values()) for phones in raw.values())
    rows = [
        [kind, value, sum(by.values()), pct(sum(by.values()), tokens_all), len(by)]
        + [leading(by)]
        for (kind, value), by in values.items()
    ]
    kinds = ["stress", "length", "tone", "marks", "mark", "doubled"]
    rows.sort(key=lambda r: (kinds.index(r[0]), -r[2]))
    write(
        out / "attributes.csv",
        ["attribute", "value", "tokens", "share_pct", "languages", "top_languages"],
        rows,
    )
    rows = []
    for phone, by in sorted(split.items(), key=lambda kv: -sum(kv[1].values())):
        parts = extended(phone)
        rows.append(
            [phone, sum(by.values()), len(by), leading(by, 4), current(phone).root]
            + list(parts)
        )
    write(
        out / "raw_phonemes.csv",
        ["raw", "tokens", "languages", "top_languages", "root_current"]
        + ["root", "stress", "length", "tone", "marks"],
        rows,
    )

    # --- vocabulary ---------------------------------------------------------
    candidates = vocabulary(
        {lang: ext[lang] for lang in stored},
        english_ext,
        vocab_min_count,
        vocab_min_share,
    )
    valid = {row["phoneme"] for row in candidates if row["valid"]}
    write(
        out / "vocab_candidates.csv",
        list(candidates[0]),
        [list(row.values()) for row in candidates],
    )
    with open(out / "valid_phoneme_vocab.json", "w", encoding="utf8") as f:
        kept = {r["phoneme"]: r["tokens"] for r in candidates if r["valid"]}
        json.dump(kept, f, ensure_ascii=False, indent=4)
    attributes: Dict[str, Any] = {"min_count": vocab_min_count}
    for kind, key in (("stress", "stress"), ("length", "length"), ("tone", "tone")):
        attributes[key] = kept_values(values, kind, vocab_min_count)
    attributes["mark"] = kept_values(values, "mark", vocab_min_count)
    attributes["mark_combinations"] = kept_values(values, "marks", vocab_min_count)
    with open(out / "valid_phoneme_attributes.json", "w", encoding="utf8") as f:
        json.dump(attributes, f, ensure_ascii=False, indent=2)

    def outside(roots: Counter) -> str:
        return pct(
            sum(n for root, n in roots.items() if root not in valid),
            sum(roots.values()),
        )

    # --- sizes --------------------------------------------------------------
    def sizes(phones: Dict[str, int]) -> List[Any]:
        now_roots, ext_roots = current_roots(phones), extended_roots(phones)
        tones = {extended(phone).tone for phone in phones} - {""}
        return [sum(phones.values()), len(phones), len(now_roots), len(ext_roots)] + [
            len(inventory(now_roots)),
            len(inventory(ext_roots)),
            len(tones),
            outside(ext_roots),
        ]

    english_sizes = [sum(english_now.values()), "", len(english_now), len(english_ext)]
    english_sizes += [len(inventory(now[ENGLISH])), len(inventory(ext[ENGLISH])), 0]
    english_sizes += [outside(ext[ENGLISH])]
    header = ["tokens", "raw_phonemes", "roots_current", "roots_extended"]
    header += ["regular_current", "regular_extended", "tones", "not_in_vocab_pct"]
    write(
        out / "languages.csv",
        ["lang", "language", "hours"] + header,
        [
            [lang, name(lang), round(hours[lang], 1)]
            + (sizes(raw[lang]) if lang != ENGLISH else english_sizes)
            for lang in order
        ],
    )
    write(
        out / "datasets.csv",
        ["source", "lang", "language", "utterances", "hours"] + header,
        [
            [e["source"], e["lang"], name(e["lang"]), e["utterances"], e["hours"]]
            + sizes(e["phones"])
            for e in sorted(counted, key=lambda e: (e["source"], -e["hours"]))
        ],
    )
    write(
        out / "raw_counts.csv",
        ["source", "lang", "raw", "tokens"],
        [
            [e["source"], e["lang"], phone, tokens]
            for e in counted
            for phone, tokens in sorted(e["phones"].items(), key=lambda kv: -kv[1])
        ],
    )

    pooled_now: Counter = Counter()
    pooled_ext: Counter = Counter()
    for lang in now:
        pooled_now.update(now[lang])
        pooled_ext.update(ext[lang])
    return {
        "languages": len(now),
        "hours": round(sum(hours.values()), 1),
        "tokens": tokens_all,
        "raw_phonemes": len(split),
        "roots_current": len(pooled_now),
        "roots_extended": len(pooled_ext),
        "english_roots": len(english_now),
        "english_roots_extended": len(english_ext),
        "vocab_roots": len(valid),
        "vocab_min_count": vocab_min_count,
        "vocab_min_share": vocab_min_share,
    }


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("-d", "--datasets", help="folder of the dataset roots")
    p.add_argument("--english", required=True, help="{root: count} of English")
    p.add_argument("-o", "--out", required=True, help="folder of the tables")
    p.add_argument(
        "--counts", help="counts of an earlier run (json), not counted again"
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--hours", help="csv with `lang` and `hours_total` per language")
    p.add_argument("--min-hours", type=float, default=10.0)
    p.add_argument(
        "--always", default="cmn", help="languages taken whatever --hours says"
    )
    p.add_argument("--english-hours", type=float, default=0.0)
    p.add_argument("--vocab-min-count", type=int, default=VOCAB_MIN_COUNT)
    p.add_argument("--vocab-min-share", type=float, default=VOCAB_MIN_SHARE)
    args = p.parse_args(argv)

    out = Path(args.out)
    if args.counts and Path(args.counts).exists():
        with open(args.counts, encoding="utf8") as f:
            counted = json.load(f)
    elif args.datasets:
        counted = count(Path(args.datasets), args.threads)
        if args.counts:
            with open(args.counts, "w", encoding="utf8") as f:
                json.dump(counted, f, ensure_ascii=False)
    else:
        p.error("give --datasets, or --counts of an earlier run")
    from voxtream.utils.text.languages import LANGUAGES

    names = {code: language.name for code, language in LANGUAGES.items()}
    names[ENGLISH] = "English"
    if args.hours:
        with open(args.hours, newline="", encoding="utf8") as f:
            listed = {row["lang"]: row["hours_total"] for row in csv.DictReader(f)}
        wanted = {lang for lang, h in listed.items() if float(h) >= args.min_hours}
        wanted |= {code for code in args.always.split(",") if code}
        left_out = sorted({e["lang"] for e in counted} - wanted)
        counted = [e for e in counted if e["lang"] in wanted]
        print(f"left out, under {args.min_hours:g} h: {' '.join(left_out)}")
    summary = tables(
        counted,
        Path(args.english),
        names,
        out,
        args.english_hours,
        args.vocab_min_count,
        args.vocab_min_share,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
