"""
The character error rate of FLEURS-Multilingual-102 as the protocol of OmniVoice scores it
(omnivoice/eval/wer/fleurs.py): Omnilingual ASR (`omniASR_LLM_Unlimited_7B_v2`) told the
language of the text, the text normalisation of Omnilingual ASR (`omni_text_norm.py`),
spaces of the normalised text kept as `|` and the rest compared a character at a time.
The CER of a language is the sum of its errors over the sum of its characters; the
score of the set is the mean of its languages (the macro average of the paper), with the
number of languages at a CER of 5%, 10% and 20% or below.

Two differences from the scorer of OmniVoice. Urdu and Greek are recognised in their own
script (`urd_Arab`, `ell_Grek`), where OmniVoice tells the recogniser romanised Urdu and
Cypriot Greek; `--protocol-languages` does as OmniVoice, for the numbers of the paper.
And a batch that fails (Omnilingual ASR takes
40 s of audio at most) is not left out, which would drop the language, but recognised a
file at a time, and a file that still fails is scored as recognised empty.

Omnilingual ASR pins packages the TTS model cannot use, so this runs in an environment
of its own with `omnilingual-asr` and `jiwer` installed (and `huggingface_hub` when the
set is not given with -dd); it reads the audio `run.py -d fleurs` wrote:

    python -m voxtream.utils.test.fleurs_cer -r /path/to/output/directory

A language the model does not speak is read by a stand-in (`stand_ins.py`, the
`stand_in` column of `summary_cer.csv`) and recognised as the language of the set; the
summary also has the mean CER of the languages the model speaks itself.

It writes, for each language directory, `cer_omniasr.csv` (the recognised text a file)
and `cer_omniasr.txt`, and `summary_cer.csv` and `cer_omniasr.txt` for the set; a
`summary.csv` of run.py gets a `cer` column. A language already recognised is scored
again from its csv, not recognised again.
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional

from voxtream.utils.test.fleurs import (
    OMNIASR_MODEL,
    omniasr_languages,
    prepare_fleurs,
    read_fleurs,
)
from voxtream.utils.test.omni_text_norm import text_normalize
from voxtream.utils.test.stand_ins import STAND_INS, is_native

SCORE_NAME = "cer_omniasr"
SCORE_COLUMNS = ["path", "cer", "errors", "characters", "text", "pred_text"]
THRESHOLDS = (5.0, 10.0, 20.0)

# Chinese and Japanese characters, between which the protocol removes spaces
CJK_RANGE = r"一-鿿぀-ゟ゠-ヿ　-〿"


def clean_cjk_spaces(text: str) -> str:
    """The spaces next to a Chinese or Japanese character removed, and the others
    collapsed (as the protocol does)."""
    text = re.sub(f"([{CJK_RANGE}])\\s+([{CJK_RANGE}])", r"\1\2", text)
    text = re.sub(f"([{CJK_RANGE}])\\s+", r"\1", text)
    text = re.sub(f"\\s+([{CJK_RANGE}])", r"\1", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def prepare_sentence(text: str, asr_language: str) -> str:
    """The text as the protocol compares it: normalised for its language (the ISO 639-3
    code of `asr_language`, `eng` of `eng_Latn`), its spaces written `|` and a space
    between every two characters."""
    text = text_normalize(
        text,
        iso_code=asr_language[:3],
        lower_case=True,
        remove_numbers=False,
        remove_brackets=False,
    )
    text = clean_cjk_spaces(text).replace(" ", "|")

    return " ".join(text)


def character_errors(text: str, pred_text: str, asr_language: str) -> tuple[int, int]:
    """The errors (substitutions, deletions and insertions) of `pred_text` against
    `text`, and the characters of `text`, as the protocol counts them."""
    import jiwer

    truth = prepare_sentence(text, asr_language)
    hypothesis = prepare_sentence(pred_text, asr_language)
    # the protocol counts the characters with split(" "), so an empty text is one
    characters = len(truth.split(" "))
    if not hypothesis:
        return len(truth.split()), characters
    out = jiwer.process_words(truth, hypothesis)

    return out.substitutions + out.deletions + out.insertions, characters


def language_cer(errors: int, characters: int) -> float:
    """The CER of a language in percent, rounded as the protocol rounds it."""
    return round(errors / characters * 100, 2)


def transcribe_robust(
    transcribe: Callable[[list[str], list[str]], list[str]],
    paths: list[str],
    asr_language: str,
    batch_size: int,
) -> list[str]:
    """
    The recognised text of every file. A batch that fails is recognised a file at a
    time, and a file that still fails (longer than the 40 s of Omnilingual ASR) gets an
    empty text, so that it counts as wrong rather than as missing.
    """
    texts = []
    for start in range(0, len(paths), batch_size):
        batch = paths[start : start + batch_size]
        try:
            texts += transcribe(batch, [asr_language] * len(batch))
            continue
        except Exception as error:  # noqa: BLE001 - any failure of the recogniser
            print(f"a batch of {asr_language} failed ({error}); a file at a time")
        for path in batch:
            try:
                texts += transcribe([path], [asr_language])
            except Exception as error:  # noqa: BLE001
                print(f"{path} not recognised, scored as empty: {error}")
                texts.append("")

    return texts


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict], columns: list[str]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def score_language(
    rows: list[dict],
    results_dir: Path,
    asr_language: str,
    file_ext: str,
    get_transcribe: Callable[[], Callable[[list[str], list[str]], list[str]]],
    batch_size: int,
) -> Optional[dict]:
    """
    The scores of a language of the set, written into its directory. Its texts are
    recognised unless its csv has all of them already; `get_transcribe` gives the
    recogniser, which is loaded only then.

    Returns:
        `texts`, `missing` (texts without audio), `errors`, `characters` and `cer`;
        None when none of its texts has audio
    """
    subset = rows[0]["subset"]
    scores_dir = results_dir / subset
    found = []
    for row in rows:
        audio_path = (results_dir / row["path"]).with_suffix(f".{file_ext}")
        if audio_path.exists():
            found.append((row, audio_path))
    if not found:
        return None
    if len(found) < len(rows):
        print(f"{subset}: {len(rows) - len(found)} of {len(rows)} texts have no audio")

    csv_path = scores_dir / f"{SCORE_NAME}.csv"
    known = {}
    if csv_path.exists():
        known = {row["path"]: row["pred_text"] for row in read_rows(csv_path)}
    names = [audio_path.stem for _, audio_path in found]
    if not all(name in known for name in names):
        transcribe = get_transcribe()
        print(f"== {subset} ({asr_language}): recognising {len(found)} files")
        pred_texts = transcribe_robust(
            transcribe, [str(path) for _, path in found], asr_language, batch_size
        )
        known = dict(zip(names, pred_texts))

    scored = []
    for (row, _), name in zip(found, names):
        errors, characters = character_errors(row["text"], known[name], asr_language)
        scored.append(
            {
                "path": name,
                "cer": round(errors / characters * 100, 2),
                "errors": errors,
                "characters": characters,
                "text": row["text"],
                "pred_text": known[name],
            }
        )
    write_rows(csv_path, scored, SCORE_COLUMNS)

    errors = sum(row["errors"] for row in scored)
    characters = sum(row["characters"] for row in scored)
    cer = language_cer(errors, characters)
    (scores_dir / f"{SCORE_NAME}.txt").write_text(
        f"CER: {cer}%\n"
        f"model: {OMNIASR_MODEL}, language: {asr_language}\n"
        f"errors: {errors} / {characters} characters, {len(scored)} texts\n"
    )

    return {
        "texts": len(scored),
        "missing": len(rows) - len(found),
        "errors": errors,
        "characters": characters,
        "cer": cer,
    }


def set_summary(table: list[dict]) -> str:
    """The score of the set: the mean CER of its languages, the number of languages at
    each threshold and the CER of all its characters together; and the mean CER of the
    languages the model speaks itself, those not read by a stand-in."""
    cers = [row["cer"] for row in table]
    native = [row["cer"] for row in table if is_native(row["subset"])]
    lines = [
        f"Macro-average CER over {len(cers)} languages: {sum(cers) / len(cers):.2f}%"
    ]
    if native and len(native) < len(cers):
        lines.append(
            f"Macro-average CER over the {len(native)} languages the model speaks "
            f"itself: {sum(native) / len(native):.2f}% (the other {len(cers) - len(native)} "
            "are read by a stand-in, stand_ins.py)"
        )
    for threshold in THRESHOLDS:
        count = sum(cer <= threshold for cer in cers)
        lines.append(f"Languages with CER <= {threshold:g}%: {count}/{len(cers)}")
    errors = sum(row["errors"] for row in table)
    characters = sum(row["characters"] for row in table)
    lines.append(f"Overall CER: {language_cer(errors, characters)}%")

    return "\n".join(lines)


def add_to_summary(summary_path: Path, table: list[dict]):
    """The CER of every language as a column `cer` of the summary.csv of run.py."""
    rows = read_rows(summary_path)
    cers = {row["subset"]: row["cer"] for row in table}
    columns = list(rows[0]) if rows else ["subset"]
    if "cer" not in columns:
        columns.append("cer")
    for row in rows:
        row["cer"] = cers.get(row["subset"], "")
    write_rows(summary_path, rows, columns)


def init_omniasr(model_card: str, device: str):
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    pipeline = ASRInferencePipeline(model_card=model_card, device=device)

    def transcribe(paths: list[str], languages: list[str]) -> list[str]:
        return pipeline.transcribe(paths, lang=languages, batch_size=len(paths))

    return transcribe


def main(
    results_dir: Path,
    dataset_dir: Optional[Path] = None,
    languages: Optional[list[str]] = None,
    file_ext: str = "flac",
    model_card: str = OMNIASR_MODEL,
    device: str = "cuda",
    batch_size: int = 50,
    protocol_languages: bool = False,
):
    """
    Args:
        results_dir: the output directory of `run.py -d fleurs`
        languages: the languages to score (codes of the set or of the data plan); None
            is every language with audio in `results_dir`
        protocol_languages: tell the recogniser the languages as OmniVoice does (Urdu
            romanised, Greek Cypriot), for the scores of the paper; by default Urdu and
            Greek are recognised in their own script
    """
    dataset_dir = prepare_fleurs(dataset_dir)
    asr_languages = omniasr_languages(protocol_languages)
    by_subset = defaultdict(list)
    for row in read_fleurs(dataset_dir, languages):
        by_subset[row["subset"]].append(row)

    loaded = []

    def get_transcribe():
        if not loaded:
            loaded.append(init_omniasr(model_card, device))
        return loaded[0]

    table = []
    for subset, rows in by_subset.items():
        if not (results_dir / subset).is_dir():
            if languages:
                print(f"{subset}: no audio in {results_dir}")
            continue
        scores = score_language(
            rows,
            results_dir,
            asr_languages[subset],
            file_ext,
            get_transcribe,
            batch_size,
        )
        if scores is None:
            continue
        table.append(
            {
                "subset": subset,
                "language": rows[0]["language"],
                "language_name": rows[0]["language_name"],
                "asr_language": asr_languages[subset],
                # the language that read the text, where the model does not speak it
                "stand_in": STAND_INS.get(subset, ""),
                **scores,
            }
        )
        print(f"{subset}: CER {scores['cer']}%")
    if not table:
        raise ValueError(f"no audio of the set in {results_dir}")

    write_rows(results_dir / "summary_cer.csv", table, list(table[0]))
    summary = set_summary(table)
    (results_dir / f"{SCORE_NAME}.txt").write_text(summary + "\n")
    if (results_dir / "summary.csv").exists():
        add_to_summary(results_dir / "summary.csv", table)
    print()
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "-r", "--results-dir", required=True, help="Output directory of run.py"
    )
    parser.add_argument(
        "-dd",
        "--dataset-dir",
        default=None,
        help="Directory of the set (default: downloaded into the Hugging Face cache)",
    )
    parser.add_argument(
        "-l",
        "--language",
        default=None,
        help="Languages to score, comma-separated (default: all with audio)",
    )
    parser.add_argument("-e", "--file-ext", default="flac", help="Audio file extension")
    parser.add_argument("--model-card", default=OMNIASR_MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument(
        "--protocol-languages",
        action="store_true",
        help="Tell the recogniser the languages as OmniVoice does, for the numbers of "
        "the paper: Urdu as romanised (urd_Latn) and Greek as Cypriot "
        "(ell_Grek_cypr1249). By default they are urd_Arab and ell_Grek",
    )
    args = parser.parse_args()

    main(
        results_dir=Path(args.results_dir),
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else None,
        languages=args.language.split(",") if args.language else None,
        file_ext=args.file_ext,
        model_card=args.model_card,
        device=args.device,
        batch_size=args.batch_size,
        protocol_languages=args.protocol_languages,
    )
