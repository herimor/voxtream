"""
The scores of Higgs-Multilingual-Eval for audio that `run.py -d higgs` wrote, computed by
the scorer of the benchmark itself (`score.py` of
https://github.com/boson-ai/Higgs-Multilingual-Eval, a clone at `UPSTREAM_COMMIT`): the
WER/CER of Omnilingual ASR (`omniASR_LLM_7B_v2`, told the language) after its text
normalisation, each sample capped at 100% (`wer_c100`, the headline), and the speaker
similarity of the WavLM-Large UniSpeech finetune. Its code is run as it is: the benchmark
asks that nothing of it be changed, so that the numbers compare with its leaderboard.

The benchmark runs every model on all 110 languages, those it does not list as well, and
scores what it says; a request a model refuses or fails counts as 100% error. `run.py`
has a language VoXtream does not speak read by the closest one it does (`stand_ins.py`).
The scorer of the benchmark averages the languages it is given, so this adds
`summary_110.json`: the same averages with every language of the set that has no score
at 100% WER/CER and no SIM, as the leaderboard counts a request that fails, and over the
languages the model speaks itself (`native`). And `leaderboard.csv`: the models of the
leaderboard of the clone next to this one, averaged over all 110 languages as the
leaderboard has them, over the languages this model speaks itself, and over those
scored here.

The benchmark wants Python 3.10 or 3.11 and pins its packages, so this runs in an
environment of its own (the README of this directory has the recipe):

    python -m voxtream.utils.test.higgs_score -r /path/to/output/directory \\
        -dd /path/to/higgs-multilingual-eval --higgs-repo /path/to/Higgs-Multilingual-Eval

The results go to `<output directory>/higgs_results` (`per_sample.jsonl`,
`per_language.csv`, `summary.json` of the scorer, `transcripts/` its cache, and the two
files above). A language recognised before is not recognised again (`--overwrite` does).
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

from voxtream.utils.test.higgs import higgs_languages, plan_code
from voxtream.utils.test.stand_ins import STAND_INS, is_native

# the commit of the benchmark repository these scripts were written against
UPSTREAM_COMMIT = "b1cefaf353fabc0bfacbcb3b5178f003ac8b6620"
ASR_MODEL_CARD = "omniASR_LLM_7B_v2"
# the WavLM-Large speaker-verification finetune of UniSpeech, as the benchmark names it
# (sha256 51f07e3b...7f94b); the same file as the WavLM-ECAPA of this harness
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WAVLM = PROJECT_ROOT / "wavlm-large" / "wavlm_large_finetune.pth"
RESULTS_NAME = "higgs_results"
# as `score.py` of the benchmark: a sample's WER/CER is capped at this, and a language
# is of Tier 1 when the WER of the reference recordings is at most this
SAMPLE_WER_CAP = 100.0
TIER1_MAX_REF_WER = 5.0
GROUPS = ("Tier 1", "Tier 2", "All")
NATIVE = "native"
# clips the recogniser takes at once
BATCH_SIZE = 2


def check_commit(repo: Path):
    """A warning when the clone is not at the commit these scripts expect."""
    try:
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        print(f"warning: {repo} is not a git clone; expected commit {UPSTREAM_COMMIT}")
        return
    if head != UPSTREAM_COMMIT:
        print(
            f"warning: {repo} is at {head[:12]}, these scripts were written against "
            f"{UPSTREAM_COMMIT[:12]} (git -C {repo} checkout {UPSTREAM_COMMIT[:12]})"
        )


def pick_languages(
    output_dir: Path, dataset_dir: Path, languages: Optional[list[str]]
) -> list[str]:
    """
    The codes of the benchmark to score: those named (by codes of the benchmark or of
    the data plan), or every language of the set with a directory of audio.
    """
    codes = higgs_languages(dataset_dir)
    if languages:
        by_code = {code: code for code in codes} | {plan_code(c): c for c in codes}
        unknown = sorted(set(languages) - set(by_code))
        if unknown:
            raise ValueError(f"not in {dataset_dir}: {unknown}")
        return sorted({by_code[language] for language in languages})

    return [code for code in codes if (output_dir / code).is_dir()]


def write_config(
    path: Path,
    dataset_dir: Path,
    output_dir: Path,
    results_dir: Path,
    wavlm: Optional[Path],
    device: str,
    batch_size: int,
):
    """The `config.yaml` of the benchmark, every path absolute."""
    config = {
        "paths": {
            "wavlm_finetune_path": str(wavlm.resolve()) if wavlm else None,
            "wavlm_large_path": None,
            "data_dir": str(dataset_dir.resolve()),
            "outputs_dir": str(output_dir.resolve()),
            "results_dir": str(results_dir.resolve()),
        },
        "asr": {
            "model_card": ASR_MODEL_CARD,
            "device": device,
            "batch_size": batch_size,
        },
    }
    # JSON is YAML, and the benchmark reads it with yaml.safe_load
    path.write_text(json.dumps(config, indent=2) + "\n")


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def number(value) -> Optional[float]:
    return None if value in (None, "") else float(value)


def mean(values: list) -> Optional[float]:
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def load_tiers(repo: Path) -> dict[str, int]:
    """The tier of every language of the set, as `score.py` of the benchmark derives
    it from the WER of the reference recordings."""
    path = repo / "utils" / "reference_scores.json"
    scores = json.loads(path.read_text(encoding="utf-8"))["scores"]

    return {
        code: 1 if s["wer"] <= TIER1_MAX_REF_WER else 2 for code, s in scores.items()
    }


def group_means(
    per_language: dict[str, dict], tiers: dict[str, int], codes: list[str]
) -> dict[str, dict]:
    """
    Macro averages of `wer_c100` and `sim` over the languages of `codes` (all of a
    tier, and all), a language without a row at 100% WER/CER and no SIM.
    """
    summary = {}
    for group in GROUPS:
        members = [
            code
            for code in codes
            if group == "All" or tiers.get(code) == int(group.split()[-1])
        ]
        rows = [per_language.get(code) for code in members]
        summary[group] = {
            "n_langs": len(members),
            "n_scored": sum(row is not None for row in rows),
            "wer_c100": mean(
                [number(row["wer_c100"]) if row else SAMPLE_WER_CAP for row in rows]
            ),
            "sim": mean([number(row["sim"]) for row in rows if row]),
        }

    return summary


def leaderboard_table(
    repo: Path, ours: dict[str, dict], tiers: dict[str, int], codes: list[str]
) -> list[dict]:
    """
    Every model of the leaderboard of the clone and this one: the means over all
    languages of the set, a language without a score at 100% (`*_all`, `*_tier1`,
    `*_tier2`, as the README of the benchmark has them), over the languages this model
    speaks itself (`*_native`) and over those scored here (`*_scored`).
    """
    models = {"voxtream (this run)": ours}
    for folder in sorted((repo / "leaderboard").iterdir()):
        if (folder / "per_language.csv").exists():
            models[folder.name] = {
                row["language"]: row for row in read_csv(folder / "per_language.csv")
            }

    scored = sorted(ours)
    native = [code for code in codes if is_native(code)]
    table = []
    for name, per_language in models.items():
        on_all = group_means(per_language, tiers, codes)
        on_native = group_means(per_language, tiers, native)["All"]
        on_scored = group_means(per_language, tiers, scored)["All"]
        table.append(
            {
                "model": name,
                "wer_c100_all": on_all["All"]["wer_c100"],
                "wer_c100_tier1": on_all["Tier 1"]["wer_c100"],
                "wer_c100_tier2": on_all["Tier 2"]["wer_c100"],
                "sim_all": on_all["All"]["sim"],
                "wer_c100_native": on_native["wer_c100"],
                "sim_native": on_native["sim"],
                "wer_c100_scored": on_scored["wer_c100"],
                "sim_scored": on_scored["sim"],
            }
        )

    return sorted(table, key=lambda row: row["wer_c100_all"])


def format_value(value, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def main(
    output_dir: Path,
    dataset_dir: Path,
    higgs_repo: Path,
    languages: Optional[list[str]] = None,
    wavlm: Optional[Path] = DEFAULT_WAVLM,
    device: str = "cuda",
    batch_size: int = BATCH_SIZE,
    allow_partial: bool = False,
    overwrite: bool = False,
):
    check_commit(higgs_repo)
    codes = pick_languages(output_dir, dataset_dir, languages)
    if not codes:
        raise ValueError(f"no language directory of the set in {output_dir}")
    results_dir = output_dir / RESULTS_NAME
    results_dir.mkdir(parents=True, exist_ok=True)
    config = results_dir / "config.yaml"
    write_config(
        config, dataset_dir, output_dir, results_dir, wavlm, device, batch_size
    )

    command = [
        sys.executable,
        str(higgs_repo / "score.py"),
        "--config",
        str(config),
        "--langs",
        *codes,
    ]
    command += ["--no-sim"] if wavlm is None else []
    command += ["--allow-partial"] if allow_partial else []
    command += ["--overwrite"] if overwrite else []
    print(" ".join(command))
    # the scorer finds its `utils` next to itself; the working directory is its clone
    subprocess.run(command, cwd=higgs_repo, check=True)

    tiers = load_tiers(higgs_repo)
    all_codes = sorted(tiers)
    ours = {row["language"]: row for row in read_csv(results_dir / "per_language.csv")}
    summary = group_means(ours, tiers, all_codes)
    native = [code for code in all_codes if is_native(code)]
    summary[NATIVE] = group_means(ours, tiers, native)["All"]
    summary["stand_ins"] = {code: STAND_INS[code] for code in ours if code in STAND_INS}
    summary["unscored"] = sorted(set(all_codes) - set(ours))
    (results_dir / "summary_110.json").write_text(json.dumps(summary, indent=2) + "\n")

    table = leaderboard_table(higgs_repo, ours, tiers, all_codes)
    with open(results_dir / "leaderboard.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    print(
        f"\nAll {len(all_codes)} languages of the set, the {len(summary['unscored'])} "
        "not scored at 100% WER/CER (summary_110.json):"
    )
    for group in (*GROUPS, NATIVE):
        s = summary[group]
        print(
            f"  {group:7s} {s['n_scored']:3d}/{s['n_langs']:3d} scored  "
            f"WER<=100 {format_value(s['wer_c100'], 2):>6s}%  "
            f"SIM {format_value(s['sim'], 3)}"
        )
    print(
        f"\nThe leaderboard over all {len(all_codes)} languages and over the "
        f"{summary[NATIVE]['n_langs']} this model speaks itself (leaderboard.csv):"
    )
    print(
        f"  {'model':24s}{'WER all':>9s}{'Tier 1':>8s}{'Tier 2':>8s}{'SIM all':>9s}"
        f"{'WER native':>12s}{'SIM native':>12s}"
    )
    for row in table:
        print(
            f"  {row['model']:24s}{format_value(row['wer_c100_all'], 2):>9s}"
            f"{format_value(row['wer_c100_tier1'], 2):>8s}"
            f"{format_value(row['wer_c100_tier2'], 2):>8s}"
            f"{format_value(row['sim_all'], 3):>9s}"
            f"{format_value(row['wer_c100_native'], 2):>12s}"
            f"{format_value(row['sim_native'], 3):>12s}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "-r", "--output-dir", required=True, help="The output directory of run.py"
    )
    parser.add_argument(
        "-dd",
        "--dataset-dir",
        required=True,
        help="The set as run.py wrote it out (<lang>.jsonl and <lang>/waveform/)",
    )
    parser.add_argument(
        "--higgs-repo",
        required=True,
        help=f"A clone of boson-ai/Higgs-Multilingual-Eval at {UPSTREAM_COMMIT[:12]}",
    )
    parser.add_argument(
        "-l",
        "--languages",
        default=None,
        help="The languages to score, comma-separated (default: every language with "
        "a directory of audio)",
    )
    parser.add_argument(
        "--wavlm",
        default=str(DEFAULT_WAVLM),
        help="wavlm_large_finetune.pth of UniSpeech",
    )
    parser.add_argument("--no-sim", action="store_true", help="No speaker similarity")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Clips the recogniser takes at once",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Score the audio there is (a check, not a score of the benchmark)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Recognise the audio again"
    )
    args = parser.parse_args()

    main(
        output_dir=Path(args.output_dir),
        dataset_dir=Path(args.dataset_dir),
        higgs_repo=Path(args.higgs_repo),
        languages=args.languages.split(",") if args.languages else None,
        wavlm=None if args.no_sim else Path(args.wavlm),
        device=args.device,
        batch_size=args.batch_size,
        allow_partial=args.allow_partial,
        overwrite=args.overwrite,
    )
