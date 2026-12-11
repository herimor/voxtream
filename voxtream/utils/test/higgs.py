"""
Higgs-Multilingual-Eval, the zero-shot voice-cloning benchmark of Boson AI
(https://github.com/boson-ai/Higgs-Multilingual-Eval).

110 languages, 100 samples a language; each sample is a reference recording (16 kHz,
4-30 s) with its transcript and a target text of the same language, which the model
speaks in the voice of the recording. The set is the Hugging Face dataset
`bosonai/Higgs-Multilingual-Eval` (a parquet a language with the audio in it). It is
written out here in the layout of the `prepare_inputs.py` of the benchmark, which its
scorer reads (it finds the recordings by the `prompt_audio_path` of the jsonl):

    <dataset_dir>/<lang>.jsonl                  # a sample a line
    <dataset_dir>/<lang>/waveform/              # the reference recordings

and the generated audio goes to `<output_dir>/<lang>/<id>.wav`, the layout the scorer
reads (`higgs_score.py`, which runs the `score.py` of the benchmark: WER/CER with
Omnilingual ASR `omniASR_LLM_7B_v2` and the speaker similarity of the WavLM-Large
UniSpeech finetune).

Only the standard library is imported at the top, so that the scorer, which runs in an
environment of its own, can read the set too.
"""

import json
from pathlib import Path
from typing import Optional

REPO = "bosonai/Higgs-Multilingual-Eval"
# the revision the set was downloaded at; a later revision of the set is another set
REVISION = "7e33660b1afd192241d8ee23f16087b79b277183"
N_LANGUAGES = 110
SAMPLES_PER_LANGUAGE = 100
AUDIO_EXT = "wav"
# where run.py writes the set out when no directory is given
DEFAULT_DIR = Path.home() / ".cache" / "higgs-multilingual-eval"
# the fields of a line of `<lang>.jsonl`, after `id` and `prompt_audio_path`, as
# `prepare_inputs.py` of the benchmark writes them
JSONL_FIELDS = [
    "prompt_text",
    "text_to_synthesize",
    "language",
    "source",
    "source_id",
    "speaker_id",
    "gender",
    "duration_s",
]

# the codes of the benchmark that the data plan (`voxtream.utils.text.languages`)
# writes otherwise: Mandarin is `cmn`, Norwegian Bokmal `nb`
PLAN_CODES = {"zh": "cmn", "no": "nb"}


def plan_code(code: str) -> str:
    """The code of the data plan for a code of the benchmark."""
    return PLAN_CODES.get(code, code)


def language_parquets(revision: str = REVISION) -> dict[str, list[str]]:
    """The parquet files of each language of the set on Hugging Face."""
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=revision)
    parquets: dict[str, list[str]] = {}
    for name in files:
        if name.endswith(".parquet") and "/" in name:
            parquets.setdefault(name.split("/")[0], []).append(name)

    return {code: sorted(names) for code, names in parquets.items()}


def is_prepared(dataset_dir: Path, code: str) -> bool:
    """Whether a language is written out, with every recording its jsonl names (by
    `prepare_higgs` or by `prepare_inputs.py` of the benchmark)."""
    jsonl = dataset_dir / f"{code}.jsonl"
    if not jsonl.exists():
        return False
    with open(jsonl, encoding="utf-8") as f:
        paths = [json.loads(line)["prompt_audio_path"] for line in f if line.strip()]

    return len(paths) == SAMPLES_PER_LANGUAGE and all(
        (dataset_dir / path).exists() for path in paths
    )


def prepare_language(dataset_dir: Path, code: str, parquets: list[str], revision: str):
    """
    One language written out as `prepare_inputs.py` writes it: the WAV recordings of the
    parquet as they are, and `<lang>.jsonl`. The jsonl is written last, through a temporary
    file, so an interrupted run is redone.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    audio_dir = dataset_dir / code / "waveform"
    audio_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for shard in parquets:
        local = hf_hub_download(REPO, shard, repo_type="dataset", revision=revision)
        for row in pq.read_table(local).to_pylist():
            sample_id = row["id"]
            name = f"{sample_id}.{AUDIO_EXT}"
            (audio_dir / name).write_bytes(row["prompt_audio"]["bytes"])
            record = {"id": sample_id, "prompt_audio_path": f"{code}/waveform/{name}"}
            record.update({key: row[key] for key in JSONL_FIELDS})
            records.append(record)
    if len(records) != SAMPLES_PER_LANGUAGE:
        raise ValueError(
            f"{code}: {len(records)} samples, expected {SAMPLES_PER_LANGUAGE}"
        )

    tmp = dataset_dir / f"{code}.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(dataset_dir / f"{code}.jsonl")


def prepare_higgs(
    dataset_dir: Path, languages: Optional[list[str]] = None, revision: str = REVISION
) -> Path:
    """
    The set written out into `dataset_dir`, downloaded from Hugging Face (into its
    cache) for the languages not yet there. Every language of the set is prepared,
    whatever part of it is tested, unless `languages` (codes of the benchmark) names
    some. A directory that holds them all already is taken as it is, without asking
    Hugging Face.
    """
    dataset_dir = Path(dataset_dir)
    present = higgs_languages(dataset_dir) if dataset_dir.is_dir() else []
    wanted = languages or present
    if len(wanted) == (len(languages) if languages else N_LANGUAGES) and all(
        is_prepared(dataset_dir, code) for code in wanted
    ):
        return dataset_dir
    parquets = language_parquets(revision)
    codes = languages or sorted(parquets)
    unknown = sorted(set(codes) - set(parquets))
    if unknown:
        raise ValueError(f"not in {REPO}: {unknown}")
    todo = [code for code in codes if not is_prepared(dataset_dir, code)]
    for number, code in enumerate(todo, 1):
        print(f"[{number}/{len(todo)}] writing {code} into {dataset_dir}")
        prepare_language(dataset_dir, code, parquets[code], revision)

    return dataset_dir


def higgs_languages(dataset_dir: Path) -> list[str]:
    """The codes of the benchmark of the languages written out in `dataset_dir`."""
    return sorted(path.stem for path in Path(dataset_dir).glob("*.jsonl"))


def read_higgs(dataset_dir: Path, languages: Optional[list[str]] = None) -> list[dict]:
    """
    The samples of the set, a dict a sample, a language after another.

    Args:
        languages: the part of the set to read, by codes of the benchmark (`zh`, `no`)
            or of the data plan (`cmn`, `nb`); None is all of it

    Returns:
        dicts with `path` (`<code of the benchmark>/<id>`, where the audio of the sample
        goes), `file_name` (the reference recording, relative to `dataset_dir`), `text`,
        `prompt_text`, `language` (the code of the data plan) and `subset` (the code of
        the benchmark)
    """
    dataset_dir = Path(dataset_dir)
    codes = higgs_languages(dataset_dir)
    if not codes:
        raise ValueError(f"no <lang>.jsonl in {dataset_dir}: run prepare_higgs first")
    known = set(codes) | {plan_code(code) for code in codes}
    unknown = sorted(set(languages or []) - known)
    if unknown:
        raise ValueError(f"not in {dataset_dir}: {unknown}; it has {codes}")

    rows = []
    for code in codes:
        language = plan_code(code)
        if languages and code not in languages and language not in languages:
            continue
        lines = (dataset_dir / f"{code}.jsonl").read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line.strip():
                continue
            entry = json.loads(line)
            rows.append(
                {
                    "path": f"{code}/{entry['id']}",
                    "file_name": entry["prompt_audio_path"],
                    "text": entry["text_to_synthesize"],
                    "prompt_text": entry["prompt_text"],
                    "language": language,
                    "subset": code,
                }
            )

    return rows
