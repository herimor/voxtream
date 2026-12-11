import argparse
import gc
import json
from itertools import repeat
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from tqdm.auto import tqdm

from voxtream.generator import SpeechGenerator, SpeechGeneratorConfig
from voxtream.utils.generator import set_seed, text_generator
from voxtream.utils.test.asr import (
    HUBERT,
    MODEL_POOL as ASR_MODELS,
    PARAFORMER_ZH,
    main as wer,
    require_packages,
)
from voxtream.utils.test.cv3_scores import direction_summary, dnsmos, spk_sim_eres2net
from voxtream.utils.test.fleurs import prepare_fleurs, read_fleurs
from voxtream.utils.test.higgs import (
    DEFAULT_DIR as HIGGS_DEFAULT_DIR,
    prepare_higgs,
    read_higgs,
)
from voxtream.utils.test.long_form import main as long_form
from voxtream.utils.test.spk_sim import main as spk_sim
from voxtream.utils.test.stand_ins import STAND_INS, with_stand_ins
from voxtream.utils.test.utmos import main as utmos


def load_emilia_spk_rate_test(prompt_ext: str = "flac"):
    dataset_dir = snapshot_download("herimor/voxtream2-test", repo_type="dataset")
    dataset_dir = Path(dataset_dir) / "test"
    meta_path = dataset_dir / "metadata.csv"
    protocol = pd.read_csv(meta_path)

    return dataset_dir, protocol, prompt_ext


# What a dataset sets when the command line does not: the language of its texts and
# the recogniser of its protocol (Seed-TTS scores test-zh and test-hard with
# Paraformer-zh, the F5-TTS protocol of LibriSpeech-PC with HuBERT).
DATASET_LANGUAGE = {"seedtts-zh": "cmn", "seedtts-hard": "cmn"}
DATASET_ASR = {
    "seedtts-zh": PARAFORMER_ZH,
    "seedtts-hard": PARAFORMER_ZH,
    "ls-pc": HUBERT,
}
DEFAULT_ASR = "openai/whisper-large-v3"
# the speaker model of a dataset when the command line names none: CV3-Eval scores
# with ERes2Net, the model of its own scorer (cv3_scores.py), LibriSpeech-Long with the
# SpeechBrain ECAPA-TDNN of Lim et al. (long_form.py)
DATASET_SPK_SIM = {"cv3-eval": "eres2net", "librispeech-long": "speechbrain-ecapa"}
DEFAULT_SPK_SIM = "wavlm-ecapa"
# LibriSpeech-Long is scored by long_form.py: WER, SPK-SIM and UTMOS of 30 s and 10 s
# segments, SPK-SIM on 15 s windows (with the SpeechBrain ECAPA-TDNN, the window that
# reproduces the ground-truth SPK-SIM of the paper)
LONG_FORM_WINDOWS = [30.0, 10.0]
LONG_FORM_SPK_WINDOW = 15.0

# the protocol file of each Seed-TTS set in its directory: test-hard is `hardcase.lst`
# of the `zh` directory, with the prompts of test-zh
SEEDTTS_PROTOCOLS = {
    "seedtts-en": "meta.lst",
    "seedtts-zh": "meta.lst",
    "seedtts-hard": "hardcase.lst",
}


def load_seedtts_test(
    dataset_dir: Path, prompt_ext: str = "wav", protocol_file: str = "meta.lst"
):
    """Seed-TTS test-en, test-zh or test-hard: the three are laid out alike."""
    protocol = pd.read_csv(
        filepath_or_buffer=dataset_dir / protocol_file,
        sep="|",
        header=None,
        names=["path", "prompt_text", "file_name", "text"],
    )
    # the set comes with WAV prompts; `prompt_ext` is for a copy in another format
    first_prompt = dataset_dir / protocol.file_name.iloc[0]
    if not first_prompt.with_suffix(f".{prompt_ext}").exists():
        prompt_ext = "wav"

    return dataset_dir, protocol, prompt_ext


MINIMAX_REPO = "MiniMaxAI/TTS-Multilingual-Test-Set"
# the languages of the set as it names them, with their codes in the data plan
MINIMAX_LANGUAGES = {
    "arabic": "ar",
    "cantonese": "yue",
    "chinese": "cmn",
    "czech": "cs",
    "dutch": "nl",
    "english": "en",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hindi": "hi",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "spanish": "es",
    "thai": "th",
    "turkish": "tr",
    "ukrainian": "uk",
    "vietnamese": "vi",
}


def load_minimax_test(dataset_dir: Path = None, languages: list[str] = None):
    """
    MiniMax Multilingual TTS Test Set (arXiv:2505.07916): 24 languages, 100 texts in
    each, half for a female and half for a male voice of Common Voice. `text/` has a
    file a language with a line `speaker|text` a text, `speaker/` the recording of
    each speaker. Downloaded when no directory is given.

    Args:
        languages: the part of the set to load, by names of the set ("german") or
            codes of the data plan ("de"); None is all of it

    Returns:
        the protocol with a text a row: `path` is `<language>/<speaker>_<number>`,
        `language` the code of the language and `subset` its name in the set
    """
    if dataset_dir is None:
        dataset_dir = Path(snapshot_download(MINIMAX_REPO, repo_type="dataset"))
    known = set(MINIMAX_LANGUAGES) | set(MINIMAX_LANGUAGES.values())
    unknown = sorted(set(languages or []) - known)
    if unknown:
        raise ValueError(
            f"not in the MiniMax set: {unknown}; it has {sorted(MINIMAX_LANGUAGES)}"
        )

    rows = []
    for name, code in MINIMAX_LANGUAGES.items():
        if languages and name not in languages and code not in languages:
            continue
        text_path = dataset_dir / "text" / f"{name}.txt"
        lines = [
            x for x in text_path.read_text(encoding="utf-8").split("\n") if x.strip()
        ]
        for number, line in enumerate(lines):
            speaker, text = line.split("|", 1)
            (prompt,) = sorted((dataset_dir / "speaker" / name / speaker).glob("*.mp3"))
            rows.append(
                {
                    "path": f"{name}/{speaker}_{number:03d}",
                    "file_name": str(prompt.relative_to(dataset_dir)),
                    "text": text.strip(),
                    "language": code,
                    "subset": name,
                }
            )

    return dataset_dir, pd.DataFrame(rows), "mp3"


# CV3-Eval (https://github.com/QwenAudio/CV3-Eval): the tasks scored with the metrics
# of this harness, and the languages of their subsets by the last part of the name
# (`hard_zh`, `to_ja`)
CV3_TASKS = ("zero_shot", "cross_lingual_zeroshot")
CV3_LANGUAGES = {"zh": "cmn"}


def load_cv3_eval_test(
    dataset_dir: Path, subsets: list[str] = None, languages: list[str] = None
):
    """
    The objective part of CV3-Eval, the benchmark of CosyVoice 3 (arXiv:2505.17589):
    `zero_shot` with a prompt of the language of the text (zh, en, ja, ko, de, es, fr,
    it, ru and the hard cases `hard_zh`, `hard_en`) and `cross_lingual_zeroshot` with
    one of another language (`to_zh`, `to_en`, `to_ja`, `to_ko`, `to_hard_zh`,
    `to_hard_en`). A subset is a directory `data/<task>/<name>` of the repository with
    `text` (`id text` a line) and `prompt_wav.scp` (`id path`, from the repository).

    Args:
        dataset_dir: a clone of the repository
        subsets: the part to load, by task (`zero_shot`) or subset (`zero_shot/hard_zh`);
            None is both tasks
        languages: only the subsets with texts of these languages, by code

    Returns:
        the protocol with a text a row: `path` is `<task>/<name>/<id>`, `language` the
        code of the language of the text and `subset` is `<task>/<name>`
    """
    if dataset_dir is None:
        raise ValueError("cv3-eval needs --dataset-dir: a clone of the repository")
    found = {
        f"{task}/{path.name}": path
        for task in CV3_TASKS
        for path in sorted((dataset_dir / "data" / task).iterdir())
        if (path / "text").exists()
    }
    unknown = sorted(set(subsets or []) - set(found) - set(CV3_TASKS))
    if unknown:
        raise ValueError(f"not in CV3-Eval: {unknown}; it has {sorted(found)}")

    rows = []
    for subset, path in found.items():
        code = path.name.split("_")[-1]
        code = CV3_LANGUAGES.get(code, code)
        if subsets and subset not in subsets and subset.split("/")[0] not in subsets:
            continue
        if languages and code not in languages:
            continue
        lines = (path / "prompt_wav.scp").read_text(encoding="utf-8").split("\n")
        prompts = dict(line.split() for line in lines if line.strip())
        for line in (path / "text").read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            utt_id, text = line.split(" ", 1)
            rows.append(
                {
                    "path": f"{subset}/{utt_id}",
                    "file_name": prompts[utt_id],
                    "text": text.strip(),
                    "language": code,
                    "subset": subset,
                }
            )

    return dataset_dir, pd.DataFrame(rows), "wav"


def load_fleurs_test(dataset_dir: Path = None, languages: list[str] = None):
    """
    FLEURS-Multilingual-102 of OmniVoice (arXiv:2604.00688; `fleurs.py`): 102
    languages, 100 texts in each with one of five FLEURS prompts of the language.
    Downloaded and unpacked when no directory is given.

    Returns:
        the protocol with a text a row: `path` is `<code of the set>/<id>`, `language`
        the code of the data plan and `subset` the code of the set (`arb`, `zh`)
    """
    dataset_dir = prepare_fleurs(dataset_dir)

    return dataset_dir, pd.DataFrame(read_fleurs(dataset_dir, languages)), "wav"


def load_higgs_test(dataset_dir: Path = None, languages: list[str] = None):
    """
    Higgs-Multilingual-Eval (`higgs.py`): 110 languages, 100 texts in each with a
    reference recording of the language. Downloaded and written out in the layout of
    the benchmark when the directory does not hold it yet.

    Returns:
        the protocol with a text a row: `path` is `<code of the set>/<id>`, `language`
        the code of the data plan and `subset` the code of the set (`zh`, `no`)
    """
    dataset_dir = prepare_higgs(dataset_dir or HIGGS_DEFAULT_DIR)
    protocol = pd.DataFrame(read_higgs(dataset_dir, languages))
    # the extension of the recordings, as the jsonl names them
    prompt_ext = (
        Path(protocol.file_name.iloc[0]).suffix.lstrip(".") if len(protocol) else "wav"
    )

    return dataset_dir, protocol, prompt_ext


# the datasets made of subsets, each with a language and scores of its own
SUBSET_DATASETS = ("minimax", "cv3-eval", "fleurs", "higgs")
# the sets whose error rate is not scored here: the recogniser of their protocols,
# Omnilingual ASR, needs an environment of its own (`fleurs_cer.py`, `higgs_score.py`)
EXTERNAL_ASR_DATASETS = ("fleurs", "higgs")
# the sets whose scorer reads WAV and nothing else
WAV_DATASETS = ("higgs",)
# the sets whose languages the model does not speak are read by stand-ins (stand_ins.py)
STAND_IN_DATASETS = ("higgs", "fleurs")


def subset_asr(language: str, asr_model_name: str = None) -> str:
    """The recogniser of a language of a set with subsets: Paraformer-zh for Mandarin
    and Whisper for the rest, as MiniMax and CV3-Eval have it, unless one is asked
    for."""
    return asr_model_name or (PARAFORMER_ZH if language == "cmn" else DEFAULT_ASR)


def read_score(path: Path) -> tuple[str, float]:
    """The first line of a score file, `NAME: 1.23` or `NAME: 1.23%`."""
    name, value = path.read_text().splitlines()[0].split(":")

    return name.strip(), float(value.strip().rstrip("%"))


def score_subsets(
    protocol: pd.DataFrame,
    output_dir: Path,
    dataset_dir: Path,
    prompt_ext: str,
    spk_sim_model: str,
    asr_model_name: str,
    file_ext: str,
    dataset: str = "minimax",
):
    """
    The scores of every subset of a set on its own, in the directory of its audio,
    and `summary.csv` with a subset a row. A subset whose score files are there is not
    scored again. CV3-Eval also gets the DNSMOS of its scorer (P.808) and
    `summary_directions.csv`, its cross-lingual subsets a direction at a time.
    """
    summary = []
    for name, part in protocol.groupby("subset", sort=False):
        language = part.language.iloc[0]
        asr_model = subset_asr(language, asr_model_name)
        # the paths of a subset are relative to its directory
        part = part.assign(path=part.path.str.split("/").str[-1])
        scores_dir = output_dir / name
        print(f"== {name} ({language})")
        utmos(meta=part, dataset_dir=scores_dir, file_ext=file_ext)
        if spk_sim_model == "eres2net":
            spk_sim_eres2net(
                meta=part,
                dataset_dir=dataset_dir,
                scores_dir=scores_dir,
                file_ext=file_ext,
                reference_ext=prompt_ext,
            )
            spk_sim_file = scores_dir / "spk_sim_eres2net.txt"
        else:
            spk_sim(
                model_name=spk_sim_model,
                meta=part,
                dataset_dir=scores_dir,
                reference_dir=dataset_dir,
                file_ext=file_ext,
                reference_ext=prompt_ext,
            )
            spk_sim_file = scores_dir / "spk_sim.txt"
        if dataset == "cv3-eval":
            dnsmos(
                meta=part,
                dataset_dir=dataset_dir,
                scores_dir=scores_dir,
                file_ext=file_ext,
            )
        row = {"subset": name, "language": language, "texts": len(part)}
        if dataset not in EXTERNAL_ASR_DATASETS:
            wer(
                meta=part,
                dataset_dir=scores_dir,
                asr_model_name=asr_model,
                file_ext=file_ext,
                language=language,
            )
            (wer_path,) = [
                path
                for path in sorted(scores_dir.glob("wer_*.txt"))
                if path.stem.removeprefix("wer_") in asr_model
            ]
            row["metric"], row["error_rate"] = read_score(wer_path)
        row["spk_sim"] = read_score(spk_sim_file)[1]
        row["spk_sim_model"] = spk_sim_model
        if dataset == "cv3-eval":
            row["dnsmos"] = read_score(scores_dir / "dnsmos.txt")[1]
        row["utmos"] = read_score(scores_dir / "utmos.txt")[1]
        summary.append(row)

    table = pd.DataFrame(summary)
    table.to_csv(output_dir / "summary.csv", index=None)
    means = table[["spk_sim", "utmos"]].mean()
    error_rate = (
        f"error rate {table.error_rate.mean():.2f}%, " if "error_rate" in table else ""
    )
    print()
    print(table.to_string(index=False))
    print(
        f"mean of {len(table)} subsets: {error_rate}"
        f"SPK-SIM {means.spk_sim:.3f}, UTMOS {means.utmos:.2f}"
    )
    if dataset == "cv3-eval":
        direction_summary(protocol, output_dir)
    if dataset == "fleurs":
        print(
            "The CER of the protocol (Omnilingual ASR, in its own environment): "
            f"python -m voxtream.utils.test.fleurs_cer -r {output_dir} "
            f"-dd {dataset_dir}"
        )
    if dataset == "higgs":
        print(
            "WER/CER and SIM of the benchmark (its own scorer, in its own environment): "
            f"python -m voxtream.utils.test.higgs_score -r {output_dir} "
            f"-dd {dataset_dir} --higgs-repo /path/to/Higgs-Multilingual-Eval"
        )


def read_librispeech_transcripts(split_dir: Path, paths) -> list[str]:
    """
    The original LibriSpeech transcript of each utterance (`<speaker>/<chapter>/<id>`),
    from the `<speaker>-<chapter>.trans.txt` of its chapter: the reference HuBERT is
    scored against (`score_librispeech`).
    """
    chapters = {}
    transcripts = []
    for path in paths:
        chapter = (split_dir / path).parent
        if chapter not in chapters:
            trans = chapter / f"{chapter.parent.name}-{chapter.name}.trans.txt"
            lines = trans.read_text(encoding="utf-8").splitlines()
            chapters[chapter] = dict(
                line.split(" ", 1) for line in lines if line.strip()
            )
        transcripts.append(chapters[chapter][Path(path).name])

    return transcripts


def load_librispeech_test(dataset_dir: Path, prompt_ext: str = "flac"):
    """
    LibriSpeech-PC test-clean, the cross-sentence protocol of F5-TTS: `text` is the
    punctuated text the model reads, `transcript` the original transcript of the
    utterance, which the WER is scored against.
    """
    protocol = pd.read_csv(dataset_dir / "meta_pc_v2.csv")
    dataset_dir = Path(dataset_dir) / "test-clean"
    protocol["transcript"] = read_librispeech_transcripts(dataset_dir, protocol.path)

    return dataset_dir, protocol, prompt_ext


def load_librispeech_long_test(dataset_dir: Path, split: str = "dev-clean"):
    """
    Long-form protocol of Lim et al. (arXiv:2610.19553) on LibriSpeech-Long: the
    recordings of a split of at least 30 s, the opening sentence(s) of each as the
    acoustic prompt and the rest of its transcript as the text. Built by
    `librispeech_long.py`, which writes the prompts and the protocol next to the split.
    """
    protocol = pd.read_csv(dataset_dir / f"meta_longform_{split}.csv")

    return dataset_dir, protocol, "flac"


def main(
    dataset: str,
    output_dir: Path,
    speaking_rate: float,
    spk_sim_model: Optional[str],
    asr_model_name: str,
    file_ext: str,
    dataset_dir: Path = None,
    enhance_prompt: bool = False,
    config_path: Path = None,
    full_stream: bool = False,
    language: str = None,
    subsets: str = None,
    shard: str = None,
):
    """
    `shard`: "i/n" generates the i-th of n parts of the protocol (0-based, balanced by
    text length) and scores nothing; the parts run on n processes, the scoring after.
    """
    set_seed()
    if dataset in WAV_DATASETS and file_ext != "wav":
        print(f"{dataset}: its scorer reads WAV, the audio is written as wav")
        file_ext = "wav"
    spk_sim_model = spk_sim_model or DATASET_SPK_SIM.get(dataset, DEFAULT_SPK_SIM)
    if spk_sim_model == "eres2net" and dataset != "cv3-eval":
        raise ValueError("eres2net is the speaker model of cv3-eval only")
    if dataset == "librispeech-long":
        if spk_sim_model not in ("speechbrain-ecapa", "wavlm-ecapa"):
            raise ValueError("librispeech-long scores speechbrain-ecapa or wavlm-ecapa")
    elif spk_sim_model == "speechbrain-ecapa":
        raise ValueError(
            "speechbrain-ecapa is the speaker model of librispeech-long only"
        )
    # the language of the texts; None is the language the model speaks by default
    language = language or DATASET_LANGUAGE.get(dataset)
    if dataset in SUBSET_DATASETS:
        # every subset has its own language and scoring; `language` and `subsets`
        # pick a part of the set
        languages = language.split(",") if language else None
        subsets = subsets.split(",") if subsets else None
        if dataset == "minimax":
            picked = (languages or []) + (subsets or [])
            dataset_dir, protocol, prompt_ext = load_minimax_test(
                dataset_dir, picked or None
            )
        elif dataset == "fleurs":
            picked = (languages or []) + (subsets or [])
            dataset_dir, protocol, prompt_ext = load_fleurs_test(
                dataset_dir, picked or None
            )
        elif dataset == "higgs":
            picked = (languages or []) + (subsets or [])
            dataset_dir, protocol, prompt_ext = load_higgs_test(
                dataset_dir, picked or None
            )
        else:
            dataset_dir, protocol, prompt_ext = load_cv3_eval_test(
                dataset_dir, subsets, languages
            )
        if protocol.empty:
            raise ValueError(f"no text of {dataset} is left with -l {language}")
        if dataset in EXTERNAL_ASR_DATASETS:
            if asr_model_name is not None:
                scorer = "higgs_score.py" if dataset == "higgs" else "fleurs_cer.py"
                raise ValueError(f"{dataset} is scored with {scorer}, not -asr")
        else:
            for code in protocol.language.unique():
                require_packages(subset_asr(code, asr_model_name), code)
    else:
        asr_model_name = asr_model_name or DATASET_ASR.get(dataset, DEFAULT_ASR)
        require_packages(asr_model_name, language or "en")
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    if config_path is None:
        config_path = PROJECT_ROOT / "configs/generator.json"
    with open(config_path) as f:
        config = SpeechGeneratorConfig(**json.load(f))

    with open(PROJECT_ROOT / "configs/speaking_rate.json") as f:
        spk_rate_config = json.load(f)

    speech_generator = SpeechGenerator(config, spk_rate_config)

    if dataset == "voxtream2-test":
        dataset_dir, protocol, prompt_ext = load_emilia_spk_rate_test()
    elif dataset in SEEDTTS_PROTOCOLS:
        dataset_dir, protocol, prompt_ext = load_seedtts_test(
            dataset_dir, file_ext, SEEDTTS_PROTOCOLS[dataset]
        )
    elif dataset == "ls-pc":
        dataset_dir, protocol, prompt_ext = load_librispeech_test(dataset_dir, file_ext)
    elif dataset == "librispeech-long":
        dataset_dir, protocol, prompt_ext = load_librispeech_long_test(dataset_dir)
    elif dataset in SUBSET_DATASETS:
        spoken = speech_generator.languages or ["en"]
        if dataset in STAND_IN_DATASETS:
            # a language the model does not speak is read by the closest one it does
            protocol = pd.DataFrame(with_stand_ins(protocol.to_dict("records"), spoken))
            pairs = protocol[
                protocol.subset.isin(list(STAND_INS))
                & (protocol.subset != protocol.language)
            ]
            pairs = pairs.groupby("subset").language.first()
            unspoken = sorted(
                f"{lang} ({by})"
                for lang, by in STAND_INS.items()
                if lang in set(protocol.subset) and by not in spoken
            )
            if unspoken:
                print(f"Stand-in not spoken by the model: {', '.join(unspoken)}")
            if len(pairs):
                print(
                    "Read by a stand-in: "
                    + ", ".join(f"{lang} as {by}" for lang, by in pairs.items())
                )
        missing = sorted(set(protocol.language) - set(spoken))
        if missing:
            print(f"Not spoken by the model, left out: {', '.join(missing)}")
            protocol = protocol[protocol.language.isin(spoken)]
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    if shard is not None:
        index, n_shards = map(int, shard.split("/"))
        if not 0 <= index < n_shards:
            raise ValueError(f"shard {shard}: expected i/n with 0 <= i < n")
        # every n-th text from the longest down, so the parts take about as long
        order = protocol.text.str.len().sort_values(ascending=False).index
        protocol = protocol.loc[order[index::n_shards]]

    for _, row in tqdm(
        protocol.iterrows(), total=len(protocol), desc="Generating speech"
    ):
        save_path = (output_dir / row.path).with_suffix(f".{file_ext}")
        if save_path.exists():
            continue
        else:
            save_path.parent.mkdir(parents=True, exist_ok=True)

        spk_rate = None
        if speaking_rate is not None:
            spk_rate = repeat(speaking_rate)

        speech_stream = speech_generator.generate_stream(
            prompt_audio_path=(dataset_dir / row.file_name).with_suffix(
                f".{prompt_ext}"
            ),
            # full-stream: the text arrives one word at a time, as from a live source
            text=text_generator(row.text) if full_stream else row.text,
            speaking_rate=spk_rate,
            enhance_prompt=enhance_prompt,
            language=row.language if dataset in SUBSET_DATASETS else language,
        )

        audio_frames = [audio_frame for audio_frame, _ in speech_stream]
        sf.write(save_path, np.concatenate(audio_frames), config.mimi_sr)

    # release the generator before the evaluation models are loaded. Its CUDA graphs
    # sit in reference cycles (`model._temp_former = CUDAGraphed(model._temp_former)`
    # holds the model through the bound method), so `del` alone leaves them to the
    # cyclic collector, which may run first in a forked DataLoader worker of a scorer
    # (cv3_scores): the graph is destroyed there, in a process that cannot use CUDA
    # ("CUDA warning: initialization error (function reset)"), and the worker can hang.
    del speech_generator
    gc.collect()
    torch.cuda.empty_cache()
    if shard is not None:
        print(f"shard {shard} generated; score the output directory once all are done")
        return

    # Objective evaluation
    if dataset in SUBSET_DATASETS:
        score_subsets(
            protocol=protocol,
            output_dir=output_dir,
            dataset_dir=dataset_dir,
            prompt_ext=prompt_ext,
            spk_sim_model=spk_sim_model,
            asr_model_name=asr_model_name,
            file_ext=file_ext,
            dataset=dataset,
        )
        return
    if dataset == "librispeech-long":
        long_form(
            meta=dataset_dir / "meta_longform_dev-clean.csv",
            dataset_dir=output_dir,
            reference_dir=dataset_dir,
            windows=LONG_FORM_WINDOWS,
            file_ext=file_ext,
            asr_model_name=asr_model_name,
            spk_model=spk_sim_model,
            spk_window=LONG_FORM_SPK_WINDOW,
            settle_sec=0.0,
        )
        return

    utmos(
        meta=protocol,
        dataset_dir=output_dir,
        file_ext=file_ext,
    )
    spk_sim(
        model_name=spk_sim_model,
        meta=protocol,
        dataset_dir=output_dir,
        reference_dir=dataset_dir,
        file_ext=file_ext,
        reference_ext=prompt_ext,
    )
    wer(
        meta=protocol,
        dataset_dir=output_dir,
        asr_model_name=asr_model_name,
        file_ext=file_ext,
        language=language or "en",
        librispeech=dataset == "ls-pc",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-d",
        "--dataset",
        type=str,
        help="Dataset name",
        default="voxtream2-test",
        choices=[
            "voxtream2-test",
            "seedtts-en",
            "seedtts-zh",
            "seedtts-hard",
            "minimax",
            "cv3-eval",
            "fleurs",
            "higgs",
            "ls-pc",
            "librispeech-long",
        ],
    )
    parser.add_argument(
        "-dd",
        "--dataset-dir",
        type=str,
        help="Dataset directory",
        default=None,
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        help="Output directory",
    )
    parser.add_argument(
        "-src",
        "--speaking-rate",
        type=float,
        help="Speaking rate control",
        default=None,
    )
    parser.add_argument(
        "-spk",
        "--spk-sim-model",
        type=str,
        help="Speaker similarity model (default: eres2net, the model of its scorer, for "
        f"cv3-eval, speechbrain-ecapa for librispeech-long, else {DEFAULT_SPK_SIM})",
        choices=["redimnet", "wavlm-ecapa", "eres2net", "speechbrain-ecapa"],
        default=None,
    )
    parser.add_argument(
        "-asr",
        "--asr-model-name",
        type=str,
        help=f"ASR model name (default: {PARAFORMER_ZH} for seedtts-zh, seedtts-hard "
        f"and the Mandarin of minimax and cv3-eval, {HUBERT} for ls-pc, else "
        f"{DEFAULT_ASR})",
        choices=ASR_MODELS.keys(),
        default=None,
    )
    parser.add_argument(
        "-l",
        "--language",
        type=str,
        help="Language of the texts, for a multilingual model (default: cmn for "
        "seedtts-zh and seedtts-hard, else the language the model speaks by "
        "default). For minimax, cv3-eval, fleurs and higgs: the languages to test, "
        "comma-separated (default: all the model speaks)",
        default=None,
    )
    parser.add_argument(
        "-s",
        "--subsets",
        type=str,
        help="For cv3-eval: the tasks or subsets to test, comma-separated "
        "(zero_shot,cross_lingual_zeroshot/to_en; default: both tasks)",
        default=None,
    )
    parser.add_argument(
        "-e",
        "--file-ext",
        type=str,
        help="Audio file extension (higgs: always wav)",
        default="flac",
    )
    parser.add_argument(
        "-pe",
        "--prompt-enhancement",
        action="store_true",
        help="Enables prompt enhancement",
    )
    parser.add_argument(
        "-fs",
        "--full-stream",
        action="store_true",
        help="Full-stream mode: feed the text one word at a time",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        help="Path to the generator config (default: configs/generator.json)",
        default=None,
    )
    parser.add_argument(
        "--shard",
        type=str,
        default=None,
        help="i/n: generate the i-th of n parts of the protocol (0-based) and skip "
        "the scoring, to generate on n processes",
    )
    args = parser.parse_args()

    main(
        dataset=args.dataset,
        output_dir=Path(args.output_dir),
        speaking_rate=args.speaking_rate,
        spk_sim_model=args.spk_sim_model,
        asr_model_name=args.asr_model_name,
        file_ext=args.file_ext,
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else None,
        enhance_prompt=args.prompt_enhancement,
        config_path=Path(args.config) if args.config else None,
        full_stream=args.full_stream,
        language=args.language,
        subsets=args.subsets,
        shard=args.shard,
    )
