"""
FLEURS-Multilingual-102, the multilingual test set of OmniVoice (arXiv:2604.00688).

The set is the one OmniVoice publishes for its evaluation (`fleurs_multilingual_102` of
the Hugging Face dataset `k2-fsa/TTS_eval_datasets`): 102 languages of the dev and test
splits of FLEURS, 100 texts a language, each with one of five prompts of the language
(a FLEURS recording with its transcript, 16 kHz WAV). The paper says no more of how it
was drawn, so it is taken as published rather than drawn again from FLEURS.

Its protocol scores the character error rate of every language with Omnilingual ASR
(`omniASR_LLM_Unlimited_7B_v2`, told the language) after the text normalisation of
Omnilingual ASR, and averages the languages (`fleurs_cer.py`), and the speaker similarity
(SIM-o) with WavLM-ECAPA. Urdu and Greek are recognised here in their own script, not as
the protocol does (`SCRIPT_FIXES`).

Only the standard library is imported here, so that the scorer, which runs in an
environment of its own (Omnilingual ASR pins packages the TTS model cannot use), can
read the set too.
"""

import json
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Optional

REPO = "k2-fsa/TTS_eval_datasets"
NAME = "fleurs_multilingual_102"
PROTOCOL_FILE = f"{NAME}.jsonl"
PROMPT_DIR = "prompt"

# The codes of the set (FLEURS/OmniVoice) that the data plan writes otherwise
# (`voxtream.utils.text.languages`). Central Kurdish (ckb) is not the Kurmanji (ku) of
# the data plan, so it keeps its code.
PLAN_CODES = {"arb": "ar", "zh": "cmn", "npi": "ne", "ory": "or"}

OMNIASR_MODEL = "omniASR_LLM_Unlimited_7B_v2"

# The language Omnilingual ASR is told for each language of the set, as the scorer of
# OmniVoice picks it (omnivoice/eval/wer/fleurs.py): the last language of
# `supported_langs` with the ISO 639-3 code of the language wins. That makes Urdu the
# romanised `urd_Latn` and Greek the Cypriot `ell_Grek_cypr1249`, and is why the paper
# has a ground-truth CER of 80% for Urdu. `SCRIPT_FIXES` gives the two the script of
# their FLEURS texts and is applied by default (`omniasr_languages`); the mapping as it
# is gives the scores of the paper.
PROTOCOL_LANGUAGES = {
    "af": "afr_Latn",
    "am": "amh_Ethi",
    "arb": "arb_Arab",
    "as": "asm_Beng",
    "ast": "ast_Latn",
    "az": "aze_Latn",
    "be": "bel_Cyrl",
    "bg": "bul_Cyrl",
    "bn": "ben_Beng",
    "bs": "bos_Latn",
    "ca": "cat_Latn",
    "ceb": "ceb_Latn",
    "ckb": "ckb_Arab",
    "cs": "ces_Latn",
    "cy": "cym_Latn",
    "da": "dan_Latn",
    "de": "deu_Latn",
    "el": "ell_Grek_cypr1249",
    "en": "eng_Latn",
    "es": "spa_Latn",
    "et": "ekk_Latn",
    "fa": "fas_Arab",
    "ff": "ful_Latn",
    "fi": "fin_Latn",
    "fil": "fil_Latn",
    "fr": "fra_Latn",
    "ga": "gle_Latn",
    "gl": "glg_Latn",
    "gu": "guj_Gujr",
    "ha": "hau_Latn",
    "he": "heb_Hebr",
    "hi": "hin_Deva",
    "hr": "hrv_Latn",
    "hu": "hun_Latn",
    "hy": "hye_Armn",
    "id": "ind_Latn",
    "ig": "ibo_Latn",
    "is": "isl_Latn",
    "it": "ita_Latn",
    "ja": "jpn_Jpan",
    "jv": "jav_Latn",
    "ka": "kat_Geor",
    "kam": "kam_Latn",
    "kea": "kea_Latn",
    "kk": "kaz_Cyrl",
    "km": "khm_Khmr",
    "kn": "kan_Knda",
    "ko": "kor_Hang",
    "ky": "kir_Cyrl",
    "lb": "ltz_Latn",
    "lg": "lug_Latn",
    "ln": "lin_Latn",
    "lo": "lao_Laoo",
    "lt": "lit_Latn",
    "luo": "luo_Latn",
    "lv": "lav_Latn",
    "mi": "mri_Latn",
    "mk": "mkd_Cyrl",
    "ml": "mal_Mlym",
    "mn": "mon_Cyrl",
    "mr": "mar_Deva",
    "ms": "zsm_Latn",
    "mt": "mlt_Latn",
    "my": "mya_Mymr",
    "nb": "nob_Latn",
    "nl": "nld_Latn",
    "npi": "nep_Deva",
    "nso": "nso_Latn",
    "ny": "nya_Latn",
    "oc": "oci_Latn",
    "om": "orm_Latn",
    "ory": "ory_Orya",
    "pa": "pan_Guru",
    "pl": "pol_Latn",
    "ps": "pus_Arab",
    "pt": "por_Latn",
    "ro": "ron_Latn",
    "ru": "rus_Cyrl",
    "sd": "snd_Arab",
    "sk": "slk_Latn",
    "sl": "slv_Latn",
    "sn": "sna_Latn",
    "so": "som_Latn",
    "sr": "srp_Cyrl",
    "sv": "swe_Latn",
    "sw": "swh_Latn",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "tg": "tgk_Cyrl",
    "th": "tha_Thai",
    "tr": "tur_Latn",
    "uk": "ukr_Cyrl",
    "umb": "umb_Latn",
    "ur": "urd_Latn",
    "uz": "uzb_Latn",
    "vi": "vie_Latn",
    "wo": "wol_Latn",
    "xh": "xho_Latn",
    "yo": "yor_Latn",
    "yue": "yue_Hant",
    "zh": "cmn_Hans",
    "zu": "zul_Latn",
}
SCRIPT_FIXES = {"ur": "urd_Arab", "el": "ell_Grek"}


def omniasr_languages(protocol: bool = False) -> dict[str, str]:
    """The language Omnilingual ASR is told for each language of the set: with Urdu and
    Greek in their own script, or, with `protocol`, as the scorer of OmniVoice tells
    it."""
    return (
        dict(PROTOCOL_LANGUAGES) if protocol else {**PROTOCOL_LANGUAGES, **SCRIPT_FIXES}
    )


def is_prepared(dataset_dir: Path) -> bool:
    return (dataset_dir / PROTOCOL_FILE).exists() and (
        dataset_dir / PROMPT_DIR
    ).is_dir()


def unpack(archive: Path, dataset_dir: Path):
    """
    The archive into `dataset_dir`, without its top directory. It is unpacked next to
    `dataset_dir` and moved there when complete, so that an interrupted run leaves no
    half set behind; nothing is written outside that directory.
    """
    dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dataset_dir.parent) as tmp:
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        unpacked = Path(tmp) / NAME
        if not is_prepared(unpacked):
            raise ValueError(f"{archive} does not hold {NAME}/{PROTOCOL_FILE}")
        if dataset_dir.exists():
            # an empty directory given with -dd
            dataset_dir.rmdir()
        shutil.move(str(unpacked), dataset_dir)


def prepare_fleurs(dataset_dir: Optional[Path] = None) -> Path:
    """
    The directory of the set: `fleurs_multilingual_102.jsonl` and `prompt/`. Downloaded
    from Hugging Face and unpacked on first use, into `dataset_dir` or, when none is
    given, next to the archive in the Hugging Face cache.
    """
    if dataset_dir is not None and is_prepared(dataset_dir):
        return dataset_dir
    from huggingface_hub import hf_hub_download

    archive = Path(hf_hub_download(REPO, f"{NAME}.tar.gz", repo_type="dataset"))
    if dataset_dir is None:
        dataset_dir = archive.parent / NAME
        if is_prepared(dataset_dir):
            return dataset_dir
    print(f"Unpacking {archive.name} into {dataset_dir}")
    unpack(archive, dataset_dir)

    return dataset_dir


def read_fleurs(dataset_dir: Path, languages: Optional[list[str]] = None) -> list[dict]:
    """
    The texts of the set, a dict a text, in its order.

    Args:
        languages: the part of the set to read, by codes of the set (`arb`, `zh`) or of
            the data plan (`ar`, `cmn`); None is all of it

    Returns:
        dicts with `path` (`<code of the set>/<id>`, where the audio of the text goes),
        `file_name` (the prompt, relative to `dataset_dir`), `text`, `prompt_text`,
        `language` (the code of the data plan), `subset` (the code of the set) and
        `language_name`
    """
    lines = (dataset_dir / PROTOCOL_FILE).read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines if line.strip()]
    known = {entry["language_id"] for entry in entries}
    known |= {PLAN_CODES.get(code, code) for code in known}
    unknown = sorted(set(languages or []) - known)
    if unknown:
        raise ValueError(f"not in {NAME}: {unknown}; it has {sorted(known)}")

    rows = []
    for entry in entries:
        code = entry["language_id"]
        language = PLAN_CODES.get(code, code)
        if languages and code not in languages and language not in languages:
            continue
        rows.append(
            {
                "path": f"{code}/{entry['id']}",
                # the list has the path of the prompt in the download of OmniVoice
                "file_name": f"{PROMPT_DIR}/{Path(entry['ref_audio']).name}",
                "text": entry["text"],
                "prompt_text": entry["ref_text"],
                "language": language,
                "subset": code,
                "language_name": entry["language_name"],
            }
        )

    return rows
