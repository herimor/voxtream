"""FLEURS-Multilingual-102 in the test harness: the set, the harness and the CER of its
protocol."""

import csv
import io
import json
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from voxtream.utils.test import fleurs_cer, run
from voxtream.utils.test.fleurs import (
    NAME,
    PLAN_CODES,
    PROTOCOL_LANGUAGES,
    SCRIPT_FIXES,
    omniasr_languages,
    prepare_fleurs,
    read_fleurs,
    unpack,
)
from voxtream.utils.test.fleurs_cer import (
    character_errors,
    prepare_sentence,
    set_summary,
    transcribe_robust,
)
from voxtream.utils.text.languages import LANGUAGES

ENTRIES = [
    ("af", "afrikaans", "1", "2", "Natuurlike faktore.", "Die Babiloniërs."),
    ("af", "afrikaans", "3", "4", "Verseker dat jy weet.", "Dit is wanneer."),
    ("arb", "standard arabic", "5", "6", "مرحبا بالعالم.", "شكرا لك."),
    ("zh", "chinese", "7", "8", "不过，这些森林。", "你好，世界。"),
]


def entry(code, name, prompt, target, text, prompt_text):
    """A line of the list, as OmniVoice writes it."""
    return {
        "id": f"{code}_fleurs_{prompt}_{target}",
        "text": text,
        "ref_audio": f"download/tts_eval_datasets/{NAME}/prompt/{code}_fleurs_{prompt}.wav",
        "ref_text": prompt_text,
        "language_id": code,
        "language_name": name,
    }


def fleurs_set(root: Path, entries=ENTRIES) -> Path:
    """A directory laid out as the unpacked set."""
    (root / "prompt").mkdir(parents=True)
    lines = []
    for values in entries:
        line = entry(*values)
        (root / "prompt" / Path(line["ref_audio"]).name).touch()
        lines.append(json.dumps(line, ensure_ascii=False))
    (root / f"{NAME}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return root


def test_the_set_has_a_row_a_text_with_its_language_and_prompt(tmp_path):
    rows = read_fleurs(fleurs_set(tmp_path))

    assert [row["path"] for row in rows] == [
        "af/af_fleurs_1_2",
        "af/af_fleurs_3_4",
        "arb/arb_fleurs_5_6",
        "zh/zh_fleurs_7_8",
    ]
    # the prompt relative to the set, not to the download of OmniVoice
    assert rows[0]["file_name"] == "prompt/af_fleurs_1.wav"
    assert (tmp_path / rows[0]["file_name"]).exists()
    assert rows[0]["text"] == "Natuurlike faktore."
    assert rows[0]["prompt_text"] == "Die Babiloniërs."
    # the code of the data plan for the model, the code of the set for the directory
    assert [row["language"] for row in rows] == ["af", "af", "ar", "cmn"]
    assert [row["subset"] for row in rows] == ["af", "af", "arb", "zh"]


def test_a_part_of_the_set_is_picked_by_either_code(tmp_path):
    fleurs_set(tmp_path)

    def subsets(languages):
        return sorted({row["subset"] for row in read_fleurs(tmp_path, languages)})

    assert subsets(["cmn"]) == ["zh"]
    assert subsets(["zh", "ar"]) == ["arb", "zh"]
    with pytest.raises(ValueError, match="not in fleurs_multilingual_102"):
        read_fleurs(tmp_path, ["de"])


def test_the_codes_of_the_set_that_the_data_plan_writes_otherwise_are_in_it():
    assert set(PLAN_CODES.values()) <= set(LANGUAGES)
    assert len(PROTOCOL_LANGUAGES) == 102
    assert set(SCRIPT_FIXES) <= set(PROTOCOL_LANGUAGES)


def archive_of(source: Path, path: Path):
    with tarfile.open(path, "w:gz") as tar:
        tar.add(source, arcname=NAME)


def test_the_archive_is_unpacked_without_its_top_directory(tmp_path):
    archive = tmp_path / f"{NAME}.tar.gz"
    archive_of(fleurs_set(tmp_path / "source"), archive)

    target = tmp_path / "data" / "fleurs"
    unpack(archive, target)

    assert (target / f"{NAME}.jsonl").exists()
    assert (target / "prompt" / "zh_fleurs_7.wav").exists()
    # nothing is left next to it
    assert [path.name for path in target.parent.iterdir()] == ["fleurs"]
    # a set already there is not downloaded again
    assert prepare_fleurs(target) == target


def test_an_archive_without_the_set_leaves_nothing(tmp_path):
    archive = tmp_path / "other.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("other/readme.txt")
        tar.addfile(info, io.BytesIO(b""))

    with pytest.raises(ValueError, match="does not hold"):
        unpack(archive, tmp_path / "data" / "fleurs")
    assert list((tmp_path / "data").iterdir()) == []


def test_the_harness_reads_the_set_as_a_set_of_subsets(tmp_path):
    fleurs_set(tmp_path)

    dataset_dir, protocol, prompt_ext = run.load_fleurs_test(tmp_path, ["af", "zh"])

    assert (dataset_dir, prompt_ext) == (tmp_path, "wav")
    assert "fleurs" in run.SUBSET_DATASETS
    assert protocol.subset.unique().tolist() == ["af", "zh"]
    # the prompt as main() opens it
    prompt = (dataset_dir / protocol.file_name.iloc[0]).with_suffix(f".{prompt_ext}")
    assert prompt.exists()


def test_the_harness_scores_the_set_without_its_recogniser(tmp_path, monkeypatch):
    """UTMOS and SIM-o in the harness, no WER: the protocol's CER is fleurs_cer.py."""
    protocol = pd.DataFrame(read_fleurs(fleurs_set(tmp_path / "set")))
    output_dir = tmp_path / "out"
    calls = []

    def score_file(name, value):
        def score(meta, dataset_dir, **kwargs):
            calls.append(name)
            Path(dataset_dir).mkdir(parents=True, exist_ok=True)
            (Path(dataset_dir) / f"{name}.txt").write_text(f"{name.upper()}: {value}")

        return score

    monkeypatch.setattr(run, "utmos", score_file("utmos", 3.5))
    monkeypatch.setattr(run, "spk_sim", score_file("spk_sim", 0.75))
    monkeypatch.setattr(run, "wer", score_file("wer", 1.0))

    run.score_subsets(
        protocol=protocol,
        output_dir=output_dir,
        dataset_dir=tmp_path / "set",
        prompt_ext="wav",
        spk_sim_model="wavlm-ecapa",
        asr_model_name=None,
        file_ext="flac",
        dataset="fleurs",
    )

    assert "wer" not in calls
    summary = pd.read_csv(output_dir / "summary.csv")
    assert summary.subset.tolist() == ["af", "arb", "zh"]
    assert summary.language.tolist() == ["af", "ar", "cmn"]
    assert "error_rate" not in summary
    assert summary.spk_sim.tolist() == [0.75] * 3


def test_a_text_is_compared_a_character_at_a_time():
    # lower case, no punctuation, a space is `|`
    assert prepare_sentence("Hi, Bob!", "eng_Latn") == "h i | b o b"
    # no space next to a Chinese character
    assert prepare_sentence("你好， 世界。", "cmn_Hans") == "你 好 世 界"
    # the short vowels of Arabic are optional
    assert prepare_sentence("مَرحبا", "arb_Arab") == prepare_sentence(
        "مرحبا", "arb_Arab"
    )
    # numbers are kept
    assert prepare_sentence("In 1999.", "eng_Latn") == "i n | 1 9 9 9"


def test_the_errors_are_counted_against_the_characters_of_the_text():
    assert character_errors("Hi, Bob!", "hi bob", "eng_Latn") == (0, 6)
    assert character_errors("Hi, Bob!", "hi rob", "eng_Latn") == (1, 6)
    # nothing recognised: every character is deleted
    assert character_errors("Hi, Bob!", "", "eng_Latn") == (6, 6)


def test_the_score_of_the_set_is_the_mean_of_its_languages():
    table = [
        {"subset": "de", "cer": 2.0, "errors": 2, "characters": 100},
        {"subset": "fr", "cer": 8.0, "errors": 80, "characters": 1000},
        {"subset": "ja", "cer": 30.0, "errors": 30, "characters": 100},
    ]

    summary = set_summary(table)

    assert "Macro-average CER over 3 languages: 13.33%" in summary
    assert "Languages with CER <= 5%: 1/3" in summary
    assert "Languages with CER <= 10%: 2/3" in summary
    assert "Languages with CER <= 20%: 2/3" in summary
    assert "Overall CER: 9.33%" in summary
    # every language is spoken by the model itself: no second average
    assert "speaks itself" not in summary


def test_the_summary_also_averages_the_languages_the_model_speaks_itself():
    table = [
        {"subset": "de", "cer": 2.0, "errors": 2, "characters": 100},
        {"subset": "fr", "cer": 4.0, "errors": 4, "characters": 100},
        # Javanese is read by Indonesian (stand_ins.py)
        {"subset": "jv", "cer": 30.0, "errors": 30, "characters": 100},
    ]

    summary = set_summary(table)

    assert "Macro-average CER over 3 languages: 12.00%" in summary
    assert (
        "Macro-average CER over the 2 languages the model speaks itself: 3.00% "
        "(the other 1 are read by a stand-in, stand_ins.py)"
    ) in summary


def test_a_failed_batch_is_recognised_a_file_at_a_time():
    def transcribe(paths, languages):
        assert set(languages) == {"eng_Latn"}
        if len(paths) > 1 or paths[0] == "long.flac":
            raise ValueError("Max audio length is capped at 40s")
        return [f"text of {paths[0]}"]

    texts = transcribe_robust(
        transcribe, ["a.flac", "long.flac", "b.flac"], "eng_Latn", 2
    )

    assert texts == ["text of a.flac", "", "text of b.flac"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_the_languages_with_audio_are_scored_and_added_to_the_summary(
    tmp_path, monkeypatch
):
    dataset_dir = fleurs_set(tmp_path / "set")
    results = tmp_path / "out"
    # audio for Afrikaans and Arabic; Chinese is not spoken by the model
    for path in ["af/af_fleurs_1_2", "af/af_fleurs_3_4", "arb/arb_fleurs_5_6"]:
        (results / path).parent.mkdir(parents=True, exist_ok=True)
        (results / f"{path}.flac").touch()
    (results / "summary.csv").write_text("subset,spk_sim\naf,0.7\narb,0.6\n")
    texts = {row["path"]: row["text"] for row in read_fleurs(dataset_dir)}
    recognised = []

    def init_omniasr(model_card, device):
        def transcribe(paths, languages):
            recognised.append(languages[0])
            # the first Afrikaans text is recognised without its last word
            return [
                (
                    "Natuurlike."
                    if "1_2" in path
                    else texts[f"{Path(path).parent.name}/{Path(path).stem}"]
                )
                for path in paths
            ]

        return transcribe

    monkeypatch.setattr(fleurs_cer, "init_omniasr", init_omniasr)
    fleurs_cer.main(results, dataset_dir)

    assert recognised == ["afr_Latn", "arb_Arab"]
    table = read_csv(results / "summary_cer.csv")
    assert [row["subset"] for row in table] == ["af", "arb"]
    # "natuurlike|faktore" against "natuurlike": 8 errors in 18 + 20 characters
    assert table[0]["errors"] == "8"
    assert table[0]["characters"] == "38"
    assert float(table[0]["cer"]) == 21.05
    assert float(table[1]["cer"]) == 0.0
    assert (results / "af" / "cer_omniasr.txt").read_text().startswith("CER: 21.05%")
    summary = read_csv(results / "summary.csv")
    assert [row["cer"] for row in summary] == ["21.05", "0.0"]
    assert (
        "Macro-average CER over 2 languages: "
        in (results / "cer_omniasr.txt").read_text()
    )

    # scored again from the csv files, without the recogniser
    recognised.clear()
    fleurs_cer.main(results, dataset_dir)
    assert recognised == []
    assert read_csv(results / "summary_cer.csv") == table


def test_urdu_and_greek_get_their_script_unless_the_protocol_is_asked_for():
    languages = omniasr_languages()
    assert (languages["ur"], languages["el"]) == ("urd_Arab", "ell_Grek")
    assert languages["de"] == "deu_Latn"
    protocol = omniasr_languages(protocol=True)
    assert (protocol["ur"], protocol["el"]) == ("urd_Latn", "ell_Grek_cypr1249")
    assert protocol == PROTOCOL_LANGUAGES


def test_urdu_is_recognised_in_arabic_script_by_default(tmp_path, monkeypatch):
    dataset_dir = fleurs_set(tmp_path / "set", [("ur", "urdu", "1", "2", "سلام", "x")])
    (tmp_path / "out" / "ur").mkdir(parents=True)
    (tmp_path / "out" / "ur" / "ur_fleurs_1_2.flac").touch()
    told = []

    def init_omniasr(model_card, device):
        def transcribe(paths, languages):
            told.extend(languages)
            return ["سلام"] * len(paths)

        return transcribe

    monkeypatch.setattr(fleurs_cer, "init_omniasr", init_omniasr)
    fleurs_cer.main(tmp_path / "out", dataset_dir)
    (tmp_path / "out" / "ur" / "cer_omniasr.csv").unlink()
    fleurs_cer.main(tmp_path / "out", dataset_dir, protocol_languages=True)

    assert told == ["urd_Arab", "urd_Latn"]
