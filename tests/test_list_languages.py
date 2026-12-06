"""The languages of a model, from its config.json alone: `voxtream --list-languages`."""

import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import voxtream.run as run
from voxtream.config import SpeechGeneratorConfig
from voxtream.utils.generator.setup import model_languages
from voxtream.utils.text.languages import LANGUAGES, language_name

REPO = Path(__file__).resolve().parents[1]


def config_of(tmp_path, languages=None) -> SpeechGeneratorConfig:
    """The generator config of the repository with a local model of `languages`."""
    model = tmp_path / "model"
    model.mkdir(parents=True)
    (model / "config.json").write_text(
        json.dumps(
            {"embedding_dim": 8, **({"languages": languages} if languages else {})}
        )
    )
    with open(REPO / "configs/generator.json") as f:
        config = SpeechGeneratorConfig(**json.load(f))
    return replace(config, model_repo=str(model))


def test_a_language_has_its_name_and_an_unknown_code_keeps_its_own():
    assert language_name("de") == "German"
    assert language_name("pt-br") == "Portuguese"
    assert language_name("xx") == "xx"


def test_the_languages_come_from_the_config_of_the_model(tmp_path):
    assert model_languages(config_of(tmp_path, ["de", "cmn"])) == ["de", "cmn"]
    # a model of English alone names none
    assert model_languages(config_of(tmp_path / "en")) == []


def test_the_command_lists_the_languages_without_loading_the_model(
    tmp_path, monkeypatch, capsys
):
    config = config_of(tmp_path, ["de", "cmn", "af"])
    path = tmp_path / "generator.json"
    path.write_text(json.dumps(config.__dict__))

    def no_model(*args, **kwargs):
        raise AssertionError("the model was loaded")

    monkeypatch.setattr(run, "SpeechGenerator", no_model)
    monkeypatch.setattr(sys, "argv", ["voxtream", "-c", str(path), "--list-languages"])
    run.main()
    # by name, a code and a name a line
    assert capsys.readouterr().out.splitlines() == [
        "af   Afrikaans",
        "de   German",
        "cmn  Mandarin",
    ]


def test_an_english_model_says_so(tmp_path, monkeypatch, capsys):
    config = config_of(tmp_path)
    path = tmp_path / "generator.json"
    path.write_text(json.dumps(config.__dict__))
    monkeypatch.setattr(sys, "argv", ["voxtream", "-c", str(path), "--list-languages"])
    run.main()
    assert "speaks English alone" in capsys.readouterr().out


def test_the_readme_lists_languages_of_the_data_plan_by_their_names():
    readme = (REPO / "README.md").read_text()
    section = readme.split("## Supported languages")[1].split("\n## ")[0]
    pairs = re.findall(r"\| ([^|`]+?) \| `([a-z]+)`", section)
    assert len(pairs) == 80
    for name, code in pairs:
        assert code in LANGUAGES and language_name(code) == name
