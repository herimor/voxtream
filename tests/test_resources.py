"""The configs and assets the package reads at run time (`voxtream/resources.py`)."""

import ast
import fnmatch
import json
import os
from pathlib import Path

import pytest

from voxtream import resources

REPO = Path(__file__).resolve().parents[1]
# the defaults of the commands, which an installed package must find without a checkout
DEFAULTS = [
    "configs/generator.json",
    "configs/generator_voxtream2.5.json",
    "configs/speaking_rate.json",
    "configs/app.json",
    "assets/audio/english_male.flac",
    "assets/default_texts.json",
    "assets/examples.json",
    "assets/benchmark/meta.csv",
    "assets/language_detection/language_detector.npz",
]


def bundled_patterns():
    """`RESOURCES` of setup.py, the files a wheel carries (setup.py is not run)."""
    tree = ast.parse((REPO / "setup.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "RESOURCES":
            return ast.literal_eval(node.value)
    raise AssertionError("setup.py has no RESOURCES")


def test_every_default_is_bundled_into_a_wheel():
    patterns = bundled_patterns()
    for pattern in patterns:
        assert list(REPO.glob(pattern)), pattern
    for path in DEFAULTS:
        assert (REPO / path).exists(), path
        assert any(fnmatch.fnmatch(path, p) for p in patterns), path
    # and so are the prompts the examples and the benchmark name
    for listed in (
        [
            row[0]
            for row in json.loads((REPO / "assets/examples.json").read_text())[
                "examples"
            ]
        ],
        [
            line.split(",")[0]
            for line in (REPO / "assets/benchmark/meta.csv")
            .read_text()
            .splitlines()[1:]
        ],
    ):
        for path in listed:
            assert any(fnmatch.fnmatch(path, p) for p in patterns), path


def test_a_path_is_found_as_given_then_in_the_repository(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # nothing of the working directory: the file of the repository
    assert resources.find_file("configs/generator.json") == (
        REPO / "configs" / "generator.json"
    )
    # a file of the working directory wins
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "generator.json").write_text("{}")
    assert resources.find_file("configs/generator.json") == Path(
        "configs/generator.json"
    )
    assert os.path.samefile(
        resources.find_file("configs/generator.json"),
        tmp_path / "configs" / "generator.json",
    )
    # a path that is nowhere, or an absolute one, is left as it is
    assert resources.find_file("configs/missing.json") == Path("configs/missing.json")
    assert resources.find_file(tmp_path / "missing") == tmp_path / "missing"


def test_a_wheel_copy_comes_first(tmp_path, monkeypatch):
    copy = tmp_path / "_resources"
    (copy / "configs").mkdir(parents=True)
    (copy / "configs" / "app.json").write_text("{}")
    monkeypatch.setattr(resources, "RESOURCE_ROOTS", (copy, REPO))
    assert resources.resource_path("configs/app.json") == copy / "configs" / "app.json"
    assert resources.resource_path("configs/speaking_rate.json") == (
        REPO / "configs" / "speaking_rate.json"
    )


def test_the_command_line_takes_a_default_outside_a_checkout(tmp_path, monkeypatch):
    from voxtream.utils.generator import existing_file

    monkeypatch.chdir(tmp_path)
    assert existing_file("configs/speaking_rate.json").exists()
    with pytest.raises(Exception, match="File not found"):
        existing_file("configs/missing.json")
