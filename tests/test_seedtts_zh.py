"""Seed-TTS test-zh in the test harness: the protocol file and the character scoring."""

import pytest

from voxtream.utils.test.asr import PARAFORMER_ZH, require_packages
from voxtream.utils.test.run import (
    DATASET_ASR,
    DATASET_LANGUAGE,
    SEEDTTS_PROTOCOLS,
    load_seedtts_test,
)

META = (
    "a-1|提示文本。|prompt-wavs/a-0.wav|简单地说，这是测试。\n"
    "b-1|另一个提示。|prompt-wavs/b-0.wav|第二句话。\n"
)


def test_the_prompts_of_a_seedtts_set_are_read_in_the_format_they_are_in(tmp_path):
    (tmp_path / "prompt-wavs").mkdir()
    (tmp_path / "meta.lst").write_text(META, encoding="utf-8")
    (tmp_path / "prompt-wavs" / "a-0.wav").touch()

    # the set as downloaded: WAV prompts, whatever the format of the generated files
    _, protocol, prompt_ext = load_seedtts_test(tmp_path, "flac")
    assert prompt_ext == "wav"
    assert protocol.path.tolist() == ["a-1", "b-1"]
    assert protocol.text.tolist() == ["简单地说，这是测试。", "第二句话。"]

    # a copy of the prompts in the format asked for goes first
    (tmp_path / "prompt-wavs" / "a-0.flac").touch()
    assert load_seedtts_test(tmp_path, "flac")[2] == "flac"


def test_seedtts_zh_is_mandarin_scored_with_paraformer():
    assert DATASET_LANGUAGE["seedtts-zh"] == "cmn"
    assert DATASET_ASR["seedtts-zh"] == PARAFORMER_ZH


def test_seedtts_hard_reads_the_hard_cases_of_the_zh_directory(tmp_path):
    (tmp_path / "prompt-wavs").mkdir()
    (tmp_path / "meta.lst").write_text(META, encoding="utf-8")
    (tmp_path / "hardcase.lst").write_text(
        "h-1|提示文本。|prompt-wavs/a-0.wav|四是四，十是十。\n", encoding="utf-8"
    )
    (tmp_path / "prompt-wavs" / "a-0.wav").touch()

    _, protocol, _ = load_seedtts_test(
        tmp_path, "flac", SEEDTTS_PROTOCOLS["seedtts-hard"]
    )
    assert protocol.path.tolist() == ["h-1"]
    assert protocol.file_name.tolist() == ["prompt-wavs/a-0.wav"]
    assert DATASET_LANGUAGE["seedtts-hard"] == "cmn"
    assert DATASET_ASR["seedtts-hard"] == PARAFORMER_ZH


def test_a_missing_package_of_the_scoring_is_named(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    with pytest.raises(ImportError, match="pip install funasr zhconv zhon"):
        require_packages(PARAFORMER_ZH, "cmn")
    with pytest.raises(ImportError, match="pip install zhconv zhon"):
        require_packages("openai/whisper-large-v3", "cmn")
    # the English scoring needs nothing more
    require_packages("openai/whisper-large-v3", "en")


def test_chinese_is_scored_by_characters_without_punctuation():
    pytest.importorskip("zhon")
    pytest.importorskip("zhconv")
    from voxtream.utils.test.asr import prepare_chinese_sentence, score_chinese

    assert prepare_chinese_sentence("你好，世界！") == "你 好 世 界"
    # punctuation and the script of the transcript do not count
    assert score_chinese("简体字，对吗？", "簡體字對嗎")["wer"] == 0.0
    # one character of four
    scores = score_chinese("以准备好。", "已准备好")
    assert scores["wer"] == pytest.approx(0.25)
    assert scores["pred_text"] == "已准备好"
