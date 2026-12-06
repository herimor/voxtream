"""MiniMax and CV3-Eval in the test harness: the protocols and the scoring."""

import numpy as np
import pytest

from voxtream.utils.test.asr import (
    PARAFORMER_ZH,
    WHISPER_LEAD_IN_SEC,
    prepare_multilingual_sentence,
    require_packages,
    score_multilingual,
    with_lead_in,
)
from voxtream.utils.test.run import (
    DEFAULT_ASR,
    MINIMAX_LANGUAGES,
    load_cv3_eval_test,
    load_minimax_test,
    read_score,
    subset_asr,
)


def minimax_set(root, texts):
    """A directory laid out as the set: `texts` is language -> [(speaker, text)]."""
    for language, lines in texts.items():
        for speaker, _ in lines:
            speaker_dir = root / "speaker" / language / speaker
            speaker_dir.mkdir(parents=True, exist_ok=True)
            (speaker_dir / f"common_voice_{speaker}.mp3").touch()
        text_path = root / "text" / f"{language}.txt"
        text_path.parent.mkdir(exist_ok=True)
        # as in the set: no newline after the last text
        text_path.write_text(
            "\n".join(f"{speaker}|{text}" for speaker, text in lines), encoding="utf-8"
        )


def test_the_minimax_set_has_a_row_a_text_with_its_language_and_prompt(tmp_path):
    texts = {
        "german": [("german_female", "Guten Morgen!"), ("german_male", "Wie geht's?")],
        "chinese": [("chinese_female", "你好，世界。")],
    }
    minimax_set(tmp_path, texts)

    dataset_dir, protocol, prompt_ext = load_minimax_test(tmp_path, ["de", "chinese"])
    assert (dataset_dir, prompt_ext) == (tmp_path, "mp3")
    assert protocol.path.tolist() == [
        "chinese/chinese_female_000",
        "german/german_female_000",
        "german/german_male_001",
    ]
    assert protocol.language.tolist() == ["cmn", "de", "de"]
    assert protocol.subset.tolist() == ["chinese", "german", "german"]
    assert protocol.text.tolist() == ["你好，世界。", "Guten Morgen!", "Wie geht's?"]
    assert protocol.file_name.tolist()[1:] == [
        "speaker/german/german_female/common_voice_german_female.mp3",
        "speaker/german/german_male/common_voice_german_male.mp3",
    ]

    # a part of the set, by the code of a language
    assert load_minimax_test(tmp_path, ["de"])[1].subset.unique().tolist() == ["german"]
    with pytest.raises(ValueError, match="not in the MiniMax set"):
        load_minimax_test(tmp_path, ["klingon"])


def test_the_languages_of_the_minimax_set_are_those_of_the_data_plan():
    from voxtream.utils.text.languages import get_language

    assert len(MINIMAX_LANGUAGES) == 24
    for name, code in MINIMAX_LANGUAGES.items():
        assert get_language(code).code == code, name


def test_mandarin_is_recognised_with_paraformer_and_the_rest_with_whisper():
    assert subset_asr("cmn") == PARAFORMER_ZH
    assert subset_asr("yue") == subset_asr("de") == DEFAULT_ASR
    # a recogniser asked for goes before both
    assert subset_asr("cmn", DEFAULT_ASR) == DEFAULT_ASR


def test_a_text_is_compared_without_case_punctuation_and_optional_marks():
    assert prepare_multilingual_sentence("¿Cómo estás, María?") == "cómo estás maría"
    assert prepare_multilingual_sentence("«Привет» — сказал он.") == "привет сказал он"
    # the vowel signs of Hindi and Thai are marks, and part of their words
    assert prepare_multilingual_sentence("नमस्ते, दुनिया।") == "नमस्ते दुनिया"
    assert prepare_multilingual_sentence("สวัสดี ครับ", characters=True) == " ".join(
        "สวัสดีครับ"
    )
    # the short vowels of Arabic are written or not
    assert prepare_multilingual_sentence("مَرْحَبًا") == "مرحبا"


def test_a_language_is_scored_by_words_or_by_characters():
    assert score_multilingual("Guten Morgen, Welt!", "guten morgen welt", "de") == {
        "wer": 0.0,
        "text": "Guten Morgen, Welt!",
        "pred_text": "guten morgen welt",
    }
    assert score_multilingual("eins zwei drei vier", "eins zwei drei", "de")[
        "wer"
    ] == pytest.approx(0.25)
    # Korean by characters: where a writer puts the spaces is not an error
    assert score_multilingual("한번은 책에서", "한 번은 책에서", "ko")["wer"] == 0.0
    # Japanese has no spaces: one character of five, wherever the recogniser put some
    assert score_multilingual("こんにちは。", "こんに ちわ", "ja")[
        "wer"
    ] == pytest.approx(0.2)


def test_cantonese_is_compared_in_one_script():
    pytest.importorskip("zhconv")
    assert score_multilingual("天氣預測。", "天气预测", "yue")["wer"] == 0.0


def test_cantonese_needs_its_converter(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    with pytest.raises(ImportError, match="pip install zhconv$"):
        require_packages(DEFAULT_ASR, "yue")
    require_packages(DEFAULT_ASR, "de")


def test_a_score_file_is_read_with_or_without_a_percent_sign(tmp_path):
    (tmp_path / "wer.txt").write_text("WER: 2.5%\nWER-norm: 2.0%")
    (tmp_path / "sim.txt").write_text("SPK-SIM: 0.719")
    assert read_score(tmp_path / "wer.txt") == ("WER", 2.5)
    assert read_score(tmp_path / "sim.txt") == ("SPK-SIM", 0.719)


def cv3_eval_set(root, subsets):
    """A directory laid out as the repository: `subsets` is task/name -> [text]."""
    for subset, texts in subsets.items():
        path = root / "data" / subset
        (path / "waveform").mkdir(parents=True)
        ids = [f"uttid_{k + 1}" for k in range(len(texts))]
        (path / "text").write_text(
            "".join(f"{i} {text}\n" for i, text in zip(ids, texts)), encoding="utf-8"
        )
        task, name = subset.split("/")
        (path / "prompt_wav.scp").write_text(
            "".join(
                f"{i} data/{task}//{name}/waveform/prompt_audio_{k + 1}.wav\n"
                for k, i in enumerate(ids)
            )
        )


def test_cv3_eval_has_a_row_a_text_with_the_language_of_its_subset(tmp_path):
    cv3_eval_set(
        tmp_path,
        {
            "zero_shot/en": ["One two.", "Three four."],
            "zero_shot/hard_zh": ["板凳宽，扁担长。"],
            "cross_lingual_zeroshot/to_ja": ["それはね。"],
            "cross_lingual_zeroshot/to_hard_en": ["She sells sea shells."],
        },
    )
    # another task of the repository is not part of the test
    (tmp_path / "data" / "emotion_zeroshot" / "en").mkdir(parents=True)

    dataset_dir, protocol, prompt_ext = load_cv3_eval_test(tmp_path)
    assert (dataset_dir, prompt_ext) == (tmp_path, "wav")
    assert protocol.path.tolist() == [
        "zero_shot/en/uttid_1",
        "zero_shot/en/uttid_2",
        "zero_shot/hard_zh/uttid_1",
        "cross_lingual_zeroshot/to_hard_en/uttid_1",
        "cross_lingual_zeroshot/to_ja/uttid_1",
    ]
    assert protocol.language.tolist() == ["en", "en", "cmn", "en", "ja"]
    assert protocol.text.tolist()[1:3] == ["Three four.", "板凳宽，扁担长。"]
    assert protocol.file_name.tolist()[1] == (
        "data/zero_shot//en/waveform/prompt_audio_2.wav"
    )

    # a part of it: a task, a subset, the subsets of a language
    def subsets(*args):
        return load_cv3_eval_test(tmp_path, *args)[1].subset.unique().tolist()

    assert subsets(["zero_shot"]) == ["zero_shot/en", "zero_shot/hard_zh"]
    assert subsets(["cross_lingual_zeroshot/to_ja"]) == ["cross_lingual_zeroshot/to_ja"]
    assert subsets(None, ["en"]) == [
        "zero_shot/en",
        "cross_lingual_zeroshot/to_hard_en",
    ]
    with pytest.raises(ValueError, match="not in CV3-Eval"):
        load_cv3_eval_test(tmp_path, ["zero_shot/xx"])
    with pytest.raises(ValueError, match="needs --dataset-dir"):
        load_cv3_eval_test(None)


def test_hindi_is_scored_by_characters():
    # a long vowel for a short one is one character of ten, not one word of two
    scores = score_multilingual("शिक्षा नीति", "शिक्षा नीती", "hi")
    assert scores["wer"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    "language, text, transcript, characters",
    [
        ("ar", "مرحبا بالعالم", "مرحبا بالعلم", 12),
        ("vi", "sách nói rất hay", "sách nói rất hai", 13),
        ("el", "καλημέρα κόσμε", "καλημέρα κόσμο", 13),
    ],
)
def test_the_languages_the_minimax_reports_score_by_characters(
    language, text, transcript, characters
):
    # one letter of a word is one character, and a space is none
    scores = score_multilingual(text, transcript, language)
    assert scores["wer"] == pytest.approx(1 / characters)
    assert set(scores) == {"wer", "text", "pred_text"}


def test_numbers_are_compared_as_they_are_written():
    # as in the scoring of the reports the numbers are compared with
    assert score_multilingual("У меня тринадцать книг.", "У меня 13 книг", "ru")[
        "wer"
    ] == pytest.approx(0.25)
    assert score_multilingual("Ich habe dreizehn Bücher.", "Ich habe 13 Bücher", "de")[
        "wer"
    ] == pytest.approx(0.25)
    assert score_multilingual("У меня 13 книг.", "У меня 13 книг", "ru")["wer"] == 0


def test_whisper_hears_silence_before_the_speech():
    wav = np.ones(1600, dtype=np.float32)
    padded = with_lead_in(wav, 16000)
    assert len(padded) == 1600 + int(WHISPER_LEAD_IN_SEC * 16000)
    assert padded.dtype == np.float32 and not padded[:4800].any()
    assert padded[4800:].all()
