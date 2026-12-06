"""LibriSpeech-PC in the test harness: the original transcripts and their scoring."""

import pandas as pd
import pytest

from voxtream.utils.test.asr import (
    HUBERT,
    prepare_librispeech_sentence,
    score_librispeech,
)
from voxtream.utils.test.run import (
    DATASET_ASR,
    load_librispeech_test,
    read_librispeech_transcripts,
)


def write_chapter(root, speaker, chapter, lines):
    path = root / speaker / chapter
    path.mkdir(parents=True)
    (path / f"{speaker}-{chapter}.trans.txt").write_text(
        "".join(f"{speaker}-{chapter}-{n} {text}\n" for n, text in lines),
        encoding="utf-8",
    )


def test_the_original_transcript_of_each_utterance_is_read(tmp_path):
    write_chapter(tmp_path, "4992", "23283", [("0000", "BUT THE MORE"), ("0003", "SO")])
    write_chapter(tmp_path, "121", "121726", [("0001", "TO DAY IT'S HERE")])

    paths = [
        "4992/23283/4992-23283-0003",
        "121/121726/121-121726-0001",
        "4992/23283/4992-23283-0000",
    ]
    assert read_librispeech_transcripts(tmp_path, paths) == [
        "SO",
        "TO DAY IT'S HERE",
        "BUT THE MORE",
    ]


def test_the_protocol_has_the_text_to_read_and_the_transcript_to_score(tmp_path):
    pd.DataFrame(
        {
            "file_name": ["4992/41806/4992-41806-0009"],
            "path": ["4992/23283/4992-23283-0003"],
            "text": ['So there is to me"! added Sandford.'],
        }
    ).to_csv(tmp_path / "meta_pc_v2.csv", index=False)
    write_chapter(tmp_path / "test-clean", "4992", "23283", [("0003", "SO THERE")])

    split_dir, protocol, _ = load_librispeech_test(tmp_path)
    assert split_dir == tmp_path / "test-clean"
    assert protocol.text.tolist() == ['So there is to me"! added Sandford.']
    assert protocol.transcript.tolist() == ["SO THERE"]


def test_librispeech_pc_is_recognised_with_hubert():
    assert DATASET_ASR["ls-pc"] == HUBERT


def test_a_sentence_keeps_letters_digits_and_apostrophes_only():
    assert prepare_librispeech_sentence("To-day, ’tis   Mr. Smith's 2nd!") == (
        "to day 'tis mr smith's 2nd"
    )


def test_an_utterance_keeps_its_errors_and_words_for_the_set():
    scores = score_librispeech("TO DAY IT IS HERE", "TO DAY IT WAS")
    assert (scores["errors"], scores["words"]) == (2, 5)
    assert scores["wer"] == pytest.approx(0.4)

    # nothing recognised: every word of the reference is deleted
    assert score_librispeech("SO THERE", "")["errors"] == 2
