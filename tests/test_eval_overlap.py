"""Training utterances that overlap with the evaluation data (`eval_overlap.py`)."""

import csv
import json

import numpy as np
import pyarrow.parquet as pq

from voxtream.utils.dataset.multilingual import eval_overlap as eo

WORDS = [
    ("guten", ["ɡ", "uː", "t", "ə", "n"]),
    ("morgen", ["m", "ɔ", "ɾ", "ɡ", "ə", "n"]),
]


def test_a_text_is_its_letters_and_digits():
    assert eo.text_key("Guten Morgen, zusammen!") == eo.text_key(
        "guten  morgen zusammen"
    )
    assert eo.text_key("«Свобода», 5 раз.") == "свобода5раз"
    assert eo.text_key("今日は寒いですね。") == eo.text_key("今日は 寒いですね")
    assert eo.text_key(" ... ") == ""
    assert eo.text_key("Guten Morgen") != eo.text_key("Guten Abend")


def evaluation_sets(root):
    """Tiny copies of the evaluation sets, in their layout; the path of the FLEURS list."""
    cv3 = root / "cv3-eval/data/zero_shot/de"
    cv3.mkdir(parents=True)
    (cv3 / "text").write_text("uttid_1 Guten Morgen, zusammen!\n", encoding="utf8")
    (cv3 / "prompt_text").write_text("uttid_1 Wie geht es dir?\n", encoding="utf8")
    seed = root / "seedtts_testset/en"
    seed.mkdir(parents=True)
    (seed / "meta.lst").write_text(
        "common_voice_en_1-common_voice_en_2|This is the prompt.|prompt-wavs/common_voice_en_1.wav"
        "|This is the target.\n",
        encoding="utf8",
    )
    minimax = root / "minimax-multilingual-tts"
    (minimax / "text").mkdir(parents=True)
    (minimax / "text/german.txt").write_text(
        "german_female|Das ist ein Test.\n", encoding="utf8"
    )
    (minimax / "speaker/german/german_female").mkdir(parents=True)
    (minimax / "speaker/german/german_female/common_voice_de_7.mp3").write_bytes(b"")
    fleurs = root / "fleurs_multilingual_102.jsonl"
    item = {
        "id": "de_fleurs_de_de_123_456",
        "text": "Ein Satz aus FLEURS.",
        "ref_audio": "download/prompt/de_fleurs_de_de_123.wav",
        "ref_text": "Der Text des Prompts.",
    }
    fleurs.write_text(json.dumps(item) + "\n", encoding="utf8")
    return fleurs


def test_the_texts_and_prompts_of_the_evaluation_sets(tmp_path):
    table = eo.collect(tmp_path, evaluation_sets(tmp_path))
    rows = set(
        zip(*(table.column(name).to_pylist() for name in ("kind", "key", "set")))
    )
    assert ("text", "gutenmorgenzusammen", "cv3-eval") in rows
    assert ("text", "wiegehtesdir", "cv3-eval") in rows
    assert ("text", "thisisthetarget", "seedtts") in rows
    assert ("audio", "common_voice_en_1", "seedtts") in rows
    assert ("text", "dasisteintest", "minimax") in rows
    assert ("audio", "common_voice_de_7", "minimax") in rows
    assert ("text", "einsatzausfleurs", "fleurs-102") in rows
    assert ("text", "dertextdesprompts", "fleurs-102") in rows
    assert ("audio", "fleurs/de_de/123", "fleurs-102") in rows


def marked(corpus, tmp_path):
    datasets, work = corpus.root, tmp_path / "work"
    table = eo.collect(datasets, evaluation_sets(datasets))
    (work / "eval_overlap").mkdir(parents=True)
    pq.write_table(table, work / eo.ITEMS)

    def row(path, split, text=None):
        return corpus.utterance("de", WORDS, text=text, path=path, split=split)

    corpus.write(
        "fleurs-r",
        [
            row("de_de/train/1", "train"),
            row("de_de/test/2", "test"),
            row("de_de/dev/3", "dev"),
            row("de_de/train/123", "train"),  # the recording of a prompt
            row("de_de/train/4", "train", "Ein Satz aus FLEURS!"),
        ],
    )
    corpus.write(
        "commonvoice22-sidon/de",
        [
            corpus.utterance("de", WORDS, clip="common_voice_de_5", split="train"),
            corpus.utterance("de", WORDS, clip="common_voice_de_7", split="other"),
            corpus.utterance(
                "de", WORDS, text="guten morgen zusammen", clip="c9", split="other"
            ),
        ],
    )
    # a source that is not checked, with the text of a test item
    corpus.write(
        "cml-tts/de", [corpus.utterance("de", WORDS, text="Das ist ein Test.")]
    )
    return datasets, work, eo.run_mark(datasets, work)


def reasons(work, key):
    return pq.read_table(work / "parts" / key / eo.VERDICT).column("reason").to_pylist()


def test_what_overlaps_is_marked(corpus, tmp_path):
    _, work, summary = marked(corpus, tmp_path)
    assert reasons(work, "fleurs-r") == ["", "split", "split", "audio", "text"]
    # `other` is a split for training in Common Voice
    assert reasons(work, "commonvoice22-sidon/de") == ["", "audio", "text"]
    assert not (work / "parts/cml-tts/de" / eo.VERDICT).exists()
    by_store = {(row["source"], row["lang"]): row for row in summary}
    fleurs = by_store[("fleurs-r", "de")]
    assert (fleurs["utterances_split"], fleurs["utterances_audio"]) == (2, 1)
    assert fleurs["utterances_text"] == 1 and fleurs["utterances"] == 5
    with open(work / "eval_overlap.csv", encoding="utf8") as f:
        assert len(list(csv.DictReader(f))) == 2


def test_the_speaker_of_a_prompt_goes_with_all_that_is_theirs(corpus, tmp_path):
    datasets, work = corpus.root, tmp_path / "work"
    table = eo.collect(datasets, evaluation_sets(datasets))
    (work / "eval_overlap").mkdir(parents=True)
    pq.write_table(table, work / eo.ITEMS)

    def clip(speaker, name):
        return corpus.utterance("de", WORDS, speaker=speaker, clip=name, split="train")

    corpus.write(
        "commonvoice22-sidon/de",
        [
            clip("prompt", "common_voice_de_7"),  # the prompt of the MiniMax set
            clip("prompt", "c1"),
            clip("other", "c2"),
            clip("twin", "c3"),  # the voice of another prompt, under a label of its own
            clip("twin", "c4"),
            clip("other", "c5"),
        ],
        speaker_column="client_id",
    )
    # without embeddings of the prompts the labels alone say who a speaker is
    eo.run_mark(datasets, work)
    key = "commonvoice22-sidon/de"
    assert reasons(work, key) == ["audio", "speaker", "", "", "", ""]

    np.savez(
        work / eo.PROMPTS,
        embedding=np.stack([corpus.voices["twin"]]).astype(np.float32),
        lang=np.asarray(["de"]),
        key=np.asarray(["common_voice_de_99"]),
        text=np.asarray([""]),
        free=np.asarray([True]),
    )
    eo.run_mark(datasets, work)
    assert reasons(work, key) == ["audio", "speaker", "", "speaker", "speaker", ""]
    prompts = eo.load_prompts(work)
    assert set(prompts) == {"de"} and prompts["de"].vectors.shape == (1, 192)

    # a prompt that is not matched by its voice alone: its speaker goes only where the
    # recording is found, an utterance with its transcript in its voice
    for text, expected in (("", ""), (eo.text_key("guten morgen."), "speaker")):
        np.savez(
            work / eo.PROMPTS,
            embedding=np.stack([corpus.voices["other"]]).astype(np.float32),
            lang=np.asarray(["de"]),
            key=np.asarray(["cv3-eval/prompt_audio_1.wav"]),
            text=np.asarray([text]),
            free=np.asarray([False]),
        )
        eo.run_mark(datasets, work)
        assert reasons(work, key) == ["audio", "speaker", expected, "", "", expected]


def test_the_prompts_whose_speakers_are_looked_for(tmp_path):
    evaluation_sets(tmp_path)
    cv3 = tmp_path / "cv3-eval/data/zero_shot/de"
    (cv3 / "waveform").mkdir()
    (cv3 / "waveform/prompt_audio_1.wav").write_bytes(b"")
    (cv3 / "prompt_wav.scp").write_text(
        "uttid_1 data/zero_shot//de/waveform/prompt_audio_1.wav\nuttid_2 data/none.wav\n"
    )
    minimax, of_cv3 = eo.prompt_files(tmp_path)
    assert (minimax.lang, minimax.key, minimax.free) == (
        "de",
        "common_voice_de_7",
        True,
    )
    assert (of_cv3.lang, of_cv3.text, of_cv3.free) == ("de", "wiegehtesdir", False)
    assert of_cv3.key == "cv3-eval/data/zero_shot/de/waveform/prompt_audio_1.wav"


def test_a_word_or_two_is_no_overlap(tmp_path):
    assert eo.is_short("No!") and eo.is_short("Blue demon") and eo.is_short(" - ")
    assert not eo.is_short("él no bebió")
    # a script without spaces: the words cannot be counted, so the text stays
    assert not eo.is_short("こちらこそ。") and not eo.is_short("สวัสดี")
    fleurs = evaluation_sets(tmp_path)
    cv3 = tmp_path / "cv3-eval/data/zero_shot/es"
    cv3.mkdir(parents=True)
    (cv3 / "text").write_text("uttid_1 Firefox\nuttid_2 no\nuttid_3 él no bebió\n")
    keys = set(eo.collect(tmp_path, fleurs).column("key").to_pylist())
    assert "élnobebió" in keys and "firefox" not in keys and "no" not in keys
