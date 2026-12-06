import json
from types import SimpleNamespace

import numpy as np
import pytest

from voxtream.utils.dataset import phoneme_vocab as pv
from voxtream.utils.dataset.multilingual import phoneme_stats as ps
from voxtream.utils.dataset.phoneme_vocab import Parts
from voxtream.utils.generator.text import special_rows, text_to_phone_tokens

FIRST = pv.NUM_ROOT_SPECIAL


def extended_vocab():
    return pv.PhonemeVocab(
        roots=["a", "t", "tɕ", "r", "s", "n", "ɔːɹ", "e"],
        stress=dict(pv.MULTILINGUAL_STRESS_TOKENS),
        tones=["˥˩", "˧ˀ˥"],
        marks=["aspirated", "palatalized", "syllabic", "raised+voiceless"],
    )


@pytest.mark.parametrize(
    "phone, parts",
    [
        ("ˈɔː", Parts("ɔ", "ˈ", "ː")),
        ("tɕʰ", Parts("tɕ", marks="aspirated")),
        ("ei˥˩", Parts("ei", tone="˥˩")),
        ("ˈaː˧ˀ˥", Parts("a", "ˈ", "ː", "˧ˀ˥")),
        ("ɻ̩˥˩", Parts("ɻ", tone="˥˩", marks="syllabic")),
        ("r̝̊", Parts("r", marks="raised+voiceless")),
        ("ˊo", Parts("o", "ˊ")),  # the stress of Russian
        ("nˈi", Parts("ni", "ˈ")),  # a stress mark is one wherever it stands
        ("ss", Parts("s", length="ː")),
        ("t͡s", Parts("ts")),
        ("ε", Parts("ɛ")),
        ("ɔːɹ", Parts("ɔːɹ")),
        ("ʲ", Parts("ʲ")),
    ],
)
def test_split(phone, parts):
    assert pv.split(phone) == parts
    # the statistics are made with the split of the vocabulary
    assert ps.extended(phone) == parts


def test_a_vocabulary_of_english_alone_is_what_it_was():
    vocab = pv.PhonemeVocab(roots=["ɔ", "æ", "n̩", "tʰ"])
    assert not vocab.extended and vocab.num_streams == 5
    assert vocab.vocab_sizes == (FIRST + 4, 3, 2, 5, 2)
    assert vocab.stream_names == pv.STREAM_NAMES
    assert vocab.normalize("ˈɔː") == (FIRST, 1, 1)
    assert vocab.normalize("ææ") == (FIRST + 1, 0, 0)  # a slip, collapsed
    # a mark is part of the root here, as the English models were trained
    assert vocab.normalize("n̩") == (FIRST + 2, 0, 0)
    assert vocab.row("tʰ") == [FIRST + 3, 0, 0, 0, 0]
    assert vocab.row("t˥") == [pv.ROOT_UNK, 0, 0, 0, 0]
    assert vocab.special(pv.ROOT_EOS) == (pv.ROOT_EOS, 0, 0, 0, 0)
    assert vocab.prompt_tokens(3).shape == (3, 5)


def test_an_extended_vocabulary_has_the_tone_and_the_marks_as_streams():
    vocab = extended_vocab()
    assert vocab.extended and vocab.num_streams == 7
    assert vocab.stream_names == pv.STREAM_NAMES + ("tone", "mark")
    assert vocab.vocab_sizes == (FIRST + 8, 4, 2, 5, 2, 3, 5)
    #                    root       stress long . eow tone mark
    assert vocab.row("a") == [FIRST, 0, 0, 0, 0, 0, 0]
    assert vocab.row("ˈaː˥˩") == [FIRST, 1, 1, 0, 0, 1, 0]
    assert vocab.row("ˌa˧ˀ˥") == [FIRST, 2, 0, 0, 0, 2, 0]
    assert vocab.row("tʰ") == [FIRST + 1, 0, 0, 0, 0, 0, 1]
    assert vocab.row("tɕʰ") == [FIRST + 2, 0, 0, 0, 0, 0, 1]
    assert vocab.row("tʲ") == [FIRST + 1, 0, 0, 0, 0, 0, 2]
    assert vocab.row("r̝̊") == [FIRST + 3, 0, 0, 0, 0, 0, 4]
    assert vocab.row("ˊeʲ") == [FIRST + 7, 3, 0, 0, 0, 0, 2]  # Russian stress; a glide
    assert vocab.row("ss") == [FIRST + 4, 0, 1, 0, 0, 0, 0]  # a doubled root is long
    assert vocab.row("n̩") == [FIRST + 5, 0, 0, 0, 0, 0, 3]  # the syllabic n of English
    assert vocab.row("ɔːɹ") == [FIRST + 6, 0, 0, 0, 0, 0, 0]
    # the first three are what `normalize` gives
    assert vocab.normalize("ˈaː˥˩") == (FIRST, 1, 1)
    assert vocab.special(pv.ROOT_BOS) == (pv.ROOT_BOS,) + (0,) * 6
    prompt = vocab.prompt_tokens(3)
    assert prompt.shape == (3, 7) and prompt[:, 0].tolist() == [1, 4, 4]
    assert not prompt[:, 1:].any()


def test_what_the_vocabulary_does_not_have_costs_as_little_as_it_can():
    vocab = extended_vocab()
    # a root it does not have is unknown, with nothing on it
    assert vocab.row("ˈx˥˩") == [pv.ROOT_UNK, 0, 0, 0, 0, 0, 0]
    # a tone it does not have: the phoneme without a tone
    assert vocab.row("a˩") == [FIRST, 0, 0, 0, 0, 0, 0]
    # marks it does not have together: the first of them it has alone
    assert vocab.row("tʰʲ")[pv.MARK] == 1  # aspirated, the more frequent of the two
    assert vocab.row("tʲʷ")[pv.MARK] == 2  # palatalized; it has no "labialized"
    assert vocab.row("tʷ") == [FIRST + 1, 0, 0, 0, 0, 0, 0]
    assert vocab.mark_token("") == pv.MARK_PAD


def test_a_vocabulary_is_built_from_the_files_of_the_statistics(tmp_path):
    (tmp_path / "roots.json").write_text(json.dumps({"t": 5, "a": 9, "o": 7}))
    attributes = {
        "stress": {"valid": {"ˈ": 9, "ˌ": 3, "ˊ": 2}, "dropped": {}},
        "tone": {"valid": {"˥˩": 8, "˧˥": 4}, "dropped": {"˦": 1}},
        "mark": {"valid": {"aspirated": 5}, "dropped": {}},
        "mark_combinations": {
            "valid": {"aspirated": 5, "raised+voiceless": 2},
            "dropped": {"aspirated+palatalized": 1},
        },
    }
    (tmp_path / "attributes.json").write_text(json.dumps(attributes))
    vocab = pv.PhonemeVocab.from_counts(
        tmp_path / "roots.json", attributes=tmp_path / "attributes.json"
    )
    assert vocab.roots == ["a", "o", "t"]  # the most frequent first
    assert vocab.tones == ["˥˩", "˧˥"] and vocab.marks == [
        "aspirated",
        "raised+voiceless",
    ]
    assert vocab.stress == pv.MULTILINGUAL_STRESS_TOKENS
    assert vocab.vocab_sizes == (FIRST + 3, 4, 2, 5, 2, 3, 3)
    # without the file of the attributes it is a vocabulary of five streams
    assert pv.PhonemeVocab.from_counts(tmp_path / "roots.json").num_streams == 5

    vocab.save(tmp_path / "vocab.json")
    saved = json.loads((tmp_path / "vocab.json").read_text())
    assert saved["streams"][-2:] == ["tone", "mark"]
    assert saved["vocab_sizes"] == list(vocab.vocab_sizes)
    again = pv.PhonemeVocab.load(tmp_path / "vocab.json")
    assert (again.roots, again.tones, again.marks) == (
        vocab.roots,
        vocab.tones,
        vocab.marks,
    )
    assert again.row("ˊo˧˥") == vocab.row("ˊo˧˥") == [FIRST + 1, 3, 0, 0, 0, 2, 0]
    # a file without tones and marks is read as it was written
    del saved["tones"], saved["marks"], saved["streams"]
    (tmp_path / "old.json").write_text(json.dumps(saved))
    assert pv.PhonemeVocab.load(tmp_path / "old.json").num_streams == 5


def test_the_tokens_fit_the_streams_as_they_are_stored():
    with pytest.raises(ValueError):
        pv.PhonemeVocab(roots=[str(k) for k in range(251)])
    with pytest.raises(ValueError):
        pv.PhonemeVocab(roots=["a"], tones=["˥", "˥"])
    row = np.array(extended_vocab().row("ˈaː˥˩"), dtype=np.uint8)
    assert row.tolist() == [FIRST, 1, 1, 0, 0, 1, 0]


class Phonemizer:
    def __init__(self, phonemes):
        self.phonemes = phonemes

    def phonemize(self, text, language):
        return self.phonemes


def test_inference_makes_rows_of_the_streams_of_the_vocabulary():
    vocab = extended_vocab()
    tokens, carry = text_to_phone_tokens(
        "x",
        SimpleNamespace(),
        vocab,
        Phonemizer("tʰ|ˈa˥˩ n̩."),
        normalize=False,
        language="cmn",
    )
    assert tokens.shape == (3, 7) and carry == ""
    assert tokens.tolist() == [
        [FIRST + 1, 0, 0, 0, 0, 0, 1],
        [FIRST, 1, 0, 0, pv.EOW_SET, 1, 0],
        [FIRST + 5, 0, 0, pv.PUNCT_TOKENS["."], pv.EOW_SET, 0, 3],
    ]
    # the rows of BOS and EOS are as wide as the rows of the phonemes
    assert special_rows([pv.ROOT_EOS], vocab.num_streams).shape == (1, 7)
    assert special_rows([pv.ROOT_EOS]).shape == (1, 5)

    english = pv.PhonemeVocab(roots=["t", "a"])
    tokens, _ = text_to_phone_tokens(
        "x", SimpleNamespace(), english, Phonemizer("t|ˈa."), normalize=False
    )
    assert tokens.tolist() == [[FIRST, 0, 0, 0, 0], [FIRST + 1, 1, 0, 1, 1]]
