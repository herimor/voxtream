import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset import phoneme_vocab as pv
from voxtream.utils.dataset.multilingual import phoneme_stats as ps
from voxtream.utils.dataset.pipeline import ru_stress as rs
from voxtream.utils.generator.text import text_to_phone_tokens
from voxtream.utils.text.ru import stress as ra

RU = ra.RU_STRESS


def test_the_mark_is_one_and_the_same_everywhere():
    assert pv.RU_STRESS == RU and RU in ps.STRESS
    assert RU not in pv.STRESS_TOKENS and pv.MULTILINGUAL_STRESS_TOKENS[RU] == 3


@pytest.mark.parametrize(
    "form, found",
    [
        ("зам+очек", ([1], 3)),
        ("+Это", ([0], 2)),
        ("когд+а-ниб+удь", ([1, 3], 4)),
        ("не", ([], 1)),  # a word RUAccent gave no stress
        ("в", None),  # no vowel
        ("iPhone", None),  # no Cyrillic vowel
        ("пл+", None),  # a mark before nothing
    ],
)
def test_stressed_vowels(form, found):
    assert ra.stressed_vowels(form) == found


def test_the_stress_of_ruaccent_takes_the_place_of_the_marks_of_espeak():
    # espeak-ng read "замок" as "замо́к" and reduced the vowels for it; only the mark moves
    assert ra.place_stress(["z", "a", "m", "ˈo", "k"], "з+амок") == (
        ["z", RU + "a", "m", "o", "k"],
        "ruaccent",
    )
    # the secondary stress of espeak-ng goes too, and a compound has two stresses
    phones = ["k", "ʌ", "ɡ", "d", "ˌɑ", "nʲ", "i", "b", "ˈu", "tʲ"]
    out, source = ra.place_stress(phones, "когд+а-ниб+удь")
    assert [p for p in out if p[0] == RU] == [
        RU + "ɑ",
        RU + "u",
    ] and source == "ruaccent"
    assert not any(p[0] in "ˈˌ" for p in out)
    # "ja", "ju" are the vowels of "я", "ю"; the soft sign after "р" is no syllable
    assert ra.place_stress(["ˈja", "dʲ", "i", "r", "n", "ʌ", "m", "u"], "+ядерному")[0][
        0
    ] == (RU + "ja")
    assert ra.place_stress(["tʲ", "i", "pʲ", "ˈe", "r", "ɪʲ"], "теп+ерь") == (
        ["tʲ", "i", "pʲ", RU + "e", "r", "ɪʲ"],
        "ruaccent",
    )


def test_a_word_ruaccent_left_unstressed_has_no_mark():
    assert ra.place_stress(["nʲ", "ˈe"], "не") == (["nʲ", "e"], "unstressed")
    assert ra.place_stress(["ˈi", "ɭʲ", "i"], "или") == (["i", "ɭʲ", "i"], "unstressed")


def test_without_a_reading_of_ruaccent_the_mark_is_where_espeak_put_it():
    # no forms at all: the primary stress, and no secondary one
    assert ra.place_stress(["m", "ˌo", "ɭ", "ʌ", "k", "ˈo"]) == (
        ["m", "o", "ɭ", "ʌ", "k", RU + "o"],
        "espeak",
    )
    # a word that has only a secondary stress keeps it as its stress
    assert ra.place_stress(["ˌo", "n"]) == ([RU + "o", "n"], "espeak")
    # a word in Latin letters, a word whose vowels cannot be counted off
    assert ra.place_stress(["ˈaɪ", "f", "ˌəʊ", "n"], "iPhone")[1] == "espeak"
    assert ra.place_stress(["p", "ˈi", "a", "dʲ", "ˈi", "n"], "пи1") == (
        ["p", RU + "i", "a", "dʲ", RU + "i", "n"],
        "espeak",
    )
    # done twice it is the same
    once = ra.place_stress(["m", "ˌo", "ɭ", "ʌ", "k", "ˈo"])[0]
    assert ra.place_stress(once)[0] == once
    marked = ra.place_stress(["z", "a", "m", "ˈo", "k"], "з+амок")[0]
    assert ra.place_stress(marked, "з+амок")[0] == marked


def test_mark_stress_needs_a_form_for_every_word():
    phones = [["z", "a", "m", "ˈo", "k"], ["nʲ", "ˈe"]]
    assert ra.mark_stress(phones, ["з+амок", "не"]) == [
        ["z", RU + "a", "m", "o", "k"],
        ["nʲ", "e"],
    ]
    fallback = [["z", "a", "m", RU + "o", "k"], ["nʲ", RU + "e"]]
    assert ra.mark_stress(phones) == fallback
    assert ra.mark_stress(phones, ["з+амок"]) == fallback


def test_the_stress_marks_are_those_of_the_vocabulary(tmp_path):
    english = pv.PhonemeVocab(roots=["o", "a"])
    assert english.vocab_sizes[pv.PREFIX] == 3
    assert english.normalize("ˈo") == (pv.NUM_ROOT_SPECIAL, 1, 0)
    # a vocabulary without the Russian mark does not know a phoneme that has it
    assert english.normalize(RU + "o")[0] == pv.ROOT_UNK

    both = pv.PhonemeVocab(roots=["o", "a"], stress=dict(pv.MULTILINGUAL_STRESS_TOKENS))
    assert both.vocab_sizes[pv.PREFIX] == 4
    assert both.normalize(RU + "o") == (pv.NUM_ROOT_SPECIAL, 3, 0)
    assert both.normalize("ˌaː") == (pv.NUM_ROOT_SPECIAL + 1, 2, 1)
    both.save(tmp_path / "vocab.json")
    again = pv.PhonemeVocab.load(tmp_path / "vocab.json")
    assert again.stress == both.stress and again.vocab_sizes == both.vocab_sizes

    # a file without the Russian mark is the vocabulary it was trained as
    old = json.loads((tmp_path / "vocab.json").read_text())
    del old["stress"]
    (tmp_path / "old.json").write_text(json.dumps(old))
    assert pv.PhonemeVocab.load(tmp_path / "old.json").vocab_sizes[pv.PREFIX] == 3
    english.save(tmp_path / "english.json")
    assert pv.PhonemeVocab.load(tmp_path / "english.json").stress == pv.STRESS_TOKENS
    with pytest.raises(ValueError):
        pv.PhonemeVocab(roots=["o"], stress={"ˈ": 1, RU: 3})


class Phonemizer:
    """espeak-ng for a test: the phonemes it would print, whatever the text."""

    def __init__(self, phonemes):
        self.phonemes = phonemes

    def phonemize(self, text, language):
        return self.phonemes


def tokens(language, stress_words=None):
    vocab = pv.PhonemeVocab(
        roots=["z", "a", "m", "o", "k", "nʲ", "e"],
        stress=dict(pv.MULTILINGUAL_STRESS_TOKENS),
    )
    out, _ = text_to_phone_tokens(
        "замок не.",
        SimpleNamespace(),
        vocab,
        Phonemizer("z|a|m|ˈo|k nʲ|ˌe."),
        normalize=False,
        language=language,
        stress_words=stress_words,
    )
    return out[:, pv.PREFIX].tolist()


def test_inference_puts_the_russian_token_where_ruaccent_or_espeak_says():
    # with RUAccent: its stress, and none on the word it left unstressed
    assert tokens("ru", ["з+амок", "не"]) == [0, 3, 0, 0, 0, 0, 0]
    # without: the Russian token on the stress of espeak-ng
    assert tokens("ru") == [0, 0, 0, 3, 0, 0, 3]
    # another language keeps the marks of espeak-ng
    assert tokens("en-us") == [0, 0, 0, 1, 0, 0, 2]


ALIGNMENT = pa.schema(
    [("path", pa.string()), ("text_norm", pa.string()), ("word", pa.list_(pa.string()))]
    + [(name, pa.list_(pa.int32())) for name in ("word_start", "word_end")]
    + [(name, pa.list_(pa.uint8())) for name in ("word_score", "word_nph")]
    + [("phone", pa.list_(pa.string()))]
    + [(name, pa.list_(pa.int32())) for name in ("phone_start", "phone_end")]
    + [("punct", pa.list_(pa.string())), ("punct_pos", pa.list_(pa.uint16()))]
)


def test_the_stored_phonemes_get_the_stress_of_stress_parquet(tmp_path):
    def row(path, words, phones):
        flat = [p for word in phones for p in word]
        return {
            "path": path,
            "text_norm": " ".join(words),
            "word": words,
            "word_start": [100 * k for k in range(len(words))],
            "word_end": [100 * k + 90 for k in range(len(words))],
            "word_score": [200] * len(words),
            "word_nph": [len(word) for word in phones],
            "phone": flat,
            "phone_start": [10 * k for k in range(len(flat))],
            "phone_end": [10 * k + 10 for k in range(len(flat))],
            "punct": ["."],
            "punct_pos": [len(words)],
        }

    rows = [
        row("ru/1", ["замок", "не"], [["z", "a", "m", "ˈo", "k"], ["nʲ", "ˈe"]]),
        row("ru/2", ["он"], [["ˌo", "n"]]),  # no stressed words stored for it
        row("uk/1", ["замок"], [["z", "a", "m", "ˈo", "k"]]),  # another language
    ]
    pq.write_table(
        pa.Table.from_pylist(rows, ALIGNMENT), tmp_path / "alignment.parquet"
    )
    meta = [
        {"path": r["path"], "lang": r["path"][:2], "duration": 1.0, "num_frames": 13}
        | {"n_words": len(r["word"]), "n_phones": len(r["phone"])}
        for r in rows
    ]
    pq.write_table(pa.Table.from_pylist(meta), tmp_path / "metadata.parquet")
    pq.write_table(
        pa.table({"path": ["ru/1"], "word_stressed": [["з+амок", "не"]]}),
        tmp_path / "stress.parquet",
    )
    counts = rs.place(tmp_path)
    assert counts["utterances"] == 2 and counts["words"] == 3
    assert (counts["ruaccent"], counts["unstressed"], counts["espeak"]) == (1, 1, 1)
    assert counts["moved"] == 1 and counts["without_forms"] == 1

    now = pq.read_table(tmp_path / "alignment.parquet").to_pylist()
    assert now[0]["phone"] == ["z", RU + "a", "m", "o", "k", "nʲ", "e"]
    assert now[1]["phone"] == [RU + "o", "n"]
    assert now[2] == rows[2]
    # nothing but the marks changed, and the metadata was not written again
    for name in ("word_nph", "phone_start", "phone_end", "word"):
        assert now[0][name] == rows[0][name]
    assert (tmp_path / "alignment.before-stress.parquet").exists()
    assert not (tmp_path / "metadata.before-stress.parquet").exists()
    assert rs.placed(tmp_path)
    # a second run finds nothing to move
    again = rs.place(tmp_path)
    assert again["moved"] == 0
    assert pq.read_table(tmp_path / "alignment.parquet").to_pylist() == now


# ---------------------------------------------------------------------------
# a stress the writer set in the text
# ---------------------------------------------------------------------------


def test_a_written_stress_is_taken_out_of_the_text_and_other_pluses_stay():
    from voxtream.utils.text.ru.stress import split_written_stress

    assert split_written_stress("Это мой зам+ок.") == (
        "Это мой замок.",
        "Это мой зам+ок.",
    )
    # it opens a word, stands before "ё", in capitals
    assert split_written_stress("+Это вс+ё, КОШК+А")[0] == "Это всё, КОШКА"
    # not before a vowel, after a digit or a Latin letter, or of a "++": read aloud
    for text in ("2 + 2", "C++ и C++онлайн", "5+один", "+7 999", "к+ шка", "x+а"):
        clean, marked = split_written_stress(text)
        assert clean == text and "+" not in marked and len(marked) == len(text)


def test_written_forms_go_before_those_of_ruaccent():
    from voxtream.utils.text.ru.stress import (
        mark_stress,
        merge_forms,
        split_written_stress,
        written_forms,
    )

    text, marked = split_written_stress("Кошк+а сидит на окне, а 2 + 2 = 4")
    words = ["Кошка", "сидит", "на", "окне", "а", "2", "+", "2", "=", "4"]
    written = written_forms(marked, words)
    assert written == ["Кошк+а"] + [None] * 9

    phones = [["k", "ˈo", "ʃ", "k", "a"], ["sʲ", "i", "dʲ", "ˈi", "t"]]
    ruaccent = ["к+ошка", "сид+ит"]
    merged = merge_forms(phones, written[:2], ruaccent)
    assert merged == ["Кошк+а", "сид+ит"]
    assert mark_stress(phones, merged) == [
        ["k", "o", "ʃ", "k", "ˊa"],
        ["sʲ", "i", "dʲ", "ˊi", "t"],
    ]
    # no RUAccent: the other words keep the stress of espeak-ng
    merged = merge_forms(phones, written[:2])
    assert merged == ["Кошк+а", None]
    assert mark_stress(phones, merged)[1] == ["sʲ", "i", "dʲ", "ˊi", "t"]
    # a form that does not fit the phonemes of its word leaves it to RUAccent
    assert merge_forms(phones[:1], ["к+ошкаа"], ruaccent[:1]) == ["к+ошка"]
