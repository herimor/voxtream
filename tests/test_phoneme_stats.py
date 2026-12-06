import csv
import json

import pytest

from voxtream.utils.dataset.multilingual import phoneme_stats as ps
from voxtream.utils.dataset.multilingual.phoneme_stats import Parts


@pytest.mark.parametrize(
    "phone, parts",
    [
        ("ˈɔː", Parts("ɔ", "ˈ", "ː")),
        ("ˌa", Parts("a", "ˌ")),
        ("ɔːɹ", Parts("ɔːɹ")),  # a length mark inside the root stays
        ("iːː", Parts("i", "", "ː")),
        (".n,", Parts("n")),
        ("bʲ", Parts("bʲ")),  # nothing but stress and length is taken off
        ("ˈa˥˩", Parts("a˥˩", "ˈ")),
        ("ææ", Parts("ææ")),  # halved against the roots of its language, not here
    ],
)
def test_current_is_what_the_vocabulary_does_before_its_lookup(phone, parts):
    assert ps.current(phone) == parts


@pytest.mark.parametrize(
    "phone, parts",
    [
        ("ˈɔː", Parts("ɔ", "ˈ", "ː")),
        ("bʲ", Parts("b", marks="palatalized")),
        ("tʃʲ", Parts("tʃ", marks="palatalized")),
        ("ˈtɕʰ", Parts("tɕ", "ˈ", marks="aspirated")),
        ("ei˥˩", Parts("ei", tone="˥˩")),
        ("ˈaː˧ˀ˥", Parts("a", "ˈ", "ː", "˧ˀ˥")),  # the glottal mark of a tone
        ("ɻ̩˥˩", Parts("ɻ", tone="˥˩", marks="syllabic")),
        ("ɑ̃", Parts("ɑ", marks="nasalized")),
        ("kʼ", Parts("k", marks="ejective")),
        ("r̝̊", Parts("r", marks="raised+voiceless")),
        ("t͡s", Parts("ts")),
        ("t͡st͡sʲ", Parts("ts", length="ː", marks="palatalized")),
        ("ss", Parts("s", length="ː")),  # a doubled letter is a long one
        ("tʰː", Parts("t", length="ː", marks="aspirated")),
        ("nˈi", Parts("ni", "ˈ")),  # a stress mark is one wherever it stands
        ("ɔːɹ", Parts("ɔːɹ")),
        ("ε", Parts("ɛ")),
        ("n̩", Parts("n", marks="syllabic")),
        ("ʲ", Parts("ʲ")),  # a mark alone is a phoneme
        ("ˈʲ", Parts("ʲ", "ˈ")),
    ],
)
def test_extended_takes_off_what_is_written_on_the_letters(phone, parts):
    assert ps.extended(phone) == parts


def test_a_repetition_is_its_half_where_the_language_has_the_half():
    assert ps.current_roots({"ææ": 2, "ˈæ": 5, "ss": 3}) == {"æ": 7, "ss": 3}
    assert ps.extended_roots({"ææ": 2, "ˈæ": 5, "ss": 3, "sʲ": 1}) == {"æ": 7, "s": 4}


def test_slips_are_not_of_the_inventory():
    roots = ps.Counter({"a": 90_000, "t": 9_995, "nˈi": 5})
    assert ps.inventory(roots) == ["a", "t"]


def rows(path):
    with open(path, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_tables(tmp_path):
    english = tmp_path / "english.json"
    english.write_text(json.dumps({"n": 100, "n̩": 5, "t": 80, "ɔːɹ": 3}))
    counted = [
        {
            "source": "A",
            "lang": "ru",
            "utterances": 2,
            "hours": 1.0,
            "phones": {"n": 50, "nʲ": 20, "ˈa": 30},
        },
        {
            "source": "B",
            "lang": "ru",
            "utterances": 1,
            "hours": 0.5,
            "phones": {"t": 100},
        },
        {
            "source": "A",
            "lang": "cmn",
            "utterances": 1,
            "hours": 2.0,
            "phones": {"a˥": 60, "a˥˩": 20, "tʰ": 20},
        },
    ]
    names = {"ru": "Russian", "en": "English"}
    summary = ps.tables(counted, english, names, tmp_path / "out", english_hours=9.0)
    assert summary["raw_phonemes"] == 7 and summary["languages"] == 3
    # English brings its roots: "n̩" and "ɔːɹ" in the current split, "ɔːɹ" in the extended one
    assert (summary["roots_current"], summary["roots_extended"]) == (9, 4)

    pooled = rows(tmp_path / "out" / "phonemes_pooled.csv")
    assert [(r["phoneme"], r["tokens"], r["in_english"]) for r in pooled] == [
        ("t", "200", "1"),
        ("n", "175", "1"),
        ("a", "110", "0"),
        ("ɔːɹ", "3", "1"),
    ]
    # English is one of the languages, and the syllabic n of English is an n too
    assert (
        pooled[0]["languages"] == "3" and pooled[0]["tokens_without_english"] == "120"
    )
    assert pooled[1]["english_tokens"] == "105"
    assert pooled[2]["english_tokens"] == "0" and pooled[2]["languages"] == "2"
    assert float(pooled[-1]["cumulative_pct"]) == 100.0

    overlap = {r["lang"]: r for r in rows(tmp_path / "out" / "english_overlap.csv")}
    ru, cmn = overlap["ru"], overlap["cmn"]
    assert (ru["language"], ru["hours"], ru["tokens"]) == ("Russian", "1.5", "200")
    assert (ru["phonemes"], ru["shared"], ru["not_in_english"]) == ("3", "2", "a")
    assert float(ru["tokens_covered_pct"]) == 85.0
    # as the vocabulary splits it now, "nʲ" is a root English does not have
    assert (ru["phonemes_current"], ru["shared_current"]) == ("4", "2")
    assert float(ru["tokens_covered_pct_current"]) == 75.0
    assert (cmn["phonemes"], cmn["shared"]) == ("2", "1")
    assert (cmn["phonemes_current"], cmn["shared_current"]) == ("3", "0")
    # the language that shares most comes first, and English is not set against itself
    assert list(overlap) == ["ru", "cmn"]

    attributes = {
        (r["attribute"], r["value"]): r["tokens"]
        for r in rows(tmp_path / "out" / "attributes.csv")
    }
    assert attributes["tone", "˥"] == "60" and attributes["tone", "˥˩"] == "20"
    assert attributes["mark", "palatalized"] == "20"
    assert attributes["mark", "aspirated"] == "20"
    assert attributes["stress", "ˈ"] == "30"

    by_language = rows(tmp_path / "out" / "phonemes_by_language.csv")
    assert [r["phoneme"] for r in by_language if r["lang"] == "ru"] == ["t", "n", "a"]
    assert [r["phoneme"] for r in by_language if r["lang"] == "en"] == ["n", "t", "ɔːɹ"]
    raw = {r["raw"]: r for r in rows(tmp_path / "out" / "raw_phonemes.csv")}
    assert (raw["nʲ"]["root"], raw["nʲ"]["marks"]) == ("n", "palatalized")
    assert raw["nʲ"]["root_current"] == "nʲ"
    sizes = {r["lang"]: r for r in rows(tmp_path / "out" / "languages.csv")}
    assert sizes["cmn"]["tones"] == "2" and sizes["cmn"]["roots_extended"] == "2"
    assert sizes["en"]["hours"] == "9.0" and sizes["en"]["tokens"] == "188"
    assert (sizes["en"]["roots_current"], sizes["en"]["roots_extended"]) == ("4", "3")
    assert len(rows(tmp_path / "out" / "datasets.csv")) == 3
    assert len(rows(tmp_path / "out" / "raw_counts.csv")) == 7


def test_only_the_languages_with_enough_hours_are_taken(tmp_path, capsys):
    english = tmp_path / "english.json"
    english.write_text(json.dumps({"n": 100}))
    counted = [
        {"source": "A", "lang": lang, "utterances": 1, "hours": 1.0, "phones": {"a": 5}}
        for lang in ("ru", "lb", "cmn")
    ]
    counts = tmp_path / "counts.json"
    counts.write_text(json.dumps(counted))
    hours = tmp_path / "hours.csv"
    hours.write_text("lang,hours_total\nru,50.0\nlb,8.0\ncmn,3.0\ntotal,61.0\n")
    out = tmp_path / "out"
    ps.main(
        ["--counts", str(counts), "--english", str(english), "-o", str(out)]
        + ["--hours", str(hours), "--min-hours", "10", "--always", "cmn"]
    )
    assert "left out, under 10 h: lb" in capsys.readouterr().out
    # Mandarin is taken whatever the table says, and English is always there
    assert {r["lang"] for r in rows(out / "languages.csv")} == {"ru", "cmn", "en"}
    assert {r["lang"] for r in rows(out / "datasets.csv")} == {"ru", "cmn"}


def test_the_vocabulary_is_english_and_the_roots_with_tokens_and_a_home():
    per_lang = {
        "ru": ps.Counter({"a": 900, "x": 99, "r": 1}),  # "r": 0.1 % of ru, 1 token
        "cy": ps.Counter({"a": 9_000, "ɨ": 600, "ɬ": 300, "x": 100}),
    }
    english = {"n": 500, "a": 10}
    rows = ps.vocabulary(per_lang, english, min_count=150, min_share=0.05)
    by = {row["phoneme"]: row for row in rows}
    # most frequent first, the tokens of English counted in
    assert [row["phoneme"] for row in rows][:2] == ["a", "ɨ"] and by["a"][
        "tokens"
    ] == 9_910
    assert by["a"]["tokens_without_english"] == 9_900
    # a root of English is of the vocabulary whatever its count elsewhere
    assert by["n"]["valid"] == 1 and by["n"]["why"] == "a root of English"
    assert by["n"]["top_language"] == "" and by["n"]["tokens"] == 500
    # enough tokens, and a phoneme of one language
    assert by["ɨ"]["valid"] == 1 and by["ɨ"]["top_language"] == "cy"
    assert by["ɨ"]["why"] == "6.00 % of cy"
    # enough tokens together, but a slip in every language
    assert (by["ɬ"]["valid"], by["ɬ"]["why"]) == (0, "under 5 % of every language")
    # a phoneme of a language, but too few tokens to learn it from
    assert (by["r"]["valid"], by["r"]["why"]) == (0, "under 150 tokens")
    assert by["x"]["valid"] == 1 and by["x"]["languages_at_share"] == 1


def test_the_values_of_an_attribute_are_held_to_the_same_count():
    values = {
        ("tone", "˥"): {"cmn": 90, "yue": 20},
        ("tone", "˦"): {"pa": 9},
        ("tone", "none"): {"ru": 1000},
        ("mark", "aspirated"): {"hi": 50},
    }
    assert ps.kept_values(values, "tone", 10) == {
        "valid": {"˥": 110},
        "dropped": {"˦": 9},
    }
    assert ps.kept_values(values, "mark", 100) == {
        "valid": {},
        "dropped": {"aspirated": 50},
    }


def test_the_vocabulary_files_are_written(tmp_path):
    english = tmp_path / "english.json"
    english.write_text(json.dumps({"n": 100, "n̩": 5, "ɔːɹ": 3}))
    counted = [
        {
            "source": "A",
            "lang": "ru",
            "utterances": 1,
            "hours": 1.0,
            "phones": {"n": 50, "nʲ": 20, "ˊa": 30, "x": 1, "a˥": 2},
        }
    ]
    out = tmp_path / "out"
    summary = ps.tables(
        counted, english, {}, out, vocab_min_count=10, vocab_min_share=0.05
    )
    assert summary["vocab_roots"] == 3
    vocab = json.loads((out / "valid_phoneme_vocab.json").read_text())
    # as `PhonemeVocab.from_counts` reads it: {root: tokens}, the most frequent first
    assert list(vocab.items()) == [("n", 175), ("a", 32), ("ɔːɹ", 3)]
    attributes = json.loads((out / "valid_phoneme_attributes.json").read_text())
    assert attributes["stress"]["valid"] == {"ˊ": 30}
    assert attributes["mark"]["valid"] == {"palatalized": 20}
    assert attributes["tone"] == {"valid": {}, "dropped": {"˥": 2}}
    candidates = {r["phoneme"]: r for r in rows(out / "vocab_candidates.csv")}
    assert candidates["x"]["valid"] == "0" and candidates["a"]["valid"] == "1"
    sizes = {r["lang"]: r for r in rows(out / "languages.csv")}
    assert float(sizes["ru"]["not_in_vocab_pct"]) == pytest.approx(100 / 103, abs=1e-3)
    assert float(sizes["en"]["not_in_vocab_pct"]) == 0.0
