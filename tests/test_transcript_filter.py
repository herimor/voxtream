import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.multilingual import transcript_filter as tf
from voxtream.utils.dataset.multilingual.multilingual_corpus import find_parts

WORDS = [
    ("guten", ["ɡ", "uː", "t", "ə", "n"]),
    ("morgen", ["m", "ɔ", "ɾ", "ɡ", "ə", "n"]),
]


def test_letters_marks_and_digits_are_the_characters():
    letters, total = tf.letter_counts("Ärger, 12 Uhr!")
    assert total == len("ärger12uhr")
    assert letters == {"ä": 1, "r": 3, "g": 1, "e": 1, "u": 1, "h": 1}


def test_full_width_letters_are_folded():
    assert tf.letter_counts("ＡＢ")[0] == {"a": 1, "b": 1}


@pytest.mark.parametrize(
    "ch, expected",
    [
        ("a", "Latin"),
        ("ж", "Cyrillic"),
        ("中", "Han"),
        ("あ", "Hiragana"),
        ("ー", "Katakana"),
        ("한", "Hangul"),
        ("क", "Devanagari"),
        ("́", ""),
    ],
)
def test_script_of_a_letter(ch, expected):
    assert tf.script(ch) == expected


def lognormal(n, median, sigma, seed=0):
    return median * np.exp(sigma * np.random.default_rng(seed).normal(size=n))


def test_limits_are_three_and_a_half_widths_from_the_median():
    lo, hi = tf.tail_limits(lognormal(200_000, 10.0, 0.2))
    assert lo == pytest.approx(10 * np.exp(-0.7), rel=0.03)
    assert hi == pytest.approx(10 * np.exp(0.7), rel=0.03)


def test_a_clean_histogram_loses_almost_nothing_and_a_tail_is_cut():
    clean = lognormal(200_000, 10.0, 0.2)
    lo, hi = tf.tail_limits(clean)
    assert ((clean < lo) | (clean > hi)).mean() < 0.002
    # 3 % of the utterances have a text far too long for their audio
    dirty = np.concatenate([clean, lognormal(6_000, 60.0, 0.5, seed=1)])
    lo2, hi2 = tf.tail_limits(dirty)
    assert hi2 == pytest.approx(hi, rel=0.1)
    assert (dirty > hi2).mean() == pytest.approx(0.03, abs=0.005)


def test_each_side_has_its_own_width():
    rng = np.random.default_rng(0)
    z = rng.normal(size=200_000)
    values = 10 * np.exp(np.where(z < 0, 0.4 * z, 0.1 * z))
    lo, hi = tf.tail_limits(values)
    assert lo == pytest.approx(10 * np.exp(-1.4), rel=0.05)
    assert hi == pytest.approx(10 * np.exp(0.35), rel=0.05)


def test_the_limit_is_the_valley_before_a_second_hump():
    # English sentences in a Mandarin dataset: 8 % at three times the rate
    values = np.concatenate(
        [lognormal(500_000, 4.5, 0.17), lognormal(40_000, 11.5, 0.15, seed=1)]
    )
    lo, hi = tf.tail_limits(values)
    assert 6.5 < hi < 9.0
    assert (values > hi).mean() == pytest.approx(0.08, abs=0.01)


def test_no_valley_in_the_noise_of_a_small_language():
    values = lognormal(400, 10.0, 0.2)
    lo, hi = tf.tail_limits(values)
    assert hi == pytest.approx(10 * np.exp(0.7), rel=0.15)


def test_counts_get_whole_limits():
    rng = np.random.default_rng(0)
    values = np.round(lognormal(50_000, 9.0, 0.25)).astype(int)
    lo, hi = tf.tail_limits(values, whole=True)
    assert lo == int(lo) and hi == int(hi)
    assert 3 <= lo <= 5 and 19 <= hi <= 24
    assert rng is not None


def test_too_few_utterances_have_no_limits():
    assert tf.tail_limits(lognormal(50, 10.0, 0.2)) is None


def test_alphabet_is_the_letters_enough_utterances_have():
    counts = {"a": 900, "ä": 40, "ø": 1, "ж": 300, "中": 2}
    scripts, alphabet = tf.language_letters("de", 10_000, counts, letter_share=5e-4)
    assert scripts == ["Latin"]
    assert alphabet == "aä"


def test_a_language_without_an_entry_takes_the_scripts_it_is_written_in():
    counts = {"a": 9_000, "ж": 300}
    scripts, alphabet = tf.language_letters("xx", 10_000, counts)
    assert scripts == ["Latin"] and alphabet == "a"


def test_foreign_letters():
    assert (
        tf.foreign_letters("Grüße aus Москва", ["Latin"], set("grüßeaus")) == "москва"
    )
    assert tf.foreign_letters("smørrebrød", ["Latin"], set("smrebd")) == "ø"
    # every character of an open writing system is taken; digits are never tested
    assert tf.foreign_letters("我在2024年买了iPhone", ["Han"], set()) == "iphone"
    assert (
        tf.foreign_letters("東京タワーへ行く", ["Han", "Hiragana", "Katakana"], "")
        == ""
    )


def build(corpus, n=400):
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        gaps = [int(rng.integers(0, 120)), 0]
        rows.append(corpus.utterance("de", WORDS, speaker=f"s{i % 4}", gaps=gaps))
    # a transcript with far more audio than text, one in Cyrillic, one with a rare letter
    rows.append(corpus.utterance("de", WORDS, duration=40.0))
    rows.append(corpus.utterance("de", WORDS, text="guten morgen Москва."))
    rows.append(corpus.utterance("de", WORDS, text="guten mørgen."))
    return corpus.write("cml-tts/de", rows)


def test_stats_thresholds_and_apply(corpus, tmp_path):
    build(corpus)
    work = tmp_path / "work"
    parts = find_parts(corpus.root)
    assert [part.key for part in parts] == ["cml-tts/de"]

    tf.run_stats(parts, work, jobs=1, force=False)
    stats = pq.read_table(parts[0].work(work, "transcript.parquet")).to_pydict()
    assert stats["chars"][0] == len("gutenmorgen")
    assert stats["words"][0] == 2 and stats["unique"][0] == 2
    assert stats["max_word"][0] == 6

    payload = tf.run_thresholds(parts, work, jobs=1, letter_share=0.01, plots=True)
    entry = payload["languages"]["de"]
    assert entry["scripts"] == ["Latin"]
    assert "ø" not in entry["alphabet"] and "м" not in entry["alphabet"]
    assert (work / "histograms" / "de.png").stat().st_size > 10_000

    table = tf.run_apply(parts, work, jobs=1)
    verdict = pq.read_table(
        parts[0].work(work, "transcript_filter.parquet")
    ).to_pydict()
    assert verdict["keep"][:400] == [True] * 400
    assert verdict["keep"][400:] == [False, False, False]
    assert not verdict["rate_ok"][400] and verdict["script_ok"][400]
    assert verdict["foreign_letters"][401] == "москва"
    assert verdict["foreign_letters"][402] == "ø"
    total = next(row for row in table if row["source"] == "all")
    assert total["utterances"] == 403
    assert total["script_pct"] == pytest.approx(100 * 2 / 403, abs=0.01)


def test_fixed_limits_are_kept(corpus, tmp_path):
    build(corpus)
    work = tmp_path / "work"
    parts = find_parts(corpus.root)
    tf.run_stats(parts, work, jobs=1, force=False)
    tf.run_thresholds(parts, work, jobs=1, plots=False)
    path = tf.thresholds_path(work)
    payload = json.loads(path.read_text())
    payload["languages"]["de"].update({"fixed": True, "rate": [1.0, 2.0]})
    path.write_text(json.dumps(payload))
    again = tf.run_thresholds(parts, work, jobs=1, plots=False)
    assert again["languages"]["de"]["rate"] == [1.0, 2.0]
    assert again["languages"]["de"]["fixed"] is True
