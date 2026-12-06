import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.multilingual import multilingual_alignment_filter as af
from voxtream.utils.dataset.multilingual.multilingual_corpus import find_parts
from voxtream.utils.dataset.parse_phoneme_alignment import (
    EDGE,
    N_BINS,
    phoneme_contexts,
)
from voxtream.utils.dataset.pipeline.alignment_store import to_legacy

WORDS = [
    ("guten", ["ɡ", "uː", "t", "ə", "n"]),
    ("morgen", ["m", "ɔ", "ɾ", "ɡ", "ə", "n"]),
    ("zusammen", ["ts", "u", "z", "a", "m", "ə", "n"]),
]


def batch_of(utterances):
    table = pa.Table.from_pylist([alignment for _, alignment in utterances])
    return table.to_batches()[0]


def test_body_phonemes_are_those_of_the_english_filter(corpus):
    rows = [
        corpus.utterance("de", WORDS, gaps=[0, 0, 0]),
        corpus.utterance("de", WORDS, gaps=[300, 0, 0]),
        corpus.utterance("de", WORDS[:1]),
        corpus.utterance("de", WORDS * 3, gaps=[0, 0, 40, 0, 4, 0, 0, 500, 0]),
    ]
    geo = af.Geometry(batch_of(rows))
    ids, names = geo.phone_ids()
    for k, (_, alignment) in enumerate(rows):
        expected = list(phoneme_contexts(to_legacy(alignment)["words"]))
        span = slice(geo.phone_offsets[k], geo.phone_offsets[k + 1])
        assert [names[i] for i in ids[span]] == [phone for phone, _, _ in expected]
        assert (~geo.body[span]).tolist() == [ctx == EDGE for _, ctx, _ in expected]
        assert geo.frames[span].tolist() == [frames for _, _, frames in expected]
    assert geo.consistent.all()


def test_words_that_do_not_add_up_are_inconsistent(corpus):
    good = corpus.utterance("de", WORDS)
    bad = corpus.utterance("de", WORDS, word_nph=[5, 6, 9])
    geo = af.Geometry(batch_of([good, bad, good]))
    assert geo.consistent.tolist() == [True, False, True]
    # the utterance after it is read as if nothing had happened
    assert (
        geo.body[geo.utterance == 2].tolist() == geo.body[geo.utterance == 0].tolist()
    )


def test_a_word_far_from_where_the_aligner_put_it(corpus):
    moved = corpus.utterance(
        "de", WORDS, word_start=[200, 900, 860], word_end=[500, 1300, 1280]
    )
    geo = af.Geometry(batch_of([corpus.utterance("de", WORDS), moved]))
    assert geo.word_off.tolist() == [False, False, False, False, True, False]


def histogram(frames, count):
    hist = np.zeros(N_BINS, dtype=np.int64)
    for value in frames:
        hist[value] += count
    return hist


def test_a_rare_phoneme_takes_the_model_of_its_letters_then_of_the_language():
    counts = {
        ("vi", "a"): histogram([2, 3, 4, 5, 6], 2000),
        ("vi", "aː˧˥"): histogram([8, 9, 10], 100),  # too rare
        ("vi", "aː˥"): histogram([8, 9, 10], 2000),
        ("vi", "ˈaː"): histogram([8, 9, 10], 100),
        ("vi", "aː"): histogram([8, 9, 10], 600),
        ("vi", "ʔ"): histogram([3], 5),
    }
    model = af.fit_model(counts)["vi"]
    table = model["phonemes"]
    assert table["a"][0] == pytest.approx(math.log(0.08), abs=0.15)
    # the two rare long vowels share the histogram of "aː" without stress and tone
    assert table["aː˧˥"][:2] == table["ˈaː"][:2]
    assert table["aː˧˥"][0] == pytest.approx(math.log(0.18), abs=0.1)
    assert table["ʔ"][:2] == model["fallback"]
    assert af.backoff("ˈaː˧˥") == "aː" and af.backoff("tʲ") == "tʲ"


def flat_model(lang="de"):
    return {lang: {"fallback": [math.log(0.06), 0.4], "phonemes": {}}}


def test_a_phoneme_that_is_too_long_is_an_outlier(corpus):
    words = WORDS * 3
    plain = corpus.utterance("de", words)
    # the fourth phoneme of the second word lasts 1.2 s
    _, alignment = corpus.utterance("de", words)
    starts, ends = list(alignment["phone_start"]), list(alignment["phone_end"])
    for i in range(8, len(starts)):
        starts[i] += 1140
    for i in range(8, len(ends)):
        ends[i] += 1140
    ends[8] = starts[8] + 1200
    long = corpus.utterance("de", words, phone_start=starts, phone_end=ends)
    geo = af.Geometry(batch_of([plain, long]))
    feats = af.batch_features(
        geo, np.zeros(2, dtype=np.int64), ["de"], np.array([4.0, 5.2]), flat_model()
    )
    assert feats["outlier_utterance"].tolist() == [1]
    assert feats["outlier_index"].tolist() == [8]
    assert feats["stretch"][0] == 0 and feats["stretch"][1] > 0
    assert feats["rate"][0] == pytest.approx(len(alignment["phone"]) / 4.0)
    # every word from the one with the long phoneme on is off the word aligner
    assert feats["aligner_off"].tolist() == [0.0, pytest.approx(8 / 9)]


def test_a_slow_speaker_is_no_outlier(corpus):
    _, alignment = corpus.utterance("de", WORDS * 3)
    slow = corpus.utterance(
        "de",
        WORDS * 3,
        phone_start=[5 * t for t in alignment["phone_start"]],
        phone_end=[5 * t for t in alignment["phone_end"]],
    )
    geo = af.Geometry(batch_of([slow]))
    feats = af.batch_features(
        geo, np.zeros(1, dtype=np.int64), ["de"], np.array([20.0]), flat_model()
    )
    assert len(feats["outlier_index"]) == 0 and feats["stretch"][0] == 0


def test_short_utterances_have_no_stretch(corpus):
    geo = af.Geometry(batch_of([corpus.utterance("de", WORDS[:1])]))
    feats = af.batch_features(
        geo, np.zeros(1, dtype=np.int64), ["de"], np.array([0.7]), flat_model()
    )
    assert np.isnan(feats["stretch"][0]) and np.isnan(feats["squash"][0])
    assert feats["rate"][0] > 0


def test_tail_probability_and_score():
    x = np.array([0.0, 0.1, 0.2, np.nan])
    assert af.tail_probability(x, True).tolist() == [
        1.0,
        pytest.approx(2 / 3),
        pytest.approx(1 / 3),
        1.0,
    ]
    assert af.tail_probability(x, False).tolist() == [
        pytest.approx(1 / 3),
        pytest.approx(2 / 3),
        1.0,
        1.0,
    ]
    feats = {
        "stretch": np.array([0.0, 0.5, 0.0]),
        "squash": np.array([0.0, 0.5, 0.1]),
        "rate": np.array([12.0, 3.0, 11.0]),
        "aligner_off": np.array([0.0, 1.0, 0.0]),
    }
    assert int(np.argmax(af.fisher_score(feats))) == 1


def build(corpus, work):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(300):
        gaps = [int(rng.integers(0, 3)) * 100 for _ in range(9)]
        rows.append(corpus.utterance("de", WORDS * 3, speaker=f"s{i % 3}", gaps=gaps))
    rows.append(corpus.utterance("de", WORDS * 3, unread=1, n_words_text=10))
    rows.append(corpus.utterance("de", WORDS * 3, n_words_text=12))
    # the audio is three times as long as its phonemes: speech without a transcript
    _, alignment = corpus.utterance("de", WORDS * 3)
    rows.append(
        corpus.utterance(
            "de",
            WORDS * 3,
            duration=30.0,
            word_start=[t + 4000 for t in alignment["word_start"]],
            word_end=[t + 4000 for t in alignment["word_end"]],
        )
    )
    corpus.write("cml-tts/de", rows)
    corpus.write("fleurs-r", [corpus.utterance("lb", WORDS) for _ in range(5)])
    parts = find_parts(corpus.root)
    for part in parts:
        n = pq.ParquetFile(part.file("metadata.parquet")).metadata.num_rows
        keep = [True] * n
        if part.key == "cml-tts/de":
            keep[0] = False  # the transcript filter left it out
        path = part.work(work, "transcript_filter.parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"keep": keep}), path)
    return parts


def test_durations_score_and_apply(corpus, tmp_path):
    work = tmp_path / "work"
    parts = build(corpus, work)
    model = af.run_durations(parts, work, jobs=1)
    assert set(model) == {"de", "lb"}
    assert sum(entry[2] for entry in model["de"]["phonemes"].values()) > 10_000

    af.run_score(parts, work, jobs=1, z_outlier=af.Z_OUTLIER, force=False)
    de = next(part for part in parts if part.key == "cml-tts/de")
    plain = af.run_apply(parts, work, drop=0.02, min_hours=0.01)
    before = pq.read_table(de.work(work, "filter.parquet")).to_pydict()

    # an utterance that overlaps with the evaluation data goes, and nothing else moves
    taken = before["keep"].index(True)
    overlap = [index != taken for index in range(len(before["keep"]))]
    pq.write_table(pa.table({"keep": overlap}), de.work(work, "eval_overlap.parquet"))
    summary = af.run_apply(parts, work, drop=0.02, min_hours=0.01)
    verdict = pq.read_table(de.work(work, "filter.parquet")).to_pydict()
    assert verdict["reason"][taken] == "evaluation"
    assert [r for i, r in enumerate(verdict["reason"]) if i != taken] == [
        r for i, r in enumerate(before["reason"]) if i != taken
    ]
    assert plain[0]["hours_evaluation"] == 0 and len(plain) == len(summary)
    assert verdict["reason"][0] == "transcript"
    assert verdict["reason"][300] == "failed_alignment"
    assert verdict["reason"][301] == "failed_alignment"
    assert verdict["reason"][302] == "alignment"
    dropped = [reason for reason in verdict["reason"] if reason == "alignment"]
    assert len(dropped) == math.ceil(0.02 * 300) or len(dropped) == 6
    # and the utterance of the evaluation overlap
    assert verdict["keep"].count(True) == 303 - 3 - len(dropped) - 1
    assert np.isnan(verdict["score"][0]) and verdict["score"][5] >= 0

    # five utterances do not leave a hundredth of an hour after the filters
    lb = next(part for part in parts if part.key == "fleurs-r")
    left_out = pq.read_table(lb.work(work, "filter.parquet")).to_pydict()
    assert not any(left_out["keep"])
    assert "language" in left_out["reason"]
    assert set(left_out["reason"]) <= {"language", "alignment"}
    line = next(row for row in summary if row["lang"] == "de")
    assert line["utterances"] == 303 and line["kept_pct"] < 100
    assert (work / "filter.csv").exists()


def test_a_language_is_judged_by_the_hours_the_filters_leave(corpus, tmp_path):
    work = tmp_path / "work"
    parts = build(corpus, work)
    af.run_durations(parts, work, jobs=1)
    af.run_score(parts, work, jobs=1, z_outlier=af.Z_OUTLIER, force=False)
    summary = af.run_apply(parts, work, drop=0.02, min_hours=0.0)
    line = next(row for row in summary if row["lang"] == "de")
    assert line["hours_kept"] < line["hours"]

    # enough hours before the filters, too few after them
    limit = 0.5 * (line["hours"] + line["hours_kept"])
    summary = af.run_apply(parts, work, drop=0.02, min_hours=limit)
    line = next(row for row in summary if row["lang"] == "de")
    assert line["hours_kept"] == 0 and line["hours_language"] > 0
    de = next(part for part in parts if part.key == "cml-tts/de")
    verdict = pq.read_table(de.work(work, "filter.parquet")).to_pydict()
    assert not any(verdict["keep"])
    # what a filter left out keeps its reason
    assert verdict["reason"][0] == "transcript"
    assert verdict["reason"][300] == "failed_alignment"
    assert verdict["reason"][5] == "language"
