import pytest

from voxtream.utils.test import librispeech_long as ll


def test_a_transcript_in_capitals_is_put_in_sentence_case():
    words = "I SAID IT'S MINE. I'LL GO AND I WENT".split()
    assert ll.sentence_case(words) == "I said it's mine. I'll go and I went"


def test_the_last_word_always_ends_a_sentence():
    assert ll.sentence_ends("A B. C D".split()) == [1, 3]
    assert ll.sentence_ends("A B. C D.".split()) == [1, 3]


def test_the_opening_runs_to_the_first_sentence_end_past_the_word_count():
    assert ll.opening_words([10, 69, 100], 200) == 70
    assert ll.opening_words([10, 50], 60) == 60


def test_the_prompt_ends_on_the_first_sentence_end_past_three_seconds():
    # words of 1 s with gaps of 0.2 s; sentences end on words 1 (2.2 s) and 3 (4.6 s)
    bounds = [(1.2 * i, 1.2 * i + 1.0) for i in range(6)]
    last, start, end, mid = ll.prompt_cut(bounds, [1, 3, 5])
    assert (last, mid) == (3, False)
    assert start == 0.0
    # half of the gap to the next word, which is shorter than the padding
    assert end == pytest.approx(bounds[3][1] + 0.1)


def test_a_prompt_that_would_pass_twenty_seconds_is_cut_inside_the_sentence():
    # words of 0.9 s a second, one sentence: the last word to end by 19.75 s is word 18
    bounds = [(float(i), i + 0.9) for i in range(30)]
    last, start, end, mid = ll.prompt_cut(bounds, [29])
    assert (last, mid, start) == (18, True, 0.0)
    assert end == pytest.approx(18.95)  # half of the 0.1 s gap to the next word
