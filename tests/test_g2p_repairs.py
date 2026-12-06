import pytest

from voxtream.utils.text import g2p


@pytest.mark.parametrize(
    "phone, lang, out",
    [
        ("ʔɑ", "da", "ɑˀ"),  # the stød of a vowel is a mark on it
        ("ʔeː", "da", "eːˀ"),
        ("ɑˀ", "da", "ɑˀ"),  # and stays one
        ("ʔ", "da", "ʔ"),  # a glottal stop alone is a phoneme
        ("ʔɑ", "om", "ʔɑ"),  # only in Danish
        ("kh", "ko", "kʰ"),
        ("ph", "ko", "pʰ"),
        ("k", "ko", "k"),
        ("kh", "hi", "kh"),
    ],
)
def test_respell(phone, lang, out):
    assert g2p.respell(phone, lang) == out


def test_clean_phone_spells_the_stod_and_the_korean_aspirates():
    assert g2p.clean_phone("ˈ?ɑ", "da") == "ˈɑˀ"
    assert g2p.clean_phone("ʔʌ", "da") == "ʌˀ"
    assert g2p.clean_phone("kh", "ko") == "kʰ"
    assert g2p.clean_phone("t-", "ko") == "t͈"


def test_an_onglide_is_one_phoneme_with_its_vowel():
    phones = ["ʲ", "ˈe", "n", "r"]
    assert g2p.merge_onglides(phones, "ta") == [(0, 2), (2, 3), (3, 4)]
    assert g2p.merged_onglides(phones, "ta") == ["ˈeʲ", "n", "r"]
    assert g2p.merged_onglides(["ʲ", "eː", "k"], "te") == ["eːʲ", "k"]
    # the stress of the glide, if the vowel has none
    assert g2p.merged_onglides(["ˈʲ", "e"], "ml") == ["ˈeʲ"]
    assert g2p.merged_onglides(["ˌʲ", "ˈe"], "ml") == ["ˈeʲ"]
    # a glide with nothing after it stays, and so does one of another language
    assert g2p.merged_onglides(["a", "ʲ"], "ta") == ["a", "ʲ"]
    assert g2p.merged_onglides(phones, "ga") == phones
    # merged once, nothing is left to merge
    assert g2p.merged_onglides(["ˈeʲ", "n"], "ta") == ["ˈeʲ", "n"]


def test_two_korean_phonemes_printed_as_one_are_taken_apart():
    raw = "m_ˈʌ_n_dʑ_ʌtɕ_i_q_ˈɯ_m n_ˈɛd_ˈɐ nˈi t-ph_ɐ_nkh"
    assert g2p.unglue(raw, "ko", "ko") == (
        "m_ˈʌ_n_dʑ_ʌ_tɕ_i_q_ˈɯ_m n_ˈɛ_d_ˈɐ n_ˈi t-_ph_ɐ_n_kh"
    )
    # the fewest phonemes: "tʃ" is one, not "t" and something else
    assert g2p.unglue("ɐtʃ", "ko", "ko") == "ɐ_tʃ"
    # what is no sequence of Korean phonemes is left as it is
    assert g2p.unglue("xyz_ɐ", "ko", "ko") == "xyz_ɐ"


def test_the_phonemes_of_another_voice_are_not_taken_apart():
    raw = "ɡ_ɯ (en)_ˈaɪ f_ˈəʊ_n_əl(ko) tɕ_ˈo_ɐtɕ"
    assert g2p.unglue(raw, "ko", "ko") == "ɡ_ɯ (en)_ˈaɪ f_ˈəʊ_n_əl(ko) tɕ_ˈo_ɐ_tɕ"
    # and a language without the list is not touched
    assert g2p.unglue("ʌtɕ", "ja", "ja") == "ʌtɕ"
