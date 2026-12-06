import io
import tarfile
import wave

import numpy as np

from voxtream.utils.dataset.corpora import saspeech as sa


def wav_bytes(seconds, rate=44100):
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\0\0" * int(seconds * rate))
    return data.getvalue()


def write_archive(path, members):
    with tarfile.open(path, "w:gz") as tar:
        for name, content in members:
            if isinstance(content, str):
                content = content.encode("utf8")
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))


GOLD_TABLE = (
    "file_id|transcript|source_file_audio\n"
    "gold_000_line_000|שָׁלוֹם, צְלִיל אַבְרָהָם.|4000_2_shaul.mp3\n"
    'gold_000_line_001|הוּא אָמַר "לֹא" וְהָלַךְ.|4000_2_shaul.mp3\n'
    "gold_000_line_002|אֵין הַקְלָטָה|4000_2_shaul.mp3\n"
)
AUTO_TABLE = (
    "utterance_id|file_id|transcript|start_time|end_time|source_file_audio|source_session\n"
    "automatic_0001_line_001|automatic_0001|שְׁתַּיִים.|4.8|9.6|4000_1_0001.wav|4000_1.wav\n"
    "automatic_0001_line_000|automatic_0001|אַחַת,|0.0|4.8|4000_1_0001.wav|4000_1.wav\n"
    "automatic_0002_line_000|automatic_0002|יוֹפִי|0.0|1.0|4000_1_0002.wav|4000_1.wav\n"
)


def archives(out_dir):
    raw = out_dir / "raw"
    raw.mkdir(parents=True)
    write_archive(
        raw / sa.ARCHIVES["gold"],
        [
            ("saspeech_gold_standard/metadata_full.csv", GOLD_TABLE),
            ("saspeech_gold_standard/metadata.csv", "ignored"),
            ("saspeech_gold_standard/README.md", "readme"),
            ("saspeech_gold_standard/wavs/gold_000_line_000.wav", wav_bytes(1.0)),
            ("saspeech_gold_standard/wavs/gold_000_line_001.wav", wav_bytes(2.0)),
            ("saspeech_gold_standard/wavs/../../escape.wav", wav_bytes(1.0)),
            ("saspeech_gold_standard/wavs/sub/dir.wav", wav_bytes(1.0)),
        ],
    )
    write_archive(
        raw / sa.ARCHIVES["auto"],
        [
            ("saspeech_automatic_data/metadata.csv", AUTO_TABLE),
            ("saspeech_automatic_data/wavs/automatic_0001.wav", wav_bytes(3.0)),
            ("saspeech_automatic_data/wavs/automatic_0002.wav", wav_bytes(1.0)),
            ("saspeech_automatic_data/wavs/automatic_0003.wav", wav_bytes(1.0)),
        ],
    )


def test_unpack_takes_the_recordings_and_the_tables_and_nothing_else(tmp_path):
    archives(tmp_path)
    sa.unpack(tmp_path)
    gold, auto = tmp_path / "raw" / "gold", tmp_path / "raw" / "auto"
    assert sorted(p.name for p in (gold / "wavs").iterdir()) == [
        "gold_000_line_000.wav",
        "gold_000_line_001.wav",
    ]
    assert sorted(p.name for p in gold.iterdir()) == [
        "metadata.csv",
        "metadata_full.csv",
        "unpacked",
        "wavs",
    ]
    assert len(list((auto / "wavs").iterdir())) == 3
    assert not (tmp_path / "raw" / "escape.wav").exists()
    # the archives are deleted, and the step is not done twice
    assert not (tmp_path / "raw" / sa.ARCHIVES["gold"]).exists()
    sa.unpack(tmp_path)


def test_recordings_are_those_with_a_file_and_a_transcript(tmp_path):
    archives(tmp_path)
    sa.unpack(tmp_path)
    gold = sa.recordings(tmp_path / "raw" / "gold", "gold")
    assert [r["id"] for r in gold] == ["gold_000_line_000", "gold_000_line_001"]
    # a quotation mark is a character of the text, not of the table
    assert gold[1]["text"] == 'הוּא אָמַר "לֹא" וְהָלַךְ.'
    assert gold[0]["session"] == "4000_2_shaul.mp3"
    auto = sa.recordings(tmp_path / "raw" / "auto", "auto")
    assert [r["id"] for r in auto] == ["automatic_0001", "automatic_0002"]
    # the utterances of a recording in the order of their times
    assert auto[0]["text"] == "אַחַת, שְׁתַּיִים." and auto[0]["session"] == "4000_1.wav"


def test_the_marks_are_taken_off_the_text():
    assert sa.unmarked("שָׁלוֹם,  צְלִיל\nאַבְרָהָם.") == "שלום, צליל אברהם."
    assert sa.unmarked("וְדַוְוקָא 250") == "ודווקא 250"


def tone(seconds, rate=16000):
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_a_pause_is_silence_between_two_words():
    rate = 16000
    # word, 0.3 s of silence, word, 0.3 s of sound that is no word, word
    audio = np.concatenate(
        [
            tone(1.0),
            np.zeros(int(0.3 * rate), np.float32),
            tone(1.0),
            tone(0.3),
            tone(1.0),
        ]
    )
    spans = [(0.05, 0.95, 0.9), (1.35, 2.25, 0.9), (2.65, 3.55, 0.9)]
    first, second = sa.pauses(audio, rate, spans)
    # the cut is in the silence, away from both words
    assert first is not None and 1.05 <= first <= 1.25
    # a gap of the aligner that is not silent is no pause
    assert second is None
    # two words with no room for a pause between them
    assert sa.pauses(audio, rate, [(0.0, 1.0, 0.9), (1.05, 2.0, 0.9)]) == [None]


def test_clips_end_at_pauses_within_the_length():
    words = "a b. c d e. f g h".split()
    #        cut after:  a     b.    c     d     e.    f     g
    at = [None, 6.0, 9.0, None, 15.0, 19.0, None]
    chunks, lost = sa.cuts(at, words, duration=24.0, clip=10.0, longest=14.0)
    # the end of a sentence in the second half of the stretch wins over a later pause
    assert chunks == [(0, 1, 0.0, 6.0), (2, 4, 6.0, 15.0), (5, 7, 15.0, 24.0)]
    assert lost == 0.0
    # without a sentence end the last pause within the length is taken
    plain = "a b c d e f g h".split()
    assert sa.cuts(at, plain, 24.0, clip=10.0, longest=14.0)[0][0] == (0, 2, 0.0, 9.0)
    # a recording that fits is one clip
    assert sa.cuts(at, words, duration=9.5, clip=10.0)[0] == [(0, 7, 0.0, 9.5)]


def test_a_stretch_without_a_pause_is_taken_if_short_and_left_out_if_long():
    words = "a b c d e".split()
    # no pause before 12 s: the next one is taken, 12 s is within the longest
    chunks, lost = sa.cuts(
        [None, None, 12.0, None], words, 20.0, clip=10.0, longest=14.0
    )
    assert chunks == [(0, 2, 0.0, 12.0), (3, 4, 12.0, 20.0)] and lost == 0.0
    # no pause before 18 s: that stretch is left out, the rest is kept
    chunks, lost = sa.cuts(
        [None, None, 18.0, None], words, 24.0, clip=10.0, longest=14.0
    )
    assert chunks == [(3, 4, 18.0, 24.0)] and lost == 18.0
    # no pause at all
    chunks, lost = sa.cuts([None] * 4, words, 40.0, clip=10.0, longest=14.0)
    assert chunks == [] and lost == 40.0


def test_a_part_of_the_corpus_is_the_gold_and_then_auto_at_random():
    rows = [
        {"path": f"gold/g{k}", "subset": "gold", "source_duration": 36.0}
        for k in range(5)
    ] + [
        {"path": f"auto/a{k}", "subset": "auto", "source_duration": 36.0}
        for k in range(50)
    ]
    everything = {row["path"] for row in rows}
    assert sa.sample(rows, hours=0, seed=0) == everything
    part = sa.sample(rows, hours=0.2, seed=0)
    assert len(part) == 20 and {f"gold/g{k}" for k in range(5)} <= part
    assert sa.sample(rows, 0.2, seed=0) == part and sa.sample(rows, 0.2, seed=1) != part
    assert sa.sample(rows, hours=0.03, seed=0) == {"gold/g0", "gold/g1", "gold/g2"}
