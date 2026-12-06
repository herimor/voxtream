"""The corpora of `hf_corpora.py`: their files, their rows and the clips that are taken."""

import fnmatch
import io
import json
import os
import struct
import wave
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from voxtream.utils.dataset.corpora import hf_corpora as hc
from voxtream.utils.dataset.multilingual.multilingual_corpus import SOURCE_BY_FOLDER
from voxtream.utils.text.languages import LANGUAGES


def wav_bytes(seconds=0.5, rate=16000, channels=1):
    data = io.BytesIO()
    with wave.open(data, "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(b"\x01\x00" * int(seconds * rate) * channels)
    return data.getvalue()


def write_shard(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_every_corpus_is_of_the_data_plan_and_a_source_of_the_stores():
    folders = [corpus.folder for corpus in hc.CORPORA.values()]
    assert len(set(folders)) == len(folders)
    for name, corpus in hc.CORPORA.items():
        assert name == corpus.name and corpus.folder in SOURCE_BY_FOLDER
        assert SOURCE_BY_FOLDER[corpus.folder].speaker == "speaker"
        assert corpus.suffix in hc.MAGIC
        for lang in corpus.langs:
            assert lang in LANGUAGES
            hc.files_re(corpus, lang)
        for column in corpus.rank:
            assert column in [hc.column_name(k) for k in corpus.keep]
        assert corpus.hours is None or corpus.rank
        # a public repository is read without a token, but for the one of loose files
        public = not corpus.gated and not corpus.login
        assert hc.token_of(corpus) is (False if public else None)
    assert [c.name for c in hc.CORPORA.values() if c.login] == ["dialogs-ru"]
    gated = sorted(c.name for c in hc.CORPORA.values() if c.gated)
    assert gated == ["bu-tts", "feruza-speech", "rasa"]


@pytest.mark.parametrize(
    "name, lang, taken, left",
    [
        ("rasa", "gu", "Gujarati/train-00007-of-00048.parquet", "Gujarati/test-00000-of-00006.parquet"),
        ("rasa", "gu", "Gujarati/train-00007-of-00048.parquet", "Punjabi/train-00007-of-00068.parquet"),
        ("waxal", "am", "data/ASR/amh/amh-train-00003.parquet", "data/ASR/amh/amh-unlabeled-00003.parquet"),
        ("waxal", "ti", "data/ASR/tir/tir-train-00000.parquet", "data/TTS/swa/swa-train-00000.parquet"),
        ("amharic-tts-clean", "am", "data/core/train-00000-of-00027.parquet", "data/extra_speakers/train-00000-of-00003.parquet"),
        ("amharic-tts-clean", "am", "data/core/train-00000-of-00027.parquet", "data/core/validation-00000-of-00001.parquet"),
        ("mana-tts", "fa", "dataset/dataset_part_077.parquet", "README.md"),
        ("bu-tts", "cy", "talentau-llais/train-00020-of-00021.parquet", "talentau-llais/test-00000-of-00001.parquet"),
        ("tatar-tts", "tt", "TatarTTS_split.z02", "finetuned_piper_models.zip"),
        ("dialogs-ru", "ru", "train.csv", "test.csv"),
        ("feruza-speech", "uz", "train.tsv", "dev.tsv"),
        ("feruza-speech", "uz", "train.tsv", "train/001/text_latin.txt"),
    ],
)  # fmt: skip
def test_only_the_train_files_of_a_language_are_taken(name, lang, taken, left):
    wanted = hc.files_re(hc.CORPORA[name], lang)
    assert wanted.match(taken) and not wanted.match(left)


def test_a_file_has_a_folder_of_its_own():
    shard = hc.Shard("data/ASR/amh/amh-train-00003.parquet", 5)
    assert shard.stem == "data_ASR_amh_amh-train-00003"
    assert (
        hc.Shard("Gujarati/train-00007-of-00048.parquet", 5).stem
        != hc.Shard("Punjabi/train-00007-of-00048.parquet", 5).stem
    )
    assert hc.PATH_RE.match(f"{shard.stem}/000012")


def test_a_shard_with_audio_files_is_unpacked_as_it_is(tmp_path):
    corpus = hc.CORPORA["rasa"]
    rows = [
        {"filename": "GUJ_M_1", "text": " એક \n બે ", "language": "Gujarati",
         "gender": "Male", "style": "WIKI", "duration": "0.5",
         "audio": {"bytes": wav_bytes(0.5, 48000), "path": "GUJ_M_1.wav"}},
        {"filename": "GUJ_F_2", "text": "ત્રણ", "language": "Gujarati",
         "gender": "Female", "style": "HAPPY", "duration": "0.25",
         "audio": {"bytes": wav_bytes(0.25, 48000, channels=2), "path": "x.wav"}},
        # not the audio the corpus is said to have
        {"filename": "GUJ_F_3", "text": "ચાર", "language": "Gujarati",
         "gender": "Female", "style": "HAPPY", "duration": "1",
         "audio": {"bytes": b"OggS-not-wav", "path": "y.wav"}},
    ]  # fmt: skip
    archive = write_shard(tmp_path / "train-00000-of-00001.parquet", rows)

    out, left = hc.unpack(corpus, "gu", archive, tmp_path / "audio")

    assert left == {"no_audio": 1, "refused": 0}
    assert [row["name"] for row in out] == ["000000", "000001"]
    assert [row["speaker"] for row in out] == ["gu_male", "gu_female"]
    assert out[0]["text"] == "એક બે" and out[0]["style"] == "WIKI"
    assert out[0]["source_rate"] == 48000
    assert out[0]["source_duration"] == pytest.approx(0.5)
    assert out[1]["source_duration"] == pytest.approx(0.25)
    # the bytes of the shard, under the place of the row
    assert (tmp_path / "audio" / "000000.wav").read_bytes() == rows[0]["audio"]["bytes"]
    assert not (tmp_path / "audio" / "000002.wav").exists()
    pa.Table.from_pylist(out, schema=hc.row_schema(corpus))


def test_a_shard_with_samples_is_written_as_wav(tmp_path):
    samples = (0.25 * np.sin(np.arange(4410) / 10)).tolist()
    # Mana-TTS: a column of samples and a column with their rate
    mana = write_shard(
        tmp_path / "dataset_part_001.parquet",
        [
            {"file name": "1-1.wav", "transcript": "یک", "match quality": "HIGH",
             "CER": 0.02, "audio": samples, "samplerate": 44100.0},
            {"file name": "1-2.wav", "transcript": "دو", "match quality": "HIGH",
             "CER": 0.0, "audio": [], "samplerate": 44100.0},
        ],
    )  # fmt: skip
    out, left = hc.unpack(hc.CORPORA["mana-tts"], "fa", mana, tmp_path / "mana")
    assert left["no_audio"] == 1 and len(out) == 1
    assert out[0]["cer"] == "0.02" and out[0]["match_quality"] == "HIGH"
    assert out[0]["source_rate"] == 44100
    assert out[0]["source_duration"] == pytest.approx(0.1)
    audio, rate = sf.read(tmp_path / "mana" / "000000.wav")
    assert rate == 44100 and np.allclose(audio, samples, atol=1e-4)

    # AkylAI: the samples and the rate in one struct
    akylai = write_shard(
        tmp_path / "train-00000-of-00022.parquet",
        [
            {"id": 7, "raw_transcription": "Бир, эки.", "transcription": "бир эки",
             "sentence_type": "affirmative", "speaker_id": "1", "gender": 1,
             "audio": {"array": samples, "path": "7.wav", "sampling_rate": 22050}},
        ],
    )  # fmt: skip
    out, _ = hc.unpack(hc.CORPORA["akylai"], "ky", akylai, tmp_path / "akylai")
    assert out[0]["text"] == "Бир, эки." and out[0]["speaker"] == "kanykey"
    assert out[0]["id"] == "7" and out[0]["source_duration"] == pytest.approx(0.2)
    assert sf.info(tmp_path / "akylai" / "000000.wav").samplerate == 22050


def test_a_shard_without_the_columns_of_its_corpus_stops_the_run(tmp_path):
    archive = write_shard(tmp_path / "train.parquet", [{"clip": b"x", "words": "a"}])
    with pytest.raises(SystemExit, match="no audio among"):
        hc.unpack(hc.CORPORA["coral-tts"], "da", archive, tmp_path / "audio")


def test_the_speaker_of_openslr_is_in_the_name_of_its_file():
    assert hc.openslr_speaker({"audio_path": "afr_8963_6542844630.wav"}, "af") == "8963"
    assert hc.openslr_speaker({"audio_path": None}, "af") == "unknown"
    assert (
        hc.speaker_name(" Dr. Who? ") == "Dr_Who" and hc.speaker_name(None) == "unknown"
    )


def test_only_welsh_is_taken_of_the_welsh_and_english_corpus(tmp_path):
    assert hc.not_welsh({"language": "en", "text": "Mae hi'n braf"}, "cy")
    assert not hc.not_welsh({"language": "cy", "text": "the and of to is it"}, "cy")
    # without a column that says so, by the words
    assert hc.not_welsh({"text": "This is the end of it and that is that."}, "cy")
    assert not hc.not_welsh({"text": "Mae'r tywydd yn braf heddiw yng Nghymru."}, "cy")

    rows = [
        {"sentence": "Mae'r tywydd yn braf heddiw.", "voice": "Bethan", "lang": "cy",
         "audio": {"bytes": wav_bytes(), "path": "a.wav"}},
        {"sentence": "The weather is fine today.", "voice": "Bethan", "lang": "en",
         "audio": {"bytes": wav_bytes(), "path": "b.wav"}},
    ]  # fmt: skip
    archive = write_shard(tmp_path / "train-00000-of-00001.parquet", rows)
    out, left = hc.unpack(hc.CORPORA["bu-tts"], "cy", archive, tmp_path / "audio")
    assert left["refused"] == 1 and [row["speaker"] for row in out] == ["Bethan"]
    assert out[0]["text"] == rows[0]["sentence"] and out[0]["lang"] == "cy"
    assert not (tmp_path / "audio" / "000001.wav").exists()


def unpacked(corpus, out_dir, stem, rows):
    """The state after `fetch`: the rows of a file and an audio file for each."""
    hc.write_rows(corpus, out_dir, stem, rows)
    for row in rows:
        target = out_dir / "audio" / stem / f"{row['name']}{corpus.suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"audio")


def row(name, text="text", seconds=3600.0, **more):
    return {"name": name, "speaker": "s", "source_duration": seconds,
            "source_rate": 44100, "text": text, **more}  # fmt: skip


def test_the_protocol_has_the_clips_with_a_text_and_a_file(tmp_path):
    corpus = hc.CORPORA["coral-tts"]
    shard = hc.Shard("data/train-00000-of-00025.parquet", 5)
    unpacked(corpus, tmp_path, shard.stem, [row("000000"), row("000001", text="")])
    (tmp_path / "audio" / shard.stem / "000000.wav").unlink()
    unpacked(corpus, tmp_path, "data_train-00001-of-00025", [row("000004")])
    shards = [shard, hc.Shard("data/train-00001-of-00025.parquet", 5)]
    with pytest.raises(SystemExit, match="no clip"):
        hc.protocol(corpus, "da", tmp_path, shards[:1], None)

    hc.protocol(corpus, "da", tmp_path, shards, None)

    table = pq.read_table(tmp_path / "protocol.parquet")
    assert table.column("path").to_pylist() == ["data_train-00001-of-00025/000004"]
    assert table.column("lang").to_pylist() == ["da"]
    assert table.column("split").to_pylist() == ["train"]
    assert table.schema.names[-1] == "text"


def test_the_best_hours_of_mana_tts_are_those_with_the_lowest_cer(tmp_path):
    corpus = hc.CORPORA["mana-tts"]
    assert corpus.hours == 50.0 and corpus.rank == ("cer",)
    shard = hc.Shard("dataset/dataset_part_001.parquet", 5)
    rows = [
        row("000000", cer="0.2"),
        row("000001", cer="0.0"),
        row("000002", cer="0.05"),
        row("000003", cer=None),
    ]
    unpacked(corpus, tmp_path, shard.stem, rows)

    hc.protocol(corpus, "fa", tmp_path, [shard], hours=2.0)

    paths = pq.read_table(tmp_path / "protocol.parquet").column("path").to_pylist()
    assert paths == [f"{shard.stem}/000001", f"{shard.stem}/000002"]
    report = json.loads((tmp_path / "select.json").read_text())
    assert report["kept_hours"] == 2.0 and report["limits"] == [0.05]
    assert report["clips_without_a_value"] == 1 and report["by"] == ["cer"]


def test_waxal_leaves_out_the_amharic_that_another_corpus_has(tmp_path):
    corpus = replace(hc.CORPORA["waxal"], exclude=lambda lang: ("id", {"b"}))
    shard = hc.Shard("data/ASR/amh/amh-train-00000.parquet", 5)
    unpacked(
        corpus, tmp_path, shard.stem, [row("000000", id="a"), row("000001", id="b")]
    )
    hc.protocol(corpus, "am", tmp_path, [shard], None)
    table = pq.read_table(tmp_path / "protocol.parquet")
    assert table.column("id").to_pylist() == ["a"]
    # the other languages of WAXAL are in no other corpus
    assert hc.waxal_exclude("om") == ("id", set())
    assert hc.CORPORA["waxal"].exclude is hc.waxal_exclude


class Free:
    """A disk with room on it."""

    free = 1 << 50


def split_zip(tmp_path, inner, sizes):
    """`inner` as the one stored member of a zip that is split into parts."""
    name = b"TatarTTS.zip"
    extra = struct.pack("<HHQQ", 1, 16, len(inner), len(inner))
    header = struct.pack(
        "<IHHHHHIIIHH", 0x04034B50, 45, 0, 0, 0, 0, 0, 0xFFFFFFFF, 0xFFFFFFFF,
        len(name), len(extra),
    )  # fmt: skip
    whole = b"PK\x07\x08" + header + name + extra + inner + b"central directory"
    paths, at = [], 0
    for k, size in enumerate(sizes + [len(whole)]):
        suffix = f".z{k + 1:02d}" if k < len(sizes) else ".zip"
        tmp_path.mkdir(exist_ok=True)
        paths.append(tmp_path / f"TatarTTS_split{suffix}")
        paths[-1].write_bytes(whole[at : at + size])
        at += size
    return paths, len(b"PK\x07\x08" + header + name + extra)


def test_a_zip_inside_a_split_zip_is_read_in_place(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("TatarTTS/male/metadata.csv", "0|Бер.\r\n1|Ике.\r\n")
        archive.writestr("TatarTTS/male/wav/0.wav", wav_bytes(0.5))
        archive.writestr("TatarTTS/male/wav/1.wav", os.urandom(5000))
    paths, start = split_zip(tmp_path, inner.getvalue(), [700, 2500])

    assert hc.stored_member(paths) == (start, len(inner.getvalue()))
    part = hc.Parts(paths, start, len(inner.getvalue()))
    with zipfile.ZipFile(io.BufferedReader(part)) as archive:
        assert archive.read("TatarTTS/male/wav/0.wav") == wav_bytes(0.5)
        assert archive.read("TatarTTS/male/metadata.csv").startswith(b"0|")
        assert archive.testzip() is None
    # a stretch of the parts, across their seams
    whole = b"".join(path.read_bytes() for path in paths)
    part = hc.Parts(paths, 650, 2000)
    part.seek(10)
    assert part.read(100) == whole[660:760] and part.tell() == 110
    part.seek(-5, 2)
    assert part.read() == whole[2645:2650] and part.read(3) == b""

    paths[0].write_bytes(b"PK\x03\x04" + paths[0].read_bytes()[4:])
    with pytest.raises(SystemExit, match="split zip"):
        hc.stored_member(paths)


def test_the_parts_of_one_archive_are_not_two_files_of_one_name(tmp_path, monkeypatch):
    # the parts of TatarTTS differ in the suffix alone: their clips are in the folders
    # of the speakers, not in a folder a file
    corpus = hc.CORPORA["tatar-tts"]
    parts = [
        hc.Shard(f"TatarTTS_split.{suffix}", 10) for suffix in ("z01", "z02", "zip")
    ]
    monkeypatch.setattr(hc, "remote_shards", lambda corpus, lang: ("rev", parts))
    revision, shards = hc.corpus_shards(corpus, "tt", tmp_path / "tt")
    assert revision == "rev" and [s.name for s in shards] == [s.name for s in parts]


def test_tatar_tts_takes_the_two_speakers_and_not_their_test_folders(
    tmp_path, monkeypatch
):
    corpus = hc.CORPORA["tatar-tts"]
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_STORED) as archive:
        for who in ("male", "female"):
            listing = "0|Бер.\r\n7|Ике,  өч.\r\n9|Файлсыз.\r\nx|юк\r\n"
            archive.writestr(f"TatarTTS/{who}/metadata.csv", listing)
            archive.writestr(f"TatarTTS/{who}/wav/0.wav", wav_bytes(0.5, 48000, 2))
            archive.writestr(f"TatarTTS/{who}/wav/7.wav", wav_bytes(0.25, 44100))
            archive.writestr(f"TatarTTS/{who}_test/wavs/1.wav", wav_bytes())
            archive.writestr(f"TatarTTS/{who}_test/transcriptions/1.txt", "Сынау.")
    parts, _ = split_zip(tmp_path / "made", inner.getvalue(), [3000, 90000])
    shards = [hc.Shard(path.name, path.stat().st_size) for path in parts]
    assert all(hc.files_re(corpus, "tt").match(shard.name) for shard in shards)

    def download(corpus, name, revision, raw):
        raw.mkdir(parents=True, exist_ok=True)
        (raw / name).write_bytes((tmp_path / "made" / name).read_bytes())
        return raw / name

    monkeypatch.setattr(hc, "download", download)
    monkeypatch.setattr(hc.shutil, "disk_usage", lambda path: Free())
    out_dir = tmp_path / "out"
    hc.fetch_tatar(corpus, out_dir, "rev", shards, jobs=2)

    assert not (out_dir / "raw").exists()
    rows = pq.read_table(out_dir / "fetch" / "female.parquet").to_pylist()
    assert [(row["name"], row["text"]) for row in rows] == [
        ("000000", "Бер."),
        ("000007", "Ике, өч."),
    ]
    assert rows[0]["speaker"] == "female" and rows[0]["source_rate"] == 48000
    assert rows[1]["source_duration"] == pytest.approx(0.25)
    assert (out_dir / "audio" / "male" / "000007.wav").read_bytes() == wav_bytes(
        0.25, 44100
    )
    hc.protocol(corpus, "tt", out_dir, shards, None)
    table = pq.read_table(out_dir / "protocol.parquet")
    assert table.column("path").to_pylist() == [
        "female/000000",
        "female/000007",
        "male/000000",
        "male/000007",
    ]
    assert set(table.column("speaker").to_pylist()) == {"female", "male"}


class Hub:
    """A repository of loose files: `files` are its paths and what they hold."""

    def __init__(self, files):
        self.files = files
        self.patterns = None

    def api(self, token=None):
        return self

    def list_repo_tree(self, repo, path_in_repo, repo_type, revision, recursive):
        assert recursive
        return [Listed(path) for path in self.files if path.startswith(path_in_repo)]

    def download(self, corpus, name, revision, raw):
        (raw / name).parent.mkdir(parents=True, exist_ok=True)
        (raw / name).write_bytes(self.files[name])
        return raw / name

    def snapshot_download(self, repo, local_dir, allow_patterns, **more):
        self.patterns = allow_patterns
        for path, data in self.files.items():
            if any(fnmatch.fnmatch(path, pattern) for pattern in allow_patterns):
                (Path(local_dir) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(local_dir) / path).write_bytes(data)


class Listed:
    def __init__(self, path):
        self.path = path


def hub(monkeypatch, files):
    import huggingface_hub

    made = Hub(files)
    monkeypatch.setattr(huggingface_hub, "HfApi", made.api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", made.snapshot_download)
    monkeypatch.setattr(hc, "download", made.download)
    return made


FERUZA_TSV = (
    "audio\ttext_latin\ttext_cyrillic\tduration\twords_count\n"
    "train/001/001-01.wav\tTo‘rtinchi  sinfda edim.\tТўртинчи синфда эдим.\t0.5\t3\n"
    'train/001/001-02.wav\t"Yangi ""Markaz"" albomi."\tЯнги албом.\t0.25\t3\n'
    "train/1068/1068-01.wav\tBBS Dunyo.\tББС Дунё.\t0.5\t2\n"
    "train/1068/1068-02.wav\tFayli yo‘q.\tФайли йўқ.\t0.5\t2\n"
    "dev/1069/1069-01.wav\tBoshqa bo‘lim.\tБошқа бўлим.\t0.5\t2\n"
)


def feruza_files():
    return {
        "train.tsv": FERUZA_TSV.encode(),
        "train/001/001-01.wav": wav_bytes(0.5),
        "train/001/001-02.wav": wav_bytes(0.25),
        "train/001/text_latin.txt": b"001-01.wav\tTo'rtinchi sinfda edim.\n",
        "train/1068/1068-01.wav": wav_bytes(0.5),
        "train/1068/1068-03.wav": wav_bytes(0.5),  # not in the table
        "dev/1069/1069-01.wav": wav_bytes(0.5),
    }


def test_feruza_speech_is_the_train_files_with_their_latin_text(tmp_path, monkeypatch):
    corpus = hc.CORPORA["feruza-speech"]
    assert corpus.sidon_below == 24000 and corpus.langs == {"uz": ""}
    made = hub(monkeypatch, feruza_files())
    shards = [hc.Shard("train.tsv", 1)]

    hc.fetch_files(corpus, tmp_path, "rev", shards, jobs=2)

    assert made.patterns == ["train/*.wav"]
    assert not (tmp_path / "raw").exists()
    rows = pq.read_table(tmp_path / "fetch" / "train.parquet").to_pylist()
    assert [(row["name"], row["text"]) for row in rows] == [
        ("001-01", "To‘rtinchi sinfda edim."),
        ("001-02", 'Yangi "Markaz" albomi.'),
        ("1068-01", "BBS Dunyo."),
    ]
    assert {row["speaker"] for row in rows} == {"feruza"}
    assert rows[1]["source_duration"] == pytest.approx(0.25)
    assert rows[0]["source_rate"] == 16000
    audio = tmp_path / "audio" / "train"
    assert sorted(path.name for path in audio.iterdir()) == [
        "001-01.wav",
        "001-02.wav",
        "1068-01.wav",
    ]
    hc.protocol(corpus, "uz", tmp_path, shards, None)
    table = pq.read_table(tmp_path / "protocol.parquet")
    assert table.column("path").to_pylist() == [
        "train/001-01",
        "train/001-02",
        "train/1068-01",
    ]
    assert set(table.column("lang").to_pylist()) == {"uz"}


def test_a_trial_of_loose_files_takes_the_first_folders(tmp_path, monkeypatch):
    made = hub(monkeypatch, feruza_files())

    hc.fetch_files(
        hc.CORPORA["feruza-speech"], tmp_path, "rev", [hc.Shard("train.tsv", 1)], 2, 1
    )

    assert made.patterns == ["train/001/*.wav"]
    rows = pq.read_table(tmp_path / "fetch" / "train.parquet").to_pylist()
    assert [row["name"] for row in rows] == ["001-01", "001-02"]


def test_two_loose_files_of_one_name_stop_the_run(tmp_path, monkeypatch):
    files = feruza_files()
    files["train/1068/001-01.wav"] = wav_bytes()
    files[
        "train.tsv"
    ] += "train/1068/001-01.wav\tIkkinchi.\tИккинчи.\t0.5\t1\n".encode()
    hub(monkeypatch, files)
    with pytest.raises(SystemExit, match="one name"):
        hc.fetch_files(
            hc.CORPORA["feruza-speech"], tmp_path, "rev", [hc.Shard("train.tsv", 1)], 2
        )


def test_the_dialogs_are_the_files_their_table_names(tmp_path, monkeypatch):
    corpus = hc.CORPORA["dialogs-ru"]
    table = (
        "audio_path|text|accent_text|emotion|speaker_id\n"
        'wavs/a_1.wav|Он сказал: "да".|Он сказ+ал: "да".|joy|1\n'
        "wavs/a_2.wav|Нет файла.|Нет ф+айла.|neutral|2\n"
        "wavs/../train.wav|Не тот путь.|Не тот путь.|neutral|2\n"
    )
    hub(monkeypatch, {"train.csv": table.encode(), "wavs/a_1.wav": wav_bytes(0.5)})
    shards = [hc.Shard("train.csv", 1)]

    hc.fetch_files(corpus, tmp_path, "rev", shards, jobs=2)

    rows = pq.read_table(tmp_path / "fetch" / "wavs.parquet").to_pylist()
    assert len(rows) == 1 and rows[0]["name"] == "a_1" and rows[0]["speaker"] == "1"
    assert rows[0]["text"] == 'Он сказал: "да".' and rows[0]["emotion"] == "joy"
    assert rows[0]["accent_text"] == 'Он сказ+ал: "да".'
    assert (tmp_path / "audio" / "wavs" / "a_1.wav").is_file()
    hc.protocol(corpus, "ru", tmp_path, shards, None)
    table = pq.read_table(tmp_path / "protocol.parquet")
    assert table.column("path").to_pylist() == ["wavs/a_1"]


def test_a_table_without_the_columns_of_its_corpus_stops_the_run(tmp_path, monkeypatch):
    hub(monkeypatch, {"train.tsv": b"audio\ttext_cyrillic\n", "train/1/1-1.wav": b""})
    with pytest.raises(SystemExit, match="text_latin"):
        hc.fetch_files(
            hc.CORPORA["feruza-speech"], tmp_path, "rev", [hc.Shard("train.tsv", 1)], 2
        )
