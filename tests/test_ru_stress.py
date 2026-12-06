import argparse
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.pipeline import ru_stress as rs
from voxtream.utils.text.ru import stress as ra


def test_every_word_gets_its_form_from_the_stressed_text():
    words = ["Все", "это", "время", "он", "шел", "домой"]
    stressed = "Вс+ё это вр+емя он ш+ёл дом+ой."
    forms, missing = ra.stressed_words(stressed, words)
    assert forms == ["Вс+ё", "это", "вр+емя", "он", "ш+ёл", "дом+ой"]
    assert missing == 0
    # the forms are the words: only marks and the two dots of a `ё` are added
    assert [ra.fold(form.replace("+", "")) for form in forms] == [
        ra.fold(word) for word in words
    ]


def test_a_mark_before_the_first_letter_belongs_to_the_word():
    forms, missing = ra.stressed_words(
        "+Или н+ам, +это он.", ["Или", "нам", "это", "он"]
    )
    assert forms == ["+Или", "н+ам", "+это", "он"] and missing == 0


def test_words_are_whole_words_in_the_order_of_the_text():
    # "и" is not the "и" inside "или", and the second "он" is not the first
    forms, missing = ra.stressed_words(
        "+Или он и он+а, он.", ["Или", "он", "и", "она", "он"]
    )
    assert forms == ["+Или", "он", "и", "он+а", "он"] and missing == 0
    forms, _ = ra.stressed_words("когд+а-ниб+удь, кт+о-то", ["когда-нибудь", "кто-то"])
    assert forms == ["когд+а-ниб+удь", "кт+о-то"]


def test_a_word_the_text_lost_keeps_its_spelling_and_the_rest_go_on():
    # RUAccent drops the characters it does not know: "naïve" comes back as "nave"
    forms, missing = ra.stressed_words(
        "+это nave слов+о", ["это", "naïve", "слово", ""]
    )
    assert forms == ["+это", "naïve", "слов+о", ""] and missing == 2


def test_a_plus_of_the_text_is_not_a_stress():
    # RUAccent drops the sign; the word is found without it and the sign is not kept
    forms, missing = ra.stressed_words(
        "у нас д+и, од+ин и d", ["у", "нас", "ди", "+", "один+", "и", "d+"]
    )
    assert forms == ["у", "нас", "д+и", "", "од+ин", "и", "d"] and missing == 1


def test_fold_keeps_the_length_of_a_text():
    text = "Ёлка İstanbul ЕЩЁ"
    assert ra.fold(text) == "елка İstanbul еще" and len(ra.fold(text)) == len(text)


class Accent:
    """RUAccent's `process_all` for a test: a mark in every word, long texts refused."""

    def __init__(self, longest):
        self.longest = longest

    def process_all(self, text):
        if len(text.split()) > self.longest:
            raise ValueError("too long")
        return " ".join("+" + word for word in text.split())


def test_a_text_that_fails_is_read_in_pieces():
    words = [f"а{k}" for k in range(100)]
    stressed, forms, counts = ra.stress(Accent(ra.PIECE), " ".join(words), words)
    assert forms == ["+" + word for word in words]
    assert counts == {"missing": 0, "retried": 1, "failed": 0}
    # a piece that fails too is left as it is, and counted
    _, forms, counts = ra.stress(Accent(0), " ".join(words), words)
    assert forms == words and counts["failed"] == 100


class Chooser:
    """The part of RUAccent that `repair` changes: its tables and its homograph step."""

    def __init__(self):
        self.omographs = {"после": ["п+осле", "посл+е"], "такая": ["т+акая", "так+ая"]}
        self.accents = {"после": "посл+е", "такая": "т+акая"}
        self.seen = []

    def _process_omographs(self, words):
        self.seen.append(list(words))
        return words


def test_a_capital_does_not_hide_a_word_from_the_homograph_model():
    accent = ra.repair(Chooser())
    accent._process_omographs(["После", "обеда", "Иван", "после"])
    # the word with two readings is handed over in lower case, the others as they are
    assert accent.seen == [["после", "обеда", "Иван", "после"]]


def test_a_word_with_one_real_reading_is_taken_from_the_model():
    accent = ra.repair(Chooser())
    assert "такая" not in accent.omographs and accent.accents["такая"] == "так+ая"
    assert "после" in accent.omographs
    accent._process_omographs(["Такая"])
    assert accent.seen == [["Такая"]]


def test_only_the_utterances_of_the_language_are_read(tmp_path):
    pq.write_table(
        pa.table({"path": ["a", "b", "c"], "lang": ["ru", "uk", "ru"]}),
        tmp_path / "metadata.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "path": ["c", "b", "a"],
                "text_norm": ["Он шел.", "Він ішов.", "Все."],
                "word": [["Он", "шел"], ["Він", "ішов"], ["Все"]],
            }
        ),
        tmp_path / "alignment.parquet",
    )
    assert rs.russian_rows(tmp_path) == [
        ("c", "Он шел.", ["Он", "шел"]),
        ("a", "Все.", ["Все"]),
    ]


def test_a_trial_needs_an_output_of_its_own(tmp_path):
    with pytest.raises(SystemExit):
        rs.main([str(tmp_path), "--limit", "10"])


def no_ruaccent(rows, *args, **kwargs):
    raise ImportError("ruaccent is not installed")


def marked_dataset(folder):
    """A pipeline output whose metadata has the text with the stress marks."""
    meta = pa.table(
        {
            "path": ["a", "b", "c", "d"],
            "lang": ["ru", "ru", "en", "ru"],
            "text_stress": [
                "Прив+ет, м+ир! 2+2 в з+амке.",
                "+Это вс+ё.",
                "Hello.",
                "В 12 л+ет.",
            ],
        }
    )
    pq.write_table(meta, folder / "metadata.parquet")
    alignment = pa.table(
        {
            "path": ["a", "b", "c", "d"],
            "text_norm": [
                "привет мир 2+2 в замке",
                "это все",
                "hello",
                "В двенадцать лет.",
            ],
            "word": [
                ["привет", "мир", "2+2", "в", "замке"],
                ["это", "все"],
                ["hello"],
                ["В", "двенадцать", "лет"],
            ],
        }
    )
    pq.write_table(alignment, folder / "alignment.parquet")


def ruaccent_reads(seen):
    """`rs.accent_forms` for a test: a mark before the first vowel of every word."""

    def read(rows, *args, **kwargs):
        seen.extend(rows)
        fresh = {}
        for path, text, words in rows:
            forms = []
            for word in words:
                at = next((k for k, ch in enumerate(word) if ch in ra.VOWEL_LETTERS), 0)
                forms.append(word[:at] + "+" + word[at:])
            fresh[path] = (text, forms)
        return fresh, {"missing": 0, "retried": 0, "failed": 0}

    return read


def test_the_stresses_a_dataset_marked_are_taken_in_place_of_ruaccent(
    tmp_path, monkeypatch
):
    marked_dataset(tmp_path)
    seen = []
    monkeypatch.setattr(rs, "accent_forms", ruaccent_reads(seen))

    rs.main([str(tmp_path), "--column", "text_stress"])

    table = pq.read_table(tmp_path / "stress.parquet")
    assert table.schema == rs.SCHEMA
    assert table.column("path").to_pylist() == ["a", "b", "d"]
    assert table.column("word_stressed").to_pylist() == [
        # a word without a mark has none; a "+" that is no stress is not one, and the
        # text does not have the word it stood in
        ["Прив+ет", "м+ир", "", "в", "з+амке"],
        ["+Это", "вс+ё"],
        # a number the text has in digits: RUAccent reads it, and that word alone
        ["В", "дв+енадцать", "л+ет"],
    ]
    # RUAccent was given the normalized text of the one utterance with such a word
    assert seen == [("d", "В двенадцать лет.", ["В", "двенадцать", "лет"])]
    record = json.loads((tmp_path / "stress.json").read_text())
    assert record["tool"] == "dataset" and record["column"] == "text_stress"
    assert record["utterances"] == 3 and record["words"] == 10
    assert record["words_with_a_stress"] == 7 and record["words_with_yo"] == 1
    assert record["absent_words"]["tool"] == "ruaccent"
    assert record["absent_words"]["utterances"] == 1
    assert record["absent_words"]["words"] == 1
    assert not (tmp_path / "stress.column.parquet").exists()
    # a second run leaves what is there; a column that is not there stops it
    rs.main([str(tmp_path), "--column", "text_stress"])
    with pytest.raises(SystemExit, match="no column"):
        rs.main([str(tmp_path), "--column", "accents", "--force"])


def test_without_ruaccent_a_spelled_number_keeps_the_stress_of_espeak(
    tmp_path, monkeypatch
):
    marked_dataset(tmp_path)
    monkeypatch.setattr(rs, "accent_forms", no_ruaccent)
    rs.main([str(tmp_path), "--column", "text_stress"])
    forms = pq.read_table(tmp_path / "stress.parquet").column("word_stressed")
    assert forms.to_pylist()[2] == ["В", "", "л+ет"]
    record = json.loads((tmp_path / "stress.json").read_text())
    assert record["absent_words"] == {"utterances": 1, "words": 1, "tool": "espeak"}
    assert record["words_with_a_stress"] == 6

    # the same folder later, with RUAccent: those words are read, once
    seen = []
    monkeypatch.setattr(rs, "accent_forms", ruaccent_reads(seen))
    args = argparse.Namespace(lang="ru", model="turbo3", models=None, workers=2)
    counts = rs.read_absent(tmp_path, args)
    assert counts["words"] == 1 and counts["tool"] == "ruaccent"
    table = pq.read_table(tmp_path / "stress.parquet")
    assert table.schema == rs.SCHEMA
    assert table.column("word_stressed").to_pylist() == [
        ["Прив+ет", "м+ир", "", "в", "з+амке"],
        ["+Это", "вс+ё"],
        ["В", "дв+енадцать", "л+ет"],
    ]
    record = json.loads((tmp_path / "stress.json").read_text())
    assert record["tool"] == "dataset" and record["words_with_a_stress"] == 7
    assert record["absent_words"]["tool"] == "ruaccent"
    assert rs.read_absent(tmp_path, args) == {"utterances": 0, "words": 0}
    assert len(seen) == 1


def test_a_word_is_absent_when_it_has_no_form_and_a_vowel_to_stress():
    words = ["В", "двенадцать", "2+2", "лет", "кг"]
    assert rs.absent(["В", "", "", "л+ет", ""], words) == [1]
    assert rs.absent(["", "", "", "", ""], words) == [1, 3]
    # forms that are not those of the words say nothing
    assert rs.absent(["В"], words) == []


# ---------------------------------------------------------------------------
# RUAccent's files: from the Hugging Face cache, never into its package folder
# ---------------------------------------------------------------------------


def hub_cache(tmp_path, folders):
    """A snapshot as the Hugging Face cache keeps one: its files are links to blobs."""
    snapshot, blobs = tmp_path / "snapshot", tmp_path / "blobs"
    blobs.mkdir(parents=True)
    for i, folder in enumerate(folders):
        (snapshot / folder).mkdir(parents=True)
        blob = blobs / str(i)
        blob.write_text(folder)
        (snapshot / folder / "file.py").symlink_to(blob)
    return snapshot


def fake_snapshot_download(monkeypatch, snapshot, cached=True):
    from huggingface_hub.errors import LocalEntryNotFoundError

    calls = []

    def snapshot_download(repo, revision=None, local_files_only=False, **kwargs):
        calls.append(local_files_only)
        assert (repo, revision) == (ra.REPO, ra.REVISION)
        if local_files_only and not cached:
            raise LocalEntryNotFoundError("not in the cache")
        return str(snapshot)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    return calls


def test_the_files_are_found_in_the_cache_before_they_are_downloaded(
    tmp_path, monkeypatch
):
    snapshot = hub_cache(tmp_path, ra.hub_folders())
    calls = fake_snapshot_download(monkeypatch, snapshot)
    assert ra.hub_snapshot() == snapshot and calls == [True]

    calls = fake_snapshot_download(monkeypatch, snapshot, cached=False)
    assert ra.hub_snapshot() == snapshot and calls == [True, False]

    # a snapshot that lacks a folder (another homograph model) is completed
    partial = hub_cache(tmp_path / "partial", ra.hub_folders()[:-1])
    calls = fake_snapshot_download(monkeypatch, partial)
    ra.hub_snapshot()
    assert calls == [True, False]


def test_koziev_is_copied_out_of_the_cache_once(tmp_path, monkeypatch):
    snapshot = hub_cache(tmp_path, ["koziev/rulemma"])
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    folder = ra.koziev_folder(snapshot)
    copy = folder / "koziev" / "rulemma" / "file.py"
    # a file, so that the data it finds next to itself is the copy's
    assert copy.is_file() and not copy.is_symlink()
    assert copy.read_text() == "koziev/rulemma"
    assert folder == tmp_path / "cache" / "voxtream" / "ruaccent" / ra.REVISION[:12]
    copy.write_text("kept")
    assert ra.koziev_folder(snapshot) == folder and copy.read_text() == "kept"


def test_ruaccent_reads_the_cache_and_its_own_folder(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    ruaccent = pytest.importorskip("ruaccent")
    import ruaccent.ruaccent as module

    # restored after the test: `load` points RUAccent elsewhere
    monkeypatch.setattr(module, "__file__", module.__file__)
    monkeypatch.setattr(ruaccent, "__path__", list(ruaccent.__path__))
    snapshot = hub_cache(tmp_path, ra.hub_folders())
    fake_snapshot_download(monkeypatch, snapshot)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    seen = {}

    class RUAccent:
        omographs, accents = {}, {}

        def _process_omographs(self, words):
            return words

        def load(self, workdir=None, **kwargs):
            from pathlib import Path

            # where RUAccent looks for `koziev` and downloads it when it is missing
            seen["module"] = Path(module.__file__).resolve().parent
            seen["workdir"] = workdir

    monkeypatch.setattr(ruaccent, "RUAccent", RUAccent)
    ra.load()
    folder = tmp_path / "cache" / "voxtream" / "ruaccent" / ra.REVISION[:12]
    assert seen == {"module": folder.resolve(), "workdir": str(snapshot)}
    assert (folder / "koziev").is_dir() and str(folder) in ruaccent.__path__

    # a folder of the caller's is RUAccent's as before
    ra.load(workdir=str(tmp_path / "models"))
    assert seen["workdir"] == str(tmp_path / "models")
