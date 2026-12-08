import argparse
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voxtream.utils.dataset.multilingual import (
    multilingual_entries as me,
    multilingual_stores as ms,
)
from voxtream.utils.dataset.multilingual.multilingual_corpus import find_parts
from voxtream.utils.dataset.phoneme_vocab import (
    EOW_SET,
    PUNCT_TOKENS,
    ROOT_UNK,
    PhonemeVocab,
)
from voxtream.utils.dataset.store import (
    WORD_TERMINAL_PUNCT,
    WORD_UTTERANCE_END,
    DatasetStore,
    states_to_indices,
)

WORDS = [
    ("guten", ["ɡ", "ˈuː", "t", "ə", "n"]),
    ("morgen", ["m", "ɔ", "ɾ", "ɡ", "ə", "n"]),
    ("katze", ["k", "a", "ts", "ə"]),
]
LONG = WORDS * 10  # ~9.4 s
SILENCE = np.arange(32, dtype=np.uint16) + 100


def entry_settings():
    return me.Settings(
        argparse.Namespace(
            target_duration=80.0,
            min_duration=68.0,
            max_duration=92.0,
            min_short=30.0,
            threshold=0.5,
            pool_threshold=0.6,
            linkage="average",
            rounds=2,
            bucket_size=4000,
            max_bucket_size=8000,
            pool_leftovers=["emilia"],
            seed=0,
        )
    )


def vocab_file(tmp_path, roots="ɡ u t ə n m ɔ ɾ k a"):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({root: 100 - i for i, root in enumerate(roots.split())}))
    return path


@pytest.fixture
def built(corpus, tmp_path):
    """A corpus of two voices, its entries and its store."""
    rows = []
    for i in range(40):
        gaps = [0] * len(LONG)
        gaps[9] = 400  # a pause in the middle of every utterance
        rows.append(corpus.utterance("de", LONG, speaker=f"s{i % 2}", gaps=gaps))
    corpus.write("cml-tts/de", rows)
    work, stores = tmp_path / "work", tmp_path / "stores"
    parts = find_parts(corpus.root)
    n = len(rows)
    outliers = [[] for _ in range(n)]
    outliers[0] = [3]  # the fourth phoneme of the first utterance is too long
    path = parts[0].work(work, "filter.parquet")
    path.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "keep": [True] * n,
                "outliers": pa.array(outliers, type=pa.list_(pa.uint16())),
            }
        ),
        path,
    )
    me.run(parts, work, entry_settings(), jobs=1)
    stores.mkdir()
    np.save(stores / "silence_codes.npy", SILENCE)
    ms.main(
        [
            *("-d", str(corpus.root), "-w", str(work), "-o", str(stores)),
            *("-v", str(vocab_file(tmp_path)), "-j", "1"),
        ]
    )
    return corpus.root / "cml-tts/de", stores / "cml-tts" / "de"


def test_store_has_the_layout_of_an_english_one(built):
    part, root = built
    store = DatasetStore(root)
    meta = json.loads((root / "meta.json").read_text())
    assert len(store) == meta["num_entries"] >= 4
    assert store.num_frames == 1000 and store.mimi_tps == 12.5
    assert store.num_mimi_codebooks == 32
    assert [shard.shape[1:] for shard in store.mimi_shards] == [(16, 1000), (16, 1000)]
    assert store.spk_emb.shape == (len(store), 192)
    assert np.allclose(
        np.linalg.norm(np.asarray(store.spk_emb, dtype=np.float32), axis=1),
        1,
        atol=1e-2,
    )
    assert meta["source"] == "cml-tts" and meta["lang"] == "de"
    assert meta["phone_streams"] == 5 and meta["hours"] > 0
    vocab = PhonemeVocab.load(root / "phoneme_vocab.json")
    assert vocab.roots[:3] == ["ɡ", "u", "t"]


def test_codes_are_those_of_the_utterances_frame_for_frame(built):
    part, root = built
    store = DatasetStore(root)
    codes = np.load(part / "mimi_codes.npy")
    meta = pq.read_table(part / "metadata.parquet").to_pydict()
    plan = pq.read_table(root / "entries.parquet").to_pandas()
    for entry, group in plan.groupby("entry"):
        num_speech = int(store.num_speech_frames[entry])
        stored = store.read_codes(entry, 32, 0, 1000)
        at = 0
        for _, used in group.iterrows():
            assert used["dst_frame"] == at
            start = meta["code_start"][used["row"]]
            expected = codes[start : start + used["frames"]]
            assert np.array_equal(stored[:, at : at + used["frames"]].T, expected)
            at += used["frames"]
        # every utterance but the last goes in whole
        whole = [meta["num_frames"][row] for row in group["row"]]
        assert group["frames"].tolist()[:-1] == whole[:-1]
        assert at == num_speech <= 1000
        # digital silence from the end of the speech on
        assert (stored[:, num_speech:] == SILENCE[:, None]).all()


def test_an_entry_ends_at_a_word_with_a_pause(built):
    part, root = built
    store = DatasetStore(root)
    for entry in range(len(store)):
        num_speech = int(store.num_speech_frames[entry])
        assert 25 * 12.5 < num_speech <= 1000  # some are the short entries
        first, last = states_to_indices(
            np.asarray(store.frame_state[entry][:num_speech], dtype=np.int64)
        )
        tokens = store.phone_tokens[entry]
        # the pointer ends on the last phoneme, which closes a word
        assert last[-1] == len(tokens) - 1
        assert tokens[-1, 4] == EOW_SET
        flags = store.word_flags[entry]
        assert flags[-1] & WORD_UTTERANCE_END
        assert np.all(np.diff(first) >= 0) and np.all(last - first <= 1)


def test_phoneme_streams(built):
    part, root = built
    store = DatasetStore(root)
    vocab = PhonemeVocab.load(root / "phoneme_vocab.json")
    plan = pq.read_table(root / "entries.parquet").to_pandas()
    entry = int(plan.loc[plan["row"] == 0, "entry"].iloc[0])
    assert plan.loc[plan["row"] == 0, "order"].iloc[0] == 0
    tokens = store.phone_tokens[entry]
    # the first utterance: "guten" with a stressed long vowel, its fourth phoneme too
    # long, then "morgen", then "katze" whose "ts" the vocabulary does not have
    assert tokens[0].tolist() == [vocab.root_to_id["ɡ"], 0, 0, 0, 0]
    assert tokens[1].tolist() == [vocab.root_to_id["u"], 1, 1, 0, 0]
    assert tokens[3].tolist() == [ROOT_UNK, 0, 0, 0, 0]
    assert tokens[4].tolist() == [vocab.root_to_id["n"], 0, 0, 0, EOW_SET]
    assert tokens[13, 0] == ROOT_UNK and tokens[12, 0] == vocab.root_to_id["a"]
    # the full stop after the last word of every utterance
    ends = np.flatnonzero(tokens[:, 3] == PUNCT_TOKENS["."])
    assert (
        len(ends) == (plan["entry"] == entry).sum() - 1
        or len(ends) == (plan["entry"] == entry).sum()
    )
    assert (tokens[ends, 4] == EOW_SET).all()
    flags = store.word_flags[entry]
    assert (flags & WORD_TERMINAL_PUNCT).sum() >= len(ends) - 1
    meta = json.loads((root / "meta.json").read_text())
    assert meta["unknown_phonemes"] > 0


def test_words_are_where_their_frames_are(built):
    part, root = built
    store = DatasetStore(root)
    plan = pq.read_table(root / "entries.parquet").to_pandas()
    entry = 0
    rows = plan[plan["entry"] == entry]
    start_frame = np.asarray(store.word_start_frame[entry], dtype=np.int64)
    phone_start = np.asarray(store.word_phone_start[entry], dtype=np.int64)
    first, _ = states_to_indices(
        np.asarray(
            store.frame_state[entry][: store.num_speech_frames[entry]], dtype=np.int64
        )
    )
    # a word of the table starts on the frame the pointer reaches its first phoneme
    assert (first[start_frame] == phone_start).all()
    # the words of the second utterance are on its frames: 200 ms after its start
    second = int(rows["dst_frame"].iloc[1])
    assert np.abs(start_frame - (second + 2)).min() <= 4
    pause = np.asarray(store.word_pause_before[entry])
    assert pause.max() >= 3  # 400 ms of pause inside an utterance, or a join


def test_lists_and_rerun(built, tmp_path, corpus, capsys):
    part, root = built
    stores = root.parent.parent
    lines = (stores / "stores.csv").read_text().splitlines()
    assert lines[0].startswith("store,source,lang,entries,hours")
    assert lines[1].startswith("cml-tts/de,CML-TTS,de,")
    assert "cml_tts_de: cml-tts/de" in (stores / "stores.yaml").read_text()
    stamp = (root / "meta.json").stat().st_mtime_ns
    ms.main(
        [
            *("-d", str(corpus.root), "-w", str(tmp_path / "work"), "-o", str(stores)),
            *("-v", str(tmp_path / "vocab.json"), "-j", "1"),
        ]
    )
    assert (root / "meta.json").stat().st_mtime_ns == stamp  # skipped
    assert "0 stores built" in capsys.readouterr().out


def test_the_dataloader_reads_the_store(built):
    from voxtream.dataset.aligned import AlignedDataset

    part, root = built
    (root / "silence_tokens.json").write_text(json.dumps({"tokens": [100]}))
    data = AlignedDataset(
        base_dir=root.parent,
        model={"audio_vocab_size": 2050, "audio_pad_size": 0, "num_codebooks": 32},
        datasets={"de": root.name},
        audio_delay_frames=1,
        pad_len=1,
        dtype="int64",
        cfg_prob=0.1,
        mimi_tps=12.5,
        validation_jobs=1,
    )
    assert len(data) == len(DatasetStore(root))
    sample = data[0]
    phone_tokens, emb_index, audio_code = sample[0], sample[1], sample[2]
    assert phone_tokens.shape[1] == 5 and emb_index.max() < len(phone_tokens)
    assert audio_code.shape[0] == 32


def test_named_stores_and_the_date_of_their_data(built, tmp_path, corpus, capsys):
    part, root = built
    stores = root.parent.parent
    args = [
        *("-d", str(corpus.root), "-w", str(tmp_path / "work"), "-o", str(stores)),
        *("-v", str(tmp_path / "vocab.json"), "-j", "1", "--force"),
    ]
    assert "data_time" not in json.loads((root / "meta.json").read_text())
    stamp = (root / "meta.json").stat().st_mtime_ns
    # another store is named: this one is left alone, even with --force
    ms.main([*args, "--groups", "fleurs-r/de"])
    assert "nothing to build" in capsys.readouterr().out
    assert (root / "meta.json").stat().st_mtime_ns == stamp
    names = tmp_path / "groups.txt"
    names.write_text("fleurs-r/de\ncml-tts/de\n")
    ms.main([*args, "--groups-file", str(names), "--data-time", "1800000000.5"])
    assert "1 stores built" in capsys.readouterr().out
    meta = json.loads((root / "meta.json").read_text())
    assert meta["data_time"] == 1800000000.5 and meta["data_date"].startswith("20")
    assert DatasetStore(root).meta["num_entries"] == meta["num_entries"]


def test_the_open_files_the_system_allows_are_taken():
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < 512:
        pytest.skip("no room to lower the limit")
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))
        raised = ms.raise_file_limit()
        assert raised == resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        assert raised > 256
        assert hard == resource.RLIM_INFINITY or raised == hard
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_too_few_open_files_are_named(built, tmp_path, corpus, monkeypatch):
    import errno

    def no_files(*args, **kwargs):
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(ms, "PartArrays", no_files)
    part, root = built
    with pytest.raises(RuntimeError, match="its 1 parts need about 66 open files"):
        ms.main(
            [
                *("-d", str(corpus.root), "-w", str(tmp_path / "work")),
                *("-o", str(root.parent.parent), "-v", str(tmp_path / "vocab.json")),
                *("-j", "1", "--force"),
            ]
        )
    assert (root / "meta.json").exists()  # the store built first is still there


def test_the_dataset_opens_more_stores_than_a_shell_allows_files(built, monkeypatch):
    import errno
    import resource

    from voxtream.dataset import aligned

    part, root = built
    (root / "silence_tokens.json").write_text(json.dumps({"tokens": [100]}))
    options = dict(
        base_dir=root.parent,
        model={"audio_vocab_size": 2050, "audio_pad_size": 0, "num_codebooks": 32},
        # the store thirty times over: 390 mapped files
        datasets={f"de{i}": root.name for i in range(30)},
        audio_delay_frames=1,
        pad_len=1,
        dtype="int64",
        cfg_prob=0.1,
        mimi_tps=12.5,
        validation_jobs=1,
    )
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < 4096:
        pytest.skip("the system allows too few open files for this test")
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))
        data = aligned.AlignedDataset(**options)
        assert len(data.store.stores) == 30
        assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] > 256
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))

    # a limit that cannot be raised is named with what the stores need
    def no_files(*args, **kwargs):
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(aligned, "DatasetStore", no_files)
    with pytest.raises(RuntimeError, match="30 stores need about 454 open files"):
        aligned.AlignedDataset(**options)


def test_the_vocabulary_of_a_model_is_read_as_it_was_saved(tmp_path):
    counts = vocab_file(tmp_path)
    vocab = PhonemeVocab.from_counts(counts)
    vocab.save(tmp_path / "phoneme_vocab.json")
    assert ms.load_vocab(tmp_path / "phoneme_vocab.json").roots == vocab.roots
    assert ms.load_vocab(counts).roots == vocab.roots


def test_a_folder_that_is_named_is_a_dataset_of_the_users_own(tmp_path):
    part = tmp_path / "my-data" / "de"
    part.mkdir(parents=True)
    (part / "alignment.parquet").touch()
    assert find_parts(tmp_path) == []
    (found,) = find_parts(tmp_path, ["my-data"])
    assert found.key == "my-data/de" and found.source.speaker is None
