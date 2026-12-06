import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from voxtream.utils.dataset.pipeline import utterance_check as uc
from voxtream.utils.dataset.pipeline.alignment_store import ALIGNMENT_COLUMNS

SETTINGS = {"sample_rate": 24000, "frame_rate": 12.5, "num_codebooks": 4}

# three utterances: (words, phonemes of every word)
UTTERANCES = [
    (["a", "bc"], [1, 2]),
    (["d"], [3]),
    (["e", "f", "g"], [1, 1, 2]),
]


def alignment_row(path, words, counts):
    phones = sum(counts)
    return {
        "path": path,
        "text_norm": " ".join(words) + ".",
        "word": words,
        "word_start": [100 * i for i in range(len(words))],
        "word_end": [100 * i + 90 for i in range(len(words))],
        "word_score": [200] * len(words),
        "word_nph": counts,
        "phone": ["x"] * phones,
        "phone_start": [30 * i for i in range(phones)],
        "phone_end": [30 * i + 30 for i in range(phones)],
        "punct": ["."],
        "punct_pos": [len(words)],
    }


def write_store(out_dir):
    """A merged pipeline output of three utterances, one protocol row dropped."""
    paths = ["xx/a", "xx/b", "xx/c", "xx/d"]
    protocol = pa.table({"path": paths, "lang": ["xx"] * 4, "text": ["t"] * 4})
    pq.write_table(protocol, out_dir / "protocol.parquet")

    frames = np.array([13, 25, 38])  # ceil of 1.0, 2.0 and 3.0 s at 12.5 Hz
    meta = pd.DataFrame(
        {
            "path": [paths[0], paths[1], paths[3]],
            "lang": "xx",
            "split": ["train", "train", "other"],
            "text": "t",
            "orig_duration": [1.5, 2.5, 3.5],
            "duration": [1.0, 2.0, 3.0],
            "speech_duration": [0.8, 1.8, 2.8],
            "pauses_cut": [0, 1, 0],
            "aligner": ["mms", "seamless", "mms"],
            "n_words_text": [2, 2, 3],
            "n_words": [len(words) for words, _ in UTTERANCES],
            "n_phones": [sum(counts) for _, counts in UTTERANCES],
            "foreign": 0,
            "unread": [0, 1, 0],
            "score_mean": 0.9,
            "num_frames": frames,
            "code_start": np.concatenate([[0], np.cumsum(frames)[:-1]]),
        }
    )
    meta = meta.astype({"duration": np.float32, "num_frames": np.int32})
    pq.write_table(pa.Table.from_pandas(meta), out_dir / "metadata.parquet")
    dropped = pd.DataFrame(
        {"path": [paths[2]], "lang": "xx", "split": "train", "reason": "no_speech"}
    )
    pq.write_table(pa.Table.from_pandas(dropped), out_dir / "dropped.parquet")

    schema = pa.schema(
        [("path", pa.string()), ("text_norm", pa.string())] + ALIGNMENT_COLUMNS
    )
    rows = [
        alignment_row(path, words, counts)
        for path, (words, counts) in zip(meta["path"], UTTERANCES)
    ]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=schema), out_dir / "alignment.parquet"
    )

    rng = np.random.default_rng(0)
    spk = rng.normal(size=(3, 192))
    spk /= np.linalg.norm(spk, axis=1, keepdims=True)
    np.save(out_dir / "spk_emb.npy", spk.astype(np.float16))
    np.save(
        out_dir / "mimi_codes.npy",
        rng.integers(0, 2048, size=(int(frames.sum()), 4)).astype(np.uint16),
    )
    with open(out_dir / "meta.json", "w") as f:
        json.dump(SETTINGS, f)
    return meta, dropped


def test_a_consistent_store_passes(tmp_path):
    meta, dropped = write_store(tmp_path)

    counts, problems = uc.accounting(str(tmp_path / "protocol.parquet"), meta, dropped)
    assert counts == {"protocol": 4, "kept": 3, "dropped": 1} and not problems
    report, problems = uc.structure(tmp_path, meta, SETTINGS)
    assert not problems and not any(report["alignment_faults"].values())
    assert report["frames"] == 76

    summary = uc.summarize(meta, dropped)
    assert summary["total"]["utterances"] == 3 and summary["total"]["dropped"] == 1
    assert summary["total"]["dropped_by_reason"] == {"no_speech": 1}
    assert summary["total"]["hours"] == round(6.0 / 3600, 3)
    assert summary["total"]["words_unread_pct"] == round(100 / 7, 3)
    assert set(summary["by_language"]["xx"]["by_split"]) == {"train", "other"}


def test_accounting_finds_lost_and_misplaced_rows(tmp_path):
    meta, dropped = write_store(tmp_path)
    protocol = str(tmp_path / "protocol.parquet")

    _, problems = uc.accounting(protocol, meta, dropped.iloc[:0])
    assert problems and "neither kept nor dropped" in problems[0]
    _, problems = uc.accounting(protocol, meta.iloc[::-1], dropped)
    assert problems == ["the rows kept are not in protocol order"]
    stray = dropped.assign(path="xx/unknown")
    _, problems = uc.accounting(protocol, meta, stray)
    assert problems and "not a path of the protocol" in problems[0]


def rewrite_alignment(out_dir, change):
    path = out_dir / "alignment.parquet"
    table = pq.read_table(path)
    rows = table.to_pylist()
    change(rows)
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)


def test_structure_finds_broken_alignments(tmp_path):
    meta, _ = write_store(tmp_path)

    def run_backwards(rows):
        rows[2]["phone_start"][3] = 10  # before the phoneme in front of it

    rewrite_alignment(tmp_path, run_backwards)
    report, problems = uc.structure(tmp_path, meta, SETTINGS)
    assert report["alignment_faults"]["times_backwards"] == 1 and len(problems) == 1

    def lose_a_phoneme(rows):
        rows[2]["phone_start"][3] = 90
        rows[0]["word_nph"] = [1, 1]  # three phonemes, the words claim two

    rewrite_alignment(tmp_path, lose_a_phoneme)
    report, _ = uc.structure(tmp_path, meta, SETTINGS)
    assert report["alignment_faults"]["phones_of_words"] == 1
    assert report["alignment_faults"]["times_backwards"] == 0

    def run_past_the_end(rows):
        rows[0]["word_nph"] = [1, 2]
        rows[1]["phone_end"][2] = 2500  # the utterance is 2 s long
        rows[1]["punct_pos"] = [2]  # and has one word

    rewrite_alignment(tmp_path, run_past_the_end)
    faults = uc.structure(tmp_path, meta, SETTINGS)[0]["alignment_faults"]
    assert faults["times_past_the_end"] == 1 and faults["punctuation"] == 1


def test_structure_finds_arrays_that_do_not_fit(tmp_path):
    meta, _ = write_store(tmp_path)
    codes = np.load(tmp_path / "mimi_codes.npy")
    np.save(tmp_path / "mimi_codes.npy", codes[:-1])
    np.save(tmp_path / "spk_emb.npy", 2 * np.load(tmp_path / "spk_emb.npy"))

    _, problems = uc.structure(tmp_path, meta, SETTINGS)

    assert any("mimi_codes.npy is" in p for p in problems)
    assert any("not of unit length" in p for p in problems)
