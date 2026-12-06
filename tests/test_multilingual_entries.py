import argparse
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voxtream.utils.dataset.multilingual import multilingual_entries as me
from voxtream.utils.dataset.multilingual.multilingual_corpus import find_parts

WORDS = [
    ("guten", ["ɡ", "uː", "t", "ə", "n"]),
    ("morgen", ["m", "ɔ", "ɾ", "ɡ", "ə", "n"]),
]
# ~10 s an utterance
LONG = WORDS * 14


def settings(**changes):
    args = dict(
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
    args.update(changes)
    return me.Settings(argparse.Namespace(**args))


def keep_all(corpus, work, drop=()):
    parts = find_parts(corpus.root)
    for part in parts:
        n = pq.ParquetFile(part.file("metadata.parquet")).metadata.num_rows
        keep = [(part.key, i) not in drop for i in range(n)]
        path = part.work(work, "filter.parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"keep": keep}), path)
    return parts


def entries(work, source, lang):
    folder = me.entries_dir(work, source, lang)
    table = pq.read_table(folder / "entries.parquet").to_pandas()
    return table, json.loads((folder / "summary.json").read_text())


def speakers(corpus, key, column="speaker"):
    return pq.read_table(corpus.root / key / "metadata.parquet").to_pydict()[column]


def test_entries_stay_inside_a_speaker_label(corpus, tmp_path):
    rows = [
        corpus.utterance("de", LONG, speaker=f"s{i % 3}") for i in range(90)
    ]  # three speakers, 30 utterances of 10 s each, interleaved
    corpus.write("cml-tts/de", rows)
    work = tmp_path / "work"
    parts = keep_all(corpus, work, drop={("cml-tts/de", 4)})
    me.run(parts, work, settings(), jobs=1)

    table, summary = entries(work, "cml-tts", "de")
    names = np.array(speakers(corpus, "cml-tts/de"))
    assert 4 not in set(table["row"])
    for _, group in table.groupby("entry"):
        assert len(set(names[group["row"]])) == 1
        low = 68 if group["stage"].iloc[0] == 1 else 30  # stage 3 is the short ones
        assert low <= group["duration"].sum() <= 92
        # in the order of the dataset
        assert group["row"].tolist() == sorted(group["row"])
        assert group["order"].tolist() == list(range(len(group)))
    assert summary["labels"] is True
    assert summary["entries"] == table["entry"].nunique() >= 9
    assert summary["hours_in_entries"] > 0.9 * summary["hours_filtered"]


def test_one_label_with_two_voices_is_split(corpus, tmp_path):
    rows = [corpus.utterance("de", LONG, speaker=f"s{i % 2}") for i in range(40)]
    # the dataset calls both of them "x"
    corpus.write("cml-tts/de", [({**meta, "label": "x"}, a) for meta, a in rows])
    table = pq.read_table(corpus.root / "cml-tts/de" / "metadata.parquet")
    voices = table.column("speaker").to_pylist()
    table = table.drop(["speaker"]).rename_columns(
        [
            "speaker" if name == "label" else name
            for name in table.drop(["speaker"]).column_names
        ]
    )
    pq.write_table(table, corpus.root / "cml-tts/de" / "metadata.parquet")
    work = tmp_path / "work"
    me.run(keep_all(corpus, work), work, settings(), jobs=1)
    plan, _ = entries(work, "cml-tts", "de")
    for _, group in plan.groupby("entry"):
        assert len({voices[row] for row in group["row"]}) == 1


def test_a_dataset_without_labels_is_grouped_by_voice(corpus, tmp_path):
    rows = [corpus.utterance("ru", LONG, speaker=f"s{i % 4}") for i in range(120)]
    corpus.write("webinars/ru", rows, speaker_column=None)
    voices = [meta["speaker"] for meta, _ in rows]
    work = tmp_path / "work"
    me.run(keep_all(corpus, work), work, settings(), jobs=1)
    plan, summary = entries(work, "webinars", "ru")
    assert summary["labels"] is False
    for _, group in plan.groupby("entry"):
        assert len({voices[row] for row in group["row"]}) == 1
    assert plan["entry"].nunique() >= 12


def test_buckets_when_there_are_more_utterances_than_one_holds(corpus, tmp_path):
    rows = [corpus.utterance("ru", LONG, speaker=f"s{i % 5}") for i in range(200)]
    corpus.write("webinars/ru", rows, speaker_column=None)
    voices = [meta["speaker"] for meta, _ in rows]
    work = tmp_path / "work"
    cfg = settings(bucket_size=40, max_bucket_size=60)
    me.run(keep_all(corpus, work), work, cfg, jobs=1)
    plan, summary = entries(work, "webinars", "ru")
    for _, group in plan.groupby("entry"):
        assert len({voices[row] for row in group["row"]}) == 1
    assert len(set(plan["row"])) == len(plan)  # no utterance twice
    assert summary["hours_in_entries"] > 0.8 * summary["hours_filtered"]


def test_leftovers_of_weak_labels_are_pooled_and_short_entries_made(corpus, tmp_path):
    # two voices, each under five labels of 40 s: no label can fill an entry
    built = []
    for i in range(40):
        meta, alignment = corpus.utterance("ko", LONG, speaker=f"v{i % 2}")
        built.append((meta, alignment, f"label{i // 8}_{i % 2}"))
    for source in ("emilia", "cml-tts"):
        corpus.write(f"{source}/ko", [(meta, a) for meta, a, _ in built])
        path = corpus.root / source / "ko" / "metadata.parquet"
        table = pq.read_table(path)
        index = table.schema.get_field_index("speaker")
        pq.write_table(
            table.set_column(
                index, "speaker", pa.array([label for _, _, label in built])
            ),
            path,
        )
    voices = [meta["speaker"] for meta, _, _ in built]
    work = tmp_path / "work"
    me.run(keep_all(corpus, work), work, settings(), jobs=1)

    # Emilia: the labels are weak, their leftovers are pooled by voice
    plan, summary = entries(work, "emilia", "ko")
    assert summary["entries_stage1"] == 0 and summary["entries_stage2"] >= 4
    for _, group in plan.groupby("entry"):
        assert len({voices[row] for row in group["row"]}) == 1
    # any other dataset: an entry never crosses a label, so only short ones are left
    plan, summary = entries(work, "cml-tts", "ko")
    assert summary["entries_stage2"] == 0
    assert summary["entries_stage3"] == plan["entry"].nunique() == 10
    assert set(plan["stage"]) == {3}
    assert (plan.groupby("entry")["duration"].sum() >= 30).all()

    # and none at all without short entries
    me.run(keep_all(corpus, work), work, settings(min_short=0.0), jobs=1, langs=["ko"])
    plan, summary = entries(work, "cml-tts", "ko")
    assert len(plan) == 0 and summary["hours_left_out"] > 0
