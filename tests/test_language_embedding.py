import argparse
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import load_file, save_file

from voxtream.model import LANGUAGE_UNK, Model, ModelConfig
from voxtream.utils.dataset import vocab_convert
from voxtream.utils.dataset.multilingual import (
    multilingual_entries as me,
    multilingual_stores as ms,
)
from voxtream.utils.dataset.multilingual.multilingual_corpus import find_parts
from voxtream.utils.dataset.phoneme_vocab import (
    EOW_SET,
    MULTILINGUAL_STRESS_TOKENS,
    NUM_ROOT_SPECIAL,
    PUNCT_TOKENS,
    ROOT_UNK,
    PhonemeVocab,
)
from voxtream.utils.dataset.vocab_convert import TokenRemap, convert_state_dict
from voxtream.utils.model import MODEL_POOL, get_llama3_2

TINY = dict(
    num_heads=4, num_kv_heads=2, embed_dim=64, intermediate_dim=128, max_seq_len=256
)
MODEL_POOL["test_lang_phone_former"] = lambda: get_llama3_2(num_layers=2, **TINY)
MODEL_POOL["test_lang_former"] = lambda: get_llama3_2(num_layers=1, **TINY)
LANGUAGES = ["de", "en", "ru"]


def build_model(languages=LANGUAGES, **changes) -> Model:
    torch.manual_seed(0)
    config = dict(
        phone_former="test_lang_phone_former",
        temp_former="test_lang_former",
        dep_former="test_lang_former",
        phone_root_vocab_size=20,
        phone_attr_vocab_sizes=[3, 2, 5, 2],
        audio_vocab_size=16,
        audio_pad_size=0,
        embedding_dim=64,
        spk_embedding_dim=8,
        num_codebooks=4,
        num_phone_states=6,
        amortization_divisor=1,
        max_look_ahead=2,
        audio_window_size=32,
        phone_window_size=16,
        languages=languages,
    )
    config.update(changes)
    return Model(ModelConfig(**config)).eval()


def random_tokens(seq_len: int, batch_size: int = 2, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    sizes = [20, 3, 2, 5, 2]
    return torch.stack(
        [torch.randint(0, n, (batch_size, seq_len), generator=g) for n in sizes],
        dim=-1,
    )


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------


def test_a_model_without_languages_has_no_embedding():
    model = build_model(languages=None)
    assert model.lang_embeddings is None
    assert not any("lang" in name for name in model.state_dict())
    model.set_language("de")  # nothing to set, and no error
    assert model.language_id("de") == LANGUAGE_UNK


def test_embedding_starts_at_zero_and_has_a_row_for_the_unknown_language():
    model = build_model()
    assert model.lang_embeddings.weight.shape == (len(LANGUAGES) + 1, 64)
    assert not model.lang_embeddings.weight.any()
    assert [model.language_id(code) for code in LANGUAGES] == [1, 2, 3]
    assert model.language_id(None) == LANGUAGE_UNK == 0
    with pytest.raises(ValueError, match="no language 'fr'"):
        model.language_id("fr")
    with pytest.raises(ValueError, match="listed twice"):
        build_model(languages=["de", "de"])


def test_language_is_added_to_every_phoneme_embedding():
    model = build_model()
    with torch.no_grad():
        model.lang_embeddings.weight.normal_()
        model.phone_attr_embeddings.weight.normal_()
    tokens = random_tokens(12)
    ids = torch.tensor([2, LANGUAGE_UNK])
    with torch.no_grad():
        bare = model.phone_embeddings(tokens[..., 0]) + model.phone_attr_embeddings(
            tokens[..., 1:] + model.phone_attr_offsets
        ).sum(-2)
        emb = model._embed_phone_tokens(tokens, ids)
    expected = bare + model.lang_embeddings.weight[ids].unsqueeze(1)
    torch.testing.assert_close(emb, expected)
    # and the phoneme transformer reads it: the same text under two languages differs
    same = tokens[:1].repeat(2, 1, 1)
    with torch.no_grad():
        out = model.extract_phoneme_embeddings(same, language_ids=ids)
    assert not torch.allclose(out[0], out[1])


def test_training_needs_the_language_of_every_sample():
    model = build_model().train()
    with pytest.raises(ValueError, match="pass language_ids"):
        model.extract_phoneme_embeddings(random_tokens(8))


def test_forward_trains_the_embeddings_of_the_languages_of_the_batch():
    model = build_model().train()
    with torch.no_grad():
        model.lang_embeddings.weight.normal_(std=0.1)
    tokens = random_tokens(10)
    frames = 6
    emb_index = torch.randint(0, 10, (2, frames, 2))
    audio = torch.randint(0, 14, (2, 4, frames + 1))  # the last frame is only a label
    logits, audio_logits, _ = model(
        tokens, emb_index, audio, language_ids=torch.tensor([3, LANGUAGE_UNK])
    )
    (logits.float().mean() + audio_logits.float().mean()).backward()
    grad = model.lang_embeddings.weight.grad.abs().sum(dim=1)
    assert grad[3] > 0 and grad[LANGUAGE_UNK] > 0
    assert grad[1] == 0 and grad[2] == 0


def test_the_generator_sets_the_language_of_a_stream():
    """The first row speaks the language, the unconditional row the unknown one, in
    the full-sequence pass and in the KV-cached encoder alike."""
    model = build_model()
    with torch.no_grad():
        model.lang_embeddings.weight.normal_()
    model.setup_caches(max_batch_size=2, dtype=torch.float32, phone_cache_len=64)
    same = random_tokens(20)[:1].repeat(2, 1, 1)

    def passes():
        model.reset_caches()
        with torch.no_grad():
            full = model.extract_phoneme_embeddings(same, look_ahead_phones=10**6)
            cached = model.encode_phonemes(same).clone()
        return full, cached

    model.set_language(None)
    for out in passes():
        torch.testing.assert_close(out[0], out[1])  # both rows: unknown

    model.set_language("ru")
    assert model.stream_language_ids.tolist() == [3, LANGUAGE_UNK]
    full, cached = passes()
    with torch.no_grad():
        explicit = model.extract_phoneme_embeddings(
            same, look_ahead_phones=10**6, language_ids=torch.tensor([3, 0])
        )
    torch.testing.assert_close(full, explicit)
    assert not torch.allclose(full[0], full[1])
    assert not torch.allclose(cached[0], cached[1])
    # the unconditional row is the one a stream without a language gets
    model.set_language(None)
    torch.testing.assert_close(passes()[1][1], cached[1])


# ---------------------------------------------------------------------------
# from the English vocabulary to the multilingual one
# ---------------------------------------------------------------------------

ENGLISH = PhonemeVocab(roots=["n", "t", "ə", "aɪ", "ɔːɹ", "n̩", "ʔ"])
MULTI = PhonemeVocab(
    roots=["a", "t", "n", "ʔ", "ə", "x", "ɔːɹ", "aɪ"],
    stress=dict(MULTILINGUAL_STRESS_TOKENS),
    tones=["˥", "˧˥"],
    marks=["aspirated", "syllabic", "palatalized"],
)


def english_tokens():
    """Every root of the English vocabulary under every stress, short and long."""
    rows = []
    for root in range(ENGLISH.root_vocab_size):
        for prefix in range(3):
            for suffix in range(2):
                rows.append([root, prefix, suffix, (root + prefix) % 5, suffix])
    return np.array(rows, dtype=np.int64)


def test_tokens_are_rewritten_by_what_they_stand_for():
    remap = TokenRemap(ENGLISH, MULTI)
    assert remap.unknown == []
    source = np.array(
        [
            ENGLISH.row("ˈaɪ")[:3] + [PUNCT_TOKENS["?"], EOW_SET],
            ENGLISH.row("tː") + [],
            ENGLISH.row("n̩")[:3] + [0, EOW_SET],
            [1, 0, 0, 0, 0],  # [BOS]
            [ROOT_UNK, 0, 0, PUNCT_TOKENS["."], EOW_SET],
        ]
    )
    out = remap(source)
    assert out.shape == (5, 7) and out.dtype == np.int64
    assert out[0].tolist() == MULTI.row("ˈaɪ")[:3] + [PUNCT_TOKENS["?"], EOW_SET, 0, 0]
    assert out[1].tolist() == MULTI.row("tː")
    # the syllabic "n" is the root "n" with a mark where marks are a stream
    syllabic = MULTI.mark_to_id["syllabic"]
    assert out[2].tolist() == [MULTI.root_to_id["n"], 0, 0, 0, EOW_SET, 0, syllabic]
    assert out[3].tolist() == [1, 0, 0, 0, 0, 0, 0]
    assert out[4].tolist() == [ROOT_UNK, 0, 0, PUNCT_TOKENS["."], EOW_SET, 0, 0]


def test_a_root_the_target_lacks_becomes_unknown_and_is_reported():
    target = PhonemeVocab(roots=["n", "t"])
    remap = TokenRemap(ENGLISH, target)
    assert remap.unknown == ["ə", "aɪ", "ɔːɹ", "n̩", "ʔ"]
    out = remap(np.array([ENGLISH.row("ˈə")[:3] + [2, 1], ENGLISH.row("ˈn")]))
    assert out[0].tolist() == [ROOT_UNK, 0, 0, 2, 1]  # nothing on an unknown phoneme
    assert out[1].tolist() == target.row("ˈn")


def embed(state, tokens, vocab):
    """What `Model._embed_phone_tokens` computes, from the weights alone."""
    offsets = torch.as_tensor(
        np.concatenate([[0], np.cumsum(vocab.vocab_sizes[1:])[:-1]])
    )
    tokens = torch.as_tensor(tokens)
    out = state["phone_embeddings.weight"][tokens[:, 0]]
    attrs = state["phone_attr_embeddings.weight"][tokens[:, 1:] + offsets]
    return out + attrs.sum(dim=1)


def english_state(dim=16):
    g = torch.Generator().manual_seed(3)
    return {
        "phone_embeddings.weight": torch.randn(
            ENGLISH.root_vocab_size, dim, generator=g
        ),
        "phone_attr_embeddings.weight": torch.randn(
            sum(ENGLISH.vocab_sizes[1:]), dim, generator=g
        ),
        "sem_head.weight": torch.randn(4, dim, generator=g),
    }


def test_converted_weights_embed_every_known_phoneme_as_before():
    state = english_state()
    new, report = convert_state_dict(state, ENGLISH, MULTI, num_languages=3)
    tokens = english_tokens()
    torch.testing.assert_close(
        embed(new, TokenRemap(ENGLISH, MULTI)(tokens), MULTI),
        embed(state, tokens, ENGLISH),
        atol=1e-5,
        rtol=1e-5,
    )
    assert report["roots_kept"] == ["n", "t", "ə", "aɪ", "ɔːɹ", "ʔ"]
    assert report["roots_split"] == ["n̩"] and report["roots_lost"] == []
    assert sorted(report["roots_new"]) == ["a", "x"]
    assert new["sem_head.weight"] is state["sem_head.weight"]  # the rest is untouched
    assert new["phone_embeddings.weight"].shape == (MULTI.root_vocab_size, 16)
    assert new["phone_attr_embeddings.weight"].shape == (sum(MULTI.vocab_sizes[1:]), 16)
    assert new["lang_embeddings.weight"].shape == (4, 16)
    assert not new["lang_embeddings.weight"].any()


def test_what_the_checkpoint_does_not_know_starts_from_what_it_does():
    state = english_state()
    new, report = convert_state_dict(state, ENGLISH, MULTI)
    assert "lang_embeddings.weight" not in new
    roots, attrs = new["phone_embeddings.weight"], new["phone_attr_embeddings.weight"]
    # new roots: of the scale of the known ones
    known = state["phone_embeddings.weight"][NUM_ROOT_SPECIAL:]
    fresh = roots[[MULTI.root_to_id["a"], MULTI.root_to_id["x"]]]
    assert torch.isfinite(fresh).all()
    assert 0.3 * known.std() < fresh.std() < 3 * known.std()
    # the Russian stress starts as the primary stress
    assert report["stress_from_primary"] == ["ˊ"]
    torch.testing.assert_close(attrs[3], state["phone_attr_embeddings.weight"][1])
    # tones start at zero, and so do the marks no root of the checkpoint carried
    offsets = np.concatenate([[0], np.cumsum(MULTI.vocab_sizes[1:])[:-1]])
    assert not attrs[offsets[4] : offsets[5]].any()
    marks = attrs[offsets[5] :]
    assert not marks[0].any() and not marks[MULTI.mark_to_id["aspirated"]].any()
    assert marks[MULTI.mark_to_id["syllabic"]].any()
    assert report["attribute_rows_zero"] == 3 + 1 + 2  # tones, mark PAD, two marks


def test_weights_of_another_vocabulary_are_refused():
    state = english_state()
    state["phone_embeddings.weight"] = state["phone_embeddings.weight"][:-1]
    with pytest.raises(ValueError, match="source vocabulary"):
        convert_state_dict(state, ENGLISH, MULTI)


def test_command_line_writes_weights_the_model_config_loads(tmp_path, capsys):
    ENGLISH.save(tmp_path / "english.json")
    MULTI.save(tmp_path / "multi.json")
    old = build_model(
        languages=None,
        phone_root_vocab_size=ENGLISH.root_vocab_size,
        phone_attr_vocab_sizes=list(ENGLISH.vocab_sizes[1:]),
    )
    with torch.no_grad():
        old.phone_attr_embeddings.weight.normal_()
    save_file(old.state_dict(), str(tmp_path / "old.safetensors"))
    config = dict(
        phone_root_vocab_size=MULTI.root_vocab_size,
        phone_attr_vocab_sizes=list(MULTI.vocab_sizes[1:]),
        languages=LANGUAGES,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = [
        *("--weights", str(tmp_path / "old.safetensors")),
        *("--source-vocab", str(tmp_path / "english.json")),
        *("--target-vocab", str(tmp_path / "multi.json")),
        *("--model-config", str(tmp_path / "config.json")),
        *("-o", str(tmp_path / "out" / "new.safetensors")),
    ]
    vocab_convert.main(args)
    printed = capsys.readouterr().out
    assert "6 roots keep their embedding" in printed and "n̩" in printed

    new = build_model(**config)
    new.load_state_dict(load_file(str(tmp_path / "out" / "new.safetensors")))
    # the whole phoneme transformer gives what it gave, under any language
    tokens = torch.as_tensor(english_tokens()[None, :40])
    remapped = torch.as_tensor(TokenRemap(ENGLISH, MULTI)(tokens[0].numpy())[None])
    with torch.no_grad():
        before = old.extract_phoneme_embeddings(tokens, look_ahead_phones=10**6)
        after = new.extract_phoneme_embeddings(
            remapped, look_ahead_phones=10**6, language_ids=torch.tensor([2])
        )
    torch.testing.assert_close(after, before, atol=1e-4, rtol=1e-4)

    (tmp_path / "config.json").write_text(
        json.dumps({**config, "phone_root_vocab_size": 99})
    )
    with pytest.raises(SystemExit, match="vocabulary sizes"):
        vocab_convert.main(args)


def test_command_line_adds_the_latent_input_projection_of_its_own_file(tmp_path):
    from voxtream.utils.model import save_mog_input_proj

    ENGLISH.save(tmp_path / "english.json")
    MULTI.save(tmp_path / "multi.json")
    mog = dict(dep_former_head="mog", mog_ar_levels=1, mog_codebook_size=14)
    sizes = dict(
        phone_root_vocab_size=ENGLISH.root_vocab_size,
        phone_attr_vocab_sizes=list(ENGLISH.vocab_sizes[1:]),
    )
    # a release: the model without the projection, and the projection in its file
    with_proj = build_model(languages=None, mog_input_codebooks=2, **mog, **sizes)
    with torch.no_grad():
        with_proj.mog_input_proj.weight.normal_()
    state = with_proj.state_dict()
    release = {k: v for k, v in state.items() if not k.startswith("mog_input_proj.")}
    save_file(release, str(tmp_path / "old.safetensors"))
    save_mog_input_proj(state, 2, str(tmp_path / "proj.safetensors"))

    config = dict(
        phone_root_vocab_size=MULTI.root_vocab_size,
        phone_attr_vocab_sizes=list(MULTI.vocab_sizes[1:]),
        languages=LANGUAGES,
        mog_input_codebooks=2,
        **mog,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = [
        *("--weights", str(tmp_path / "old.safetensors")),
        *("--source-vocab", str(tmp_path / "english.json")),
        *("--target-vocab", str(tmp_path / "multi.json")),
        *("--model-config", str(tmp_path / "config.json")),
        *("-o", str(tmp_path / "new.safetensors")),
    ]
    with pytest.raises(SystemExit, match="give its file with --mog-input-proj"):
        vocab_convert.main(args)
    vocab_convert.main([*args, "--mog-input-proj", str(tmp_path / "proj.safetensors")])
    new = build_model(**config)
    new.load_state_dict(load_file(str(tmp_path / "new.safetensors")))
    torch.testing.assert_close(
        new.mog_input_proj.weight, with_proj.mog_input_proj.weight
    )

    # a projection of other codebooks than the model config's, or one it has no use for
    (tmp_path / "config.json").write_text(
        json.dumps({**config, "mog_input_codebooks": 1})
    )
    with pytest.raises(SystemExit, match="projection of 2 codebooks"):
        vocab_convert.main(
            [*args, "--mog-input-proj", str(tmp_path / "proj.safetensors")]
        )
    (tmp_path / "config.json").write_text(
        json.dumps({**config, "mog_input_codebooks": 0})
    )
    save_file(state, str(tmp_path / "old.safetensors"))  # the projection among them
    with pytest.raises(SystemExit, match="hold a latent input projection"):
        vocab_convert.main(args)


# ---------------------------------------------------------------------------
# the dataset: stores of two vocabularies and two languages
# ---------------------------------------------------------------------------

WORDS = [
    ("guten", ["ɡ", "ˈuː", "t", "ə", "n"]),
    ("morgen", ["m", "ɔ", "ɾ", "ɡ", "ə", "n"]),
    ("katze", ["k", "a", "ts", "ə"]),
]
LONG = WORDS * 10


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


@pytest.fixture
def stores(corpus, tmp_path):
    """One corpus as two stores: `english` of five streams, `multi` of seven."""
    rows = []
    for i in range(40):
        gaps = [0] * len(LONG)
        gaps[9] = 400
        rows.append(corpus.utterance("de", LONG, speaker=f"s{i % 2}", gaps=gaps))
    corpus.write("cml-tts/de", rows)
    work = tmp_path / "work"
    parts = find_parts(corpus.root)
    path = parts[0].work(work, "filter.parquet")
    path.parent.mkdir(parents=True)
    outliers = pa.array([[] for _ in rows], type=pa.list_(pa.uint16()))
    pq.write_table(pa.table({"keep": [True] * len(rows), "outliers": outliers}), path)
    me.run(parts, work, entry_settings(), jobs=1)

    def counts(name, roots):
        file = tmp_path / name
        file.write_text(json.dumps({r: 100 - i for i, r in enumerate(roots.split())}))
        return file

    attributes = tmp_path / "attributes.json"
    attributes.write_text(
        json.dumps(
            {
                "stress": {"valid": {"ˈ": 1, "ˊ": 1}},
                "tone": {"valid": ["˥"]},
                "mark_combinations": {"valid": ["aspirated"]},
            }
        )
    )
    built = {}
    for name, vocab, extra in (
        ("english", counts("en.json", "ɡ u t ə n m ɔ ɾ k a"), []),
        (
            "multi",
            counts("ml.json", "a ts k ɾ ɔ m n ə t u ɡ x"),
            ["--attributes-path", str(attributes)],
        ),
    ):
        root = tmp_path / name
        root.mkdir()
        np.save(root / "silence_codes.npy", np.arange(32, dtype=np.uint16) + 100)
        ms.main(
            [
                *("-d", str(corpus.root), "-w", str(work), "-o", str(root)),
                *("-v", str(vocab), "-j", "1", *extra),
            ]
        )
        built[name] = root / "cml-tts" / "de"
        (built[name] / "silence_tokens.json").write_text(json.dumps({"tokens": [100]}))
    return built


def dataset(stores, **changes):
    from voxtream.dataset.aligned import AlignedDataset

    multi = PhonemeVocab.load(stores["multi"] / "phoneme_vocab.json")
    kwargs = dict(
        base_dir=stores["multi"].parent,
        model={
            "audio_vocab_size": 2050,
            "audio_pad_size": 0,
            "num_codebooks": 32,
            "phone_root_vocab_size": multi.root_vocab_size,
            "phone_attr_vocab_sizes": list(multi.vocab_sizes[1:]),
            "languages": ["de", "en"],
        },
        # the English store is elsewhere and does not name its language
        datasets={
            "english": {"path": str(stores["english"]), "lang": "en"},
            "multi": "de",
        },
        phoneme_vocab="de/phoneme_vocab.json",
        audio_delay_frames=1,
        pad_len=1,
        dtype="int64",
        cfg_prob=0.0,
        mimi_tps=12.5,
        validation_jobs=1,
    )
    kwargs.update(changes)
    return AlignedDataset(**kwargs)


def spell(vocab, tokens):
    """Phonemes of a token sequence as text: roots with their stress and length."""
    stress = {v: k for k, v in vocab.stress.items()}
    out = []
    for row in tokens:
        root = int(row[0])
        if root < NUM_ROOT_SPECIAL:
            out.append(f"[{root}]")
        else:
            out.append(
                stress.get(int(row[1]), "")
                + vocab.roots[root - NUM_ROOT_SPECIAL]
                + ("ː" if row[2] else "")
            )
    return out


def test_stores_of_two_vocabularies_train_together(stores):
    english = PhonemeVocab.load(stores["english"] / "phoneme_vocab.json")
    multi = PhonemeVocab.load(stores["multi"] / "phoneme_vocab.json")
    assert english.num_streams == 5 and multi.num_streams == 7
    data = dataset(stores)
    assert data.remaps[str(stores["multi"])] is None
    assert data.remaps[str(stores["english"])] is not None

    n_english = len(data.store.stores[0])
    assert len(data) == 2 * n_english
    first, second = data[0], data[n_english]
    assert first[0].shape[1] == second[0].shape[1] == 7
    assert first[-1] == 2 and second[-1] == 1  # "en" and "de" of the model config
    # the English sample reads as its store does, in the roots of the model; the "ts"
    # its vocabulary lacks is unknown in it and a root in the other
    text = spell(multi, first[0])
    assert {"ɡ", "ˈuː", "t", "ə", "n", "m", "ɔ", "ɾ", "k", "a"} <= set(text)
    assert "[3]" in text and "ts" not in text
    assert "ts" in spell(multi, second[0]) and "[3]" not in spell(multi, second[0])

    batch = data.collate_fn([first, second])
    assert batch["phone_tokens"].shape[2] == 7
    assert batch["language_ids"].tolist() == [2, 1]
    assert batch["language_ids"].dtype == torch.int64


def test_language_is_dropped_with_the_cfg_probability(stores):
    data = dataset(stores, cfg_prob=1.0)
    assert data[0][-1] == LANGUAGE_UNK
    assert data.collate_fn([data[0]])["language_ids"].tolist() == [LANGUAGE_UNK]


def test_a_dataset_without_languages_brings_none(stores):
    from voxtream.dataset.aligned import AlignedDataset

    data = AlignedDataset(
        base_dir=stores["multi"].parent,
        model={"audio_vocab_size": 2050, "audio_pad_size": 0, "num_codebooks": 32},
        datasets={"multi": "de"},
        audio_delay_frames=1,
        pad_len=1,
        dtype="int64",
        cfg_prob=0.1,
        mimi_tps=12.5,
        validation_jobs=1,
    )
    assert data[0][-1] is None
    assert data.collate_fn([data[0]])["language_ids"] is None


def test_what_does_not_fit_the_model_is_refused(stores):
    with pytest.raises(ValueError, match="phoneme streams"):
        dataset(stores, phoneme_vocab=None)
    with pytest.raises(ValueError, match="not among"):
        dataset(
            stores,
            datasets={
                "english": {"path": str(stores["english"]), "lang": "fr"},
                "multi": "de",
            },
        )
    # the English vocabulary as the model's: the multilingual store has roots it lacks
    with pytest.raises(ValueError, match="lacks the roots ts x"):
        dataset(
            stores,
            phoneme_vocab=str(stores["english"] / "phoneme_vocab.json"),
            model={
                "audio_vocab_size": 2050,
                "audio_pad_size": 0,
                "num_codebooks": 32,
            },
        )
    with pytest.raises(ValueError, match="has the sizes"):
        dataset(
            stores,
            model={
                "audio_vocab_size": 2050,
                "audio_pad_size": 0,
                "num_codebooks": 32,
                "phone_root_vocab_size": 62,
                "phone_attr_vocab_sizes": [3, 2, 5, 2],
            },
        )


# ---------------------------------------------------------------------------
# a text that switches language: the language of a row
# ---------------------------------------------------------------------------


def test_a_row_of_a_stream_takes_the_language_it_is_given():
    """Rows with a language of their own take its embedding, in the full-sequence pass
    and in the KV-cached encoder alike, and the unconditional row never does."""
    model = build_model()
    with torch.no_grad():
        model.lang_embeddings.weight.normal_()
    model.setup_caches(max_batch_size=2, dtype=torch.float32, phone_cache_len=64)
    tokens = random_tokens(20)[:1].repeat(2, 1, 1)
    weight = model.lang_embeddings.weight

    model.set_language("ru")
    with torch.no_grad():
        plain = model._embed_phone_tokens(tokens)
    model.set_row_languages(5, ["de", "de", None, "en"])
    assert model.stream_row_language_ids[4:10].tolist() == [-1, 1, 1, -1, 2, -1]
    with torch.no_grad():
        mixed = model._embed_phone_tokens(tokens)
    # the rows of the stream: Russian, but for two German rows and an English one
    expected = plain.clone()
    expected[0, 5:7] += weight[1] - weight[3]
    expected[0, 8] += weight[2] - weight[3]
    torch.testing.assert_close(mixed, expected)
    torch.testing.assert_close(mixed[1], plain[1])  # unknown, whatever the rows say

    # the encoder that streams sees the same rows, at whatever chunk they arrive
    def passes(chunks):
        model.reset_caches()
        out, sent = None, 0
        with torch.no_grad():
            full = model.extract_phoneme_embeddings(tokens, look_ahead_phones=10**6)
            for n in chunks:
                sent += n
                out = model.encode_phonemes(tokens[:, :sent])
        return full, out.clone()

    full, cached = passes([20])
    torch.testing.assert_close(passes([3, 4, 1, 12])[1], cached)
    model.set_language("ru")  # a new stream: every row speaks its language again
    assert (model.stream_row_language_ids == -1).all()
    full_plain, cached_plain = passes([20])
    assert not torch.allclose(full[0], full_plain[0])
    assert not torch.allclose(cached[0], cached_plain[0])
    torch.testing.assert_close(full[1], full_plain[1])
    torch.testing.assert_close(cached[1], cached_plain[1])
    # rows of the stream's own language are the stream without them
    model.set_row_languages(5, ["ru", None])
    torch.testing.assert_close(passes([20])[1], cached_plain)

    with pytest.raises(ValueError, match="no language"):
        model.set_row_languages(0, ["fr"])
    with pytest.raises(ValueError, match="past the"):
        model.set_row_languages(250, ["de"] * 10)
    # a model without languages takes any call and does nothing
    build_model(languages=None).set_row_languages(0, ["de"])
