from pathlib import Path

from omegaconf import OmegaConf

from voxtream.model import ModelConfig

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "train_multilingual.yaml"


def load():
    return OmegaConf.load(CONFIG)


def store_language(entry):
    """The language of a store of the config: named, or the folder of the store."""
    if isinstance(entry, str):
        return entry.rsplit("/", 1)[-1]
    return entry["lang"]


def test_the_model_has_80_languages_and_every_one_has_a_store():
    cfg = load()
    languages = list(cfg.model.languages)
    assert len(languages) == len(set(languages)) == 80
    assert "en" in languages and {"om", "ti", "tt"} <= set(languages)
    stores = OmegaConf.to_container(cfg.dataset.datasets, resolve=False)
    assert {store_language(entry) for entry in stores.values()} == set(languages)
    paths = [e if isinstance(e, str) else e["path"] for e in stores.values()]
    assert len(paths) == len(set(paths)) == 230  # 228 multilingual, 2 English
    # a store is named after its path, as `stores.yaml` of the stores root names it
    for name, entry in stores.items():
        if isinstance(entry, str):
            assert name == entry.replace("/", "_").replace("-", "_")
    assert ModelConfig(**cfg.model).languages == languages


def test_no_evaluation_set_is_trained_on():
    stores = OmegaConf.to_container(load().dataset.datasets, resolve=False)
    paths = " ".join(e if isinstance(e, str) else e["path"] for e in stores.values())
    for name in ("minimax", "cv3", "seedtts", "LibriSpeech", "eval_"):
        assert name not in paths


def test_the_run_starts_from_scratch_and_trains_every_weight():
    cfg = load()
    assert cfg.model_weight_path is None
    assert cfg.dep_former_name is None and cfg.dep_former_weight_path is None
    assert list(cfg.freeze) == []
    # the vocabulary of the multilingual stores
    assert cfg.model.phone_root_vocab_size == 162
    assert list(cfg.model.phone_attr_vocab_sizes) == [4, 2, 5, 2, 18, 17]
