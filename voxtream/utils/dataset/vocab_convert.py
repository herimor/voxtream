"""
From one phoneme vocabulary to another: the tokens of a store, and the phoneme
embeddings of a checkpoint.

The English stores (Emilia, HiFiTTS-2) and the VoXtream2.5 checkpoint have the
vocabulary of English alone: 57 roots and five streams. The multilingual stores have
the extended one: more roots, a Russian stress mark, and a tone and a mark stream. A
root token is a place in the vocabulary, so the two cannot be mixed as they are.

`TokenRemap` rewrites tokens of a store for another vocabulary, by what they stand for:
a root goes through `PhonemeVocab.row` of the target, so "n̩" of the English vocabulary
becomes "n" with the mark "syllabic" where the target splits marks off; stress, tone and
mark tokens go by their names. `AlignedDataset` does it for every crop of a store whose
vocabulary is not the one the model trains on (`dataset.phoneme_vocab`).

`convert_state_dict` lays the phoneme embeddings of a checkpoint out for the target
vocabulary, so that every phoneme the checkpoint knows is embedded as in it:

  - a root keeps its row; a root the target splits ("n̩") gives its difference from the
    root that is left to the mark it carries, so their sum is the row of the checkpoint;
  - the stress, length, punctuation and end-of-word tokens keep their rows;
  - a root the checkpoint does not know is drawn around the roots it does (their mean
    and spread in every dimension), so it starts as a plausible phoneme, not as noise
    of another scale;
  - a stress mark it does not know (the Russian one) starts as the primary stress;
  - the tones and the other marks start at zero, as the attribute streams of a new
    model do, and so do the language embeddings.

    python -m voxtream.utils.dataset.vocab_convert \\
        --weights model.safetensors --mog-input-proj mog_input_proj.safetensors \\
        --source-vocab phoneme_vocab.json \\
        --target-vocab STORES/cml-tts/de/phoneme_vocab.json \\
        --model-config configs/train_multilingual.yaml -o model_multilingual.safetensors

`--model-config` is a training config (its `model` section) or the `config.json` of a
model: it gives the number of languages, and the vocabulary sizes are checked against
it. The output loads into that model with `model_weight_path`.

`--mog-input-proj` is the latent input projection of a release that keeps it in a file
of its own (`save_mog_input_proj`): a model config with `mog_input_codebooks` needs
its tensors among the weights, so they are added to the output.

For a model config with `mog_input_prompt` the codebooks of the latent input have no
embeddings (`drop_latent_embeddings`): their rows leave `audio_embeddings`, and what
their padding and unknown tokens added to a frame is kept as the two vectors of
`mog_input_special`, so a padding frame and a masked prompt enter the temporal
transformer as in the checkpoint. The frames of a prompt do not: they take the projection.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from voxtream.utils.dataset.phoneme_vocab import (
    EOW,
    MARK,
    NUM_ROOT_SPECIAL,
    PREFIX,
    PUNCT,
    ROOT,
    ROOT_UNK,
    SUFFIX,
    TONE,
    PhonemeVocab,
)

AUDIO_KEY = "audio_embeddings.weight"
SPECIAL_KEY = "mog_input_special.weight"
ROOT_KEY = "phone_embeddings.weight"
ATTR_KEY = "phone_attr_embeddings.weight"
LANG_KEY = "lang_embeddings.weight"


def same_vocab(a: PhonemeVocab, b: PhonemeVocab) -> bool:
    return (
        a.roots == b.roots
        and a.stress == b.stress
        and a.tones == b.tones
        and a.marks == b.marks
    )


def _by_name(source: Dict[str, int], target: Dict[str, int]) -> np.ndarray:
    """Token of `target` for every token of `source`, 0 (PAD) for a name it lacks."""
    table = np.zeros(1 + len(source), dtype=np.int64)
    for name, token in source.items():
        table[token] = target.get(name, 0)
    return table


class TokenRemap:
    """Tokens of the vocabulary `source` as tokens of `target`."""

    def __init__(self, source: PhonemeVocab, target: PhonemeVocab) -> None:
        self.source, self.target = source, target
        # what the target makes of every root: its root, and what it takes off it
        self.roots = np.zeros(
            (source.root_vocab_size, target.num_streams), dtype=np.int64
        )
        self.roots[:NUM_ROOT_SPECIAL, ROOT] = np.arange(NUM_ROOT_SPECIAL)
        for i, root in enumerate(source.roots):
            self.roots[NUM_ROOT_SPECIAL + i] = target.row(root)
        self.unknown: List[str] = [
            root
            for i, root in enumerate(source.roots)
            if self.roots[NUM_ROOT_SPECIAL + i, ROOT] == ROOT_UNK
        ]
        self.stress = _by_name(source.stress, target.stress)
        self.tones = self.marks = None
        if source.extended and target.extended:
            self.tones = _by_name(source.tone_to_id, target.tone_to_id)
            self.marks = _by_name(source.mark_to_id, target.mark_to_id)

    def __call__(self, tokens: np.ndarray) -> np.ndarray:
        """
        Args:
            tokens: [n, streams of the source]

        Returns:
            [n, streams of the target], int64
        """
        tokens = np.asarray(tokens, dtype=np.int64)
        out = self.roots[tokens[:, ROOT]]  # a copy: the index is an array
        # a phoneme the target does not know has nothing on it, as `PhonemeVocab.row`
        # leaves it; one that was unknown before is kept as it is
        lost = (out[:, ROOT] == ROOT_UNK) & (tokens[:, ROOT] >= NUM_ROOT_SPECIAL)
        known = ~lost[:, None]
        own = np.zeros_like(out)
        own[:, PREFIX] = self.stress[tokens[:, PREFIX]]
        own[:, SUFFIX] = tokens[:, SUFFIX]
        if self.tones is not None:
            own[:, TONE] = self.tones[tokens[:, TONE]]
            own[:, MARK] = self.marks[tokens[:, MARK]]
        # what the phoneme carried itself goes before what its root was split into
        out = np.where(known & (own > 0), own, out)
        out[:, PUNCT] = tokens[:, PUNCT]
        out[:, EOW] = tokens[:, EOW]
        return out


def _offsets(vocab: PhonemeVocab) -> np.ndarray:
    """First row of every attribute stream in the attribute table."""
    sizes = vocab.vocab_sizes[1:]
    return np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)


def convert_state_dict(
    state: Dict[str, torch.Tensor],
    source: PhonemeVocab,
    target: PhonemeVocab,
    num_languages: int = 0,
    seed: int = 0,
) -> tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """
    The weights of a model of the vocabulary `source` for one of `target`, see the
    module docstring.

    Args:
        state: weights of the model, as `load_model_weights` returns them
        num_languages: languages of the new model; 0 leaves it without the embedding

    Returns:
        the new weights (a copy; every other tensor is the one given), and what was
        done: `roots_kept`, `roots_new`, `roots_split`, `roots_lost`, `attributes_new`
    """
    old_root, old_attr = state[ROOT_KEY].float(), state[ATTR_KEY].float()
    if old_root.size(0) != source.root_vocab_size or old_attr.size(0) != sum(
        source.vocab_sizes[1:]
    ):
        raise ValueError(
            f"the weights hold {old_root.size(0)} roots and {old_attr.size(0)} "
            f"attribute tokens, the source vocabulary {list(source.vocab_sizes)}"
        )
    remap = TokenRemap(source, target)
    dim = old_root.size(1)
    src_off, tgt_off = _offsets(source), _offsets(target)

    # roots: around the known ones until one takes the row
    known = old_root[NUM_ROOT_SPECIAL:]
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(target.root_vocab_size, dim, generator=generator)
    new_root = known.mean(0) + known.std(0) * noise
    new_root[:NUM_ROOT_SPECIAL] = old_root[:NUM_ROOT_SPECIAL]
    new_attr = torch.zeros(sum(target.vocab_sizes[1:]), dim)
    set_attr = set()

    def copy_attr(stream: int, src_token: int, tgt_token: int) -> None:
        row = tgt_off[stream - 1] + tgt_token
        new_attr[row] = old_attr[src_off[stream - 1] + src_token]
        set_attr.add(int(row))

    for stream in (PREFIX, SUFFIX, PUNCT, EOW):
        copy_attr(stream, 0, 0)  # PAD: what a phoneme without the attribute adds
    for token in range(1, source.vocab_sizes[PREFIX]):
        if remap.stress[token]:
            copy_attr(PREFIX, token, int(remap.stress[token]))
    for stream in (SUFFIX, PUNCT, EOW):
        for token in range(1, source.vocab_sizes[stream]):
            copy_attr(stream, token, token)
    if remap.tones is not None:
        for stream, table in ((TONE, remap.tones), (MARK, remap.marks)):
            copy_attr(stream, 0, 0)
            for token in range(1, len(table)):
                if table[token]:
                    copy_attr(stream, token, int(table[token]))

    kept, split, lost = [], [], []
    taken = set(range(NUM_ROOT_SPECIAL))
    rows = remap.roots[NUM_ROOT_SPECIAL:]
    plain = ~(rows[:, 1:] > 0).any(axis=1)
    for i in np.flatnonzero(plain):  # the roots that stay roots, first
        root = int(rows[i, ROOT])
        if root == ROOT_UNK:
            lost.append(source.roots[i])
            continue
        new_root[root] = old_root[NUM_ROOT_SPECIAL + i]
        taken.add(root)
        kept.append(source.roots[i])
    for i in np.flatnonzero(~plain):
        # a root the target splits: what it carries gets its difference from the root
        # that is left, if that is a root of the source and one token carries it all
        root = int(rows[i, ROOT])
        streams = np.flatnonzero(rows[i, 1:] > 0) + 1
        row = tgt_off[streams[0] - 1] + rows[i, streams[0]]
        if len(streams) != 1 or root not in taken or int(row) in set_attr:
            lost.append(source.roots[i])
            continue
        new_attr[row] = old_root[NUM_ROOT_SPECIAL + i] - new_root[root]
        set_attr.add(int(row))
        split.append(source.roots[i])

    # a stress mark the checkpoint does not know starts as its primary stress
    primary = source.stress.get("ˈ")
    new_stress = []
    for mark, token in target.stress.items():
        row = int(tgt_off[PREFIX - 1] + token)
        if row not in set_attr and primary is not None:
            new_attr[row] = old_attr[src_off[PREFIX - 1] + primary]
            set_attr.add(row)
            new_stress.append(mark)

    out = dict(state)
    out[ROOT_KEY] = new_root.to(state[ROOT_KEY].dtype)
    out[ATTR_KEY] = new_attr.to(state[ATTR_KEY].dtype)
    if num_languages:
        out[LANG_KEY] = torch.zeros(num_languages + 1, dim, dtype=state[ROOT_KEY].dtype)
    report = {
        "roots_kept": kept,
        "roots_split": split,
        "roots_lost": lost,
        "roots_new": [r for r, i in target.root_to_id.items() if i not in taken],
        "stress_from_primary": new_stress,
        "attribute_rows_zero": int(len(new_attr) - len(set_attr)),
    }
    return out, report


def drop_latent_embeddings(
    state: Dict[str, torch.Tensor], model: dict
) -> Dict[str, torch.Tensor]:
    """
    The weights of a model that embeds every codebook for one with `mog_input_prompt`,
    whose codebooks of the latent input have no embeddings.

    Args:
        state: weights with `audio_embeddings` of all codebooks
        model: the model config: `num_codebooks`, `mog_input_codebooks`,
            `audio_vocab_size` and `mog_codebook_size`

    Returns:
        a copy with `audio_embeddings` of the codebooks before the latent input and
        `mog_input_special`: per special token (unknown, padding), the sum of its
        embeddings over the codebooks that are dropped
    """
    vocab, codebooks = model["audio_vocab_size"], model["num_codebooks"]
    kept = codebooks - model["mog_input_codebooks"]
    table = state[AUDIO_KEY]
    if table.size(0) != vocab * codebooks:
        raise ValueError(
            f"the weights embed {table.size(0) // vocab} codebooks, the model config "
            f"has {codebooks}"
        )
    table = table.view(codebooks, vocab, -1)
    out = dict(state)
    out[AUDIO_KEY] = table[:kept].reshape(kept * vocab, -1).clone()
    special = table[kept:, model.get("mog_codebook_size", 2048) :].float().sum(dim=0)
    out[SPECIAL_KEY] = special.to(table.dtype)
    return out


def model_section(path: Path) -> dict:
    """The model config of a training config (.yaml) or of a model (`config.json`)."""
    if Path(path).suffix in (".yaml", ".yml"):
        from omegaconf import OmegaConf

        return OmegaConf.to_container(OmegaConf.load(path).model, resolve=False)
    with open(path) as f:
        return json.load(f)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="weights of the model: safetensors or a Lightning checkpoint",
    )
    parser.add_argument("--source-vocab", type=Path, required=True)
    parser.add_argument("--target-vocab", type=Path, required=True)
    parser.add_argument(
        "--model-config",
        type=Path,
        required=True,
        help="training config or config.json of the new model",
    )
    parser.add_argument(
        "--mog-input-proj",
        type=Path,
        help="latent input projection kept in a file of its own, added to the output",
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    from safetensors.torch import save_file

    from voxtream.utils.model import (
        MOG_INPUT_PROJ_PREFIX,
        load_model_weights,
        load_mog_input_proj,
    )

    source = PhonemeVocab.load(args.source_vocab)
    target = PhonemeVocab.load(args.target_vocab)
    model = model_section(args.model_config)
    sizes = [model["phone_root_vocab_size"], *model["phone_attr_vocab_sizes"]]
    if sizes != list(target.vocab_sizes):
        raise SystemExit(
            f"the model config has the vocabulary sizes {sizes}, "
            f"{args.target_vocab} has {list(target.vocab_sizes)}"
        )
    languages = model.get("languages") or []

    weights = load_model_weights(str(args.weights))
    wanted = int(model.get("mog_input_codebooks") or 0)
    if args.mog_input_proj is not None:
        codebooks, projection = load_mog_input_proj(str(args.mog_input_proj))
        if codebooks != wanted:
            raise SystemExit(
                f"{args.mog_input_proj} is a projection of {codebooks} codebooks, the "
                f"model config has mog_input_codebooks {wanted}"
            )
        weights.update(projection)
    held = any(key.startswith(MOG_INPUT_PROJ_PREFIX) for key in weights)
    if bool(wanted) != held:
        raise SystemExit(
            f"the model config has mog_input_codebooks {wanted}, but the weights hold "
            + ("a latent input projection" if held else "no latent input projection")
            + (": give its file with --mog-input-proj" if wanted else "")
        )

    state, report = convert_state_dict(
        weights,
        source,
        target,
        num_languages=len(languages),
        seed=args.seed,
    )
    if model.get("mog_input_prompt"):
        state = drop_latent_embeddings(state, model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(args.output))

    print(f"{len(report['roots_kept'])} roots keep their embedding")
    for key, text in (
        ("roots_split", "split, their embedding kept as root + mark"),
        ("roots_lost", "NOT carried over (no place in the target)"),
        ("roots_new", "new roots, drawn around the known ones"),
        ("stress_from_primary", "stress marks started from the primary stress"),
    ):
        if report[key]:
            print(f"{len(report[key])} {text}: {' '.join(report[key])}")
    print(f"{report['attribute_rows_zero']} attribute rows start at zero")
    if languages:
        print(f"{len(languages)} languages and the unknown one start at zero")
    if wanted:
        print(f"latent input projection of {wanted} codebooks included")
    if model.get("mog_input_prompt"):
        print(
            f"embeddings of the last {wanted} codebooks dropped; their padding and "
            "unknown tokens kept as mog_input_special"
        )
    print(f"written to {args.output}")


if __name__ == "__main__":
    main()
