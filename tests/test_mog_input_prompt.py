"""`mog_input_prompt`: the codebooks of the latent input have no embeddings, the
acoustic prompt takes the projection of their latent as every other frame does."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.test_mog import _tiny_config, _tiny_model
from voxtream.model import Model
from voxtream.utils.dataset.vocab_convert import drop_latent_embeddings

# 6 codebooks: semantic, 2 AR, 1 + 2 of the MoG step, the last 2 as the latent input
SIZES = dict(num_codebooks=6, mog_input_codebooks=2)
UNK, PAD = 16, 17


def models():
    """A model that embeds every codebook, and the same weights without the
    embeddings of the latent input."""
    old = _tiny_model(**SIZES)
    with torch.no_grad():
        old.mog_input_proj.weight.normal_()
        old.mog_input_proj.bias.normal_()
    new = _tiny_model(**SIZES, mog_input_prompt=True)
    config = dict(vars(new.config))
    new.load_state_dict(drop_latent_embeddings(old.state_dict(), config))
    return old, new


def audio_tokens(frames=10, batch_size=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    audio = torch.randint(0, 16, (batch_size, 6, frames), generator=g)
    audio[:, :, 0] = PAD  # the padding frame
    audio[:, 1:, 1] = PAD  # the delay of the acoustic codebooks
    return audio


def test_the_model_has_no_embeddings_for_the_latent_codebooks():
    old, new = models()
    assert old.audio_embeddings.weight.shape == (6 * 18, 32)
    assert new.audio_embeddings.weight.shape == (4 * 18, 32)
    assert new.mog_input_special.weight.shape == (2, 32)  # unknown, padding
    assert old.mog_input_special is None
    table = old.audio_embeddings.weight.view(6, 18, 32)
    torch.testing.assert_close(new.audio_embeddings.weight.view(4, 18, 32), table[:4])
    torch.testing.assert_close(
        new.mog_input_special.weight, table[4:, [UNK, PAD]].sum(0)
    )
    assert new._embed_audio_tokens(audio_tokens()).shape == (2, 4, 10, 32)
    fresh = Model(_tiny_config(**SIZES, mog_input_prompt=True))
    assert not fresh.mog_input_special.weight.any()  # starts at zero, as the projection


def test_it_needs_the_projection_in_every_sample():
    with pytest.raises(ValueError, match="mog_input_codebooks and mog_input_prob"):
        Model(_tiny_config(num_codebooks=6, mog_input_prompt=True))
    with pytest.raises(ValueError, match="mog_input_codebooks and mog_input_prob"):
        Model(_tiny_config(**SIZES, mog_input_prob=0.5, mog_input_prompt=True))
    old, _ = models()
    state = {k: v for k, v in old.state_dict().items()}
    state["audio_embeddings.weight"] = state["audio_embeddings.weight"][:36]
    with pytest.raises(ValueError, match="embed 2 codebooks"):
        drop_latent_embeddings(state, dict(vars(old.config)))


@pytest.mark.parametrize("training", [True, False])
def test_every_frame_takes_the_projection_and_a_special_one_its_vector(training):
    old, new = models()
    new.train(training)
    audio = audio_tokens()
    audio[1, :, 2:5] = UNK  # a masked prompt
    out = new._audio_input(new._embed_audio_tokens(audio), audio, torch.tensor([4, 4]))

    head = old._embed_audio_tokens(audio)[:, :4].sum(1)
    cb = new.mog_codebooks
    latent = cb[3][audio[:, 4].clamp_max(15)] + cb[4][audio[:, 5].clamp_max(15)]
    proj = new.mog_input_proj(latent)
    special = new.mog_input_special.weight
    # sample 0: padding, padding, then the latent in the prompt and after it alike
    torch.testing.assert_close(out[0, :2], head[0, :2] + special[1])
    torch.testing.assert_close(out[0, 2:], head[0, 2:] + proj[0, 2:])
    # sample 1: its prompt is masked
    torch.testing.assert_close(out[1, 2:5], head[1, 2:5] + special[0])
    torch.testing.assert_close(out[1, 5:], head[1, 5:] + proj[1, 5:])


def test_frames_after_the_prompt_enter_as_in_the_model_with_embeddings():
    """What changes is the prompt: with no prompt at all, and with a masked one, the
    two models read the same input."""
    old, new = models()
    old.train(), new.train()
    audio = audio_tokens(frames=12)
    phone_emb = torch.randn(2, 11, 32)
    for prompt_lens, mask in ((torch.tensor([0, 0]), None), (torch.tensor([5, 5]), 5)):
        tokens = audio.clone()
        if mask is not None:
            tokens[:, :, 2 : 2 + mask] = UNK
        a = old.forward_temp_former(phone_emb, tokens, prompt_lens=prompt_lens)
        b = new.forward_temp_former(phone_emb, tokens, prompt_lens=prompt_lens)
        # padding and masked frames: the sums of their embeddings, kept as vectors
        torch.testing.assert_close(a[0], b[0], atol=1e-5, rtol=1e-5)
    # an unmasked prompt is read otherwise: its embeddings against the projection
    a = old.forward_temp_former(phone_emb, audio, prompt_lens=torch.tensor([6, 6]))
    b = new.forward_temp_former(phone_emb, audio, prompt_lens=torch.tensor([6, 6]))
    assert not torch.allclose(a[0], b[0], atol=1e-3)


def test_training_step_and_loss():
    _, new = models()
    new.train()
    audio = audio_tokens(frames=13)
    phone_tokens = torch.randint(0, 2, (2, 9, 5))
    emb_idx = torch.randint(0, 9, (2, 12, 2)).sort(1)[0]
    logits, audio_out, rand_idx = new(
        phone_tokens, emb_idx, audio, prompt_lens=torch.tensor([4, 6])
    )
    losses = new.mog_loss(audio_out, audio[:, 1:, 1:][..., rand_idx])
    (logits.float().mean() + losses["loss"]).backward()
    assert new.mog_input_proj.weight.grad.abs().sum() > 0
    assert new.mog_input_special.weight.grad[1].abs().sum() > 0  # the padding frames


def test_the_generator_reads_the_prompt_through_the_projection():
    old, new = models()
    new.eval()
    new.setup_caches(max_batch_size=2, dtype=torch.float32)
    config = SimpleNamespace(
        temperature=0.9,
        top_p=0.9,
        topk=5,
        cfg_ac_gamma=2.0,
        mog_cfg_gamma=1.5,
    )
    g = torch.Generator().manual_seed(1)
    phone_emb = torch.randn(2, 8, 32, generator=g)
    audio = audio_tokens(frames=8)
    audio[1, :, 2:] = UNK  # the unconditional row of classifier-free guidance
    new.reset_caches()

    def step(frames, tokens, pos):
        return new.generate_frame(
            config=config,
            phone_emb=phone_emb[:, frames],
            audio_tokens=tokens,
            input_pos=pos,
            spk_embeddings=torch.zeros(2, 32),
            cfg_gamma=1.5,
            spk_rate_weight=None,
            cur_spk_rate_cnt=None,
            target_spk_rate_cnt=None,
        )[0]

    with patch.object(new, "_temporal_step", wraps=new._temporal_step) as temporal:
        frame = step(slice(0, 6), audio[:, :, :6], torch.arange(6).unsqueeze(0))
        prompt_input = temporal.call_args.args[0]
        tokens = audio[:, :, :6]
        expected = phone_emb[:, :6] + new._audio_input(
            new._embed_audio_tokens(tokens), tokens
        )
        torch.testing.assert_close(prompt_input, expected, atol=1e-5, rtol=1e-5)
        # the conditional row: the latent of the prompt tokens, not their embeddings
        cb = new.mog_codebooks
        latent = cb[3][tokens[0, 4, 2:]] + cb[4][tokens[0, 5, 2:]]
        head = old._embed_audio_tokens(tokens)[0, :4, 2:].sum(0)
        torch.testing.assert_close(
            prompt_input[0, 2:],
            phone_emb[0, 2:6] + head + new.mog_input_proj(latent),
            atol=1e-5,
            rtol=1e-5,
        )

        # a frame of its own: the unquantized rest of the latent
        assert frame.shape == (1, 6) and not frame[:, 4:].any()
        latent_input = new._latent_input.clone()
        fed = frame.unsqueeze(2).repeat(2, 1, 1)
        step(slice(6, 7), fed, torch.tensor([[6]]))
        emb = new._embed_audio_tokens(fed)
        expected = phone_emb[:, 6:7] + emb.sum(1) + latent_input.unsqueeze(1)
        torch.testing.assert_close(
            temporal.call_args.args[0], expected, atol=1e-5, rtol=1e-5
        )


def test_the_generator_lays_release_weights_out_for_the_model_config(tmp_path):
    """Weights that embed every codebook are run with the projection in the prompt
    by a model config that asks for it; weights laid out already are left alone."""
    from safetensors.torch import save_file

    from voxtream.utils.generator.setup import load_generator_weights

    old, new = models()
    config = SimpleNamespace(mog_input_proj_name=None, mog_input_proj_path=None)
    for name, model in (("old", old), ("new", new)):
        save_file(model.state_dict(), str(tmp_path / f"{name}.safetensors"))

    expected = new.state_dict()
    for name in ("old", "new"):
        path = str(tmp_path / f"{name}.safetensors")
        loaded = load_generator_weights(config, path, new.config)
        assert set(loaded) == set(expected)
        for key, value in expected.items():
            assert torch.equal(loaded[key], value), (name, key)
    # the model config of the release, or none: the weights as they are
    path = str(tmp_path / "old.safetensors")
    for model_config in (None, old.config):
        loaded = load_generator_weights(config, path, model_config)
        assert loaded["audio_embeddings.weight"].shape == (
            old.audio_embeddings.weight.shape
        )
        assert "mog_input_special.weight" not in loaded
