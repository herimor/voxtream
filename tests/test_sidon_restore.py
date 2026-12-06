"""The Sidon step of the 16 kHz corpora: which clips are restored and what is written."""

import numpy as np
import soundfile as sf

from voxtream.utils.dataset.pipeline import sidon_restore as sr


def tone(path, seconds, rate, channels=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    wave = 0.1 * np.sin(np.arange(int(seconds * rate)) / 20)
    sf.write(path, np.stack([wave] * channels, axis=1), rate, subtype="PCM_16")


def model(samples, rate):
    """Stands in for Sidon: the same length of time at 48 kHz, as `SidonSE` gives it."""
    assert samples.ndim == 1 and samples.dtype == np.float32
    return np.full((1, int(len(samples) * 48000 / rate)), 0.5, dtype=np.float32), 48000


def test_the_clips_under_the_rate_are_restored_and_the_others_written_as_they_are(
    tmp_path,
):
    audio, out = tmp_path / "audio", tmp_path / "audio_sidon"
    tone(audio / "a" / "000000.wav", 0.5, 16000, channels=2)
    tone(audio / "a" / "000001.wav", 0.25, 24000)
    (audio / "a" / "000002.wav").write_bytes(b"not audio")
    paths = ["a/000000", "a/000001", "a/000002", "a/000003"]

    counts = sr.restore_all(paths, audio, ".wav", out, 24000, 2, model)

    assert counts == {
        "restored": 1,
        "as_they_are": 1,
        "unreadable": 2,
        "done_before": 0,
    }
    restored, rate = sf.read(out / "a" / "000000.flac")
    assert rate == 48000 and len(restored) == 24000 and restored.ndim == 1
    assert np.allclose(restored, 0.5, atol=1e-3)
    same, rate = sf.read(out / "a" / "000001.flac")
    assert rate == 24000 and len(same) == 6000 and abs(same).max() < 0.11
    assert not (out / "a" / "000002.flac").exists()

    # a second run has nothing to do, and needs no model
    again = sr.restore_all(paths[:2], audio, ".wav", out, 24000, 2, None)
    assert again["done_before"] == 2 and again["restored"] == 0


def test_without_a_rate_every_clip_is_restored(tmp_path):
    audio, out = tmp_path / "audio", tmp_path / "out"
    tone(audio / "x.flac", 0.2, 24000)
    counts = sr.restore_all(["x"], audio, ".flac", out, 0, 1, model)
    assert counts["restored"] == 1 and sf.info(out / "x.flac").samplerate == 48000
