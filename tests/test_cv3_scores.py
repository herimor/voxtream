import numpy as np
import pandas as pd
import pytest

from voxtream.utils.test import cv3_scores as cs

SR = cs.SR


def official_windows(audio):
    """The windows of ComputeScore.__call__ of CV3-Eval's dnsmos_local_wavscp.py, verbatim."""
    fs, INPUT_LENGTH = SR, 9.01
    len_samples = int(INPUT_LENGTH * fs)
    while len(audio) < len_samples:
        audio = np.append(audio, audio)
    num_hops = int(np.floor(len(audio) / fs) - INPUT_LENGTH) + 1
    hop_len_samples = fs
    out = []
    for idx in range(num_hops):
        audio_seg = audio[
            int(idx * hop_len_samples) : int((idx + INPUT_LENGTH) * hop_len_samples)
        ]
        if len(audio_seg) < len_samples:
            continue
        out.append(audio_seg)
    return out


@pytest.mark.parametrize("seconds", [0.7, 3.0, 4.0, 5.0, 9.01, 9.5, 10.02, 25.3, 61.0])
def test_dnsmos_windows_are_those_of_the_official_script(seconds):
    audio = np.random.default_rng(0).standard_normal(int(seconds * SR))
    expected = official_windows(audio)
    windows = cs.dnsmos_windows(audio)
    assert len(windows) == len(expected)
    for got, want in zip(windows, expected):
        np.testing.assert_array_equal(got, want.astype(np.float32))


def test_a_short_clip_is_doubled_not_tiled():
    # 4 s doubles to 16 s: 7 windows (tiling to 12 s would give 3)
    assert len(cs.dnsmos_windows(np.ones(4 * SR))) == 7


def test_directions_of_a_cross_lingual_subset():
    paths = pd.Series(["uttid_1", "uttid_200", "uttid_201", "uttid_600"])
    got = cs.directions("cross_lingual_zeroshot/to_ja", paths)
    assert list(got) == ["zh->ja", "zh->ja", "en->ja", "ko->ja"]
    assert set(cs.directions("zero_shot/zh", paths)) == {""}


def test_direction_summary_averages_the_files_of_a_direction(tmp_path):
    subset = "cross_lingual_zeroshot/to_en"
    paths = [f"uttid_{i}" for i in (1, 2, 201, 401)]
    protocol = pd.DataFrame(
        {
            "path": [f"{subset}/{p}" for p in paths],
            "subset": subset,
        }
    )
    scores_dir = tmp_path / subset
    scores_dir.mkdir(parents=True)
    pd.DataFrame({"path": paths, "spk_sim": [0.5, 0.7, 0.6, 0.8]}).to_csv(
        scores_dir / "spk_sim_eres2net.csv", index=None
    )
    pd.DataFrame({"path": paths, "p808_mos": [3.0, 4.0, 3.5, 3.9]}).to_csv(
        scores_dir / "dnsmos.csv", index=None
    )
    pd.DataFrame({"path": paths, "wer": [0.1, 0.0, 0.02, 0.04]}).to_csv(
        scores_dir / "wer_whisper.csv", index=None
    )
    summary = cs.direction_summary(protocol, tmp_path).set_index("direction")
    assert list(summary.index) == ["zh->en", "ja->en", "ko->en"]
    assert summary.loc["zh->en", "texts"] == 2
    assert summary.loc["zh->en", "spk_sim"] == pytest.approx(0.6)
    assert summary.loc["zh->en", "dnsmos"] == pytest.approx(3.5)
    assert summary.loc["zh->en", "error_rate"] == pytest.approx(5.0)
    assert (tmp_path / "summary_directions.csv").exists()


def test_scores_that_are_there_are_not_computed_again(tmp_path):
    (tmp_path / "spk_sim_eres2net.txt").write_text("SPK-SIM: 0.712")
    (tmp_path / "dnsmos.txt").write_text("DNSMOS: 3.73")
    meta = pd.DataFrame({"path": ["uttid_1"], "file_name": ["data/x/prompt_audio_1"]})
    # no models and no audio: a call that scored anything would fail
    assert cs.spk_sim_eres2net(meta, tmp_path / "none", tmp_path) == pytest.approx(
        0.712
    )
    assert cs.dnsmos(meta, tmp_path / "none", tmp_path) == pytest.approx(3.73)
