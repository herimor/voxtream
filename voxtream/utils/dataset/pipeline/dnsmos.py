"""
DNSMOS of the clips of a protocol, measured on the audio the pipeline would keep:

    python -m voxtream.utils.dataset.pipeline.dnsmos -m shortlist.parquet -a audio \
        --audio-suffix .flac -o dnsmos.parquet --gpu 0 --workers 9

A clip is decoded, mixed down and resampled to 24 kHz, its edges and long pauses are
trimmed by the voice activity detector and its loudness is set to -23 LUFS - the first
steps of `utterance_pipeline.py`, with the same settings - and DNSMOS P.835 is computed
on the result at 16 kHz. The output has a row per clip of the protocol, in its order:

    path  status  dnsmos_ovr  dnsmos_sig  dnsmos_bak  duration

`status` is `ok`, or why there is no score: `unreadable`, `vad_error`, `no_speech`,
`unmeasurable_loudness` (the reasons the pipeline drops a clip for). `duration` is that
of the trimmed audio.

DNSMOS P.835 is the model of the Deep Noise Suppression challenge
(`sig_bak_ovr.onnx`, github.com/microsoft/DNS-Challenge, MIT), applied the way its
script `dnsmos_local.py` does: on windows of 9.01 s every second, a shorter clip
repeated to fill one, the raw outputs mapped by the polynomials of the script and
averaged over the windows. `ovr` is the overall quality, `sig` that of the speech,
`bak` that of the background, each on the scale of a mean opinion score, 1 to 5.

The model is a small convolutional network, and onnxruntime runs it on one CPU thread
at about a window a second, which is hours for a hundred hours of audio. So it is run
in PyTorch, on the GPU of the run: `load_model` reads the weights out of the ONNX file
(`read_initializers`, a reader of the few protobuf fields that hold them - there is no
`onnx` package in the environment) into `Estimator`, the same network. The clips are
prepared by `--workers` processes and scored on the GPU as they come. The file is
downloaded once, to `~/.cache/voxtream/dnsmos`, and checked against its hash.
"""

import argparse
import hashlib
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

MODEL_URL = "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
MODEL_SHA256 = "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"
CACHE = Path.home() / ".cache" / "voxtream" / "dnsmos"
DNSMOS_SR = 16000
WINDOW = int(9.01 * DNSMOS_SR)  # samples the model takes
FRAME, HOP = 320, 160  # of its spectrogram
BATCH = 32  # windows at a time on the GPU
# raw output -> mean opinion score, as in dnsmos_local.py of the challenge
POLY_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
POLY_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
POLY_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])

SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("status", pa.string()),
        ("dnsmos_ovr", pa.float32()),
        ("dnsmos_sig", pa.float32()),
        ("dnsmos_bak", pa.float32()),
        ("duration", pa.float32()),
    ]
)


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------


def model_path() -> Path:
    """The model file, downloaded on first use and checked."""
    path = CACHE / "sig_bak_ovr.onnx"
    if not path.exists():
        import requests

        CACHE.mkdir(parents=True, exist_ok=True)
        response = requests.get(MODEL_URL, timeout=120)
        response.raise_for_status()
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_bytes(response.content)
        tmp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        raise SystemExit(f"{path} is not the DNSMOS model (sha256 {digest}); delete it")
    return path


def _varint(data: bytes, pos: int) -> Tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def _fields(data: bytes) -> Iterator[Tuple[int, int, Any]]:
    """The fields of a protobuf message: (number, wire type, value)."""
    pos = 0
    while pos < len(data):
        key, pos = _varint(data, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(data, pos)
        elif wire == 1:
            value, pos = data[pos : pos + 8], pos + 8
        elif wire == 2:
            size, pos = _varint(data, pos)
            value, pos = data[pos : pos + size], pos + size
        elif wire == 5:
            value, pos = data[pos : pos + 4], pos + 4
        else:
            raise ValueError(f"protobuf wire type {wire}")
        yield number, wire, value


def read_initializers(data: bytes) -> Dict[str, np.ndarray]:
    """
    The float tensors stored in an ONNX model, by name: the weights of the network.

    ModelProto.graph is field 7, GraphProto.initializer field 5, and of a TensorProto
    `dims` is field 1, `data_type` 2 (1 is float32), `float_data` 4, `name` 8 and
    `raw_data` 9.
    """
    tensors: Dict[str, np.ndarray] = {}
    for number, wire, graph in _fields(data):
        if number != 7 or wire != 2:
            continue
        for number, wire, tensor in _fields(graph):
            if number != 5 or wire != 2:
                continue
            dims: List[int] = []
            dtype, name, raw, floats = 0, "", b"", b""
            for number, wire, value in _fields(tensor):
                if number == 1 and wire == 0:
                    dims.append(value)
                elif number == 1 and wire == 2:  # packed
                    pos = 0
                    while pos < len(value):
                        dim, pos = _varint(value, pos)
                        dims.append(dim)
                elif number == 2:
                    dtype = value
                elif number == 4:
                    floats += bytes(value)
                elif number == 8:
                    name = bytes(value).decode("utf8")
                elif number == 9:
                    raw = bytes(value)
            if dtype == 1:
                array = np.frombuffer(raw or floats, dtype="<f4")
                tensors[name] = array.reshape(dims).copy()
    return tensors


class Estimator(torch.nn.Module):
    """
    The network of `sig_bak_ovr.onnx`: windows of 9.01 s at 16 kHz -> (sig, bak, ovr),
    raw. A log power spectrogram (frames of 320 samples every 160, 161 bins), seven
    3x3 convolutions with three poolings, a maximum over time and frequency, and three
    dense layers.
    """

    def __init__(self, weights: Dict[str, np.ndarray]) -> None:
        super().__init__()

        def tensor(name: str) -> torch.Tensor:
            return torch.from_numpy(weights[name])

        self.register_buffer("real", tensor("time2freq/stft-real/kernel:0")[:, :, 0])
        self.register_buffer("imag", tensor("time2freq/stft-imag/kernel:0")[:, :, 0])
        prefix = "mos_estimator_logpow/"
        self.power = float(weights[prefix + "pow/y:0"])
        self.floor = float(weights[prefix + "Maximum/x:0"])
        self.scale = float(weights[prefix + "truediv/y:0"])
        self.convs = torch.nn.ModuleList()
        for k in range(7):
            name = "conv2d" if k == 0 else f"conv2d_{k}"
            kernel = tensor(f"{name}/kernel:0")
            conv = torch.nn.Conv2d(kernel.shape[1], kernel.shape[0], 3, padding=1)
            conv.weight.data.copy_(kernel)
            conv.bias.data.copy_(tensor(f"{name}/bias:0"))
            self.convs.append(conv)
        self.dense = torch.nn.ModuleList()
        for name in ("dense", "dense_1", "dense_3"):
            matrix = tensor(f"{prefix}{name}/MatMul/ReadVariableOp/resource:0")
            layer = torch.nn.Linear(matrix.shape[0], matrix.shape[1])
            layer.weight.data.copy_(matrix.T)
            layer.bias.data.copy_(
                tensor(f"{prefix}{name}/BiasAdd/ReadVariableOp/resource:0")
            )
            self.dense.append(layer)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        frames = audio.unfold(1, FRAME, HOP)  # [N, 900, 320]
        real, imag = frames @ self.real.T, frames @ self.imag.T
        power = torch.sqrt(real * real + imag * imag) ** self.power
        x = torch.log(power.clamp(min=self.floor)) / self.scale
        x = x.unsqueeze(1)  # [N, 1, time, frequency]
        for k, conv in enumerate(self.convs):
            x = torch.relu(conv(x))
            if k in (3, 4, 5):
                x = torch.nn.functional.max_pool2d(x, 2)
        x = x.amax(dim=(2, 3))
        x = torch.relu(self.dense[0](x))
        x = torch.relu(self.dense[1](x))
        return self.dense[2](x)


def load_model(device: torch.device) -> Estimator:
    weights = read_initializers(model_path().read_bytes())
    return Estimator(weights).eval().to(device)


def windows(audio: np.ndarray) -> np.ndarray:
    """The windows of 9.01 s the model sees: one every second, a short clip repeated."""
    if len(audio) < WINDOW:
        audio = np.tile(audio, int(np.ceil(WINDOW / max(len(audio), 1))))
    hops = int(np.floor(len(audio) / DNSMOS_SR) - WINDOW / DNSMOS_SR) + 1
    starts = [hop * DNSMOS_SR for hop in range(max(hops, 1))]
    return np.stack([audio[s : s + WINDOW] for s in starts]).astype(np.float32)


@torch.no_grad()
def raw_scores(model: Estimator, batch: torch.Tensor) -> np.ndarray:
    """(sig, bak, ovr), raw, of windows; `BATCH` at a time."""
    device = next(model.parameters()).device
    out = [
        model(batch[k : k + BATCH].to(device)).float().cpu()
        for k in range(0, len(batch), BATCH)
    ]
    return torch.cat(out).numpy()


def mean_opinion(raw: np.ndarray) -> Tuple[float, float, float]:
    """(ovr, sig, bak) of a clip from the raw outputs of its windows."""
    return (
        float(POLY_OVR(raw[:, 2]).mean()),
        float(POLY_SIG(raw[:, 0]).mean()),
        float(POLY_BAK(raw[:, 1]).mean()),
    )


def score(model: Estimator, audio: np.ndarray) -> Tuple[float, float, float]:
    """(ovr, sig, bak) of audio at 16 kHz."""
    return mean_opinion(raw_scores(model, torch.from_numpy(windows(audio))))


# ---------------------------------------------------------------------------
# the audio the pipeline would keep
# ---------------------------------------------------------------------------


class Prepared(torch.utils.data.Dataset):
    """The clips of a protocol as the model sees them: (row, status, seconds, windows)."""

    def __init__(self, paths: List[str], args: argparse.Namespace) -> None:
        self.paths = paths
        self.args = args
        self._trimmer: Any = None

    def __len__(self) -> int:
        return len(self.paths)

    def audio(self, path: str) -> Tuple[Optional[np.ndarray], str]:
        """The clip as `utterance_pipeline.py` has it before the models, at 24 kHz."""
        import soundfile as sf
        import torchaudio

        from voxtream.utils.dataset.audio import loudness_gain, measure_loudness
        from voxtream.utils.dataset.paths import audio_path
        from voxtream.utils.dataset.pipeline.utterance_pipeline import PEAK_CEILING, SR
        from voxtream.utils.dataset.pipeline.vad import SilenceTrimmer, TrimConfig

        args = self.args
        try:
            audio, sr = sf.read(
                audio_path(path, args.audio_dir, args.audio_suffix),
                dtype="float32",
                always_2d=True,
            )
            audio = audio.mean(axis=1)
            if sr != SR:
                audio = torchaudio.functional.resample(
                    torch.from_numpy(audio), sr, SR
                ).numpy()
        except Exception:
            return None, "unreadable"
        if self._trimmer is None:  # the VAD session is not safe to share across a fork
            self._trimmer = SilenceTrimmer(
                TrimConfig(
                    max_pause=args.max_pause,
                    edge=args.edge,
                    threshold=args.vad_threshold,
                )
            )
        try:
            audio, _ = self._trimmer(audio, SR)
        except Exception:
            return None, "vad_error"
        if audio is None:
            return None, "no_speech"
        loudness = measure_loudness(audio, SR)
        if loudness is None:
            return None, "unmeasurable_loudness"
        audio = audio * np.float32(loudness_gain(loudness, args.lufs))
        peak = float(np.abs(audio).max())
        if peak > PEAK_CEILING:
            audio = audio * np.float32(PEAK_CEILING / peak)
        return audio, "ok"

    def __getitem__(self, i: int) -> Tuple[int, str, float, torch.Tensor]:
        import torchaudio

        from voxtream.utils.dataset.pipeline.utterance_pipeline import SR

        audio, status = self.audio(self.paths[i])
        if audio is None:
            return i, status, 0.0, torch.zeros(0, WINDOW)
        audio16 = torchaudio.functional.resample(
            torch.from_numpy(audio), SR, DNSMOS_SR
        ).numpy()
        return i, status, len(audio) / SR, torch.from_numpy(windows(audio16))


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def measure(
    paths: List[str], args: argparse.Namespace, device: torch.device
) -> List[Dict[str, Any]]:
    """A row of the output for every path, in their order."""
    model = load_model(device)
    loader = torch.utils.data.DataLoader(
        Prepared(paths, args),
        batch_size=None,
        shuffle=False,
        num_workers=args.workers,
        prefetch_factor=4 if args.workers else None,
    )
    rows: List[Optional[Dict[str, Any]]] = [None] * len(paths)
    t0, seconds = time.perf_counter(), 0.0
    for n, (i, status, duration, batch) in enumerate(loader, 1):
        row: Dict[str, Any] = {
            "path": paths[i],
            "status": status,
            "dnsmos_ovr": None,
            "dnsmos_sig": None,
            "dnsmos_bak": None,
            "duration": float(duration) if status == "ok" else None,
        }
        if status == "ok":
            ovr, sig, bak = mean_opinion(raw_scores(model, batch))
            row.update(dnsmos_ovr=ovr, dnsmos_sig=sig, dnsmos_bak=bak)
            seconds += float(duration)
        rows[int(i)] = row
        if n % 5000 == 0 or n == len(paths):
            speed = seconds / max(time.perf_counter() - t0, 1e-9)
            log(f"  {n:,}/{len(paths):,} clips, {seconds / 3600:.1f} h, {speed:.0f}xRT")
    return [row for row in rows if row is not None]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-m", "--meta-path", required=True, help="protocol parquet")
    p.add_argument("-a", "--audio-dir", required=True, help="`{audio_dir}/{path}`")
    p.add_argument("--audio-suffix", default=".wav")
    p.add_argument("-o", "--out-path", required=True, help="parquet of the scores")
    p.add_argument(
        "--gpu", type=int, default=0, help="GPU of the model; -1 for the CPU"
    )
    p.add_argument(
        "--workers", type=int, default=9, help="processes that prepare clips"
    )
    # the settings of utterance_pipeline.py
    p.add_argument("--lufs", type=float, default=-23.0)
    p.add_argument("--max-pause", type=float, default=1.0)
    p.add_argument("--edge", type=float, default=0.2)
    p.add_argument("--vad-threshold", type=float, default=0.35)
    args = p.parse_args()

    torch.set_num_threads(1)
    paths: List[str] = pq.read_table(args.meta_path, columns=["path"])[0].to_pylist()
    device = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 else "cpu")
    log(f"dnsmos: {len(paths):,} clips on {device}, {args.workers} workers")
    t0 = time.perf_counter()
    rows = measure(paths, args, device)
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    out = Path(args.out_path)
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out)
    scored = [r["dnsmos_ovr"] for r in rows if r["status"] == "ok"]
    reasons: Dict[str, int] = {}
    for r in rows:
        if r["status"] != "ok":
            reasons[r["status"]] = reasons.get(r["status"], 0) + 1
    mean = float(np.mean(scored)) if scored else 0.0
    log(
        f"dnsmos: {len(scored):,} of {len(rows):,} clips scored, mean OVRL {mean:.2f}; "
        f"without a score: {reasons or 'none'}; "
        f"{(time.perf_counter() - t0) / 60:.1f} min"
    )


if __name__ == "__main__":
    main()
