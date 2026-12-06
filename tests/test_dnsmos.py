import struct

import numpy as np
import pytest
import torch

from voxtream.utils.dataset.pipeline import dnsmos as dm


def varint(value):
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def field(number, wire, payload):
    """A protobuf field; a length-delimited one gets its length."""
    head = varint(number << 3 | wire)
    return head + (varint(len(payload)) + payload if wire == 2 else payload)


def tensor(name, array, raw=True, packed_dims=False):
    """A TensorProto of float32, its data in `raw_data` or in `float_data`."""
    array = np.asarray(array, dtype="<f4")
    if packed_dims:
        dims = field(1, 2, b"".join(varint(d) for d in array.shape))
    else:
        dims = b"".join(field(1, 0, varint(d)) for d in array.shape)
    data = field(9, 2, array.tobytes()) if raw else field(4, 2, array.tobytes())
    return dims + field(2, 0, varint(1)) + data + field(8, 2, name.encode())


def model(tensors):
    """A ModelProto with a graph of initializers, and fields a reader has to skip."""
    graph = field(1, 2, b"a node") + b"".join(field(5, 2, t) for t in tensors)
    graph += field(
        5, 2, field(1, 0, varint(2)) + field(2, 0, varint(7)) + field(8, 2, b"ints")
    )
    return field(1, 0, varint(7)) + field(2, 2, b"producer") + field(7, 2, graph)


def test_the_weights_are_read_out_of_an_onnx_file():
    kernel = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    data = model(
        [
            tensor("conv/kernel:0", kernel, raw=False),
            tensor("dense/bias:0", [0.5, -1.5], packed_dims=True),
            tensor("scale:0", np.float32(2.0)),
        ]
    )
    weights = dm.read_initializers(data)
    assert sorted(weights) == ["conv/kernel:0", "dense/bias:0", "scale:0"]
    assert np.array_equal(weights["conv/kernel:0"], kernel)
    assert weights["dense/bias:0"].tolist() == [0.5, -1.5]
    assert weights["scale:0"].shape == () and float(weights["scale:0"]) == 2.0
    # a fixed 32-bit and a fixed 64-bit field are skipped too
    extra = field(3, 5, struct.pack("<f", 1.0)) + field(4, 1, struct.pack("<d", 1.0))
    assert sorted(dm.read_initializers(extra + data)) == sorted(weights)


def test_the_windows_are_those_of_the_challenge_script():
    second = dm.DNSMOS_SR
    assert dm.WINDOW == 144160
    # a clip of 12.3 s: floor(12.3) - 9.01 -> 2, and one more
    clip = np.arange(int(12.3 * second), dtype=np.float32)
    out = dm.windows(clip)
    assert out.shape == (3, dm.WINDOW) and out.dtype == np.float32
    assert out[1][0] == second and out[2][-1] == 2 * second + dm.WINDOW - 1
    # a short clip is repeated until it fills a window
    short = np.arange(3 * second, dtype=np.float32)
    out = dm.windows(short)
    assert out.shape[1] == dm.WINDOW and out[0][3 * second] == 0.0
    assert dm.windows(np.zeros(int(9.5 * second), dtype=np.float32)).shape[0] == 1


def random_weights(seed=0):
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return (rng.standard_normal(shape) * 0.05).astype(np.float32)

    prefix = "mos_estimator_logpow/"
    weights = {
        "time2freq/stft-real/kernel:0": normal(161, 320, 1),
        "time2freq/stft-imag/kernel:0": normal(161, 320, 1),
        prefix + "pow/y:0": np.float32(2.0),
        prefix + "Maximum/x:0": np.float32(1e-12),
        prefix + "truediv/y:0": np.float32(2.3025851),
    }
    channels = [1, 128, 64, 64, 32, 32, 32, 64]
    for k in range(7):
        name = "conv2d" if k == 0 else f"conv2d_{k}"
        weights[f"{name}/kernel:0"] = normal(channels[k + 1], channels[k], 3, 3)
        weights[f"{name}/bias:0"] = normal(channels[k + 1])
    for name, (rows, cols) in {
        "dense": (64, 128),
        "dense_1": (128, 64),
        "dense_3": (64, 3),
    }.items():
        weights[f"{prefix}{name}/MatMul/ReadVariableOp/resource:0"] = normal(rows, cols)
        weights[f"{prefix}{name}/BiasAdd/ReadVariableOp/resource:0"] = normal(cols)
    return weights


def test_the_network_takes_windows_and_gives_three_scores():
    net = dm.Estimator(random_weights()).eval()
    batch = torch.randn(3, dm.WINDOW) * 0.05
    raw = dm.raw_scores(net, batch)
    assert raw.shape == (3, 3) and np.isfinite(raw).all()
    # a window is scored alone as it is in a batch
    alone = dm.raw_scores(net, batch[1:2])
    assert np.allclose(alone[0], raw[1], atol=1e-4)
    ovr, sig, bak = dm.mean_opinion(np.array([[2.0, 3.0, 2.5], [2.0, 3.0, 2.5]]))
    assert ovr == pytest.approx(float(dm.POLY_OVR(2.5)))
    assert sig == pytest.approx(float(dm.POLY_SIG(2.0)))
    assert bak == pytest.approx(float(dm.POLY_BAK(3.0)))


def test_the_port_agrees_with_onnxruntime_on_the_real_model():
    ort = pytest.importorskip("onnxruntime")
    try:
        path = dm.model_path()  # downloaded on first use
    except OSError as error:  # no network
        pytest.skip(f"the DNSMOS model cannot be downloaded: {error}")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    rng = np.random.default_rng(0)
    batch = (rng.standard_normal((2, dm.WINDOW)) * 0.05).astype(np.float32)
    reference = np.concatenate(
        [session.run(None, {name: batch[k : k + 1]})[0] for k in range(2)]
    )
    net = dm.load_model(torch.device("cpu"))
    assert np.abs(dm.raw_scores(net, torch.from_numpy(batch)) - reference).max() < 1e-3
