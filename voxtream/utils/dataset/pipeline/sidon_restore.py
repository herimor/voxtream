"""
Sidon speech restoration of the audio of a protocol, before the utterance pipeline:

    python -m voxtream.utils.dataset.pipeline.sidon_restore -m /data/x/protocol.parquet \
        -a /data/x/audio --audio-suffix .wav -o /data/x/audio_sidon --gpu 0

writes, for every clip of the protocol, `{out}/{path}.flac`: the clip restored by
Sidon v0.1 (`sarulab-speech/sidon-v0.1`, MIT) to 48 kHz, mono, 16 bit. It is for audio
that was recorded or published at 16 kHz: the model writes the band above 8 kHz that
such a clip does not have, and takes noise and reverberation off on the way. The
pipeline then reads the restored folder (`-a {out} --audio-suffix .flac`), so the
silence trimming, the loudness, the alignment, the speaker embedding and the Mimi codes
are all those of the restored audio.

`--below RATE` restores the clips with a sample rate under `RATE` alone and writes the
others as they are (downmixed, at their own rate), for a corpus that mixes the two.

The model is the one the generator restores a prompt with (`voxtream.utils.sidon_se`,
the released TorchScript files). A clip is read and written by `--workers` threads and
restored on the GPU one at a time; on an RTX 3090 that is about 65 times faster than
the audio plays (2.3 hours of 17 s clips in 2.1 minutes). A clip that is done is not done again, a clip that cannot be read
is left out (the pipeline drops it as unreadable), and `{out}/sidon.json`, written when
all are done, says how many there were of each.

Sidon-Triton (https://github.com/higurashi-ai/Sidon-Triton), a faster port of the same
weights, is not used: its decoder kernels are sized for the shared memory of an H100
and do not load on an RTX 3090 (150 KiB asked, 101 KiB there), whatever their tiles.
"""

import argparse
import json
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

SUFFIX = ".flac"
MARKER = "sidon.json"
# clips read ahead of the model
AHEAD = 32


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def read(path: Path) -> Optional[Tuple[np.ndarray, int]]:
    """A clip as mono float samples and its rate, None if it cannot be read."""
    try:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        return None
    if not len(audio):
        return None
    return np.ascontiguousarray(audio.mean(axis=1)), int(rate)


def write(path: Path, audio: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    sf.write(tmp, np.clip(audio, -1.0, 1.0), rate, format="FLAC", subtype="PCM_16")
    tmp.replace(path)


def restore_all(
    paths: List[str],
    audio_dir: Path,
    suffix: str,
    out_dir: Path,
    below: int,
    workers: int,
    model: Any = None,
) -> Dict[str, int]:
    """
    Restore the clips `paths`; `model(samples, rate)` gives the restored samples and
    their rate (`SidonSE`). The counts of what happened to them are returned.
    """
    counts = {"restored": 0, "as_they_are": 0, "unreadable": 0, "done_before": 0}
    todo = []
    for path in paths:
        if (out_dir / f"{path}{SUFFIX}").exists():
            counts["done_before"] += 1
        else:
            todo.append(path)
    if not todo:
        return counts
    if model is None:
        import torch

        from voxtream.utils.sidon_se import SidonSE

        model = SidonSE("cuda" if torch.cuda.is_available() else "cpu")

    loaded: "queue.Queue[Any]" = queue.Queue(AHEAD)

    def load() -> None:
        with ThreadPoolExecutor(workers) as pool:
            for path, clip in zip(
                todo, pool.map(lambda p: read(audio_dir / f"{p}{suffix}"), todo)
            ):
                loaded.put((path, clip))
        loaded.put(None)

    reader = threading.Thread(target=load, daemon=True)
    reader.start()
    t0, seconds, step = time.perf_counter(), 0.0, max(1, len(todo) // 20)
    with ThreadPoolExecutor(workers) as writers:
        pending = []
        n = 0
        while True:
            item = loaded.get()
            if item is None:
                break
            path, clip = item
            n += 1
            if clip is None:
                counts["unreadable"] += 1
                continue
            audio, rate = clip
            seconds += len(audio) / rate
            if below and rate >= below:
                counts["as_they_are"] += 1
            else:
                restored, rate = model(audio, rate)
                audio = np.asarray(restored, dtype=np.float32).reshape(-1)
                counts["restored"] += 1
            pending.append(
                writers.submit(write, out_dir / f"{path}{SUFFIX}", audio, int(rate))
            )
            if len(pending) > 4 * AHEAD:
                for future in pending[: 2 * AHEAD]:
                    future.result()
                del pending[: 2 * AHEAD]
            if n % step == 0 or n == len(todo):
                speed = seconds / max(time.perf_counter() - t0, 1e-9)
                log(f"  [{n:,}/{len(todo):,}] {seconds / 3600:.2f} h, {speed:.0f}x")
        for future in pending:
            future.result()
    reader.join()
    return counts


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-m", "--meta-path", required=True, help="protocol parquet")
    p.add_argument("-a", "--audio-dir", required=True, help="`{audio_dir}/{path}`")
    p.add_argument("--audio-suffix", default=".wav")
    p.add_argument("-o", "--out-dir", required=True, help="`{out_dir}/{path}.flac`")
    p.add_argument(
        "--below", type=int, default=0, help="restore under this rate alone; 0: all"
    )
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--workers", type=int, default=8, help="threads that read and write")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    if (out_dir / MARKER).exists():
        log(f"done, see {out_dir}")
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    paths = pq.read_table(args.meta_path, columns=["path"]).column("path").to_pylist()
    for path in paths:
        if path.startswith("/") or ".." in path.split("/"):
            raise SystemExit(f"{path!r} is not a path under the audio folder")
    log(f"sidon: {len(paths):,} clips of {args.audio_dir} -> {out_dir}")
    t0 = time.perf_counter()
    counts = restore_all(
        paths,
        Path(args.audio_dir),
        args.audio_suffix,
        out_dir,
        args.below,
        max(1, args.workers),
    )
    if counts["restored"] + counts["as_they_are"] + counts["done_before"] == 0:
        raise SystemExit("sidon: no clip could be read")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (MARKER + ".tmp")
    with open(tmp, "w") as f:
        json.dump({"below": args.below, **counts}, f)
    tmp.replace(out_dir / MARKER)  # the audio is restored from here on
    log(
        f"sidon: {counts['restored']:,} restored, {counts['as_they_are']:,} as they "
        f"are, {counts['unreadable']:,} unreadable, {counts['done_before']:,} done "
        f"before, in {(time.perf_counter() - t0) / 60:.1f} min"
    )


if __name__ == "__main__":
    main()
