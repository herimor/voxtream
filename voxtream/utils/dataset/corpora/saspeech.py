"""
SASPEECH (OpenSLR 134: 30 hours of Hebrew by one speaker, Shaul Amsterdamski, recorded
in a studio for a podcast), from the download to the training arrays:

    python -m voxtream.utils.dataset.corpora.saspeech -o /data/saspeech \
        --aligner-root /path/to/forced-aligners-bench --gpu 0

leaves, in `/data/saspeech/he`, what `common_voice.py` leaves for a language,

    protocol.parquet  metadata.parquet  alignment.parquet  spk_emb.npy  mimi_codes.npy
    dropped.parquet  meta.json  summary.json  verify.json  segment.json

The steps:

    fetch     the two archives are downloaded from a mirror of OpenSLR (11 GiB)
    unpack    their recordings and metadata are extracted, the archives deleted
    protocol  the recordings are made into clips - `audio/{subset}/{id}.flac` - and
              the clips into `protocol.parquet`; `segment.json` says what came of it
    process   `utterance_pipeline.py`
    merge, verify (`utterance_check.py`), clean (the audio is deleted, only after
              `verify` has passed)

Each one is skipped when its result is there, so a run that stopped is continued by
running the same command again. `--keep-audio` leaves the last step out.

The corpus has two parts. `gold` is 4 hours cut into utterances of up to 14 s, with
transcripts corrected by hand: a recording is a clip. `auto` is 26 hours cut at
silences into recordings of a second to six minutes - half of its hours are in
recordings over 40 s - with the transcript of a recognizer (Whisper large-v2) and its
times, which are whole seconds laid end to end and say little of where a sentence is.
A recording of up to `--clip-seconds` (20) is a clip. A longer one is aligned to its
transcript with the MMS forced aligner of the pipeline, and cut at pauses between the
words: a tenth of a second between two words that is 25 dB under the level of the
recording. A clip ends at the last pause before 20 s, at the end of a sentence if
there is one in the second half of that stretch, and the cut is the middle of the
pause. A stretch of more than `--max-seconds` (30) without a pause is left out.
`--hours` takes a part of the corpus: all of `gold`, then `auto` at random.

The transcripts carry vowel marks added by a program (Nakdimon). The phonemizer of the
pipeline reads Hebrew without them and places the vowels itself, so the protocol has
the text without the marks as `text` and the text of the corpus as `source_text`.
Numbers from 10 up are written in digits, which that phonemizer does not read: such a
word is counted in `unread` of the metadata. The protocol also keeps `speaker` (one),
`subset`, `session` (the recording session; the voice and the room change over the
years) and, for a clip that was cut out, `align_score`, the mean score of its words.

The licence is the one of the Israeli Public Broadcast Corporation: free for
non-commercial use, no broadcast, no political use, no use that harms the speaker or
suggests the corporation's endorsement (`robo_shaul_terms.pdf` in the archives, in
Hebrew).

CPU use is bounded by `--threads` (10) the way it is in `common_voice.py`.
"""

import argparse
import csv
import json
import random
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voxtream.utils.dataset.corpora.cml_tts import missing_modules
from voxtream.utils.dataset.corpora.common_voice import (
    GIB,
    RETRIES,
    clean,
    log,
    pipeline_command,
    run,
    verified,
)

MIRRORS = (
    "https://openslr.elda.org/resources/134",
    "https://openslr.trmal.net/resources/134",
    "https://openslr.magicdatatech.com/resources/134",
)
ARCHIVES = {
    "gold": "saspeech_gold_standard_v1.0.tar.gz",
    "auto": "saspeech_automatic_data_v1.0.tar.gz",
}
STEPS = ("fetch", "unpack", "protocol", "process", "merge", "verify", "clean")
LANG = "he"
ALIGNER_LANG = "heb"
SPLIT = "train"
SPEAKER = "shaul"
AUDIO_SUFFIX = ".flac"
# a recording up to this long is a clip; a longer one is cut into such clips
CLIP_SECONDS = 20.0
# a clip may come out this long where there is no pause earlier
MAX_SECONDS = 30.0
# a pause: this many seconds between two aligned words, this many dB under the level
# of the recording. The spans of the aligner sit inside the words - a gap between two
# of them is not silence yet - so it is the audio that says where a pause is
PAUSE_SECONDS = 0.1
PAUSE_LEVEL = -25.0
# emissions of the aligner are computed on pieces of this many seconds
PIECE_SECONDS = 30.0

# a member of an archive that is taken: a recording or a table of the metadata
MEMBER_RE = re.compile(
    r"^[0-9A-Za-z_]{1,64}/(?:wavs/([0-9A-Za-z_-]{1,96})\.wav|(metadata(?:_full)?\.csv))$"
)
ID_RE = re.compile(r"^[0-9A-Za-z_-]{1,96}$")
PATH_RE = re.compile(r"^(?:gold|auto)/[0-9A-Za-z_-]{1,96}$")
# Hebrew cantillation marks and vowel points
MARKS_RE = re.compile("[֑-ׇ]")
SENTENCE_END = (".", "?", "!", "…")

PROTOCOL_SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("lang", pa.string()),
        ("split", pa.string()),
        ("speaker", pa.string()),
        ("subset", pa.string()),
        ("session", pa.string()),
        ("align_score", pa.float32()),
        ("source_duration", pa.float32()),
        ("source_text", pa.string()),
        ("text", pa.string()),
    ]
)


def unmarked(text: str) -> str:
    """`text` without vowel points and cantillation marks, its spaces single."""
    return " ".join(MARKS_RE.sub("", text).split())


# ---------------------------------------------------------------------------
# fetch and unpack
# ---------------------------------------------------------------------------


def download(name: str, target: Path, mirrors: Sequence[str]) -> None:
    """Download a file of the corpus, continuing what is there of it."""
    import requests

    part = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    failure = ""
    for attempt in range(RETRIES * len(mirrors)):
        url = f"{mirrors[attempt % len(mirrors)]}/{name}"
        have = part.stat().st_size if part.exists() else 0
        try:
            with requests.get(
                url, headers={"Range": f"bytes={have}-"}, stream=True, timeout=120
            ) as response:
                if response.status_code == 416:  # nothing is left to send
                    total = have
                elif response.status_code == 206:
                    total = int(response.headers["Content-Range"].rsplit("/", 1)[1])
                elif response.status_code == 200:  # the mirror sends it whole
                    total, have = int(response.headers["Content-Length"]), 0
                    part.unlink(missing_ok=True)
                else:
                    raise RuntimeError(f"HTTP {response.status_code}")
                if response.status_code != 416:
                    with open(part, "ab") as f:
                        for block in response.iter_content(1 << 20):
                            f.write(block)
            if part.stat().st_size == total:
                part.replace(target)
                return
            failure = f"{part.stat().st_size} of {total} bytes"
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
        time.sleep(10 * (attempt + 1))
    raise SystemExit(f"fetch: {name} could not be downloaded ({failure})")


def fetch(out_dir: Path, mirrors: Sequence[str]) -> None:
    todo = [
        (subset, name)
        for subset, name in ARCHIVES.items()
        if not (out_dir / "raw" / name).exists()
        and not (out_dir / "raw" / subset / "unpacked").exists()
    ]
    if not todo:
        log("fetch: the archives are here")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    if free < 60 * GIB:
        raise SystemExit(
            f"fetch needs about 60 GiB and {out_dir} has {free / GIB:.0f} GiB free"
        )
    for _, name in todo:
        t0 = time.perf_counter()
        download(name, out_dir / "raw" / name, mirrors)
        size = (out_dir / "raw" / name).stat().st_size / GIB
        log(
            f"fetch: {name}, {size:.1f} GiB in {(time.perf_counter() - t0) / 60:.1f} min"
        )


def unpack(out_dir: Path) -> None:
    """
    Extract the recordings and the metadata of the archives.

    Nothing is extracted by the name an archive gives it: a member is taken only if
    it is `{root}/wavs/{id}.wav` or a metadata table, and written under that name.
    """
    for subset, name in ARCHIVES.items():
        folder = out_dir / "raw" / subset
        if (folder / "unpacked").exists():
            continue
        archive = out_dir / "raw" / name
        if not archive.exists():
            raise SystemExit(f"unpack: {archive} is not here; run the fetch step first")
        (folder / "wavs").mkdir(parents=True, exist_ok=True)
        count = 0
        with tarfile.open(archive, "r:*") as tar:
            for member in tar:
                match = MEMBER_RE.match(member.name)
                if match is None or not member.isfile():
                    continue
                source = tar.extractfile(member)
                if source is None:
                    continue
                if match.group(1):
                    target = folder / "wavs" / f"{match.group(1)}.wav"
                    count += 1
                else:
                    target = folder / match.group(2)
                tmp = target.with_name(target.name + ".tmp")
                with open(tmp, "wb") as f:
                    shutil.copyfileobj(source, f, 1 << 20)
                tmp.replace(target)
        (folder / "unpacked").write_text(f"{count}\n")
        archive.unlink()
        log(f"unpack: {subset}, {count:,} recordings")


# ---------------------------------------------------------------------------
# protocol: the recordings as clips
# ---------------------------------------------------------------------------


def table(path: Path) -> List[Dict[str, str]]:
    """The rows of a metadata table: `|` between the fields, a header, no quoting."""
    with open(path, encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="|", quoting=csv.QUOTE_NONE))


def recordings(folder: Path, subset: str) -> List[Dict[str, Any]]:
    """
    The recordings of a subset that have a file and a transcript: id, session, text.
    A recording of `auto` has the transcripts of its utterances, in their order.
    """
    out: Dict[str, Dict[str, Any]] = {}
    if subset == "gold":
        for row in table(folder / "metadata_full.csv"):
            file_id, text = row.get("file_id") or "", row.get("transcript") or ""
            session = row.get("source_file_audio") or ""
            out[file_id] = {"id": file_id, "session": session, "parts": [(0.0, text)]}
    else:
        for row in table(folder / "metadata.csv"):
            file_id, text = row.get("file_id") or "", row.get("transcript") or ""
            try:
                start = float(row.get("start_time") or 0.0)
            except ValueError:
                start = 0.0
            session = row.get("source_session") or ""
            entry = out.setdefault(
                file_id, {"id": file_id, "session": session, "parts": []}
            )
            entry["parts"].append((start, text))
    result = []
    for file_id in sorted(out):
        entry = out[file_id]
        text = " ".join(" ".join(t.split()) for _, t in sorted(entry["parts"]))
        if not ID_RE.match(file_id) or not text.strip():
            continue
        if not (folder / "wavs" / f"{file_id}.wav").exists():
            continue
        result.append({"id": file_id, "session": entry["session"][:128], "text": text})
    return result


Chunk = Tuple[int, int, float, float]  # first word, last word, start and end seconds


def pauses(
    audio: np.ndarray,
    rate: int,
    spans: Sequence[Tuple[float, float, float]],
    seconds: float = PAUSE_SECONDS,
    level: float = PAUSE_LEVEL,
) -> List[Optional[float]]:
    """
    After every word but the last: the time of a cut there, None if there is no pause.

    A pause is a window of `seconds` between the word and the next whose level is
    `level` dB or more under that of the recording; the quietest such window is taken
    and the cut is its middle.
    """
    hop, window = max(1, rate // 100), max(1, int(seconds * rate))
    energy = np.concatenate([[0.0], np.cumsum(audio.astype(np.float64) ** 2)])
    reference = max(float(energy[-1]) / max(len(audio), 1), 1e-20)
    limit = reference * 10 ** (level / 10)
    out: List[Optional[float]] = []
    for (_, end, _), (start, _, _) in zip(spans, spans[1:]):
        first, last = int(end * rate), int(start * rate) - window
        starts = np.arange(first, min(last, len(audio) - window) + 1, hop)
        if not len(starts):
            out.append(None)
            continue
        power = (energy[starts + window] - energy[starts]) / window
        quietest = int(np.argmin(power))
        if power[quietest] > limit:
            out.append(None)
        else:
            out.append((int(starts[quietest]) + window / 2) / rate)
    return out


def cuts(
    at: Sequence[Optional[float]],
    words: Sequence[str],
    duration: float,
    clip: float = CLIP_SECONDS,
    longest: float = MAX_SECONDS,
) -> Tuple[List[Chunk], float]:
    """
    Clips of a recording, and the seconds of it that are left out.

    `at` has, after every word but the last, the time of a cut there or None
    (`pauses`). A clip ends at the last cut that keeps it within `clip` seconds, or at
    the last one after the end of a sentence if that is in the second half of the
    stretch. Where there is no cut within `clip`, the next one is taken; a clip that
    would then be longer than `longest` is left out.
    """
    count = len(words)
    chunks: List[Chunk] = []
    lost = 0.0
    first, start = 0, 0.0
    while first < count:
        if duration - start <= clip:
            chunks.append((first, count - 1, start, duration))
            break
        cut_at = [(k, at[k]) for k in range(first, count - 1) if at[k] is not None]
        within = [k for k, t in cut_at if t - start <= clip]
        if within:
            sentences = [
                k
                for k in within
                if words[k].endswith(SENTENCE_END) and at[k] - start >= clip / 2
            ]
            last = (sentences or within)[-1]
        else:
            last = cut_at[0][0] if cut_at else count - 1
        end = at[last] if last < count - 1 else duration
        assert end is not None
        if end - start <= longest:
            chunks.append((first, last, start, end))
        else:
            lost += end - start
        first, start = last + 1, end
    return chunks, lost


class Segmenter:
    """The MMS aligner of the pipeline, on recordings of any length."""

    def __init__(self, device: str) -> None:
        from voxtream.utils.aligner.mms import MMSAligner

        self.aligner = MMSAligner(device)
        self.device = device

    def spans(
        self, audio: np.ndarray, rate: int, words: Sequence[str]
    ) -> Optional[List[Tuple[float, float, float]]]:
        """(start, end, score) of every word of a recording, None if they do not fit."""
        import torch
        import torchaudio

        from voxtream.utils.aligner.mms import SAMPLE_RATE

        wav = torch.from_numpy(audio).to(self.device)
        if rate != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, rate, SAMPLE_RATE)
        # the model sees a recording in pieces: its attention grows with the square of
        # the length, and a recording can be minutes long
        piece = int(PIECE_SECONDS * SAMPLE_RATE)
        pieces = [wav[k : k + piece] for k in range(0, wav.shape[0], piece)]
        if len(pieces) > 1 and pieces[-1].shape[0] < SAMPLE_RATE:
            pieces[-2:] = [torch.cat(pieces[-2:])]  # no piece of under a second
        log_probs = np.concatenate(self.aligner.emissions(pieces))
        try:
            return self.aligner.align_emissions(
                log_probs, words, ALIGNER_LANG, wav.shape[0] / SAMPLE_RATE
            )
        except Exception:
            return None


def write_clip(path: Path, audio: np.ndarray, rate: int) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    sf.write(tmp, audio, rate, format="FLAC", subtype="PCM_24")
    tmp.replace(path)


def segment(out_dir: Path, args) -> None:
    """Make the recordings into clips and the clips into the protocol."""
    import soundfile as sf

    rows: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {}
    segmenter: Optional[Segmenter] = None
    for subset in ARCHIVES:
        folder = out_dir / "raw" / subset
        if not (folder / "unpacked").exists():
            raise SystemExit(f"protocol: {subset} is not unpacked; run unpack first")
        stats = {"recordings": 0, "whole": 0, "cut": 0, "clips": 0}
        seconds = {"recordings": 0.0, "clips": 0.0, "no_pause": 0.0, "not_aligned": 0.0}
        unreadable = 0
        todo = recordings(folder, subset)
        for n, item in enumerate(todo, 1):
            try:
                audio, rate = sf.read(
                    folder / "wavs" / f"{item['id']}.wav",
                    dtype="float32",
                    always_2d=True,
                )
            except Exception:
                unreadable += 1
                continue
            audio = audio.mean(axis=1)
            duration = len(audio) / rate
            stats["recordings"] += 1
            seconds["recordings"] += duration
            base = {"subset": subset, "session": item["session"]}
            if duration <= args.clip_seconds:
                clips = [(item["id"], item["text"], audio, None)]
                stats["whole"] += 1
            else:
                if segmenter is None:
                    segmenter = Segmenter(f"cuda:{args.gpu}")
                words = item["text"].split()
                # the aligner reads the words as the pipeline will: without the marks
                spans = segmenter.spans(audio, rate, [unmarked(w) for w in words])
                if spans is None:
                    seconds["not_aligned"] += duration
                    continue
                chunks, lost = cuts(
                    pauses(audio, rate, spans),
                    words,
                    duration,
                    args.clip_seconds,
                    args.max_seconds,
                )
                seconds["no_pause"] += lost
                stats["cut"] += 1
                clips = []
                for k, (first, last, start, end) in enumerate(chunks):
                    piece = audio[int(start * rate) : int(end * rate)]
                    score = float(np.mean([s for _, _, s in spans[first : last + 1]]))
                    text = " ".join(words[first : last + 1])
                    clips.append((f"{item['id']}_{k:02d}", text, piece, score))
            for clip_id, text, piece, score in clips:
                if not len(piece) or not unmarked(text):
                    continue
                write_clip(
                    out_dir / "audio" / subset / f"{clip_id}{AUDIO_SUFFIX}", piece, rate
                )
                stats["clips"] += 1
                seconds["clips"] += len(piece) / rate
                rows.append(
                    {
                        "path": f"{subset}/{clip_id}",
                        "lang": LANG,
                        "split": SPLIT,
                        "speaker": SPEAKER,
                        "align_score": score,
                        "source_duration": len(piece) / rate,
                        "source_text": text,
                        "text": unmarked(text),
                        **base,
                    }
                )
            if n % 500 == 0 or n == len(todo):
                log(
                    f"  {subset}: {n:,}/{len(todo):,} recordings, {stats['clips']:,} "
                    f"clips, {seconds['clips'] / 3600:.1f} h"
                )
        report[subset] = {
            **stats,
            "unreadable": unreadable,
            **{f"hours_{k}": round(v / 3600, 2) for k, v in seconds.items()},
        }
    if segmenter is not None:
        import torch

        del segmenter
        torch.cuda.empty_cache()
    if not rows:
        raise SystemExit("protocol: no recording has a file and a transcript")

    # all of gold, then auto in an order that depends on the seed alone
    taken = sample(rows, args.hours, args.seed)
    for row in rows:
        if row["path"] not in taken:
            (out_dir / "audio" / f"{row['path']}{AUDIO_SUFFIX}").unlink(missing_ok=True)
    kept = [row for row in rows if row["path"] in taken]
    hours = sum(row["source_duration"] for row in kept) / 3600
    report["hours_asked"] = args.hours
    report["kept"] = {"clips": len(kept), "hours": round(hours, 2)}
    tmp = out_dir / "protocol.parquet.tmp"
    pq.write_table(pa.Table.from_pylist(kept, schema=PROTOCOL_SCHEMA), tmp)
    tmp.replace(out_dir / "protocol.parquet")
    tmp = out_dir / "segment.json.tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=1)
    tmp.replace(out_dir / "segment.json")  # the clips are made from here on
    shutil.rmtree(out_dir / "raw", ignore_errors=True)
    auto = report["auto"]
    log(
        f"protocol: {len(kept):,} clips, {hours:.1f} h; gold "
        f"{report['gold']['hours_clips']:.1f} h, auto {auto['hours_clips']:.1f} of "
        f"{auto['hours_recordings']:.1f} h ({auto['cut']:,} recordings cut, "
        f"{auto['hours_no_pause']:.2f} h without a pause, "
        f"{auto['hours_not_aligned']:.2f} h not aligned)"
    )


def sample(rows: List[Dict[str, Any]], hours: float, seed: int) -> set:
    """The paths that are taken: every clip, or `hours` of them, gold first."""
    if hours <= 0:
        return {row["path"] for row in rows}
    gold = sorted(row["path"] for row in rows if row["subset"] == "gold")
    auto = sorted(row["path"] for row in rows if row["subset"] != "gold")
    random.Random(seed).shuffle(auto)
    length = {row["path"]: row["source_duration"] for row in rows}
    taken, total = set(), 0.0
    for path in gold + auto:
        if total + length[path] > hours * 3600:
            break
        taken.add(path)
        total += length[path]
    return taken


# ---------------------------------------------------------------------------
# process, verify
# ---------------------------------------------------------------------------


def process(out_dir: Path, args) -> None:
    workers = max(1, args.threads // args.procs - 1)
    run(
        "process",
        pipeline_command(out_dir)
        + ["-a", str(out_dir / "audio"), "--audio-suffix", AUDIO_SUFFIX]
        + ["--aligner-root", args.aligner_root, "--gpus", str(args.gpu)]
        + ["--procs-per-gpu", str(args.procs), "-nw", str(workers), "--threads", "1"],
    )


def verify(out_dir: Path, args) -> None:
    run(
        "verify",
        [sys.executable, "-m", "voxtream.utils.dataset.pipeline.utterance_check"]
        + ["-m", str(out_dir / "protocol.parquet"), "-o", str(out_dir)]
        + ["-a", str(out_dir / "audio"), "--audio-suffix", AUDIO_SUFFIX]
        + ["--gpu", str(args.gpu), "-n", str(args.verify_samples)],
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-o", "--root", required=True, help=f"output: `{{root}}/{LANG}`")
    p.add_argument("--aligner-root", help="checkout that holds aligners/seamless")
    p.add_argument("--gpu", type=int, default=0, help="the one GPU the run uses")
    p.add_argument("--hours", type=float, default=0.0, help="hours taken; 0 takes all")
    p.add_argument("--seed", type=int, default=0, help="of the part that is taken")
    p.add_argument("--clip-seconds", type=float, default=CLIP_SECONDS)
    p.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    p.add_argument("--mirror", action="append", help="of OpenSLR, tried first")
    p.add_argument("--threads", type=int, default=10, help="CPU threads of the run")
    p.add_argument("--procs", type=int, default=2, help="pipeline processes on the GPU")
    p.add_argument("--steps", default=",".join(STEPS), help="comma-separated")
    p.add_argument("--keep-audio", action="store_true", help="do not run `clean`")
    p.add_argument("--verify-samples", type=int, default=100)
    args = p.parse_args()

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        raise SystemExit(f"unknown steps {unknown}; the steps are {', '.join(STEPS)}")
    if args.keep_audio and "clean" in steps:
        steps.remove("clean")
    if "process" in steps and not args.aligner_root:
        raise SystemExit("--aligner-root is required for the process step")
    if args.threads < 2 * args.procs:
        raise SystemExit("--threads has to be at least twice --procs")
    if args.hours < 0 or not 0 < args.clip_seconds <= args.max_seconds:
        raise SystemExit(
            "--hours cannot be negative; --clip-seconds is up to --max-seconds"
        )
    missing = missing_modules()
    if missing and {"protocol", "process", "verify"} & set(steps):
        raise SystemExit(
            f"{sys.executable} has no {', '.join(missing)}: this is not the conda env "
            "of the data pipeline"
        )

    out_dir = Path(args.root) / LANG
    if verified(out_dir) and not (out_dir / "audio").is_dir():
        log(f"done, see {out_dir}; delete the directory to redo it")
        return
    merged = (out_dir / "meta.json").exists()
    segmented = (out_dir / "segment.json").exists()
    log(f"SASPEECH (OpenSLR 134) -> {out_dir}")

    t0 = time.perf_counter()
    mirrors = tuple(args.mirror or ()) + MIRRORS
    if "fetch" in steps and not merged and not segmented:
        fetch(out_dir, mirrors)
    if "unpack" in steps and not merged and not segmented:
        unpack(out_dir)
    if "protocol" in steps and not merged and not segmented:
        segment(out_dir, args)
    if "process" in steps and not merged:
        if not (out_dir / "segment.json").exists():
            raise SystemExit("process: run the protocol step first")
        process(out_dir, args)
    if "merge" in steps and not merged:
        run("merge", pipeline_command(out_dir) + ["--merge"])
    if "verify" in steps and not verified(out_dir):
        verify(out_dir, args)
    if "clean" in steps:
        clean(out_dir)
    log(f"{', '.join(steps)} in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
