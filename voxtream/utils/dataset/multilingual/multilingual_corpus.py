"""
The processed multilingual datasets as one corpus, for the stages that filter them and
build training stores out of them (`transcript_filter.py`,
`multilingual_alignment_filter.py`, `multilingual_entries.py`, `multilingual_stores.py`).

A *part* is one output of the utterance pipeline: a folder with `metadata.parquet`,
`alignment.parquet`, `spk_emb.npy` and `mimi_codes.npy` (README, "Multilingual data").
Most parts are one language of one source (`commonvoice22-sidon/de`); FLEURS-R is one
part with every language in it, and a language that is done shard by shard is one part
per checked shard until it is merged (`emilia/cmn/shards/ZH-B000000`). The key of a part
is its path under the datasets root.

Nothing is ever written into a part. Every stage writes its tables, row-aligned with
the `metadata.parquet` of the part, under a work root:

    {work}/parts/{key}/transcript.parquet          features of the transcript filter
    {work}/parts/{key}/transcript_filter.parquet   its verdict
    {work}/parts/{key}/alignment_scores.parquet    features, score and verdict of the
                                                   alignment filter
    {work}/...                                     what is pooled over the parts

A *group* is one source and one language: the unit training entries are built in, and
one store (`{stores}/{source folder}/{lang}`).
"""

import multiprocessing as mp
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from voxtream.utils.dataset.multilingual.phoneme_stats import folders


@dataclass(frozen=True)
class Source:
    """One dataset of the corpus."""

    name: str
    folder: str  # under the datasets root, and under the stores root
    # metadata column with the speaker of an utterance, if the dataset names one
    speaker: Optional[str] = None
    # the labels come from the diarization of one recording: a label can mix speakers
    # and a speaker has many labels, so what a label cannot place may be grouped with
    # the leftovers of other labels (as the English Emilia pipeline does)
    weak_labels: bool = False


SOURCES = [
    Source("FLEURS-R", "fleurs-r"),
    Source("Common Voice 22", "commonvoice22-sidon", speaker="client_id"),
    Source("Emilia", "emilia", speaker="speaker", weak_labels=True),
    Source("Webinars", "webinars"),
    Source("CML-TTS", "cml-tts", speaker="speaker"),
    Source("IndicVoices-R", "indicvoices-r", speaker="speaker"),
    Source("Nord-Parl-TTS", "nord-parl-tts"),
    Source("WorldSpeech", "worldspeech"),
    Source("KazakhTTS2", "kazakh-tts", speaker="speaker"),
    Source("EuroSpeech", "eurospeech"),
    Source("viVoice", "vivoice"),
    Source("SASPEECH", "saspeech", speaker="speaker"),
    # `hf_corpora.py`
    Source("Rasa", "rasa", speaker="speaker"),
    Source("Amharic TTS Clean", "amharic-tts-clean", speaker="speaker"),
    Source("AkylAI", "akylai", speaker="speaker"),
    Source("ClArTTS", "clartts", speaker="speaker"),
    Source("OpenSLR 32", "openslr-32", speaker="speaker"),
    Source("CoRal-TTS", "coral-tts", speaker="speaker"),
    Source("WAXAL", "waxal", speaker="speaker"),
    Source("ManaTTS", "mana-tts", speaker="speaker"),
    Source("TatarTTS", "tatar-tts", speaker="speaker"),
    Source("Dialogs", "dialogs-ru", speaker="speaker"),
    Source("BU-TTS", "bu-tts", speaker="speaker"),
    Source("FeruzaSpeech", "feruza-speech", speaker="speaker"),
    # `yo_cpt.py`: a speaker is a label of the diarization of one recording
    Source("YO-CPT-ru", "yo-cpt-ru", speaker="speaker", weak_labels=True),
]
SOURCE_BY_FOLDER: Dict[str, Source] = {source.folder: source for source in SOURCES}


@dataclass(frozen=True)
class Part:
    source: Source
    path: Path  # the folder of the output
    key: str  # its path under the datasets root

    def file(self, name: str) -> Path:
        return self.path / name

    def work(self, work: Path, name: str) -> Path:
        return Path(work) / "parts" / self.key / name


def find_parts(datasets: Path, sources: Optional[Sequence[str]] = None) -> List[Part]:
    """
    The parts under `datasets`, of the sources named by their folder (all if None). A
    folder that is named and is not in `SOURCES` is a dataset of the user's own, without
    speaker labels: its utterances are grouped by their speaker embeddings alone.
    """
    datasets = Path(datasets)
    own = [Source(n, n) for n in sources or [] if n not in SOURCE_BY_FOLDER]
    out: List[Part] = []
    for source in [*SOURCES, *own]:
        if sources and source.folder not in sources:
            continue
        root = datasets / source.folder
        if not root.is_dir():
            continue
        for folder in folders(root):
            out.append(Part(source, folder, str(folder.relative_to(datasets))))
    return out


def ready(parts: Sequence[Part], work: Path, name: str) -> List[Part]:
    """
    The parts that have the table `name` of an earlier step. A part that appeared since
    that step ran - a shard another job has just finished - is named and left out.
    """
    have = [part for part in parts if part.work(work, name).exists()]
    if not have:
        raise SystemExit(f"no part has its {name}; run the step that writes it first")
    late = [part.key for part in parts if not part.work(work, name).exists()]
    if late:
        shown = ", ".join(late[:5]) + (" ..." if len(late) > 5 else "")
        print(f"{len(late)} parts are new since {name} was written, left out: {shown}")
    return have


def write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    """Write a file under another name and move it into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        write(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def pool_map(
    func: Callable[[Any], Any],
    tasks: Sequence[Any],
    jobs: int,
    desc: str = "",
    ordered: bool = False,
) -> Iterator[Any]:
    """
    `func` over `tasks` in `jobs` forked processes, with a progress line per tenth.

    The workers are forked, so they see the globals the caller set before the call; with
    one job, or one task, everything runs in this process.
    """
    total, done, step = len(tasks), 0, max(1, len(tasks) // 10)

    def progress() -> None:
        if desc and (done % step == 0 or done == total):
            print(f"  {desc}: {done:,}/{total:,}", flush=True)

    if jobs <= 1 or total <= 1:
        for task in tasks:
            yield func(task)
            done += 1
            progress()
        return
    with mp.get_context("fork").Pool(min(jobs, total)) as pool:
        run = pool.imap if ordered else pool.imap_unordered
        for result in run(func, tasks):
            yield result
            done += 1
            progress()


def single_thread() -> None:
    """One BLAS/Arrow thread in this process: the parallelism is across processes."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        import pyarrow as pa

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
    except ImportError:
        pass


def group_key(part: Part, lang: str) -> Tuple[str, str]:
    return part.source.folder, lang
