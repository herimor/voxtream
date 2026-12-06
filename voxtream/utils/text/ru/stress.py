"""
Russian word stress with RUAccent (https://github.com/Den4ikAI/ruaccent).

    accent = load()                       # once; `device="CUDA"` for a GPU
    text, forms, counts = stress(accent, "Все это время он шел домой.", words)
    # text  == "Вс+ё это вр+емя он ш+ёл дом+ой."
    # forms == ["Вс+ё", "это", "вр+емя", "он", "ш+ёл", "дом+ой"]

A `+` stands before the stressed vowel and `ё` is restored. `forms` has one form per
word of `words` (the words of the text as the pipeline cut them), so the stress of a
word can be put on its phonemes. The same `load` is meant for training data and for
inference: it sets what RUAccent is run with and repairs two things in it.

- RUAccent looks a word with two readings ("замок", "уже") up in lower case only, so
  at the start of a sentence, where it has a capital, the word never reaches the model
  that chooses between the readings and gets a fixed one, often the rare one
  ("После обеда" as "посл+е"). Here such a word is handed over in lower case.
- "такая" and "какая" are listed with a second reading ("т+акая", from "такать")
  that real text does not have and that the models still choose now and then.

RUAccent runs on onnxruntime; on a GPU it needs `onnxruntime-gpu`. Its files (700 MB)
are taken from the Hugging Face cache, where the first `load` downloads them: RUAccent
itself would write them into its package folder, which may not be writable.

The stress goes onto the phonemes with `mark_stress`. Russian has a stress mark of its
own, `RU_STRESS`, and no other: espeak-ng guesses the stress of a Russian word, so its
"ˈ" and "ˌ" do not mean what they mean in a language whose stress it knows.

    phones = mark_stress(phones, forms)   # per word, the stress where RUAccent put it
    phones = mark_stress(phones)          # no RUAccent: the mark where espeak-ng put "ˈ"

With the forms of RUAccent a word gets the mark on the vowel RUAccent stressed and
loses the marks of espeak-ng; a word RUAccent left without a stress has none. A word
RUAccent has no reading for - no Cyrillic vowel in it, or vowels that cannot be
counted off against its phonemes - keeps the positions of espeak-ng, as every word
does when there are no forms: the mark on its primary stress, or on its secondary
one if that is all it has. Only the marks move; the phonemes stay as they are.

A writer can set the stress of a word in the text itself, with the same mark: "к+ошка".
`split_written_stress` takes such marks out of a text before it is read, and
`written_forms` gives them back as forms, which go before those of RUAccent:

    text, marked = split_written_stress("Это мой зам+ок.")   # "Это мой замок."
    forms = merge_forms(phones, written_forms(marked, words), forms)
"""

import os
import shutil
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

MODEL = "turbo3"
# RUAccent's files on the Hub, at the revision this module was checked against
REPO = "ruaccent/accentuator"
REVISION = "b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855"
MARK = "+"
# the stress of a Russian phoneme: a prefix like "ˈ", and of no other language
RU_STRESS = "ˊ"
ESPEAK_STRESS = "ˈˌ"
VOWEL_LETTERS = frozenset("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
VOWEL_PHONES = frozenset("aeiouyɑɐɒæəɘɚɛɜɝɞɨɪɔøœɶʉʊʌɯɤʏɵᵻ")
# what espeak-ng prints for the soft sign after "р" ("дверь"): no syllable of its own
SOFT_SIGN = "ɪʲ"
# words whose other reading is not met in real text: one stress, no model asked
FIXED = {"такая": "так+ая", "какая": "как+ая"}
# a text RUAccent fails on is tried again in pieces of this many words
PIECE = 40


def fold(text: str) -> str:
    """Lower case with `ё` as `е`, character for character."""
    out = []
    for ch in text:
        low = ch.lower()
        low = low if len(low) == 1 else ch
        out.append("е" if low == "ё" else low)
    return "".join(out)


def stressed_words(
    stressed: str, words: List[str], absent: Optional[str] = None
) -> Tuple[List[str], int]:
    """
    The form every word has in the text RUAccent gave back, and how many were not found.

    RUAccent returns one string: marks added, `ё` restored, some spaces and characters
    dropped. The words are looked for in it one after another, as whole words; a word
    that is not there (RUAccent removed a character of it) keeps its own spelling.
    A `+` of the text itself ("d+", "один+") is not kept: in a form it is a stress.
    With `absent`, a word that is not there gets that form instead: "" for a text that
    is not the one the words were cut from (a number it has in digits and the words
    spell out), which says nothing of the stress of the word.
    """
    plain: List[str] = []
    # where the form of a character starts in `stressed`: at its mark, if it has one
    where: List[int] = []
    mark: Optional[int] = None
    for k, ch in enumerate(stressed):
        if ch == MARK:
            mark = k if mark is None else mark
            continue
        plain.append(ch)
        where.append(k if mark is None else mark)
        mark = None
    where.append(len(stressed))
    text = fold("".join(plain))

    out, missing, cursor = [], 0, 0
    for word in words:
        word = word.replace(MARK, "")
        key = fold(word)
        at = text.find(key, cursor) if key else -1
        while at != -1:
            end = at + len(key)
            before = at == 0 or not text[at - 1].isalnum()
            after = end == len(text) or not text[end].isalnum()
            if before and after:
                break
            at = text.find(key, at + 1)
        if at == -1:
            out.append(word if absent is None else absent)
            missing += 1
            continue
        cursor = at + len(key)
        out.append(stressed[where[at] : where[cursor]])
    return out, missing


def pieces(words: List[str], size: int = PIECE) -> Iterator[List[str]]:
    for start in range(0, len(words), size):
        yield words[start : start + size]


def repair(accent, fixed: Optional[Dict[str, str]] = None):
    """RUAccent with the two repairs of this module (see the top of the file)."""
    for word, form in (FIXED if fixed is None else fixed).items():
        accent.omographs.pop(word, None)
        accent.accents[word] = form

    choose = accent._process_omographs

    def in_lower_case(words: List[str]) -> List[str]:
        return choose(
            [
                word.lower() if word.lower() in accent.omographs else word
                for word in words
            ]
        )

    accent._process_omographs = in_lower_case
    return accent


def hub_folders(model: str = MODEL) -> List[str]:
    """The folders of `REPO` that RUAccent reads with the homograph model `model`."""
    return [
        "dictionary",
        "nn/nn_accent",
        f"nn/nn_omograph/{model}",
        "nn/nn_stress_usage_predictor",
        "nn/nn_yo_homograph_resolver",
        "koziev",
    ]


def hub_snapshot(model: str = MODEL) -> Path:
    """
    The folder of RUAccent's files in the Hugging Face cache: downloaded on the first
    call, found there after it or when they were put there beforehand (a Space's
    `preload_from_hub`).
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    folders = hub_folders(model)
    patterns = [f"{folder}/*" for folder in folders]
    try:
        snapshot = Path(
            snapshot_download(
                REPO, revision=REVISION, allow_patterns=patterns, local_files_only=True
            )
        )
        if all((snapshot / folder).is_dir() for folder in folders):
            return snapshot
    except LocalEntryNotFoundError:
        pass
    return Path(
        snapshot_download(REPO, revision=REVISION, allow_patterns=patterns, token=False)
    )


def koziev_folder(snapshot: Path) -> Path:
    """
    A folder holding a copy of `koziev` of `snapshot`: the tagger of RUAccent's rules,
    Python code that RUAccent imports as `ruaccent.koziev` and that finds its data
    next to its file with links resolved, so it cannot run from the Hugging Face
    cache, whose files are links.
    """
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    folder = cache / "voxtream" / "ruaccent" / REVISION[:12]
    if not (folder / "koziev").is_dir():
        folder.mkdir(parents=True, exist_ok=True)
        partial = folder / f"koziev.{os.getpid()}.partial"
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(snapshot / "koziev", partial)  # the files, not the links
        try:
            partial.rename(folder / "koziev")
        except OSError:  # another process copied it first
            shutil.rmtree(partial, ignore_errors=True)
    return folder


def _module_folder(folder: Path) -> None:
    """
    Have RUAccent take `koziev` from `folder`: it looks for it (and downloads it) in
    the folder of its module and imports it from its package.
    """
    import ruaccent
    import ruaccent.ruaccent as module

    module.__file__ = str(folder / "ruaccent.py")
    if str(folder) not in ruaccent.__path__:
        ruaccent.__path__.append(str(folder))


def load(
    model: str = MODEL,
    device: str = "CPU",
    workdir: Optional[str] = None,
    threads: Optional[int] = None,
):
    """
    RUAccent with the homograph model `model`, the full dictionary and the rules.

    `threads` limits the CPU threads of each of its four networks (all cores if not
    given). The model files are read from `workdir`, where RUAccent downloads them on
    the first call, the tagger of its rules (`koziev`) from its package folder. Without
    `workdir` both come from the Hugging Face cache (`hub_snapshot`, `koziev_folder`).
    """
    if device == "CUDA":
        # the CUDA and cuDNN libraries onnxruntime needs are the ones torch ships
        import torch  # noqa: F401
    import onnxruntime
    import ruaccent
    from ruaccent import (
        accent_model,
        omograph_model,
        stress_usage_model,
        yo_homograph_model,
    )

    def session(path, providers=None, **kwargs):
        options = onnxruntime.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        options.log_severity_level = 3
        return onnxruntime.InferenceSession(
            path, sess_options=options, providers=providers, **kwargs
        )

    for module in (
        accent_model,
        omograph_model,
        stress_usage_model,
        yo_homograph_model,
    ):
        module.InferenceSession = session  # type: ignore[attr-defined]

    if workdir is None:
        snapshot = hub_snapshot(model)
        workdir = str(snapshot)
        _module_folder(koziev_folder(snapshot))
    accent = ruaccent.RUAccent()
    accent.load(
        omograph_model_size=model,
        use_dictionary=True,
        tiny_mode=False,
        device=device,
        workdir=workdir,
    )
    if device == "CUDA":
        for name in ("omograph_model", "stress_usage_predictor"):
            providers = getattr(accent, name).session.get_providers()
            if "CUDAExecutionProvider" not in providers:
                raise RuntimeError(f"RUAccent: {name} is not on the GPU: {providers}")
    return repair(accent)


def stress(
    accent, text: str, words: List[str]
) -> Tuple[str, List[str], Dict[str, int]]:
    """The stressed text of an utterance and the stressed form of each of its words."""
    counts = {"missing": 0, "retried": 0, "failed": 0}
    try:
        stressed = accent.process_all(text)
    except Exception:
        # most often a sentence longer than the models read; its words in pieces
        counts["retried"] = 1
        parts = []
        for piece in pieces(words):
            try:
                parts.append(accent.process_all(" ".join(piece)))
            except Exception:
                counts["failed"] += len(piece)
                parts.append(" ".join(piece))
        stressed = " ".join(parts)
    forms, counts["missing"] = stressed_words(stressed, words)
    return stressed, forms, counts


# ---------------------------------------------------------------------------
# the stress on the phonemes
# ---------------------------------------------------------------------------


def unmarked(phone: str) -> str:
    """A phoneme without its stress mark, whichever it has."""
    return phone.lstrip(ESPEAK_STRESS + RU_STRESS)


def stressed_vowels(form: str) -> Optional[Tuple[List[int], int]]:
    """
    Which vowel letters of a form of RUAccent are stressed, and how many it has.

    `([1], 3)` for "зам+очек": the second of three vowels. None for a form without a
    Cyrillic vowel, or with a mark that does not stand before one.
    """
    stressed, vowels = [], 0
    for k, ch in enumerate(form):
        if ch == MARK:
            if k + 1 >= len(form) or form[k + 1] not in VOWEL_LETTERS:
                return None
            stressed.append(vowels)
        elif ch in VOWEL_LETTERS:
            vowels += 1
    return (stressed, vowels) if vowels else None


def nuclei(phones: List[str]) -> List[int]:
    """The phonemes of a word that are the vowels of its syllables."""
    return [
        k
        for k, phone in enumerate(phones)
        if unmarked(phone) != SOFT_SIGN and any(ch in VOWEL_PHONES for ch in phone)
    ]


def place_stress(
    phones: List[str], form: Optional[str] = None
) -> Tuple[List[str], str]:
    """
    The phonemes of a word with the Russian stress mark, and where it came from:
    "ruaccent", "unstressed" (RUAccent gave the word no stress) or "espeak".
    """
    found = stressed_vowels(form) if form else None
    if found is not None:
        stressed, vowels = found
        at = nuclei(phones)
        if len(at) == vowels:
            marked = {at[k] for k in stressed}
            out = [
                (RU_STRESS if k in marked else "") + unmarked(phone)
                for k, phone in enumerate(phones)
            ]
            return out, "ruaccent" if marked else "unstressed"
    # the positions of espeak-ng: the primary stress, or the secondary if that is all
    kept = "ˈ" if any(phone[:1] in ("ˈ", RU_STRESS) for phone in phones) else "ˌ"
    out = [
        (RU_STRESS if phone[:1] in (kept, RU_STRESS) and phone[:1] else "")
        + unmarked(phone)
        for phone in phones
    ]
    return out, "espeak"


def split_written_stress(text: str) -> Tuple[str, str]:
    """
    A text whose writer marked stresses in it ("к+ошка", "+это"): the text without
    those marks, to be read, and the text with them and no other "+", for
    `written_forms`.

    A "+" is a stress mark when a Cyrillic vowel follows it and it stands in a Cyrillic
    word or opens a word. Every other one ("2 + 2", "C++", "5+один") stays in the text
    that is read.
    """
    clean, marked = [], []
    for k, ch in enumerate(text):
        if ch != MARK:
            clean.append(ch)
            marked.append(ch)
            continue
        before = text[k - 1] if k else " "
        in_word = "а" <= fold(before) <= "я" or not (before.isalnum() or before == MARK)
        if in_word and text[k + 1 : k + 2] in VOWEL_LETTERS:
            marked.append(ch)
        else:
            clean.append(ch)
            marked.append(" ")
    return "".join(clean), "".join(marked)


def written_forms(marked: str, words: List[str]) -> List[Optional[str]]:
    """
    The form the writer gave every word of `words`, None for a word without a mark.

    Args:
        marked: the second text of `split_written_stress`
        words: the words of the first one, as the front end cut them
    """
    forms, _ = stressed_words(marked, words)
    return [form if MARK in form else None for form in forms]


def merge_forms(
    phones: List[List[str]],
    written: List[Optional[str]],
    forms: Optional[List[str]] = None,
) -> List[Optional[str]]:
    """
    The forms of the writer before those of RUAccent, one per word.

    A written form is taken if it can be put on the phonemes of its word: as many
    vowel letters as the word has vowels. One that cannot ("к+ошкаа" read as two
    syllables) leaves the word to RUAccent. Without `forms` the other words keep the
    stress of espeak-ng (None).
    """
    if forms is None or len(forms) != len(phones):
        forms = [None] * len(phones)  # type: ignore[list-item]
    out: List[Optional[str]] = []
    for word, own, form in zip(phones, written, forms):
        found = stressed_vowels(own) if own else None
        fits = found is not None and found[0] and found[1] == len(nuclei(word))
        out.append(own if fits else form)
    return out


def mark_stress(
    phones: List[List[str]], forms: Optional[List[Optional[str]]] = None
) -> List[List[str]]:
    """
    The phonemes of the words of a Russian text with the Russian stress mark.

    `forms` are the words as RUAccent stressed them, one per word (`stress()`); without
    them, or if they are not as many as the words, the stress stays where espeak-ng
    put it, as it does for a word whose form is None.
    """
    if forms is None or len(forms) != len(phones):
        return [place_stress(word)[0] for word in phones]
    return [place_stress(word, form)[0] for word, form in zip(phones, forms)]
