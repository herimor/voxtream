"""
The files of the repository the package reads at run time: the generator, app and
speaking-rate configs, and the assets (example voices, default texts, the language
detector, the benchmark set).

They live at the root of the repository (`configs/`, `assets/`). A wheel carries a copy
of them in `voxtream/_resources` (`setup.py`), so an installed package finds the same
files without a checkout. A path is looked up as given first, so a file of the working
directory, or one named outside the repository, wins over the copy.
"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
# the copy of a wheel, then the root of a checkout (an editable install included)
RESOURCE_ROOTS = (PACKAGE_DIR / "_resources", PACKAGE_DIR.parent)


def resource_path(relative: str | Path) -> Path:
    """A file of the repository by its path from the root ("configs/generator.json");
    the path at the root of the checkout if no copy has it."""
    for root in RESOURCE_ROOTS:
        path = root / relative
        if path.exists():
            return path
    return RESOURCE_ROOTS[-1] / relative


def find_file(path: str | Path) -> Path:
    """`path` as given if it exists, else the file of the repository it names when it
    is relative ("assets/audio/english_male.flac"); `path` unchanged when neither is."""
    path = Path(path)
    if path.exists() or path.is_absolute():
        return path
    found = resource_path(path)
    return found if found.exists() else path
