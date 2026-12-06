"""
The package is described in pyproject.toml. This adds one step to its build: the configs
and the assets it reads at run time, which live at the root of the repository, are
copied into the wheel as `voxtream/_resources` (`voxtream/resources.py` finds them).
"""

import glob
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
RESOURCES = [
    "configs/*.json",
    "assets/audio/*.flac",
    "assets/default_texts.json",
    "assets/examples.json",
    "assets/language_detection/*.npz",
    "assets/benchmark/*",
]


class BuildPyWithResources(build_py):
    def run(self):
        super().run()
        if getattr(self, "editable_mode", False):
            return  # an editable install reads them from the checkout
        target = Path(self.build_lib) / "voxtream" / "_resources"
        for pattern in RESOURCES:
            for name in sorted(glob.glob(pattern, root_dir=ROOT)):
                dest = target / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, dest)


setup(cmdclass={"build_py": BuildPyWithResources})
