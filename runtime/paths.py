"""Where ARIA keeps its data — resolved once, absolutely, for every module.

Paths are absolute, never relative to the working directory. An assistant is
invoked from anywhere on the machine, and a relative ``data/`` would create a
second, empty store next to wherever it was launched and then report "not
provisioned" for a model already sitting on disk.

The root is the project directory (the parent of this package) unless
``ARIA_HOME`` overrides it.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    """Absolute root of ARIA's on-disk state."""
    override = os.environ.get("ARIA_HOME")
    return Path(override).expanduser().resolve() if override else PROJECT_ROOT / "data"


def sub(*parts: str, create: bool = False) -> Path:
    """A path under the data root, optionally creating the directory."""
    path = data_dir().joinpath(*parts)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir() -> Path:
    return sub("models")


def index_dir() -> Path:
    return sub("index")


def plans_dir() -> Path:
    return sub("plans")


def calibration_dir() -> Path:
    return sub("calibration")


def tuning_dir() -> Path:
    return sub("tuning")


def workspace_dir() -> Path:
    """Scratch space the assistant may write to without asking."""
    return PROJECT_ROOT / "workspace"
