"""Versioned model storage: registry/v0001/, v0002/, ...

Model files are joblib pickles. Loading a pickle can run code, so this module
only loads files it saved itself, and refuses any file whose SHA-256 does not
match the hash written in metadata.json at save time.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
from pathlib import Path
from typing import Any

import joblib

MODEL_FILE = "model.joblib"
META_FILE = "metadata.json"
CARD_FILE = "MODEL_CARD.md"
_VERSION_RE = re.compile(r"^v(\d{4})$")


class VersionNotFoundError(LookupError):
    pass


class IntegrityError(RuntimeError):
    pass


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def library_versions() -> dict[str, str]:
    import numpy
    import pandas
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def list_versions(root: str | Path) -> list[str]:
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if _VERSION_RE.match(p.name))


def save_version(
    model, metadata: dict[str, Any], root: str | Path, card_writer=None
) -> str:
    """Save into the next free version folder. Never overwrites."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    existing = list_versions(root)
    number = int(existing[-1][1:]) + 1 if existing else 1
    version = f"v{number:04d}"
    folder = root / version
    folder.mkdir(exist_ok=False)  # fails rather than overwrite

    model_path = folder / MODEL_FILE
    joblib.dump(model, model_path)
    meta = dict(metadata)
    meta["version"] = version
    meta["library_versions"] = library_versions()
    meta["model_file"] = MODEL_FILE
    meta["model_sha256"] = sha256_file(model_path)
    (folder / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if card_writer is not None:
        (folder / CARD_FILE).write_text(card_writer(meta), encoding="utf-8")
    return version


def resolve_version(root: str | Path, version: str | None = None) -> str:
    available = list_versions(root)
    if not available:
        raise VersionNotFoundError(f"No model versions found in {root!s}.")
    if version in (None, "", "latest"):
        return available[-1]
    if version not in available:
        raise VersionNotFoundError(
            f"Model version {version!r} does not exist in {root!s}. "
            f"Available versions: {', '.join(available)}."
        )
    return version


def load_metadata(root: str | Path, version: str | None = None) -> dict[str, Any]:
    version = resolve_version(root, version)
    path = Path(root) / version / META_FILE
    return json.loads(path.read_text(encoding="utf-8"))


def load_version(root: str | Path, version: str | None = None):
    """Return (model, metadata). Refuses a model file whose hash has changed."""
    version = resolve_version(root, version)
    meta = load_metadata(root, version)
    model_path = Path(root) / version / meta["model_file"]
    actual = sha256_file(model_path)
    if actual != meta["model_sha256"]:
        raise IntegrityError(
            f"Refusing to load {model_path}: its SHA-256 is {actual[:12]}..., "
            f"but metadata.json expects {meta['model_sha256'][:12]}.... "
            "The file was changed or damaged after it was saved."
        )
    return joblib.load(model_path), meta
