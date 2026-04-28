"""Helpers for loading serialized models from disk."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any


SUPPORTED_MODEL_EXTENSIONS = {".joblib", ".pkl", ".pickle"}


def load_model(model_path: Path) -> Any:
    """Load a serialized model from disk.

    Supported formats:
    - .joblib
    - .pkl
    - .pickle

    Parameters
    ----------
    model_path:
        Path to the serialized model file.

    Returns
    -------
    Any
        The deserialized model object.
    """
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file does not exist: {model_path}"
        )

    if not model_path.is_file():
        raise ValueError(
            f"Expected a file path, got: {model_path}"
        )

    suffix = model_path.suffix.lower()

    if suffix not in SUPPORTED_MODEL_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_MODEL_EXTENSIONS))
        raise ValueError(
            f"Unsupported model format for {model_path}. "
            f"Supported extensions are: {supported}."
        )

    if suffix == ".joblib":
        try:
            import joblib
        except ImportError as exc:
            raise ImportError(
                "Loading '.joblib' files requires the 'joblib' package. "
                "Add it to requirements.txt if needed."
            ) from exc

        return joblib.load(model_path)

    with model_path.open("rb") as file_handle:
        return pickle.load(file_handle)