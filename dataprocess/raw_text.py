import json
from pathlib import Path

import numpy as np


def load_raw_texts(raw_dir, *, allow_pickle=False):
    """Read one node-ordered text array from the dataset's raw directory."""
    raw_dir = Path(raw_dir)
    json_path = raw_dir / "x_text.json"
    numpy_path = raw_dir / "x_text.npy"
    if json_path.is_file():
        if numpy_path.is_file():
            raise ValueError(f"{raw_dir}: provide only one of x_text.json and x_text.npy")
        with json_path.open(encoding="utf-8") as stream:
            texts = json.load(stream)
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            raise ValueError(f"{json_path}: expected an array of text strings in node order")
        return np.asarray(texts, dtype=object)
    if numpy_path.is_file():
        return np.load(numpy_path, allow_pickle=allow_pickle)
    raise FileNotFoundError(f"{raw_dir}: missing x_text.json or x_text.npy")
