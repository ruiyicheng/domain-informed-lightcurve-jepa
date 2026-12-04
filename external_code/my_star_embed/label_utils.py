from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


CLASS_NAME_BY_ID: Dict[int, str] = {
    1: "EW",
    2: "EA",
    4: "RRab",
    5: "RRc",
    6: "RRd",
    8: "RS_CVn",
    13: "LPV",
}

PAPER_CLASS_ORDER: List[int] = [1, 2, 4, 5, 6, 8, 13]
PAPER_TEXT_LABELS: List[str] = [CLASS_NAME_BY_ID[label] for label in PAPER_CLASS_ORDER]


def to_int_labels(y) -> np.ndarray:
    y = np.asarray(y)
    if np.issubdtype(y.dtype, np.integer):
        return y.astype(np.int64)
    return np.array([int(str(value)) for value in y.tolist()], dtype=np.int64)


def labels_from_npz(npz_obj) -> np.ndarray:
    """Prefer original StarEmbed class IDs saved as y_str over legacy 0..C-1 y."""
    if "y_str" in npz_obj:
        return to_int_labels(npz_obj["y_str"])
    if "y" not in npz_obj:
        keys = list(npz_obj.files) if hasattr(npz_obj, "files") else list(npz_obj.keys())
        raise KeyError(f"Key 'y' not found in npz. Available keys: {keys}")
    return to_int_labels(npz_obj["y"])


def build_label_remap(y_all) -> Tuple[Dict[int, int], List[str]]:
    y_all = to_int_labels(y_all)
    uniq = sorted(set(int(value) for value in y_all.tolist()))

    if all(label in CLASS_NAME_BY_ID for label in uniq):
        ordered = [label for label in PAPER_CLASS_ORDER if label in uniq]
        ordered.extend(label for label in uniq if label not in PAPER_CLASS_ORDER)
        text_labels = [CLASS_NAME_BY_ID[label] for label in ordered]
        label_to_idx = {label: idx for idx, label in enumerate(ordered)}
        return label_to_idx, text_labels

    ordered = uniq
    text_labels = [str(label) for label in ordered]
    label_to_idx = {label: idx for idx, label in enumerate(ordered)}
    return label_to_idx, text_labels


def remap_y(y, label_to_idx: Dict[int, int]) -> np.ndarray:
    y = to_int_labels(y)
    out = np.empty_like(y, dtype=np.int64)
    for idx, value in enumerate(y.tolist()):
        label = int(value)
        if label not in label_to_idx:
            raise ValueError(f"Label {label} not in label_to_idx keys: {sorted(label_to_idx.keys())}")
        out[idx] = label_to_idx[label]
    return out


def write_text_labels(out_dir: str | Path, text_labels: List[str]) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "text_labels.json").write_text(json.dumps(text_labels, indent=2), encoding="utf-8")


def set_class_ticklabels(ax, text_labels: List[str]) -> None:
    positions = np.arange(len(text_labels)) + 0.5
    ax.set_xticks(positions)
    ax.set_yticks(positions)
    ax.set_xticklabels(text_labels, rotation=45, ha="right")
    ax.set_yticklabels(text_labels, rotation=0)
