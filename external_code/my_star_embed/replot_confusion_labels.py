#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from label_utils import PAPER_TEXT_LABELS, set_class_ticklabels


def load_labels(path: Path, n_classes: int) -> List[str]:
    for parent in [path.parent, *path.parents]:
        label_path = parent / "text_labels.json"
        if label_path.exists():
            labels = json.loads(label_path.read_text(encoding="utf-8"))
            if len(labels) == n_classes:
                return [str(label) for label in labels]

    if n_classes == len(PAPER_TEXT_LABELS):
        return list(PAPER_TEXT_LABELS)
    return [str(i) for i in range(n_classes)]


def default_pdf_path(pkl_path: Path) -> Path:
    name = pkl_path.name
    if name == "confusion_data.pkl":
        return pkl_path.with_name("confusion.pdf")
    return pkl_path.with_suffix(".pdf")


def plot_confusion(matrix: np.ndarray, labels: List[str], out_path: Path) -> None:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got shape={matrix.shape}")

    row_sum = matrix.sum(axis=1, keepdims=True)
    if np.nanmax(matrix) > 1.0 or not np.allclose(row_sum[row_sum > 0], 1.0, atol=1e-3):
        matrix = np.divide(matrix, row_sum, out=np.zeros_like(matrix), where=row_sum != 0)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        xticklabels=False,
        yticklabels=False,
        vmin=0.0,
        vmax=1.0,
        ax=ax,
    )
    set_class_ticklabels(ax, labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate StarEmbed confusion PDFs with paper class-name ticks.")
    parser.add_argument("--root", required=True, help="Result directory to scan recursively.")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(root)

    paths = sorted(root.rglob("*confusion*.pkl"))
    for pkl_path in paths:
        with pkl_path.open("rb") as handle:
            matrix = pickle.load(handle)
        matrix = np.asarray(matrix)
        labels = load_labels(pkl_path, int(matrix.shape[0]))
        out_path = default_pdf_path(pkl_path)
        print(f"{pkl_path} -> {out_path} labels={labels}")
        if not args.dry_run:
            plot_confusion(matrix, labels, out_path)


if __name__ == "__main__":
    main()

