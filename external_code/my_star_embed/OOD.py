#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np

SKLEARN_IMPORT_ERROR: Exception | None = None
try:
    from sklearn.ensemble import IsolationForest
except Exception as exc:  # pragma: no cover
    SKLEARN_IMPORT_ERROR = exc


def load_npz_splits(emb_dir: str) -> Dict[str, str]:
    npzs = glob.glob(os.path.join(emb_dir, "*.npz"))
    if not npzs:
        raise FileNotFoundError(f"No .npz files found in: {emb_dir}")

    paths: Dict[str, str] = {}
    for file_path in npzs:
        name = os.path.basename(file_path).lower()
        if "train" in name:
            paths["train"] = file_path
        elif "validation" in name or "val" in name:
            paths["validation"] = file_path
        elif "test" in name:
            paths["test"] = file_path
        elif "anom" in name or "anomaly" in name:
            paths["anom"] = file_path

    missing = [key for key in ("train", "test", "anom") if key not in paths]
    if missing:
        raise FileNotFoundError(f"Missing required split files: {missing}. Found: {paths}")
    return paths


def choose_embedding(npz_obj, scenario: str) -> np.ndarray:
    key = "x" if scenario == "concat" else "x_avg"
    if key not in npz_obj:
        raise KeyError(f"Key '{key}' not found in npz. Available keys: {list(npz_obj.keys())}")
    return np.asarray(npz_obj[key], dtype=np.float32)


def _clean_rows(X: np.ndarray, y: np.ndarray, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    keep = np.all(np.isfinite(X), axis=1)
    dropped = int((~keep).sum())
    if dropped > 0:
        print(f"[Clean] {split_name}: dropped {dropped} rows with NaN/Inf")
    return X[keep], y[keep]


def purity_at_top_percentile(scores: np.ndarray, mask: np.ndarray, percentile: float) -> float:
    n = len(scores)
    k = max(1, int(np.ceil(percentile / 100.0 * n)))
    top_idx = np.argsort(scores)[::-1][:k]
    return float(mask[top_idx].mean())


def run_ood_benchmark(emb_dir: str, seed: int, scenario: str = "concat") -> Dict[str, float]:
    paths = load_npz_splits(emb_dir)
    print(f"[Found splits] train={paths['train']} test={paths['test']} anom={paths['anom']}")

    with np.load(paths["train"], allow_pickle=True) as train_npz:
        X_train = choose_embedding(train_npz, scenario)
        y_train = np.asarray(train_npz["y"])
    with np.load(paths["test"], allow_pickle=True) as test_npz:
        X_test = choose_embedding(test_npz, scenario)
        y_test = np.asarray(test_npz["y"])
    with np.load(paths["anom"], allow_pickle=True) as anom_npz:
        X_anom = choose_embedding(anom_npz, scenario)
        y_anom = np.asarray(anom_npz["y"])

    X_train, y_train = _clean_rows(X_train, y_train, "train")
    X_test, y_test = _clean_rows(X_test, y_test, "test")
    X_anom, y_anom = _clean_rows(X_anom, y_anom, "anom")

    X_combined_test = np.concatenate([X_test, X_anom], axis=0)
    ood_mask = np.concatenate(
        [np.zeros(len(X_test), dtype=bool), np.ones(len(X_anom), dtype=bool)],
        axis=0,
    )

    models = {}
    for class_id in np.unique(np.asarray(y_train)):
        idx = np.where(np.asarray(y_train) == class_id)[0]
        forest = IsolationForest(n_estimators=200, random_state=seed)
        forest.fit(X_train[idx])
        models[int(class_id)] = forest

    score_mat = np.column_stack([models[class_id].decision_function(X_combined_test) for class_id in sorted(models.keys())])
    ood_score = -score_mat.min(axis=1)

    result = {
        "purity_top_1pct": purity_at_top_percentile(ood_score, ood_mask, 1),
        "purity_top_5pct": purity_at_top_percentile(ood_score, ood_mask, 5),
        "purity_top_10pct": purity_at_top_percentile(ood_score, ood_mask, 10),
        "ood_base_rate": float(ood_mask.mean()),
    }
    print(
        f"[seed={seed}] Purity@1%={result['purity_top_1pct']:.3f} "
        f"Purity@5%={result['purity_top_5pct']:.3f} "
        f"Purity@10%={result['purity_top_10pct']:.3f} "
        f"base={result['ood_base_rate']:.3f}"
    )
    return result


def aggregate_results(per_seed: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = per_seed[0].keys()
    out: Dict[str, Dict[str, float]] = {}
    for key in keys:
        values = np.asarray([result[key] for result in per_seed], dtype=np.float64)
        out[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StarEmbed OOD benchmark on NPZ embedding splits.")
    parser.add_argument("--emb_dir", type=str, required=True)
    parser.add_argument("--scenario", type=str, default="concat", choices=["concat", "avg"])
    parser.add_argument("--seeds", type=str, default="0,42,123")
    parser.add_argument("--out_dir", type=str, default="OOD_results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if SKLEARN_IMPORT_ERROR is not None:
        raise RuntimeError("scikit-learn is required to run my_star_embed/OOD.py") from SKLEARN_IMPORT_ERROR
    seeds = [int(token.strip()) for token in args.seeds.split(",") if token.strip()]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed = []
    for seed in seeds:
        result = run_ood_benchmark(args.emb_dir, seed=seed, scenario=args.scenario)
        result_with_seed = {"seed": seed, **result}
        per_seed.append(result_with_seed)

    aggregated = aggregate_results([{key: value for key, value in result.items() if key != "seed"} for result in per_seed])

    (out_dir / "report_per_seed.json").write_text(json.dumps(per_seed, indent=2), encoding="utf-8")
    (out_dir / "report_aggregated.json").write_text(json.dumps(aggregated, indent=2), encoding="utf-8")
    print(json.dumps(aggregated, indent=2))


if __name__ == "__main__":
    main()
