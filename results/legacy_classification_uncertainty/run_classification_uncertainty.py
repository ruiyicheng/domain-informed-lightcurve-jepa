#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
MY_STAR_EMBED = ROOT.parent / "my_star_embed"
sys.path.insert(0, str(MY_STAR_EMBED))

from label_utils import build_label_remap, labels_from_npz, remap_y  # noqa: E402


SEEDS = [42, 100, 200, 300, 400]


@dataclass(frozen=True)
class RowSpec:
    label: str
    emb_dir: Path
    mlp_best_run: Path
    rf_summary: Path


ROWS = [
    RowSpec(
        "Hand-crafted",
        ROOT.parent / "hand_crafted_feature" / "handcrafted_out",
        ROOT.parent / "hand_crafted_feature" / "handcrafted_out" / "mlp" / "best_run.txt",
        ROOT.parent / "hand_crafted_feature" / "handcrafted_out" / "rf" / "handcrafted_out_concat_seed42_20260104_134113" / "rf_summary.json",
    ),
    RowSpec(
        "Chronos-2",
        ROOT.parent / "Chronos-2" / "emb",
        ROOT.parent / "Chronos-2" / "mlp" / "best_run.txt",
        ROOT.parent / "Chronos-2" / "rf" / "emb_concat_seed42_20260104_142112" / "rf_summary.json",
    ),
    RowSpec(
        "Chronos-Bolt",
        ROOT.parent / "Chronos-bolt",
        ROOT.parent / "my_star_embed" / "sweep_results_npz" / "best_run.txt",
        ROOT.parent / "my_star_embed" / "rf_results_npz" / "Chronos-bolt_concat_seed42_20251231_005032" / "rf_summary.json",
    ),
    RowSpec(
        "Astromer-2",
        ROOT.parent / "astromer-2" / "starembed_embeddings_astromer2_no_starembed_overlap_exp10_size",
        ROOT.parent / "astromer-2" / "starembed_embeddings_astromer2_no_starembed_overlap_exp10_size" / "benchmark" / "x" / "mlp" / "best_run.txt",
        ROOT.parent / "astromer-2" / "starembed_embeddings_astromer2_no_starembed_overlap_exp10_size" / "benchmark" / "x" / "rf" / "starembed_embeddings_astromer2_no_starembed_overlap_exp10_size_concat_seed42_20260621_063717" / "rf_summary.json",
    ),
    RowSpec(
        "FALCO",
        ROOT.parent / "falco" / "starembed_embeddings_falco_no_starembed_overlap_exp10_size",
        ROOT.parent / "falco" / "starembed_embeddings_falco_no_starembed_overlap_exp10_size" / "benchmark" / "x" / "mlp" / "best_run.txt",
        ROOT.parent / "falco" / "starembed_embeddings_falco_no_starembed_overlap_exp10_size" / "benchmark" / "x" / "rf" / "starembed_embeddings_falco_no_starembed_overlap_exp10_size_concat_seed42_20260621_055848" / "rf_summary.json",
    ),
    RowSpec(
        "Without C-RoPE",
        ROOT / "runs" / "EXP22_lejepa_no_crope_mean_pooling_no_group_no_starembed_overlap_starembed_features",
        ROOT / "runs" / "EXP22_lejepa_no_crope_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "mlp" / "best_run.txt",
        ROOT / "runs" / "EXP22_lejepa_no_crope_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "rf" / "EXP22_lejepa_no_crope_mean_pooling_no_group_no_starembed_overlap_starembed_features_concat_seed42_20260623_004730" / "rf_summary.json",
    ),
    RowSpec(
        "Without EANE",
        ROOT / "runs" / "EXP23_lejepa_no_erroraware_numeric_embedding_mean_pooling_no_group_no_starembed_overlap_starembed_features",
        ROOT / "runs" / "EXP23_lejepa_no_erroraware_numeric_embedding_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "mlp" / "best_run.txt",
        ROOT / "runs" / "EXP23_lejepa_no_erroraware_numeric_embedding_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "rf" / "EXP23_lejepa_no_erroraware_numeric_embedding_mean_pooling_no_group_no_starembed_overlap_starembed_features_concat_seed42_20260623_013653" / "rf_summary.json",
    ),
    RowSpec(
        "Without raw",
        ROOT / "runs" / "EXP24_lejepa_no_raw_branch_mean_pooling_no_group_no_starembed_overlap_starembed_features",
        ROOT / "runs" / "EXP24_lejepa_no_raw_branch_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "mlp" / "best_run.txt",
        ROOT / "runs" / "EXP24_lejepa_no_raw_branch_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "rf" / "EXP24_lejepa_no_raw_branch_mean_pooling_no_group_no_starembed_overlap_starembed_features_concat_seed42_20260623_021700" / "rf_summary.json",
    ),
    RowSpec(
        "Without PF",
        ROOT / "runs" / "EXP25_lejepa_no_phase_folding_branch_mean_pooling_no_group_no_starembed_overlap_starembed_features",
        ROOT / "runs" / "EXP25_lejepa_no_phase_folding_branch_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "mlp" / "best_run.txt",
        ROOT / "runs" / "EXP25_lejepa_no_phase_folding_branch_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "rf" / "EXP25_lejepa_no_phase_folding_branch_mean_pooling_no_group_no_starembed_overlap_starembed_features_concat_seed42_20260623_025356" / "rf_summary.json",
    ),
    RowSpec(
        "Without GLS",
        ROOT / "runs" / "EXP26_lejepa_no_gls_branch_mean_pooling_no_group_no_starembed_overlap_starembed_features",
        ROOT / "runs" / "EXP26_lejepa_no_gls_branch_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "mlp" / "best_run.txt",
        ROOT / "runs" / "EXP26_lejepa_no_gls_branch_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "rf" / "EXP26_lejepa_no_gls_branch_mean_pooling_no_group_no_starembed_overlap_starembed_features_concat_seed42_20260623_033440" / "rf_summary.json",
    ),
    RowSpec(
        "CLIP loss",
        ROOT / "runs" / "EXP27_clip_only_mean_pooling_no_group_no_starembed_overlap_starembed_features",
        ROOT / "runs" / "EXP27_clip_only_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "mlp" / "best_run.txt",
        ROOT / "runs" / "EXP27_clip_only_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "rf" / "EXP27_clip_only_mean_pooling_no_group_no_starembed_overlap_starembed_features_concat_seed42_20260623_042108" / "rf_summary.json",
    ),
    RowSpec(
        "Our full model",
        ROOT / "runs" / "EXP21_lejepa_mean_pooling_no_group_no_starembed_overlap_starembed_features",
        ROOT / "runs" / "EXP21_lejepa_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "mlp" / "best_run.txt",
        ROOT / "runs" / "EXP21_lejepa_mean_pooling_no_group_no_starembed_overlap_starembed_features" / "benchmark" / "x" / "rf" / "EXP21_lejepa_mean_pooling_no_group_no_starembed_overlap_starembed_features_concat_seed42_20260621_232220" / "rf_summary.json",
    ),
]


def slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def parse_mlp_best(best_run_path: Path) -> dict[str, Any]:
    text = best_run_path.read_text(encoding="utf-8")
    log_dir = None
    for line in text.splitlines():
        if line.startswith("log_dir="):
            log_dir = line.split("=", 1)[1].strip()
            break
    if not log_dir:
        raise ValueError(f"No log_dir in {best_run_path}")
    m = re.search(r"_bs(?P<bs>\d+)_lr(?P<lr>[0-9.eE+-]+)_do(?P<dropout>[0-9.eE+-]+)_s\d+", log_dir)
    if not m:
        raise ValueError(f"Could not parse MLP hyperparams from {log_dir}")
    return {
        "batch_size": int(m.group("bs")),
        "lr": float(m.group("lr")),
        "dropout": float(m.group("dropout")),
        "original_log_dir": log_dir,
    }


def load_split_paths(emb_dir: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for path in emb_dir.glob("*.npz"):
        name = path.name.lower()
        if "train" in name:
            paths["train"] = path
        elif "validation" in name or "val" in name:
            paths["validation"] = path
        elif "test" in name:
            paths["test"] = path
    missing = [key for key in ("train", "validation", "test") if key not in paths]
    if missing:
        raise FileNotFoundError(f"{emb_dir} missing NPZ split(s): {missing}; found={sorted(p.name for p in emb_dir.glob('*.npz'))}")
    return paths


def choose_x(npz_obj: Any) -> np.ndarray:
    if "x" not in npz_obj:
        raise KeyError(f"NPZ missing x; keys={list(npz_obj.keys())}")
    return np.asarray(npz_obj["x"], dtype=np.float32)


def load_arrays(emb_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    paths = load_split_paths(emb_dir)
    arrays = []
    labels = []
    for split in ("train", "validation", "test"):
        with np.load(paths[split], allow_pickle=True) as data:
            x = choose_x(data)
            y = labels_from_npz(data)
        mask = np.all(np.isfinite(x), axis=1)
        arrays.append(x[mask])
        labels.append(y[mask])

    label_to_idx, text_labels = build_label_remap(np.concatenate([labels[0], labels[1]], axis=0))
    y_train = remap_y(labels[0], label_to_idx)
    y_val = remap_y(labels[1], label_to_idx)
    y_test = remap_y(labels[2], label_to_idx)
    return arrays[0], y_train, arrays[1], y_val, arrays[2], y_test, text_labels


def metric_row(report: dict[str, Any], method: str, seed: int, row_label: str) -> dict[str, Any]:
    acc = float(report["accuracy"])
    macro = report["macro avg"]
    return {
        "model": row_label,
        "method": method,
        "seed": seed,
        "accuracy": acc,
        "recall_macro": float(macro["recall"]),
        "precision_macro": float(macro["precision"]),
        "macro_f1": float(macro["f1-score"]),
    }


def save_report(report: dict[str, Any], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report).T.to_csv(out_csv)


def metric_row_from_csv(report_csv: Path, method: str, seed: int, row_label: str) -> dict[str, Any]:
    df = pd.read_csv(report_csv, index_col=0)
    return {
        "model": row_label,
        "method": method,
        "seed": seed,
        "accuracy": float(df.loc["accuracy", "f1-score"]),
        "recall_macro": float(df.loc["macro avg", "recall"]),
        "precision_macro": float(df.loc["macro avg", "precision"]),
        "macro_f1": float(df.loc["macro avg", "f1-score"]),
    }


def run_linear_and_rf(out_dir: Path, rows: list[RowSpec]) -> None:
    records: list[dict[str, Any]] = []
    for row in rows:
        print(f"[linear/rf] {row.label}", flush=True)
        X_train, y_train, X_val, y_val, X_test, y_test, text_labels = load_arrays(row.emb_dir)
        labels = list(range(len(text_labels)))
        X_train_full = np.concatenate([X_train, X_val], axis=0)
        y_train_full = np.concatenate([y_train, y_val], axis=0)

        with row.rf_summary.open("r", encoding="utf-8") as f:
            best_params = json.load(f)["best_params"]

        for seed in SEEDS:
            seed_dir = out_dir / "raw" / slug(row.label) / f"seed{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)

            logistic_path = seed_dir / "logistic_metrics_report.csv"
            knn_path = seed_dir / "knn_metrics_report.csv"
            if seed != SEEDS[0]:
                base_dir = out_dir / "raw" / slug(row.label) / f"seed{SEEDS[0]}"
                base_logistic = base_dir / "logistic_metrics_report.csv"
                base_knn = base_dir / "knn_metrics_report.csv"
                if base_logistic.exists() and not logistic_path.exists():
                    shutil.copy2(base_logistic, logistic_path)
                if base_knn.exists() and not knn_path.exists():
                    shutil.copy2(base_knn, knn_path)

            if not logistic_path.exists() or not knn_path.exists():
                scaler = StandardScaler()
                X_train_s = scaler.fit_transform(X_train_full)
                X_test_s = scaler.transform(X_test)

                if not logistic_path.exists():
                    logistic = LogisticRegression(
                        max_iter=5000,
                        class_weight="balanced",
                        random_state=seed,
                        n_jobs=-1,
                    )
                    logistic.fit(X_train_s, y_train_full)
                    pred = logistic.predict(X_test_s)
                    report = classification_report(y_test, pred, labels=labels, target_names=text_labels, output_dict=True, zero_division=0)
                    save_report(report, logistic_path)

                if not knn_path.exists():
                    knn = KNeighborsClassifier(n_neighbors=5)
                    knn.fit(X_train_s, y_train_full)
                    pred = knn.predict(X_test_s)
                    report = classification_report(y_test, pred, labels=labels, target_names=text_labels, output_dict=True, zero_division=0)
                    save_report(report, knn_path)

            records.append(metric_row_from_csv(logistic_path, "Logistic", seed, row.label))
            records.append(metric_row_from_csv(knn_path, "k-NN", seed, row.label))

            rf_path = seed_dir / "rf_metrics_report.csv"
            original_rf_report = row.rf_summary.parent / f"rf_test_report_seed{seed}.csv"
            if not rf_path.exists() and original_rf_report.exists():
                shutil.copy2(original_rf_report, rf_path)
            if not rf_path.exists():
                rf = RandomForestClassifier(random_state=seed, n_jobs=-1, **best_params)
                rf.fit(X_train_full, y_train_full)
                pred = rf.predict(X_test)
                report = classification_report(y_test, pred, labels=labels, target_names=text_labels, output_dict=True, zero_division=0)
                save_report(report, rf_path)
            records.append(metric_row_from_csv(rf_path, "Random Forest", seed, row.label))

    pd.DataFrame(records).to_csv(out_dir / "linear_rf_per_seed.csv", index=False)


def mlp_command(row: RowSpec, seed: int, out_dir: Path, python: str) -> list[str]:
    hp = parse_mlp_best(row.mlp_best_run)
    return [
        python,
        str(MY_STAR_EMBED / "mlp.py"),
        "--emb_dir",
        str(row.emb_dir),
        "--scenario",
        "concat",
        "--out_dir",
        str(out_dir / "raw" / slug(row.label) / f"seed{seed}" / "mlp"),
        "--seed",
        str(seed),
        "--batch_sizes",
        str(hp["batch_size"]),
        "--lrs",
        str(hp["lr"]),
        "--dropouts",
        str(hp["dropout"]),
        "--accelerator",
        "gpu",
        "--devices",
        "1",
        "--num_workers",
        "4",
    ]


def run_mlp(out_dir: Path, rows: list[RowSpec], python: str, gpus: list[str], force: bool) -> None:
    jobs: list[tuple[RowSpec, int, list[str], Path]] = []
    for row in rows:
        hp = parse_mlp_best(row.mlp_best_run)
        hp_path = out_dir / "raw" / slug(row.label) / "mlp_hyperparams.json"
        hp_path.parent.mkdir(parents=True, exist_ok=True)
        hp_path.write_text(json.dumps(hp, indent=2), encoding="utf-8")
        for seed in SEEDS:
            run_dir = out_dir / "raw" / slug(row.label) / f"seed{seed}" / "mlp"
            summary = run_dir / "sweep_summary.csv"
            if summary.exists() and not force:
                continue
            jobs.append((row, seed, mlp_command(row, seed, out_dir, python), run_dir / "mlp.log"))

    active: list[tuple[subprocess.Popen[bytes], str, str, Path]] = []
    remaining = jobs[:]
    while remaining or active:
        while remaining and len(active) < len(gpus):
            gpu = gpus[len(active) % len(gpus)]
            row, seed, command, log_path = remaining.pop(0)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            with log_path.open("ab") as log:
                log.write((" ".join(command) + "\n").encode("utf-8"))
            handle = log_path.open("ab")
            proc = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT)
            proc._codex_log_handle = handle  # type: ignore[attr-defined]
            print(f"[mlp start] gpu={gpu} seed={seed} row={row.label}", flush=True)
            active.append((proc, row.label, str(seed), log_path))

        time.sleep(5)
        next_active = []
        for proc, label, seed, log_path in active:
            ret = proc.poll()
            if ret is None:
                next_active.append((proc, label, seed, log_path))
                continue
            handle = getattr(proc, "_codex_log_handle", None)
            if handle is not None:
                handle.close()
            if ret != 0:
                raise RuntimeError(f"MLP failed row={label} seed={seed}; see {log_path}")
            print(f"[mlp done] seed={seed} row={label}", flush=True)
        active = next_active


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=str(ROOT / "results" / "classification_uncertainty"))
    parser.add_argument("--python", default="python")
    parser.add_argument("--skip_linear_rf", action="store_true")
    parser.add_argument("--skip_mlp", action="store_true")
    parser.add_argument("--force_mlp", action="store_true")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--rows", default="", help="Optional comma-separated row labels.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = ROWS
    if args.rows.strip():
        wanted = {item.strip() for item in args.rows.split(",") if item.strip()}
        selected = [row for row in ROWS if row.label in wanted]
        missing = wanted - {row.label for row in selected}
        if missing:
            raise KeyError(f"Unknown row labels: {sorted(missing)}")

    manifest = []
    for row in selected:
        manifest.append(
            {
                "label": row.label,
                "emb_dir": str(row.emb_dir),
                "mlp_best_run": str(row.mlp_best_run),
                "mlp_hyperparams": parse_mlp_best(row.mlp_best_run),
                "rf_summary": str(row.rf_summary),
            }
        )
    (out_dir / "manifest.json").write_text(json.dumps({"seeds": SEEDS, "rows": manifest}, indent=2), encoding="utf-8")

    if not args.skip_linear_rf:
        run_linear_and_rf(out_dir, selected)
    if not args.skip_mlp:
        gpus = [item.strip() for item in args.gpus.split(",") if item.strip()]
        run_mlp(out_dir, selected, args.python, gpus, args.force_mlp)


if __name__ == "__main__":
    main()
