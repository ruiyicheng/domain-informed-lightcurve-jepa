# rf_hpo_npz.py
# --------------------------------------------------
# Paper-style RandomForest HPO for StarEmbed, adapted to your NPZ split format:
# - HPO on (train+val) with PredefinedSplit (val fold) using macro-F1
# - RF grid: max_depth {None,10,20,30}, min_samples_split {2,5,10}, n_estimators {100,200,500}
# - Train final RF on (train+val) and evaluate on test for 3 seeds (seed, seed+58, seed+158)
# - Optional StandardScaler (off by default; kept for parity with your baseline)
# - Ignores anom split even if present
# --------------------------------------------------

import os
import glob
import json
import time
import pickle
import argparse
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler

from label_utils import build_label_remap, labels_from_npz, remap_y, set_class_ticklabels, write_text_labels

def plot_confusion_matrix(cm: np.ndarray, text_labels: List[str], out_path: str) -> None:
    cm = np.asarray(cm)
    cmn = cm.astype(float) / np.clip(cm.sum(1, keepdims=True), 1.0, None)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cmn, annot=True, fmt=".3f", cmap="viridis",
        xticklabels=False, yticklabels=False, ax=ax
    )
    set_class_ticklabels(ax, text_labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def load_npz_splits(emb_dir: str) -> Dict[str, str]:
    npzs = glob.glob(os.path.join(emb_dir, "*.npz"))
    if not npzs:
        raise FileNotFoundError(f"No .npz files found in: {emb_dir}")

    paths = {}
    for f in npzs:
        fn = os.path.basename(f).lower()
        if "train" in fn:
            paths["train"] = f
        elif "validation" in fn or "val" in fn:
            paths["validation"] = f
        elif "test" in fn:
            paths["test"] = f
        elif "anom" in fn or "anomaly" in fn:
            paths["anom"] = f  # ignored

    missing = [k for k in ["train", "validation", "test"] if k not in paths]
    if missing:
        raise FileNotFoundError(f"Missing required split files: {missing}. Found: {paths}")

    return paths


def choose_embedding(npz_obj, scenario: str) -> np.ndarray:
    key = "x" if scenario == "concat" else "x_avg"
    if key not in npz_obj:
        raise KeyError(f"Key '{key}' not found in npz. Available keys: {list(npz_obj.keys())}")
    return np.asarray(npz_obj[key], dtype=np.float32)


def parse_args():
    p = argparse.ArgumentParser(description="RF HPO (paper grid) on NPZ StarEmbed embeddings")
    p.add_argument("--emb_dir", type=str, required=True)
    p.add_argument("--scenario", type=str, default="concat", choices=["concat", "avg"])
    p.add_argument("--standardize", type=int, default=0, help="0/1 (fit scaler on train only)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="rf_results_npz")
    p.add_argument("--skip_hpo", action="store_true")
    p.add_argument("--best_params", type=str, default=None,
                   help="JSON string, e.g. '{\"n_estimators\": 200, \"max_depth\": 20, \"min_samples_split\": 2}'")
    return p.parse_args()


def main():
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    paths = load_npz_splits(args.emb_dir)
    print("[Found splits]")
    for k, v in paths.items():
        print(f"  {k}: {v}")
    if "anom" in paths:
        print("Note: anom split detected but ignored (per your request).")

    train_npz = np.load(paths["train"], allow_pickle=True)
    val_npz = np.load(paths["validation"], allow_pickle=True)
    test_npz = np.load(paths["test"], allow_pickle=True)

    X_train = choose_embedding(train_npz, args.scenario)
    y_train = labels_from_npz(train_npz)
    X_val = choose_embedding(val_npz, args.scenario)
    y_val = labels_from_npz(val_npz)
    X_test = choose_embedding(test_npz, args.scenario)
    y_test = labels_from_npz(test_npz)


    m_tr = np.all(np.isfinite(X_train), axis=1)
    m_va = np.all(np.isfinite(X_val), axis=1)
    m_te = np.all(np.isfinite(X_test), axis=1)
    X_train, y_train = X_train[m_tr], y_train[m_tr]
    X_val, y_val = X_val[m_va], y_val[m_va]
    X_test, y_test = X_test[m_te], y_test[m_te]

    label_to_idx, text_labels = build_label_remap(np.concatenate([y_train, y_val], axis=0))
    y_train_i = remap_y(y_train, label_to_idx)
    y_val_i = remap_y(y_val, label_to_idx)
    y_test_i = remap_y(y_test, label_to_idx)

    os.makedirs(args.out_dir, exist_ok=True)
    base_name = os.path.basename(os.path.normpath(args.emb_dir))
    run_dir = os.path.join(args.out_dir, f"{base_name}_{args.scenario}_seed{args.seed}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    write_text_labels(run_dir, text_labels)

    # optional scaling (fit on TRAIN only)
    if args.standardize:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
        with open(os.path.join(run_dir, "standard_scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)

    # Paper RF grid
    param_grid = {
        "n_estimators": [100, 200, 500],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
    }

    # HPO data (train+val) with PredefinedSplit
    X_all = np.vstack([X_train, X_val])
    y_all = np.concatenate([y_train_i, y_val_i])

    if args.skip_hpo:
        if args.best_params is not None:
            json_str = args.best_params.replace("None", "null")
            best_params = json.loads(json_str)
        else:
            # reasonable default (you can override)
            best_params = {"n_estimators": 200, "max_depth": 20, "min_samples_split": 2}
        best_cv_score = None
        print("[HPO] skipped; using:", best_params)
    else:
        test_fold = np.concatenate([
            -1 * np.ones(len(X_train), dtype=int),  # train
             0 * np.ones(len(X_val), dtype=int),    # val
        ])
        ps = PredefinedSplit(test_fold)

        rf = RandomForestClassifier(random_state=args.seed, n_jobs=-1)
        grid = GridSearchCV(
            estimator=rf,
            param_grid=param_grid,
            cv=ps,
            scoring="f1_macro",
            n_jobs=-1,
            verbose=2,
            return_train_score=False,
        )

        print("[HPO] running GridSearchCV (scoring=f1_macro) ...")
        t0 = time.time()
        grid.fit(X_all, y_all)
        print(f"[HPO] done in {(time.time()-t0)/60:.1f} min")

        best_params = grid.best_params_
        best_cv_score = float(grid.best_score_)
        pd.DataFrame(grid.cv_results_).to_csv(os.path.join(run_dir, "hpo_cv_results.csv"), index=False)

        print("[HPO] best params:", best_params)
        print("[HPO] best CV macro-F1:", best_cv_score)

    with open(os.path.join(run_dir, "best_params.json"), "w") as f:
        json.dump({"best_params": best_params, "best_cv_score": best_cv_score}, f, indent=2)

    # Train final on train+val; evaluate on test for 3 seeds (your baseline convention)
    seeds = [args.seed, args.seed + 58, args.seed + 158]
    X_train_full = np.vstack([X_train, X_val])
    y_train_full = np.concatenate([y_train_i, y_val_i])

    per_seed = []
    cms = []

    for s in seeds:
        model = RandomForestClassifier(
            random_state=s,
            n_jobs=-1,
            **best_params,
        )
        model.fit(X_train_full, y_train_full)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test_i, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test_i, y_pred, average="macro", zero_division=0
        )

        labels = list(range(len(text_labels)))
        rep = classification_report(y_test_i, y_pred, labels=labels, target_names=text_labels, output_dict=True, zero_division=0)
        pd.DataFrame(rep).T.to_csv(os.path.join(run_dir, f"rf_test_report_seed{s}.csv"))

        cm = confusion_matrix(y_test_i, y_pred, labels=labels)
        cms.append(cm)
        with open(os.path.join(run_dir, f"rf_test_confusion_seed{s}.pkl"), "wb") as f:
            pickle.dump(cm, f)
        plot_confusion_matrix(cm, text_labels, os.path.join(run_dir, f"rf_test_confusion_seed{s}.pdf"))

        per_seed.append({
            "seed": s,
            "macro_f1": float(f1),
            "accuracy": float(acc),
            "precision_macro": float(precision),
            "recall_macro": float(recall),
        })
        print(f"[Seed {s}] macro-F1={f1:.4f} acc={acc:.4f} prec={precision:.4f} rec={recall:.4f}")

    # Aggregate
    macro_f1s = np.array([r["macro_f1"] for r in per_seed], dtype=float)
    accs = np.array([r["accuracy"] for r in per_seed], dtype=float)
    precs = np.array([r["precision_macro"] for r in per_seed], dtype=float)
    recs = np.array([r["recall_macro"] for r in per_seed], dtype=float)

    mean_cm = np.mean(cms, axis=0)
    std_cm = np.std(cms, axis=0)

    with open(os.path.join(run_dir, "rf_test_confusion_mean.pkl"), "wb") as f:
        pickle.dump(mean_cm, f)
    with open(os.path.join(run_dir, "rf_test_confusion_std.pkl"), "wb") as f:
        pickle.dump(std_cm, f)
    plot_confusion_matrix(mean_cm, text_labels, os.path.join(run_dir, "rf_test_confusion_mean.pdf"))

    summary = {
        "emb_dir": args.emb_dir,
        "scenario": args.scenario,
        "standardize": bool(args.standardize),
        "best_params": best_params,
        "best_cv_score_macro_f1": best_cv_score,
        "seeds": seeds,
        "test_metrics_mean_std": {
            "macro_f1_mean": float(macro_f1s.mean()),
            "macro_f1_std": float(macro_f1s.std()),
            "accuracy_mean": float(accs.mean()),
            "accuracy_std": float(accs.std()),
            "precision_macro_mean": float(precs.mean()),
            "precision_macro_std": float(precs.std()),
            "recall_macro_mean": float(recs.mean()),
            "recall_macro_std": float(recs.std()),
        },
        "per_seed": per_seed,
    }

    with open(os.path.join(run_dir, "rf_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n[RF DONE] summary:")
    print(summary["test_metrics_mean_std"])
    print("Outputs in:", run_dir)


if __name__ == "__main__":
    main()
