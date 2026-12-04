#!/usr/bin/env python3
# fewshot_logistic_chronos_npz.py
import os
import glob
import argparse
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

from label_utils import build_label_remap, labels_from_npz, remap_y, set_class_ticklabels, write_text_labels

def load_npz_splits(emb_dir_dir: str):
    """Find and load train/validation/test .npz produced by your Chronos embedding script."""
    npzs = glob.glob(os.path.join(emb_dir_dir, "*.npz"))
    if not npzs:
        raise FileNotFoundError(f"No .npz files found in: {emb_dir_dir}")

    paths = {}
    for f in npzs:
        fn = os.path.basename(f).lower()
        if "train" in fn:
            paths["train"] = f
        elif "validation" in fn or "val" in fn:
            paths["validation"] = f
        elif "test" in fn:
            paths["test"] = f

    missing = [k for k in ["train", "validation", "test"] if k not in paths]
    if missing:
        raise FileNotFoundError(f"Missing required split files: {missing}. Found: {paths}")

    data = {k: np.load(v, allow_pickle=True) for k, v in paths.items()}
    return paths, data


def choose_embedding(npz_obj, scenario: str):
    """
    scenario:
      - "concat" -> key "x"
      - "avg"    -> key "x_avg"
    """
    if scenario == "concat":
        key = "x"
    elif scenario == "avg":
        key = "x_avg"
    else:
        raise ValueError(f"Unsupported scenario: {scenario}")

    if key not in npz_obj:
        raise KeyError(f"Key '{key}' not found in npz. Available keys: {list(npz_obj.keys())}")
    return np.asarray(npz_obj[key], dtype=np.float32)


def clean_finite(X: np.ndarray, y: np.ndarray, name: str):
    m = np.all(np.isfinite(X), axis=1)
    n_bad = int((~m).sum())
    if n_bad > 0:
        print(f"[Clean] {name}: removed {n_bad}/{len(X)} NaN/Inf rows ({(n_bad/len(X))*100:.2f}%).")
    return X[m], y[m]


def plot_mean_confusion(mean_cmn: np.ndarray, text_labels, out_path: str, title: str):
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(
        mean_cmn,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        xticklabels=False,
        yticklabels=False,
        vmin=0.0,
        vmax=1.0,
        ax=ax,
    )
    set_class_ticklabels(ax, text_labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def report_dict_to_frame(rep: dict, class_names):
    """
    Convert sklearn classification_report(output_dict=True) to a stable DataFrame.
    Rows: per-class + accuracy + macro avg + weighted avg
    Cols: precision, recall, f1-score, support (accuracy has only 'f1-score' in sklearn dict; we normalize it)
    """
    rows = []
    # per-class rows (exact keys are class_names)
    for cn in class_names:
        d = rep.get(cn, {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0.0})
        rows.append((cn, d))

    # accuracy
    acc = float(rep.get("accuracy", 0.0))
    rows.append(("accuracy", {"precision": np.nan, "recall": np.nan, "f1-score": acc, "support": np.nan}))

    # averages
    for k in ["macro avg", "weighted avg"]:
        d = rep.get(k, {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0.0})
        rows.append((k, d))

    df = pd.DataFrame({name: vals for name, vals in rows}).T
    # Ensure column order exists
    for c in ["precision", "recall", "f1-score", "support"]:
        if c not in df.columns:
            df[c] = np.nan
    return df[["precision", "recall", "f1-score", "support"]]


def fewshot_bootstrap_logistic(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    text_labels,
    n_per_class: int,
    n_boot: int,
    seed: int,
    max_iter: int,
    n_jobs: int,
):
    """
    For each bootstrap iteration:
      - sample n_per_class examples WITH replacement per class from (X_pool,y_pool)
      - train scaler + LogisticRegression
      - evaluate on test
    Returns:
      - metrics_frames: list[pd.DataFrame] (classification report frames)
      - cms_norm: list[np.ndarray] row-normalized confusion matrices
    """
    rng = np.random.default_rng(seed)
    n_classes = len(text_labels)

    # Pre-index pool by class
    pool_by_class = []
    for c in range(n_classes):
        idx = np.where(y_pool == c)[0]
        pool_by_class.append(idx)

    metrics_frames = []
    cms_norm = []

    for b in tqdm.tqdm(range(n_boot)):
        # deterministic per-iter randomness (still driven by seed)
        # (using rng directly is fine; this just makes it more stable across refactors)
        # draw train indices
        train_idx = []
        for c in range(n_classes):
            idx_c = pool_by_class[c]
            if len(idx_c) == 0:
                # No training data for this class in pool: skip (model cannot learn it).
                continue
            pick = rng.choice(idx_c, size=n_per_class, replace=True)
            train_idx.append(pick)
        train_idx = np.concatenate(train_idx, axis=0)

        X_tr = X_pool[train_idx]
        y_tr = y_pool[train_idx]
        #print(X_tr.shape, y_tr.shape)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_test)

        clf = LogisticRegression(
            max_iter=max_iter,
            class_weight="balanced",
            random_state=seed + b,
            n_jobs=n_jobs,
        )
        clf.fit(X_tr_s, y_tr)

        preds = clf.predict(X_te_s)

        rep = classification_report(
            y_test,
            preds,
            labels=list(range(n_classes)),
            target_names=text_labels,
            output_dict=True,
            zero_division=0,
        )
        df_rep = report_dict_to_frame(rep, class_names=text_labels)
        metrics_frames.append(df_rep)
        # print(df_rep)
        cm = confusion_matrix(y_test, preds, labels=list(range(n_classes)))
        # row-normalize (avoid NaNs for empty rows)
        row_sum = cm.sum(axis=1, keepdims=True)
        cmn = np.divide(cm.astype(np.float64), row_sum, out=np.zeros_like(cm, dtype=np.float64), where=row_sum != 0)
        cms_norm.append(cmn)

    return metrics_frames, cms_norm


def aggregate_metrics(metrics_frames: list[pd.DataFrame]):
    """
    Input: list of DataFrames (same index/columns).
    Output: DataFrame with mean/std for each metric.
    """
    stack = np.stack([df.values for df in metrics_frames], axis=0)  # [B, R, C]
    mean = np.nanmean(stack, axis=0)
    std = np.nanstd(stack, axis=0, ddof=0)

    idx = metrics_frames[0].index
    cols = metrics_frames[0].columns

    out = pd.DataFrame(index=idx)
    for j, c in enumerate(cols):
        out[f"{c}_mean"] = mean[:, j]
        out[f"{c}_std"] = std[:, j]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb_dir", type=str, required=True, help="Directory containing *.npz splits (same format as before)")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--scenario", type=str, default="concat", choices=["concat", "avg"], help="'concat' -> x, 'avg' -> x_avg")
    parser.add_argument("--n_list", type=str, default="1,5,20,100", help="Comma-separated samples-per-class values")
    parser.add_argument("--total_target", type=int, default=2000, help="Bootstrap budget: n_boot = floor(total_target / n_per_class)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--max_iter", type=int, default=5000, help="LogisticRegression max_iter")
    parser.add_argument("--n_jobs", type=int, default=-1, help="LogisticRegression n_jobs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    paths, data = load_npz_splits(args.emb_dir)
    print("[Found splits]")
    for k in ["train", "validation", "test"]:
        print(f"  {k}: {paths[k]}")

    # Load X/y
    X_train = choose_embedding(data["train"], args.scenario)
    y_train = labels_from_npz(data["train"])
    X_val = choose_embedding(data["validation"], args.scenario)
    y_val = labels_from_npz(data["validation"])
    X_test = choose_embedding(data["test"], args.scenario)
    y_test = labels_from_npz(data["test"])

    # Clean NaN/Inf
    X_train, y_train = clean_finite(X_train, y_train, "train")
    X_val, y_val = clean_finite(X_val, y_val, "validation")
    X_test, y_test = clean_finite(X_test, y_test, "test")

    # Pool = train + val (few-shot samples drawn from here)
    X_pool = np.concatenate([X_train, X_val], axis=0)
    y_pool = np.concatenate([y_train, y_val], axis=0)

    # Build label remap on ALL splits to avoid test-only labels crashing
    label_to_idx, text_labels = build_label_remap(np.concatenate([y_pool, y_test], axis=0))
    y_pool_i = remap_y(y_pool, label_to_idx)
    y_test_i = remap_y(y_test, label_to_idx)

    n_classes = len(text_labels)
    print(f"[Classes] C={n_classes} -> {text_labels}")

    # Parse n_list
    n_list = [int(s.strip()) for s in args.n_list.split(",") if s.strip()]
    n_list = sorted(list(dict.fromkeys(n_list)))  # unique, stable
    print(f"[Few-shot n/class] {n_list}")

    # Organize output by emb basename + scenario
    exp_name = f"{os.path.basename(os.path.normpath(args.emb_dir))}_{args.scenario}"
    exp_dir = os.path.join(args.out_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    write_text_labels(exp_dir, text_labels)

    # Save run config
    with open(os.path.join(exp_dir, "config.pkl"), "wb") as f:
        pickle.dump(vars(args), f)

    start_all = time.time()

    for n_per_class in n_list:
        # As requested: bootstrap for (2000/n) times (integer)
        n_boot = max(1, args.total_target // max(1, n_per_class))
        print(f"\n=== n_per_class={n_per_class} | n_boot={n_boot} (total_target={args.total_target}) ===")

        out_dir = os.path.join(exp_dir, f"n{n_per_class}")
        os.makedirs(out_dir, exist_ok=True)

        t0 = time.time()
        metrics_frames, cms_norm = fewshot_bootstrap_logistic(
            X_pool=X_pool,
            y_pool=y_pool_i,
            X_test=X_test,
            y_test=y_test_i,
            text_labels=text_labels,
            n_per_class=n_per_class,
            n_boot=n_boot,
            seed=args.seed,
            max_iter=args.max_iter,
            n_jobs=args.n_jobs,
        )

        # Aggregate metrics
        metrics_summary = aggregate_metrics(metrics_frames)
        metrics_summary.to_csv(os.path.join(out_dir, "metrics_mean_std.csv"))

        # Mean confusion (normalized) across bootstraps
        cms_norm_arr = np.stack(cms_norm, axis=0)  # [B, C, C]
        mean_cmn = cms_norm_arr.mean(axis=0)
        std_cmn = cms_norm_arr.std(axis=0, ddof=0)

        with open(os.path.join(out_dir, "confusion_norm_mean.pkl"), "wb") as f:
            pickle.dump(mean_cmn, f)
        with open(os.path.join(out_dir, "confusion_norm_std.pkl"), "wb") as f:
            pickle.dump(std_cmn, f)

        plot_mean_confusion(
            mean_cmn,
            text_labels=text_labels,
            out_path=os.path.join(out_dir, "confusion_norm_mean.pdf"),
            title=f"Mean Confusion (row-normalized) | n/class={n_per_class} | boot={n_boot}",
        )

        print(f"[Done] n_per_class={n_per_class} -> {out_dir} (elapsed {time.time()-t0:.2f}s)")

    print(f"\nAll runs complete. Total elapsed {time.time()-start_all:.2f}s")
    print(f"Outputs in: {exp_dir}")


if __name__ == "__main__":
    main()
