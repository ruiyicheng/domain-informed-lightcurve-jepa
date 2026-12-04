#!/usr/bin/env python3
"""
clustering_pipeline_npz.py

Cluster embeddings + t-SNE visualization from NPZ split files.

Expected in --emb_dir:
  - *train*.npz
  - *validation*.npz (or *val*.npz)
  - *test*.npz
Optionally:
  - *anom*.npz (ignored)

Each NPZ is expected to contain:
  - y: labels (e.g. 1,2,4,5,6,8,13)
  - x (if scenario=concat) and/or x_avg (if scenario=avg)

Usage:
  python clustering_pipeline_npz.py \
    --emb_dir /path/to/embeddings_npz_dir \
    --scenario concat \
    --mode test \
    --perplexity 30 \
    --random_state 42 \
    --standardize 1 \
    --clustering-method both
"""

import argparse
import numpy as np
import os
import glob
import json
import random
import pathlib
import logging
import traceback

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, f1_score
from sklearn.metrics.cluster import contingency_matrix

from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.optimize import linear_sum_assignment

from label_utils import build_label_remap, labels_from_npz, remap_y, write_text_labels


# ------------------------ logging ------------------------
def setup_logger(log_path: str):
    logger = logging.getLogger("cluster_npz")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ------------------------ io / labels ------------------------
def load_npz_splits(emb_dir: str):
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
    if scenario == "concat":
        key = "x"
    elif scenario == "avg":
        key = "x_avg"
    else:
        raise ValueError(f"Unsupported scenario: {scenario}")

    if key not in npz_obj:
        raise KeyError(f"Key '{key}' not found in npz. Available keys: {list(npz_obj.keys())}")
    return np.asarray(npz_obj[key], dtype=np.float32)


def parse_classes_arg(s: str):
    if s.lower() == "all":
        return None
    toks = [t.strip() for t in s.split(",") if t.strip()]
    return [int(t) for t in toks]


# ------------------------ metrics / clustering ------------------------
def clustering_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """
    Compute ARI, NMI, and macro-F1 after Hungarian matching.

    Uses contingency_matrix to avoid the common pitfall where y_true and y_pred
    label spaces differ (e.g., hierarchical often returns 1..k).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    ari = adjusted_rand_score(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred)

    # contingency: rows=true labels, cols=pred labels, with independent label sets
    cont = contingency_matrix(y_true, y_pred)
    row_ind, col_ind = linear_sum_assignment(-cont)

    true_labels = np.unique(y_true)
    pred_labels = np.unique(y_pred)

    mapping = {int(pred_labels[c]): int(true_labels[r]) for r, c in zip(row_ind, col_ind)}

    # map clusters -> matched class (unmatched cluster labels -> -1)
    y_mapped = np.array([mapping.get(int(p), -1) for p in y_pred], dtype=np.int64)
    f1 = f1_score(y_true, y_mapped, average="macro", zero_division=0)

    return ari, nmi, f1, cont, mapping


def run_kmeans(X, seed, n_clusters):
    # Explicit n_init=10 for version-stable behavior (sklearn changed default to 'auto' in 1.4). :contentReference[oaicite:3]{index=3}
    km = KMeans(n_clusters=n_clusters, random_state=seed)#, n_init=10)
    return km.fit_predict(X)


def run_hierarchical_ward(X, n_clusters):
    Z = linkage(X, method="ward")  # ward requires euclidean; linkage is O(n^2) memory/time. :contentReference[oaicite:4]{index=4}
    # fcluster returns labels 1..k
    return fcluster(Z, t=n_clusters, criterion="maxclust"), Z


def save_dendrogram_plot(Z, n_clusters, out_path, title):
    plt.figure(figsize=(12, 8))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        show_leaf_counts=True,
        leaf_rotation=90,
    )

    # Try to find a distance cut yielding exactly n_clusters (heuristic)
    distances = sorted(set(Z[:, 2]))
    for dist in reversed(distances):
        temp = fcluster(Z, t=dist, criterion="distance")
        if len(set(temp)) == n_clusters:
            plt.axhline(y=dist, color="red", linestyle="--", linewidth=2, label=f"Cut for {n_clusters} clusters")
            plt.legend()
            break

    plt.title(title)
    plt.xlabel("Cluster Size (or Index)")
    plt.ylabel("Distance")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()


# ------------------------ t-SNE ------------------------
def safe_perplexity(requested: float, n_samples: int) -> float:
    # perplexity must be < n_samples. :contentReference[oaicite:5]{index=5}
    if n_samples <= 2:
        return 0.0
    p = float(requested)
    if p >= n_samples:
        p = max(1.0, n_samples - 1.0)
    return p


def plot_tsne(X, labels, title, perplexity, seed, save_path, logger, text_labels=None, max_points=0):
    n = X.shape[0]
    if max_points and n > max_points:
        idx = np.random.RandomState(seed).choice(n, size=max_points, replace=False)
        X = X[idx]
        labels = labels[idx]
        logger.info(f"t-SNE subsample: {max_points}/{n}")

    p = safe_perplexity(perplexity, X.shape[0])
    if p <= 0:
        logger.info(f"Skip t-SNE ({title}): too few samples (n={X.shape[0]})")
        return

    # Stable defaults in sklearn: init='pca', learning_rate='auto'. :contentReference[oaicite:6]{index=6}
    tsne = TSNE(
        n_components=2,
        perplexity=p,
        random_state=seed,
        init="pca",
        learning_rate="auto",
        method="barnes_hut",
    )
    logger.info(f"Running t-SNE ({title}) with perplexity={p:.2f}, n={X.shape[0]}")
    X2 = tsne.fit_transform(X)

    plt.figure(figsize=(7, 6))
    uniq = np.unique(labels)
    for lbl in uniq:
        mask = (labels == lbl)
        label_idx = int(lbl)
        label_text = text_labels[label_idx] if text_labels is not None and 0 <= label_idx < len(text_labels) else str(lbl)
        plt.scatter(X2[mask, 0], X2[mask, 1], s=18, label=label_text, alpha=0.7)

    plt.legend(title="Label", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved t-SNE plot to {save_path}")


# ------------------------ main ------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Cluster & t-SNE pipeline (NPZ input)")
    p.add_argument("--emb_dir", type=str, required=True,
                   help="Directory containing train/validation/test NPZ splits")
    p.add_argument("--scenario", type=str, default="concat", choices=["concat", "avg"],
                   help="concat->use 'x', avg->use 'x_avg'")
    p.add_argument("--perplexity", type=float, default=30.0)
    p.add_argument("--random_state", type=int, default=42)
    p.add_argument("--mode", choices=["train", "validation", "test", "both", "all"], default="all",
                   help="'both' runs train+test; 'all' combines train+val+test")
    p.add_argument("--classes", type=str, default="all",
                   help="Comma-separated list of ORIGINAL labels to keep (e.g. '1,2,5') or 'all'")
    p.add_argument("--standardize", type=int, default=0,
                   help="Apply StandardScaler (fit on train only): 0/1")
    p.add_argument("--out_dir", type=str, default="clustering_results_npz")
    p.add_argument("--clustering-method", choices=["kmeans", "hierarchical", "both"], default="both")
    p.add_argument("--save-dendrogram", action="store_true")
    p.add_argument("--tsne_max_points", type=int, default=0,
                   help="If >0, subsample to this many points for t-SNE")
    p.add_argument("--hier_max_points", type=int, default=0,
                   help="If >0, subsample to this many points for hierarchical linkage (O(n^2) memory/time)")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.random_state)
    np.random.seed(args.random_state)

    emb_name = pathlib.Path(args.emb_dir).name
    exp_name = f"{emb_name}_{args.mode}_{args.scenario}_std{args.standardize}_p{args.perplexity}_seed{args.random_state}"
    result_dir = os.path.join(args.out_dir, exp_name)
    pathlib.Path(result_dir).mkdir(parents=True, exist_ok=True)

    logger = setup_logger(os.path.join(result_dir, "log.txt"))
    logger.info(f"Saving results to {result_dir}")

    paths = load_npz_splits(args.emb_dir)
    logger.info(f"Found splits: {paths}")
    if "anom" in paths:
        logger.info("Note: anom split detected but ignored.")

    # Load data
    train_npz = np.load(paths["train"], allow_pickle=True)
    val_npz = np.load(paths["validation"], allow_pickle=True)
    test_npz = np.load(paths["test"], allow_pickle=True)

    X_train = choose_embedding(train_npz, args.scenario)
    y_train_orig = labels_from_npz(train_npz)
    X_val = choose_embedding(val_npz, args.scenario)
    y_val_orig = labels_from_npz(val_npz)
    X_test = choose_embedding(test_npz, args.scenario)
    y_test_orig = labels_from_npz(test_npz)
    m_tr = np.all(np.isfinite(X_train), axis=1)
    m_va = np.all(np.isfinite(X_val), axis=1)
    m_te = np.all(np.isfinite(X_test), axis=1)
    X_train, y_train_orig = X_train[m_tr], y_train_orig[m_tr]
    X_val, y_val_orig = X_val[m_va], y_val_orig[m_va]
    X_test, y_test_orig = X_test[m_te], y_test_orig[m_te]

    # Label mapping built from train+val union (stable)
    label_to_idx, text_labels = build_label_remap(np.concatenate([y_train_orig, y_val_orig], axis=0))
    y_train = remap_y(y_train_orig, label_to_idx)
    y_val = remap_y(y_val_orig, label_to_idx)
    y_test = remap_y(y_test_orig, label_to_idx)


    write_text_labels(result_dir, text_labels)
    with open(os.path.join(result_dir, "label_to_idx.json"), "w") as f:
        json.dump({str(k): int(v) for k, v in label_to_idx.items()}, f, indent=2)

    # Optional filtering by ORIGINAL labels (e.g., 1,2,4,5,6,8,13)
    keep_classes = parse_classes_arg(args.classes)
    if keep_classes is not None:
        logger.info(f"Filtering to original classes: {keep_classes}")

        keep_tr = np.isin(y_train_orig, keep_classes)
        keep_va = np.isin(y_val_orig, keep_classes)
        keep_te = np.isin(y_test_orig, keep_classes)
        X_train, y_train_orig = X_train[keep_tr], y_train_orig[keep_tr]
        X_val, y_val_orig = X_val[keep_va], y_val_orig[keep_va]
        X_test, y_test_orig = X_test[keep_te], y_test_orig[keep_te]

        # Rebuild remap within filtered subset for clean 0..C-1 labels.
        label_to_idx, text_labels = build_label_remap(np.concatenate([y_train_orig, y_val_orig], axis=0))
        y_train = remap_y(y_train_orig, label_to_idx)
        y_val = remap_y(y_val_orig, label_to_idx)
        y_test = remap_y(y_test_orig, label_to_idx)

        write_text_labels(result_dir, text_labels)

    # Standardize (fit on train only)
    scaler = None
    if args.standardize:
        logger.info("Applying StandardScaler (fit on train only)")
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
        with open(os.path.join(result_dir, "standard_scaler.pkl"), "wb") as f:
            import pickle
            pickle.dump(scaler, f)

    # Assemble datasets per mode
    datasets = {}
    if args.mode == "all":
        X_all = np.vstack([X_train, X_val, X_test])
        y_all = np.concatenate([y_train, y_val, y_test])
        datasets["All Splits"] = (X_all, y_all)
    else:
        if args.mode in ("train", "both"):
            datasets["Train Split"] = (X_train, y_train)
        if args.mode == "validation":
            datasets["Validation Split"] = (X_val, y_val)
        if args.mode in ("test", "both"):
            datasets["Test Split"] = (X_test, y_test)

    results = {}

    try:
        for split_name, (X, y) in datasets.items():
            n_clusters = len(np.unique(y))
            logger.info(f"{split_name}: X={X.shape}, classes={n_clusters}")

            split_out = {}

            # ----- clustering -----
            if args.clustering_method in ("kmeans", "both"):
                logger.info(f"{split_name}: KMeans k={n_clusters}")
                y_km = run_kmeans(X, args.random_state, n_clusters)
                ari, nmi, f1, cont, mapping = clustering_metrics(y, y_km)
                split_out["kmeans"] = {"ari": ari, "nmi": nmi, "f1_macro_hungarian": f1, "mapping": mapping}

                np.save(os.path.join(result_dir, f"contingency_kmeans_{split_name.replace(' ', '_')}.npy"), cont)

            if args.clustering_method in ("hierarchical", "both"):
                logger.info(f"{split_name}: Ward hierarchical k={n_clusters}")

                X_hier = X
                y_hier = y
                if args.hier_max_points and X.shape[0] > args.hier_max_points:
                    idx = np.random.RandomState(args.random_state).choice(X.shape[0], size=args.hier_max_points, replace=False)
                    X_hier = X[idx]
                    y_hier = y[idx]
                    logger.info(f"{split_name}: hierarchical subsample {args.hier_max_points}/{X.shape[0]} (linkage is O(n^2)).")

                y_hc, Z = run_hierarchical_ward(X_hier, n_clusters)
                ari, nmi, f1, cont, mapping = clustering_metrics(y_hier, y_hc)
                split_out["hierarchical_ward"] = {"ari": ari, "nmi": nmi, "f1_macro_hungarian": f1, "mapping": mapping}

                np.save(os.path.join(result_dir, f"contingency_hier_{split_name.replace(' ', '_')}.npy"), cont)

                if args.save_dendrogram:
                    out_path = os.path.join(result_dir, f"dendrogram_{split_name.replace(' ', '_')}.pdf")
                    save_dendrogram_plot(Z, n_clusters, out_path, f"Dendrogram - {split_name}")
                    logger.info(f"Saved dendrogram to {out_path}")

            results[split_name] = split_out

            # ----- t-SNE -----
            tsne_path = os.path.join(result_dir, f"tsne_{split_name.replace(' ', '_')}.pdf")
            plot_tsne(
                X, y,
                title=f"t-SNE ({split_name})",
                perplexity=args.perplexity,
                seed=args.random_state,
                save_path=tsne_path,
                logger=logger,
                text_labels=text_labels,
                max_points=args.tsne_max_points
            )

        with open(os.path.join(result_dir, "clustering_metrics.json"), "w") as f:
            json.dump(results, f, indent=2)

        logger.info("Clustering pipeline completed successfully.")
        logger.info(f"Saved metrics to {os.path.join(result_dir, 'clustering_metrics.json')}")

    except Exception as e:
        logger.error(f"Error: {e}")
        logger.error(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
