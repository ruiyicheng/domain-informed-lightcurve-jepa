
#!/usr/bin/env python3
# linear_models_chronos_npz.py
import os
import glob
import argparse
import time
import random
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

from label_utils import build_label_remap, labels_from_npz, remap_y, set_class_ticklabels, write_text_labels


def check_finite_rows(X, name="dataset"):
    bad = ~np.all(np.isfinite(X), axis=1)
    n_bad = int(bad.sum())
    if n_bad > 0:
        print(f"[Clean] {name}: Removed {n_bad}/{len(X)} NaN/Inf rows ({(n_bad/len(X))*100:.2f}%).")
    return ~bad


def plot_confusion(cm, text_labels, out_path):
    cmn = cm.astype(float) / cm.sum(1, keepdims=True)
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


def train_logistic(X_train, y_train, X_test, y_test, out_dir, text_labels, random_state=42):
    print("\n=== Training Logistic Regression ===")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train_s, y_train)
    preds = clf.predict(X_test_s)

    labels = list(range(len(text_labels)))
    rep = classification_report(y_test, preds, labels=labels, target_names=text_labels, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(os.path.join(out_dir, "logistic_metrics_report.csv"))

    cm = confusion_matrix(y_test, preds, labels=labels)
    with open(os.path.join(out_dir, "logistic_confusion.pkl"), "wb") as f:
        pickle.dump(cm, f)
    plot_confusion(cm, text_labels, os.path.join(out_dir, "logistic_confusion.pdf"))


def train_knn(X_train, y_train, X_test, y_test, out_dir, text_labels, k=5):
    print(f"\n=== Training kNN (k={k}) ===")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = KNeighborsClassifier(n_neighbors=k)
    clf.fit(X_train_s, y_train)
    preds = clf.predict(X_test_s)

    labels = list(range(len(text_labels)))
    rep = classification_report(y_test, preds, labels=labels, target_names=text_labels, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(os.path.join(out_dir, "knn_metrics_report.csv"))

    cm = confusion_matrix(y_test, preds, labels=labels)
    with open(os.path.join(out_dir, "knn_confusion.pkl"), "wb") as f:
        pickle.dump(cm, f)
    plot_confusion(cm, text_labels, os.path.join(out_dir, "knn_confusion.pdf"))


def load_npz_splits(emb_dir):
    """Find and load train/validation/test/anom .npz produced by your Chronos embedding script."""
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
            paths["anom"] = f

    missing = [k for k in ["train", "validation", "test"] if k not in paths]
    if missing:
        raise FileNotFoundError(f"Missing required split files: {missing}. Found: {paths}")

    data = {k: np.load(v, allow_pickle=True) for k, v in paths.items()}
    return paths, data


def choose_embedding(npz_obj, scenario):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb_dir", type=str, required=True,
                        help="Directory containing chronos_bolt_tiny_embeddings_{split}.npz")
    parser.add_argument("--scenario", type=str, default="concat", choices=["concat", "avg"],
                        help="Which embedding to use: 'concat' -> x, 'avg' -> x_avg")
    parser.add_argument("--out_dir", type=str, default="linear_results_chronos",
                        help="Base output directory")
    parser.add_argument("--k", type=int, default=5, help="k for kNN")
    parser.add_argument("--seeds", type=str, default="42,100,200",
                        help="Comma-separated random seeds, e.g. '42,100,200'")
    parser.add_argument("--eval_anom", action="store_true",
                        help="If set and anom split exists, also evaluate on anom as an extra test set")
    args = parser.parse_args()

    paths, data = load_npz_splits(args.emb_dir)
    print("[Found splits]")
    for k, v in paths.items():
        print(f"  {k}: {v}")

    # Load X/y from npz
    X_train = choose_embedding(data["train"], args.scenario)
    y_train = labels_from_npz(data["train"])
    X_val = choose_embedding(data["validation"], args.scenario)
    y_val = labels_from_npz(data["validation"])
    X_test = choose_embedding(data["test"], args.scenario)
    y_test = labels_from_npz(data["test"])
    # remove NAN in train val test
    m_tr = np.all(np.isfinite(X_train), axis=1)
    m_va = np.all(np.isfinite(X_val), axis=1)
    m_te = np.all(np.isfinite(X_test), axis=1)
    X_train, y_train = X_train[m_tr], y_train[m_tr]
    X_val, y_val = X_val[m_va], y_val[m_va]
    X_test, y_test = X_test[m_te], y_test[m_te]
    # # Clean NaN/Inf
    # m_tr = check_finite_rows(X_train, "train")
    # m_va = check_finite_rows(X_val, "validation")
    # m_te = check_finite_rows(X_test, "test")
    # X_train, y_train = X_train[m_tr], y_train[m_tr]
    # X_val, y_val = X_val[m_va], y_val[m_va]
    # X_test, y_test = X_test[m_te], y_test[m_te]

    # Build label remap from train+val (recommended)
    print(X_train.shape)
    print(y_train.shape)
    label_to_idx, text_labels = build_label_remap(np.concatenate([y_train, y_val], axis=0))
    y_train_i = remap_y(y_train, label_to_idx)
    y_val_i = remap_y(y_val, label_to_idx)
    y_test_i = remap_y(y_test, label_to_idx)

    X_train_full = np.concatenate([X_train, X_val], axis=0)
    y_train_full = np.concatenate([y_train_i, y_val_i], axis=0)



    # Seeds
    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    print(f"[Seeds] {seed_list}")

    # Run experiments
    for seed in seed_list:
        random.seed(seed)
        np.random.seed(seed)

        exp_name = f"{os.path.basename(os.path.normpath(args.emb_dir))}_{args.scenario}_seed{seed}"
        out_dir = os.path.join(args.out_dir, exp_name)
        os.makedirs(out_dir, exist_ok=True)
        write_text_labels(out_dir, text_labels)

        start = time.time()
        train_logistic(X_train_full, y_train_full, X_test, y_test_i, out_dir, text_labels, random_state=seed)
        train_knn(X_train_full, y_train_full, X_test, y_test_i, out_dir, text_labels, k=args.k)
        print(f"[Done] seed={seed} -> {out_dir} (elapsed {time.time()-start:.2f}s)")


    print("\nAll runs complete.")


if __name__ == "__main__":
    main()
