# # lightning_sweep_npz.py
# # --------------------------------------------------
# # StarEmbed-style MLP benchmark (Lightning) adapted to NPZ splits
# # - Loads embeddings from .npz files (train/validation/test[/anom])
# # - Uses x (concat) or x_avg (avg)
# # - StandardScaler fit on train only
# # - Hyperparameter sweep per StarEmbed paper:
# #   batch_size in {32,64,128,256}, lr in {1e-2,1e-3,1e-4}, dropout in {0.0,0.1}
# #   hidden dims fixed to [1024,512,256], max_epochs=50, early_stop_patience=3
# # --------------------------------------------------

# import os
# import glob
# import argparse
# import pathlib
# import pickle
# from collections import Counter

# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns

# import multiprocessing as mp
# mp.set_start_method("spawn", force=True)

# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader

# from sklearn.metrics import confusion_matrix, classification_report
# from sklearn.preprocessing import StandardScaler

# import pytorch_lightning as pl
# from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
# from pytorch_lightning.loggers import CSVLogger


# # ---- Your label name map (original label id -> class name) ----
# CLASS_MAP = {
#     "1": "EW",
#     "2": "EA",
#     "4": "RRab",
#     "5": "RRc",
#     "6": "RRd",
#     "8": "RS_CVn",
#     "13": "LPV",
# }
# CLASS_ORDER = [1, 2, 4, 5, 6, 8, 13]


# # ------------------------ NPZ utilities ------------------------
# def load_npz_splits(emb_dir: str):
#     npzs = glob.glob(os.path.join(emb_dir, "*.npz"))
#     if not npzs:
#         raise FileNotFoundError(f"No .npz files found in: {emb_dir}")

#     paths = {}
#     for f in npzs:
#         fn = os.path.basename(f).lower()
#         if "train" in fn:
#             paths["train"] = f
#         elif "validation" in fn or "val" in fn:
#             paths["validation"] = f
#         elif "test" in fn:
#             paths["test"] = f
#         elif "anom" in fn or "anomaly" in fn:
#             paths["anom"] = f

#     missing = [k for k in ["train", "validation", "test"] if k not in paths]
#     if missing:
#         raise FileNotFoundError(f"Missing required split files: {missing}. Found: {paths}")

#     data = {k: np.load(v, allow_pickle=True) for k, v in paths.items()}
#     return paths, data


# def choose_embedding(npz_obj, scenario: str) -> np.ndarray:
#     if scenario == "concat":
#         key = "x"
#     elif scenario == "avg":
#         key = "x_avg"
#     else:
#         raise ValueError(f"Unsupported scenario: {scenario}")

#     if key not in npz_obj:
#         raise KeyError(f"Key '{key}' not found in npz. Available keys: {list(npz_obj.keys())}")

#     return np.asarray(npz_obj[key], dtype=np.float32)


# def to_int_labels(y) -> np.ndarray:
#     y = np.asarray(y)
#     if np.issubdtype(y.dtype, np.integer):
#         return y.astype(np.int64)
#     # robust conversion for object/str
#     return np.array([int(v) for v in y.tolist()], dtype=np.int64)


# def build_label_remap(y_all: np.ndarray):
#     """
#     Remap original labels (e.g., {1,2,4,5,6,8,13}) -> {0..C-1}
#     and produce text_labels in CLASS_ORDER when possible.
#     """
#     y_all = to_int_labels(y_all)
#     uniq = sorted(set(y_all.tolist()))

#     class_map_int = {int(k): v for k, v in CLASS_MAP.items()}
#     if all(int(u) in class_map_int for u in uniq):
#         ordered = [k for k in CLASS_ORDER if k in uniq] + [k for k in uniq if k not in CLASS_ORDER]
#         text_labels = [class_map_int[int(k)] for k in ordered]
#         label_to_idx = {int(k): i for i, k in enumerate(ordered)}
#         return label_to_idx, text_labels

#     ordered = uniq
#     text_labels = [str(k) for k in ordered]
#     label_to_idx = {int(k): i for i, k in enumerate(ordered)}
#     return label_to_idx, text_labels


# def remap_y(y: np.ndarray, label_to_idx: dict) -> np.ndarray:
#     y = to_int_labels(y)
#     out = np.empty_like(y, dtype=np.int64)
#     for i, v in enumerate(y.tolist()):
#         if int(v) not in label_to_idx:
#             raise ValueError(f"Label {v} not in label_to_idx keys: {sorted(label_to_idx.keys())}")
#         out[i] = label_to_idx[int(v)]
#     return out


# # ------------------------ Torch dataset ------------------------
# class NpzXYDataset(Dataset):
#     def __init__(self, X: np.ndarray, y: np.ndarray):
#         assert len(X) == len(y)
#         self.X = np.asarray(X, dtype=np.float32)
#         self.y = np.asarray(y, dtype=np.int64)

#     def __len__(self):
#         return len(self.y)

#     def __getitem__(self, idx):
#         return torch.from_numpy(self.X[idx]), torch.tensor(self.y[idx], dtype=torch.long)


# class NpzDataModule(pl.LightningDataModule):
#     def __init__(self, X_train, y_train, X_val, y_val, X_test, y_test,
#                  batch_size: int, val_batch: int = 128, num_workers: int = 8):
#         super().__init__()
#         self.train_ds = NpzXYDataset(X_train, y_train)
#         self.val_ds   = NpzXYDataset(X_val, y_val)
#         self.test_ds  = NpzXYDataset(X_test, y_test)

#         self.batch_size = batch_size
#         self.val_batch  = val_batch
#         self.num_workers = num_workers

#     def train_dataloader(self):
#         nw = max(0, self.num_workers)
#         return DataLoader(
#             self.train_ds, batch_size=self.batch_size, shuffle=True,
#             num_workers=nw, pin_memory=True,
#             persistent_workers=(nw > 0)
#         )

#     def val_dataloader(self):
#         nw = max(0, self.num_workers // 2)
#         return DataLoader(
#             self.val_ds, batch_size=self.val_batch, shuffle=False,
#             num_workers=nw, pin_memory=True,
#             persistent_workers=(nw > 0)
#         )

#     def test_dataloader(self):
#         nw = max(0, self.num_workers // 2)
#         return DataLoader(
#             self.test_ds, batch_size=self.val_batch, shuffle=False,
#             num_workers=nw, pin_memory=True,
#             persistent_workers=(nw > 0)
#         )


# # ------------------------ Model ------------------------
# class MLP(nn.Module):
#     def __init__(self, in_dim: int, hidden_dims: list[int], num_classes: int, dropout: float = 0.0):
#         super().__init__()
#         layers, last = [], in_dim
#         for h in hidden_dims:
#             layers += [nn.Linear(last, h), nn.ReLU(inplace=True)]
#             if dropout and dropout > 0:
#                 layers.append(nn.Dropout(dropout))
#             last = h
#         layers.append(nn.Linear(last, num_classes))
#         self.net = nn.Sequential(*layers)

#     def forward(self, x):
#         return self.net(x)


# class LitMLP(pl.LightningModule):
#     def __init__(self, in_dim: int, hidden_dims: list[int], num_classes: int,
#                  lr: float, dropout: float = 0.0, class_weights: torch.Tensor | None = None):
#         super().__init__()
#         self.save_hyperparameters()
#         self.model = MLP(in_dim, hidden_dims, num_classes, dropout)

#         if class_weights is not None:
#             self.register_buffer("class_weights", class_weights)
#             self.criterion = nn.CrossEntropyLoss(weight=self.class_weights)
#         else:
#             self.criterion = nn.CrossEntropyLoss()

#     def forward(self, x):
#         return self.model(x)

#     def _shared_step(self, batch):
#         x, y = batch
#         logits = self(x)
#         loss = self.criterion(logits, y)
#         acc = (logits.argmax(1) == y).float().mean()
#         return loss, acc

#     def training_step(self, batch, _):
#         loss, acc = self._shared_step(batch)
#         self.log("train_loss_epoch", loss, on_step=False, on_epoch=True, sync_dist=True)
#         self.log("train_acc_epoch",  acc,  on_step=False, on_epoch=True, sync_dist=True)
#         return loss

#     def validation_step(self, batch, _):
#         loss, acc = self._shared_step(batch)
#         self.log("val_loss", loss, prog_bar=True, sync_dist=True)
#         self.log("val_acc",  acc,  prog_bar=True, sync_dist=True)

#     def test_step(self, batch, _):
#         loss, acc = self._shared_step(batch)
#         self.log_dict({"test_loss": loss, "test_acc": acc}, prog_bar=False)

#     def configure_optimizers(self):
#         return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# # ------------------------ Reporting ------------------------
# def plot_confusion(cmn: np.ndarray, text_labels: list[str], out_path: str):
#     plt.figure(figsize=(8, 6))
#     sns.heatmap(
#         cmn, annot=True, fmt=".3f", cmap="viridis",
#         xticklabels=text_labels, yticklabels=text_labels
#     )
#     plt.xlabel("Pred")
#     plt.ylabel("True")
#     plt.xticks(rotation=45, ha="right")
#     plt.yticks(rotation=0)
#     plt.tight_layout()
#     plt.savefig(out_path)
#     plt.close()


# def eval_and_save(best_ckpt: str, dm: NpzDataModule, text_labels: list[str], out_dir: str, prefix: str = ""):
#     # Evaluate on CPU to avoid DDP/multi-GPU complexity in post-processing
#     model = LitMLP.load_from_checkpoint(best_ckpt, map_location="cpu")
#     model.eval()

#     preds, labels = [], []
#     with torch.no_grad():
#         for x, y in dm.test_dataloader():
#             logits = model(x)  # CPU
#             preds.extend(logits.argmax(1).numpy().tolist())
#             labels.extend(y.numpy().tolist())

#     rep = classification_report(labels, preds, target_names=text_labels, output_dict=True, zero_division=0)
#     pd.DataFrame(rep).T.to_csv(os.path.join(out_dir, f"{prefix}metrics_report.csv"))

#     cm = confusion_matrix(labels, preds, labels=list(range(len(text_labels))))
#     cmn = cm.astype(float) / cm.sum(1, keepdims=True)

#     with open(os.path.join(out_dir, f"{prefix}confusion_data.pkl"), "wb") as f:
#         pickle.dump(cmn, f)

#     plot_confusion(cmn, text_labels, os.path.join(out_dir, f"{prefix}confusion.pdf"))


# # ------------------------ Main ------------------------
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--emb_dir", type=str, required=True,
#                         help="Directory containing *_train.npz, *_validation.npz, *_test.npz (and optional *_anom.npz)")
#     parser.add_argument("--scenario", type=str, default="concat", choices=["concat", "avg"])
#     parser.add_argument("--out_dir", type=str, default="sweep_results_npz")
#     parser.add_argument("--seed", type=int, default=42)

#     # StarEmbed paper sweep defaults (can override)
#     parser.add_argument("--batch_sizes", type=str, default="128,256")
#     parser.add_argument("--lrs", type=str, default="0.01,0.001,0.0001")
#     parser.add_argument("--dropouts", type=str, default="0.0,0.1")

#     parser.add_argument("--epochs", type=int, default=50)
#     parser.add_argument("--patience", type=int, default=3)

#     parser.add_argument("--standardize", type=int, default=1)
#     parser.add_argument("--std_max_samples", type=int, default=0, help="0=all; otherwise fit scaler on this many train samples")

#     parser.add_argument("--num_workers", type=int, default=8)
#     parser.add_argument("--val_batch", type=int, default=128)

#     parser.add_argument("--accelerator", type=str, default="auto", choices=["auto", "cpu", "gpu", "mps", "tpu"])
#     parser.add_argument("--devices", type=str, default="auto",
#                         help="Lightning devices argument (e.g. 'auto', '1', '4')")


#     args = parser.parse_args()

#     # Reproducibility
#     pl.seed_everything(args.seed, workers=True)
#     torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False

#     os.makedirs(args.out_dir, exist_ok=True)

#     # Load splits
#     paths, data = load_npz_splits(args.emb_dir)
#     print("[Found splits]")
#     for k, v in paths.items():
#         print(f"  {k}: {v}")

#     X_train = choose_embedding(data["train"], args.scenario)
#     y_train = to_int_labels(data["train"]["y"])

#     X_val = choose_embedding(data["validation"], args.scenario)
#     y_val = to_int_labels(data["validation"]["y"])

#     X_test = choose_embedding(data["test"], args.scenario)
#     y_test = to_int_labels(data["test"]["y"])

#     # Label remap using train+val (stable label set)
#     label_to_idx, text_labels = build_label_remap(np.concatenate([y_train, y_val], axis=0))
#     y_train_i = remap_y(y_train, label_to_idx)
#     y_val_i   = remap_y(y_val, label_to_idx)
#     y_test_i  = remap_y(y_test, label_to_idx)

#     num_classes = len(text_labels)
#     print(f"text_labels: {text_labels}")
#     print("Train class distribution →", Counter(y_train_i.tolist()))

#     # StandardScaler (fit on train only)
#     scaler = None
#     if args.standardize:
#         scaler = StandardScaler()
#         if args.std_max_samples and args.std_max_samples > 0:
#             n = min(args.std_max_samples, len(X_train))
#             scaler.fit(X_train[:n])
#         else:
#             scaler.fit(X_train)

#         X_train = scaler.transform(X_train).astype(np.float32)
#         X_val   = scaler.transform(X_val).astype(np.float32)
#         X_test  = scaler.transform(X_test).astype(np.float32)

#         # Save global scaler once
#         with open(os.path.join(args.out_dir, f"standard_scaler_seed{args.seed}_{args.scenario}.pkl"), "wb") as f:
#             pickle.dump(scaler, f)

#     # Inverse-frequency class weights (normalized to mean=1)
#     cls_counts = np.bincount(y_train_i, minlength=num_classes)
#     inv_freq = 1.0 / np.maximum(cls_counts, 1)
#     weights = torch.tensor(inv_freq / inv_freq.mean(), dtype=torch.float32)

#     # Fixed architecture per paper
#     HIDDEN_DIMS = [1024, 512, 256]
#     in_dim = X_train.shape[1]

#     # Sweep grid
#     batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
#     lrs = [float(x.strip()) for x in args.lrs.split(",") if x.strip()]
#     dropouts = [float(x.strip()) for x in args.dropouts.split(",") if x.strip()]

#     base_name = pathlib.Path(os.path.basename(os.path.normpath(args.emb_dir))).stem

#     results = []
#     best_overall = None  # (best_val_loss, run_dir)

#     for bs in batch_sizes:
#         for lr in lrs:
#             for do in dropouts:
#                 run_name = f"{base_name}_{args.scenario}_bs{bs}_lr{lr}_do{do}_s{args.seed}"
#                 run_dir = os.path.join(args.out_dir, run_name)
#                 os.makedirs(run_dir, exist_ok=True)

#                 logger = CSVLogger(args.out_dir, name=run_name, flush_logs_every_n_steps=50)

#                 ckpt_cb = ModelCheckpoint(
#                     monitor="val_loss", mode="min",
#                     filename="{epoch}-{val_loss:.4f}", save_weights_only=True
#                 )
#                 early_cb = EarlyStopping(monitor="val_loss", mode="min", patience=args.patience)

#                 dm = NpzDataModule(
#                     X_train, y_train_i, X_val, y_val_i, X_test, y_test_i,
#                     batch_size=bs, val_batch=args.val_batch, num_workers=args.num_workers
#                 )

#                 model = LitMLP(
#                     in_dim=in_dim,
#                     hidden_dims=HIDDEN_DIMS,
#                     num_classes=num_classes,
#                     lr=lr,
#                     dropout=do,
#                     class_weights=weights
#                 )

#                 devices = args.devices
#                 if devices != "auto":
#                     devices = int(devices)

#                 trainer = pl.Trainer(
#                     max_epochs=args.epochs,
#                     callbacks=[ckpt_cb, early_cb],
#                     logger=logger,
#                     deterministic=True,
#                     log_every_n_steps=50,
#                     accelerator=args.accelerator,
#                     devices=devices,
#                 )

#                 print(f"\n=== Run: {run_name} ===")
#                 trainer.fit(model, dm)

#                 best_ckpt = ckpt_cb.best_model_path
#                 best_val = float(ckpt_cb.best_model_score.cpu().numpy()) if ckpt_cb.best_model_score is not None else np.nan

#                 # Lightning test (uses best checkpoint)
#                 test_metrics = trainer.test(model, datamodule=dm, ckpt_path=best_ckpt)
#                 test_acc = float(test_metrics[0].get("test_acc", np.nan)) if test_metrics else np.nan
#                 test_loss = float(test_metrics[0].get("test_loss", np.nan)) if test_metrics else np.nan

#                 # Post-processing (rank-0 only in DDP)
#                 if trainer.is_global_zero:
#                     # Save per-run confusion + classification report on test
#                     eval_and_save(best_ckpt, dm, text_labels, logger.log_dir, prefix="")

#                 results.append({
#                     "run_name": run_name,
#                     "batch_size": bs,
#                     "lr": lr,
#                     "dropout": do,
#                     "best_val_loss": best_val,
#                     "test_acc": test_acc,
#                     "test_loss": test_loss,
#                     "best_ckpt": best_ckpt,
#                     "log_dir": logger.log_dir,
#                 })

#                 if best_overall is None or (np.isfinite(best_val) and best_val < best_overall[0]):
#                     best_overall = (best_val, logger.log_dir)

#     # Write sweep summary
#     if results:
#         df = pd.DataFrame(results).sort_values(["best_val_loss", "test_loss"], ascending=True)
#         df.to_csv(os.path.join(args.out_dir, "sweep_summary.csv"), index=False)

#         if best_overall is not None:
#             with open(os.path.join(args.out_dir, "best_run.txt"), "w") as f:
#                 f.write(f"best_val_loss={best_overall[0]}\nlog_dir={best_overall[1]}\n")

#     print("\nSweep complete. See results in:", args.out_dir)


# if __name__ == "__main__":
#     main()
# lightning_sweep_npz.py
# --------------------------------------------------
# StarEmbed-style MLP benchmark (Lightning) adapted to NPZ splits
# - Loads embeddings from .npz files (train/validation/test[/anom])
# - Uses x (concat) or x_avg (avg)
# - StandardScaler fit on train only
# - Hyperparameter sweep per StarEmbed paper:
#   batch_size in {32,64,128,256}, lr in {1e-2,1e-3,1e-4}, dropout in {0.0,0.1}
#   hidden dims fixed to [1024,512,256], max_epochs=50, early_stop_patience=3
#
# FIX for: OSError: [Errno 24] Too many open files
#   - Do NOT force spawn globally (use fork by default on Linux)
#   - Close NPZ files immediately (load arrays inside context manager)
#   - Disable persistent_workers in sweep loops (prevents FD/process leakage)
#   - Cap workers based on per-rank world size + RLIMIT_NOFILE
#   - Post-processing uses num_workers=0
# --------------------------------------------------

import os
import sys
import glob
import gc
import argparse
import pathlib
import pickle
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from label_utils import build_label_remap, labels_from_npz, remap_y, set_class_ticklabels, write_text_labels


# ------------------------ System / worker safety ------------------------
def configure_mp_start_method(requested: str):
    """
    Configure multiprocessing start method for DataLoader workers.
    For Linux HPC, 'fork' usually avoids FD blowups caused by spawn's pipes,
    especially when running many sequential sweeps under DDP.
    """
    import multiprocessing as mp

    valid = {"fork", "spawn", "forkserver"}
    if requested not in valid:
        raise ValueError(f"--mp_start_method must be one of {sorted(valid)}, got: {requested}")

    try:
        mp.set_start_method(requested, force=True)
    except RuntimeError:
        # start method may already be set in some launchers; ignore
        pass


def infer_world_size() -> int:
    # Lightning/torch distributed typically exports WORLD_SIZE in DDP
    for k in ("WORLD_SIZE", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE"):
        v = os.environ.get(k)
        if v and str(v).isdigit():
            return max(1, int(v))
    return 1


def cap_num_workers(requested: int, world_size: int, reserve_fds: int = 256) -> int:
    """
    Reduce DataLoader workers to avoid exhausting file descriptors.
    - First scale workers per-rank (requested treated as global budget).
    - Then cap by RLIMIT_NOFILE with a conservative per-worker FD estimate.
    """
    requested = max(0, int(requested))
    # Interpret requested as total budget; split across ranks
    per_rank = max(0, requested // max(1, world_size))

    # Now cap against OS limits (best-effort; only available on Unix)
    try:
        import resource
        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        soft = int(soft)
        # Conservative estimate: each worker can consume ~8-16 FDs (pipes, shm, etc.)
        est_fds_per_worker = 12
        budget = max(0, soft - reserve_fds)
        max_workers_by_ulimit = max(0, budget // est_fds_per_worker)
        return min(per_rank, max_workers_by_ulimit)
    except Exception:
        return per_rank


# ------------------------ NPZ utilities ------------------------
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
            paths["anom"] = f

    missing = [k for k in ["train", "validation", "test"] if k not in paths]
    if missing:
        raise FileNotFoundError(f"Missing required split files: {missing}. Found: {paths}")

    return paths


def _npz_keys(npz_obj):
    # np.load returns NpzFile; use .files; otherwise fall back
    if hasattr(npz_obj, "files"):
        return list(npz_obj.files)
    if hasattr(npz_obj, "keys"):
        return list(npz_obj.keys())
    return []


def choose_embedding(npz_obj, scenario: str) -> np.ndarray:
    if scenario == "concat":
        key = "x"
    elif scenario == "avg":
        key = "x_avg"
    else:
        raise ValueError(f"Unsupported scenario: {scenario}")

    if key not in npz_obj:
        raise KeyError(f"Key '{key}' not found in npz. Available keys: {_npz_keys(npz_obj)}")

    return np.asarray(npz_obj[key], dtype=np.float32)


def load_split_arrays(npz_path: str, scenario: str):
    """
    IMPORTANT: Close NPZ immediately to avoid leaking file descriptors across sweeps.
    """
    with np.load(npz_path, allow_pickle=True) as z:
        X = choose_embedding(z, scenario)
        y = labels_from_npz(z)
    return X, y


# ------------------------ Torch dataset ------------------------
class NpzXYDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        assert len(X) == len(y)
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # tensors constructed from in-memory numpy arrays; no file I/O in workers
        return torch.from_numpy(self.X[idx]), torch.tensor(self.y[idx], dtype=torch.long)


class NpzDataModule(pl.LightningDataModule):
    def __init__(
        self,
        X_train, y_train, X_val, y_val, X_test, y_test,
        batch_size: int,
        val_batch: int = 128,
        num_workers: int = 0,
        persistent_workers: bool = False,
        pin_memory: bool = True,
    ):
        super().__init__()
        self.train_ds = NpzXYDataset(X_train, y_train)
        self.val_ds = NpzXYDataset(X_val, y_val)
        self.test_ds = NpzXYDataset(X_test, y_test)

        self.batch_size = int(batch_size)
        self.val_batch = int(val_batch)
        self.num_workers = max(0, int(num_workers))
        self.persistent_workers = bool(persistent_workers) and (self.num_workers > 0)
        self.pin_memory = bool(pin_memory)

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.val_batch,
            shuffle=False,
            num_workers=max(0, self.num_workers // 2),
            pin_memory=self.pin_memory,
            persistent_workers=False,  # keep val simple; avoids lingering workers
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=self.val_batch,
            shuffle=False,
            num_workers=max(0, self.num_workers // 2),
            pin_memory=self.pin_memory,
            persistent_workers=False,
        )


# ------------------------ Model ------------------------
class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list[int], num_classes: int, dropout: float = 0.0):
        super().__init__()
        layers, last = [], in_dim
        for h in hidden_dims:
            layers += [nn.Linear(last, h), nn.ReLU(inplace=True)]
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            last = h
        layers.append(nn.Linear(last, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class LitMLP(pl.LightningModule):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        num_classes: int,
        lr: float,
        dropout: float = 0.0,
        class_weights: torch.Tensor | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = MLP(in_dim, hidden_dims, num_classes, dropout)

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
            self.criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        else:
            self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.model(x)

    def _shared_step(self, batch):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        acc = (logits.argmax(1) == y).float().mean()
        return loss, acc

    def training_step(self, batch, _):
        loss, acc = self._shared_step(batch)
        self.log("train_loss_epoch", loss, on_step=False, on_epoch=True, sync_dist=True)
        self.log("train_acc_epoch", acc, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, _):
        loss, acc = self._shared_step(batch)
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)
        self.log("val_acc", acc, prog_bar=True, sync_dist=True)

    def test_step(self, batch, _):
        loss, acc = self._shared_step(batch)
        self.log_dict({"test_loss": loss, "test_acc": acc}, prog_bar=False, sync_dist=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=float(self.hparams.lr))


# ------------------------ Reporting ------------------------
def plot_confusion(cmn: np.ndarray, text_labels: list[str], out_path: str):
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


def eval_and_save(best_ckpt: str, test_ds: Dataset, text_labels: list[str], out_dir: str, prefix: str = ""):
    """
    Evaluate on CPU with num_workers=0 to avoid extra process spawns/FDS.
    """
    model = LitMLP.load_from_checkpoint(best_ckpt, map_location="cpu")
    model.eval()

    dl = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    preds, labels = [], []
    with torch.no_grad():
        for x, y in dl:
            logits = model(x)
            preds.extend(logits.argmax(1).numpy().tolist())
            labels.extend(y.numpy().tolist())

    class_ids = list(range(len(text_labels)))
    rep = classification_report(labels, preds, labels=class_ids, target_names=text_labels, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(os.path.join(out_dir, f"{prefix}metrics_report.csv"))

    cm = confusion_matrix(labels, preds, labels=class_ids)
    cmn = cm.astype(float) / np.maximum(cm.sum(1, keepdims=True), 1)

    with open(os.path.join(out_dir, f"{prefix}confusion_data.pkl"), "wb") as f:
        pickle.dump(cmn, f)
    write_text_labels(out_dir, text_labels)

    plot_confusion(cmn, text_labels, os.path.join(out_dir, f"{prefix}confusion.pdf"))


# ------------------------ Main ------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--emb_dir", type=str, required=True,
        help="Directory containing *_train.npz, *_validation.npz, *_test.npz (and optional *_anom.npz)"
    )
    parser.add_argument("--scenario", type=str, default="concat", choices=["concat", "avg"])
    parser.add_argument("--out_dir", type=str, default="sweep_results_npz")
    parser.add_argument("--seed", type=int, default=42)

    # StarEmbed paper sweep defaults (can override)
    parser.add_argument("--batch_sizes", type=str, default="32,64,128,256")
    parser.add_argument("--lrs", type=str, default="0.01,0.001,0.0001")
    parser.add_argument("--dropouts", type=str, default="0.0,0.1")

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=3)

    parser.add_argument("--standardize", type=int, default=1)
    parser.add_argument("--std_max_samples", type=int, default=0, help="0=all; otherwise fit scaler on this many train samples")

    parser.add_argument("--num_workers", type=int, default=8, help="Total DataLoader worker budget across all ranks")
    parser.add_argument("--val_batch", type=int, default=128)

    parser.add_argument("--accelerator", type=str, default="auto", choices=["auto", "cpu", "gpu", "mps", "tpu"])
    parser.add_argument("--devices", type=str, default="auto", help="Lightning devices argument (e.g. 'auto', '1', '4')")

    # FIX knobs
    parser.add_argument(
        "--mp_start_method",
        type=str,
        default=("fork" if sys.platform.startswith("linux") else "spawn"),
        help="Multiprocessing start method for DataLoader workers. Default: fork on Linux, spawn otherwise.",
    )
    parser.add_argument(
        "--persistent_workers",
        type=int,
        default=0,
        help="Use persistent DataLoader workers (0/1). For sweeps, keep this 0 to avoid FD leaks.",
    )

    args = parser.parse_args()

    # Configure multiprocessing start method early in each rank process
    configure_mp_start_method(args.mp_start_method)

    # Reproducibility
    pl.seed_everything(args.seed, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    os.makedirs(args.out_dir, exist_ok=True)

    # Load splits (paths only)
    paths = load_npz_splits(args.emb_dir)
    print("[Found splits]")
    for k, v in paths.items():
        print(f"  {k}: {v}")

    # Load arrays (NPZ handles are closed immediately)
    X_train, y_train = load_split_arrays(paths["train"], args.scenario)
    X_val, y_val = load_split_arrays(paths["validation"], args.scenario)
    X_test, y_test = load_split_arrays(paths["test"], args.scenario)

    m_tr = np.all(np.isfinite(X_train), axis=1)
    m_va = np.all(np.isfinite(X_val), axis=1)
    m_te = np.all(np.isfinite(X_test), axis=1)
    X_train, y_train = X_train[m_tr], y_train[m_tr]
    X_val, y_val = X_val[m_va], y_val[m_va]
    X_test, y_test = X_test[m_te], y_test[m_te]

    # Label remap using train+val (stable label set)
    label_to_idx, text_labels = build_label_remap(np.concatenate([y_train, y_val], axis=0))
    y_train_i = remap_y(y_train, label_to_idx)
    y_val_i = remap_y(y_val, label_to_idx)
    y_test_i = remap_y(y_test, label_to_idx)

    num_classes = len(text_labels)
    print(f"text_labels: {text_labels}")
    print("Train class distribution →", Counter(y_train_i.tolist()))

    # StandardScaler (fit on train only)
    if args.standardize:
        scaler = StandardScaler()
        if args.std_max_samples and args.std_max_samples > 0:
            n = min(args.std_max_samples, len(X_train))
            scaler.fit(X_train[:n])
        else:
            scaler.fit(X_train)

        X_train = scaler.transform(X_train).astype(np.float32)
        X_val = scaler.transform(X_val).astype(np.float32)
        X_test = scaler.transform(X_test).astype(np.float32)

        # Save global scaler once
        with open(os.path.join(args.out_dir, f"standard_scaler_seed{args.seed}_{args.scenario}.pkl"), "wb") as f:
            pickle.dump(scaler, f)

    # Inverse-frequency class weights (normalized to mean=1)
    cls_counts = np.bincount(y_train_i, minlength=num_classes)
    inv_freq = 1.0 / np.maximum(cls_counts, 1)
    weights = torch.tensor(inv_freq / inv_freq.mean(), dtype=torch.float32)

    # Fixed architecture per paper
    HIDDEN_DIMS = [1024, 512, 256]
    in_dim = int(X_train.shape[1])

    # Sweep grid
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    lrs = [float(x.strip()) for x in args.lrs.split(",") if x.strip()]
    dropouts = [float(x.strip()) for x in args.dropouts.split(",") if x.strip()]

    base_name = pathlib.Path(os.path.basename(os.path.normpath(args.emb_dir))).stem

    # Determine safe per-rank workers
    world_size = infer_world_size()
    safe_workers = cap_num_workers(args.num_workers, world_size)
    if safe_workers != max(0, args.num_workers // max(1, world_size)):
        print(f"[num_workers capped] requested_total={args.num_workers}, world_size={world_size}, using_per_rank={safe_workers}")
    else:
        print(f"[num_workers] requested_total={args.num_workers}, world_size={world_size}, using_per_rank={safe_workers}")

    # Pin memory only if CUDA is available and accelerator isn't CPU
    pin_memory = (args.accelerator in ("auto", "gpu")) and torch.cuda.is_available()

    results = []
    best_overall = None  # (best_val_loss, log_dir)

    for bs in batch_sizes:
        for lr in lrs:
            for do in dropouts:
                run_name = f"{base_name}_{args.scenario}_bs{bs}_lr{lr}_do{do}_s{args.seed}"
                os.makedirs(os.path.join(args.out_dir, run_name), exist_ok=True)

                logger = CSVLogger(args.out_dir, name=run_name, flush_logs_every_n_steps=50)

                ckpt_cb = ModelCheckpoint(
                    monitor="val_loss", mode="min",
                    filename="{epoch}-{val_loss:.4f}",
                    save_weights_only=True,
                )
                early_cb = EarlyStopping(monitor="val_loss", mode="min", patience=args.patience)

                dm = NpzDataModule(
                    X_train, y_train_i, X_val, y_val_i, X_test, y_test_i,
                    batch_size=bs,
                    val_batch=args.val_batch,
                    num_workers=safe_workers,
                    persistent_workers=bool(args.persistent_workers),
                    pin_memory=pin_memory,
                )

                model = LitMLP(
                    in_dim=in_dim,
                    hidden_dims=HIDDEN_DIMS,
                    num_classes=num_classes,
                    lr=lr,
                    dropout=do,
                    class_weights=weights,
                )

                devices = args.devices
                if devices != "auto":
                    devices = int(devices)

                trainer = pl.Trainer(
                    max_epochs=args.epochs,
                    callbacks=[ckpt_cb, early_cb],
                    logger=logger,
                    deterministic=True,
                    log_every_n_steps=50,
                    accelerator=args.accelerator,
                    devices=devices,
                )

                print(f"\n=== Run: {run_name} ===")
                try:
                    trainer.fit(model, dm)

                    best_ckpt = ckpt_cb.best_model_path
                    best_val = float(ckpt_cb.best_model_score.cpu().numpy()) if ckpt_cb.best_model_score is not None else np.nan

                    # Lightning test (uses best checkpoint)
                    test_metrics = trainer.test(model, datamodule=dm, ckpt_path=best_ckpt)
                    test_acc = float(test_metrics[0].get("test_acc", np.nan)) if test_metrics else np.nan
                    test_loss = float(test_metrics[0].get("test_loss", np.nan)) if test_metrics else np.nan

                    # Post-processing (rank-0 only in DDP)
                    if trainer.is_global_zero and best_ckpt:
                        eval_and_save(best_ckpt, dm.test_ds, text_labels, logger.log_dir, prefix="")

                    results.append({
                        "run_name": run_name,
                        "batch_size": bs,
                        "lr": lr,
                        "dropout": do,
                        "best_val_loss": best_val,
                        "test_acc": test_acc,
                        "test_loss": test_loss,
                        "best_ckpt": best_ckpt,
                        "log_dir": logger.log_dir,
                    })

                    if best_overall is None or (np.isfinite(best_val) and best_val < best_overall[0]):
                        best_overall = (best_val, logger.log_dir)

                finally:
                    # Critical for long sweeps: release workers/processes/file handles between runs
                    try:
                        if hasattr(trainer, "logger") and trainer.logger is not None:
                            trainer.logger.finalize("success")
                    except Exception:
                        pass

                    # Explicit teardown best-effort
                    try:
                        if hasattr(trainer, "strategy") and trainer.strategy is not None:
                            trainer.strategy.teardown()
                    except Exception:
                        pass

                    del trainer, model, dm
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    # Write sweep summary
    if results:
        df = pd.DataFrame(results).sort_values(["best_val_loss", "test_loss"], ascending=True)
        df.to_csv(os.path.join(args.out_dir, "sweep_summary.csv"), index=False)

        if best_overall is not None:
            with open(os.path.join(args.out_dir, "best_run.txt"), "w") as f:
                f.write(f"best_val_loss={best_overall[0]}\nlog_dir={best_overall[1]}\n")

    print("\nSweep complete. See results in:", args.out_dir)


if __name__ == "__main__":
    main()
