#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_starembed_precomputed_numeric.py

Precompute (preprocess) StarEmbed Arrow dataset into fixed-shape .pt files
for your numeric-only model pipeline (lc / periodogram / phase_folded_lc),
storing BOTH bands (g/r) per object.

This revision removes ALL linear solvers and uses an ANALYTICAL GLS solution
(gls_batch_gpu) for Lomb-Scargle / generalized Lomb-Scargle power.

Fixes included (from prior revisions):
1) Robust Arrow reader:
   - tries IPC "file" format (ipc.open_file)
   - falls back to IPC "stream" format (ipc.open_stream)
   - handles gzip-compressed .arrow
   - unreadable shards skipped by default (or crash with --arrow_strict)
2) Robust band parsing + prefilter:
   - supports StarEmbed-like keys: target/mag, mjd/time, past_feat_dynamic_real/mag_err/mag_error
   - handles bands_data stored as a singleton list: row["bands_data"][0]
   - prefiter rows with both g & r >= min_points (default on)
3) Manifest fix:
   - if merged manifest is empty, regenerate by scanning saved *.pt files

Default CLI parameters match your message.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import torch
import torch.distributed as dist
import tqdm
from torch.utils.data import DataLoader, Dataset


Band = str  # "g" / "r"


# -------------------------
# DDP helpers
# -------------------------
def _is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def ddp_setup() -> Tuple[int, int, int]:
    """
    Returns (rank, world_size, local_rank). Works with torchrun. If not in DDP, returns (0,1,0).
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo", init_method="env://")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    return 0, 1, 0


def barrier() -> None:
    if _is_dist():
        dist.barrier()


def is_rank0() -> bool:
    return (not _is_dist()) or dist.get_rank() == 0


def shard_indices(n: int, rank: int, world_size: int) -> np.ndarray:
    idx = np.arange(n, dtype=np.int64)
    return idx[idx % world_size == rank]


# -------------------------
# Utilities
# -------------------------
def safe_class_folder(class_str: str) -> str:
    """Stable folder name derived from class_str, avoiding collisions by appending a short hash."""
    s = (class_str or "NA").strip()
    s2 = re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")
    h = hashlib.md5(s.encode("utf-8")).hexdigest()[:8]
    if not s2:
        s2 = "NA"
    return f"{s2}__{h}"


def safe_stem(text: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", (text or "item").strip()).strip("_")
    h = hashlib.md5((text or "item").encode("utf-8")).hexdigest()[:10]
    if not base:
        base = "item"
    return f"{base}__{h}"


def _to_1d_float32(x: Any) -> np.ndarray:
    """
    Robust conversion to 1D float32 array.
    - None -> empty
    - scalar -> shape (1,)
    - nested -> flattened
    """
    if x is None:
        return np.empty((0,), dtype=np.float32)
    a = np.asarray(x)
    if a.ndim == 0:
        return np.asarray([a], dtype=np.float32)
    return a.astype(np.float32, copy=False).reshape(-1)


def _finite_mask_same_len(mjd: np.ndarray, mag: np.ndarray, magerr: np.ndarray) -> np.ndarray:
    """Finite mask assuming arrays already truncated to same length."""
    if mjd.size == 0:
        return np.empty((0,), dtype=bool)
    return np.isfinite(mjd) & np.isfinite(mag) & np.isfinite(magerr)


def _pad_1d(arr: np.ndarray, out_len: int, pad_value: float = 0.0) -> np.ndarray:
    out = np.full((out_len,), pad_value, dtype=np.float32)
    n = min(out_len, int(arr.size))
    if n > 0:
        out[:n] = arr[:n].astype(np.float32, copy=False)
    return out


def _pad_mask(n_valid: int, out_len: int) -> np.ndarray:
    m = np.zeros((out_len,), dtype=bool)
    m[: min(out_len, int(n_valid))] = True
    return m


def _len_any(x: Any) -> int:
    """Cheap-ish length for lists/np arrays/torch; scalar->1; None->0."""
    if x is None:
        return 0
    try:
        if isinstance(x, (list, tuple)):
            return len(x)
        if hasattr(x, "shape"):
            try:
                return int(np.asarray(x).reshape(-1).shape[0])
            except Exception:
                return 0
        return 1
    except Exception:
        return 0


# -------------------------
# Robust Arrow reading
# -------------------------
def list_arrow_files(split_dir: Path, arrow_glob: str) -> List[Path]:
    return sorted(split_dir.glob(arrow_glob))


def _read_arrow_table_any(fp: Path) -> pa.Table:
    """
    Robust loader:
      - tries IPC file format (open_file)
      - falls back to IPC stream format (open_stream)
      - handles gzip-compressed arrow shards (magic 1F 8B)
    """
    with fp.open("rb") as f:
        head = f.read(4)

    # gzip?
    if len(head) >= 2 and head[0] == 0x1F and head[1] == 0x8B:
        raw = gzip.open(fp, "rb").read()
        buf = pa.BufferReader(pa.py_buffer(raw))
        try:
            return ipc.open_file(buf).read_all()
        except pa.ArrowInvalid:
            buf = pa.BufferReader(pa.py_buffer(raw))
            return ipc.open_stream(buf).read_all()

    # normal file
    try:
        mm = pa.memory_map(str(fp), "r")
    except Exception:
        mm = fp.open("rb")

    try:
        try:
            return ipc.open_file(mm).read_all()
        except pa.ArrowInvalid:
            mm.seek(0)
            return ipc.open_stream(mm).read_all()
    finally:
        try:
            mm.close()
        except Exception:
            pass


def load_arrow_rows(split_dir: Path, arrow_glob: str, strict: bool = False) -> List[Dict[str, Any]]:
    """
    Loads all rows from all arrow shards under split_dir.

    strict=False (default):
      - skips unreadable shards with a warning
    strict=True:
      - raises on the first unreadable shard
    """
    rows: List[Dict[str, Any]] = []
    files = list_arrow_files(split_dir, arrow_glob=arrow_glob)
    if not files:
        raise FileNotFoundError(f"No arrow files found in {split_dir} with glob='{arrow_glob}'")

    bad: List[str] = []
    for fp in files:
        try:
            if fp.stat().st_size == 0:
                msg = f"{fp} (empty)"
                bad.append(msg)
                if strict:
                    raise ValueError(msg)
                if is_rank0():
                    print(f"[Warn] Skipping unreadable shard: {msg}")
                continue
        except Exception:
            pass

        try:
            tbl = _read_arrow_table_any(fp)
            rows.extend(tbl.to_pylist())
        except Exception as e:
            msg = f"{fp} ({type(e).__name__}: {e})"
            bad.append(msg)
            if strict:
                raise
            if is_rank0():
                print(f"[Warn] Skipping unreadable shard: {msg}")

    if bad and not strict and is_rank0():
        print(f"[Warn] {len(bad)} shard(s) could not be read. Example: {bad[0]}")

    if not rows:
        raise RuntimeError(f"No rows loaded from {split_dir}. Check arrow_glob/format.")
    return rows


# -------------------------
# Row helpers (StarEmbed schema compatible)
# -------------------------
def _unwrap_bands_data(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    StarEmbed often stores:
      row["bands_data"] == [ { "g": {...}, "r": {...} } ]
    but sometimes it is already a dict.
    """
    bd = row.get("bands_data", None)
    if isinstance(bd, list) and bd:
        bd0 = bd[0]
    else:
        bd0 = bd
    return bd0 if isinstance(bd0, dict) else None


def _get_band_dict(row: Dict[str, Any], band: Band) -> Optional[Dict[str, Any]]:
    bd0 = _unwrap_bands_data(row)
    if bd0 is None:
        return None
    out = bd0.get(band, None)
    return out if isinstance(out, dict) else None


def get_sourceid(row: Dict[str, Any]) -> str:
    sid = row.get("sourceid", row.get("source_id", ""))
    return str(sid) if sid is not None else ""


def get_class_str(row: Dict[str, Any]) -> str:
    cs = row.get("class_str", row.get("class", "NA"))
    return str(cs) if cs is not None else "NA"


def extract_band_arrays(row: Dict[str, Any], band: Band) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (mjd, mag, magerr) as float32 1D arrays.

    Supported keys:
      time: "mjd" or "time"
      mag : "target" or "mag"
      err : "past_feat_dynamic_real" or "mag_err" or "mag_error"

    If time missing but mag exists: time = arange(len(mag))
    If err missing: err filled with sentinel 10.0

    Lengths are aligned by truncating to min length.
    """
    bd = _get_band_dict(row, band)
    if bd is None:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)

    mjd = _to_1d_float32(bd.get("mjd", bd.get("time", None)))
    mag = _to_1d_float32(bd.get("target", bd.get("mag", None)))
    magerr = _to_1d_float32(bd.get("past_feat_dynamic_real", bd.get("mag_err", bd.get("mag_error", None))))

    if mjd.size == 0 and mag.size > 0:
        mjd = np.arange(mag.size, dtype=np.float32)

    if mjd.size == 0 or mag.size == 0:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)

    if magerr.size == 0:
        L = min(int(mjd.size), int(mag.size))
        if L <= 0:
            return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)
        mjd = mjd[:L]
        mag = mag[:L]
        magerr = np.full((L,), 10.0, dtype=np.float32)
    else:
        L = min(int(mjd.size), int(mag.size), int(magerr.size))
        if L <= 0:
            return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)
        mjd = mjd[:L]
        mag = mag[:L]
        magerr = magerr[:L].astype(np.float32, copy=False)

    magerr = np.abs(magerr).astype(np.float32, copy=False)
    ok = _finite_mask_same_len(mjd, mag, magerr)
    if ok.size == 0:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)

    return mjd[ok], mag[ok], magerr[ok]


def _quick_band_length(row: Dict[str, Any], band: Band) -> int:
    """
    Fast(ish) check used for prefiltering. Avoid heavy numpy conversions where possible.
    """
    bd = _get_band_dict(row, band)
    if bd is None:
        return 0

    mag = bd.get("target", bd.get("mag", None))
    mjd = bd.get("mjd", bd.get("time", None))

    Lm = _len_any(mag)
    Lt = _len_any(mjd)
    if Lt == 0 and Lm > 0:
        Lt = Lm

    return min(Lm, Lt) if (Lm > 0 and Lt > 0) else 0


# -------------------------
# Dataset
# -------------------------
@dataclass
class StarEmbedPrecomputeConfig:
    split_dir: Path
    min_points: int = 5
    output_length: int = 1000
    arrow_glob: str = "data-*.arrow"
    arrow_strict: bool = False
    prefilter_valid: bool = True


class ArrowStarEmbedNumericPairDataset(Dataset):
    """
    Returns BOTH g and r bands, fixed-length padded.
    Prefilters valid indices by default so DataLoader doesn't produce empty batches.
    """

    def __init__(self, cfg: StarEmbedPrecomputeConfig):
        self.cfg = cfg
        self.rows = load_arrow_rows(
            Path(cfg.split_dir),
            arrow_glob=cfg.arrow_glob,
            strict=cfg.arrow_strict,
        )

        if cfg.prefilter_valid:
            valid = []
            for i, row in enumerate(self.rows):
                lg = _quick_band_length(row, "g")
                lr = _quick_band_length(row, "r")
                if lg >= cfg.min_points and lr >= cfg.min_points:
                    valid.append(i)
            self.valid_indices = np.asarray(valid, dtype=np.int64)

            if is_rank0():
                print(
                    f"[Info] Loaded {len(self.rows)} rows from {cfg.split_dir}. "
                    f"Valid (g&r >= {cfg.min_points}) = {len(self.valid_indices)}."
                )
        else:
            self.valid_indices = None
            if is_rank0():
                print(f"[Info] Loaded {len(self.rows)} rows from {cfg.split_dir}. Prefilter disabled.")

    def __len__(self) -> int:
        if self.valid_indices is None:
            return len(self.rows)
        return int(self.valid_indices.size)

    def _one_band(self, row: Dict[str, Any], band: Band) -> Optional[Dict[str, Any]]:
        mjd, mag, magerr = extract_band_arrays(row, band)
        if mjd.size < self.cfg.min_points:
            return None

        t_rel = (mjd - float(mjd.min())).astype(np.float32)
        mag_dm = (mag - float(mag.mean())).astype(np.float32)   # mean-sub for stability
        magerr = np.abs(magerr).astype(np.float32)

        n = int(t_rel.size)
        t_pad = _pad_1d(t_rel, self.cfg.output_length, pad_value=0.0)
        m_pad = _pad_1d(mag_dm, self.cfg.output_length, pad_value=0.0)
        e_pad = _pad_1d(magerr, self.cfg.output_length, pad_value=0.0)
        mask = _pad_mask(n, self.cfg.output_length)

        return {
            "time": torch.from_numpy(t_pad),        # [N] float32
            "mag": torch.from_numpy(m_pad),         # [N] float32
            "mag_err": torch.from_numpy(e_pad),     # [N] float32
            "mask": torch.from_numpy(mask),         # [N] bool
        }

    def __getitem__(self, idx: int) -> Optional[Dict[str, Any]]:
        if self.valid_indices is not None:
            idx0 = int(self.valid_indices[int(idx)])
        else:
            idx0 = int(idx)

        row = self.rows[idx0]
        g = self._one_band(row, "g")
        r = self._one_band(row, "r")
        if g is None or r is None:
            return None
        return {
            "g": g,
            "r": r,
            "class_str": get_class_str(row),
            "sourceid": get_sourceid(row) or f"row{idx0}",
            "row_idx": int(idx0),
        }


def collate_drop_none_numeric(batch: List[Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    batch2 = [b for b in batch if b is not None]
    if not batch2:
        return {}

    def _stack_band(items: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        return {
            "time": torch.stack([x["time"] for x in items], dim=0),          # [B,N]
            "mag": torch.stack([x["mag"] for x in items], dim=0),
            "mag_err": torch.stack([x["mag_err"] for x in items], dim=0),
            "mask": torch.stack([x["mask"] for x in items], dim=0),          # bool
        }

    return {
        "g": _stack_band([b["g"] for b in batch2]),
        "r": _stack_band([b["r"] for b in batch2]),
        "class_str": [b["class_str"] for b in batch2],
        "sourceid": [b["sourceid"] for b in batch2],
        "row_idx": torch.tensor([b["row_idx"] for b in batch2], dtype=torch.long),
    }


# -------------------------
# Analytical GLS (no linear solver)
# -------------------------
@torch.no_grad()
def gls_batch_gpu(
    t: torch.Tensor,          # [B, N]
    y: torch.Tensor,          # [B, N]
    yerr: torch.Tensor,       # [B, N]
    mask: torch.Tensor,       # [B, N] bool
    periods: torch.Tensor,    # [K]
    eps: float = 1e-12,
    chunk_size: int = 512,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
      power_all:   [B, K]
      best_power:  [B]
      best_period: [B]
    """
    if t.ndim != 2 or y.ndim != 2 or yerr.ndim != 2 or mask.ndim != 2:
        raise ValueError("t, y, yerr, mask must all have shape [B, N].")
    if t.shape != y.shape or t.shape != yerr.shape or t.shape != mask.shape:
        raise ValueError("t, y, yerr, mask must have the same shape [B, N].")
    if mask.dtype != torch.bool:
        raise ValueError("mask must be boolean (dtype=torch.bool).")
    if periods.ndim != 1:
        raise ValueError("periods must have shape [K].")

    device = t.device
    B, N = t.shape

    t = t.to(device=device, dtype=dtype)
    y = y.to(device=device, dtype=dtype)
    yerr = yerr.to(device=device, dtype=dtype)
    periods = periods.to(device=device, dtype=dtype).clamp_min(eps)

    # weights with mask
    w = torch.zeros((B, N), dtype=dtype, device=device)
    valid = mask & (yerr > 0)
    w[valid] = 1.0 / (yerr[valid] ** 2)

    W = torch.sum(w, dim=1).clamp_min(eps)          # [B]
    Y = torch.sum(w * y, dim=1)                     # [B]
    YY = torch.sum(w * y * y, dim=1)                # [B]
    var_y = (YY - (Y * Y) / W).clamp_min(eps)       # [B]

    W1 = W.view(B, 1)
    Y1 = Y.view(B, 1)
    var_y1 = var_y.view(B, 1)

    K = periods.numel()
    power_all = torch.empty((B, K), dtype=dtype, device=device)

    best_power = torch.full((B,), -float("inf"), dtype=dtype, device=device)
    best_period = torch.zeros((B,), dtype=dtype, device=device)

    t3 = t.unsqueeze(-1)   # [B,N,1]
    y3 = y.unsqueeze(-1)
    w3 = w.unsqueeze(-1)

    two_pi = 2.0 * math.pi

    for k0 in range(0, K, chunk_size):
        k1 = min(k0 + chunk_size, K)
        kc = k1 - k0

        per_chunk = periods[k0:k1]                           # [kc]
        omega = (two_pi / per_chunk).view(1, 1, kc)          # [1,1,kc]

        phase = t3 * omega                                   # [B,N,kc]
        c = torch.cos(phase)
        s = torch.sin(phase)

        C  = torch.sum(w3 * c, dim=1)                        # [B,kc]
        S  = torch.sum(w3 * s, dim=1)
        CC = torch.sum(w3 * c * c, dim=1)
        SS = torch.sum(w3 * s * s, dim=1)
        CS = torch.sum(w3 * c * s, dim=1)
        YC = torch.sum(w3 * y3 * c, dim=1)
        YS = torch.sum(w3 * y3 * s, dim=1)

        YC0 = YC - (Y1 * C) / W1
        YS0 = YS - (Y1 * S) / W1

        D = (CC * SS - CS * CS).clamp_min(eps)

        num = (SS * (YC0 * YC0) + CC * (YS0 * YS0) - 2.0 * CS * YC0 * YS0)
        power_chunk = num / (D * var_y1)

        power_chunk = torch.nan_to_num(power_chunk, nan=0.0, posinf=0.0, neginf=0.0)
        power_chunk = torch.clamp(power_chunk, min=0.0)

        power_all[:, k0:k1] = power_chunk

        chunk_max, chunk_arg = torch.max(power_chunk, dim=1)  # [B]
        better = chunk_max > best_power
        if better.any():
            best_power[better] = chunk_max[better]
            global_idx = (chunk_arg + k0).to(torch.long)
            best_period[better] = periods[global_idx[better]]

    return power_all, best_power, best_period


# -------------------------
# Periodogram selection
# -------------------------
@torch.no_grad()
def select_periodogram_points(
    power: torch.Tensor,      # [B,K]
    periods: torch.Tensor,    # [K]
    k_out: int,
    k_top: int = 0,
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Select k_out points per sample.
    - If k_out >= K: return full.
    - Else:
        1) take top-k_top indices by power
        2) sample remaining indices uniformly without replacement to fill to k_out
        3) sort indices ascending
    """
    B, K = power.shape
    if k_out >= K:
        return power, periods

    k_out = int(k_out)
    k_top = max(0, min(int(k_top), k_out))
    k_rand = k_out - k_top

    gen = None
    if seed is not None:
        gen = torch.Generator(device=power.device)
        gen.manual_seed(int(seed))

    if k_top > 0:
        top_idx = torch.topk(power, k=k_top, dim=1, largest=True, sorted=False).indices  # [B,k_top]
    else:
        top_idx = torch.empty((B, 0), device=power.device, dtype=torch.long)

    all_idx = torch.arange(K, device=power.device).view(1, K).expand(B, K)
    if k_top > 0:
        remain_mask = torch.ones((B, K), device=power.device, dtype=torch.bool)
        remain_mask.scatter_(1, top_idx, False)
        remain_idx = all_idx[remain_mask].view(B, K - k_top)
    else:
        remain_idx = all_idx

    if k_rand > 0:
        rnd = torch.rand((B, remain_idx.shape[1]), device=power.device, generator=gen)
        pick = torch.topk(rnd, k=k_rand, dim=1, largest=True, sorted=False).indices
        rand_idx = torch.gather(remain_idx, 1, pick)
    else:
        rand_idx = torch.empty((B, 0), device=power.device, dtype=torch.long)

    keep_idx = torch.cat([top_idx, rand_idx], dim=1)  # [B,k_out]
    keep_idx, _ = torch.sort(keep_idx, dim=1)

    sel_power = torch.gather(power, 1, keep_idx)
    sel_periods = periods.to(power.device)[keep_idx]
    return sel_power, sel_periods


# -------------------------
# Label map + manifest regeneration
# -------------------------
def build_label_map(split_out_dir: Path) -> Dict[str, Any]:
    folders = [p.name for p in sorted(split_out_dir.iterdir()) if p.is_dir()]
    folder_to_idx = {f: i for i, f in enumerate(folders)}
    obj = {"folders": folders, "folder_to_idx": folder_to_idx}
    (split_out_dir / "label_map.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return obj


def regenerate_manifest_from_pt(split_out_dir: Path) -> int:
    """
    If manifests are empty (e.g., --skip_existing or no writes),
    regenerate manifest_all.txt by scanning disk.
    """
    pts = sorted(split_out_dir.rglob("*.pt"))
    merged = split_out_dir / "manifest_all.txt"
    with merged.open("w", encoding="utf-8") as out:
        for p in pts:
            out.write(str(p) + "\n")
    return len(pts)


# -------------------------
# Main
# -------------------------
def main() -> None:
    ap = argparse.ArgumentParser()

    # Defaults per your message
    ap.add_argument("--out_dir", type=str,
                    default="/home/rui/code/algorithm_base/timeseries/starembed_preprocessed",
                    help="Output root for precomputed .pt files")
    ap.add_argument("--data_root", type=str,
                    default="/home/rui/code/algorithm_base/timeseries/data_complete/data_complete",
                    help="Root containing split dirs with data-*.arrow")
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test", "anom"])
    ap.add_argument("--output_length", type=int, default=1000)
    ap.add_argument("--min_points", type=int, default=5)

    ap.add_argument("--arrow_glob", type=str, default="data-*.arrow")
    ap.add_argument("--arrow_strict", action="store_true")

    ap.add_argument("--no_prefilter_valid", action="store_true")

    # periodogram grid
    ap.add_argument("--period_min", type=float, default=10.0 / (60.0 * 24.0), help="Min period in days")
    ap.add_argument("--period_max", type=float, default=2000.0, help="Max period in days")
    ap.add_argument("--k_periods", type=int, default=1000000, help="Number of periods evaluated (K)")
    ap.add_argument("--k_out", type=int, default=1000, help="Number of periodogram points saved (<=K)")
    ap.add_argument("--k_top", type=int, default=500, help="Keep top-k_top points by power; fill remainder randomly")

    # compute
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--chunk_size", type=int, default=512, help="Period chunk size for GLS evaluation")
    ap.add_argument("--eps", type=float, default=1e-12)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--skip_existing", action="store_true")

    args = ap.parse_args()

    rank, world_size, local_rank = ddp_setup()
    torch.manual_seed(int(args.seed) + int(rank))
    np.random.seed(int(args.seed) + int(rank))

    device = torch.device(args.device)
    if torch.cuda.is_available() and device.type == "cuda":
        device = torch.device(f"cuda:{local_rank}")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # log-spaced periods
    periods = torch.exp(
        torch.linspace(math.log(float(args.period_min)), math.log(float(args.period_max)), int(args.k_periods))
    ).to(device=device, dtype=torch.float32)

    for split in args.splits:
        split_dir = Path(args.data_root) / split
        if not split_dir.exists():
            if is_rank0():
                print(f"[Skip] split_dir not found: {split_dir}")
            continue

        split_out_dir = out_root / split
        split_out_dir.mkdir(parents=True, exist_ok=True)

        ds_cfg = StarEmbedPrecomputeConfig(
            split_dir=split_dir,
            min_points=int(args.min_points),
            output_length=int(args.output_length),
            arrow_glob=str(args.arrow_glob),
            arrow_strict=bool(args.arrow_strict),
            prefilter_valid=(not bool(args.no_prefilter_valid)),
        )
        ds = ArrowStarEmbedNumericPairDataset(ds_cfg)

        my_idx = shard_indices(len(ds), rank, world_size)
        if my_idx.size == 0:
            if is_rank0():
                print(f"[Warn] No samples assigned to rank={rank} for split={split}.")
            continue

        class _Shard(Dataset):
            def __init__(self, base: Dataset, indices: np.ndarray):
                self.base = base
                self.indices = indices

            def __len__(self) -> int:
                return int(self.indices.size)

            def __getitem__(self, i: int):
                return self.base[int(self.indices[i])]

        shard = _Shard(ds, my_idx)

        dl = DataLoader(
            shard,
            batch_size=int(args.batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
            pin_memory=(device.type == "cuda"),
            drop_last=False,
            collate_fn=collate_drop_none_numeric,
            persistent_workers=(int(args.num_workers) > 0),
        )

        manifest_path = split_out_dir / f"manifest_rank{rank}.txt"
        mf = manifest_path.open("w", encoding="utf-8")

        n_written = 0
        n_skipped_existing = 0
        n_empty_batches = 0

        pbar = tqdm.tqdm(dl, disable=not is_rank0(), desc=f"[{split}] rank{rank}")
        for batch in pbar:
            if not batch:
                n_empty_batches += 1
                continue

            class_strs: List[str] = batch["class_str"]
            sourceids: List[str] = batch["sourceid"]
            row_idx_list = batch["row_idx"].tolist()

            out_paths: List[Path] = []
            class_folders: List[str] = []
            for cs, sid, rid in zip(class_strs, sourceids, row_idx_list):
                folder = safe_class_folder(cs)
                class_folders.append(folder)
                (split_out_dir / folder).mkdir(parents=True, exist_ok=True)
                stem = safe_stem(f"{split}_{sid}_{rid}")
                out_paths.append(split_out_dir / folder / f"{stem}.pt")

            # move tensors
            for band in ("g", "r"):
                for k in ("time", "mag", "mag_err", "mask"):
                    batch[band][k] = batch[band][k].to(device, non_blocking=True)

            # compute per band
            band_out: Dict[str, Dict[str, Any]] = {}
            for band in ("g", "r"):
                t = batch[band]["time"]      # [B,N]
                y = batch[band]["mag"]       # [B,N]
                yerr = batch[band]["mag_err"]
                mask = batch[band]["mask"]

                power, best_power, best_period = gls_batch_gpu(
                    t=t, y=y, yerr=yerr, mask=mask,
                    periods=periods,
                    eps=float(args.eps),
                    chunk_size=int(args.chunk_size),
                    dtype=torch.float32,
                )

                sel_power, sel_periods = select_periodogram_points(
                    power=power,
                    periods=periods,
                    k_out=int(args.k_out),
                    k_top=int(args.k_top),
                    seed=int(args.seed) + int(rank),
                )

                # masked mean-sub (again) to ensure padded region is zeroed
                mask_f = mask.to(torch.float32)
                denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
                mean_y = (y * mask_f).sum(dim=1, keepdim=True) / denom
                y_ms = (y - mean_y) * mask_f

                # phase-folded time in [0, P)
                P = best_period.view(-1, 1).clamp_min(float(args.period_min))
                phase_time = (t - P * torch.floor(t / P)) * mask_f

                lc = torch.stack([t, y_ms, yerr * mask_f, mask_f], dim=-1).to(torch.float32)        # [B,N,4]
                pflc = torch.stack([phase_time, y_ms, yerr * mask_f, mask_f], dim=-1).to(torch.float32)
                pg = torch.stack([sel_periods, torch.log10(sel_power + float(args.eps))], dim=-1).to(torch.float32)

                band_out[band] = {
                    "lc": lc.detach().cpu(),
                    "pflc": pflc.detach().cpu(),
                    "pg": pg.detach().cpu(),
                    "best_period": best_period.detach().cpu(),
                    "best_power": best_power.detach().cpu(),
                }

            # save samples
            for i, out_path in enumerate(out_paths):
                if args.skip_existing and out_path.exists():
                    n_skipped_existing += 1
                    continue

                pack = {
                    "g": {
                        "X": {
                            "lc": band_out["g"]["lc"][i],
                            "periodogram": band_out["g"]["pg"][i],
                            "phase_folded_lc": band_out["g"]["pflc"][i],
                        },
                        "meta": {
                            "best_period": float(band_out["g"]["best_period"][i].item()),
                            "best_power": float(band_out["g"]["best_power"][i].item()),
                        },
                    },
                    "r": {
                        "X": {
                            "lc": band_out["r"]["lc"][i],
                            "periodogram": band_out["r"]["pg"][i],
                            "phase_folded_lc": band_out["r"]["pflc"][i],
                        },
                        "meta": {
                            "best_period": float(band_out["r"]["best_period"][i].item()),
                            "best_power": float(band_out["r"]["best_power"][i].item()),
                        },
                    },
                    "Y": {
                        "star_class_str": str(class_strs[i]),
                    },
                    "meta": {
                        "sourceid": str(sourceids[i]),
                        "split": str(split),
                        "class_str": str(class_strs[i]),
                        "class_folder": str(class_folders[i]),
                        "row_idx": int(row_idx_list[i]),
                    },
                }

                tmp = out_path.with_suffix(out_path.suffix + f".rank{rank}.tmp")
                torch.save(pack, tmp)
                os.replace(tmp, out_path)
                mf.write(str(out_path) + "\n")
                n_written += 1

            if is_rank0():
                pbar.set_postfix(
                    {"written": n_written, "skip_exist": n_skipped_existing, "empty_batches": n_empty_batches}
                )

        mf.close()
        barrier()

        # Merge manifests + write label map on rank0
        if is_rank0():
            merged = split_out_dir / "manifest_all.txt"
            with merged.open("w", encoding="utf-8") as out:
                for r in range(world_size):
                    p = split_out_dir / f"manifest_rank{r}.txt"
                    if p.exists():
                        out.writelines(p.read_text(encoding="utf-8").splitlines(True))

            # If merged manifest is empty, regenerate by scanning *.pt
            try:
                if merged.exists() and merged.stat().st_size == 0:
                    n_pts = regenerate_manifest_from_pt(split_out_dir)
                    print(
                        f"[Warn] split={split}: merged manifest was empty; regenerated from disk scan "
                        f"(found {n_pts} *.pt files)."
                    )
            except Exception as e:
                print(f"[Warn] split={split}: could not validate/regenerate manifest ({type(e).__name__}: {e})")

            build_label_map(split_out_dir)
            print(f"[OK] split={split}: wrote {split_out_dir/'manifest_all.txt'} and {split_out_dir/'label_map.json'}")

        barrier()

    if _is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
