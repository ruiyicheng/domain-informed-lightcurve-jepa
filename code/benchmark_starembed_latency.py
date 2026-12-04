#!/usr/bin/env python3
"""Batch-one, two-band latency from raw StarEmbed records, including fresh GLS.

Disk/Arrow decoding and checkpoint loading are excluded. CPU preparation, H2D,
GPU view construction, all three encoders, concatenation and D2H are included.
Stage boundaries synchronize CUDA; timings are instrumented wall-clock latency.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

from extract_starembed_embeddings import (
    _discover_pt_files, _torch_load, build_model_from_config,
    extract_repr, load_model_from_ckpt,
)

ROOT = Path(__file__).resolve().parents[1]
from prepare_starembed_precomputed_numeric import (  # noqa: E402
    extract_band_arrays, get_sourceid, load_arrow_rows,
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def gpu_status():
    return subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,temperature.gpu,clocks.sm",
        "--format=csv",
    ], text=True).strip()


def cpu_raw(row, band, length):
    """Match the original StarEmbed precomputer's finite filtering/padding."""
    t, m, e = extract_band_arrays(row, band)
    if not len(t):
        raise ValueError(f"Empty {band} band")
    t = t - float(t.min())
    m = m - float(m.mean())
    n = min(length, len(t))
    raw = np.zeros((1, length, 4), dtype=np.float32)
    raw[0, :n, 0] = t[:n]
    raw[0, :n, 1] = m[:n]
    raw[0, :n, 2] = e[:n]
    raw[0, :n, 3] = 1
    return torch.from_numpy(raw), n


@torch.inference_mode()
def measure(model, row, length, views):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    timings = dict(cpu_prepare_ms=0., h2d_ms=0., preprocess_ms=0., encoder_ms=0., output_ms=0.)
    reps, counts = [], {}
    for band in ("g", "r"):
        t = time.perf_counter()
        raw_cpu, counts[f"valid_{band}"] = cpu_raw(row, band, length)
        timings["cpu_prepare_ms"] += (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        raw = raw_cpu.to("cuda")
        torch.cuda.synchronize()
        timings["h2d_ms"] += (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        prepared = model.prepare_inputs({"X": {"raw_lc": raw}})
        torch.cuda.synchronize()
        timings["preprocess_ms"] += (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        out = model._encode_prepared_inputs(prepared)
        reps.append(extract_repr(out, "embeddings", views, "concat"))
        torch.cuda.synchronize()
        timings["encoder_ms"] += (time.perf_counter() - t) * 1000
        del prepared, out, raw, raw_cpu

    t = time.perf_counter()
    embedding = torch.cat(reps, dim=1).cpu().numpy()
    torch.cuda.synchronize()
    timings["output_ms"] = (time.perf_counter() - t) * 1000
    timings["total_ms"] = (time.perf_counter() - t0) * 1000
    timings["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    timings["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    if embedding.shape != (1, 768) or not np.isfinite(embedding).all():
        raise ValueError(f"Invalid embedding: shape={embedding.shape}")
    return {**counts, **timings}


def summarize(records, outdir, metadata):
    keys = [k for k in records[0] if k.endswith("_ms") or k.endswith("_mib")]
    summary = {}
    for key in keys:
        x = np.array([r[key] for r in records], dtype=float)
        summary[key] = dict(n=len(x), mean=float(x.mean()), std=float(x.std(ddof=1)) if len(x)>1 else 0.,
                            min=float(x.min()), max=float(x.max()),
                            **{f"p{p}": float(np.percentile(x, p)) for p in (5, 25, 50, 75, 90, 95, 99)})
    summary["preprocess_fraction_of_total"] = float(sum(r["preprocess_ms"] for r in records) / sum(r["total_ms"] for r in records))
    summary["serial_sources_per_second"] = 1000 / summary["total_ms"]["mean"]
    summary["complete"] = len(records) == metadata["selected_sources"]
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (outdir / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", *summary["total_ms"].keys()])
        writer.writeheader()
        for k in keys:
            writer.writerow({"metric": k, **summary[k]})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    total = np.array([r["total_ms"] for r in records])
    axes[0].hist(total, bins=min(60, max(5, int(np.sqrt(len(total))))), color="#386cb0", alpha=.85)
    axes[0].set(xlabel="Total latency per two-band source (ms)", ylabel="Source count")
    for key, label, color in [("total_ms", "Total", "#386cb0"), ("preprocess_ms", "GPU preprocessing", "#f08030"), ("encoder_ms", "Encoder", "#23945a")]:
        x = np.sort([r[key] for r in records])
        axes[1].plot(x, np.arange(1, len(x)+1)/len(x), label=label, color=color)
    axes[1].set(xlabel="Latency (ms; log scale)", ylabel="Empirical cumulative probability", xscale="log")
    axes[1].legend(fontsize=8)
    axes[2].scatter([r["valid_g"]+r["valid_r"] for r in records], total, s=5, alpha=.3)
    axes[2].set(xlabel="Valid observations across both bands", ylabel="Total latency (ms)")
    fig.suptitle(f"EXP21 · StarEmbed test · {len(records):,} records · one V100 per request · batch 1 · FP32")
    fig.tight_layout()
    fig.savefig(outdir / "latency_distribution.png", dpi=180)
    fig.savefig(outdir / "latency_distribution.pdf")
    plt.close(fig)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "runs/EXP21_lejepa_mean_pooling_no_group_no_starembed_overlap/config_used.yaml")
    p.add_argument("--ckpt", type=Path, default=ROOT / "runs/EXP21_lejepa_mean_pooling_no_group_no_starembed_overlap/ckpt_final.pt")
    p.add_argument("--raw-root", type=Path, default=ROOT.parent / "data_complete/data_complete")
    p.add_argument("--reference-root", type=Path, default=ROOT.parent / "starembed_preprocessed")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--length", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--validated-index", type=Path)
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--barrier-dir", type=Path)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if (args.out_dir / "latencies.csv").exists():
        raise FileExistsError("Choose a fresh output directory; existing measurements are not overwritten")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = yaml.safe_load(args.config.read_text())
    model = build_model_from_config(config)
    load_model_from_ckpt(model, str(args.ckpt), strict=True)
    model = model.cuda().eval()
    views = config["loss"]["views_order"]
    print("Loading original Arrow photometry and matching the exact evaluated test set", flush=True)
    rows = load_arrow_rows(args.raw_root / "test", "data-*.arrow", strict=True)
    paths = [] if args.validated_index else _discover_pt_files(args.reference_root / "test")
    selected = []
    seen = set()
    raw_hashes = {str(p): sha256(p) for p in sorted((args.raw_root / "test").glob("data-*.arrow"))}
    if args.validated_index:
        index = json.loads(args.validated_index.read_text())
        if index["raw_sha256"] != raw_hashes or index["length"] != args.length:
            raise ValueError("Validated index does not match raw data/length")
        selected = index["records"]
        for idx, sid, label in selected:
            if get_sourceid(rows[idx]) != sid:
                raise ValueError("Validated index source mismatch")
            seen.add(sid)
    for path in paths:
        saved = _torch_load(path)
        meta = saved["meta"]
        idx = int(meta["row_idx"])
        sid = str(meta["sourceid"])
        if get_sourceid(rows[idx]) != sid:
            raise ValueError(f"Source matching failure: {path}")
        seen.add(sid)
        # Saved files additionally center magnitudes after truncation on the GPU.
        # Verify original photometry against those files, allowing reduction rounding.
        for band in ("g", "r"):
            raw, n = cpu_raw(rows[idx], band, args.length)
            check = raw[0].clone()
            check[:, 1] = (check[:, 1] - check[:, 1].sum() / n) * check[:, 3]
            reference = saved[band]["X"]["lc"]
            if not (torch.equal(check[:, [0, 2, 3]], reference[:, [0, 2, 3]])
                    and torch.allclose(check[:, 1], reference[:, 1], atol=2e-6, rtol=0)):
                raise ValueError(f"Raw photometry differs from reference: {path}, {band}")
            if n < model.inference_min_valid_points:
                raise ValueError(f"Insufficient valid observations: {sid}, {band}, {n}")
        selected.append((idx, sid, str(meta["class_str"])))
    if not args.validated_index:
        (args.out_dir / "validated_test_index.json").write_text(json.dumps(dict(
            raw_sha256=raw_hashes, length=args.length, records=selected,
            validation="Time/error/mask exact; magnitude after post-truncation centering within 2e-6 absolute"), indent=2)+"\n")
    if args.validate_only:
        print(f"Validated {len(selected)} test records ({len(seen)} unique source IDs)", flush=True)
        return
    np.random.default_rng(args.seed).shuffle(selected)
    test_count = len(selected)
    if args.limit:
        selected = selected[:args.limit]
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard index/count")
    selected = selected[args.shard_index::args.num_shards]
    metadata = dict(
        started_utc=datetime.now(timezone.utc).isoformat(), args={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        protocol="Single source per request; g then r sequentially; fresh GLS per band; CUDA-synchronized wall-clock stages; FP32; inference_mode",
        included="CPU finite filtering, relative-time conversion, centering, padding/truncation; H2D; sorting/sanitization, million-period GLS, selection and phase folding; three encoders per band; concatenation; D2H",
        excluded="Arrow/disk loading, test-set matching, checkpoint/model initialization, warmup, CSV writing, validation of final embedding",
        total_test_sources=test_count, unique_test_sourceids=len(seen), selected_sources=len(selected), test_source_matching="All test records matched by source ID and original Arrow row; repeated source IDs retained as in the evaluated test set; time/error/mask exact, magnitudes match after saved post-truncation centering within absolute 2e-6",
        batch_size_sources=1, bands_per_source=2, sequence_length=args.length,
        inference_config=config["model"]["numeric"]["inference"], parameter_count=sum(p.numel() for p in model.parameters()),
        pytorch=torch.__version__, cuda_runtime=torch.version.cuda, python=platform.python_version(),
        device=torch.cuda.get_device_name(), device_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        config_sha256=sha256(args.config), checkpoint_sha256=sha256(args.ckpt),
        benchmark_script_sha256=sha256(__file__), model_script_sha256=sha256(ROOT / "model_numeric_only.py"),
        raw_sha256=raw_hashes, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), cpu_affinity=sorted(os.sched_getaffinity(0)),
        gpu_status_start=gpu_status(),
    )
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(f"Matched {test_count} sources; measuring {len(selected)}; warming up {args.warmup} requests", flush=True)
    for i in range(args.warmup):
        measure(model, rows[selected[i % len(selected)][0]], args.length, views)
    if args.barrier_dir:
        args.barrier_dir.mkdir(parents=True, exist_ok=True)
        (args.barrier_dir / f"ready_{args.shard_index}").touch()
        deadline = time.monotonic() + 900
        while len(list(args.barrier_dir.glob("ready_*"))) < args.num_shards:
            if time.monotonic() > deadline:
                raise TimeoutError("Workers did not reach measurement barrier")
            time.sleep(.2)
    records = []
    start = last_report = time.perf_counter()
    with (args.out_dir / "latencies.csv").open("w", buffering=1) as f:
        writer = None
        for number, (idx, sid, label) in enumerate(selected, 1):
            result = measure(model, rows[idx], args.length, views)
            record = dict(order=number, shard=args.shard_index, sourceid=sid, raw_row=idx, class_label=label, **result)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(record))
                writer.writeheader()
            writer.writerow(record)
            records.append(record)
            now = time.perf_counter()
            if number == 1 or now-last_report >= 30 or number == len(selected):
                elapsed = now-start
                print(f"{number}/{len(selected)} elapsed={elapsed:.1f}s mean_total={np.mean([r['total_ms'] for r in records]):.2f}ms ETA={(len(selected)-number)*elapsed/number:.1f}s", flush=True)
                (args.out_dir / "progress.json").write_text(json.dumps(dict(completed=number, total=len(selected), elapsed_s=elapsed, last_sourceid=sid), indent=2)+"\n")
                if args.shard_index == 0:
                    with (args.out_dir / "gpu_monitor.jsonl").open("a") as monitor:
                        monitor.write(json.dumps(dict(completed=number, utc=datetime.now(timezone.utc).isoformat(), gpu_status=gpu_status()))+"\n")
                last_report = now
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["gpu_status_end"] = gpu_status()
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    summary = summarize(records, args.out_dir, metadata)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
