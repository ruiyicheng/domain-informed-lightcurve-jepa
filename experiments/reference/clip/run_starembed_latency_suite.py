#!/usr/bin/env python3
"""Run independent one-GPU latency shards and verify complete test-set coverage.

First create OUT/validated_test_index.json with benchmark_starembed_latency.py
--out-dir OUT --validate-only. Each worker has its own GPU and physical CPU core;
there is no multi-GPU model execution or communication between workers.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmark_starembed_latency import summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    out = args.out_dir.resolve()
    index = out / "validated_test_index.json"
    if not index.exists():
        raise FileNotFoundError(index)
    if (out / "latencies.csv").exists() or (out / "barrier").exists():
        raise FileExistsError("Use a fresh suite directory")
    available = sorted(os.sched_getaffinity(0))
    # This machine's first 28 logical CPUs represent distinct physical cores.
    cores = available[:args.workers]
    processes, handles, commands = [], [], []
    try:
        for i in range(args.workers):
            shard = out / f"gpu{i}"
            shard.mkdir(parents=True, exist_ok=True)
            cmd = ["taskset", "-c", str(cores[i]), sys.executable,
                   str(root / "benchmark_starembed_latency.py"),
                   "--out-dir", str(shard), "--validated-index", str(index),
                   "--shard-index", str(i), "--num-shards", str(args.workers),
                   "--barrier-dir", str(out / "barrier"), "--warmup", "10"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            f = (shard / "run.log").open("w")
            handles.append(f)
            processes.append(subprocess.Popen(cmd, cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT))
            commands.append(dict(gpu=i, cpu=cores[i], command=cmd))
        (out / "launch_commands.json").write_text(json.dumps(commands, indent=2)+"\n")
        last = 0
        while True:
            statuses = [p.poll() for p in processes]
            failed = [i for i, status in enumerate(statuses) if status not in (0, None)]
            if failed:
                raise RuntimeError(f"Failed workers {failed}; inspect gpu*/run.log")
            if all(s == 0 for s in statuses):
                break
            if time.monotonic()-last > 30:
                progress = []
                for i in range(args.workers):
                    f = out / f"gpu{i}" / "progress.json"
                    try:
                        d = json.loads(f.read_text())
                        progress.append(f"GPU{i}:{d['completed']}/{d['total']}")
                    except (FileNotFoundError, json.JSONDecodeError):
                        progress.append(f"GPU{i}:loading/warmup")
                print(" ".join(progress), flush=True)
                last = time.monotonic()
            time.sleep(1)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            proc.wait()
        for f in handles:
            f.close()
    records, metadata, per_gpu = [], [], []
    for i in range(args.workers):
        shard = out / f"gpu{i}"
        metadata.append(json.loads((shard / "metadata.json").read_text()))
        summ = json.loads((shard / "summary.json").read_text())
        per_gpu.append(dict(gpu=i, **summ["total_ms"], preprocess_mean_ms=summ["preprocess_ms"]["mean"],
                            encoder_mean_ms=summ["encoder_ms"]["mean"], peak_allocated_mib=summ["peak_allocated_mib"]["max"]))
        with (shard / "latencies.csv").open() as f:
            for row in csv.DictReader(f):
                for k in row:
                    if k.endswith("_ms") or k.endswith("_mib"):
                        row[k] = float(row[k])
                    elif k in ("order", "shard", "raw_row", "valid_g", "valid_r"):
                        row[k] = int(row[k])
                records.append(row)
    expected = json.loads(index.read_text())["records"]
    observed_keys = [(r["raw_row"], r["sourceid"]) for r in records]
    expected_keys = [(int(idx), sid) for idx, sid, label in expected]
    if len(set(observed_keys)) != len(records) or sorted(observed_keys) != sorted(expected_keys):
        raise AssertionError("Test coverage mismatch or duplicate measured records")
    for key in ("config_sha256", "checkpoint_sha256", "benchmark_script_sha256", "model_script_sha256", "inference_config"):
        if any(m[key] != metadata[0][key] for m in metadata):
            raise AssertionError(f"Inconsistent worker setting: {key}")
    records.sort(key=lambda r: r["raw_row"])
    with (out / "latencies.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    combined = dict(metadata[0], selected_sources=len(records),
                    protocol="Eight independent one-GPU workers (one request at a time per GPU), not multi-GPU inference. Shared host; CPU affinity distinct per worker. See workers for timings and environment.",
                    num_workers_gpu=args.workers, workers=metadata, coverage="Every evaluated test record exactly once")
    (out / "metadata.json").write_text(json.dumps(combined, indent=2)+"\n")
    (out / "per_gpu_summary.json").write_text(json.dumps(per_gpu, indent=2)+"\n")
    summary = summarize(records, out, combined)
    print(json.dumps(dict(total=summary["total_ms"], preprocess=summary["preprocess_ms"], encoder=summary["encoder_ms"], memory=summary["peak_allocated_mib"]), indent=2), flush=True)


if __name__ == "__main__":
    main()
