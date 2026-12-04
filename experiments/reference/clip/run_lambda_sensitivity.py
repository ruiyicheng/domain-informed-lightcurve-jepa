#!/usr/bin/env python3
"""Matched EXP21 lambda=0.01/0.04 pretraining and fixed-head StarEmbed evaluation.

Use --prepare-only to inspect configs/protocol; default runs both complete pipelines.
Existing lambda=0.02 artifacts are read only. Every new backbone starts from scratch.
"""
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

# Torch workers load GNU OpenMP; select the compatible MKL backend before imports.
os.environ["MKL_THREADING_LAYER"] = "GNU"

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/lambda_sensitivity"
BASE = ROOT / "runs/EXP21_lejepa_mean_pooling_no_group_no_starembed_overlap"
BASE_FEATURES = BASE.with_name(BASE.name + "_starembed_features")
BASE_RAW = ROOT / "results/classification_uncertainty/raw/our_full_model"
SEEDS = [42, 100, 200, 300, 400]
VALUES = [0.01, 0.04]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(8*1024*1024), b""):
            h.update(buf)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def tag(value):
    return f"lambda_{value:.2f}".replace(".", "p")


def paths(value):
    name = "EXP21_" + tag(value) + "_mean_pooling_no_group_no_starembed_overlap"
    run = ROOT / "runs" / name
    return run, run.with_name(name + "_starembed_features"), OUT / tag(value)


def state(stage, **kwargs):
    record = dict(updated_utc=stamp(), pid=os.getpid(), stage=stage, **kwargs)
    write_json(OUT / "status.json", record)
    print(json.dumps(record), flush=True)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    code = OUT / "code"
    code.mkdir(exist_ok=True)
    snapshot = {}
    names = ["train_ddp_numeric.py", "model_numeric_only.py", "losses.py", "probes.py", "load_aligned_LEAVES.py", "extract_starembed_embeddings.py"]
    for name in names:
        src, dst = ROOT / name, code / name
        if dst.exists() and digest(src) != digest(dst):
            raise RuntimeError(f"Source changed since sensitivity experiment was prepared: {name}")
        if not dst.exists():
            shutil.copy2(src, dst)
        snapshot[name] = digest(dst)
    bench = code / "benchmarks"
    bench.mkdir(exist_ok=True)
    for name in ["mlp.py", "bootstrap_linear.py", "label_utils.py"]:
        src, dst = ROOT.parent / "my_star_embed" / name, bench / name
        if dst.exists() and digest(src) != digest(dst):
            raise RuntimeError(f"Benchmark source changed: {name}")
        if not dst.exists():
            shutil.copy2(src, dst)
        snapshot["benchmarks/"+name] = digest(dst)
    base = yaml.safe_load((BASE / "config_used.yaml").read_text())
    assert base["loss"]["lejepa"]["lamb"] == .02
    assert base["training"]["max_steps"] == 10000 and base["dataloader"]["batch_size"] == 128
    configs = {}
    for value in VALUES:
        run, features, result = paths(value)
        result.mkdir(exist_ok=True)
        cfg = copy.deepcopy(base)
        cfg["loss"]["lejepa"]["lamb"] = value
        cfg["training"]["output_dir"] = str(run)
        path = result / "config.yaml"
        if path.exists() and yaml.safe_load(path.read_text()) != cfg:
            raise RuntimeError(f"Existing config mismatch: {path}")
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        restored = copy.deepcopy(cfg)
        restored["loss"]["lejepa"]["lamb"] = .02
        restored["training"]["output_dir"] = base["training"]["output_dir"]
        assert restored == base
        configs[str(value)] = dict(config=str(path), run=str(run), features=str(features))
    best = (BASE_FEATURES / "benchmark/x/mlp/best_run.txt").read_text()
    m = re.search(r"_bs(\d+)_lr([0-9.eE+-]+)_do([0-9.eE+-]+)_s\d+", best)
    if not m:
        raise ValueError("Cannot parse baseline selected MLP hyperparameters")
    rf_files = list((BASE_FEATURES / "benchmark/x/rf").glob("*/rf_summary.json"))
    if len(rf_files) != 1:
        raise ValueError("Ambiguous baseline RF summary")
    plan = dict(created_utc=stamp(), lambdas=[.01,.02,.04], reference_lambda=.02,
        selection_history="Awaiting author confirmation; configs alone do not establish historical validation tuning",
        design="Post-hoc local sensitivity analysis; no new lambda selection based on validation or test performance",
        pretraining=dict(seed=1234, steps=10000, gpus=8, per_gpu_batch=128, global_batch=1024,
                         from_scratch=True, changed_fields=["loss.lejepa.lamb", "training.output_dir"]),
        evaluation=dict(classifiers=["Logistic", "k-NN", "Random Forest", "MLP"],
                        fixed_head_hyperparameters=True, stochastic_head_seeds=SEEDS,
                        deterministic_head_seeds=[42], mlp_checkpoint_selection="minimum validation loss, fixed head hyperparameters",
                        logistic_knn_rf_fit="train plus validation, matching existing benchmark",
                        fewshot_counts=[1,5,20,100], fewshot_repetitions=[2000,400,100,20],
                        limitations="One pretraining seed per lambda; head-seed variability is not pretraining uncertainty"),
        mlp=dict(batch_size=int(m[1]), lr=float(m[2]), dropout=float(m[3])),
        rf=json.loads(rf_files[0].read_text())["best_params"], configs=configs,
        baseline_config_sha256=digest(BASE / "config_used.yaml"),
        baseline_checkpoint_sha256=digest(BASE / "ckpt_final.pt"),
        data_manifest_sha256=digest(base["data"]["precomputed"]["manifest"]), snapshot_sha256=snapshot,
        literature=dict(url="https://arxiv.org/html/2511.08544v1#S6.SS1",
                        note="Section 6.1 recommends lambda=0.05 as a general default. Table 7 explicitly evaluates 0.02; four-view IN100 accuracies at 0.01, 0.02, 0.025 are 84.36, 84.68, 84.33 percent. This is motivation, not evidence of light-curve robustness."))
    if not (OUT / "protocol.json").exists():
        write_json(OUT / "protocol.json", plan)
    else:
        old = json.loads((OUT / "protocol.json").read_text())
        for key in ("snapshot_sha256", "configs", "mlp", "rf", "data_manifest_sha256"):
            if old[key] != plan[key]:
                raise RuntimeError(f"Prepared protocol changed: {key}")
        plan = old
    return plan


def command(cmd, log, marker, stage_name, value):
    if marker.exists():
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    state(stage_name, lambda_value=value, command=cmd, log=str(log))
    with log.open("a") as f:
        f.write("\n" + stamp() + " " + json.dumps(cmd) + "\n")
        f.flush()
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=f, stderr=subprocess.STDOUT)
    write_json(marker, dict(finished_utc=stamp(), command=cmd))


def load_features(features):
    sys.path.insert(0, str(OUT / "code/benchmarks"))
    from label_utils import build_label_remap, labels_from_npz, remap_y
    arrays, labels = [], []
    for split in ("train", "validation", "test"):
        with np.load(features / f"starembed_embeddings_{split}.npz", allow_pickle=True) as f, np.load(BASE_FEATURES / f"starembed_embeddings_{split}.npz", allow_pickle=True) as ref:
            x = np.asarray(f["x"], dtype=np.float32)
            y = labels_from_npz(f)
            if x.shape != ref["x"].shape or not np.array_equal(y, labels_from_npz(ref)) or not np.isfinite(x).all():
                raise ValueError(f"Nonfinite/mismatched features or labels: {features}, {split}")
        arrays.append(x); labels.append(y)
    mapping, names = build_label_remap(np.concatenate(labels[:2]))
    return arrays, [remap_y(y, mapping) for y in labels], names


def evaluate(value, plan):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report
    run, features, result = paths(value)
    state("classification", lambda_value=value)
    xs, ys, names = load_features(features)
    xfit, yfit = np.concatenate(xs[:2]), np.concatenate(ys[:2])
    scaler = StandardScaler().fit(xfit)
    scaled_fit, scaled_test = scaler.transform(xfit), scaler.transform(xs[2])
    def fit_report(model, a, b, path):
        if path.exists(): return
        model.fit(a, yfit)
        pred = model.predict(b)
        report = classification_report(ys[2], pred, labels=list(range(len(names))), target_names=names, output_dict=True, zero_division=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(report).T.to_csv(path)
    seed42 = result / "raw/seed42"
    fit_report(LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42, n_jobs=4), scaled_fit, scaled_test, seed42 / "logistic_metrics_report.csv")
    fit_report(KNeighborsClassifier(n_neighbors=5, n_jobs=4), scaled_fit, scaled_test, seed42 / "knn_metrics_report.csv")
    for seed in SEEDS:
        fit_report(RandomForestClassifier(random_state=seed, n_jobs=8, **plan["rf"]), xfit, xs[2], result / f"raw/seed{seed}/rf_metrics_report.csv")
    del xs, ys, xfit, yfit, scaled_fit, scaled_test
    # Five independent heads, one GPU each, using the same fixed hyperparameters.
    jobs = []
    try:
        for gpu, seed in enumerate(SEEDS):
            d = result / f"raw/seed{seed}/mlp"
            if (d / "complete.json").exists(): continue
            d.mkdir(parents=True, exist_ok=True)
            hp = plan["mlp"]
            cmd = [sys.executable, str(OUT / "code/benchmarks/mlp.py"), "--emb_dir", str(features), "--scenario", "concat", "--out_dir", str(d), "--seed", str(seed), "--batch_sizes", str(hp["batch_size"]), "--lrs", str(hp["lr"]), "--dropouts", str(hp["dropout"]), "--accelerator", "gpu", "--devices", "1", "--num_workers", "4"]
            f = (d / "run.log").open("a")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
            jobs.append((proc,f,d,cmd))
        pending = list(jobs)
        while pending:
            for job in pending[:]:
                proc,f,d,cmd = job
                code = proc.poll()
                if code is None: continue
                if code != 0: raise RuntimeError(f"MLP failed: {d}, exit {code}")
                write_json(d / "complete.json", dict(finished_utc=stamp(), command=cmd))
                pending.remove(job)
            time.sleep(2)
    finally:
        for proc,f,d,cmd in jobs:
            if proc.poll() is None: proc.terminate()
            proc.wait(); f.close()
    command([sys.executable, str(OUT / "code/benchmarks/bootstrap_linear.py"), "--emb_dir", str(features), "--out_dir", str(result / "fewshot"), "--scenario", "concat", "--seed", "42", "--n_jobs", "8"], result / "fewshot.log", result / "fewshot_complete.json", "fewshot", value)
    write_json(result / "evaluation_complete.json", dict(finished_utc=stamp()))


def metric_report(path):
    d = pd.read_csv(path, index_col=0)
    return dict(accuracy=float(d.loc["accuracy","f1-score"]), macro_precision=float(d.loc["macro avg","precision"]), macro_recall=float(d.loc["macro avg","recall"]), macro_f1=float(d.loc["macro avg","f1-score"]))


def summarize():
    records, losses, fewshot = [], [], []
    complete = []
    for value in [.01,.02,.04]:
        run, features, result = paths(value) if value != .02 else (BASE, BASE_FEATURES, ROOT / "results/exp21")
        raw = result / "raw" if value != .02 else BASE_RAW
        for method, filename, seeds in [("Logistic","logistic_metrics_report.csv",[42]),("k-NN","knn_metrics_report.csv",[42]),("Random Forest","rf_metrics_report.csv",SEEDS),("MLP",None,SEEDS)]:
            for seed in seeds:
                path = raw / f"seed{seed}" / filename if filename else None
                if method == "MLP":
                    best = raw / f"seed{seed}/mlp/best_run.txt"
                    if not best.exists(): continue
                    logdir = next(line.split("=",1)[1] for line in best.read_text().splitlines() if line.startswith("log_dir="))
                    path = Path(logdir) / "metrics_report.csv"
                if path.exists(): records.append(dict(lambda_value=value, method=method, seed=seed, **metric_report(path)))
        logs = run / "train_metrics.jsonl"
        if logs.exists():
            data = [json.loads(line) for line in logs.read_text().splitlines() if line.strip()]
            tail = [r for r in data if r["step"] >= 9000]
            if tail:
                inv = np.mean([r["pretrain/inv_loss"] for r in tail]); sig = np.mean([r["pretrain/sigreg_loss"] for r in tail])
                losses.append(dict(lambda_value=value, first_step=tail[0]["step"], last_step=tail[-1]["step"], observations=len(tail), invariance=inv, sigreg=sig, weighted_invariance=(1-value)*inv, weighted_sigreg=value*sig))
        few_paths = list((result / "fewshot").glob("**/n*_metrics_mean_std.csv")) if value != .02 else list((result / "starembed/fewshot").glob("n*_metrics_mean_std.csv"))
        if value != .02:
            few_paths += list((result / "fewshot").glob("**/n*/metrics_mean_std.csv"))
        for path in few_paths:
            match = re.search(r"n(\d+)", path.name if path.name.startswith("n") else path.parent.name)
            if not match: continue
            d=pd.read_csv(path,index_col=0)
            fewshot.append(dict(lambda_value=value,n_per_class=int(match[1]),macro_f1_mean=float(d.loc["macro avg","f1-score_mean"]),macro_f1_std=float(d.loc["macro avg","f1-score_std"])))
        if value == .02 or (result / "evaluation_complete.json").exists(): complete.append(value)
    df=pd.DataFrame(records);df.to_csv(OUT / "classification_per_seed.csv",index=False)
    pd.DataFrame(losses).to_csv(OUT / "loss_scale_summary.csv",index=False)
    pd.DataFrame(fewshot).to_csv(OUT / "fewshot_summary.csv",index=False)
    summary=[]
    for (value,method), group in df.groupby(["lambda_value","method"]):
        row=dict(lambda_value=value,method=method,n_head_seeds=len(group))
        for metric in ("accuracy","macro_precision","macro_recall","macro_f1"):
            row[metric+"_mean"]=group[metric].mean()
            row[metric+"_std"]=group[metric].std(ddof=1) if len(group)>1 else np.nan
        summary.append(row)
    table=pd.DataFrame(summary)
    for metric in ("accuracy","macro_precision","macro_recall","macro_f1"):
        base=table[table.lambda_value==.02].set_index("method")[metric+"_mean"]
        table[metric+"_delta_pp"]=100*(table[metric+"_mean"]-table.method.map(base))
    table.to_csv(OUT / "classification_summary.csv",index=False)
    write_json(OUT / "summary_status.json",dict(updated_utc=stamp(),completed_lambdas=complete,complete=len(complete)==3,interpretation="Local sensitivity only; stochastic head standard deviations do not measure pretraining-seed variation. No stability conclusion is preassigned."))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,4))
    for method,g in table.groupby("method"):
        ax.errorbar(g.lambda_value,100*g.macro_f1_mean,yerr=100*g.macro_f1_std.fillna(0),marker="o",capsize=3,label=method)
    ax.set(xlabel=r"SIGReg weight $\lambda$",ylabel="StarEmbed macro-F1 (%)",xticks=[.01,.02,.04],title=f"Completed evaluations: {len(complete)}/3; one pretraining seed")
    ax.legend();fig.tight_layout();fig.savefig(OUT / "lambda_sensitivity.png",dpi=180);fig.savefig(OUT / "lambda_sensitivity.pdf");plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for value in [.01,.02,.04]:
        run=BASE if value==.02 else paths(value)[0]
        log=run / "train_metrics.jsonl"
        if not log.exists(): continue
        history=pd.DataFrame([json.loads(line) for line in log.read_text().splitlines() if line.strip()])
        for key,weight,style,label in [("pretrain/inv_loss",1-value,"-","invariance"),("pretrain/sigreg_loss",value,"--","SIGReg")]:
            ax.plot(history.step,(weight*history[key]).rolling(20,min_periods=1).mean(),linestyle=style,label=f"lambda={value}: {label}")
    ax.set(xlabel="Training step",ylabel="Weighted loss (20-log-entry rolling mean)",yscale="log")
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUT / "weighted_loss_components.png",dpi=180);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare-only",action="store_true")
    ap.add_argument("--summarize-only",action="store_true")
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT / "pipeline.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=prepare();summarize()
        if args.prepare_only or args.summarize_only: return
        write_json(OUT / "process.json",dict(pid=os.getpid(),started_utc=stamp(),python=sys.executable))
        try:
            for value in VALUES:
                run,features,result=paths(value)
                if run.exists() and not (result / "pretrain_complete.json").exists():
                    raise RuntimeError(f"Partial existing run requires explicit recovery, not overwrite: {run}")
                command([sys.executable,"-m","torch.distributed.run","--standalone","--nproc_per_node=8",str(OUT / "code/train_ddp_numeric.py"),"--config",str(result / "config.yaml")],result / "pretrain.log",result / "pretrain_complete.json","pretrain",value)
                import torch
                ckpt=torch.load(run / "ckpt_final.pt",map_location="cpu",weights_only=False)
                if ckpt["step"]!=10000 or ckpt["cfg"]["loss"]["lejepa"]["lamb"]!=value: raise ValueError("Unexpected completed checkpoint")
                if any(not torch.isfinite(t).all() for t in ckpt["model"].values() if torch.is_floating_point(t)):
                    raise ValueError("Nonfinite model parameters")
                del ckpt
                metrics=[json.loads(line) for line in (run / "train_metrics.jsonl").read_text().splitlines() if line.strip()]
                write_json(result / "training_validation.json",dict(final_step=10000,logged_records=len(metrics),last_logged_step=metrics[-1]["step"],nonfinite_logged_steps=sum(bool(r.get("pretrain/nonfinite",0)) for r in metrics)))
                command([sys.executable,str(OUT / "code/extract_starembed_embeddings.py"),"--config",str(run / "config_used.yaml"),"--ckpt",str(run / "ckpt_final.pt"),"--out_dir",str(features),"--splits","train","validation","test","--repr_mode","concat","--batch_size","256","--num_workers","8","--num_gpus","8","--strict","--save_y_str"],result / "extract.log",result / "extract_complete.json","extract",value)
                evaluate(value,plan);summarize()
            state("complete",completed_lambdas=[.01,.02,.04])
        except BaseException as exc:
            state("failed",error=repr(exc));raise


if __name__=="__main__":
    main()
