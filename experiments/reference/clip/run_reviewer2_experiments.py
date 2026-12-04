#!/usr/bin/env python3
"""Reproducible reviewer-2 view probes and GLS-free raw/crop training."""
from __future__ import annotations
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

os.environ['MKL_THREADING_LAYER'] = 'GNU'
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/reviewer2'
BASE = ROOT / 'runs/EXP21_lejepa_mean_pooling_no_group_no_starembed_overlap'
FEATURES = BASE.with_name(BASE.name + '_starembed_features')
CROP_RUN = ROOT / 'runs/EXP28_lejepa_raw_crop80_no_gls_no_starembed_overlap'
SEEDS = [42, 100, 200, 300, 400]
VARIANTS = {'raw_only': [0], 'gls_only': [1], 'pf_only': [2],
            'without_raw': [1, 2], 'without_gls_encoder': [0, 2],
            'without_pf': [0, 1], 'view_mean': [0, 1, 2]}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n'); tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def state(stage, **kwargs):
    record = dict(stage=stage, pid=os.getpid(), updated_utc=stamp(), **kwargs)
    write_json(OUT / 'status.json', record); print(json.dumps(record), flush=True)


def prepare():
    code = OUT / 'code'; code.mkdir(parents=True, exist_ok=True)
    sources = {n: ROOT / n for n in ['train_ddp_numeric.py', 'model_numeric_only.py',
               'losses.py', 'probes.py', 'load_aligned_LEAVES.py',
               'extract_starembed_embeddings.py', 'reviewer2_raw_crop.py']}
    sources.update({f'benchmarks/{n}': ROOT.parent / 'my_star_embed' / n
                    for n in ['mlp.py', 'label_utils.py']})
    hashes = {}
    for name, src in sources.items():
        dst = code / name; dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and digest(src) != digest(dst):
            raise ValueError(f'Frozen source changed: {name}')
        if not dst.exists(): shutil.copy2(src, dst)
        hashes[name] = digest(dst)
    plan = json.loads((ROOT / 'results/lambda_sensitivity/protocol.json').read_text())
    cfg = yaml.safe_load((BASE / 'config_used.yaml').read_text())
    cfg['training']['output_dir'] = str(CROP_RUN)
    cfg['modalities']['periodogram'] = False
    cfg['model']['numeric']['phase_folded']['use_normalized_phase'] = False
    cfg['loss']['views_order'] = ['raw', 'raw_crop']
    cfg['raw_crop'] = dict(retained_fraction=.8, training='random contiguous valid-observation window',
                           inference='central contiguous valid-observation window',
                           independent_encoders=True, no_period_information=True,
                           implementation='reviewer2_raw_crop.RawCropModel',
                           note='phase branch configuration is reused for the second raw-time encoder; no folding')
    path = OUT / 'raw_crop80/config.yaml'; path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and yaml.safe_load(path.read_text()) != cfg: raise ValueError('Config changed')
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    protocol = dict(created_utc=stamp(), source_sha256=hashes,
                    baseline_checkpoint_sha256=digest(BASE / 'ckpt_final.pt'),
                    backbone='EXP21 frozen for branch probes; new backbone from scratch for raw/crop control',
                    feature_layout='[g.raw,g.periodogram,g.phase_folded,r.raw,r.periodogram,r.phase_folded]; 128 dimensions per block',
                    variants=VARIANTS, extra_control='view_mean averages aligned views within each band before concatenating bands',
                    crop_config=cfg, seeds=SEEDS, mlp=plan['mlp'], rf=plan['rf'],
                    heads='Fixed full-model head hyperparameters; Logistic/kNN one run, RF/MLP five seeds. MLP uses validation early stopping.',
                    limitations='One pretraining seed; branch probes do not retrain or remove the GLS dependence of PF.')
    pp = OUT / 'protocol.json'
    if pp.exists():
        old = json.loads(pp.read_text())
        for key in ['source_sha256', 'baseline_checkpoint_sha256', 'crop_config', 'mlp', 'rf']:
            if old[key] != protocol[key]: raise ValueError(f'Protocol changed: {key}')
        return old
    write_json(pp, protocol)
    return protocol


def build_features():
    marker = OUT / 'feature_slicing_complete.json'
    if marker.exists(): return
    manifest = json.loads((FEATURES / 'manifest.json').read_text())
    assert manifest['views_order'] == ['raw', 'periodogram', 'phase_folded']
    assert manifest['repr_mode'] == 'concat' and manifest['out_infos'] == ['embeddings']
    shapes = {}
    for split in ['train', 'validation', 'test']:
        with np.load(FEATURES / f'starembed_embeddings_{split}.npz', allow_pickle=True) as f:
            x = f['x']; assert x.shape[1] == 768 and np.isfinite(x).all()
            z = x.reshape(len(x), 2, 3, 128)
            for name, idx in VARIANTS.items():
                selected = z[:, :, idx, :]
                selected = selected.mean(2) if name == 'view_mean' else selected.reshape(len(x), 2, -1)
                new_x = selected.reshape(len(x), -1)
                new_avg = selected.mean(1)
                out = OUT / name / 'features'; out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out / f'starembed_embeddings_{split}.npz',
                                    x=new_x, x_avg=new_avg, y=f['y'], y_str=f['y_str'])
                for lp in FEATURES.glob(f'label_map_{split}.json'): shutil.copy2(lp, out / lp.name)
                shapes[f'{name}/{split}'] = list(new_x.shape)
    write_json(marker, dict(shapes=shapes, completed_utc=stamp()))


def evaluate(name, plan):
    result = OUT / name
    marker = result / 'evaluation_complete.json'
    if marker.exists(): return
    state('classification', variant=name)
    sys.path.insert(0, str(OUT / 'code/benchmarks'))
    from label_utils import labels_from_npz, build_label_remap, remap_y
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report
    xs, labels = [], []
    for split in ['train', 'validation', 'test']:
        with np.load(result / 'features' / f'starembed_embeddings_{split}.npz', allow_pickle=True) as f, \
             np.load(FEATURES / f'starembed_embeddings_{split}.npz', allow_pickle=True) as ref:
            x = f['x']; y = labels_from_npz(f)
            assert np.isfinite(x).all() and np.array_equal(y, labels_from_npz(ref))
            xs.append(x); labels.append(y)
    mapping, names = build_label_remap(np.concatenate(labels[:2]))
    ys = [remap_y(y, mapping) for y in labels]
    xf, yf = np.concatenate(xs[:2]), np.concatenate(ys[:2])
    scaler = StandardScaler().fit(xf)
    scaled, test = scaler.transform(xf), scaler.transform(xs[2])
    def fit(model, x, xt, seed, filename):
        path = result / 'raw' / f'seed{seed}' / filename
        if path.exists(): return
        model.fit(x, yf); pred = model.predict(xt)
        report = classification_report(ys[2], pred, labels=list(range(len(names))),
                                       target_names=names, output_dict=True, zero_division=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(report).T.to_csv(path)
    fit(LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42, n_jobs=4),
        scaled, test, 42, 'logistic_metrics_report.csv')
    fit(KNeighborsClassifier(n_neighbors=5, n_jobs=4), scaled, test, 42, 'knn_metrics_report.csv')
    for seed in SEEDS:
        fit(RandomForestClassifier(random_state=seed, n_jobs=8, **plan['rf']),
            xf, xs[2], seed, 'rf_metrics_report.csv')
    jobs = []
    try:
        for gpu, seed in enumerate(SEEDS):
            d = result / 'raw' / f'seed{seed}/mlp'; d.mkdir(parents=True, exist_ok=True)
            if (d / 'complete.json').exists(): continue
            hp = plan['mlp']
            cmd = [sys.executable, str(OUT / 'code/benchmarks/mlp.py'), '--emb_dir', str(result / 'features'),
                   '--scenario', 'concat', '--out_dir', str(d), '--seed', str(seed),
                   '--batch_sizes', str(hp['batch_size']), '--lrs', str(hp['lr']),
                   '--dropouts', str(hp['dropout']), '--accelerator', 'gpu', '--devices', '1', '--num_workers', '4']
            f = (d / 'run.log').open('a')
            p = subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                                 stdout=f, stderr=subprocess.STDOUT)
            jobs.append((p, f, d, cmd))
        pending = jobs.copy()
        while pending:
            for job in pending[:]:
                p, f, d, cmd = job
                rc = p.poll()
                if rc is None: continue
                if rc: raise RuntimeError(f'MLP failed: {d}')
                write_json(d / 'complete.json', dict(command=cmd, finished_utc=stamp()))
                pending.remove(job)
            time.sleep(2)
    finally:
        for p, f, d, cmd in jobs:
            if p.poll() is None: p.terminate()
            p.wait(); f.close()
    write_json(marker, dict(finished_utc=stamp(), feature_dim=xs[0].shape[1]))


def summarize():
    rows = []
    new_names = [*VARIANTS, 'raw_crop80', 'raw_crop80_raw_only']
    variants = {**{n: OUT/n/'raw' for n in new_names},
                'full_concat': ROOT/'results/classification_uncertainty/raw/our_full_model'}
    for name, raw in variants.items():
        for method, filename, seeds in [('Logistic', 'logistic_metrics_report.csv', [42]),
                                        ('k-NN', 'knn_metrics_report.csv', [42]),
                                        ('Random Forest', 'rf_metrics_report.csv', SEEDS),
                                        ('MLP', None, SEEDS)]:
            for seed in seeds:
                path = raw / f'seed{seed}' / filename if filename else None
                if method == 'MLP':
                    best = raw / f'seed{seed}/mlp/best_run.txt'
                    if not best.exists(): continue
                    logdir = next(l.split('=', 1)[1] for l in best.read_text().splitlines() if l.startswith('log_dir='))
                    path = Path(logdir) / 'metrics_report.csv'
                if not path.exists(): continue
                d = pd.read_csv(path, index_col=0)
                rows.append(dict(variant=name, method=method, seed=seed,
                                 accuracy=d.loc['accuracy', 'f1-score'], macro_f1=d.loc['macro avg', 'f1-score']))
    df = pd.DataFrame(rows); df.to_csv(OUT / 'classification_per_seed.csv', index=False)
    if df.empty: return
    summary = df.groupby(['variant', 'method']).agg(n_seeds=('seed','count'),
                  macro_f1_mean=('macro_f1','mean'), macro_f1_std=('macro_f1','std'),
                  accuracy_mean=('accuracy','mean'), accuracy_std=('accuracy','std')).reset_index()
    base = summary[summary.variant == 'full_concat'].set_index('method').macro_f1_mean
    summary['delta_macro_f1_pp'] = 100*(summary.macro_f1_mean-summary.method.map(base))
    summary.to_csv(OUT / 'classification_summary.csv', index=False)
    complete = [n for n in new_names if (OUT/n/'evaluation_complete.json').exists()]
    write_json(OUT/'summary_status.json', dict(completed=complete, complete=len(complete)==len(new_names), updated_utc=stamp()))
    lines = ['Reviewer 2 experiments (macro-F1 %, mean ± head-seed SD where applicable)',
             'One pretraining seed. Frozen EXP21 branch probes are not backbone-retraining ablations.',
             f'Completed new evaluations: {len(complete)}/{len(new_names)}', '']
    for name, g in summary.groupby('variant'):
        lines.append(name + ': ' + '; '.join(f'{r.method} {100*r.macro_f1_mean:.2f}' +
                    (f' ± {100*r.macro_f1_std:.2f}' if r.n_seeds>1 else '') for r in g.itertuples()))
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')


def command(cmd, name, marker):
    if marker.exists(): return
    state(name, command=cmd)
    with (OUT / f'{name}.log').open('a') as f:
        f.write(stamp()+' '+json.dumps(cmd)+'\n'); f.flush()
        subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    write_json(marker, dict(completed_utc=stamp(), command=cmd))


def train_crop(plan):
    result = OUT/'raw_crop80'
    if CROP_RUN.exists() and not (result/'pretrain_complete.json').exists():
        raise RuntimeError(f'Partial run requires explicit recovery: {CROP_RUN}')
    command([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=8',
             str(OUT/'code/reviewer2_raw_crop.py'), 'train', '--config', str(result/'config.yaml')],
             'raw_crop_pretrain', result/'pretrain_complete.json')
    import torch
    ckpt = torch.load(CROP_RUN/'ckpt_final.pt', map_location='cpu', weights_only=False)
    assert ckpt['step'] == 10000
    assert all(torch.isfinite(t).all() for t in ckpt['model'].values() if torch.is_floating_point(t))
    logs = [json.loads(l) for l in (CROP_RUN/'train_metrics.jsonl').read_text().splitlines() if l.strip()]
    assert not any(r.get('pretrain/nonfinite', 0) for r in logs)
    write_json(result/'training_validation.json', dict(step=10000, nonfinite_logged_steps=0,
               parameter_count=sum(t.numel() for t in ckpt['model'].values()), checkpoint_sha256=digest(CROP_RUN/'ckpt_final.pt')))
    del ckpt
    command([sys.executable, str(OUT/'code/reviewer2_raw_crop.py'), 'extract',
             '--config', str(CROP_RUN/'config_used.yaml'), '--ckpt', str(CROP_RUN/'ckpt_final.pt'),
             '--out_dir', str(result/'features'), '--splits', 'train', 'validation', 'test',
             '--batch_size', '256', '--num_workers', '8', '--num_gpus', '8', '--strict'],
             'raw_crop_extract', result/'extract_complete.json')
    for split in ['train','validation','test']:
        with np.load(result/'features'/f'starembed_embeddings_{split}.npz', allow_pickle=True) as f:
            assert f['x'].shape[1] == 512
            z = f['x'].reshape(-1,2,2,128)[:,:,0,:]
            d = OUT/'raw_crop80_raw_only/features'; d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d/f'starembed_embeddings_{split}.npz', x=z.reshape(len(z),-1),
                                x_avg=z.mean(1), y=f['y'], y_str=f['y_str'])
    for name in ['raw_crop80', 'raw_crop80_raw_only']:
        evaluate(name, plan); summarize()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['prepare','branches','baselines','crop','all','summarize'])
    args = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan = prepare()
        if args.mode == 'prepare': build_features(); return
        if args.mode == 'summarize': summarize(); return
        try:
            if args.mode in ['branches','all']:
                build_features()
                for name in VARIANTS:
                    evaluate(name, plan); summarize()
            if args.mode == 'baselines':
                for name in ['astromer2_corrected','falco_corrected']:
                    if not (OUT/name/'extract_complete.json').exists():
                        raise RuntimeError(f'Corrected baseline extraction incomplete: {name}')
                    evaluate(name,plan);summarize()
            if args.mode in ['crop','all']: train_crop(plan)
            state('complete' if args.mode=='all' else args.mode+'_complete')
        except BaseException as exc:
            state('failed', error=repr(exc)); raise


if __name__ == '__main__': main()
