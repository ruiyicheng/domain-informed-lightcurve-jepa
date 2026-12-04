"""Extract both released AstroCo models and run the existing fixed-head protocol."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'clip_experiments'
sys.path.insert(0,str(ROOT))
import run_reviewer2_experiments as benchmark
from run_reviewer2_experiments import OUT, SEEDS, write_json, stamp


def status(stage,**kwargs):
    record=dict(stage=stage,pid=os.getpid(),updated_utc=stamp(),**kwargs)
    write_json(OUT/'astroco_status.json',record)
    print(json.dumps(record),flush=True)


def extract(size,gpu):
    result=OUT/f'astroco_{size}_released'
    result.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',MKL_THREADING_LAYER='GNU')
    for mode,marker in [('extract','extract_complete.json'),('latency','latency.json')]:
        if (result/marker).exists():
            continue
        cmd=[sys.executable,'-u',str(HERE/'benchmark_starembed.py'),'--size',size]
        if mode=='latency':cmd.append('--latency-only')
        with (result/f'{mode}.log').open('a') as log:
            subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    return size


def summarize():
    rows=[]
    for size in ['s','l']:
        result=OUT/f'astroco_{size}_released'
        for method,file,seeds in [('Logistic','logistic_metrics_report.csv',[42]),
                                  ('k-NN','knn_metrics_report.csv',[42]),
                                  ('Random Forest','rf_metrics_report.csv',SEEDS),
                                  ('MLP',None,SEEDS)]:
            for seed in seeds:
                path=result/'raw'/f'seed{seed}'/file if file else None
                if method=='MLP':
                    best=result/'raw'/f'seed{seed}'/'mlp/best_run.txt'
                    if not best.exists():continue
                    logdir=next(l.split('=',1)[1] for l in best.read_text().splitlines() if l.startswith('log_dir='))
                    path=Path(logdir)/'metrics_report.csv'
                if not path.exists():continue
                d=pd.read_csv(path,index_col=0)
                rows.append(dict(model=f'AstroCo-{size.upper()}',method=method,seed=seed,
                                 macro_f1=d.loc['macro avg','f1-score'],accuracy=d.loc['accuracy','f1-score']))
    if not rows:return
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'astroco_classification_per_seed.csv',index=False)
    summary=df.groupby(['model','method']).agg(n=('seed','count'),macro_f1_mean=('macro_f1','mean'),
                macro_f1_std=('macro_f1','std'),accuracy_mean=('accuracy','mean')).reset_index()
    summary.to_csv(OUT/'astroco_classification_summary.csv',index=False)
    full=pd.read_csv(OUT/'classification_summary.csv')
    full=full[full.variant=='full_concat'].set_index('method')
    def score(model,method):
        if model=='Ours':
            r=full.loc[method];n=r.n_seeds
        else:
            d=summary[(summary.model==model)&(summary.method==method)]
            if d.empty:return 'Pending'
            r=d.iloc[0];n=r.n
        return f'{100*r.macro_f1_mean:.2f}'+(f' ± {100*r.macro_f1_std:.2f}' if n>1 else '')
    text=('Released AstroCo checkpoints evaluated on the same StarEmbed seven-class test set as EXP21. '
          'Values are macro-F1 (%); ± is sample SD over five classifier seeds for MLP/RF, with one run for logistic/k-NN.\n\n'
          '|Classifier|AstroCo-S|AstroCo-L|Ours (EXP21)|\n|---|---:|---:|---:|\n')
    for method in ['Logistic','MLP','Random Forest','k-NN']:
        text+='|'+method+'|'+'|'.join(score(m,method) for m in ['AstroCo-S','AstroCo-L','Ours'])+'|\n'
    text+=('\nProtocol: 27,999 training, 3,967 validation and 7,956 test records, with source order and labels '
           'matched to EXP21. Frozen encoders; fixed full-model head hyperparameters. MLP selects its checkpoint '
           'using validation loss; logistic/RF/k-NN fit on train+validation as in the existing benchmark. '
           'No encoder fine-tuning or validation/test-driven input selection.\n\n'
           'Input adaptation: independently encode g and r using the same single-band model; concatenate embeddings. '
           'Use observed timestamps and photometric errors, sort by time, retain the last up to 200 observations, '
           'and center time and magnitude within the window. Use the released layer mixture and mean pooling. '
           'Because the released forward does not accept a padding mask, batch by exact valid length without padding. '
           'The only code compatibility change is the positional-embedding import path. All encoder weights load strictly.\n\n'
           'Comparability: AstroCo uses the author’s released MACHO R-band pretraining; ours uses LEAVES. '
           'This is a frozen-checkpoint transfer comparison, not a matched-pretraining-data or compute experiment. '
           'AstroCo uses at most 200 observations per band, while ours uses up to 1,000 per view. '
           'The source adaptation/window policy and classifier settings may affect transfer performance. '
           'These results should not be interpreted as a ranking of architectures under equal training conditions.\n\n')
    text+='|Model|Encoder parameters|Mean latency (ms)|Sources/s|Peak allocated MiB|\n|---|---:|---:|---:|---:|\n'
    for size in ['s','l']:
        p=OUT/f'astroco_{size}_released/latency.json'
        if p.exists():
            d=json.loads(p.read_text())
            text+=f'|AstroCo-{size.upper()}|{d["metadata"]["parameters"]:,}|{d["mean_ms"]:.2f}|{d["serial_sources_per_second"]:.2f}|{d["peak_allocated_mib"]:.2f}|\n'
    text+=('\nCost: 512 seeded StarEmbed test records, one V100, FP32, batch-one two-band inference, up to 200 valid points/band. '
           'Includes CPU preparation, transfers, encoders, pooling and concatenation; excludes file reads/startup. '
           'Throughput is the reciprocal of mean serial latency, not maximum batched throughput. '
           'Peak memory is PyTorch allocation and excludes CUDA context/allocator reserve.\n\n'
           'Source: [author’s released models](https://huggingface.co/AntonyT1207/AstroCo), '
           '[paper](https://arxiv.org/abs/2509.24134). Pinned repository revision: '
           '`6359d10cd16023029e00acb1f8726238ccf51923`. Download hashes and original files are in '
           '`astroco/upstream/download_manifest.json`; per-model audits, features and head reports are in '
           '`clip_experiments/results/reviewer2/astroco_{s,l}_released/`.\n')
    (ROOT/'rebuttal_astroco_results.md').write_text(text)


def main():
    with (OUT/'astroco.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            plan=json.loads((OUT/'protocol.json').read_text())
            write_json(OUT/'astroco_protocol.json',dict(created_utc=stamp(),seeds=SEEDS,
                mlp=plan['mlp'],rf=plan['rf'],fixed_head_hyperparameters=True,
                checkpoints='Released S/L, frozen; MACHO pretraining',
                windows='Last up to 200 time-sorted observations, zero-mean time/magnitude; no padding',
                limitation='Different pretraining data and length from EXP21; transfer comparison'))
            status('extracting')
            benchmark.state=status
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={size:pool.submit(extract,size,gpu) for size,gpu in [('s',6),('l',7)]}
                for size in ['s','l']:
                    jobs[size].result()
                    status('evaluating',model=size)
                    benchmark.evaluate(f'astroco_{size}_released',plan)
                    summarize()
            status('complete')
        except BaseException as exc:
            status('failed',error=repr(exc));raise


if __name__=='__main__':main()
