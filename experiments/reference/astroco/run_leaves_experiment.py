"""Pretrain AstroCo-S, then automatically extract and evaluate both input lengths."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pandas as pd
import torch
import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'clip_experiments'
sys.path.insert(0,str(ROOT))
import run_reviewer2_experiments as benchmark
from run_reviewer2_experiments import OUT,SEEDS,write_json,stamp,digest

RESULT=OUT/'astroco_s_leaves'


def status(stage,**kwargs):
    record=dict(stage=stage,pid=os.getpid(),updated_utc=stamp(),**kwargs)
    write_json(RESULT/'status.json',record);print(json.dumps(record),flush=True)


def command(cmd,log,gpus):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpus,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',MKL_THREADING_LAYER='GNU')
    with log.open('a') as f:
        subprocess.run(cmd,cwd=HERE.parent,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


def extract(length,checkpoint,gpu):
    result=OUT/f'astroco_s_leaves_len{length}';result.mkdir(exist_ok=True)
    if not (result/'extract_complete.json').exists():
        command([sys.executable,'-u',str(HERE/'evaluate_leaves.py'),'--checkpoint',str(checkpoint),
                 '--length',str(length)],result/'extract.log',str(gpu))


def summarize():
    rows=[]
    for length in [200,1000]:
        raw=OUT/f'astroco_s_leaves_len{length}/raw'
        for method,file,seeds in [('Logistic','logistic_metrics_report.csv',[42]),
                                  ('k-NN','knn_metrics_report.csv',[42]),
                                  ('Random Forest','rf_metrics_report.csv',SEEDS),('MLP',None,SEEDS)]:
            for seed in seeds:
                path=raw/f'seed{seed}'/file if file else None
                if method=='MLP':
                    best=raw/f'seed{seed}/mlp/best_run.txt'
                    if not best.exists():continue
                    logdir=next(l.split('=',1)[1] for l in best.read_text().splitlines() if l.startswith('log_dir='))
                    path=Path(logdir)/'metrics_report.csv'
                if not path.exists():continue
                d=pd.read_csv(path,index_col=0)
                assert d.loc['macro avg','support']==7956
                rows.append(dict(length=length,method=method,seed=seed,macro_f1=d.loc['macro avg','f1-score'],
                                 accuracy=d.loc['accuracy','f1-score']))
    if not rows:return
    df=pd.DataFrame(rows);df.to_csv(RESULT/'classification_per_seed.csv',index=False)
    summary=df.groupby(['length','method']).agg(n=('seed','count'),macro_f1_mean=('macro_f1','mean'),
        macro_f1_std=('macro_f1','std'),accuracy_mean=('accuracy','mean')).reset_index()
    summary.to_csv(RESULT/'classification_summary.csv',index=False)
    full=pd.read_csv(OUT/'classification_summary.csv');full=full[full.variant=='full_concat'].set_index('method')
    released=pd.read_csv(OUT/'astroco_classification_summary.csv');released=released[released.model=='AstroCo-S'].set_index('method')
    def score(r,n):return f'{100*r.macro_f1_mean:.2f}'+(f' ± {100*r.macro_f1_std:.2f}' if n>1 else '')
    text=('AstroCo-S pretrained from random initialization on LEAVES, using the same overlap-excluded manifest '
          'and original 90/10 pretraining split as EXP21, excluding audited invalid records within each split. Encoder: 5,931,110 parameters. Training: 10,000 optimizer steps, '
          'eight V100 GPUs, effective batch 1,024 (64/GPU × 2 accumulation steps), up to 1,000 observations, '
          'AdamW lr=2e-4, weight decay=0.01, gradient clipping=1, FP16 AMP, seed 1234. '
          'The final checkpoint is selected by the fixed step budget, not validation/test performance.\n\n'
          'StarEmbed seven-class test macro-F1 (%), 7,956 records; mean ± sample SD over five head seeds for MLP/RF.\n\n'
          '|Head|LEAVES, 200 points|LEAVES, 1000 points|Released MACHO-S, 200 points|Ours|\n|---|---:|---:|---:|---:|\n')
    for method in ['Logistic','MLP','Random Forest','k-NN']:
        values=[]
        for length in [200,1000]:
            d=summary[(summary.length==length)&(summary.method==method)]
            values.append(score(d.iloc[0],d.iloc[0].n) if not d.empty else 'Pending')
        text+='|'+method+'|'+'|'.join(values+[score(released.loc[method],released.loc[method].n),
                                               score(full.loc[method],full.loc[method].n_seeds)])+'|\n'
    text+=('\nThe released encoder architecture is retained. The local trainer follows the masked-reconstruction '
           'objective: 50% of valid points are probed, with 30% masked, 10% replaced by random within-curve '
           'magnitudes, and 10% unchanged. Masked magnitudes use a learned scalar initialized to zero; their '
           'time/error inputs are zeroed. A LayerNorm+linear reconstruction head predicts magnitudes. '
           'RMSE is computed on probed valid positions. Padding is excluded from attention, convolution input '
           'and BatchNorm statistics; equivalence to released inference on unpadded inputs is numerically verified. '
           'The full upstream training framework was not released, so these training components are a documented local implementation.\n\n'
           'The LR, step budget, effective batch and maximum length match the local comparison protocol; '
           'the original AstroCo-S paper used lr=7.5e-4 and 200-point windows. One pretraining seed was run. '
           'Equal steps/batch do not imply equal FLOPs across architectures or objectives.\n\n'
           'Downstream: frozen encoders, g/r concatenation, existing fixed four-head hyperparameters and identical '
           'train/validation/test records. The 200-point test retains the last 200 sorted observations, matching '
           'the released-checkpoint evaluation; the 1,000-point test uses the first 1,000 sorted observations, '
           'matching EXP21’s prefix policy. Both center time/magnitude and retain measured errors. '
           'Input lengths are reported separately; neither is selected using test accuracy.\n\n')
    run=Path(yaml.safe_load((RESULT/'config.yaml').read_text())['output_dir'])
    if (run/'data_audit.json').exists():
        data=json.loads((run/'data_audit.json').read_text())
        text+=f'Data audit: {data["training"]:,} training and {data["held_out"]:,} held-out records after excluding {data.get("excluded_total",0)} invalid records.\n\n'
    if (run/'complete.json').exists():
        d=json.loads((run/'complete.json').read_text())
        text+=f'Training completed in {d["elapsed_s"]/3600:.3f} hours. Checkpoint SHA-256: `{d["checkpoint_sha256"]}`.\n\n'
    text+='|Max points|Mean latency (ms)|Serial sources/s|Peak allocated MiB|\n|---|---:|---:|---:|\n'
    for length in [200,1000]:
        p=OUT/f'astroco_s_leaves_len{length}/latency.json'
        if p.exists():
            d=json.loads(p.read_text());text+=f'|{length}|{d["mean_ms"]:.2f}|{d["serial_sources_per_s"]:.2f}|{d["peak_allocated_mib"]:.2f}|\n'
    text+='\nLatency: one V100, FP32, batch one, two bands, 512 seeded test records; includes input preparation and transfers, excludes disk I/O and startup.\n'
    (ROOT/'rebuttal_astroco_leaves_results.md').write_text(text)


def main():
    RESULT.mkdir(exist_ok=True)
    with (RESULT/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            cfgpath=RESULT/'config.yaml';cfg=yaml.safe_load(cfgpath.read_text());run=Path(cfg['output_dir'])
            if cfg.get('data_audit_summary'):
                audit=json.loads(Path(cfg['data_audit_summary']).read_text())
                assert audit['complete'] and audit['manifest_sha256']==digest(cfg['manifest'])
                assert len(Path(cfg['excluded_paths']).read_text().splitlines())==audit['invalid']
            files=['train_leaves.py','leaves_model.py','evaluate_leaves.py','run_leaves_experiment.py','audit_leaves.py',
                   'benchmark_starembed.py','runtime/Astroco.py','runtime/AstromerPosEmbedding.py',
                   'upstream/astro_model_arch/hyparams_astroco_s.yaml']
            hashes={name:digest(HERE/name) for name in files}
            for name in files:
                dest=RESULT/'code'/name;dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists():assert digest(dest)==hashes[name]
                else:shutil.copy2(HERE/name,dest)
            write_json(RESULT/'protocol.json',dict(config=cfg,source_sha256=hashes,created_utc=stamp(),
                from_scratch=True,pretrained_checkpoint_used_for_initialization=False,
                published_encoder='AstroCo-S 4 layers, 4 heads × 69 dimensions, convolution kernel 32',
                lr_choice='Matched local LEAVES baseline lr, not tuned on StarEmbed',
                normalization='Zero-mean time/magnitude, original errors; padding-aware attention/BatchNorm',
                downstream_lengths=[200,1000],head_seeds=SEEDS))
            if not (run/'complete.json').exists():
                cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=8',
                     str(HERE/'train_leaves.py'),'--config',str(cfgpath)]
                checkpoints=sorted(run.glob('ckpt_step*.pt'))
                if checkpoints:cmd+=['--resume',str(checkpoints[-1])]
                status('pretraining',config=str(cfgpath),run=str(run),resume_checkpoint=str(checkpoints[-1]) if checkpoints else None)
                command(cmd,RESULT/'train.log','0,1,2,3,4,5,6,7')
            complete=json.loads((run/'complete.json').read_text());assert complete['step']==10000
            checkpoint=Path(complete['checkpoint'])
            state=torch.load(checkpoint,map_location='cpu',weights_only=False)
            assert state['step']==10000
            assert all(torch.isfinite(v).all() for v in state['model'].values() if v.is_floating_point())
            del state
            assert digest(checkpoint)==complete['checkpoint_sha256']
            assert all(digest(HERE/n)==h for n,h in hashes.items())
            status('extracting')
            benchmark.state=status
            plan=json.loads((OUT/'protocol.json').read_text())
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={length:pool.submit(extract,length,checkpoint,gpu) for length,gpu in [(200,6),(1000,7)]}
                for length in [200,1000]:
                    jobs[length].result()
                    benchmark.evaluate(f'astroco_s_leaves_len{length}',plan)
                    summarize()
            status('complete',report=str(ROOT/'rebuttal_astroco_leaves_results.md'))
        except BaseException as exc:
            status('failed',error=repr(exc));raise


if __name__=='__main__':main()
