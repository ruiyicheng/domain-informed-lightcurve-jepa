#!/usr/bin/env python3
"""Matched raw-input inference and fixed-batch training-step cost on one V100.

Inference uses the same seeded 512 StarEmbed test rows for every model. Existing
baseline preprocessing is reproduced (including its index times/unit errors).
Training is a core optimizer-step benchmark on the same cached LEAVES batch,
not a remeasurement of complete eight-GPU pretraining or data-loading throughput.
"""
from __future__ import annotations
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
os.environ['MKL_THREADING_LAYER'] = 'GNU'
import numpy as np
import pandas as pd
import torch
import yaml
from run_reviewer2_experiments import ROOT, OUT, BASE, digest, write_json
from benchmark_starembed_latency import measure as measure_exp21, load_arrow_rows, get_sourceid


def module(name, path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name,path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def build(name):
    if name == 'exp21':
        from train_ddp_numeric import build_model
        cfgpath = BASE/'config_used.yaml'; ckptpath = BASE/'ckpt_final.pt'
        cfg=yaml.safe_load(cfgpath.read_text()); model=build_model(cfg)
        key='model'
    elif name == 'astromer2':
        p=ROOT.parent/'astromer-2'
        m=module('reviewer2_astromer_training',p/'train_astromer2_ddp.py')
        cfgpath=p/'conf/astromer2_leaves_no_starembed_overlap_exp10_size.yaml'
        cfg=yaml.safe_load(cfgpath.read_text()); mc=cfg['model']
        model=m.Astromer2Encoder(**{k:mc[k] for k in ['d_model','n_heads','n_layers','d_ff','dropout','base']})
        ckptpath=p/cfg['starembed']['ckpt_path']; key='encoder'
    else:
        p=ROOT.parent/'falco'
        m=module('reviewer2_falco_model',p/'falco_model.py')
        cfgpath=p/'falco_leaves_no_starembed_overlap_exp10_size.yaml'
        cfg=yaml.safe_load(cfgpath.read_text()); model=m.FALCOModel(**cfg['model'])
        ckptpath=p/cfg['starembed']['ckpt_path']; key='model'
    ckpt=torch.load(ckptpath,map_location='cpu',weights_only=False)
    model.load_state_dict(ckpt[key],strict=True)
    return model.to('cuda'),cfg,dict(config=str(cfgpath),checkpoint=str(ckptpath),
               checkpoint_sha256=digest(ckptpath),parameters=sum(p.numel() for p in model.parameters()))


def baseline_cpu(row, band, length, name):
    a=np.asarray(row['bands_data'][band]['target'],dtype=np.float32)
    mean=float(a.mean()) if len(a) else 0.; std=float(a.std()) if len(a) else 1.
    denom=std+1e-8 if name=='astromer2' else (std if std>0 else 1.)
    a=(a-mean)/denom
    n=min(len(a),length)
    mag=np.zeros(length,np.float32)
    if n: mag[-n:]=a[-n:]
    pad=np.ones(length,bool)
    if n: pad[-n:]=False
    times=np.arange(length,dtype=np.float32) if name=='falco' else np.zeros(length,np.float32)
    if name=='astromer2' and n: times[-n:]=np.arange(n)
    return tuple(torch.from_numpy(x)[None,:] for x in (times,mag,np.ones(length,np.float32),pad))


@torch.inference_mode()
def baseline_measure(model,row,length,name,return_embedding=False):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter(); reps=[]
    times=dict(cpu_prepare_ms=0.,h2d_ms=0.,preprocess_ms=0.,encoder_ms=0.,output_ms=0.)
    for band in ['g','r']:
        t=time.perf_counter(); inputs=baseline_cpu(row,band,length,name)
        times['cpu_prepare_ms']+=(time.perf_counter()-t)*1000
        t=time.perf_counter(); ts,mag,err,pad=[x.to('cuda') for x in inputs]
        torch.cuda.synchronize(); times['h2d_ms']+=(time.perf_counter()-t)*1000
        t=time.perf_counter()
        if name=='falco': z=model.encode_pooled(ts,mag,err,pad,pooling='mean')
        else:
            h=model.encode_without_mask(ts,mag,pad)
            valid=(~pad)[...,None]
            z=(h*valid).sum(1)/valid.sum(1).clamp_min(1)
        reps.append(z)
        torch.cuda.synchronize(); times['encoder_ms']+=(time.perf_counter()-t)*1000
    t=time.perf_counter(); emb=torch.cat(reps[::-1],dim=1).cpu().numpy()
    torch.cuda.synchronize(); times['output_ms']=(time.perf_counter()-t)*1000
    times['total_ms']=(time.perf_counter()-start)*1000
    times['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
    times['peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
    if not np.isfinite(emb).all(): raise ValueError(f'Nonfinite {name} embedding')
    return (times,emb) if return_embedding else times


def describe(rows, metadata, out):
    pd.DataFrame(rows).to_csv(out/'measurements.csv',index=False)
    summary=dict(metadata=metadata)
    for k in rows[0]:
        if k.endswith(('_ms','_mib')):
            x=np.asarray([r[k] for r in rows])
            summary[k]=dict(mean=float(x.mean()),median=float(np.median(x)),
                p95=float(np.percentile(x,95)),p99=float(np.percentile(x,99)),max=float(x.max()),
                std=float(x.std(ddof=1)))
    key='total_ms' if 'total_ms' in rows[0] else 'step_ms'
    summary['serial_items_per_s']=1000*metadata['batch_size']/summary[key]['mean']
    write_json(out/'summary.json',summary)
    print(json.dumps(summary),flush=True)


def inference(model,args,meta):
    model.eval()
    rows=load_arrow_rows(ROOT.parent/'data_complete/data_complete/test','data-*.arrow',strict=True)
    validated=json.loads((ROOT/'results/inference_latency_exp21_v100/validated_test_index.json').read_text())
    eligible=np.array([r[0] for r in validated['records']],dtype=int)
    indices=eligible[np.random.default_rng(42).permutation(len(eligible))[:args.limit]]
    meta.update(batch_size=1,source_count=len(indices),length=args.length,precision='FP32',
        bands=['g','r'],source_indices=indices.tolist(),
        input_protocol='EXP21 observed-time/error preprocessing; baselines retain zscore/index-time/unit-error protocol with strict checkpoint loading and safe attention backend',
        excluded='Arrow loading/decoding, model startup, output-file writing',
        GPU=str(torch.cuda.get_device_name()),gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'))
    def measure(row):
        if args.model=='exp21': return measure_exp21(model,row,args.length,['raw','periodogram','phase_folded'])
        return baseline_measure(model,row,args.length,args.model)
    if args.model!='exp21' and args.length==200:
        directory=ROOT.parent/('astromer-2' if args.model=='astromer2' else 'falco')
        directory=directory/('starembed_embeddings_astromer2_no_starembed_overlap_exp10_size' if args.model=='astromer2'
                             else 'starembed_embeddings_falco_no_starembed_overlap_exp10_size')
        filename='astromer2_embeddings_test.npz' if args.model=='astromer2' else 'falco_embeddings_test.npz'
        with np.load(directory/filename,allow_pickle=True) as ref:
            errors=[]; recovered=0
            for idx in indices[:8]:
                _,z=baseline_measure(model,rows[idx],args.length,args.model,True)
                if not np.isfinite(ref['x'][idx]).all():
                    recovered+=1; continue
                errors.append(float(np.max(np.abs(z[0]-ref['x'][idx]))))
                if args.model=='falco':
                    assert np.allclose(z[0],ref['x'][idx],atol=5e-4,rtol=5e-4),errors[-1]
        meta['old_feature_comparison_max_error']=max(errors) if errors else None
        meta['old_nonfinite_records_recovered_in_check']=recovered
        meta['checkpoint_audit_note']=('Correctly loads all 54 state entries; original extraction stripped valid prefixes and matched zero keys'
             if args.model=='astromer2' else 'Disable fused MHA fastpath to avoid nonfinite outputs for left-padded causal sequences')
    for i in range(10): measure(rows[indices[i%len(indices)]])
    output=[]
    for i,idx in enumerate(indices):
        output.append(dict(source_index=int(idx),source_id=str(get_sourceid(rows[idx])),**measure(rows[idx])))
        if (i+1)%128==0: print(f'{args.model} {args.length}: {i+1}/{len(indices)}',flush=True)
    describe(output,meta,args.out)


def training(model,args,cfg,meta):
    from train_ddp_numeric import build_losses, split_paths
    # The raw-input helper adds lomb_scargle_test to sys.path; load this repo's
    # collator explicitly, including the best_period field required by EXP21.
    precomputed_collate=module('reviewer2_leaves_loader',ROOT/'load_aligned_LEAVES.py').precomputed_collate
    manifest=Path(yaml.safe_load((BASE/'config_used.yaml').read_text())['data']['precomputed']['manifest'])
    paths,_=split_paths(manifest.read_text().splitlines(),.1,1234)
    # Same held-in training examples and padded length for every model.
    indices=np.random.default_rng(42).choice(len(paths),args.batch_size,replace=False)
    samples=[torch.load(paths[i],map_location='cpu',weights_only=True) for i in indices]
    batch=precomputed_collate(samples)
    batch={'X':{k:v.to('cuda') for k,v in batch['X'].items()}}
    lc=batch['X']['lc']; ts,mag,err,pad=lc[...,0],lc[...,1],lc[...,2],lc[...,3]<=0
    if args.model!='exp21':
        # Baselines need only the same raw observations; free unused view tensors.
        del batch
    del samples; gc.collect(); torch.cuda.empty_cache()
    model.train(); opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda')
    loss_fn=build_losses(cfg).to('cuda') if args.model=='exp21' else None
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            if args.model=='exp21': out=model(batch)
            else: out=model(ts,mag,err,pad)
        if args.model=='exp21':
            z={k:v.float() for k,v in out['projections'].items()}
            loss=loss_fn(torch.stack(list(z.values())),z)['total']
        else: loss=out['loss_recon' if args.model=='astromer2' else 'loss_pretrain']
        if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(norm): raise ValueError('Nonfinite gradients')
        scaler.step(opt); scaler.update()
        return float(loss.detach())
    for _ in range(5): step()
    measurements=[]
    for i in range(args.steps):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t=time.perf_counter()
        loss=step(); torch.cuda.synchronize()
        measurements.append(dict(step=i,loss=loss,step_ms=(time.perf_counter()-t)*1000,
            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
    meta.update(batch_size=args.batch_size,length=1000,precision='FP16 AMP with FP32 parameters/optimizer',
                measured_steps=args.steps,warmup_steps=5,training_sample_indices=indices.tolist(),
                protocol='One-GPU core training step: forward, objective, backward, gradient clipping, AdamW; inputs resident on GPU',
                excluded='Preprocessing, loading, H2D, online label probes, DDP communication; SIGReg batch is 128, not published global 1024',
                GPU=str(torch.cuda.get_device_name()),checkpoint_modified_on_disk=False)
    describe(measurements,meta,args.out)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',choices=['exp21','astromer2','falco'],required=True)
    ap.add_argument('--task',choices=['inference','training'],required=True)
    ap.add_argument('--length',type=int,default=1000)
    ap.add_argument('--limit',type=int,default=512)
    ap.add_argument('--steps',type=int,default=30)
    ap.add_argument('--batch-size',type=int,default=128)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'summary.json').exists(): raise FileExistsError(args.out)
    torch.set_num_threads(1);torch.manual_seed(42);np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    # Fused Transformer inference fastpath can produce NaNs with causal left padding.
    # Use the ordinary SDPA-backed path for both baselines, retaining identical weights.
    torch.backends.mha.set_fastpath_enabled(False)
    model,cfg,meta=build(args.model)
    meta.update(model=args.model,task=args.task,torch_version=torch.__version__,cuda_version=torch.version.cuda,
                benchmark_sha256=digest(Path(__file__)))
    if args.task=='inference': inference(model,args,meta)
    else: training(model,args,cfg,meta)


if __name__=='__main__': main()
