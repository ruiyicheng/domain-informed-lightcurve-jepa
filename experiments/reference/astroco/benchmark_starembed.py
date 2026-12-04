"""Released MACHO-pretrained AstroCo checkpoints on the existing StarEmbed split.

No padding is passed to the official forward, which has no padding-mask input.
Extraction batches equal valid lengths and restores the reference source order.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/'clip_experiments'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE/'runtime'))
from Astroco import Astroco
from extract_reviewer2_baselines import make_index
from benchmark_starembed_latency import load_arrow_rows, extract_band_arrays
from run_reviewer2_experiments import OUT, FEATURES, write_json, digest, stamp


def build(size):
    ckptpath = HERE/'upstream'/f'astroco_{size}.ckpt'
    cfg = yaml.safe_load((HERE/'upstream/astro_model_arch'/f'hyparams_astroco_{size}.yaml').read_text())
    ckpt = torch.load(ckptpath, map_location='cpu', weights_only=True)
    assert ckpt['hyper_parameters']['arch'] == cfg['arch']
    model = Astroco(**cfg)
    state = {k[len('model.'):]: v for k,v in ckpt['state_dict'].items() if k.startswith('model.')}
    model.load_state_dict(state, strict=True)
    assert set(state) == set(model.state_dict())
    assert all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point())
    meta = dict(size=size, parameters=sum(p.numel() for p in model.parameters()),
                checkpoint=str(ckptpath), checkpoint_sha256=digest(ckptpath),
                checkpoint_global_step=ckpt['global_step'], strict_encoder_loading=True,
                loaded_state_keys=len(state), excluded_state_keys=[k for k in ckpt['state_dict'] if not k.startswith('model.')],
                revision='6359d10cd16023029e00acb1f8726238ccf51923',
                source='https://huggingface.co/AntonyT1207/AstroCo',
                script_sha256=digest(Path(__file__)), precision='FP32',
                pretraining='Released MACHO R-band checkpoint; no LEAVES pretraining or StarEmbed encoder fine-tuning',
                input_protocol='Finite observed times/magnitudes/absolute errors; sort time; last up to 200 observations; zero-mean time and magnitude per window; no padding',
                representation='Official learned layer mixture; mean over valid observations; concatenate g then r',
                adaptation='Same single-band encoder applied independently to ZTF g and r',
                window_selection='Fixed before test evaluation; no tuning on validation or test',
                compatibility='Import path fix only; original forward unchanged',
                device=torch.cuda.get_device_name(), started_utc=stamp())
    return model.cuda().eval(), meta


def window(row, band, length=200):
    t,m,e = extract_band_arrays(row, band)
    assert len(t)>0
    idx = np.argsort(t, kind='stable')[-length:]
    t = t[idx].astype(np.float64)
    m = m[idx].astype(np.float64)
    return np.stack([(t-t.mean()).astype(np.float32), (m-m.mean()).astype(np.float32), e[idx]],axis=-1)


@torch.inference_mode()
def encode(model, arrays):
    x = torch.from_numpy(np.stack(arrays)).cuda()
    batch = {'LC':{'time_0':x[...,0:1], 'brightness_0':x[...,1:2], 'brightness_err_0':x[...,2:3]}}
    output,_ = model(batch)
    z = output['LC'][f'z_emb_{len(model.blocks)}'].mean(dim=1)
    assert torch.isfinite(z).all()
    return z.cpu().numpy()


def extract(model, meta, args, out):
    manifest = dict(meta, splits={})
    validation = dict(strict_encoder_loading=True, batch_vs_single_max_error=0.)
    for split in ['train','validation','test']:
        dst = out/'features'/f'starembed_embeddings_{split}.npz'
        if dst.exists() and not args.limit:
            continue
        rows = load_arrow_rows(ROOT.parent/'data_complete/data_complete'/split,'data-*.arrow',strict=True)
        indices = make_index(split,rows)
        if args.limit:
            indices = indices[:args.limit]
        reps = []
        length_counts = {}
        for band in ['g','r']:
            arrays = [window(rows[item['row_idx']],band) for item in indices]
            groups = defaultdict(list)
            for i,a in enumerate(arrays):
                assert np.isfinite(a).all()
                groups[len(a)].append(i)
            z = np.empty((len(indices),model.d_model),np.float32)
            processed = 0
            for length, members in sorted(groups.items()):
                for start in range(0,len(members),args.batch_size):
                    chosen = members[start:start+args.batch_size]
                    value = encode(model,[arrays[i] for i in chosen])
                    z[chosen] = value
                    if start==0 and len(chosen)>1 and length in [min(groups),max(groups)]:
                        alone = encode(model,[arrays[chosen[0]]])
                        error = float(np.max(np.abs(alone[0]-value[0])))
                        np.testing.assert_allclose(alone[0],value[0],rtol=1e-4,atol=2e-5)
                        validation['batch_vs_single_max_error'] = max(validation['batch_vs_single_max_error'],error)
                    processed += len(chosen)
                    if processed%2048 < len(chosen):
                        print(f'{args.size} {split} {band}: {processed}/{len(indices)}',flush=True)
            length_counts[band] = {str(k):len(v) for k,v in groups.items()}
            reps.append(z)
        x = np.concatenate(reps,axis=1)
        with np.load(FEATURES/f'starembed_embeddings_{split}.npz',allow_pickle=True) as ref:
            n = len(indices)
            assert np.array_equal(np.asarray([i['class_str'] for i in indices]),ref['y_str'][:n].astype(str))
            dst.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dst,x=x,x_avg=(reps[0]+reps[1])*.5,y=ref['y'][:n],y_str=ref['y_str'][:n])
        manifest['splits'][split] = dict(shape=list(x.shape), all_finite=True,
                                        labels_and_source_order_match_exp21=True, length_counts=length_counts)
        write_json(out/'features/manifest.json',manifest)
        print(f'Completed {args.size} {split}: {x.shape}',flush=True)
    write_json(out/'validation.json',validation)
    write_json(out/'extract_complete.json',dict(completed_utc=stamp(), **meta))


@torch.inference_mode()
def latency(model, meta, out, limit):
    rows = load_arrow_rows(ROOT.parent/'data_complete/data_complete/test','data-*.arrow',strict=True)
    idx = make_index('test',rows)
    chosen = np.random.default_rng(42).permutation(len(idx))[:limit]
    def measure(row):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        g = encode(model,[window(row,'g')]);r = encode(model,[window(row,'r')])
        z = np.concatenate([g,r],axis=1)
        torch.cuda.synchronize()
        ms = (time.perf_counter()-start)*1000
        assert np.isfinite(z).all()
        return dict(total_ms=ms,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    for i in chosen[:10]:
        measure(rows[idx[i]['row_idx']])
    measurements = [dict(source_index=idx[i]['row_idx'], **measure(rows[idx[i]['row_idx']])) for i in chosen]
    values = np.asarray([r['total_ms'] for r in measurements])
    write_json(out/'latency.json',dict(metadata=meta,n=len(values),batch_size=1,max_length=200,
        mean_ms=float(values.mean()),median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),
        serial_sources_per_second=float(1000/values.mean()),
        peak_allocated_mib=max(r['peak_allocated_mib'] for r in measurements),
        includes='CPU window preparation, H2D, two band encodings, mean pooling, D2H, concatenation',
        excludes='Arrow loading, model startup, warmup, file writing',measurements=measurements))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--size',choices=['s','l'],required=True)
    ap.add_argument('--batch-size',type=int,default=128)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--latency-only',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    out=OUT/f'astroco_{args.size}_released'
    if args.limit:
        out=out/'smoke'
    out.mkdir(parents=True,exist_ok=True)
    model,meta=build(args.size)
    write_json(out/'model_audit.json',meta)
    if args.latency_only:
        latency(model,meta,out,512)
    else:
        extract(model,meta,args,out)


if __name__=='__main__':
    main()
