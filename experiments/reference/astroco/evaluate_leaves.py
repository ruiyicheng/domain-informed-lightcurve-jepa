"""Extract and time a LEAVES-trained AstroCo-S checkpoint on StarEmbed."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
import numpy as np
import torch
import yaml
from benchmark_starembed import HERE,ROOT,OUT,FEATURES,Astroco,encode,load_arrow_rows,make_index,extract_band_arrays
from run_reviewer2_experiments import write_json,digest,stamp


def window(row,band,length):
    t,m,e=extract_band_arrays(row,band)
    idx=np.argsort(t,kind='stable')
    # 200 repeats the released-checkpoint protocol; 1000 matches EXP21's prefix.
    idx=idx[-length:] if length==200 else idx[:length]
    t=t[idx].astype(np.float64);m=m[idx].astype(np.float64)
    assert len(idx)>0
    return np.stack([(t-t.mean()).astype(np.float32),(m-m.mean()).astype(np.float32),e[idx]],axis=1)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--length',type=int,choices=[200,1000],required=True)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--splits',nargs='+',default=['train','validation','test'],choices=['train','validation','test'])
    args=ap.parse_args();torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.mha.set_fastpath_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
    out=OUT/f'astroco_s_leaves_len{args.length}'
    if args.limit:out=out/'smoke'
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    cfg=yaml.safe_load((HERE/'upstream/astro_model_arch/hyparams_astroco_s.yaml').read_text())
    model=Astroco(**cfg)
    model.load_state_dict(checkpoint['encoder'],strict=True)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point())
    model=model.cuda().eval()
    meta=dict(checkpoint=str(args.checkpoint),checkpoint_sha256=digest(args.checkpoint),
        pretraining='From scratch on the EXP21 overlap-excluded LEAVES training split',step=checkpoint['step'],
        parameters=sum(p.numel() for p in model.parameters()),length=args.length,
        window='last 200 sorted observations' if args.length==200 else 'first 1000 sorted observations',
        normalization='zero-mean time and magnitude; original errors; no padding',
        representation='learned layer mixture, mean pooling, g/r concatenation',
        strict_checkpoint_loading=True,script_sha256=digest(Path(__file__)),splits={})
    del checkpoint
    for split in args.splits:
        dst=out/'features'/f'starembed_embeddings_{split}.npz'
        rows=load_arrow_rows(ROOT.parent/'data_complete/data_complete'/split,'data-*.arrow',strict=True)
        indices=make_index(split,rows)
        if args.limit:indices=indices[:args.limit]
        if not dst.exists():
            reps=[]
            for band in ['g','r']:
                arrays=[window(rows[i['row_idx']],band,args.length) for i in indices]
                groups=defaultdict(list)
                for i,a in enumerate(arrays):groups[len(a)].append(i)
                z=np.empty((len(indices),model.d_model),np.float32)
                for members in groups.values():
                    for start in range(0,len(members),args.batch_size):
                        chosen=members[start:start+args.batch_size]
                        z[chosen]=encode(model,[arrays[i] for i in chosen])
                reps.append(z)
                print(f'length={args.length} {split} {band}: {len(indices)} complete',flush=True)
            x=np.concatenate(reps,axis=1);assert np.isfinite(x).all()
            with np.load(FEATURES/f'starembed_embeddings_{split}.npz',allow_pickle=True) as ref:
                n=len(indices)
                assert np.array_equal(np.asarray([i['class_str'] for i in indices]),ref['y_str'][:n].astype(str))
                dst.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(dst,x=x,x_avg=(reps[0]+reps[1])*.5,y=ref['y'][:n],y_str=ref['y_str'][:n])
        with np.load(dst,allow_pickle=True) as f:
            assert f['x'].shape==(len(indices),552) and np.isfinite(f['x']).all()
        meta['splits'][split]=dict(records=len(indices),finite=True,source_and_labels_match_exp21=True)
        write_json(out/'features/manifest.json',meta)
        if split=='test' and not (out/'latency.json').exists():
            torch.cuda.empty_cache()
            chosen=np.random.default_rng(42).permutation(len(indices))[:512]
            def measure(row):
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
                z=[encode(model,[window(row,b,args.length)]) for b in ['g','r']]
                np.concatenate(z,axis=1);torch.cuda.synchronize()
                return dict(ms=(time.perf_counter()-t)*1000,allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            for i in chosen[:10]:measure(rows[indices[i]['row_idx']])
            measured=[measure(rows[indices[i]['row_idx']]) for i in chosen]
            ms=np.asarray([r['ms'] for r in measured])
            write_json(out/'latency.json',dict(n=len(ms),mean_ms=float(ms.mean()),p95_ms=float(np.percentile(ms,95)),
                serial_sources_per_s=float(1000/ms.mean()),peak_allocated_mib=max(r['allocated_mib'] for r in measured),
                length=args.length,parameters=meta['parameters'],precision='FP32',batch=1,bands=2,
                GPU=torch.cuda.get_device_name(),excludes='Disk I/O, startup, warmup',measurements=measured))
    write_json(out/'extract_complete.json',dict(finished_utc=stamp(),**meta))


if __name__=='__main__':main()
