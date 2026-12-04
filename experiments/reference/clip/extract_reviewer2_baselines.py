"""Regenerate strictly loaded, finite baseline features on exact EXP21 records.

Preserves the original 200-point zscore/index-time inference inputs. Fixes are
strict checkpoint loading and disabling the NaN-producing fused MHA fastpath.
Original checkpoints and feature files are never overwritten.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from benchmark_reviewer2_compute import build, baseline_cpu, load_arrow_rows, get_sourceid
from run_reviewer2_experiments import ROOT, OUT, FEATURES, write_json, digest
from extract_starembed_embeddings import PrecomputedStarEmbedPairDataset


def make_index(split, rows):
    path=OUT/'record_indices'/f'{split}.json'
    if path.exists():
        indices=json.loads(path.read_text())
    else:
        ds=PrecomputedStarEmbedPairDataset(ROOT.parent/'starembed_preprocessed',split)
        def read(p):
            m=torch.load(p,map_location='cpu',weights_only=True)['meta']
            return dict(row_idx=int(m['row_idx']),sourceid=str(m['sourceid']),class_str=str(m['class_str']))
        with ThreadPoolExecutor(max_workers=8) as pool: indices=list(pool.map(read,ds.paths))
        write_json(path,indices)
    for item in indices:
        assert str(get_sourceid(rows[item['row_idx']]))==item['sourceid']
        assert str(rows[item['row_idx']]['class_str'])==item['class_str']
    return indices


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.mha.set_fastpath_enabled(False)
    model,cfg,meta=build(args.model);model.eval()
    out=OUT/f'{args.model}_corrected/features';out.mkdir(parents=True,exist_ok=True)
    meta.update(length=200,strict_checkpoint_loading=True,mha_fastpath=False,
                script_sha256=digest(Path(__file__)),splits={})
    for split in ['train','validation','test']:
        dst=out/f'starembed_embeddings_{split}.npz'
        if dst.exists():
            with np.load(dst,allow_pickle=True) as f:
                assert np.isfinite(f['x']).all()
            continue
        print(f'Loading {args.model} {split}',flush=True)
        rows=load_arrow_rows(ROOT.parent/'data_complete/data_complete'/split,'data-*.arrow',strict=True)
        index=make_index(split,rows)
        xs=[]
        for offset in range(0,len(index),args.batch_size):
            items=index[offset:offset+args.batch_size]; reps=[]
            for band in ['g','r']:
                inputs=[baseline_cpu(rows[item['row_idx']],band,200,args.model) for item in items]
                ts,mag,err,pad=[torch.cat([x[j] for x in inputs],dim=0).cuda() for j in range(4)]
                if args.model=='falco': z=model.encode_pooled(ts,mag,err,pad,pooling='mean')
                else:
                    h=model.encode_without_mask(ts,mag,pad);valid=(~pad)[...,None]
                    z=h.masked_fill(~valid,0).sum(1)/valid.sum(1).clamp_min(1)
                assert torch.isfinite(z).all()
                reps.append(z.cpu().numpy())
            xs.append(np.concatenate(reps[::-1],axis=1))
            if offset%2048==0: print(f'{split}: {offset}/{len(index)}',flush=True)
        x=np.concatenate(xs)
        with np.load(FEATURES/f'starembed_embeddings_{split}.npz',allow_pickle=True) as ref:
            assert len(x)==len(ref['y'])
            assert np.array_equal(np.asarray([i['class_str'] for i in index],dtype=str),ref['y_str'].astype(str))
            np.savez_compressed(dst,x=x,x_avg=.5*(x[:,:256]+x[:,256:]),y=ref['y'],y_str=ref['y_str'])
        meta['splits'][split]=dict(shape=list(x.shape),finite=True,labels_match_exp21=True)
        write_json(out/'manifest.json',meta)
        del rows,x,xs
    write_json(out.parent/'extract_complete.json',meta)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',choices=['astromer2','falco'],required=True)
    ap.add_argument('--batch-size',type=int,default=64)
    run(ap.parse_args())
