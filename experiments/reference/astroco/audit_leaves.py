"""Audit every manifest record before training; preserve the original split."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
import torch


def check(path):
    try:
        x=torch.load(path,map_location='cpu',weights_only=True)['X']['lc']
        if x.ndim!=2 or x.shape[1]!=4:
            return dict(path=path,reason='invalid_shape',shape=list(x.shape))
        positive=x[:,3]>0
        valid=positive&torch.isfinite(x[:,:3]).all(1)
        n=int(valid.sum())
        if n==0:
            return dict(path=path,reason='no_valid_finite_observations',mask_count=int(positive.sum()))
        return n
    except Exception as exc:
        return dict(path=path,reason='read_error',error=repr(exc))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=32)
    ap.add_argument('--manifest',type=Path,default=Path('/home/rui/data/timeseries/aligned_leaves/manifest_no_starembed_duplicates.txt'))
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    torch.set_num_threads(1);args.out.mkdir(parents=True,exist_ok=True)
    paths=[p.strip() for p in args.manifest.read_text().splitlines() if p.strip()]
    errors=[];hist={};start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('fork')) as pool:
        for i,result in enumerate(pool.map(check,paths,chunksize=128),1):
            if isinstance(result,dict):errors.append(result)
            else:hist[result]=hist.get(result,0)+1
            if i%10000==0:
                progress=dict(checked=i,total=len(paths),invalid=len(errors),elapsed_s=time.monotonic()-start)
                tmp=args.out/'progress.tmp';tmp.write_text(json.dumps(progress,indent=2)+'\n');tmp.replace(args.out/'progress.json')
                print(json.dumps(progress),flush=True)
    (args.out/'excluded_records.json').write_text(json.dumps(errors,indent=2)+'\n')
    (args.out/'excluded_paths.txt').write_text(''.join(e['path']+'\n' for e in errors))
    summary=dict(total=len(paths),valid=sum(hist.values()),invalid=len(errors),valid_length_histogram=hist,
        manifest=str(args.manifest),manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        elapsed_s=time.monotonic()-start,complete=True,
        policy='Split the original manifest exactly as EXP21, then remove audited invalid records within each split.')
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='valid_length_histogram'}),flush=True)


if __name__=='__main__':main()
