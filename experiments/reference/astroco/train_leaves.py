"""From-scratch AstroCo-S pretraining on the EXP21 LEAVES split."""
import argparse
from contextlib import nullcontext
from itertools import islice
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset,DataLoader,DistributedSampler
import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'clip_experiments'
sys.path.insert(0,str(ROOT))
from train_ddp_numeric import split_paths
from run_reviewer2_experiments import digest,write_json,stamp
from leaves_model import AstroCoReconstruction


class RawLeaves(Dataset):
    def __init__(self,paths,length):self.paths=paths;self.length=length
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        d=torch.load(self.paths[i],map_location='cpu',weights_only=True)['X']['lc']
        good=(d[:,3]>0)&torch.isfinite(d[:,:3]).all(1)
        x=d[good,:3]
        if len(x)==0:raise ValueError(f'No finite observations: {self.paths[i]}')
        x=x[x[:,0].argsort(stable=True)][:self.length].clone()
        x[:,:2]=(x[:,:2].double()-x[:,:2].double().mean(0)).float()
        x[:,2]=x[:,2].abs()
        return x


class ResumeDistributedSampler(DistributedSampler):
    """Resume at a batch boundary without reading already-consumed files."""
    start_index=0
    def __iter__(self):return islice(super().__iter__(),self.start_index,None)
    def __len__(self):return max(0,super().__len__()-self.start_index)


def recover_amp_overflow(scaler,opt):
    """Use GradScaler's normal skipped-step/backoff behavior after unscale."""
    before=scaler.get_scale()
    scaler.step(opt)  # unscale_ has already recorded inf/nan; no weight update.
    scaler.update()
    after=scaler.get_scale()
    if not after<before:
        raise FloatingPointError('Nonfinite norm was not detected as AMP overflow')
    opt.zero_grad(set_to_none=True)
    return before,after


def collate(items):
    n=max(len(x) for x in items)
    batch=torch.zeros(len(items),n,4)
    for i,x in enumerate(items):
        batch[i,:len(x),:3]=x;batch[i,:len(x),3]=1
    return batch


def save(path,model,opt,scaler,cfg,step,epoch,position,rank,world,elapsed_s,amp_overflows=0):
    rng=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
    states=[None]*world if rank==0 else None
    dist.gather_object(rng,states,dst=0)
    if rank==0:
        state=dict(model={k:v.detach().cpu() for k,v in model.module.state_dict().items()},
                   encoder={k:v.detach().cpu() for k,v in model.module.encoder.state_dict().items()},
                   optimizer=opt.state_dict(),scaler=scaler.state_dict(),config=cfg,
                   step=step,epoch=epoch,position=position,rng=states,world_size=world,elapsed_s=elapsed_s,
                   amp_overflows=amp_overflows)
        tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)
        write_json(path.parent/'latest_checkpoint.json',dict(path=str(path),step=step,updated_utc=stamp()))
        checkpoints=sorted(path.parent.glob('ckpt_step*.pt'))
        recent=set(checkpoints[-int(cfg.get('keep_recent_checkpoints',3)):])
        for previous in checkpoints:
            previous_step=int(previous.stem.removeprefix('ckpt_step'))
            if previous not in recent and previous_step%int(cfg.get('keep_checkpoint_every',1000)):
                previous.unlink()
    dist.barrier()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--resume',type=Path)
    args=ap.parse_args();cfg=yaml.safe_load(args.config.read_text())
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(local);dist.init_process_group('nccl')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    seed=cfg['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    out=Path(cfg['output_dir'])
    if rank==0:
        out.mkdir(parents=True,exist_ok=True)
        if (out/'config_used.yaml').exists() and not args.resume:
            raise FileExistsError(f'Refusing to overwrite {out}')
        if (out/'config_used.yaml').exists():
            assert yaml.safe_load((out/'config_used.yaml').read_text())==cfg
        else:(out/'config_used.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    dist.barrier()
    paths=[p.strip() for p in Path(cfg['manifest']).read_text().splitlines() if p.strip()]
    train,val=split_paths(paths,.1,seed)
    original_train,original_val=len(train),len(val)
    excluded=set()
    if cfg.get('excluded_paths'):
        excluded={p.strip() for p in Path(cfg['excluded_paths']).read_text().splitlines() if p.strip()}
        assert excluded.issubset(set(paths))
        train=[p for p in train if p not in excluded]
        val=[p for p in val if p not in excluded]
    if cfg.get('limit_train'):train=train[:cfg['limit_train']]
    if rank==0:
        write_json(out/'data_audit.json',dict(manifest_sha256=digest(cfg['manifest']),
            total=len(paths),training=len(train),held_out=len(val),seed=seed,
            training_paths_sha256=hashlib.sha256('\n'.join(train).encode()).hexdigest(),
            held_out_paths_sha256=hashlib.sha256('\n'.join(val).encode()).hexdigest(),
            original_training=original_train,original_held_out=original_val,
            excluded_total=len(excluded),excluded_paths_sha256=digest(cfg['excluded_paths']) if excluded else None,
            no_label_inputs=True,only_input_key='X.lc',overlap_exclusion='Same manifest as EXP21'))
    data=RawLeaves(train,cfg['length'])
    sampler=ResumeDistributedSampler(data,num_replicas=world,rank=rank,shuffle=True,seed=seed,drop_last=True)
    loader=DataLoader(data,batch_size=cfg['micro_batch'],sampler=sampler,drop_last=True,
        num_workers=cfg['workers'],persistent_workers=cfg['workers']>0,pin_memory=True,collate_fn=collate)
    architecture=yaml.safe_load(Path(cfg['architecture']).read_text())
    network=AstroCoReconstruction(architecture).cuda()
    model=DDP(network,device_ids=[local],broadcast_buffers=True)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.)
    steps=cfg['steps'];accum=cfg['accumulation'];step=epoch=position=0
    assert cfg['micro_batch']*accum*world==cfg['global_batch']
    if rank==0 and not args.resume:
        write_json(out/'initialization.json',dict(from_scratch=True,pretrained_weights_loaded=False,
            seed=seed,encoder_parameters=sum(p.numel() for p in network.encoder.parameters()),
            total_parameters=sum(p.numel() for p in network.parameters()),
            initial_encoder_sha256=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in network.encoder.state_dict().values())).hexdigest(),
            started_utc=stamp(),gpus=world,device=torch.cuda.get_device_name()))
    if args.resume:
        old=torch.load(args.resume,map_location='cpu',weights_only=False)
        assert old['config']==cfg and old['world_size']==world
        network.load_state_dict(old['model'],strict=True);opt.load_state_dict(old['optimizer']);scaler.load_state_dict(old['scaler'])
        for state in opt.state.values():
            for k,v in state.items():
                if torch.is_tensor(v):state[k]=v.cuda()
        step=old['step'];epoch=old['epoch'];position=old['position']
    sampler.set_epoch(epoch);sampler.start_index=position*cfg['micro_batch'];iterator=iter(loader)
    torch.manual_seed(seed+rank+1);torch.cuda.manual_seed(seed+rank+1)
    if args.resume:
        torch.set_rng_state(old['rng'][rank]['cpu']);torch.cuda.set_rng_state(old['rng'][rank]['cuda'])
    elapsed_before=float(old.get('elapsed_s',0.)) if args.resume else 0.
    amp_overflows=int(old.get('amp_overflows',0)) if args.resume else 0
    consecutive_overflows=0
    model.train();started=time.monotonic();last=started
    while step<steps:
        opt.zero_grad(set_to_none=True)
        loss_sum=torch.zeros((),device='cuda');target_sum=torch.zeros_like(loss_sum)
        torch.cuda.reset_peak_memory_stats()
        for micro in range(accum):
            try:raw=next(iterator);position+=1
            except StopIteration:
                epoch+=1;position=0;sampler.set_epoch(epoch);sampler.start_index=0;iterator=iter(loader)
                raw=next(iterator);position+=1
            raw=raw.cuda(non_blocking=True)
            context=model.no_sync() if micro<accum-1 else nullcontext()
            with context:
                with torch.autocast('cuda',dtype=torch.float16):loss,stats=model(raw)
                if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at step {step}, rank {rank}')
                scaler.scale(loss/accum).backward()
            loss_sum+=loss.detach()/accum;target_sum+=stats['target_rms']/accum
        scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        bad=torch.tensor(int(not torch.isfinite(norm)),device='cuda')
        dist.all_reduce(bad,op=dist.ReduceOp.MAX)
        if bool(bad):
            # DDP has reduced gradients, so all ranks must observe the overflow.
            local_bad=torch.tensor(int(not torch.isfinite(norm)),device='cuda')
            dist.all_reduce(local_bad,op=dist.ReduceOp.MIN)
            if not bool(local_bad):raise FloatingPointError('Inconsistent gradient finiteness across ranks')
            before,after=recover_amp_overflow(scaler,opt)
            amp_overflows+=1;consecutive_overflows+=1
            if rank==0:
                event=dict(completed_steps=step,scale_before=before,scale_after=after,
                           amp_overflows=amp_overflows,optimizer_step_skipped=True,updated_utc=stamp())
                with (out/'amp_overflows.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                print(json.dumps(event),flush=True)
            if consecutive_overflows>=8:raise FloatingPointError('Persistent nonfinite gradients after eight AMP backoffs')
            continue
        consecutive_overflows=0
        scaler.step(opt);scaler.update();step+=1
        if step==1 or step%cfg['log_every']==0 or step==steps:
            dist.all_reduce(loss_sum);dist.all_reduce(target_sum)
            peak=torch.tensor(torch.cuda.max_memory_allocated()/2**20,device='cuda');dist.all_reduce(peak,op=dist.ReduceOp.MAX)
            torch.cuda.synchronize();now=time.monotonic()
            if rank==0:
                record=dict(step=step,loss=float(loss_sum/world),target_rms=float(target_sum/world),
                    grad_norm=float(norm),scale=scaler.get_scale(),amp_overflows=amp_overflows,peak_allocated_mib=float(peak),
                    elapsed_s=elapsed_before+now-started,interval_s=now-last,epoch=epoch,updated_utc=stamp())
                with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                print(json.dumps(record),flush=True)
            last=now
        if step%cfg['save_every']==0 or step==steps:
            save(out/f'ckpt_step{step:06d}.pt',model,opt,scaler,cfg,step,epoch,position,rank,world,elapsed_before+time.monotonic()-started,amp_overflows)
    if rank==0:
        final=out/f'ckpt_step{steps:06d}.pt'
        write_json(out/'complete.json',dict(step=steps,checkpoint=str(final),checkpoint_sha256=digest(final),
                                         finished_utc=stamp(),elapsed_s=elapsed_before+time.monotonic()-started,
                                         amp_overflows=amp_overflows))
    dist.barrier();dist.destroy_process_group()


if __name__=='__main__':main()
