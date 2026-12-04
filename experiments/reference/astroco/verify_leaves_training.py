"""Check padding equivalence, corruption masks, and a full-size optimizer step."""
import argparse
from pathlib import Path
import time
import torch
import yaml
from leaves_model import PaddingAwareAstroco,AstroCoReconstruction,sample_masks,Astroco
from train_leaves import RawLeaves,collate,HERE,ROOT
from run_reviewer2_experiments import write_json


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',type=int,default=128);args=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(1234);torch.backends.mha.set_fastpath_enabled(False)
    cfg=yaml.safe_load((HERE/'upstream/astro_model_arch/hyparams_astroco_s.yaml').read_text())
    original=Astroco(**cfg).cuda().eval();padded=PaddingAwareAstroco(**cfg).cuda().eval()
    state=torch.load(HERE/'upstream/astroco_s.ckpt',map_location='cpu',weights_only=True)['state_dict']
    state={k[6:]:v for k,v in state.items() if k.startswith('model.')}
    original.load_state_dict(state,strict=True);padded.load_state_dict(state,strict=True)
    torch.manual_seed(1);x=torch.randn(2,80,3,device='cuda')
    valid=torch.arange(80,device='cuda')[None,:]<torch.tensor([51,80],device='cuda')[:,None]
    def batch(x,mask=None):
        lc={'time_0':x[...,0:1],'brightness_0':x[...,1:2],'brightness_err_0':x[...,2:3]}
        if mask is not None:lc['valid']=mask
        return {'LC':lc}
    with torch.no_grad():
        z=padded(batch(x,valid))[0]['LC']['z_emb_4']
        errors=[]
        for i,n in enumerate([51,80]):
            ref=original(batch(x[i:i+1,:n]))[0]['LC']['z_emb_4']
            error=float((ref[0]-z[i,:n]).abs().max());errors.append(error)
            torch.testing.assert_close(ref[0],z[i,:n],atol=2e-5,rtol=1e-4)
    valid=torch.arange(100,device='cuda')[None,:]<torch.tensor([100,70,20],device='cuda')[:,None]
    probed,masked,randomized=sample_masks(valid)
    assert probed.sum(1).tolist()==[50,35,10]
    assert masked.sum(1).tolist()==[30,21,6]
    assert randomized.sum(1).tolist()==[10,7,2]
    assert not bool(((probed|masked|randomized)&~valid).any())
    assert not bool((masked&randomized).any())
    del original,padded,z,state;torch.cuda.empty_cache()
    paths=Path('/home/rui/data/timeseries/aligned_leaves/manifest_no_starembed_duplicates.txt').read_text().splitlines()
    data=RawLeaves(paths,1000)
    raw=collate([data[i] for i in range(args.batch)]).cuda()
    torch.manual_seed(1234);model=AstroCoReconstruction(cfg).cuda().train()
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-4,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.)
    metrics=[]
    for i in range(3):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):loss,stats=model(raw)
        assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(norm)
        assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
        scaler.step(opt);scaler.update();torch.cuda.synchronize()
        metrics.append(dict(step=i,loss=float(loss),grad_norm=float(norm),seconds=time.monotonic()-start,
                            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
        print(metrics[-1],flush=True)
    out=ROOT/'results/reviewer2/astroco_s_leaves'
    write_json(out/f'training_validation_batch{args.batch}.json',dict(padding_equivalence_max_errors=errors,
        exact_mask_counts=True,no_padding_targets=True,all_trainable_parameters_have_gradients=True,
        batch=args.batch,length=raw.shape[1],optimizer_steps=metrics))


if __name__=='__main__':main()
