"""Check crop semantics, GLS independence, saved feature layout and per-view SIGReg."""
import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'
import sys
from pathlib import Path
import numpy as np
import torch
import yaml
from run_reviewer2_experiments import ROOT, OUT, BASE, FEATURES, write_json

sys.path.insert(0, str(OUT/'code'))
from reviewer2_raw_crop import RawCropModel, crop_observations, raw_collate
from train_ddp_numeric import build_model
from extract_starembed_embeddings import PrecomputedStarEmbedPairDataset, precomputed_starembed_pair_collate, extract_repr
from losses import SIGReg, LeJEPALoss

torch.set_num_threads(1)
torch.manual_seed(1234)
cfg = yaml.safe_load((OUT/'raw_crop80/config.yaml').read_text())
toy = torch.zeros(3, 10, 4)
for i, n in enumerate([10,5,0]):
    toy[i,:n,0] = torch.arange(n).flip(0)
    toy[i,:n,1] = torch.arange(n).flip(0)+10
    toy[i,:n,2] = .05
    toy[i,:n,3] = 1
c = crop_observations(toy, False)
assert c[...,3].sum(1).tolist() == [8,4,0]
assert c[0,:8,0].tolist() == list(range(1,9))
assert c[1,:4,0].tolist() == list(range(4))
assert torch.equal(c, crop_observations(toy, False))
for _ in range(20):
    c = crop_observations(toy, True)
    assert c[...,3].sum(1).tolist() == [8,4,0]
    assert torch.all(c[0,1:8,0]-c[0,:7,0] == 1)
    assert torch.equal(c[0,:8,1]-c[0,:8,0], torch.full((8,),10.))

ds = PrecomputedStarEmbedPairDataset(ROOT.parent/'starembed_preprocessed','test',limit=2)
batch = precomputed_starembed_pair_collate([ds[0],ds[1]])
device = torch.device('cuda')
torch.manual_seed(1234)
base_init = build_model(yaml.safe_load((BASE/'config_used.yaml').read_text()))
torch.manual_seed(1234)
crop = RawCropModel(cfg)
for name in ['raw_value_embed','raw_encoder']:
    for k,t in getattr(crop,name).state_dict().items():
        assert torch.equal(t, getattr(base_init,name).state_dict()[k])
del base_init
crop.to(device).eval()
lc = batch['g']['X']['lc'].to(device)
with torch.inference_mode():
    a = crop({'X':{'lc':lc}})
    b = crop({'X':{'lc':lc,'periodogram':torch.full((2,4,2),float('nan'),device=device),
                          'best_period':torch.full((2,),float('nan'),device=device)}})
for key in ['raw','raw_crop']:
    assert a['embeddings'][key].shape == (2,128)
    assert torch.isfinite(a['embeddings'][key]).all()
    assert torch.equal(a['embeddings'][key],b['embeddings'][key])
parameters = sum(p.numel() for p in crop.parameters())
crop.train()
out = crop({'X':{'lc':lc}})
loss = LeJEPALoss().to(device)(torch.stack(list(out['embeddings'].values())))['lejepa_total']
loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in crop.parameters())
del out, crop, a, b, loss
torch.cuda.empty_cache()

base = build_model(yaml.safe_load((BASE/'config_used.yaml').read_text())).to(device).eval()
ckpt = torch.load(BASE/'ckpt_final.pt',map_location='cpu',weights_only=False)
base.load_state_dict(ckpt['model'],strict=True); del ckpt
with torch.inference_mode():
    bands = [extract_repr(base(batch[band]),'embeddings',['raw','periodogram','phase_folded'],'concat') for band in ['g','r']]
    actual = torch.cat(bands,1).cpu().numpy()
with np.load(FEATURES/'starembed_embeddings_test.npz',allow_pickle=True) as f:
    expected = f['x'][:2]
error = float(np.max(np.abs(actual-expected)))
assert np.allclose(actual,expected,atol=5e-5,rtol=5e-5),error
del base

z=torch.randn(3,32,128)
sig=SIGReg()
joint=sig(z)
separate=torch.stack([sig(z[i:i+1]) for i in range(3)]).mean()
assert torch.allclose(joint,separate,atol=1e-6)
write_json(OUT/'validation.json',dict(crop_semantics=True,gls_independence=True,
    finite_forward_backward=True,raw_initialization_matches_exp21=True,
    parameters=parameters,saved_feature_layout_verified=True,max_feature_absolute_error=error,
    sigreg_viewwise_average_verified=True))
print((OUT/'validation.json').read_text())
