"""Verify corrected baseline outputs against the repaired original extractors."""
import os
os.environ['MKL_THREADING_LAYER']='GNU'
import json
import numpy as np
import torch
from run_reviewer2_experiments import ROOT,OUT,FEATURES,write_json
from benchmark_reviewer2_compute import module,build,baseline_cpu,load_arrow_rows

torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
rows=load_arrow_rows(ROOT.parent/'data_complete/data_complete/test','data-*.arrow',strict=True)
index=json.loads((OUT/'record_indices/test.json').read_text())
result={}
for name in ['astromer2','falco']:
    p=ROOT.parent/('astromer-2' if name=='astromer2' else 'falco')
    m=module('original_extractor_'+name,p/('extract_starembed.py' if name=='astromer2' else 'extract_starembed_falco.py'))
    model,cfg,meta=build(name);model.eval()
    with np.load(OUT/f'{name}_corrected/features/starembed_embeddings_test.npz',allow_pickle=True) as f:
        features=f['x'];labels=f['y']
    with np.load(FEATURES/'starembed_embeddings_test.npz',allow_pickle=True) as f:
        assert np.array_equal(labels,f['y'])
    errors=[]
    with torch.inference_mode():
        for row_in_features in [0,1,100,1000,3000,5683,7000]:
            row=rows[index[row_in_features]['row_idx']];reps=[]
            for band in ['r','g']:
                arr=row['bands_data'][band]['target']
                if name=='astromer2':
                    mag,n=m._pad_left_to_len(m._normalize_series(np.asarray(arr,np.float32),'zscore'),200)
                    times,pad=m._build_times_and_padding_mask(n,200,torch.device('cuda'))
                    h=model.encode_without_mask(times[None],torch.from_numpy(mag)[None].cuda(),pad[None])
                    z=m.pool_hidden(h,pad[None])
                else:
                    mag,pad=m.StarembedArrowDataset._standardize_and_pad(arr,200)
                    z=model.encode_pooled(torch.arange(200,device='cuda').float()[None],
                        torch.from_numpy(mag)[None].cuda(),torch.ones(1,200,device='cuda'),
                        torch.from_numpy(pad)[None].cuda(),pooling='mean')
                reps.append(z)
            actual=torch.cat(reps,1).cpu().numpy()[0]
            expected=features[row_in_features]
            assert np.isfinite(actual).all()
            errors.append(float(np.max(np.abs(actual-expected))))
            assert np.allclose(actual,expected,atol=5e-4,rtol=5e-4),errors[-1]
    result[name]=dict(finite_records=int(np.isfinite(features).all(1).sum()),records=len(features),
                      checked_records=len(errors),max_error_against_original_extractor=max(errors),strict_state_loading=True)
    del model;torch.cuda.empty_cache()
write_json(OUT/'baseline_validation.json',result)
print(json.dumps(result,indent=2))
