"""Select EXP21 frozen view blocks without retraining the backbone."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np

VARIANTS = {'raw_only': [0], 'gls_only': [1], 'pf_only': [2],
            'without_raw': [1, 2], 'without_gls_encoder': [0, 2],
            'without_pf': [0, 1], 'view_mean': [0, 1, 2]}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    a = p.parse_args()
    manifest = json.loads((a.features_dir/'manifest.json').read_text())
    if (manifest['views_order'] != ['raw', 'periodogram', 'phase_folded']
            or manifest['repr_mode'] != 'concat' or manifest['out_infos'] != ['embeddings']):
        raise ValueError('Expected EXP21 concatenated embedding manifest')
    if a.out_dir.exists():
        raise FileExistsError('Choose a new output directory')
    a.out_dir.mkdir(parents=True)
    for split in ['train', 'validation', 'test']:
        with np.load(a.features_dir/f'starembed_embeddings_{split}.npz', allow_pickle=True) as f:
            x = f['x']
            if x.ndim != 2 or x.shape[1] != 768 or not np.isfinite(x).all():
                raise ValueError(f'Invalid EXP21 features in {split}')
            z = x.reshape(len(x), 2, 3, 128)[:, :, VARIANTS[a.variant], :]
            z = z.mean(2) if a.variant == 'view_mean' else z.reshape(len(x), 2, -1)
            np.savez_compressed(a.out_dir/f'starembed_embeddings_{split}.npz',
                                x=z.reshape(len(x), -1), x_avg=z.mean(1), y=f['y'], y_str=f['y_str'])
        lp = a.features_dir/f'label_map_{split}.json'
        if lp.exists(): shutil.copy2(lp, a.out_dir/lp.name)
    (a.out_dir/'selection.json').write_text(json.dumps(dict(variant=a.variant,
        source=str(a.features_dir.resolve()), input_layout='g.raw,g.GLS,g.phase,r.raw,r.GLS,r.phase'), indent=2)+'\n')

if __name__ == '__main__':
    main()
