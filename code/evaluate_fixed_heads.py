"""Run the supplementary fixed-head protocol on frozen features (no HPO)."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 100, 200, 300, 400]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--accelerator', choices=['cpu', 'gpu', 'auto'], default='auto')
    p.add_argument('--skip-mlp', action='store_true', help='Only run logistic, k-NN, and RF')
    a = p.parse_args()
    a.features_dir = a.features_dir.resolve(); a.out_dir = a.out_dir.resolve()
    if a.out_dir.exists(): raise FileExistsError('Choose a fresh output directory')
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report
    sys.path.insert(0, str(ROOT/'external_code/my_star_embed'))
    from label_utils import labels_from_npz, build_label_remap, remap_y
    xs, labels = [], []
    for split in ['train', 'validation', 'test']:
        with np.load(a.features_dir/f'starembed_embeddings_{split}.npz', allow_pickle=True) as f:
            x, y = f['x'], labels_from_npz(f)
            if not np.isfinite(x).all() or len(x) != len(y): raise ValueError(f'Invalid {split} features')
            xs.append(x); labels.append(y)
    mapping, names = build_label_remap(np.concatenate(labels[:2]))
    ys = [remap_y(y, mapping) for y in labels]
    xf, yf = np.concatenate(xs[:2]), np.concatenate(ys[:2])
    scaler = StandardScaler().fit(xf)
    scaled, test = scaler.transform(xf), scaler.transform(xs[2])
    a.out_dir.mkdir(parents=True)
    summary = []
    def fit(model, x, xt, seed, method, filename):
        model.fit(x, yf)
        report = classification_report(ys[2], model.predict(xt), labels=list(range(len(names))),
            target_names=names, output_dict=True, zero_division=0)
        path = a.out_dir/f'seed{seed}'/filename; path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(report).T.to_csv(path)
        summary.append(dict(method=method, seed=seed, macro_f1=report['macro avg']['f1-score']))
    fit(LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42, n_jobs=4),
        scaled, test, 42, 'Logistic', 'logistic_metrics_report.csv')
    fit(KNeighborsClassifier(n_neighbors=5, n_jobs=4), scaled, test, 42, 'k-NN', 'knn_metrics_report.csv')
    for seed in SEEDS:
        fit(RandomForestClassifier(random_state=seed, n_jobs=8, n_estimators=100,
            min_samples_split=10, max_depth=None), xf, xs[2], seed, 'Random Forest', 'rf_metrics_report.csv')
        if not a.skip_mlp:
            dest = a.out_dir/f'seed{seed}/mlp'
            subprocess.run([sys.executable, str(ROOT/'external_code/my_star_embed/mlp.py'),
                '--emb_dir', str(a.features_dir), '--scenario', 'concat', '--out_dir', str(dest),
                '--seed', str(seed), '--batch_sizes', '64', '--lrs', '0.0001', '--dropouts', '0.1',
                '--accelerator', a.accelerator, '--devices', '1', '--num_workers', '0'], cwd=ROOT, check=True)
            logdir = next(l.split('=', 1)[1] for l in (dest/'best_run.txt').read_text().splitlines()
                          if l.startswith('log_dir='))
            report = pd.read_csv(Path(logdir)/'metrics_report.csv', index_col=0)
            summary.append(dict(method='MLP', seed=seed, macro_f1=report.loc['macro avg', 'f1-score']))
    pd.DataFrame(summary).to_csv(a.out_dir/'classification_per_seed.csv', index=False)
    (a.out_dir/'protocol.json').write_text(json.dumps(dict(seeds=SEEDS, skip_mlp=a.skip_mlp,
        features=str(a.features_dir), mlp_checkpoint_selection='validation loss',
        logistic_rf_knn_fit='train plus validation', head_hyperparameters='fixed; see source'), indent=2)+'\n')

if __name__ == '__main__':
    main()
