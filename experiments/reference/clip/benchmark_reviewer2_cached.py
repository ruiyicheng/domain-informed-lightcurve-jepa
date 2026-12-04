"""Measure two-band cached-view inference, excluding disk reads, on StarEmbed test."""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from benchmark_reviewer2_compute import build, describe, ROOT
from extract_starembed_embeddings import (
    PrecomputedStarEmbedPairDataset, precomputed_starembed_pair_collate, extract_repr,
)


@torch.inference_mode()
def measure(model, sample):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    batch = precomputed_starembed_pair_collate([sample])
    prepared_ms = (time.perf_counter() - start) * 1000
    reps = []
    h2d_ms = encoder_ms = 0.
    for band in ['g', 'r']:
        t = time.perf_counter()
        x = {k: v.to('cuda') for k, v in batch[band]['X'].items()}
        torch.cuda.synchronize()
        h2d_ms += (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        out = model({'X': x})
        reps.append(extract_repr(out, 'embeddings', ['raw', 'periodogram', 'phase_folded'], 'concat'))
        torch.cuda.synchronize()
        encoder_ms += (time.perf_counter() - t) * 1000
        del x, out
    embedding = torch.cat(reps, dim=1).cpu().numpy()
    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - start) * 1000
    assert embedding.shape == (1, 768) and np.isfinite(embedding).all()
    return dict(cpu_prepare_ms=prepared_ms, h2d_ms=h2d_ms, encoder_ms=encoder_ms,
                total_ms=total_ms, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/'summary.json').exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, _, meta = build('exp21')
    model.eval()
    dataset = PrecomputedStarEmbedPairDataset(ROOT.parent/'starembed_preprocessed', 'test')
    indices = np.random.default_rng(42).permutation(len(dataset))
    if args.limit:
        indices = indices[:args.limit]
    for i in indices[:10]:
        measure(model, dataset[int(i)])
    records = []
    for i, idx in enumerate(indices):
        sample = dataset[int(idx)]  # Disk read is outside the timed region.
        records.append(dict(source_index=int(sample['meta']['row_idx']),
                            source_id=str(sample['meta']['sourceid']), **measure(model, sample)))
        if (i+1) % 512 == 0:
            print(f'cached: {i+1}/{len(indices)}', flush=True)
    meta.update(model='exp21_cached', batch_size=1, source_count=len(records), length=1000,
                precision='FP32', bands=['g','r'], GPU=torch.cuda.get_device_name(),
                gpu_index=os.environ.get('CUDA_VISIBLE_DEVICES'),
                protocol='Cached raw, GLS and phase-folded views in host RAM; CPU collation, H2D, six encoder passes, concatenation and D2H included',
                excluded='Disk reads, model startup, GLS/view construction, warmup, output-file writing',
                memory='Peak PyTorch allocated bytes, including model; excludes CUDA context/reserved allocator memory')
    describe(records, meta, args.out)


if __name__ == '__main__':
    main()
