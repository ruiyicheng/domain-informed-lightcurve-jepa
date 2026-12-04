"""GLS-free full-raw + contiguous 80%-observation crop control.

Two independent encoders, initialized from the raw/phase encoder initializations
of EXP21. Both operate on observation time, with EANE and masked mean pooling.
No period, periodogram, or phase-folded tensor is read by the model or collator.
"""
from __future__ import annotations
import sys
import torch
from torch import nn
import train_ddp_numeric as trainer
import load_aligned_LEAVES as leaves
import extract_starembed_embeddings as extract

_original_build = trainer.build_model
_original_leaves_dataset = leaves.PrecomputedLEAVESDataset
_original_pair_dataset = extract.PrecomputedStarEmbedPairDataset


def crop_observations(lc, random_crop, fraction=.8):
    """Sort valid observations by time, retain floor(fraction*n), pad to S.

    Random contiguous window during training; central window during evaluation.
    Original time, magnitude and uncertainty values are preserved.
    """
    valid = lc[..., 3] > 0
    n = valid.sum(1)
    keep = torch.floor(n * fraction).long().clamp_min(1)
    keep = torch.minimum(keep, n)
    sort_time = lc[..., 0].masked_fill(~valid, float('inf'))
    order = torch.argsort(sort_time, dim=1, stable=True)
    ordered = lc.gather(1, order[..., None].expand(-1, -1, 4))
    max_start = n - keep
    if random_crop:
        start = torch.floor(torch.rand(n.shape, device=lc.device) * (max_start + 1)).long()
    else:
        start = max_start // 2
    pos = torch.arange(lc.shape[1], device=lc.device)[None, :]
    gather = (start[:, None] + pos).clamp_max(lc.shape[1] - 1)
    crop = ordered.gather(1, gather[..., None].expand(-1, -1, 4))
    return crop.masked_fill((pos >= keep[:, None])[..., None], 0)


class RawCropModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg['model']['numeric']['phase_folded']['use_normalized_phase']:
            raise ValueError('Crop encoder must use original observation time')
        base = _original_build(cfg)
        self.raw_value_embed = base.raw_value_embed
        self.raw_encoder = base.raw_encoder
        self.crop_value_embed = base.phase_value_embed
        self.crop_encoder = base.phase_encoder
        self.fraction = float(cfg['raw_crop']['retained_fraction'])
        assert self.fraction == .8

    def forward(self, batch):
        x = batch.get('X', batch)
        # DataParallel replica weights are tensors, not entries in parameters().
        lc = x['lc'].to(self.raw_value_embed.embedding.weight.device, non_blocking=True)
        crop = crop_observations(lc, self.training, self.fraction)
        z = {}
        for key, view, embed, encoder in [
            ('raw', lc, self.raw_value_embed, self.raw_encoder),
            ('raw_crop', crop, self.crop_value_embed, self.crop_encoder),
        ]:
            h = embed(view[..., 1], sigma=view[..., 2])
            z[key] = encoder(h, view[..., 0], mask=view[..., 3])
        return {'embeddings': z, 'projections': z}


class RawOnlyLeavesDataset(_original_leaves_dataset):
    @staticmethod
    def _validate_sample(sample):
        assert sample['X']['lc'].ndim == 2 and sample['X']['lc'].shape[-1] == 4
        assert all(k in sample['Y'] for k in ('seven_label', 'ten_label'))

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        return {'X': {'lc': sample['X']['lc']}, 'Y': sample['Y'],
                'meta': {'saved_path': self.paths[idx]}}


def raw_collate(batch):
    return {'X': {'lc': torch.stack([s['X']['lc'] for s in batch])},
            'Y': {k: torch.tensor([s['Y'][k] for s in batch], dtype=torch.long)
                  for k in ('seven_label', 'ten_label')}, 'meta': [s['meta'] for s in batch]}


class RawOnlyPairDataset(_original_pair_dataset):
    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        for band in ('g', 'r'):
            sample[band] = {'lc': sample[band]['lc']}
        return sample


def pair_collate(batch):
    out = {band: {'X': {'lc': torch.stack([s[band]['lc'] for s in batch]).float()}}
           for band in ('g', 'r')}
    out.update(Y={'star_class': torch.tensor([s['y'] for s in batch]),
                  'star_class_str': [s['y_str'] for s in batch]},
               meta=[s['meta'] for s in batch], paths=[s['path'] for s in batch])
    return out


def install():
    trainer.build_model = RawCropModel
    leaves.PrecomputedLEAVESDataset = RawOnlyLeavesDataset
    leaves.precomputed_collate = raw_collate
    extract.build_model_from_config = RawCropModel
    extract.PrecomputedStarEmbedPairDataset = RawOnlyPairDataset
    extract.precomputed_starembed_pair_collate = pair_collate


if __name__ == '__main__':
    mode = sys.argv.pop(1)
    install()
    if mode == 'train':
        trainer.main()
    elif mode == 'extract':
        extract.main()
    else:
        raise ValueError(mode)
