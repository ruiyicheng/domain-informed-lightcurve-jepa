# Domain-Informed Light-Curve JEPA

**Accepted at AAAI 2027.** Read the paper on [arXiv:2606.28446](https://arxiv.org/abs/2606.28446).

Code, small data examples, and experimental results for **Domain-Informed Multi-View Self-Supervision for Astronomical Light-Curve Representation Learning with JEPA**.

**Yicheng Rui and Fabo Feng**, Shanghai Jiao Tong University. Corresponding author: [Yicheng Rui](mailto:ruiyicheng@sjtu.edu.cn).

The model encodes raw light curves, generalized Lomb–Scargle (GLS) periodograms, and phase-folded light curves with continuous RoPE and uncertainty-aware numeric embeddings. LeJEPA aligns the views and applies SIGReg separately to each view's minibatch distribution. There is no teacher–student self-distillation pair. Frozen view embeddings are concatenated for downstream tasks.

## Start here

```bash
git clone https://github.com/ruiyicheng/domain-informed-lightcurve-jepa.git
cd domain-informed-lightcurve-jepa
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
CUDA_VISIBLE_DEVICES="" PYTHONPATH=code python code/train_ddp_numeric.py \
  --config configs/exp21_smoke_sample.yaml
```

The smoke configuration runs two small training steps using the included examples; it does not reproduce the paper-scale results. See [REPRODUCIBILITY_GUIDE.md](REPRODUCIBILITY_GUIDE.md) for pretraining, embedding extraction, fixed-head evaluation, and the additional ablations.

## Additional results

[Supplementary results](docs/SUPPLEMENTARY_RESULTS.md) contains the numerical tables and interpretation. CSVs, per-seed scores, protocols, and latency measurements are included in `results/`.

| Experiment | Main result on StarEmbed seven-class test classification |
| --- | --- |
| Full model | MLP macro-F1 73.99 ± 1.01%; random forest 77.39 ± 0.14% |
| SIGReg weight sensitivity | MLP macro-F1 73.87 / 73.99 / 73.73% at λ = 0.01 / 0.02 / 0.04 |
| Fully GLS-free raw + 80% crop | MLP macro-F1 64.69 ± 2.55% |
| Frozen individual views | Raw / GLS / phase MLP macro-F1 67.12 / 63.23 / 65.19% |
| AstroCo-S pretrained locally on LEAVES | MLP macro-F1 61.38 ± 0.86% with up to 1,000 observations |

Uncertainty is sample SD across five downstream classifier seeds, not pretraining seeds. AstroCo uses a documented local reconstruction implementation; its comparison does not equalize architecture or FLOPs. See [AstroCo details](docs/ASTROCO_LEAVES.md).

On a V100, batch-one two-band inference takes 26.80 ms with all views cached (85.39 MiB peak allocated GPU memory), or 457.17 ms with fresh GLS and view construction (218.83 MiB). These are full-test means over 7,956 records and exclude disk I/O/startup. [Timing details and baselines](docs/INFERENCE_BENCHMARK.md).

## Repository layout

- `code/`: model, loss, training, extraction, preprocessing, evaluation, and analysis scripts.
- `configs/`: main model, ablations, lambda variants, raw-crop control, and smoke configuration.
- `external_code/my_star_embed/`: benchmark scripts used by the packaged wrapper.
- `data_examples/`: small precomputed examples for smoke tests.
- `results/exp21/` and `results/synthetic_recovery/`: original compact main-model and synthetic results.
- `results/lambda_sensitivity/`: full-data and few-shot sensitivity results.
- `results/reviewer2/`: frozen-view probes, crop control, class-wise gains, compute results, and AstroCo results.
- `results/inference_latency_exp21_v100/`: per-record fresh-GLS latency measurements and distributions.
- `experiments/reference/`: original supplementary experiment orchestration, preserved as provenance; see its README before using it.

Large datasets, checkpoints, and embedding matrices are not included. Full reproduction requires the LEAVES/StarEmbed data and either training the model or obtaining the corresponding checkpoint. No checkpoint download is implied by this release.

## Result provenance

Read [RESULTS_STATUS.md](docs/RESULTS_STATUS.md) before reusing historical baseline scores. The original Astromer-2/FALCO classification artifacts have known extraction issues; they are separated under `results/legacy_classification_uncertainty/`. Corrected finite embeddings and strict checkpoint-loading audits support the new compute measurements, but do not retrospectively validate old classification tables.

Check the included numeric summaries and file hashes without a GPU:

```bash
python code/verify_release.py
```

## Citation

Please cite the paper when using this code or its results:

```bibtex
@misc{rui2026domaininformed,
  title         = {Domain-Informed Multi-View Self-Supervision for Astronomical Light-Curve Representation Learning with JEPA},
  author        = {Rui, Yicheng and Feng, Fabo},
  year          = {2026},
  eprint        = {2606.28446},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.IM},
  doi           = {10.48550/arXiv.2606.28446},
  url           = {https://arxiv.org/abs/2606.28446},
  note          = {Accepted at AAAI 2027}
}
```

This citation uses the accepted manuscript's revised title and author list. The currently available arXiv v1 displays the earlier title and author list. The year 2026 refers to the arXiv submission; the acceptance is for AAAI 2027.

See [CITATION.cff](CITATION.cff) for the preferred paper citation and software authorship, and [LICENSE](LICENSE) for the project license.
