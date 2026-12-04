# Reproducibility guide

Run commands from the repository root. Install `requirements.txt` in a suitable PyTorch environment. Full-scale experiments require external LEAVES and StarEmbed data; checkpoints and embedding matrices are not bundled. Original paths inside `results/` are provenance, not portable configuration defaults.

## Smoke test

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=code python code/train_ddp_numeric.py \
  --config configs/exp21_smoke_sample.yaml
```

This runs two CPU training steps using `data_examples/`, testing loading, the three encoders, per-view SIGReg, backward/optimizer steps, and checkpoint writing. Output goes to `runs/smoke_exp21_sample`. It is not a paper-scale benchmark.

## Main pretraining and lambda sensitivity

Edit the selected config's `data.precomputed.out_dir`, `data.precomputed.manifest`, and `training.output_dir` for your data. The main run uses the overlap-excluded LEAVES manifest, seed 1234, eight GPUs, batch 128 per GPU, and 10,000 optimizer steps. Keep the original train/held-out split.

```bash
torchrun --standalone --nproc_per_node=8 code/train_ddp_numeric.py \
  --config configs/exp21_lejepa_mean_pooling_no_group.yaml
```

The main coefficient is 0.02. Repeat from random initialization with `configs/exp21_lambda_0p01.yaml` and `configs/exp21_lambda_0p04.yaml` for the sensitivity study. These configs preserve the original architecture and training budget while changing the coefficient and output location. The study is not a validation-driven coefficient search.

Use `code/build_leaves_no_starembed_manifest.py --help` for leakage-control inputs. Full raw preprocessing is dataset-dependent; `code/prepare_starembed_precomputed_numeric.py --help` documents the Arrow-to-view conversion. Small precomputed examples illustrate the expected tensor schema.

## Frozen extraction

```bash
PYTHONPATH=code python code/extract_starembed_embeddings.py \
  --config configs/exp21_lejepa_mean_pooling_no_group.yaml \
  --ckpt /path/to/ckpt_final.pt \
  --data_root /path/to/starembed_preprocessed \
  --out_dir runs/exp21_features --out_info embeddings --repr_mode concat \
  --batch_size 256 --num_workers 8 --num_gpus 1 --save_y_str
```

Keep the same source records and labels in train/validation/test for every comparison. The full two-band representation has 768 dimensions: g.raw, g.GLS, g.phase, r.raw, r.GLS, r.phase, with 128 dimensions per block.

## Fixed-head supplementary evaluation

```bash
python code/evaluate_fixed_heads.py --features-dir runs/exp21_features \
  --out-dir runs/exp21_fixed_heads --accelerator gpu
```

This packaging entry point retains the original supplemental classifier choices: balanced logistic regression (5,000 iterations), k-NN with k=5, and random forest with 100 trees/minimum split 10. Logistic/k-NN use seed 42; RF/MLP use seeds 42,100,200,300,400. MLP uses batch 64, lr 0.0001, dropout 0.1, and validation-loss checkpoint selection. Logistic/RF/k-NN fit train plus validation. MLP seeds run sequentially, so this command does not require five GPUs. Use `--accelerator cpu` when needed; `--skip-mlp` explicitly runs only the three other heads. These adapters do not generate new published scores as part of release preparation.

The broader historical benchmark wrapper remains available:

```bash
PYTHONPATH=code python code/run_starembed_benchmarks.py \
  --features_dir runs/exp21_features --out_dir runs/exp21_benchmarks \
  --benchmarks clustering,logistic_knn,rf,bootstrap_linear,mlp,ood \
  --seed 42 --seeds 42
```

That wrapper can perform hyperparameter searches; use the fixed-head entry point for the supplementary fixed-hyperparameter protocol. Few-shot protocol and repetition counts are in `results/lambda_sensitivity/protocol.json`; the exact original orchestration is retained under `experiments/reference/clip/`.

## Frozen-view probes

```bash
python code/select_frozen_views.py --features-dir runs/exp21_features \
  --out-dir runs/raw_only_features --variant raw_only
python code/evaluate_fixed_heads.py --features-dir runs/raw_only_features \
  --out-dir runs/raw_only_fixed_heads --accelerator gpu
```

Available selections: `raw_only`, `gls_only`, `pf_only`, `without_raw`, `without_gls_encoder`, `without_pf`, and `view_mean`. All use the same pretrained backbone. Keeping phase features still retains GLS-derived information. The selector checks the original feature manifest, preserves labels, and never overwrites an existing destination.

## Fully GLS-free raw and crop model

Edit `configs/exp28_raw_crop80.yaml` for local data and output paths, then run:

```bash
torchrun --standalone --nproc_per_node=8 code/reviewer2_raw_crop.py train \
  --config configs/exp28_raw_crop80.yaml
PYTHONPATH=code python code/reviewer2_raw_crop.py extract \
  --config configs/exp28_raw_crop80.yaml --ckpt /path/to/crop/ckpt_final.pt \
  --data_root /path/to/starembed_preprocessed \
  --out_dir runs/crop_features --out_info embeddings --repr_mode concat \
  --batch_size 256 --num_workers 8 --num_gpus 1 --save_y_str
python code/evaluate_fixed_heads.py --features-dir runs/crop_features \
  --out-dir runs/crop_fixed_heads --accelerator gpu
```

The second encoder receives a contiguous crop of 80% of valid observations, random in pretraining and central in evaluation. Both branches use original time; neither uses a periodogram or phase folding. The stored precomputed examples may contain extra views, but the crop collator/model consume only raw tensors.

## Timing

```bash
PYTHONPATH=code python code/benchmark_starembed_latency.py \
  --config configs/exp21_lejepa_mean_pooling_no_group.yaml \
  --ckpt /path/to/ckpt_final.pt --raw-root /path/to/starembed_arrow \
  --reference-root /path/to/starembed_preprocessed \
  --out-dir runs/fresh_gls_latency --length 1000
```

This requires a working NVIDIA GPU/runtime and raw StarEmbed Arrow data. Use a fresh output directory. To reproduce the published population, use the same reference split and inspect the saved source-index audit. Full-test results are already included; see `docs/INFERENCE_BENCHMARK.md`. Cached/baseline timing and AstroCo runners are preserved as original workspace reference scripts, not falsely advertised as self-contained commands; see `experiments/reference/README.md` for their dependencies.

## AstroCo

See `docs/ASTROCO_RELEASED.md` and `docs/ASTROCO_LEAVES.md` for the complete protocols, numerical results, masking implementation, input-window differences, and training-recovery details. `experiments/reference/astroco/download_manifest.json` pins upstream source/checkpoint provenance. Obtain upstream files from their original distribution; model weights and the upstream implementation are not bundled. The local reconstruction adapters are supplied as reference source. Full evaluation also needs raw Arrow data and the local preprocessed source ordering. One backbone seed was run; head-seed SD does not measure backbone uncertainty.

## Validate archived results

```bash
python code/verify_release.py
```

This verifies SHA-256 file integrity, recomputes classification summary means/SDs from the four per-seed suites, checks paired class-wise gains, and checks final inference counts/throughput. It needs only Python's standard library. See `docs/RESULTS_STATUS.md` for the historical Astromer-2/FALCO classification caveat.
