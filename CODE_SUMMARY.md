# Code Summary

This supplement contains the code for the paper "Domain-Informed Multi-View Self-Supervision for Astronomical Light-Curve Representation Learning with JEPA".

## Main Components

- `code/model_numeric_only.py`: multi-view numeric Transformer model for raw light curves, Lomb-Scargle periodograms, and phase-folded light curves. It implements continuous RoPE, error-aware numeric embeddings, view encoders, optional group fusion, pooling, and projection heads.
- `code/losses.py`: LeJEPA, SIGReg, CLIP-style alignment, and the combined pretraining loss used by the experiments.
- `code/train_ddp_numeric.py`: distributed/single-process pretraining entry point, model/loss construction, optimizer setup, metric logging, checkpointing, and optional supervised probes.
- `code/load_aligned_LEAVES.py`: loader for precomputed LEAVES `.pt` samples with raw, periodogram, and phase-folded tensors.
- `code/extract_starembed_embeddings.py`: exports frozen representations for StarEmbed-style downstream evaluation.
- `code/run_starembed_benchmarks.py`: wrapper around the included `external_code/my_star_embed/` benchmark scripts.
- `code/build_leaves_no_starembed_manifest.py`: creates the no-overlap LEAVES manifest by removing sources cross-matched to StarEmbed.
- `code/inject_starembed_test_anomalies.py`, `code/train_sudden_jump_binary_linear_probe.py`, and `code/score_exp8_sudden_jump_delta.py`: synthetic anomaly generation and evaluation utilities.
- `code/injection_recovery_single_freq.py`, `code/train_sin_injection_recovery_single_freq.py`, and plotting scripts: sinusoid injection/recovery experiments.
- `code/benchmark_pyrregular.py`, `code/pretrain_pyrregular.py`, and `code/pyrregular_utils.py`: adaptation and evaluation code for PYRREGULAR irregular time-series datasets.
- `configs/`: full experiment YAML files, including EXP21, the main no-overlap mean-pooling model.
- `experiments/reference/`: original supplementary orchestration snapshots, with workspace-dependency notes.

## Included Results

- `results/exp21/`: compact configuration, training metrics, downstream StarEmbed reports, few-shot reports, and representative figures for the main model.
- `results/synthetic_recovery/`: CSV summaries for sinusoid and sigma recovery experiments.
- `results/legacy_classification_uncertainty/`: compact tables and scripts summarizing multi-seed classification uncertainty. The large raw run directories are excluded.

## Data Format

The pretraining loader expects `.pt` files with:

- `X.lc`: tensor `[N, 4]` for time, magnitude/value, error, and valid mask.
- `X.periodogram`: tensor `[K, 2]` for period/frequency coordinate and log power.
- `X.phase_folded_lc`: tensor `[N, 4]` with the same column convention as `X.lc`.
- `Y.seven_label` and `Y.ten_label`: integer labels used for monitoring/probing.
- `meta`: optional fields such as `best_period`.

Tiny examples are included under `data_examples/`. They are for code inspection and smoke testing, not for reproducing paper-scale metrics.

Additional entry points: `code/reviewer2_raw_crop.py` trains/extracts the GLS-free control; `code/select_frozen_views.py` selects frozen branches; `code/benchmark_starembed_latency.py` measures fresh preprocessing/inference; `code/verify_release.py` checks the distributed result summaries. New results are indexed in `docs/SUPPLEMENTARY_RESULTS.md`.
