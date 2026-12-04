# Supplementary experimental results

All classification scores are StarEmbed seven-class test macro-F1 percentages on 7,956 records. MLP and random forest report mean ± sample SD over classifier seeds 42, 100, 200, 300, 400; logistic regression and k-NN use one run. Backbones are frozen, and g/r representations are concatenated. Training/validation/test contain 27,999/3,967/7,956 records. MLP selects by validation loss; logistic/RF/k-NN fit train plus validation following the existing protocol. There is one pretraining seed per configuration.

The tables below are copied from the verified supplementary data catalogue. Source CSVs retain full precision; do not reconstruct uncertainty from rounded means. See [result caveats](RESULTS_STATUS.md), [reproduction instructions](../REPRODUCIBILITY_GUIDE.md), and [artifact checksums](../RELEASE_FILES.sha256).


## SIGReg weight sensitivity

Lambda 0.02 was fixed without validation tuning. The 0.01 and 0.04 runs use the same seed, data split, 10,000 updates, and global batch 1,024. Head hyperparameters remain fixed. The few-shot table's uncertainties describe repeated labeled-subset sampling, with the listed repetitions. The loss-scale table averages logged steps 9,000–9,990. MLP/RF changes relative to 0.02 are at most 0.26/0.43 percentage points; logistic/k-NN and few-shot results vary more. This supports local, head-dependent stability, not a globally optimal coefficient. Source: [`results/lambda_sensitivity`](../results/lambda_sensitivity).

| Classifier | λ = 0.01 | λ = 0.02 | λ = 0.04 |
| --- | --- | --- | --- |
| Logistic | 73.68 | 74.44 | 72.93 |
| MLP | 73.87 ± 0.99 | 73.99 ± 1.01 | 73.73 ± 0.83 |
| Random Forest | 77.23 ± 0.24 | 77.39 ± 0.14 | 76.96 ± 0.30 |
| k-NN | 76.19 | 77.60 | 78.57 |

| Labels per class | Repetitions | λ = 0.01 | λ = 0.02 | λ = 0.04 |
| --- | --- | --- | --- | --- |
| 1 | 2000 | 40.07 ± 6.94 | 42.56 ± 7.21 | 42.77 ± 7.56 |
| 5 | 400 | 52.98 ± 4.16 | 54.56 ± 4.07 | 56.90 ± 4.68 |
| 20 | 100 | 59.33 ± 2.66 | 60.04 ± 2.63 | 60.99 ± 2.69 |
| 100 | 20 | 62.87 ± 1.28 | 63.58 ± 1.20 | 61.55 ± 1.47 |

| λ | Invariance | SIGReg | (1−λ) invariance | λ SIGReg |
| --- | --- | --- | --- | --- |
| 0.01 | 0.0701 | 3.6406 | 0.0694 | 0.0364 |
| 0.02 | 0.1256 | 2.8947 | 0.1231 | 0.0579 |
| 0.04 | 0.1989 | 2.1468 | 0.1909 | 0.0859 |

## Fully GLS-free control

Two independent encoders process full raw observations and a contiguous 80% valid-observation crop. Crop location is random in training and central in evaluation; timestamps and errors are retained. No GLS/period/phase information enters the model. Pretraining uses the same split, seed 1234, 10,000 steps, and global batch 1,024. This changes both view construction and branch count relative to the full model. Source: [`raw-crop configuration`](../results/reviewer2/raw_crop80/config.yaml), [`protocol`](../results/reviewer2/protocol.json), and [`classification summary`](../results/reviewer2/classification_summary.csv).

| Classifier | GLS-free raw + 80% crop | Full three-view model | Full minus control (pp) |
| --- | --- | --- | --- |
| Logistic | 65.32 | 74.44 | 9.12 |
| MLP | 64.69 ± 2.55 | 73.99 ± 1.01 | 9.30 |
| Random Forest | 69.45 ± 0.28 | 77.39 ± 0.14 | 7.94 |
| k-NN | 70.08 | 77.60 | 7.52 |

## Complementarity of frozen views

Every row uses the same pretrained full backbone; only downstream input features change. Averaging is within each band. Each single-view representation scores below concatenation, but some two-view combinations slightly exceed it. Thus the results support non-identical, useful views without showing that all three are always necessary. Similarity statistics are descriptive; CKA is not an independence test. Source: [`classification summary`](../results/reviewer2/classification_summary.csv) and [`view similarity`](../results/reviewer2/view_similarity.csv).

| Frozen representation | Dimensions | Logistic | MLP | Random Forest | k-NN |
| --- | --- | --- | --- | --- | --- |
| Raw + GLS + phase | 768 | 74.44 | 73.99 ± 1.01 | 77.39 ± 0.14 | 77.60 |
| Raw only | 256 | 67.38 | 67.12 ± 0.87 | 71.81 ± 0.31 | 71.13 |
| GLS only | 256 | 63.37 | 63.23 ± 0.92 | 65.61 ± 0.30 | 64.19 |
| Phase only | 256 | 65.12 | 65.19 ± 1.52 | 69.58 ± 0.34 | 69.61 |
| GLS + phase | 512 | 74.03 | 74.27 ± 1.04 | 78.01 ± 0.50 | 77.63 |
| Raw + phase | 512 | 67.71 | 66.97 ± 1.52 | 71.53 ± 0.22 | 71.03 |
| Raw + GLS | 512 | 74.25 | 72.98 ± 1.63 | 77.83 ± 0.18 | 77.66 |
| Mean of views | 256 | 72.08 | 72.69 ± 0.96 | 76.24 ± 0.47 | 75.43 |

| Band | View pair | Mean cosine | Median cosine | Cosine SD | Linear CKA |
| --- | --- | --- | --- | --- | --- |
| g | raw / GLS | 0.725 | 0.844 | 0.288 | 0.732 |
| g | raw / PF | 0.844 | 0.871 | 0.134 | 0.869 |
| g | GLS / PF | 0.564 | 0.624 | 0.308 | 0.612 |
| r | raw / GLS | 0.696 | 0.811 | 0.304 | 0.673 |
| r | raw / PF | 0.847 | 0.873 | 0.132 | 0.862 |
| r | GLS / PF | 0.545 | 0.597 | 0.315 | 0.555 |

## Class-wise GLS effects

Compare the full model with the original retrained ablation without the GLS encoder; phase folding still uses GLS. This is not frozen branch omission or the crop baseline. The original model-specific head settings are retained. First table: gains in percentage points, with SD of seed-matched differences. Second table: full / ablation mean F1 percentages; gain SD must not be assigned to either individual score. Large RS CVn gains are consistent with useful periodic information, but causal explanations have not been isolated. LPV/RRd have small test supports. Source: [`classwise gains`](../results/reviewer2/classwise_gls_gains.csv), [`per-seed differences`](../results/reviewer2/classwise_gls_gains_per_seed.csv), and [`protocol`](../results/reviewer2/classwise_gls_gains_protocol.json).

| Class | Test support | Logistic | MLP | Random Forest | k-NN |
| --- | --- | --- | --- | --- | --- |
| EW | 5387 | +5.96 | +4.71 ± 1.30 | +1.09 ± 0.11 | +1.27 |
| EA | 817 | +1.26 | +1.87 ± 1.09 | +2.53 ± 0.40 | +4.17 |
| RRab | 397 | +2.29 | +5.41 ± 0.76 | +1.78 ± 0.66 | +3.43 |
| RRc | 926 | +4.73 | +4.88 ± 4.88 | -0.21 ± 0.28 | +1.08 |
| RRd | 83 | +11.18 | +10.25 ± 3.67 | +0.66 ± 1.00 | +6.28 |
| RS_CVn | 276 | +27.02 | +26.20 ± 2.78 | +44.56 ± 2.42 | +39.41 |
| LPV | 70 | +21.52 | +8.74 ± 11.44 | +8.48 ± 1.38 | +6.46 |
| macro avg | 7956 | +10.57 | +8.87 ± 0.70 | +8.41 ± 0.52 | +8.87 |

| Class | Logistic | MLP | Random Forest | k-NN |
| --- | --- | --- | --- | --- |
| EW | 91.79 / 85.83 | 90.88 / 86.17 | 94.31 / 93.22 | 94.11 / 92.84 |
| EA | 84.98 / 83.71 | 83.51 / 81.64 | 86.43 / 83.90 | 85.87 / 81.70 |
| RRab | 84.53 / 82.24 | 87.71 / 82.30 | 87.25 / 85.47 | 86.35 / 82.93 |
| RRc | 78.42 / 73.69 | 79.59 / 74.71 | 83.80 / 84.02 | 84.87 / 83.79 |
| RRd | 38.03 / 26.86 | 43.04 / 32.79 | 39.58 / 38.92 | 46.62 / 40.34 |
| RS_CVn | 59.04 / 32.02 | 58.73 / 32.53 | 61.10 / 16.54 | 57.99 / 18.58 |
| LPV | 84.29 / 62.77 | 74.48 / 65.74 | 89.25 / 80.78 | 87.41 / 80.95 |
| macro avg | 74.44 / 63.87 | 73.99 / 65.12 | 77.39 / 68.98 | 77.60 / 68.73 |

## Arithmetic complexity

For B single-band curves, V=3 views, L=4 blocks, d=256 hidden width, and S=1,000 tokens, the leading forward estimate is BVL(24Sd²+4S²d), counting multiply-add as two FLOPs. Forward/backward is approximately three times forward. GLS uses N=1,000 observation slots and M=1,000,000 trial periods: approximately 18BNM ordinary FLOPs plus BNM sine and BNM cosine evaluations. Reductions such as CC and SS scale with N. These estimates exclude embedding, normalization, nonlinearities, loss, optimizer, communication, and view construction beyond GLS. Two-band encoder inference doubles the single-band cost; the global batch 1,024 forward/backward estimate is 95.73 TFLOPs. Transcendental evaluations do not have a universal ordinary-FLOP equivalent.

| Operation | One single-band light curve | Batch of 128 single-band light curves |
| --- | --- | --- |
| Three-view encoder forward | 31.16 GFLOPs | 3.99 TFLOPs |
| Encoder forward plus backward | 93.49 GFLOPs | 11.97 TFLOPs |
| Direct GLS | 18.00 GFLOPs + 2 × 10^9 trigonometric evaluations | 2.30 TFLOPs + 2.56 × 10^11 trigonometric evaluations |

## Inference latency and memory

Full-test timing uses one V100 per request, FP32, batch one, both bands, with loading/startup excluded. The first four rows control length at 1,000; last two baseline rows use their configured length of 200. Throughput is reciprocal mean serial latency, not maximum batched throughput. Cached means all views already exist in host RAM. Peak memory is PyTorch allocation, excluding context/reserve/host RAM. The fresh pipeline's encoder stage (27.83 ms) is distinct from independently timed cached inference (26.80 ms). GLS/view construction accounts for 93.74% of total mean latency; total SD is 5.23 ms. Stage quantiles must not be added. [Detailed timing protocol](INFERENCE_BENCHMARK.md), [`final comparison`](../results/reviewer2/inference_table/table.csv), [`fresh-GLS measurements`](../results/inference_latency_exp21_v100/latencies.csv).

![Fresh-preprocessing latency distribution](../results/inference_latency_exp21_v100/latency_distribution.png)

| Model and input | Parameters | Length | Mean latency (ms) | p95 (ms) | Serial sources/s | Peak allocated MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Ours (3 views, cached views) | 11,140,992 | 1000 | 26.80 | 34.92 | 37.31 | 85.39 |
| Ours (3 views, fresh GLS) | 11,140,992 | 1000 | 457.17 | 466.61 | 2.19 | 218.83 |
| Astromer-2 | 3,160,065 | 1000 | 5.49 | 5.73 | 182.02 | 32.89 |
| FALCO | 3,160,833 | 1000 | 6.58 | 6.90 | 151.98 | 48.83 |
| Astromer-2 (configured length) | 3,160,065 | 200 | 5.55 | 5.84 | 180.14 | 23.14 |
| FALCO (configured length) | 3,160,833 | 200 | 7.37 | 8.37 | 135.64 | 23.51 |

| Stage | Mean (ms) | Median (ms) | p95 (ms) | p99 (ms) |
| --- | --- | --- | --- | --- |
| GLS and view construction | 428.55 | 428.80 | 433.04 | 435.41 |
| Three-view encoding of both bands | 27.83 | 26.47 | 36.30 | 44.66 |
| Complete measured request | 457.17 | 456.63 | 466.61 | 475.12 |

## Training and deployment

Full pretraining took approximately 5.5 hours on eight V100s (44 GPU-hours), excluding view construction. The table is a separate core-step benchmark: one V100, FP16 AMP with FP32 parameters/optimizer, B=128 single-band resident examples, length 1,000, five warmups and 30 timed updates. It includes forward/objective/backward/clipping/AdamW and excludes loading, preprocessing, H2D, probes, and DDP. SIGReg uses batch 128 here, not the published global 1,024. Source: [`compute summary`](../results/reviewer2/compute_summary.csv); its older inference rows are superseded by the final full-test table.

Reuse compatible views, process bands sequentially, and reduce inference batch or GLS chunk size (currently 8,192) to control memory. Mixed-precision inference, checkpointing, and coarse-to-fine period search require validation. Ordinary accumulation does not reproduce a larger SIGReg statistical batch. Consumer-GPU latency has not been measured.

| Model | Batch per GPU | Mean step (ms) | p95 step (ms) | Single-band items/s | Peak allocated MiB |
| --- | --- | --- | --- | --- | --- |
| Ours | 128 | 1672.25 | 1673.57 | 76.54 | 18967.99 |
| Astromer-2 | 128 | 323.98 | 328.63 | 395.09 | 6206.70 |
| FALCO | 128 | 297.48 | 298.31 | 430.29 | 10789.81 |

## AstroCo comparisons

Released AstroCo-S/L use MACHO R-band pretraining, while the additional AstroCo-S model is initialized randomly and trained on LEAVES with the documented local masked-reconstruction implementation. Input normalization, masking, padding, checkpoint choice, and upstream provenance are detailed in [released checkpoint evaluation](ASTROCO_RELEASED.md) and [LEAVES training](ASTROCO_LEAVES.md).

At evaluation, 200-point inputs retain the last sorted observations; 1,000-point inputs retain the first. This changes both maximum length and window policy. One pretraining seed was used. Equal steps/batch do not imply equal FLOPs. The active LEAVES training time excludes downtime/discarded work. AstroCo latency uses 512 seeded test records, unlike the full-test comparison above. Our higher frozen-probe scores under these protocols do not isolate architectural superiority. Source: [`released classification`](../results/reviewer2/astroco_classification_summary.csv) and [`LEAVES classification`](../results/reviewer2/astroco_s_leaves/classification_summary.csv).

| Classifier | Released AstroCo-S, 200 | Released AstroCo-L, 200 | LEAVES AstroCo-S, 200 | LEAVES AstroCo-S, 1,000 | Ours, 1,000 |
| --- | --- | --- | --- | --- | --- |
| Logistic | 63.22 | 62.83 | 62.02 | 64.01 | 74.44 |
| MLP | 62.97 ± 0.28 | 59.97 ± 1.35 | 59.96 ± 0.63 | 61.38 ± 0.86 | 73.99 ± 1.01 |
| Random Forest | 58.29 ± 0.28 | 55.56 ± 0.18 | 54.09 ± 0.30 | 56.15 ± 0.28 | 77.39 ± 0.14 |
| k-NN | 53.58 | 51.35 | 49.21 | 50.90 | 77.60 |

| Setting | Value |
| --- | --- |
| Initialization | Random, seed 1234; no pretrained checkpoint initialization |
| Architecture | Released AstroCo-S encoder, 5,931,110 parameters |
| Data | Same overlap-excluded LEAVES manifest and original 90/10 split as the main model |
| Audited data counts | 951,106 training and 105,678 held-out records; one invalid record excluded |
| Training budget | 10,000 successful optimizer updates |
| Hardware | Eight V100 GPUs |
| Batch | 64 per GPU × 2 accumulation steps × 8 GPUs = 1,024 effective |
| Maximum sequence length | 1,000 observations |
| Optimizer | AdamW, learning rate 0.0002, weight decay 0.01, clipping norm 1 |
| Precision | FP16 AMP |
| Checkpoint selection | Fixed final step budget, not validation/test performance |
| Retained active training time | 2.997 hours, excluding downtime and discarded work |
| Backbone replication | One pretraining seed |

| Model | Maximum points per band | Encoder parameters | Mean latency (ms) | Serial sources/s | Peak allocated MiB |
| --- | --- | --- | --- | --- | --- |
| Released AstroCo-S | 200 | 5,931,110 | 10.84 | 92.25 | 37.08 |
| Released AstroCo-L | 200 | 15,187,344 | 28.00 | 35.71 | 73.54 |
| LEAVES AstroCo-S | 200 | 5,931,110 | 12.87 | 77.70 | 37.08 |
| LEAVES AstroCo-S | 1,000 | 5,931,110 | 12.86 | 77.74 | 59.22 |

## Scope and numerical specification

EANE uses R_i = min(2047, ceil(767.625 e_i)) for 2,048 bins on [−4,4], corresponding approximately to ±3σ. Out-of-range bins are excluded and retained weights normalized. Gaussian mass coverage (99.73%) is not an embedding-error bound; no dedicated radius-multiplier ablation was run. Independent-survey transfer remains unmeasured. The [corrected objective specification](corrected_equation1_algorithm1.tex) makes the per-view batch regularization and normalization explicit.
