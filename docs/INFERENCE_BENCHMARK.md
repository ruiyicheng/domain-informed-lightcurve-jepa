Single-source inference on one NVIDIA V100-SXM2-32GB, FP32, both g/r bands, 7,956 StarEmbed test records. The main comparison uses a padded length of 1,000 per view. Values are mean latency and maximum PyTorch allocated memory over the test set.

| Model | Parameters | Inference latency | Throughput (sources/s) | Peak GPU memory |
|---|---:|---:|---:|---:|
| Ours (3 views, cached views) | 11.14M | 26.80 ms | 37.31 | 85.39 MiB |
| Ours (3 views, fresh GLS) | 11.14M | 457.17 ms | 2.19 | 218.83 MiB |
| Astromer-2 | 3.16M | 5.49 ms | 182.02 | 32.89 MiB |
| FALCO | 3.16M | 6.58 ms | 151.98 | 48.83 MiB |

Throughput is serial batch-one throughput, calculated as 1,000 / mean latency (ms); it is not maximum batched throughput. Timed regions include CPU preparation, host-to-device transfer, all encoder calls, concatenation and return of the representation to CPU. Disk/Arrow reads, checkpoint loading, warmup and file writing are excluded. Fresh-GLS inference additionally includes 1,000,000 trial periods per band and view construction. Cached inference assumes all three views, including phase-folded data, are already available in host RAM.

The earlier 27.83 ms value measures only the encoder stage within the fresh-GLS run; it is not a separately timed cached-input pipeline. Likewise, 218.83 MiB is the fresh-GLS pipeline peak and should not be assigned to cached inference. Memory includes model weights and live tensors, but excludes CUDA context, allocator-reserved memory and host RAM.

The saved baseline extraction configurations use 200 points. Their corresponding measurements are:

| Model | Parameters | Inference latency | Throughput (sources/s) | Peak GPU memory |
|---|---:|---:|---:|---:|
| Astromer-2 (configured length) | 3.16M | 5.55 ms | 180.14 | 23.14 MiB |
| FALCO (configured length) | 3.16M | 7.37 ms | 135.64 | 23.51 MiB |

Parameters are counted from the loaded checkpoint models (11,140,992 / 3,160,065 / 3,160,833); reusing an encoder for two bands does not double its parameter count. These counts include retained reconstruction heads in baseline model objects; downstream classifiers are excluded. Baselines retain their configured normalization and index-time inputs. FALCO uses the validated attention backend that avoids non-finite outputs for left-padded causal inputs. All checkpoints load strictly and all timed output embeddings are finite.

Fresh-GLS numbers reuse the previously completed full-test measurement; other rows are new full-test runs on the same GPU type, with each process having a dedicated GPU. The 1,000-point baseline rows control input length; they do not correspond to the previously reported 200-point classification evaluation.

Artifacts: `results/reviewer2/inference_table/table.csv` and the per-model `measurements.csv` / `summary.json` files.
