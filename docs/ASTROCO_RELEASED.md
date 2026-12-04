Released AstroCo checkpoints evaluated on the same StarEmbed seven-class test set as EXP21. Values are macro-F1 (%); ± is sample SD over five classifier seeds for MLP/RF, with one run for logistic/k-NN.

|Classifier|AstroCo-S|AstroCo-L|Ours (EXP21)|
|---|---:|---:|---:|
|Logistic|63.22|62.83|74.44|
|MLP|62.97 ± 0.28|59.97 ± 1.35|73.99 ± 1.01|
|Random Forest|58.29 ± 0.28|55.56 ± 0.18|77.39 ± 0.14|
|k-NN|53.58|51.35|77.60|

Protocol: 27,999 training, 3,967 validation and 7,956 test records, with source order and labels matched to EXP21. Frozen encoders; fixed full-model head hyperparameters. MLP selects its checkpoint using validation loss; logistic/RF/k-NN fit on train+validation as in the existing benchmark. No encoder fine-tuning or validation/test-driven input selection.

Input adaptation: independently encode g and r using the same single-band model; concatenate embeddings. Use observed timestamps and photometric errors, sort by time, retain the last up to 200 observations, and center time and magnitude within the window. Use the released layer mixture and mean pooling. Because the released forward does not accept a padding mask, batch by exact valid length without padding. The only code compatibility change is the positional-embedding import path. All encoder weights load strictly.

Comparability: AstroCo uses the author’s released MACHO R-band pretraining; ours uses LEAVES. This is a frozen-checkpoint transfer comparison, not a matched-pretraining-data or compute experiment. AstroCo uses at most 200 observations per band, while ours uses up to 1,000 per view. The source adaptation/window policy and classifier settings may affect transfer performance. These results should not be interpreted as a ranking of architectures under equal training conditions.

|Model|Encoder parameters|Mean latency (ms)|Sources/s|Peak allocated MiB|
|---|---:|---:|---:|---:|
|AstroCo-S|5,931,110|10.84|92.25|37.08|
|AstroCo-L|15,187,344|28.00|35.71|73.54|

Cost: 512 seeded StarEmbed test records, one V100, FP32, batch-one two-band inference, up to 200 valid points/band. Includes CPU preparation, transfers, encoders, pooling and concatenation; excludes file reads/startup. Throughput is the reciprocal of mean serial latency, not maximum batched throughput. Peak memory is PyTorch allocation and excludes CUDA context/allocator reserve.

Source: [author’s released models](https://huggingface.co/AntonyT1207/AstroCo), [paper](https://arxiv.org/abs/2509.24134). Pinned repository revision: `6359d10cd16023029e00acb1f8726238ccf51923`. Download hashes and original files are in `astroco/upstream/download_manifest.json`; per-model audits, features and head reports are in `clip_experiments/results/reviewer2/astroco_{s,l}_released/`.
