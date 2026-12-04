AstroCo-S pretrained from random initialization on LEAVES, using the same overlap-excluded manifest and original 90/10 pretraining split as EXP21, excluding audited invalid records within each split. Encoder: 5,931,110 parameters. Training: 10,000 optimizer steps, eight V100 GPUs, effective batch 1,024 (64/GPU × 2 accumulation steps), up to 1,000 observations, AdamW lr=2e-4, weight decay=0.01, gradient clipping=1, FP16 AMP, seed 1234. The final checkpoint is selected by the fixed step budget, not validation/test performance.

StarEmbed seven-class test macro-F1 (%), 7,956 records; mean ± sample SD over five head seeds for MLP/RF.

|Head|LEAVES, 200 points|LEAVES, 1000 points|Released MACHO-S, 200 points|Ours|
|---|---:|---:|---:|---:|
|Logistic|62.02|64.01|63.22|74.44|
|MLP|59.96 ± 0.63|61.38 ± 0.86|62.97 ± 0.28|73.99 ± 1.01|
|Random Forest|54.09 ± 0.30|56.15 ± 0.28|58.29 ± 0.28|77.39 ± 0.14|
|k-NN|49.21|50.90|53.58|77.60|

The released encoder architecture is retained. The local trainer follows the masked-reconstruction objective: 50% of valid points are probed, with 30% masked, 10% replaced by random within-curve magnitudes, and 10% unchanged. Masked magnitudes use a learned scalar initialized to zero; their time/error inputs are zeroed. A LayerNorm+linear reconstruction head predicts magnitudes. RMSE is computed on probed valid positions. Padding is excluded from attention, convolution input and BatchNorm statistics; equivalence to released inference on unpadded inputs is numerically verified. The full upstream training framework was not released, so these training components are a documented local implementation.

The LR, step budget, effective batch and maximum length match the local comparison protocol; the original AstroCo-S paper used lr=7.5e-4 and 200-point windows. One pretraining seed was run. Equal steps/batch do not imply equal FLOPs across architectures or objectives.

Downstream: frozen encoders, g/r concatenation, existing fixed four-head hyperparameters and identical train/validation/test records. The 200-point test retains the last 200 sorted observations, matching the released-checkpoint evaluation; the 1,000-point test uses the first 1,000 sorted observations, matching EXP21’s prefix policy. Both center time/magnitude and retain measured errors. Input lengths are reported separately; neither is selected using test accuracy.

Data audit: 951,106 training and 105,678 held-out records after excluding one invalid record.

Recorded active training time for the retained checkpoint trajectory was 2.997 hours, excluding downtime and discarded work. An initial attempt stopped before its first checkpoint on the empty record; after the data audit, training restarted from the same seed. A later FP16 gradient overflow stopped training at 9,233 completed updates. Resuming from step 9,200 with standard AMP overflow recovery skipped the overflowing update, reduced the loss scale from 16,384 to 8,192, and completed 10,000 successful optimizer updates. One overflow was recorded on the resumed trajectory. Model weights, optimizer, scaler, RNG and data position were restored from the saved checkpoint; no learning-rate or architecture change was made during recovery.

Checkpoint SHA-256: `781766a73b6ab742e2dad6adaa9f6fbb66b8e94b680841878dcef5185e7338e1`.

|Max points|Mean latency (ms)|Serial sources/s|Peak allocated MiB|
|---|---:|---:|---:|
|200|12.87|77.70|37.08|
|1000|12.86|77.74|59.22|

Latency: one V100, FP32, batch one, two bands, 512 seeded test records; includes input preparation and transfers, excludes disk I/O and startup.
