# Release validation

The publication layout and added result artifacts were checked on 2026-12-04.

- Main-model CPU smoke run: two forward/backward/optimizer steps on bundled examples, final checkpoint written.
- Raw-plus-crop CPU smoke run: two training steps on bundled examples with the GLS-free collator/model.
- Frozen-view selection: synthetic block-valued inputs verified band/view ordering, averaging, dimensions, and unchanged labels.
- Fixed-head adapter: logistic regression, k-NN, and all five random-forest seed fits completed on synthetic features. MLP CLI/import was checked; full MLP training was not rerun.
- Packaged benchmark wrapper: every selected script path resolved inside the release.
- All included Python sources compiled.
- Four classification suites were recomputed from per-seed values; paired class-wise gain SDs, inference record counts, and reciprocal latency/throughput were verified.
- Local Markdown links and distributed-file SHA-256 hashes were checked.

These are packaging and consistency checks, not new scientific experiment runs. Historical GPU measurements retain their original protocols. GPU reruns were unavailable on the release machine because NVIDIA reported a driver/library mismatch. Large-dataset training, full feature extraction, and upstream AstroCo orchestration were not rerun.

The core model, loss, and pretraining implementation are unchanged. Packaging fixes resolve the included benchmark path, provide the preprocessing dependency, and add portable configs/view-selection/fixed-head adapters. See `RESULTS_STATUS.md` for the separate historical baseline-classification issue.
