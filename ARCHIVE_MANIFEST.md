# Release contents

This release uses the AAAI27 code/data supplement layout and adds the completed supplementary experiments.

- `code/`, `configs/`, `external_code/`: implementation, configurations, and downstream benchmark helpers.
- `data_examples/`: the original small precomputed examples.
- `results/exp21/`, `results/synthetic_recovery/`: original main-model reports and synthetic experiments.
- `results/lambda_sensitivity/`: summaries, per-seed data, few-shot scores, loss scales, and protocols.
- `results/reviewer2/`: view probes, raw-crop control, class-wise gains, final full-test inference comparisons, local training-step measurements, and released/LEAVES-trained AstroCo results.
- `results/inference_latency_exp21_v100/`: per-record fresh-preprocessing measurements.
- `results/legacy_classification_uncertainty/`: historical aggregate tables, subject to the baseline caveat in `docs/RESULTS_STATUS.md`.
- `docs/`: numerical results, interpretation, and corrected objective specification.
- `experiments/reference/`: original orchestration source and download provenance; not standalone launchers.
- `RELEASE_FILES.sha256`: hashes of the distributed files, excluding this manifest itself and generated outputs.

Omitted: large datasets, trained weights, feature matrices, raw training/checkpoint directories, operational logs, stale absolute-path shell launchers, the old anonymous-review instructions/checklist, and the outdated manuscript PDF. These omissions do not remove the versioned Git history or local experiment workspace. Historical paths inside archived JSON/YAML describe the original experiment, not files expected to exist on a new machine.
