# Results and provenance status

The new summaries come from completed experiments, with original per-seed values and protocols retained. Seven-class StarEmbed evaluation uses 7,956 test records. MLP/random-forest uncertainties describe five classifier seeds; each backbone configuration has one pretraining seed. The three GLS comparisons are distinct: retrained removal of the GLS encoder (phase folding remains), a frozen full-model branch omitted during probing, and fully GLS-free raw-plus-crop pretraining.

## Historical baseline caveat

The original Astromer-2 extraction transformed checkpoint keys incorrectly: none of the 54 transformed keys matched. The original FALCO extraction produced finite features for 5,901 of 7,957 rows, and downstream filtering changed the evaluated population. Historical classification/few-shot/clustering/OOD comparisons using those features require reevaluation. The aggregate historical tables are retained under `results/legacy_classification_uncertainty/` for traceability, not as corrected baseline results.

Corrected baseline embeddings have 7,956 finite records and strict checkpoint loading (`results/reviewer2/baseline_validation.json`). The final full-test compute measurements use the corrected models and are documented in `INFERENCE_BENCHMARK.md`. Those checks do not establish that the old classification reports were rerun. No corrected Astromer-2/FALCO classification result is claimed in this release.

## Timing distinctions

Use `results/reviewer2/inference_table/table.csv` for final full-test inference. The inference rows in `results/reviewer2/compute_summary.csv` are earlier 512-record measurements; only its training rows are used for the published core-step table. AstroCo inference measurements use 512 records and are presented separately. Memory is PyTorch allocated memory, not total device/process usage.

## Scope

No dedicated EANE radius sensitivity study, independent-survey test, consumer-GPU timing measurement, or matched TFCC/iTimER/StarCLR experiment is included. AstroCo-S LEAVES pretraining uses a documented local training implementation and does not equalize FLOPs with the multi-view model. Do not treat classifier-seed SD as a confidence interval or infer statistical significance from the summary tables alone.
