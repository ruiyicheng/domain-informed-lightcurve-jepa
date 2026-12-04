# Original experiment orchestration

These source snapshots record how the additional experiments were orchestrated in the authors' workspace. `clip/` contains lambda, view-probe, timing, and baseline-validation runners; `astroco/` contains the local AstroCo training/evaluation adapters and pinned download manifest. Model checkpoints and upstream AstroCo implementation files are not bundled here.

These files retain their original workspace layout and paths for provenance. They are **not standalone entry points in this release**: the originals expect sibling `clip_experiments`, `my_star_embed`, `astroco`, `lomb_scargle_test`, baseline projects, and local datasets/checkpoints. To rerun an original orchestrator, restore that layout and adapt the paths, or use the portable training, raw-crop, extraction, view-selection, and benchmark commands in the root reproducibility guide. Original script hashes in protocol JSON refer to the historical files, not packaging-adjusted code.

AstroCo upstream source/weights are available at the pinned revision in `astroco/download_manifest.json`. Obtain them from the original distribution under its terms. The local training adapter is a reconstruction implementation using the released encoder, not a release of the original authors' full trainer.
