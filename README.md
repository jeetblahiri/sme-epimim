# Code Snapshot

This folder contains the consolidated Python implementation and scripts used for the
SME epilepsy-versus-mimicker manuscript.

## Main components

- `sme_epimim/`: package modules for spectral moment embedding, aggregation,
  evaluation, and interpretation utilities.
- `sme_core.py`: core standalone SME helpers used by the experiment scripts.
- `run_*.py`: experiment pipelines for representation ablation, refinement,
  multi-seed stability, clinical operating points, subtype probes, and cross-centre
  transfer.
- `make_*.py`: figure and table generation scripts.
- `results/tables/`: generated CSV summary tables used by the manuscript.
- `results/figures/`: final figure PDFs used by the manuscript.

## Data note

Raw EEG files, preprocessed clinical recordings, feature `.npz` files, and model
prediction pickles are intentionally excluded because they are derived from restricted
clinical data. To rerun the full pipelines, place the approved local data/features in the
same layout used by the scripts in the project root.

## Current manuscript-critical outputs

- Cross-centre AUC confidence intervals:
  `results/tables/TRANSFER_final_ci.csv`
- Within-centre and pooled model summaries:
  `results/tables/RICH_within.csv`, `results/tables/MULTISEED_main.csv`
- Clinical operating points:
  `results/tables/CLINICAL_operating_points.csv`

