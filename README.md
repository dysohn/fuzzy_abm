# Fuzzy ABM

This repository contains public reproducibility materials for the fuzzy agent-based model reported in the manuscript on networked groupthink dynamics.

## Contents

- `code/`
  - `fuzzy_criteria_sim.py`: main simulation script.
  - `run_robustness_50.py`: supplementary robustness test script.
  - `prepare_lmm_tables.R`: script used to prepare supplementary mixed-model tables.
- `data/`
  - `results_summary.csv`: main simulation summary data used for figure-level summaries and signal-level robustness checks.
  - `network_descriptive_stats*.csv/md`: network descriptive statistics used in the manuscript.
- `out/supplementary/robustness/`
  - Robustness-test output files, including raw results, paired deltas, contrast-versus-default summaries, and qualitative summaries.
- `out/supplementary/LMM/tables/`
  - Supplementary mixed-model output tables.

The full time-series output is not included because it is large and is not needed to reproduce the supplementary robustness tables cited in the manuscript.
