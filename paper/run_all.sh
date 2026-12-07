#!/usr/bin/env bash
# Reproduces every number in the paper. Run from anywhere: bash paper/run_all.sh
# Needs config/local.env (copy config/local.env.example). Outputs: paper/results/.
set -euo pipefail
cd "$(dirname "$0")"
[ -f config/local.env ] && source config/local.env
PY="${PYTHON:-python}"
mkdir -p results

# 1. Model
$PY scripts/fit_model.py
$PY scripts/export_public_model.py
$PY scripts/score_all_recordings.py
$PY scripts/add_clinical_data.py

# 2. Cross-sectional results
$PY scripts/group_stats.py
$PY scripts/feature_domains.py
$PY scripts/table1.py
$PY scripts/tables2_3.py
$PY scripts/table_s1.py
$PY scripts/table_s3.py
$PY scripts/figure_s1.py

# 3. Change over time
$PY scripts/beat_atrisk_scores.py
$PY scripts/figure3b_transitions.py
$PY scripts/delta_dpi_vs_interval.py
$PY scripts/table_s5.py

# 4. Sample size
$PY scripts/sample_size_pairs.py
$PY scripts/sample_size_tables.py

# 5. Other prodromal groups
$PY scripts/table_s2_ppmi.py
$PY scripts/table_s2_beat.py
