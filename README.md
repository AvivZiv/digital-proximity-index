# Digital Proximity Index (DPI)

Code and model for:

> Ziv A, Thaler A, Lafontant D-E, Coffey CS, Brumm MC, Simuni T, Marek K, Mirelman A.
> **Digitally Derived Mobility Measures Detect Progression in Prodromal Parkinson's: Clinical Trials Implications.**
> Journal DOI: *to be added*.

Code archive (this version): Zenodo DOI *to be added*.

No data are included.

The repository has two parts:

| I want to… | Use |
|---|---|
| Calculate DPI for my own recordings | `dpi/score.py` with the locked model in `model/` |
| Reproduce the analyses in the paper | `paper/run_all.sh` |

## Install

Python 3.9.6.

```bash
pip install -r requirements.txt
```

## Calculate DPI

```bash
python -m dpi.score --check                                  # verify the installation
python -m dpi.score --input recordings.csv --output dpi.csv  # CSV or XLSX
```

The input has one row per recording with:

- `Age`: age in years at that recording;
- the 117 MobGap features listed in [docs/feature_columns.csv](docs/feature_columns.csv).

Device recordings are processed with MobGap (MATLAB) to produce these features.
*MobGap version and settings: TODO.*

Other columns (IDs, visit labels) are copied to the output. The output adds
`DPI` (0–100), `logit_score`, `pct_missing` and `flag_incomplete` (more than 20%
of the features missing; these recordings were excluded from the change
analyses in the paper).

The model is fixed and nothing is re-estimated, so the same recording always
gets the same DPI. `model/model_artifacts.json` holds the features, imputation
values, age adjustment, scaling percentiles, coefficients and calibration.
`--check` scores the synthetic recordings in `examples/` and compares them with
`examples/expected_dpi.csv`.

## Reproduce the paper

```bash
cp paper/config/local.env.example paper/config/local.env   # set data folder and file names
bash paper/run_all.sh
```

Input files and columns are described in [docs/INPUT_FORMAT.md](docs/INPUT_FORMAT.md).
Outputs are written to `paper/results/`. Figures were drawn from these
outputs; plotting code is not included. The scripts run in this order:

| Step | Script (`paper/scripts/`) | What it does | Output (`paper/results/`) | Paper |
|---|---|---|---|---|
| 1. Model | `fit_model.py` | Preprocessing, feature selection, model fit, calibration; DPI for every recording; leave-one-subject-out validation | `model_artifacts.json`, `dpi_per_visit.csv`, `feature_list.csv`, `cohort_diff.csv`, `per_feature_icc.csv`, `loso_metrics.csv`, `stage_medians.csv` | Supp. Methods S1, Fig 1a, Fig 2 |
| | `export_public_model.py` | Writes the locked scoring model | `model/model_artifacts.json` | — |
| | `score_all_recordings.py` | DPI for all PPMI and BeaT recordings | `all_dpi_scores.csv` | — |
| | `add_clinical_data.py` | Adds NSD stage, MDS-UPDRS, DaT and demographics to each recording | `all_dpi_scores_with_metadata.csv` | — |
| 2. Cross-sectional | `group_stats.py` | First-recording DPI by group; DPI and MDS-UPDRS III by stage, tests vs HC and paired DPI vs MDS-UPDRS | `figure1b_first_recording.csv`, `figure3a_stage_medians.csv`, `figure3a_stage_tests.csv` | Fig 1b, Fig 3a |
| | `feature_domains.py` | Groups the 117 features into domains; share of model weight | `feature_groups*.csv`, `figure1c_model_weight_by_*.csv` | Fig 1c |
| | `table1.py` | Participant characteristics | `Table1_*.csv` | Table 1 |
| | `tables2_3.py` | DPI by NSD stage and subgroup | `Table2_*.csv`, `Table3_*.csv`, `spectrum_stats_PPMI.csv` | Tables 2–3, Fig 2 |
| | `table_s1.py` | Model features with coefficients | `Supplementary_Table_S1_features.csv` | Table S1 |
| | `table_s3.py` | DaT, DPI and MDS-UPDRS by stage | `stage_*.csv` | Table S3 |
| | `figure_s1.py` | Non-NSD participants split by baseline DaT deficit | `figureS1_*.csv` | Fig S1 |
| 3. Change | `beat_atrisk_scores.py` | DPI for BeaT at-risk relatives | `beat_atrisk_dpi_per_visit.csv` | — |
| | `figure3b_transitions.py` | One-year stage transitions and DPI change; follow-up vs no follow-up | `figure3b_*.csv` | Fig 3b |
| | `delta_dpi_vs_interval.py` | DPI change vs time between recordings | `delta_dpi_vs_interval_regression.csv` | Results |
| | `table_s5.py` | Variance of DPI change over 1–4 years | `table_s5_variance_stability.csv` | Table S5 |
| 4. Sample size | `sample_size_pairs.py` | One- and two-year change pairs; SD scenarios | `sample_size_2yr_sd_scenarios.csv` | Fig S2 |
| | `sample_size_tables.py` | Sample size and power for DPI, MDS-UPDRS III and DaT, alone and combined | `sample_size_*.csv`, `supp_sample_size_table_two_sided.csv` | Fig 4, Table S4, Fig S2 |
| 5. Other groups | `table_s2_ppmi.py`, `table_s2_beat.py` | Characteristics of other prodromal groups | `Supplementary_Table_S2_other_prodromal.csv` | Table S2 |

`paper/scripts/sample_size_inputs.py` (change statistics and power functions)
and `paper/pipeline/` (model code, file locations) are used by the scripts above.

## License

MIT
