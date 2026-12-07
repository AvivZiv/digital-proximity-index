# Input format

For reproducing the paper only. File names and the data folder are set in `paper/config/local.env`.

## MobGap feature tables (`DPI_PPMI_FILE`, `DPI_BEAT_FILE`)

One row per recording.

| Column | Description |
|---|---|
| `SubjectID` | PPMI PATNO (≥ 1000) or BeaT ID (< 1000) |
| `Cohort` | 1 = healthy control, 2 = prodromal, 3 = PD |
| `Visit` | visit label (PPMI) or visit number (BeaT) |
| `Visit_Num` | PPMI: chronological recording index |
| `Age`, `Sex` | at recording |
| `StartTime`, `StopTime` | recording start / stop |
| `ValidDays6HR` | number of valid wear days |
| `NSD_Stage` | PPMI: NSD-ISS stage (0, 2.1 = 2a, 2.2 = 2b, …) |
| feature columns | MobGap features. Scoring needs the 117 model features listed in `docs/feature_columns.csv`; refitting the model (`run_all.sh`) uses the full MobGap output |

## PPMI clinical files

| Variable | Columns |
|---|---|
| `DPI_PPMI_GAIT_META_FILE` (Gait sub-study participants) | `PATNO`, `EVENT_ID`, `YEAR`, `visit_date`, `COHORT`, `NSD_STAGE`, `subgroup`, `analytic_subgroup`, `EDUCYRS`, `duration_yrs`, `upsit`, `moca`, `rem`, `updrs1_score`, `updrs2_score`, `updrs3_score`, `updrs_totscore`, `DATSCAN_PUTAMEN_L`, `DATSCAN_PUTAMEN_R`, `MIA_PUTAMEN_BILAT`, `Stage_D` |
| `DPI_PPMI_CURATED_FILE` (Curated Data Cut) | same columns, all PPMI participants |
| `DPI_PPMI_SBR_FILE` (Xing core-lab SBR) | `PATNO`, `EVENT_ID`, `PUTAMEN_REF_CWM` |

## BeaT clinical files

| Variable | Columns |
|---|---|
| `DPI_BEAT_META_FILE` | `subject id`, `year number`, `visit date`, `AGE`, `AgeDiagnosedPD`, `group`, `gender`, `YearsofEducation`, `MocaTotal`, `MDS-UPDRS Total`, `RBDQTotal` |
| `DPI_BEAT_UPDRS3_FILE` | `subject id`, `visit number`, `visit date`, `Study type`, `TOTAL_MDS_UPDRS_PART_3` |
