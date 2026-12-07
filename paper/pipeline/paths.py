"""Input file locations (set in config/local.env)."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DPI_DATA_DIR", str(REPO_ROOT / "data")))


def _data_file(env: str, default: str) -> Path:
    return DATA_DIR / os.environ.get(env, default)


PPMI_AXIVITY_XLSX = _data_file("DPI_PPMI_FILE", "ppmi_mobgap_features.xlsx")
BEAT_AXIVITY_XLSX = _data_file("DPI_BEAT_FILE", "beat_mobgap_features.xlsx")
GAIT_META_XLSX = _data_file("DPI_PPMI_GAIT_META_FILE", "ppmi_gait_substudy_metadata.xlsx")
PPMI_CURATED_XLSX = _data_file("DPI_PPMI_CURATED_FILE", "ppmi_curated_data_cut.xlsx")
PPMI_SBR_CSV = _data_file("DPI_PPMI_SBR_FILE", "ppmi_xing_core_lab_quant_sbr.csv")
BEAT_META_XLSX = _data_file("DPI_BEAT_META_FILE", "beat_metadata.xlsx")
BEAT_UPDRS3_XLSM = _data_file("DPI_BEAT_UPDRS3_FILE", "beat_updrs_part3.xlsm")


def _ids(env: str) -> set:
    return {int(x) for x in os.environ.get(env, "").split(",") if x.strip()}


EXCLUDE_CHANGE = _ids("DPI_EXCLUDE_CHANGE")
EXCLUDE_ATRISK = _ids("DPI_EXCLUDE_ATRISK")
