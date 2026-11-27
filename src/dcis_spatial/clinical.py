"""Clinical labels per patient, read from the metadata CSV."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

LABEL_KEYS = [
    "age_diagnose",
    "grade",
    "grade_12vs3",
    "er",
    "pr",
    "her2",
    "event_or_followup_days",
    "had_event",
    "had_event_in_five_years",
    "radiotherapy",
    "correct_event",
    "tissue_number",
]

_MISSING_STRINGS = {"", "nan", "na", "n/a", "none", "unknown"}


def convert_label(value):
    """Metadata value → analysis value.

    Missing markers (NaN, 999, "unknown", …) → None; booleans and anything that parses as a
    number → float; "positive" → 1.0, "negative"/"borderline" → 0.0; -99 → None; other strings
    are kept as they are.
    """
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if value is None or (isinstance(value, float) and math.isnan(value)) or value in (999, "999"):
        return None
    if isinstance(value, str) and value.strip().lower() in _MISSING_STRINGS:
        return None
    text = str(value)
    out: float | str
    try:
        out = float(text)
    except ValueError:
        out = text
    if out in ["Positive", "positive"]:
        return 1.0
    if out in ["Negative", "negative", "borderline"]:
        return 0.0
    if out in ["unknown", "Unknown"]:
        return None
    if out in [-99.0, 999]:
        return None
    return out


def load_labels(metadata_csv: Path, ppids) -> pd.DataFrame:
    """One row per ppid (in the given order) with the LABEL_KEYS columns; absent columns are all None."""
    meta = pd.read_csv(metadata_csv).drop_duplicates("ppid", keep="last").set_index("ppid")
    rows = []
    for ppid in ppids:
        rec = meta.loc[ppid]
        rows.append({k: convert_label(rec[k]) if k in meta.columns else None for k in LABEL_KEYS})
    return pd.DataFrame(rows, index=pd.Index(list(ppids), name="ppid"))
