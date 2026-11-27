"""Human-readable names for columns and stratification values, used in figures and tables."""

import re

import pandas as pd

DISPLAY_NAMES: dict[str, str] = {
    # clinical / stratification
    "her2": "HER2 status",
    "er": "ER status",
    "grade_12vs3": "Grade (1–2 vs 3)",
    "case": "Case/Control",
    "had_event": "Recurrence",
    "had_event_in_five_years": "Recurrence (5-year)",
    "all": "All patients",
    # model covariates
    "age_diagnose": "Age at diagnosis",
    "radiotherapy": "Radiotherapy",
    # cell density
    "capped_normalized_by_stroma_count_Lymphocytes": "Lymphocyte density (cells/mm²)",
    "capped_normalized_by_stroma_count_Cancer cell": "DCIS cell density (cells/mm²)",
    # radial density
    "density_Lymphocytes_r0_to_250": "Lymphocyte density\n(0–250 µm)",
    "density_Lymphocytes_r0_to_100": "Lymphocyte density\n(0–100 µm)",
}

FOREST_DISPLAY_NAMES: dict[str, str] = {
    "her2": "HER2+\nvs HER2−",
    "er": "ER+\nvs ER−",
    "grade_12vs3": "Grade 3\nvs Grade 1–2",
    "radiotherapy": "Radiotherapy\nvs no RT",
    # median-split indicators (analysis.sensitivity)
    "H50_high_vs_low_median": "Besag's H(50)\nCancer cell →\nLymphocytes,\nhigh vs low (median)",
    "density_high_vs_low_median": "Lymphocyte density\n(0–250 µm),\nhigh vs low (median)",
}

STRAT_VALUE_LABELS: dict[str, dict[int, str]] = {
    "her2": {0: "HER2 negative", 1: "HER2 positive"},
    "er": {0: "ER negative", 1: "ER positive"},
    "grade_12vs3": {0: "Grade 1 or 2", 1: "Grade 3"},
    "case": {0: "Control", 1: "Case"},
    "had_event": {0: "No recurrence", 1: "Recurrence"},
    "had_event_in_five_years": {0: "No recurrence,\n≥5y follow-up", 1: "Recurrence\nwithin 5y"},
}

_SPATIAL_NAME = re.compile(r"^(?:capped_)?([KH])_stroma_(.+)_to_(.+)_r(\d+)$")


def display(col: str) -> str:
    """Display name of a column; Ripley's K / Besag's H columns are named from their radius."""
    if col in DISPLAY_NAMES:
        return DISPLAY_NAMES[col]
    m = _SPATIAL_NAME.match(col)
    if m:
        stat = "Ripley's K" if m.group(1) == "K" else "Besag's H"
        return f"{stat}({m.group(4)})\n{m.group(2)} →\n{m.group(3)}"
    return col


def forest_display(col: str) -> str:
    """Display name for forest-plot rows (binary covariates read as contrasts)."""
    return FOREST_DISPLAY_NAMES.get(col) or display(col)


def table_display(col: str) -> str:
    """`forest_display` on a single line, for table rows."""
    return forest_display(col).replace("\n", " ")


def remap_strat_values(df: pd.DataFrame, strat_vars: list[str]) -> pd.DataFrame:
    """Copy of df with stratification values replaced by their labels (e.g. 1 → "HER2 positive")."""
    df = df.copy()
    for col in strat_vars:
        lmap = STRAT_VALUE_LABELS.get(col)
        if lmap is None or col not in df.columns:
            continue
        df[col] = df[col].map(lambda v, m=lmap: m.get(int(v), str(v)) if pd.notna(v) else v)
    return df
