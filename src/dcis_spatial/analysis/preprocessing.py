"""
Loading and preprocessing for the analysis (Stage 2).

Contains:
- Analysis parameters (ANALYSIS_DEFAULTS, analysis_params)
- Derived columns: densities, K and Besag's H, winsorised copies, radial densities
- Main data loader: load_and_preprocess()
- Case-control data helpers: load_cohort(), build_patient_table(), prepare_casecontrol_data()
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mstats

from dcis_spatial.spatial_stats import Stage1Params

# Analysis choices, overridable under `analysis:` in the config.
ANALYSIS_DEFAULTS: dict = {
    # Tissue area |T| = region within this many µm of any cancer cell or lymphocyte
    # (a `region_area_r{radius}_mm2` column from Stage 1); normalises densities and Ripley's K.
    "tissue_area_radius": 200,
    # Two-sided winsorisation limits (fraction per tail).
    "winsorize_density": 0.005,
    "winsorize_k": 0.01,
    # Radii of the univariate Besag's H sensitivity analysis.
    "h_sensitivity_radii": [20, 30, 40, 50, 75, 100, 200],
}


def analysis_params(cfg: dict) -> dict:
    overrides = cfg.get("analysis", {}) or {}
    unknown = set(overrides) - set(ANALYSIS_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown analysis parameters: {sorted(unknown)}")
    return {**ANALYSIS_DEFAULTS, **overrides}


def stage1_params(cfg: dict) -> Stage1Params:
    """Stage 1 parameters of the Stage 1 output Stage 2 reads (`<stage1_dir>/params.json`), not
    the config's `stage1:` block: Stage 2 follows what Stage 1 actually computed."""
    p = Stage1Params.from_stage1_dir(Path(cfg["stage1_dir"]))
    if cfg.get("stage1") and Stage1Params.from_config(cfg) != p:
        print(
            f"  Note: the config's stage1: block differs from {cfg['stage1_dir']}/params.json; "
            "Stage 2 uses params.json"
        )
    return p


def tissue_area_col(cfg: dict) -> str:
    return f"region_area_r{int(analysis_params(cfg)['tissue_area_radius'])}_mm2"


def _slug(col: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", col).strip("_")


# =============================================================================
# COLUMN LOOKUP HELPERS — locate derived spatial-statistic columns by radius
# =============================================================================


def _find_h_col(df: pd.DataFrame, r: int) -> str | None:
    col = f"H_stroma_Cancer cell_to_Lymphocytes_r{r}"
    return col if col in df.columns else None


def require_h_col(df: pd.DataFrame, r: int) -> str:
    """`_find_h_col`, but a missing column (radius not among Stage 1's ripley_radii) is an error."""
    col = _find_h_col(df, r)
    if col is None:
        raise ValueError(
            f"no Besag's H column for r = {r} µm: r must be one of Stage 1's ripley_radii "
            "(see <stage1_dir>/params.json)"
        )
    return col


def _besag_h_raw_cols(df: pd.DataFrame) -> tuple[list[str], list[int]]:
    """Return (sorted H_stroma raw columns, radii) with last 2 large radii dropped."""
    cols = sorted(
        [c for c in df.columns if re.match(r"^H_stroma_Cancer cell_to_Lymphocytes_r\d+$", c)],
        key=lambda c: int(re.search(r"_r(\d+)$", c).group(1)),
    )
    if len(cols) > 2:
        cols = cols[:-2]
    radii = [int(re.search(r"_r(\d+)$", c).group(1)) for c in cols]
    return cols, radii


def _build_band_specs(
    breakpoints: list[int],
) -> list[tuple[str, str, str, str | None]]:
    """Build (label, count_col, area_outer_col, area_inner_col) from a list of radius breakpoints."""
    specs = []
    prev = 0
    for outer in breakpoints:
        lbl = f"0–{outer} µm" if prev == 0 else f"{prev}–{outer} µm"
        count_key = (
            f"number_of_Lymphocytes_near_Cancer cell_at_r{outer}"
            if prev == 0
            else f"number_of_Lymphocytes_near_Cancer cell_at_r{prev}_to_r{outer}"
        )
        area_a = f"cancer_coverage_area_r{outer}_mm2"
        area_b = None if prev == 0 else f"cancer_coverage_area_r{prev}_mm2"
        specs.append((lbl, count_key, area_a, area_b))
        prev = outer
    return specs


# =============================================================================
# PREPROCESSING
# =============================================================================


def _filter_events(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Mask had_event / had_event_in_five_years to NaN for invalid entries: incorrect
    event curation and (if configured) radiotherapy patients.
    """
    df = df.copy()
    filt = cfg["event_filtering"]

    if filt.get("exclude_incorrect_event"):
        df.loc[
            df.get("correct_event", pd.Series(1, index=df.index)) == 0.0,
            ["had_event_in_five_years", "had_event"],
        ] = None

    if filt.get("exclude_radiotherapy") and "radiotherapy" in df.columns:
        rt_mask = df["radiotherapy"] == 1.0
        df.loc[rt_mask, ["had_event_in_five_years", "had_event"]] = None

    return df


def _normalize_cell_counts(df: pd.DataFrame, area_col: str) -> pd.DataFrame:
    count_cols = [c for c in df.columns if re.match(r"^count_", c)]
    for col in count_cols:
        df[f"normalized_by_stroma_{col}"] = df[col] / df[area_col]
    return df


def _compute_k_stroma(df: pd.DataFrame, area_col: str) -> pd.DataFrame:
    for col in [c for c in df.columns if c.startswith("K_unnorm_")]:
        k_name = col.replace("K_unnorm_", "K_stroma_")
        df[k_name] = df[col] * df[area_col] * 1_000_000
    return df


def _compute_h_stroma(df: pd.DataFrame) -> pd.DataFrame:
    """Besag's H(r) = sqrt(K_stroma(r)/pi) - r, for every K_stroma_..._r{N} column.

    The variance-stabilizing (centered Ripley L) transform of K -- used in
    place of raw K throughout (models, forest plots, sensitivity analyses).
    """
    for col in [c for c in df.columns if c.startswith("K_stroma_") and "_to_" in c]:
        m = re.search(r"_r(\d+)$", col)
        if not m:
            continue
        r = int(m.group(1))
        h_name = f"H_stroma_{col[len('K_stroma_') :]}"
        df[h_name] = np.sqrt(np.clip(df[col], 0, None) / np.pi) - r
    return df


def besag_h(k_unnorm: pd.Series, area_mm2: pd.Series, r: float) -> pd.Series:
    """Besag's H(r) from Stage 1's unnormalised K and a tissue area |T| (mm²), exactly as
    `_compute_k_stroma` + `_compute_h_stroma` do it for the configured tissue area."""
    k = k_unnorm * area_mm2 * 1_000_000
    return np.sqrt(np.clip(k, 0, None) / np.pi) - r


def _compute_h_inhom(df: pd.DataFrame) -> pd.DataFrame:
    """Besag's H of the inhomogeneous K (Stage 1 `K_inhom_s{sigma}_..._r{N}`, already in µm²):
    `H_inhom_s{sigma}_..._r{N}` = sqrt(K_inhom/pi) - r."""
    for col in [c for c in df.columns if c.startswith("K_inhom_")]:
        r = int(re.search(r"_r(\d+)$", col).group(1))
        df[f"H_inhom_{col[len('K_inhom_') :]}"] = np.sqrt(np.clip(df[col], 0, None) / np.pi) - r
    return df


def _winsorize(df: pd.DataFrame, limit_density: float, limit_k: float) -> pd.DataFrame:
    norm_cols = [c for c in df.columns if c.startswith("normalized")]
    for col in norm_cols:
        df[f"capped_{col}"] = mstats.winsorize(df[col], limits=[limit_density, limit_density])

    k_stroma_cols = [c for c in df.columns if c.startswith("K_stroma_") and "_to_" in c]
    for col in k_stroma_cols:
        df[f"capped_{col}"] = mstats.winsorize(df[col], limits=[limit_k, limit_k])
    return df


def _compute_radial_density(df: pd.DataFrame) -> pd.DataFrame:
    def lym_col(r: str) -> str | None:
        c = f"number_of_Lymphocytes_near_Cancer cell_at_r{r}"
        return c if c in df.columns else None

    def area_col(r: str) -> str | None:
        return next((c for c in [f"cancer_coverage_area_r{r}_mm2"] if c in df.columns), None)

    lym_cols = {
        "r15": lym_col("15"),
        "r15_50": lym_col("15_to_r50"),
        "r50_100": lym_col("50_to_r100"),
        "r100_250": lym_col("100_to_r250"),
    }
    areas = {
        "r15": area_col("15"),
        "r50": area_col("50"),
        "r100": area_col("100"),
        "r250": area_col("250"),
    }

    present = {k: v for k, v in lym_cols.items() if v is not None}
    area_present = {k: v for k, v in areas.items() if v is not None}

    # Cumulative density 0–100 µm
    if all(k in present for k in ["r15", "r15_50", "r50_100"]) and "r100" in area_present:
        df["density_Lymphocytes_r0_to_100"] = (
            df[present["r15"]] + df[present["r15_50"]] + df[present["r50_100"]]
        ) / df[area_present["r100"]]

    # Cumulative density 0–250 µm
    if (
        all(k in present for k in ["r15", "r15_50", "r50_100", "r100_250"])
        and "r250" in area_present
    ):
        df["density_Lymphocytes_r0_to_250"] = (
            df[present["r15"]]
            + df[present["r15_50"]]
            + df[present["r50_100"]]
            + df[present["r100_250"]]
        ) / df[area_present["r250"]]
    return df


def load_and_preprocess(
    data_desc: dict,
    stage1_dir_override: str | None = None,
    allowed_ppids: set[str] | None = None,
) -> pd.DataFrame:
    """Load the Stage 1 spatial statistics, join the clinical labels and apply all preprocessing.

    allowed_ppids: if given, rows whose ppid is not in this set are dropped immediately after
    loading, before any normalization or winsorization, so all statistics (including
    winsorization thresholds) are computed only on the desired subset.
    """
    from dcis_spatial.clinical import load_labels

    stats_path = Path(stage1_dir_override or data_desc["stage1_dir"]) / "spatial_stats.parquet"
    stats = pd.read_parquet(stats_path).drop(columns="svs_filename")
    if allowed_ppids is not None:
        stats = stats[stats.index.isin(allowed_ppids)]
    df = stats.join(load_labels(Path(data_desc["metadata_csv"]), stats.index)).reset_index()
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns from {stats_path}")

    params = analysis_params(data_desc)
    area_col = tissue_area_col(data_desc)
    if area_col not in df.columns:
        raise ValueError(
            f"{stats_path} has no {area_col}: analysis.tissue_area_radius must be one of "
            "Stage 1's tissue_radii (see params.json next to it)"
        )
    df = df.replace([np.inf, -np.inf], np.nan)
    df = _filter_events(df, data_desc)
    df = _normalize_cell_counts(df, area_col)
    df = _compute_k_stroma(df, area_col)
    df = _compute_h_stroma(df)
    df = _compute_h_inhom(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = _winsorize(df, params["winsorize_density"], params["winsorize_k"])
    df = _compute_radial_density(df)
    df["all"] = 1
    return df


# =============================================================================
# CASE-CONTROL HELPERS
# =============================================================================


def load_cohort(
    cfg: dict, stage1_dir_override: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(preprocessed data of the case-control patients, case-control Excel).

    Only patients in `casecontrol.excel` are loaded, so every statistic (including the
    winsorisation limits) is computed on them alone.
    """
    caco_df = pd.read_excel(cfg["casecontrol"]["excel"])
    df = load_and_preprocess(
        cfg,
        stage1_dir_override=stage1_dir_override,
        allowed_ppids=set(caco_df["precision_identifier"]),
    )
    return df, caco_df


def build_patient_table(df: pd.DataFrame, caco_df: pd.DataFrame) -> pd.DataFrame:
    """One row per case in a matched set and one row per control patient, with a
    "case" column from the CaCo design.

    A patient is labelled a case if they are a case (controles == 0) in their
    own matched set. No patient is dropped here.
    """
    case_ids = caco_df.loc[caco_df["controles"] == 0, "precision_identifier"]
    patients = df.copy()
    patients["case"] = patients["ppid"].isin(set(case_ids)).astype(int)
    n_sets = patients["ppid"].map(case_ids.value_counts()).fillna(1).astype(int)
    return patients.loc[patients.index.repeat(n_sets)].reset_index(drop=True)


def prepare_casecontrol_data(df: pd.DataFrame, casecontrol_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge spatial df with case-control Excel (one row per matched-set
    membership, including controls that appear in multiple sets). Derive the
    per-row case flag from that row's own role. Inner join: patients listed in
    the Excel but without spatial data never enter the result.
    """
    df = df.drop_duplicates("ppid")
    merged = casecontrol_df.merge(df, left_on="precision_identifier", right_on="ppid", how="inner")
    merged["case"] = (merged["controles"] == 0).astype(int)

    n_sets = merged["cacoset"].nunique()
    n_cases = (merged["case"] == 1).sum()
    n_ctrl_memberships = (merged["case"] == 0).sum()
    n_unique_ctrl = merged.loc[merged["case"] == 0, "precision_identifier"].nunique()
    print(
        f"  Caco (full follow-up): {n_sets} sets, {n_cases} cases, "
        f"{n_ctrl_memberships} control memberships ({n_unique_ctrl} unique patients)"
    )
    return merged
