"""
Descriptive and exploratory analyses for DCIS spatial cell statistics.

Contains:
- save_descriptive_stats()
- run_validation()
- run_cell_density_distributions()
- run_all_analyses()

Orchestration only: figures come from utils.plotting, tables from analysis.table_maker,
persistence from utils.io.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from dcis_spatial.analysis.labels import display as _display
from dcis_spatial.analysis.labels import remap_strat_values as _remap_strat_values
from dcis_spatial.utils.io import savefig

_SECTION_BREAKS: dict[str, str] = {
    "Age at diagnosis (years)": "Demographics",
    "HER2 positive": "Receptor status",
    "Grade 1": "Grade",
    "Cases (CaCo design)": "Case-control",
    "Eligible for 5y recurrence": "Recurrence",
    "Invasive ipsilateral event": "Recurrence",
    "Follow-up (months)": "Follow-up",
}

_DEFAULT_CORR_VARIABLES = [
    "age_diagnose",
    "her2",
    "er",
    "grade_12vs3",
    "density_Lymphocytes_r0_to_250",
    "H_stroma_Cancer cell_to_Lymphocytes_r50",
]


def save_descriptive_stats(df: pd.DataFrame, data_desc: dict, out_dir: Path) -> None:
    from dcis_spatial.analysis.table_maker import _write_cohort_table
    from dcis_spatial.utils.plotting import plot_variable_correlations

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str]] = []

    if "age_diagnose" in df.columns:
        age = df["age_diagnose"].dropna()
        rows.append(
            (
                "Age at diagnosis (years)",
                f"median={age.median():.1f}, IQR=({age.quantile(0.25):.1f}–{age.quantile(0.75):.1f})",
            )
        )

    for col, label in [("her2", "HER2"), ("er", "ER")]:
        if col in df.columns:
            pos = (df[col] == 1).sum()
            neg = (df[col] == 0).sum()
            rows.append((f"{label} positive", f"{pos} ({100 * pos / len(df):.1f}%)"))
            rows.append((f"{label} negative", f"{neg} ({100 * neg / len(df):.1f}%)"))

    if "grade" in df.columns:
        for g in [1, 2, 3]:
            n = (df["grade"] == g).sum()
            rows.append((f"Grade {g}", f"{n} ({100 * n / len(df):.1f}%)"))

    if "case" in df.columns:
        n_cases = (df["case"] == 1).sum()
        n_ctrl = (df["case"] == 0).sum()
        rows.append(("Cases (CaCo design)", f"{n_cases} ({100 * n_cases / len(df):.1f}%)"))
        rows.append(("Controls (CaCo design)", f"{n_ctrl} ({100 * n_ctrl / len(df):.1f}%)"))

    if "had_event_in_five_years" in df.columns:
        eligible = df["had_event_in_five_years"].notna().sum()
        events = (df["had_event_in_five_years"] == 1).sum()
        rows.append(("Eligible for 5y recurrence", f"{eligible} ({100 * eligible / len(df):.1f}%)"))
        if eligible > 0:
            rows.append(
                ("  5y recurrence", f"{events} ({100 * events / eligible:.1f}% of eligible)")
            )

    event_label = data_desc.get("outcomes", {}).get("event_label", "Invasive ipsilateral event")
    if "had_event" in df.columns:
        n_ipsi = int((df["had_event"] == 1).sum())
        rows.append((event_label, f"{n_ipsi} ({100 * n_ipsi / len(df):.1f}%)"))

    dur = data_desc["outcomes"]["duration_variable"]
    if dur in df.columns:
        fu = df[dur]
        if "day" in dur.lower():
            fu = fu / 30.4375
            fu_label = "Follow-up (months)"
        else:
            fu_label = f"Follow-up ({dur})"
        rows.append(
            (
                fu_label,
                f"median={fu.median():.1f}, IQR=({fu.quantile(0.25):.1f}–{fu.quantile(0.75):.1f})",
            )
        )

    title = data_desc["display_name"]
    lines = [title, "=" * len(title)] + [f"{k}: {v}" for k, v in rows]
    text = "\n".join(lines)
    print(text)
    (out_dir / "cohort_stats.txt").write_text(text)

    md_lines = [f"# {title}", "", "| Metric | Value |", "|--------|-------|"]
    md_lines += [f"| {k.strip()} | {v} |" for k, v in rows]
    (out_dir / "cohort_stats.md").write_text("\n".join(md_lines))

    _write_cohort_table(rows, _SECTION_BREAKS, title, out_dir / "cohort_characteristics.tex")

    fig = plot_variable_correlations(df, _DEFAULT_CORR_VARIABLES)
    if fig.get_axes():
        savefig(fig, out_dir / "variable_correlations.png")
    else:
        plt.close(fig)


_VALIDATION_PAIRS: list[tuple[str, str, str, str, str]] = [
    # (our_col, ext_col, our_label, ext_label, section)
    (
        "count_Lymphocytes",
        "avgTIL",
        "Lymphocyte count",
        "Pathologist TIL score",
        "Lymphocytes",
    ),
    (
        "capped_normalized_by_stroma_count_Lymphocytes",
        "avgTIL",
        "Lymphocyte density (stroma-normalised)",
        "Pathologist TIL score",
        "Lymphocytes",
    ),
    (
        "count_Lymphocytes",
        "lymphocyte_imf",
        "Lymphocyte count",
        "Lymphocyte fraction (IMF)",
        "Lymphocytes",
    ),
    (
        "capped_normalized_by_stroma_count_Lymphocytes",
        "lymphocyte_imf",
        "Lymphocyte density (stroma-normalised)",
        "Lymphocyte fraction (IMF)",
        "Lymphocytes",
    ),
    (
        "count_Cancer cell",
        "cancer_imf",
        "Cancer cell count",
        "Cancer cell fraction (IMF)",
        "Cancer cells",
    ),
]


def _merge_validation_data(df: pd.DataFrame, data_desc: dict) -> pd.DataFrame | None:
    """Load and merge external validation CSVs with patient DataFrame. Returns None if unconfigured."""
    val = data_desc.get("validation", {})
    tils_csv = val.get("tils_csv")
    area_tsv = val.get("area_tsv")
    agg_csv = val.get("aggregated_tils_csv")
    if not tils_csv:
        return None
    for f in [tils_csv, area_tsv, agg_csv]:
        if f and not Path(f).exists():
            return None
    merge_cols = [
        c
        for c in [
            "count_Lymphocytes",
            "capped_normalized_by_stroma_count_Lymphocytes",
            "count_Cancer cell",
            "region_area_r100_mm2",
            "region_area_r200_mm2",
            "region_area_r300_mm2",
        ]
        if c in df.columns
    ]
    df_merge = df[merge_cols + ["ppid"]].copy()
    df_merge["ppid"] = df_merge["ppid"].astype(str)
    tils = pd.read_csv(tils_csv).merge(df_merge, on="ppid")
    tils = tils.merge(
        pd.read_csv(area_tsv, sep="\t"), left_on="t_number", right_on="sample_id", how="inner"
    )
    tils = tils.merge(pd.read_csv(agg_csv), left_on="t_number", right_on="sample_id")
    return tils


def run_validation(df: pd.DataFrame, data_desc: dict, out_dir: Path) -> None:
    from dcis_spatial.analysis.table_maker import _write_validation_table
    from dcis_spatial.utils.plotting import (
        plot_correlation_heatmap,
        plot_validation_cancer,
        plot_validation_lymphocytes,
    )

    val = data_desc.get("validation", {})
    tils_csv = val.get("tils_csv")

    if not tils_csv:
        print("  Skipping validation (no tils_csv configured)")
        return

    tils = _merge_validation_data(df, data_desc)
    if tils is None:
        raise FileNotFoundError(
            "Validation files not found; check tils_csv/area_tsv/aggregated_tils_csv in config"
        )
    print(
        f"  Validation: {len(tils)} patients matched across all validation files (of {len(df)} in dataset)"
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plot_validation_lymphocytes(df, data_desc)
    if fig.get_axes():
        savefig(fig, out_dir / "lymphocyte_count_correlations.png")
    else:
        plt.close(fig)

    fig = plot_validation_cancer(df, data_desc)
    if fig.get_axes():
        savefig(fig, out_dir / "cancer_count_correlations.png")
    else:
        plt.close(fig)

    area_cols = [
        c
        for c in [
            "stroma_area",
            "dcis_area",
            "total_area",
            "region_area_r100_mm2",
            "region_area_r200_mm2",
            "region_area_r300_mm2",
        ]
        if c in tils.columns
    ]
    if len(area_cols) >= 2:
        fig, _ = plot_correlation_heatmap(tils, columns=area_cols, method="pearson")
        savefig(fig, out_dir / "area_correlations.png")

    _write_validation_table(tils, _VALIDATION_PAIRS, out_dir / "validation_correlations.tex")

    from dcis_spatial.analysis.imf_h_validation import compute_imf_pairs, summarize_imf_pairs
    from dcis_spatial.analysis.table_maker import _write_besag_h_imf_table
    from dcis_spatial.utils.plotting import plot_imf_vs_he

    imf_pairs = compute_imf_pairs(df, data_desc)
    if imf_pairs is None:
        print("  Skipping Besag H(50) IMF validation (imf_coords_tsv not configured/found)")
    else:
        imf_h_summary = summarize_imf_pairs(imf_pairs, data_desc)
        print(f"  Besag H(50) IMF validation: {len(imf_h_summary)} metrics compared")
        _write_besag_h_imf_table(imf_h_summary, out_dir / "besag_h_imf_summary.tex")
        savefig(plot_imf_vs_he(imf_pairs), out_dir / "imf_vs_he_scatter.png", dpi=150)


def run_cell_density_distributions(df: pd.DataFrame, data_desc: dict, out_dir: Path) -> None:
    from dcis_spatial.analysis.table_maker import _write_kw_table
    from dcis_spatial.utils.plotting import plot_cell_density_boxes, plot_cell_density_kde

    strat_vars = [v for v in data_desc["models"]["stratification_variables"] if v in df.columns]
    cell_cols = [
        c
        for c in [
            "capped_normalized_by_stroma_count_Lymphocytes",
            "capped_normalized_by_stroma_count_Cancer cell",
        ]
        if c in df.columns
    ]
    if not cell_cols or not strat_vars:
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plot_cell_density_kde(df, data_desc, stratify_by=strat_vars)
    savefig(fig, out_dir / "cell_density_distributions.png", dpi=150)

    # KW stats table (needs remapped display df)
    df_remapped = _remap_strat_values(df.copy(), strat_vars)
    rename = {c: _display(c) for c in cell_cols}
    rename.update({s: _display(s) for s in strat_vars})
    disp_df = df_remapped.rename(columns=rename)
    disp_cell_cols = [_display(c) for c in cell_cols]
    disp_strat = [_display(s) for s in strat_vars]
    _write_kw_table(out_dir / "cell_density_distributions", disp_df, disp_cell_cols, disp_strat)

    fig = plot_cell_density_boxes(df, data_desc, stratify_by=strat_vars, violin=True)
    savefig(fig, out_dir / "cell_density_scatter_violin.png", dpi=150)

    fig = plot_cell_density_boxes(df, data_desc, stratify_by=strat_vars, transpose=False)
    savefig(fig, out_dir / "cell_density_scatter_boxplot_focus.png", dpi=150)


def run_all_analyses(df_caco: pd.DataFrame, data_desc: dict, dataset_out: Path) -> None:
    """Run all descriptive and exploratory analyses on the CaCo-filtered dataset."""
    print(f"\n[{data_desc['display_name']}] Descriptive stats")
    save_descriptive_stats(df_caco, data_desc, dataset_out / "descriptive")

    print(f"[{data_desc['display_name']}] Validation")
    run_validation(df_caco, data_desc, dataset_out / "validation")

    # Stratified figures group by 5-year recurrence timing across the whole
    # cohort (cases and controls alike) -- "no recurrence, >=5y follow-up" is
    # mostly controls by construction, so restricting it to cases-only would
    # shrink it to just the late-recurring cases. Table 1's "Recurrence within
    # 5 years" row is intentionally a separate, cases-only statistic and isn't
    # meant to match this cohort-wide group size.
    print(f"[{data_desc['display_name']}] Cell density distributions")
    run_cell_density_distributions(df_caco, data_desc, dataset_out / "cell_density")

    print(f"[{data_desc['display_name']}] Ripley analysis")
    from dcis_spatial.analysis.spatial import run_ripley_analysis

    run_ripley_analysis(df_caco, data_desc, dataset_out / "ripley")

    print(f"[{data_desc['display_name']}] Radial density")
    from dcis_spatial.analysis.spatial import run_radial_density

    run_radial_density(df_caco, data_desc, dataset_out / "radial_density")

    print(f"[{data_desc['display_name']}] Ripley/radial focus (combined)")
    from dcis_spatial.analysis.spatial import run_ripley_radial_focus_combined

    run_ripley_radial_focus_combined(df_caco, data_desc, dataset_out / "combined")
