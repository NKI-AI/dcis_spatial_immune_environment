"""
Spatial analyses for DCIS spatial cell statistics.

Contains:
- run_ripley_analysis()
- run_radial_density()
- run_ripley_radial_focus_combined()

Orchestration only: figures come from utils.plotting, tables from analysis.table_maker,
persistence from utils.io.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dcis_spatial.analysis.labels import display as _display
from dcis_spatial.analysis.labels import remap_strat_values as _remap_strat_values
from dcis_spatial.analysis.preprocessing import analysis_params
from dcis_spatial.utils.io import savefig


def run_ripley_analysis(df: pd.DataFrame, data_desc: dict, out_dir: Path) -> None:
    from dcis_spatial.analysis.table_maker import _write_kw_table
    from dcis_spatial.utils.plotting import plot_distributions_by_labels

    out_dir.mkdir(parents=True, exist_ok=True)
    strat_vars = [v for v in data_desc["models"]["stratification_variables"] if v in df.columns]
    disp_strat = [_display(s) for s in strat_vars]

    df_remapped = _remap_strat_values(df, strat_vars)

    # All K columns (grid plot); the group tests equal those of H (same ranks)
    k_cols = [c for c in df_remapped.columns if c.startswith("K_stroma_") and "_to_" in c]
    if k_cols:
        k_cols = sorted(
            k_cols,
            key=lambda c: (
                int(re.search(r"_r(\d+)$", c).group(1)) if re.search(r"_r(\d+)$", c) else 0
            ),
        )
        disp_df = df_remapped.rename(
            columns={c: _display(c) for c in k_cols} | {s: _display(s) for s in strat_vars}
        )
        disp_k = [_display(c) for c in k_cols]
        fig, _ = plot_distributions_by_labels(
            disp_df,
            transform_columns=disp_k,
            label_columns=disp_strat,
            transpose=True,
            title="Ripley's K — all radii",
        )
        savefig(fig, out_dir / "all_K_radii_stratified.png", dpi=150)
        _write_kw_table(out_dir / "all_K_radii_stratified", disp_df, disp_k, disp_strat)

    # Focus scatter+boxplot: H(r) at sensitivity radii × HER2/recurrence/early recurrence
    focus_strat, focus_df_orig = strat_vars, df_remapped
    if focus_strat:
        k_raw_cols_focus = sorted(
            [
                c
                for c in focus_df_orig.columns
                if re.match(r"^K_stroma_Cancer cell_to_Lymphocytes_r\d+$", c)
            ],
            key=lambda c: int(re.search(r"_r(\d+)$", c).group(1)),
        )
        h_df = focus_df_orig.copy()
        h_cols = []
        for col in k_raw_cols_focus:
            rad = int(re.search(r"_r(\d+)$", col).group(1))
            if rad not in analysis_params(data_desc)["h_sensitivity_radii"]:
                continue
            h_col = f"H(r={rad})"
            h_df[h_col] = np.sqrt(np.clip(h_df[col], 0, None) / np.pi) - rad
            h_cols.append(h_col)

        if h_cols:
            focus_disp_strat = [_display(s) for s in focus_strat]
            h_disp_df = h_df.rename(columns={s: _display(s) for s in focus_strat})
            fig, _ = plot_distributions_by_labels(
                h_disp_df,
                transform_columns=h_cols,
                label_columns=focus_disp_strat,
                transpose=True,
                title="Ripley H(r) — Cancer cell → Lymphocytes — HER2, recurrence",
            )
            savefig(fig, out_dir / "H_radii_scatter_boxplot_focus.png", dpi=150)


def run_radial_density(df: pd.DataFrame, data_desc: dict, out_dir: Path) -> None:
    from dcis_spatial.analysis.table_maker import _write_kw_table
    from dcis_spatial.utils.plotting import (
        plot_distributions_by_labels,
        plot_radial_density_aggregate,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    strat_vars = [v for v in data_desc["models"]["stratification_variables"] if v in df.columns]

    # Aggregate density scalar (0–250 µm) with KW stats
    dens_col = "density_Lymphocytes_r0_to_250"
    if dens_col in df.columns and strat_vars:
        df_remapped = _remap_strat_values(df.copy(), strat_vars)
        disp_df = df_remapped.rename(
            columns={dens_col: _display(dens_col)} | {s: _display(s) for s in strat_vars}
        )
        disp_strat = [_display(s) for s in strat_vars]
        _write_kw_table(
            out_dir / "density_r0_to_250_stratified", disp_df, [_display(dens_col)], disp_strat
        )
    fig = plot_radial_density_aggregate(df, data_desc)
    if fig.get_axes():
        savefig(fig, out_dir / "density_r0_to_250_stratified.png", dpi=150)
    else:
        plt.close(fig)

    # Focus scatter+boxplot: per-band density × HER2/recurrence/early recurrence
    focus_strat = strat_vars
    focus_df_orig = _remap_strat_values(df, focus_strat)
    if focus_strat:
        band_specs = [
            (
                "0–15 µm",
                "number_of_Lymphocytes_near_Cancer cell_at_r15",
                "cancer_coverage_area_r15_mm2",
                None,
            ),
            (
                "15–50 µm",
                "number_of_Lymphocytes_near_Cancer cell_at_r15_to_r50",
                "cancer_coverage_area_r50_mm2",
                "cancer_coverage_area_r15_mm2",
            ),
            (
                "50–100 µm",
                "number_of_Lymphocytes_near_Cancer cell_at_r50_to_r100",
                "cancer_coverage_area_r100_mm2",
                "cancer_coverage_area_r50_mm2",
            ),
            (
                "100–250 µm",
                "number_of_Lymphocytes_near_Cancer cell_at_r100_to_r250",
                "cancer_coverage_area_r250_mm2",
                "cancer_coverage_area_r100_mm2",
            ),
        ]
        band_df = focus_df_orig.copy()
        band_cols = []
        for lbl, cnt_col, area_a, area_b in band_specs:
            if cnt_col not in band_df.columns or area_a not in band_df.columns:
                continue
            area = band_df[area_a] if area_b is None else (band_df[area_a] - band_df[area_b])
            col_name = f"density_band_{lbl}"
            band_df[col_name] = band_df[cnt_col] / area
            band_df[col_name] = band_df[col_name].replace([np.inf, -np.inf], np.nan)
            band_cols.append((lbl, col_name))

        if band_cols:
            focus_disp_strat = [_display(s) for s in focus_strat]
            band_rename = {cn: lbl for lbl, cn in band_cols}
            band_rename.update({s: _display(s) for s in focus_strat})
            band_disp_df = band_df.rename(columns=band_rename)
            band_disp_cols = [lbl for lbl, _ in band_cols]
            fig, _ = plot_distributions_by_labels(
                band_disp_df,
                transform_columns=band_disp_cols,
                label_columns=focus_disp_strat,
                log_scale=True,
                transpose=True,
                title="Lymphocyte density by distance band — HER2, recurrence",
            )
            savefig(fig, out_dir / "radial_density_bands_scatter_boxplot_focus.png", dpi=150)


def run_ripley_radial_focus_combined(df: pd.DataFrame, data_desc: dict, out_dir: Path) -> None:
    from dcis_spatial.utils.plotting import plot_ripley_radial_focus_combined

    out_dir.mkdir(parents=True, exist_ok=True)
    strat_vars = [v for v in data_desc["models"]["stratification_variables"] if v in df.columns]
    if not strat_vars:
        return
    fig = plot_ripley_radial_focus_combined(df, data_desc, stratify_by=strat_vars)
    if fig.get_axes():
        savefig(fig, out_dir / "ripley_radial_focus_combined.png", dpi=150)
    else:
        plt.close(fig)
