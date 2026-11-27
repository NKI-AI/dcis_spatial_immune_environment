"""
Validates the pipeline's WSI/HistoPLUS-derived Besag's H(50) (and radial lymphocyte
density, and raw cell counts) against an independent modality: per-cell coordinates from
multiplex immunofluorescence (IMF). Exact agreement is not expected across modalities --
correlation/agreement is the meaningful signal here.

Contains:
- compute_imf_pairs()      per-patient WSI and IMF values
- summarize_imf_pairs()    their agreement summary
- compute_imf_h_summary()  both in one call

Orchestration only for the caller: this module returns a summary DataFrame; writing it to
disk happens in analysis.table_maker, matching the rest of the validation step.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from dcis_spatial.analysis.preprocessing import analysis_params, stage1_params, tissue_area_col
from dcis_spatial.spatial_stats import (
    coverage_areas_mm2,
    cross_k_unnorm,
    neighbour_counts,
)

H_COL = "H_stroma_Cancer cell_to_Lymphocytes_r50"
DENSITY_COL = "density_Lymphocytes_r0_to_250"
R = 50

PHENOTYPE_TO_CELL_TYPE = {
    "panCK+": 1,  # Cancer cell
    "CD20+": 2,  # Lymphocytes
    "CD3+_CD8-": 2,
    "CD3+_CD8+": 2,
    "CD3+_FOXP3+": 2,
}


def compute_imf_h_summary(df_caco: pd.DataFrame, data_desc: dict) -> pd.DataFrame | None:
    """Recompute Besag's H(50), radial lymphocyte density, and cell counts from raw IMF
    per-cell coordinates, and summarize agreement against the Stage 1 (WSI-derived) values.

    Returns a DataFrame indexed by metric with columns [median WSI, median IMF, Pearson R,
    Spearman rho], or None if imf_coords_tsv / tils_csv aren't configured or don't exist.
    """
    pairs = compute_imf_pairs(df_caco, data_desc)
    return None if pairs is None else summarize_imf_pairs(pairs, data_desc)


def compute_imf_pairs(df_caco: pd.DataFrame, data_desc: dict) -> pd.DataFrame | None:
    """One row per patient with both an H&E slide and IMF: the WSI values (`H_COL`,
    `DENSITY_COL`, `density_wsi_*`, `*_wsi`, and `case` if `df_caco` has it) next to the same
    statistics recomputed from the IMF cell coordinates (`H_imf`, `density_imf_*`, `*_imf`).
    None if imf_coords_tsv / tils_csv aren't configured or don't exist."""
    val = data_desc.get("validation", {})
    imf_coords_tsv = val.get("imf_coords_tsv")
    tils_csv = val.get("tils_csv")
    if not imf_coords_tsv or not tils_csv:
        return None
    if not Path(imf_coords_tsv).exists() or not Path(tils_csv).exists():
        return None

    df_caco = df_caco.copy()

    # Raw ingredients for the 0-50 / 50-100 lymphocyte density bands. The pipeline only ever
    # materializes cumulative 0-100/0-250 density columns (_compute_radial_density), so derive
    # the narrower bands here the same way: cumulative count / cumulative cancer-coverage area.
    count_r15 = "number_of_Lymphocytes_near_Cancer cell_at_r15"
    count_r15_50 = "number_of_Lymphocytes_near_Cancer cell_at_r15_to_r50"
    count_r50_100 = "number_of_Lymphocytes_near_Cancer cell_at_r50_to_r100"
    area_r50 = "cancer_coverage_area_r50_mm2"
    area_r100 = "cancer_coverage_area_r100_mm2"
    required = [
        H_COL,
        DENSITY_COL,
        "K_unnorm_Cancer cell_to_Lymphocytes_r50",
        "count_Cancer cell",
        "count_Lymphocytes",
        tissue_area_col(data_desc),
        count_r15,
        count_r15_50,
        count_r50_100,
        area_r50,
        area_r100,
    ]
    if any(c not in df_caco.columns for c in required):
        return None

    df_caco["density_wsi_r0_to_50"] = (df_caco[count_r15] + df_caco[count_r15_50]) / df_caco[
        area_r50
    ]
    df_caco["density_wsi_r50_to_100"] = df_caco[count_r50_100] / (
        df_caco[area_r100] - df_caco[area_r50]
    )

    df_cached = df_caco[
        [
            "ppid",
            H_COL,
            DENSITY_COL,
            "count_Cancer cell",
            "count_Lymphocytes",
            tissue_area_col(data_desc),
            "density_wsi_r0_to_50",
            "density_wsi_r50_to_100",
        ]
        + (["case"] if "case" in df_caco.columns else [])
    ].copy()
    df_cached["ppid"] = df_cached["ppid"].astype(str)
    df_cached = df_cached.rename(
        columns={
            "count_Cancer cell": "n_cancer_wsi",
            "count_Lymphocytes": "n_lymph_wsi",
            tissue_area_col(data_desc): "area_wsi_mm2",
        }
    )

    tils_meta = pd.read_csv(tils_csv)[["ppid", "t_number"]]
    tils_meta["ppid"] = tils_meta["ppid"].astype(str)
    ppid_to_tnum = df_cached.merge(tils_meta, on="ppid", how="inner")

    imf = pd.read_csv(imf_coords_tsv, sep="\t")
    # panCK+ (Cancer cell) restricted to DCIS region only -- HistoPLUS's "Cancer cell" class
    # is morphologically confined to duct tissue, but IMF panCK+ staining picks up scattered
    # epithelial-like signal in Stroma too, inflating the coverage-area bounding box.
    # Lymphocyte phenotypes keep DCIS + Stroma (immune infiltrate is expected in both);
    # "blank" (background/non-tissue) is dropped for both.
    is_cancer = imf["phenotype"] == "panCK+"
    is_lymph = imf["phenotype"].isin(["CD20+", "CD3+_CD8-", "CD3+_CD8+", "CD3+_FOXP3+"])
    keep = (is_cancer & (imf["analysisregion"] == "DCIS")) | (
        is_lymph & (imf["analysisregion"] != "blank")
    )
    imf = imf[keep]
    imf["cell_type"] = imf["phenotype"].map(PHENOTYPE_TO_CELL_TYPE)
    imf = imf.dropna(subset=["cell_type"])
    imf["cell_type"] = imf["cell_type"].astype(int)

    wanted_tnums = set(ppid_to_tnum["t_number"]) & set(imf["sample_id"])

    stage1 = stage1_params(data_desc)
    tissue_r = int(analysis_params(data_desc)["tissue_area_radius"])
    imf_rows = []
    for t_number, group in imf[imf["sample_id"].isin(wanted_tnums)].groupby("sample_id"):
        coords = group[["Xcenter", "Ycenter"]].to_numpy(dtype=float)
        cell_types = group["cell_type"].to_numpy()
        n_cancer = int((cell_types == 1).sum())
        n_lymph = int((cell_types == 2).sum())
        if n_cancer == 0 or n_lymph == 0:
            continue
        cancer_coords = coords[cell_types == 1]
        lymph_coords = coords[cell_types == 2]

        area_out = coverage_areas_mm2(
            coords[np.isin(cell_types, [1, 2])],
            [tissue_r],
            n_points=stage1.mc_points,
            seed=stage1.mc_seed,
            prefix="region",
        )
        k_out = cross_k_unnorm(cancer_coords, lymph_coords, [R])

        tissue_area_mm2 = area_out[f"region_area_r{tissue_r}_mm2"]
        k_unnorm = k_out["K_unnorm_Cancer cell_to_Lymphocytes_r50"]
        k_stroma = k_unnorm * tissue_area_mm2 * 1_000_000
        h_imf = np.sqrt(np.clip(k_stroma, 0, None) / np.pi) - R

        # Radial lymphocyte density around cancer cells: 0-50um and 50-100um bands, and the
        # models' cumulative 0-250um density.
        near = neighbour_counts(cancer_coords, lymph_coords, [50.0, 100.0, 250.0])
        count_le_50 = near["number_of_Lymphocytes_near_Cancer cell_at_r50"]
        count_le_100 = near["number_of_Lymphocytes_near_Cancer cell_at_r100"]
        count_le_250 = near["number_of_Lymphocytes_near_Cancer cell_at_r250"]

        cancer_area_out = coverage_areas_mm2(
            cancer_coords,
            [50, 100, 250],
            n_points=stage1.mc_points,
            seed=stage1.mc_seed,
            prefix="cancer_coverage",
        )
        cancer_area_r50 = cancer_area_out["cancer_coverage_area_r50_mm2"]
        cancer_area_r100 = cancer_area_out["cancer_coverage_area_r100_mm2"]
        cancer_area_r250 = cancer_area_out["cancer_coverage_area_r250_mm2"]

        density_imf_r0_to_50 = count_le_50 / cancer_area_r50 if cancer_area_r50 > 0 else np.nan
        density_imf_r50_to_100 = (
            (count_le_100 - count_le_50) / (cancer_area_r100 - cancer_area_r50)
            if cancer_area_r100 > cancer_area_r50
            else np.nan
        )

        imf_rows.append(
            {
                "t_number": t_number,
                "H_imf": h_imf,
                "n_cancer_imf": n_cancer,
                "n_lymph_imf": n_lymph,
                "area_imf_mm2": tissue_area_mm2,
                "density_imf_r0_to_50": density_imf_r0_to_50,
                "density_imf_r50_to_100": density_imf_r50_to_100,
                "density_imf_r0_to_250": count_le_250 / cancer_area_r250,
            }
        )

    if not imf_rows:
        return None

    df_imf = pd.DataFrame(imf_rows)
    df = ppid_to_tnum.merge(df_imf, on="t_number", how="inner")
    return None if df.empty else df


def summarize_imf_pairs(df: pd.DataFrame, data_desc: dict) -> pd.DataFrame:
    """Median WSI, median IMF, Pearson R and Spearman rho of each paired metric."""
    summary_rows = {}
    for label, wsi_col, imf_col in [
        ("H(50)", H_COL, "H_imf"),
        ("density 0-50um (/mm2)", "density_wsi_r0_to_50", "density_imf_r0_to_50"),
        ("density 50-100um (/mm2)", "density_wsi_r50_to_100", "density_imf_r50_to_100"),
        ("n_cancer", "n_cancer_wsi", "n_cancer_imf"),
        ("n_lymph", "n_lymph_wsi", "n_lymph_imf"),
        (
            f"area_r{int(analysis_params(data_desc)['tissue_area_radius'])} (mm2)",
            "area_wsi_mm2",
            "area_imf_mm2",
        ),
    ]:
        pair_df = df[[wsi_col, imf_col]].dropna()
        pearson_r, _ = pearsonr(pair_df[wsi_col], pair_df[imf_col])
        spearman_r, _ = spearmanr(pair_df[wsi_col], pair_df[imf_col])
        summary_rows[label] = {
            "median WSI": pair_df[wsi_col].median(),
            "median IMF": pair_df[imf_col].median(),
            "Pearson R": pearson_r,
            "Spearman rho": spearman_r,
        }
    return pd.DataFrame(summary_rows).T.round(3)
