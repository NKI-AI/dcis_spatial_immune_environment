"""Utilities for exporting pipeline outputs to external-tool layouts."""

import shutil
from pathlib import Path

# (overleaf subfolder, overleaf filename, source path relative to run_out)
# results/     = main text
# supplement/  = appendix
_OVERLEAF_MAP: list[tuple[str, str, str]] = [
    # ---- results/ (main text) ----
    (
        "results",
        "table1.tex",
        "conditional_logistic/table1.tex",
    ),
    (
        "results",
        "cell_density_focus.png",
        "nki_89_05/cell_density/cell_density_scatter_boxplot_focus.png",
    ),
    (
        "results",
        "ripley_radial_focus_combined.png",
        "nki_89_05/combined/ripley_radial_focus_combined.png",
    ),
    (
        "results",
        "forest_plot_full_model.png",
        "conditional_logistic/multivariate/full_full/forest_plot.png",
    ),
    # ---- supplement/ (appendix) ----
    (
        "supplement",
        "variable_correlations.png",
        "nki_89_05/descriptive/variable_correlations.png",
    ),
    (
        "supplement",
        "lymphocyte_validation_correlations.png",
        "nki_89_05/validation/lymphocyte_count_correlations.png",
    ),
    (
        "supplement",
        "cancer_validation_correlations.png",
        "nki_89_05/validation/cancer_count_correlations.png",
    ),
    (
        "supplement",
        "validation_correlations.tex",
        "nki_89_05/validation/validation_correlations.tex",
    ),
    (
        "supplement",
        "cumulative_density.png",
        "nki_89_05/radial_density/density_r0_to_250_stratified.png",
    ),
    (
        "supplement",
        "forest_plot_baseline_model.png",
        "conditional_logistic/multivariate/baseline_full/forest_plot.png",
    ),
    (
        "supplement",
        "table_a_model_comparison.tex",
        "conditional_logistic/sensitivity/table_a_model_comparison.tex",
    ),
    (
        "supplement",
        "forest_univariate_full.png",
        "conditional_logistic/univariate_forest/forest_univariate_full.png",
    ),
    (
        "supplement",
        "besag_h_imf_summary.tex",
        "nki_89_05/validation/besag_h_imf_summary.tex",
    ),
    (
        "supplement",
        "imf_vs_he_scatter.png",
        "nki_89_05/validation/imf_vs_he_scatter.png",
    ),
    (
        "supplement",
        "h_radius_sensitivity.tex",
        "conditional_logistic/sensitivity/radius_sensitivity.tex",
    ),
    (
        "supplement",
        "area_definition_sensitivity.tex",
        "conditional_logistic/sensitivity/area_definition.tex",
    ),
    (
        "supplement",
        "inhomogeneous_h_sensitivity.tex",
        "conditional_logistic/sensitivity/inhomogeneous.tex",
    ),
    (
        "supplement",
        "forest_plot_median_split.png",
        "conditional_logistic/sensitivity/forest_median_split.png",
    ),
    (
        "supplement",
        "vif.tex",
        "conditional_logistic/sensitivity/vif.tex",
    ),
]


def export_overleaf_assets(run_out: Path) -> None:
    """Copy outputs into assets/ matching the Overleaf project layout."""
    assets_root = run_out / "assets"
    for subfolder in {"results", "supplement"}:
        (assets_root / subfolder).mkdir(parents=True, exist_ok=True)

    copied, skipped = 0, 0
    for subfolder, dest_name, src_rel in _OVERLEAF_MAP:
        src = run_out / src_rel
        if not src.exists():
            print(f"  [assets] skip (not found): {src_rel}")
            skipped += 1
            continue
        shutil.copy2(src, assets_root / subfolder / dest_name)
        copied += 1

    print(f"\nOverleaf assets exported to: {assets_root}")
    print(f"  {copied} files copied, {skipped} skipped")
