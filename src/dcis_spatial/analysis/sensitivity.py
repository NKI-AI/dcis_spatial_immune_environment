"""Model comparison and sensitivity analyses of the main conditional logistic model.

Every analysis runs on exactly the main (complete) model's rows: complete cases for clinical +
H(50) + density, in sets that keep a case and a control. A sensitivity variable missing on any of
these rows is an error, not a silent drop. Continuous covariates z-scored, 0/1 kept, model-based
SE, C = in-set mean concordance (as everywhere). The sensitivity tables report OR (95% CI) only, no p-values: they show
whether the direction of the H(50) association is the same as in the main analysis.

Writes under `out_dir`:
  table_a_model_comparison.tex   clinical vs + H(50) / + density / complete: LRT, C in-sample
                                 and leave-one-set-out CV (bootstrap CIs), LOSO OR range
  radius_sensitivity.tex         H(r) for every `h_sensitivity_radii`, univariable and complete model
  area_definition.tex            H(50) with the tissue area |T| from every Stage 1 region radius
                                 (and the tissue mask, if `tissue_mask_areas_csv` is set)
  inhomogeneous.tex              homogeneous vs inhomogeneous H(50)
  forest_median_split.png        complete model with H(50) and density split at the median of all
                                 control-only patients with spatial data (incl. controls not in
                                 the model rows)
  vif.tex                        variance inflation factors, on the model rows and within sets
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from statsmodels.stats.outliers_influence import variance_inflation_factor

from dcis_spatial.analysis.preprocessing import (
    analysis_params,
    besag_h,
    require_h_col,
    stage1_params,
    tissue_area_col,
)
from dcis_spatial.utils.io import save_latex
from dcis_spatial.utils.plotting import plot_forest
from dcis_spatial.utils.prediction_models import (
    bootstrap_conditional_concordance,
    conditional_logistic_fit,
    fit_caco_model,
    significance_stars,
)

N_BOOT, BOOT_SEED = 1000, 3
H_HIGH, D_HIGH = "H50_high_vs_low_median", "density_high_vs_low_median"
VIF_NAMES = {
    "her2": "HER2",
    "grade_12vs3": "Grade 3 vs 1–2",
    "er": "ER",
    "H_stroma_Cancer cell_to_Lymphocytes_r50": "Besag's H(50)",
    "density_Lymphocytes_r0_to_250": "Lymphocyte density 0–250 µm",
}


def _or_ci(fit: dict, var: str) -> str:
    return f"{fit['or_vals'][var]:.2f} ({fit['or_lower'][var]:.2f}–{fit['or_upper'][var]:.2f})"


def complete_rows(cc: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """The rows a conditional logistic fit on `variables` uses: complete cases, in matched sets
    that keep a case and a control."""
    d = cc.dropna(subset=list(variables) + ["case"])
    ok = d.groupby("cacoset")["case"].agg(lambda x: x.sum() > 0 and (x == 0).sum() > 0)
    return d[d["cacoset"].isin(ok[ok].index)]


def lrt(llf: float, llf_nested: float, df: int) -> tuple[float, float]:
    stat = max(2.0 * (llf - llf_nested), 0.0)
    return stat, float(chi2.sf(stat, df))


def fit_on_rows(rows: pd.DataFrame, variables: list[str], what: str) -> dict:
    """`fit_caco_model` on exactly `rows`: a missing value, or any row or set the fit would
    drop, is an error."""
    missing = rows[variables].isna().any(axis=1)
    if missing.any():
        raise ValueError(
            f"{what}: {int(missing.sum())} of the main model's {len(rows)} rows "
            f"({rows.loc[missing, 'ppid'].nunique()} patients, e.g. "
            f"{sorted(rows.loc[missing, 'ppid'].unique())[:5]}) have no value for "
            f"{[v for v in variables if rows[v].isna().any()]}"
        )
    fit = fit_caco_model(rows, variables)
    used = fit["df_lp"]
    if len(used) != len(rows) or used["cacoset"].nunique() != rows["cacoset"].nunique():
        raise ValueError(
            f"{what}: fitted on {len(used)} rows / {used['cacoset'].nunique()} sets instead of "
            f"the main model's {len(rows)} / {rows['cacoset'].nunique()}"
        )
    return fit


def vif(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factor of each column of X (with an intercept)."""
    Xc = sm.add_constant(X, has_constant="add").to_numpy(float)
    return pd.Series(
        [variance_inflation_factor(Xc, i + 1) for i in range(X.shape[1])], index=X.columns
    )


def model_comparison_table(rows: pd.DataFrame, clin: list[str], h: str, dens: str) -> pd.DataFrame:
    """Table A. Every model is fitted on `rows` with one fixed z-scoring of the continuous
    covariates, and refitted leaving out each matched set in turn: the refits give the
    leave-one-set-out (CV) linear predictor and the LOSO OR range."""
    models = {
        "Clinical": clin,
        "Clinical + H(50)": clin + [h],
        "Clinical + density": clin + [dens],
        "Clinical + H(50) + density (complete model)": clin + [h, dens],
    }
    full = clin + [h, dens]
    d = rows.reset_index(drop=True)
    X = d[full].astype(float)
    cont = [v for v in full if not set(X[v].dropna().unique()) <= {0.0, 1.0}]
    X[cont] = (X[cont] - X[cont].mean()) / X[cont].std(ddof=0)
    X[["cacoset", "case"]] = d[["cacoset", "case"]]
    sets = pd.unique(d["cacoset"])

    def c_ci(lp: np.ndarray) -> str:
        c, lo, hi = bootstrap_conditional_concordance(
            d.assign(_lp_=lp), "_lp_", "cacoset", "case", n_bootstrap=N_BOOT, seed=BOOT_SEED
        )
        return f"{c:.3f} ({lo:.3f}–{hi:.3f})"

    out, llf0 = [], None
    for name, v in models.items():
        fit = conditional_logistic_fit(X, v, "cacoset", "case", standardize=False)
        lp_cv = np.full(len(d), np.nan)
        loo = []
        for s in sets:
            test = (d["cacoset"] == s).to_numpy()
            r = conditional_logistic_fit(X[~test], v, "cacoset", "case", standardize=False)
            lp_cv[test] = X.loc[test, v].to_numpy() @ r["betas"].to_numpy()
            loo.append(r["betas"])
        loo = pd.DataFrame(loo)
        row = {"LRT $\\chi^2$ (df)": "", "$p$": ""}
        if llf0 is None:
            llf0 = fit["llf"]
        else:
            stat, p = lrt(fit["llf"], llf0, len(v) - len(clin))
            row = {
                "LRT $\\chi^2$ (df)": f"{stat:.2f} ({len(v) - len(clin)})",
                "$p$": f"{p:.3f} {significance_stars(p)}".rstrip(),
            }
        row["C in-sample (95% CI)"] = c_ci(fit["linear_predictor"])
        row["C leave-one-set-out CV (95% CI)"] = c_ci(lp_cv)
        for var, lab in [(h, "OR H(50) (LOSO range)"), (dens, "OR density (LOSO range)")]:
            row[lab] = ""
            if var in v:
                o = np.exp(loo[var])
                row[lab] = f"{np.exp(fit['betas'][var]):.2f} ({o.min():.2f}–{o.max():.2f})"
        out.append(row)
    return pd.DataFrame(out, index=pd.Index(list(models), name="Model"))


def radius_sensitivity_table(
    rows: pd.DataFrame, cfg: dict, out_dir: Path, adjust: list[str] | None = None
) -> None:
    """`radius_sensitivity.tex`: OR (95% CI) of H(r) for every `h_sensitivity_radii` on `rows`,
    univariable and (if `adjust` is given) adjusted for `adjust`."""
    print("  Radius sensitivity...")
    radii = analysis_params(cfg)["h_sensitivity_radii"]
    h_cols = {r: require_h_col(rows, r) for r in radii}
    cols = {
        "Univariable OR (95% CI)": [
            _or_ci(fit_on_rows(rows, [c], f"radius {r}, univariable"), c) for r, c in h_cols.items()
        ]
    }
    if adjust:
        cols["Multivariable OR (95% CI)"] = [
            _or_ci(fit_on_rows(rows, adjust + [c], f"radius {r}, multivariable"), c)
            for r, c in h_cols.items()
        ]
    out_dir.mkdir(parents=True, exist_ok=True)
    save_latex(
        pd.DataFrame(cols, index=pd.Index([str(r) for r in radii], name="Radius (µm)")),
        out_dir / "radius_sensitivity.tex",
        column_format="l" + "r" * len(cols),
    )


def run_sensitivity(
    cc_full: pd.DataFrame, df_patients: pd.DataFrame, cfg: dict, out_dir: Path
) -> None:
    from dcis_spatial.analysis.casecontrol import _n_subtitle

    clin = (
        cfg.get("casecontrol", {}).get("baseline_variables") or cfg["models"]["baseline_variables"]
    )
    h = require_h_col(cc_full, 50)
    spatial = cfg["models"]["independent_variables"]
    if len(spatial) != 2 or h not in spatial:
        raise ValueError(
            f"the sensitivity analyses need models.independent_variables = [{h!r}, one lymphocyte "
            f"density]; got {spatial}"
        )
    dens = next(v for v in spatial if v != h)
    full = clin + [h, dens]
    rows = complete_rows(cc_full, full).copy()
    print(
        f"  Main model rows: {rows['cacoset'].nunique()} sets, {int(rows['case'].sum())} cases, "
        f"{int((rows['case'] == 0).sum())} control memberships "
        f"({len(cc_full) - len(rows)} rows / {cc_full['cacoset'].nunique() - rows['cacoset'].nunique()} "
        "sets of the matched data dropped for missing values)"
    )
    p1 = stage1_params(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("  Table A: model comparison (leave-one-set-out refits)...")
    save_latex(
        model_comparison_table(rows, clin, h, dens),
        out_dir / "table_a_model_comparison.tex",
        column_format="lrrrrrr",
    )

    radius_sensitivity_table(rows, cfg, out_dir, adjust=clin + [dens])

    print("  Tissue-area definition...")
    k_col = h.replace("H_stroma_", "K_unnorm_")
    main_area = tissue_area_col(cfg)
    areas = {}
    for r in p1.tissue_radii:
        col = f"region_area_r{int(r)}_mm2"
        if col not in rows.columns:
            raise ValueError(f"Stage 1 output has no {col} although params.json lists r = {r}")
        areas[f"r = {int(r)} µm" + (" (main)" if col == main_area else "")] = rows[col]
    mask_csv = cfg.get("tissue_mask_areas_csv")
    if mask_csv:
        mask = pd.read_csv(mask_csv, float_precision="round_trip")
        dup = mask["ppid"][mask["ppid"].duplicated()].unique()
        if len(dup):
            raise ValueError(f"{mask_csv}: duplicated ppid {sorted(dup)[:5]}")
        areas["Tissue mask"] = rows["ppid"].map(mask.set_index("ppid")["mask_size_mm2"])
    area_rows = {}
    for label, area in areas.items():
        rows["_h_"] = besag_h(rows[k_col], area, 50)
        fit = fit_on_rows(rows, clin + ["_h_", dens], f"tissue area {label}")
        area_rows[label] = _or_ci(fit, "_h_")
    rows = rows.drop(columns="_h_")
    save_latex(
        pd.DataFrame(
            {"Multivariable OR H(50) (95% CI)": area_rows.values()},
            index=pd.Index(list(area_rows), name="Tissue area definition"),
        ),
        out_dir / "area_definition.tex",
        column_format="lr",
    )

    print("  Inhomogeneous H(50)...")
    h_inhom = f"H_inhom_s{int(p1.inhom_sigma)}_Cancer cell_to_Lymphocytes_r{int(p1.inhom_radius)}"
    if h_inhom not in rows.columns:
        raise ValueError(f"no {h_inhom}: the Stage 1 output lacks its K_inhom column")
    inhom = {}
    for label, col in [
        ("Homogeneous (main)", h),
        (f"Inhomogeneous, $\\sigma$ = {int(p1.inhom_sigma)} µm", h_inhom),
    ]:
        fit = fit_on_rows(rows, clin + [col, dens], f"inhomogeneous ({col})")
        inhom[label] = {
            "Multivariable OR H(50) (95% CI)": _or_ci(fit, col),
            "Multivariable OR density (95% CI)": _or_ci(fit, dens),
        }
    save_latex(
        pd.DataFrame.from_dict(inhom, orient="index").rename_axis("H(50)"),
        out_dir / "inhomogeneous.tex",
        column_format="lrr",
    )

    print("  Median split of H(50) and density...")
    # Cut points: the median over ALL unique control-only patients with spatial data in the
    # patient table (df_patients, case == 0), which includes controls not in the model rows;
    # high = at or above it. The model itself runs on the main model's rows only. A missing value
    # stays missing (and fit_on_rows rejects it), it never becomes "low".
    controls = df_patients[df_patients["case"] == 0]
    rows_m = rows.copy()
    for var, ind in [(h, H_HIGH), (dens, D_HIGH)]:
        rows_m[ind] = (
            (rows_m[var] >= controls[var].median()).astype(float).where(rows_m[var].notna())
        )
    fit = fit_on_rows(rows_m, clin + [H_HIGH, D_HIGH], "median split")
    fit["p_values"] = fit["pvalues"]  # styled exactly as the main forest plot
    plot_forest(
        fit,
        title="Conditional Logistic Regression",
        out_path=out_dir / "forest_median_split.png",
        subtitle=_n_subtitle(fit["df_lp"]),
    )

    print("  Variance inflation factors...")
    X = rows[full].astype(float)
    within = X - X.groupby(rows["cacoset"]).transform("mean")
    vifs = pd.DataFrame({"VIF (model rows)": vif(X), "VIF (within matched sets)": vif(within)})
    vifs.index = pd.Index([VIF_NAMES.get(c, c) for c in vifs.index], name="Covariate")
    save_latex(vifs.round(2).map(lambda v: f"{v:.2f}"), out_dir / "vif.tex", column_format="lrr")
