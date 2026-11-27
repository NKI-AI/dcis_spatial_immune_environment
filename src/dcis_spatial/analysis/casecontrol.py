"""Conditional logistic regression on the matched case-control design.

Fits the paper's models (baseline, full, likelihood-ratio tests, univariate and H-radius
sensitivity models; model comparison and sensitivity analyses in `analysis.sensitivity`) and
writes their tables and forest plots under the `conditional_logistic/` output directory.
"""

from pathlib import Path

import pandas as pd
from scipy.stats import chi2

from dcis_spatial.analysis.preprocessing import (
    _slug,
    analysis_params,
    prepare_casecontrol_data,
    require_h_col,
)
from dcis_spatial.analysis.sensitivity import radius_sensitivity_table, run_sensitivity
from dcis_spatial.analysis.table_maker import (
    _build_coef_df,
    _build_lrt_df,
    _build_model_fit_df,
    _build_table1,
    _format_ci,
    _model_fit_row,
    _write_coef_csv,
    _write_model_fit_table,
    _write_summary_table,
    _write_univariate_table,
)
from dcis_spatial.utils.io import save_latex, save_table
from dcis_spatial.utils.plotting import (
    plot_concordance_vs_radius,
    plot_forest,
    plot_h_radius_sensitivity_or,
    plot_lp_by_status,
)
from dcis_spatial.utils.prediction_models import fit_caco_model

TABLE1_NOTE = (
    "Restricted to CaCo-matched patients for whom spatial statistics were "
    "computed (patients listed in the case-control design without any spatial "
    "data are excluded; missing individual clinical variables are shown as "
    "'Missing' rather than excluding a patient). Each patient is counted under "
    "exactly one role; a patient sampled as a control for one case but who is "
    "a case in their own matched set is counted as a case."
)


def _n_subtitle(df_lp: pd.DataFrame) -> str:
    """Case and control counts of a fitted model's rows (matched-set memberships)."""
    return f"{int((df_lp['case'] == 1).sum())} cases, {int((df_lp['case'] == 0).sum())} controls"


def fit_model(
    df: pd.DataFrame,
    variables: list[str],
    out_dir: Path,
    title: str,
    spatial_vars: list[str],
) -> dict:
    """Fit one conditional logistic model and write to `out_dir`: coefficients (csv/md/tex,
    the tex grouped into baseline and `spatial_vars` rows), model_fit (csv/md), forest_plot.png
    and lp_by_status.png."""
    fit = fit_caco_model(df, variables)
    fit["p_values"] = fit["pvalues"]
    _write_coef_csv(fit, out_dir / "coefficients.csv")
    save_latex(
        _build_coef_df(fit, spatial_vars),
        out_dir / "coefficients.tex",
        column_format="lrrrr",
        show_group_titles=False,
    )
    _write_model_fit_table(fit, fit["df_lp"], out_dir / "model_fit")
    print(
        f"      {title}: C = {_format_ci(fit['concordance'], fit['conc_lower'], fit['conc_upper'])}"
    )
    plot_forest(
        fit, title=title, out_path=out_dir / "forest_plot.png", subtitle=_n_subtitle(fit["df_lp"])
    )
    plot_lp_by_status(fit["df_lp"], "case", out_dir / "lp_by_status.png")
    return fit


def fit_univariate(df: pd.DataFrame, variables: list[str]) -> dict:
    """One single-variable model per variable, collected into one forest-plot-ready dict."""
    fits = {var: fit_caco_model(df, [var]) for var in variables}
    series = {
        key: pd.Series([fits[v][key].values[0] for v in variables], index=variables)
        for key in ("or_vals", "or_lower", "or_upper", "pvalues")
    }
    return {"input_variables": list(variables), **series, "p_values": series["pvalues"]}


def _lrt_row(label: str, llf: float, llf_nested: float) -> dict:
    stat = max(2.0 * (llf - llf_nested), 0.0)
    return {"variable": label, "lrt": stat, "df": 1, "p_value": float(chi2.sf(stat, 1))}


def likelihood_ratio_tests(
    cc: pd.DataFrame,
    baseline_vars: list[str],
    spatial_vars: list[str],
    baseline_fit: dict,
    out_dir: Path,
) -> dict[str, dict]:
    """Baseline + one spatial variable vs baseline, for each spatial variable."""
    print("  Likelihood-ratio tests for spatial variables...")
    fits, rows = {}, []
    for var in spatial_vars:
        fits[var] = fit_model(
            cc,
            baseline_vars + [var],
            out_dir / "lrt" / _slug(var),
            f"Conditional logistic — baseline + {var}",
            [var],
        )
        rows.append(_lrt_row(var, fits[var]["llf"], baseline_fit["llf"]))
    save_table(pd.DataFrame(rows), out_dir / "lrt_spatial_variables")
    save_latex(_build_lrt_df(rows), out_dir / "table_a_lrt_full.tex", column_format="lrrr")
    return fits


def run_univariate(
    cc_all: pd.DataFrame | None,
    cc_matched: pd.DataFrame,
    forest_vars: list[str],
    spatial_vars: list[str],
    cfg: dict,
    out_dir: Path,
) -> dict:
    """Univariable models: each spatial variable on all matched rows `cc_all` (`univariate/`;
    skipped if None), H(r) for
    every `h_sensitivity_radii` on the main model's rows (`univariate/`, radius table and plots),
    and the univariable forest plot of `forest_vars` on the main model's rows
    (`univariate_forest/`). Returns the fits by label."""
    uv_dir, sg_dir = out_dir / "univariate", out_dir / "univariate_forest"
    print("  Univariate spatial analyses...")
    uv_fits = {}
    for var in spatial_vars if cc_all is not None else []:
        label = f"univariate_{_slug(var)}"
        uv_fits[label] = fit_model(cc_all, [var], uv_dir / label, label, [var])
    radius_rows = []
    for r in analysis_params(cfg)["h_sensitivity_radii"]:
        label, col = f"univariate_H{r}", require_h_col(cc_matched, r)
        fit = fit_model(cc_matched, [col], uv_dir / label, label, [col])
        uv_fits[label] = fit
        radius_rows.append(
            {
                "radius": r,
                "cutoff": "full",
                "concordance": fit["concordance"],
                "conc_lower": fit["conc_lower"],
                "conc_upper": fit["conc_upper"],
                "OR": fit["or_vals"].values[0],
                "OR_lower_95": fit["or_lower"].values[0],
                "OR_upper_95": fit["or_upper"].values[0],
            }
        )
    save_table(pd.DataFrame(radius_rows), out_dir / "supplementary_table_radii")
    plot_concordance_vs_radius(radius_rows, uv_dir / "H_radii_concordance.png")
    plot_h_radius_sensitivity_or(radius_rows, uv_dir / "H_radii_sensitivity_or.png")

    print("  Univariate forest plots...")
    uv_matched = fit_univariate(cc_matched, forest_vars)
    _write_univariate_table(uv_matched, sg_dir / "forest_univariate_full")
    plot_forest(
        uv_matched,
        title="Conditional logistic regression — Univariate (full follow-up)",
        out_path=sg_dir / "forest_univariate_full.png",
        subtitle=_n_subtitle(cc_matched),
    )
    return uv_fits


def run_casecontrol_public(cc: pd.DataFrame, cfg: dict, out_dir: Path) -> None:
    """The univariable analysis from the public data file (`public_data`): `cc` holds exactly
    the main model's rows, without clinical data, so all univariable models run on them."""
    spatial_vars = cfg["models"]["independent_variables"]
    print(
        f"  Public data: {cc['cacoset'].nunique()} matched sets, {int(cc['case'].sum())} cases, "
        f"{int((cc['case'] == 0).sum())} control memberships"
    )
    # The per-variable models on all matched rows (`univariate_<variable>`, 214 sets in the full
    # pipeline) need rows the public file does not hold, so they are skipped.
    uv_fits = run_univariate(None, cc, spatial_vars, spatial_vars, cfg, out_dir)
    radius_sensitivity_table(cc, cfg, out_dir / "sensitivity")
    _write_summary_table(uv_fits, out_dir)
    print(f"  Caco analysis (univariable only) complete → {out_dir}")


def run_casecontrol(
    df_patients: pd.DataFrame, caco_df: pd.DataFrame, cfg: dict, out_dir: Path
) -> None:
    casecontrol_cfg = cfg.get("casecontrol", {})
    baseline_vars = casecontrol_cfg.get("baseline_variables") or cfg["models"]["baseline_variables"]
    spatial_vars = cfg["models"]["independent_variables"]
    full_vars = baseline_vars + spatial_vars
    mv_dir = out_dir / "multivariate"

    print("  Preparing matched case-control dataset...")
    cc_full = prepare_casecontrol_data(df_patients, caco_df)

    print("  Fitting multivariate conditional logistic models...")
    baseline = fit_model(
        cc_full,
        baseline_vars,
        mv_dir / "baseline_full",
        "Conditional Logistic Regression (baseline)",
        spatial_vars,
    )
    full = fit_model(
        cc_full, full_vars, mv_dir / "full_full", "Conditional Logistic Regression", spatial_vars
    )
    # Rows used by the full model: the univariate forest plot and the H-radius sensitivity
    # analysis are fitted on these, so they are comparable with it.
    cc_matched = full["df_lp"]

    save_latex(
        _build_model_fit_df(
            [
                _model_fit_row("Baseline (full follow-up)", baseline),
                _model_fit_row("Full model (full follow-up)", full),
            ]
        ),
        mv_dir / "table_a_model_fit.tex",
        column_format="lrr",
    )

    likelihood_ratio_tests(cc_full, baseline_vars, spatial_vars, baseline, mv_dir)
    run_sensitivity(cc_full, df_patients, cfg, out_dir / "sensitivity")

    uv_fits = run_univariate(cc_full, cc_matched, full_vars, spatial_vars, cfg, out_dir)

    print("  Building tables...")
    _write_summary_table({"baseline_full": baseline, "full_full": full, **uv_fits}, out_dir)
    table1 = _build_table1(df_patients, cfg)
    save_table(table1, out_dir / "table1")
    save_latex(table1, out_dir / "table1.tex", notes=TABLE1_NOTE)

    summary_lines = [
        "Case-control data preparation summary",
        "=" * 50,
        f"Full follow-up : {cc_full['cacoset'].nunique()} matched sets, "
        f"{(cc_full['case'] == 1).sum()} cases, "
        f"{(cc_full['case'] == 0).sum()} control memberships",
    ]
    (out_dir / "data_prep_summary.txt").write_text("\n".join(summary_lines))
    print(f"  Caco analysis complete → {out_dir}")
