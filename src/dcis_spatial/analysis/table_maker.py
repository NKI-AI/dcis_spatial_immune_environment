"""
Table-building for DCIS spatial cell statistics analysis.

Every table in the codebase is built here: a `_build_*_df` function turns business-logic
inputs (fit results, raw stats) into a plain, pre-formatted DataFrame, and a paired
`_write_*` function persists it via `utils.io` (`save_table` for csv+md, `save_latex` for
the LaTeX tabular). `utils.io` is the only module that actually writes a table to disk.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from dcis_spatial.analysis.labels import display as _display
from dcis_spatial.analysis.labels import table_display as _table_display
from dcis_spatial.utils.io import save_csv, save_latex, save_md, save_table


def _format_ci(val: float, lo: float, hi: float, decimals: int = 3) -> str:
    fmt = f"{{:.{decimals}f}}"
    return f"{fmt.format(val)} [{fmt.format(lo)}–{fmt.format(hi)}]"


def _write_coef_csv(fit_result: dict, path: Path) -> None:
    coef_df = pd.DataFrame(
        {
            "OR": fit_result["or_vals"].values,
            "OR_lower_95": fit_result["or_lower"].values,
            "OR_upper_95": fit_result["or_upper"].values,
            "beta": fit_result["betas"].values,
            "se": fit_result["ses"].values,
            "pvalue": fit_result["pvalues"].values,
        },
        index=[_display(v) for v in fit_result["input_variables"]],
    )
    save_csv(coef_df, path)
    save_md(coef_df, path.with_suffix(".md"))


def _write_univariate_table(uv: dict, base_path: Path) -> None:
    """Odds ratios of a set of single-variable models (as drawn in a univariate forest plot)."""
    df = pd.DataFrame(
        {
            "OR": uv["or_vals"].values,
            "OR_lower_95": uv["or_lower"].values,
            "OR_upper_95": uv["or_upper"].values,
            "pvalue": uv["pvalues"].values,
        },
        index=[_display(v) for v in uv["input_variables"]],
    )
    save_table(df, base_path)


def _build_coef_df(fit_result: dict, spatial_vars: list[str]) -> pd.DataFrame:
    """Coefficient table rows, grouped (baseline | spatial) for `save_latex`."""
    from dcis_spatial.utils.prediction_models import significance_stars

    rows = []
    index = []
    for idx, var in enumerate(fit_result["input_variables"]):
        p = fit_result["pvalues"].values[idx]
        rows.append(
            {
                "OR": f"{fit_result['or_vals'].values[idx]:.3f}",
                "OR 95% CI": (
                    f"{fit_result['or_lower'].values[idx]:.3f}"
                    f"--{fit_result['or_upper'].values[idx]:.3f}"
                ),
                r"$\beta$ (SE)": f"{fit_result['betas'].values[idx]:.3f} ({fit_result['ses'].values[idx]:.3f})",
                "$p$": f"{p:.3f} {significance_stars(p)}".rstrip(),
            }
        )
        group = "spatial" if var in spatial_vars else "baseline"
        index.append((group, _display(var)))
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index, names=[None, "Variable"]))


def _build_lrt_df(rows: list[dict]) -> pd.DataFrame:
    """Likelihood-ratio test rows (baseline vs baseline+1 spatial var) for `save_latex`."""
    from dcis_spatial.utils.prediction_models import significance_stars

    data: dict[str, list[str]] = {}
    data[r"LRT $\chi^2$"] = [f"{row['lrt']:.3f}" for row in rows]
    data["df"] = [str(row["df"]) for row in rows]
    data["$p$"] = [
        f"{row['p_value']:.3f} {significance_stars(row['p_value'])}".rstrip() for row in rows
    ]
    index = [_table_display(row["variable"]) for row in rows]
    return pd.DataFrame(data, index=pd.Index(index, name="Variable"))


def _model_fit_row(label: str, fit_result: dict) -> dict:
    """Build one row (label, log-likelihood, McFadden's R^2) for a model-fit comparison table."""
    return {
        "label": label,
        "llf": fit_result.get("llf", float("nan")),
        "mcfadden_r2": fit_result.get("mcfadden_r2", float("nan")),
    }


def _build_model_fit_df(rows: list[dict]) -> pd.DataFrame:
    """Model-fit comparison rows (from `_model_fit_row`) for `save_latex`."""
    data = {
        "Log-likelihood": [f"{row['llf']:.2f}" for row in rows],
        "McFadden's $R^2$": [f"{row['mcfadden_r2']:.3f}" for row in rows],
    }
    return pd.DataFrame(data, index=pd.Index([row["label"] for row in rows], name="Model"))


def _write_model_fit_table(fit_result: dict, df_lp: pd.DataFrame, base_path: Path) -> None:
    """Write model fit metrics for conditional logistic regression."""
    from sklearn.metrics import brier_score_loss

    valid = df_lp[["_lp_", "case", "cacoset"]].dropna().reset_index(drop=True)

    conc_str = _format_ci(
        fit_result["concordance"], fit_result["conc_lower"], fit_result["conc_upper"]
    )

    # Brier using within-set softmax (proper conditional model probabilities)
    brier_ws = np.nan
    try:
        probs = np.zeros(len(valid))
        for _, grp in valid.groupby("cacoset"):
            lp_g = grp["_lp_"].values - grp["_lp_"].values.max()
            exp_g = np.exp(lp_g)
            probs[grp.index] = exp_g / exp_g.sum()
        brier_ws = float(brier_score_loss(valid["case"].values, probs))
    except Exception:
        pass

    mcfadden = fit_result.get("mcfadden_r2", float("nan"))

    rows = {
        "Conditional concordance [95% CI]": conc_str,
        "Brier (within-set softmax)": f"{brier_ws:.3f}" if not np.isnan(brier_ws) else "—",
        "McFadden's R²": f"{mcfadden:.3f}" if not np.isnan(mcfadden) else "—",
        "Log-likelihood": f"{fit_result.get('llf', float('nan')):.3f}",
        "AIC": f"{fit_result.get('aic', float('nan')):.3f}",
        "N observations": str(fit_result.get("nobs", "—")),
    }
    save_table(pd.DataFrame({"Value": rows}), base_path)


def _write_summary_table(
    all_results: dict,
    out_dir: Path,
) -> None:
    rows = []
    for label, fit in all_results.items():
        rows.append(
            {
                "Analysis": label,
                "Variables": ", ".join(_display(v) for v in fit.get("input_variables", [])),
                "Concordance [95% CI]": _format_ci(
                    fit["concordance"], fit["conc_lower"], fit["conc_upper"]
                ),
            }
        )
    summary_df = pd.DataFrame(rows).set_index("Analysis")
    save_table(summary_df, out_dir / "summary_table")
    save_latex(summary_df, out_dir / "summary_table.tex")


def _build_table1(
    df_patients: pd.DataFrame,
    data_desc_nki: dict,
) -> pd.DataFrame:
    def _med_iqr(series):
        s = series.dropna()
        return (
            f"{s.median():.1f} ({s.quantile(0.25):.1f}–{s.quantile(0.75):.1f})" if len(s) else "—"
        )

    def _pct(n, total):
        return f"{n} ({100 * n / total:.1f}%)" if total > 0 else "—"

    # One row per patient already (df_patients); no completeness filter or
    # dedup needed here. Missing clinical variables are shown as their own
    # "Missing" row below (a raw count, not a percentage) rather than
    # excluding the patient; Positive/Negative/Grade percentages are of
    # non-missing patients only.
    cases = df_patients[df_patients["case"] == 1]
    controls = df_patients[df_patients["case"] == 0]
    groups = [cases, controls]

    def _col(grp, col, val=1):
        return (grp[col] == val).sum() if col in grp.columns else None

    def _binary_breakdown(group_name: str, col: str, pos_label: str, neg_label: str) -> list:
        """(group, sub-label, values) rows: positive / negative / missing for a 0/1 status column."""
        breakdown = []
        for status, val in [(pos_label, 1), (neg_label, 0)]:
            breakdown.append(
                (
                    group_name,
                    status,
                    [
                        _pct(_col(grp, col, val=val), grp[col].notna().sum())
                        if col in grp.columns and len(grp)
                        else "—"
                        for grp in groups
                    ],
                )
            )
        breakdown.append(
            (
                group_name,
                "Missing",
                [
                    str(grp[col].isna().sum()) if col in grp.columns and len(grp) else "—"
                    for grp in groups
                ],
            )
        )
        return breakdown

    def _days_to_months(duration_col: str | None, grp: pd.DataFrame) -> str:
        if not duration_col or duration_col not in grp.columns or not len(grp):
            return "—"
        fu = grp[duration_col]
        if "day" in duration_col.lower():
            fu = fu / 30.4375
        return _med_iqr(fu)

    rows: list[tuple[str, str, list]] = [
        ("", "N", [len(cases), len(controls)]),
        (
            "",
            "Age at diagnosis — median (IQR)",
            [
                _med_iqr(cases["age_diagnose"]) if "age_diagnose" in cases.columns else "—",
                _med_iqr(controls["age_diagnose"]) if "age_diagnose" in controls.columns else "—",
            ],
        ),
    ]
    rows += _binary_breakdown("HER2", "her2", "Positive", "Negative")
    rows += _binary_breakdown("ER", "er", "Positive", "Negative")

    grade_col = "grade"
    if any(grade_col in grp.columns for grp in groups):
        for g in [1, 2, 3]:
            rows.append(
                (
                    "Grade",
                    str(g),
                    [
                        _pct(_col(grp, grade_col, val=g), grp[grade_col].notna().sum())
                        if len(grp)
                        else "—"
                        for grp in groups
                    ],
                )
            )
        rows.append(
            (
                "Grade",
                "Missing",
                [
                    str(grp[grade_col].isna().sum())
                    if grade_col in grp.columns and len(grp)
                    else "—"
                    for grp in groups
                ],
            )
        )

    nki_dur = data_desc_nki["outcomes"]["duration_variable"]
    rows.append(
        (
            "",
            "Follow-up (months) — median (IQR)",
            [_days_to_months(nki_dur, cases), _days_to_months(nki_dur, controls)],
        )
    )

    # No "Events (recurrence)" row: cases are recurrence-confirmed by
    # construction (N above already reflects that).

    index = pd.MultiIndex.from_tuples(
        [(g, lbl) for g, lbl, _ in rows], names=["Group", "Characteristic"]
    )
    return pd.DataFrame(
        [vals for _, _, vals in rows], index=index, columns=["NKI cases", "NKI controls"]
    )


def _build_cohort_df(
    rows: list[tuple[str, str]], section_breaks: dict[str, str], value_col: str
) -> pd.DataFrame:
    """Cohort-characteristics rows, grouped by section_breaks (sparse: a key only starts
    a new section if it's listed; later rows inherit the current section) for `save_latex`.
    """
    index = []
    values = []
    current_section = ""
    for key, val in rows:
        stripped = key.strip()
        section = section_breaks.get(stripped)
        if section:
            current_section = section
        indent = r"\qquad " if key.startswith("  ") else r"\quad "
        index.append((current_section, indent + stripped))
        values.append(val)
    return pd.DataFrame(
        {value_col: values},
        index=pd.MultiIndex.from_tuples(index, names=[None, "Characteristic"]),
    )


def _write_cohort_table(
    rows: list[tuple[str, str]], section_breaks: dict[str, str], value_col: str, path: Path
) -> None:
    save_latex(_build_cohort_df(rows, section_breaks, value_col), path, column_format="lr")


def _build_validation_df(
    tils: pd.DataFrame, pairs: list[tuple[str, str, str, str, str]]
) -> pd.DataFrame:
    """Pearson-correlation and ICC(2,1) validation rows (our measure vs. external measure),
    grouped by cell type, for `save_latex`. pairs: (our_col, ext_col, our_label, ext_label,
    section)."""
    from dcis_spatial.utils.prediction_models import _icc_a1, _pearson_ci

    rows = []
    index = []
    for our_col, ext_col, our_lbl, ext_lbl, section in pairs:
        if our_col not in tils.columns or ext_col not in tils.columns:
            continue
        r, lo, hi, p, _n = _pearson_ci(tils[our_col], tils[ext_col])
        if pd.isna(r):
            continue
        r_str = f"{r:.2f} ({lo:.2f}--{hi:.2f})"
        p_str = "<0.001" if p < 0.001 else f"{p:.3f}"
        # ICC(2,1) is absolute-agreement -- only meaningful when both measures are on
        # comparable scales (raw count vs IMF count-like fraction). Pathologist TIL score
        # (0-80) and our density measure are on structurally different scales from either
        # count, so ICC there would be near-zero regardless of true agreement; Pearson ρ
        # is the appropriate statistic for those pairs instead.
        if our_col.startswith("count_") and ext_col.endswith("_imf"):
            icc, _icc_n = _icc_a1(tils[our_col], tils[ext_col])
            icc_str = f"{icc:.2f}" if not pd.isna(icc) else "---"
        else:
            icc_str = "---"
        rows.append(
            {
                "External measure": ext_lbl,
                r"$\rho$ (95% CI)": r_str,
                "$p$": p_str,
                "ICC(2,1)": icc_str,
            }
        )
        index.append((section, our_lbl))
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index, names=[None, "Cell count"]))


def _write_validation_table(
    tils: pd.DataFrame, pairs: list[tuple[str, str, str, str, str]], path: Path
) -> None:
    df = _build_validation_df(tils, pairs)
    save_table(df, path.with_suffix(""))

    is_sig = df["$p$"].map(lambda s: s == "<0.001" or float(s) < 0.05)
    latex_df = df.copy()
    latex_df.loc[is_sig, r"$\rho$ (95% CI)"] = (
        r"\textbf{" + latex_df.loc[is_sig, r"$\rho$ (95% CI)"] + "}"
    )
    save_latex(
        latex_df,
        path,
        column_format="llrrr",
        notes=(
            r"Pearson $\rho$ (95\% CI). \textbf{Bold}: $p < 0.05$. "
            r"ICC(2,1): two-way random effects, absolute agreement, single measurement "
            r"(McGraw \& Wong 1996), no CI; reported only for count-vs-IMF pairs, which "
            r"are on comparable scales -- omitted (---) elsewhere, where the two measures "
            r"are on structurally different scales and ICC would be uninformative regardless "
            r"of true agreement."
        ),
    )


def _build_besag_h_imf_df(summary: pd.DataFrame) -> pd.DataFrame:
    """Format the Besag H(50)/radial-density/count WSI-vs-IMF agreement summary
    (from analysis.imf_h_validation.compute_imf_h_summary) for display."""
    count_metrics = {"n_cancer", "n_lymph"}
    df = pd.DataFrame(
        index=summary.index,
        columns=["median WSI", "median IMF", r"Pearson $\rho$", r"Spearman $\rho$"],
    )
    for metric in summary.index:
        median_fmt = "{:.0f}" if metric in count_metrics else "{:.2f}"
        df.loc[metric, "median WSI"] = median_fmt.format(summary.loc[metric, "median WSI"])
        df.loc[metric, "median IMF"] = median_fmt.format(summary.loc[metric, "median IMF"])
        df.loc[metric, r"Pearson $\rho$"] = f"{summary.loc[metric, 'Pearson R']:.3f}"
        df.loc[metric, r"Spearman $\rho$"] = f"{summary.loc[metric, 'Spearman rho']:.3f}"
    return df


def _write_besag_h_imf_table(summary: pd.DataFrame, path: Path) -> None:
    df = _build_besag_h_imf_df(summary)
    save_table(df, path.with_suffix(""))
    save_latex(
        df,
        path,
        column_format="lrrrr",
        notes=(
            r"WSI = HistoPLUS cell detection on H\&E; IMF = multiplex immunofluorescence "
            r"cell phenotyping -- independent modalities on the same patients. "
            r"Not exact-agreement; correlation is the signal."
        ),
    )


def _build_kw_df(df: pd.DataFrame, value_cols: list[str], group_cols: list[str]) -> pd.DataFrame:
    """Kruskal-Wallis H/p/eta^2/rank-biserial-r for every (value_col x group_col) pair,
    grouped by variable, for `save_latex`."""
    from dcis_spatial.utils.stats import _kw_row

    rows = []
    for vc in value_cols:
        for gc in group_cols:
            if vc not in df.columns or gc not in df.columns:
                continue
            group_vals = sorted(df[gc].dropna().unique())
            groups = [df[df[gc] == gv][vc].dropna().to_numpy() for gv in group_vals]
            groups = [g for g in groups if len(g) > 0]
            row = _kw_row(vc, gc, groups)
            if row:
                rows.append(row)
    kw_df = pd.DataFrame(rows)
    if kw_df.empty:
        return kw_df
    return kw_df.set_index(["Variable", "Stratification"])


def _write_kw_table(
    base_path: Path, df: pd.DataFrame, value_cols: list[str], group_cols: list[str]
) -> None:
    """Compute Kruskal-Wallis stats and save as csv/md/tex. base_path has no suffix."""
    kw_df = _build_kw_df(df, value_cols, group_cols)
    if kw_df.empty:
        return
    save_table(kw_df, base_path)
    save_latex(kw_df, base_path.with_suffix(".tex"), column_format="lrrrrr")
