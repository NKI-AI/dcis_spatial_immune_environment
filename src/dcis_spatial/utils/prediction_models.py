import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def significance_stars(p: float) -> str:
    """Standard tiered significance markers: *=p<0.05, **=p<0.01, ***=p<0.001."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _pearson_ci(x: pd.Series, y: pd.Series) -> tuple[float, float, float, float, int]:
    """Pearson correlation (reported as ρ, to avoid clashing with radius r) with a
    Fisher-z 95% CI."""
    from scipy import stats

    xy = pd.concat([x, y], axis=1).dropna()
    n = len(xy)
    if n < 5:
        return float("nan"), float("nan"), float("nan"), float("nan"), n
    res = stats.pearsonr(xy.iloc[:, 0], xy.iloc[:, 1])
    ci = res.confidence_interval(confidence_level=0.95)  # Fisher z
    return float(res.statistic), float(ci.low), float(ci.high), float(res.pvalue), n


def _icc_a1(x: pd.Series, y: pd.Series) -> tuple[float, int]:
    """ICC(2,1): two-way random effects, absolute agreement, single measurement
    (McGraw & Wong 1996), for two "raters" x and y measured on the same n subjects."""
    xy = pd.concat([x, y], axis=1).dropna()
    n = len(xy)
    if n < 5:
        return float("nan"), n
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    # Two-way ANOVA (subject + rater, no interaction) on the long format; McGraw & Wong's
    # ICC(A,1) from its mean squares, with k = 2 raters.
    long = pd.DataFrame(
        {
            "y": np.r_[xy.iloc[:, 0].to_numpy(float), xy.iloc[:, 1].to_numpy(float)],
            "subject": np.tile(np.arange(n), 2),
            "rater": np.repeat([0, 1], n),
        }
    )
    ms = sm.stats.anova_lm(smf.ols("y ~ C(subject) + C(rater)", long).fit())["mean_sq"]
    ms_rows, ms_cols, ms_error = ms["C(subject)"], ms["C(rater)"], ms["Residual"]
    k = 2
    denom = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    if denom == 0:
        return float("nan"), n
    icc = (ms_rows - ms_error) / denom
    return float(icc), n


def conditional_logistic_fit(
    df: pd.DataFrame,
    variables: list[str],
    group_col: str,
    case_col: str,
    standardize: bool = True,
) -> dict:
    """
    Fit a conditional logistic regression model on matched case-control data.

    Standard errors are statsmodels' model-based SEs (inverse observed information of
    the conditional likelihood). Under incidence-density sampling, reusing a patient as
    a control in several sets (or a control later becoming a case) is part of the
    design: the conditional likelihood is a partial likelihood, as in Cox regression,
    so no clustering correction is applied.

    Args:
        df: DataFrame with one row per set-membership (controls may appear multiple times).
        variables: Feature column names.
        group_col: Column identifying matched sets.
        case_col: Binary outcome column (1 = case, 0 = control).
        standardize: Whether to z-score the continuous features (StandardScaler, fitted on
            the model rows). Binary 0/1 features are never standardized, so their OR is
            the 1-vs-0 contrast; continuous ORs are per SD.

    Returns:
        dict with betas, SEs, CIs, p-values, ORs, scaler (fitted on the continuous
        features only), standardized_variables, linear_predictor (array aligned to
        df_clean), and lp_index.
    """
    from statsmodels.discrete.conditional_models import ConditionalLogit

    all_cols = list(variables) + [group_col, case_col]
    df_clean = df[all_cols].dropna(subset=list(variables) + [case_col]).copy()

    # Drop sets missing both a case and at least one control
    valid = df_clean.groupby(group_col)[case_col].agg(
        lambda x: (x.sum() > 0) and ((x == 0).sum() > 0)
    )
    df_clean = df_clean[df_clean[group_col].isin(valid[valid].index)]

    X_scaled = df_clean[variables].astype(float)
    binary = [v for v in variables if set(X_scaled[v].unique()) <= {0.0, 1.0}]
    standardized = [v for v in variables if v not in binary] if standardize else []
    scaler = StandardScaler()
    if standardized:
        X_scaled[standardized] = scaler.fit_transform(X_scaled[standardized])
    X_scaled = X_scaled.to_numpy()

    endog = df_clean[case_col].values.astype(float)
    groups = df_clean[group_col].values
    exog = pd.DataFrame(X_scaled, columns=variables)

    model = ConditionalLogit(endog, exog, groups=groups)
    result = model.fit(disp=False)

    lp = exog.values @ result.params.values

    # McFadden's pseudo-R²; the null model is all coefficients zero (no intercept in clogit)
    llf_null = float(model.loglike(np.zeros(len(variables))))
    mcfadden_r2 = 1.0 - float(result.llf) / llf_null if llf_null != 0 else float("nan")

    ci = result.conf_int()
    ses = result.bse
    pvalues = result.pvalues
    or_lower = np.exp(ci.iloc[:, 0])
    or_upper = np.exp(ci.iloc[:, 1])

    return {
        "betas": result.params,
        "ses": ses,
        "pvalues": pvalues,
        "or_vals": np.exp(result.params),
        "or_lower": or_lower,
        "or_upper": or_upper,
        "scaler": scaler if standardized else None,
        "standardized_variables": standardized,
        "input_variables": variables,
        "linear_predictor": lp,
        "lp_index": df_clean.index,
        "llf": float(result.llf),
        "aic": -2.0 * float(result.llf) + 2.0 * len(result.params),
        "nobs": int(result.nobs),
        "mcfadden_r2": mcfadden_r2,
    }


def set_concordances(
    df: pd.DataFrame,
    lp_col: str,
    group_col: str,
    case_col: str,
) -> np.ndarray:
    """
    Concordance within each matched set (in `group_col` order): the fraction of its
    case/control pairs in which the case's linear predictor is higher, ties counting 1/2,
    i.e. (concordant + 0.5 · ties) / (n_case · n_control). Sets without a case or a control
    are skipped.
    """
    out = []
    for _, grp in df.groupby(group_col):
        cases = grp.loc[grp[case_col] == 1, lp_col].values
        controls = grp.loc[grp[case_col] == 0, lp_col].values
        if len(cases) == 0 or len(controls) == 0:
            continue
        c = sum(int((lp > controls).sum()) + 0.5 * int((lp == controls).sum()) for lp in cases)
        out.append(c / (len(cases) * len(controls)))
    return np.array(out)


def bootstrap_conditional_concordance(
    df: pd.DataFrame,
    lp_col: str,
    group_col: str,
    case_col: str,
    n_bootstrap: int = 1000,
    seed: int = 3,
) -> tuple[float, float, float]:
    """Conditional concordance C = the unweighted mean over matched sets of the in-set
    concordance (`set_concordances`), with a percentile bootstrap CI (scipy.stats.bootstrap)
    resampling matched sets."""
    from scipy.stats import bootstrap

    c_set = set_concordances(df, lp_col, group_col, case_col)
    res = bootstrap(
        (c_set,),
        lambda c, axis=-1: c.mean(axis=axis),
        vectorized=True,
        n_resamples=n_bootstrap,
        method="percentile",
        rng=np.random.default_rng(seed),
    )
    return (
        float(c_set.mean()),
        float(res.confidence_interval.low),
        float(res.confidence_interval.high),
    )


def fit_caco_model(
    df: pd.DataFrame,
    variables: list[str],
    group_col: str = "cacoset",
    case_col: str = "case",
) -> dict:
    """
    Fit a conditional logistic regression on matched case-control data and compute concordance.

    Returns a dict with all keys from conditional_logistic_fit plus:
        concordance, conc_lower, conc_upper (in-set mean C with bootstrap CI, see
        `bootstrap_conditional_concordance`), df_lp
    """
    missing = [v for v in variables if v not in df.columns]
    if missing:
        raise ValueError(f"fit_caco_model: missing columns {missing}")
    fit = conditional_logistic_fit(df, variables, group_col, case_col)
    df_lp = df.copy()
    df_lp["_lp_"] = np.nan
    df_lp.loc[fit["lp_index"], "_lp_"] = fit["linear_predictor"]
    df_lp = df_lp.dropna(subset=["_lp_"])
    conc, lo, hi = bootstrap_conditional_concordance(df_lp, "_lp_", group_col, case_col)
    return {**fit, "concordance": conc, "conc_lower": lo, "conc_upper": hi, "df_lp": df_lp}
