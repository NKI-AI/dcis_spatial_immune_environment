"""Unit tests for the preprocessing pipeline's derived-statistic computations."""

import numpy as np
import pandas as pd
import pytest

from dcis_spatial.analysis.preprocessing import (
    _compute_h_inhom,
    _compute_h_stroma,
    _compute_k_stroma,
    besag_h,
)


def test_besag_h_is_zero_under_complete_spatial_randomness():
    """H(r) = sqrt(K(r)/pi) - r; under CSR, K(r) = pi * r^2, so H(r) should be ~0."""
    r = 50
    df = pd.DataFrame(
        {
            "K_unnorm_Cancer cell_to_Lymphocytes_r50": [np.pi * r**2 / 1_000_000],
            "region_area_r200_mm2": [1.0],
        }
    )
    df = _compute_k_stroma(df, "region_area_r200_mm2")
    df = _compute_h_stroma(df)
    assert df["H_stroma_Cancer cell_to_Lymphocytes_r50"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_besag_h_positive_indicates_aggregation():
    """K(r) well above the CSR baseline (pi*r^2) should give a positive H(r)."""
    r = 50
    csr_k_unnorm = (np.pi * r**2) / 1_000_000
    df = pd.DataFrame(
        {
            "K_unnorm_Cancer cell_to_Lymphocytes_r50": [csr_k_unnorm * 4],
            "region_area_r200_mm2": [1.0],
        }
    )
    df = _compute_k_stroma(df, "region_area_r200_mm2")
    df = _compute_h_stroma(df)
    assert df["H_stroma_Cancer cell_to_Lymphocytes_r50"].iloc[0] > 0.0


def test_besag_h_clips_negative_k_before_sqrt():
    """Winsorization/noise can push K_stroma slightly negative; H(r) must stay finite, not NaN."""
    df = pd.DataFrame({"K_stroma_Cancer cell_to_Lymphocytes_r50": [-1.0]})
    df = _compute_h_stroma(df)
    assert np.isfinite(df["H_stroma_Cancer cell_to_Lymphocytes_r50"].iloc[0])


def test_analysis_params_defaults_overrides_and_unknown_keys():
    from dcis_spatial.analysis.preprocessing import analysis_params, tissue_area_col

    assert tissue_area_col({}) == "region_area_r200_mm2"
    assert tissue_area_col({"analysis": {"tissue_area_radius": 300}}) == "region_area_r300_mm2"
    assert analysis_params({"analysis": {"winsorize_k": 0.02}})["winsorize_k"] == 0.02
    with pytest.raises(ValueError, match="unknown analysis parameters"):
        analysis_params({"analysis": {"tissue_radius": 300}})


def test_conditional_concordance_counts_ties_as_half():
    from dcis_spatial.utils.prediction_models import bootstrap_conditional_concordance

    df = pd.DataFrame(
        {
            "lp": [1.0, 0.0, 1.0, 2.0, 2.0, 5.0],
            "set": [1, 1, 1, 2, 2, 2],
            "case": [1, 0, 0, 1, 0, 0],
        }
    )
    # set 1: case 1.0 vs 0.0 (1), vs 1.0 (tie, 1/2); set 2: case 2.0 vs 2.0 (1/2), vs 5.0 (0)
    conc, _, _ = bootstrap_conditional_concordance(df, "lp", "set", "case", n_bootstrap=10)
    assert conc == pytest.approx(2.0 / 4)


def test_besag_h_equals_the_pipeline_columns():
    df = pd.DataFrame(
        {
            "K_unnorm_Cancer cell_to_Lymphocytes_r50": [0.004, 0.01, 0.0],
            "region_area_r200_mm2": [1.5, 2.0, 3.0],
        }
    )
    expected = _compute_h_stroma(_compute_k_stroma(df.copy(), "region_area_r200_mm2"))
    h = besag_h(df["K_unnorm_Cancer cell_to_Lymphocytes_r50"], df["region_area_r200_mm2"], 50)
    assert h.tolist() == expected["H_stroma_Cancer cell_to_Lymphocytes_r50"].tolist()


def test_h_inhom_from_k_inhom():
    df = _compute_h_inhom(
        pd.DataFrame({"K_inhom_s500_Cancer cell_to_Lymphocytes_r50": [np.pi * 50**2, np.nan]})
    )
    h = df["H_inhom_s500_Cancer cell_to_Lymphocytes_r50"]
    assert h.iloc[0] == pytest.approx(0.0, abs=1e-9) and np.isnan(h.iloc[1])


def test_complete_rows_drops_sets_without_a_case_or_a_control():
    from dcis_spatial.analysis.sensitivity import complete_rows

    cc = pd.DataFrame(
        {
            "cacoset": [1, 1, 2, 2, 3, 3],
            "case": [1, 0, 1, 0, 1, 0],
            "x": [0.1, 0.2, np.nan, 0.3, 0.4, np.nan],
        }
    )
    assert complete_rows(cc, ["x"])["cacoset"].tolist() == [1, 1]


def test_conditional_concordance_is_the_mean_over_sets_not_pooled():
    from dcis_spatial.utils.prediction_models import (
        bootstrap_conditional_concordance,
        set_concordances,
    )

    # set 1 (1 case, 2 controls): 1 + 1/2 of 2 pairs = 0.75; set 2 (1 case, 1 control): 0.
    # In-set mean (0.75 + 0) / 2 = 0.375, whereas pooled pairs would give 1.5 / 3 = 0.5.
    d = pd.DataFrame(
        {"cacoset": [1, 1, 1, 2, 2], "case": [1, 0, 0, 1, 0], "lp": [1.0, 0.0, 1.0, 0.0, 2.0]}
    )
    assert set_concordances(d, "lp", "cacoset", "case").tolist() == [0.75, 0.0]
    conc, lo, hi = bootstrap_conditional_concordance(d, "lp", "cacoset", "case", n_bootstrap=50)
    assert conc == pytest.approx(0.375)
    assert 0.0 <= lo <= conc <= hi <= 0.75


def test_fit_on_rows_rejects_missing_values():
    from dcis_spatial.analysis.sensitivity import fit_on_rows

    rows = pd.DataFrame(
        {
            "ppid": ["a", "b", "c", "d"],
            "cacoset": [1, 1, 2, 2],
            "case": [1, 0, 1, 0],
            "x": [1.0, 0.0, np.nan, 0.5],
        }
    )
    with pytest.raises(ValueError, match="1 of the main model's 4 rows"):
        fit_on_rows(rows, ["x"], "test")


def test_vif_is_one_for_uncorrelated_columns():
    from dcis_spatial.analysis.sensitivity import vif

    X = pd.DataFrame({"a": [1.0, -1.0, 1.0, -1.0], "b": [1.0, 1.0, -1.0, -1.0]})
    assert vif(X).tolist() == pytest.approx([1.0, 1.0])
