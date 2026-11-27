"""Unit tests for the Stage 1 spatial statistics, the slide table and the label conversion."""

import json

import numpy as np
import pandas as pd
import pytest

from dcis_spatial.cli.slide_table import build_slide_table
from dcis_spatial.cli.spatial_stats import run
from dcis_spatial.clinical import convert_label
from dcis_spatial.spatial_stats import (
    CANCER,
    LYMPHOCYTE,
    Stage1Params,
    coverage_areas_mm2,
    cross_k_unnorm,
    inhomogeneous_cross_k,
    load_centroids,
    neighbour_counts,
    slide_stats,
)

K50 = "K_unnorm_Cancer cell_to_Lymphocytes_r50"


def _xy(points):
    return np.array(points, dtype=np.float32)


def test_cross_k_unnorm_counts_pairs_within_radius():
    cancer = _xy([[0, 0], [100, 0]])
    lymph = _xy([[5, 0], [0, 30], [300, 300]])
    out = cross_k_unnorm(cancer, lymph, [10, 50])
    # within 10: (c0,l0); within 50: (c0,l0), (c0,l1) → out of 2 × 3 pairs
    assert out["K_unnorm_Cancer cell_to_Lymphocytes_r10"] == pytest.approx(1 / 6)
    assert out[K50] == pytest.approx(2 / 6)


def test_cross_k_unnorm_includes_pairs_exactly_at_radius():
    out = cross_k_unnorm(_xy([[0, 0]]), _xy([[50, 0]]), [50])
    assert out[K50] == 1.0


def test_cross_k_unnorm_undefined_without_one_of_the_types():
    assert cross_k_unnorm(_xy([[0, 0]]), _xy(np.empty((0, 2))), [50]) == {K50: None}


def test_neighbour_counts_count_each_lymphocyte_once():
    cancer = _xy([[0, 0], [10, 0]])
    lymph = _xy([[5, 0], [0, 40], [0, 200]])
    out = neighbour_counts(cancer, lymph, [15.0, (15.0, 50.0), (50.0, 250.0)])
    assert out["number_of_Lymphocytes_near_Cancer cell_at_r15"] == 1
    assert out["number_of_Lymphocytes_near_Cancer cell_at_r15_to_r50"] == 1
    assert out["number_of_Lymphocytes_near_Cancer cell_at_r50_to_r250"] == 1


def test_neighbour_counts_zero_without_lymphocytes():
    out = neighbour_counts(_xy([[0, 0]]), _xy(np.empty((0, 2))), [15.0, (15.0, 50.0)])
    assert out == {
        "number_of_Lymphocytes_near_Cancer cell_at_r15": 0,
        "number_of_Lymphocytes_near_Cancer cell_at_r15_to_r50": 0,
    }


def test_coverage_area_close_to_disc_area_and_reproducible():
    # A dense grid over a 2 mm square: coverage within 300 µm is the whole bounding box.
    g = np.arange(0, 2001, 50, dtype=np.float32)
    xy = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    out = coverage_areas_mm2(xy, [300], n_points=5000, seed=3, prefix="region")
    assert out["region_area_r300_mm2"] == pytest.approx(4.0)
    assert out == coverage_areas_mm2(xy, [300], n_points=5000, seed=3, prefix="region")


def test_slide_stats_keys_and_counts():
    xy = _xy([[0, 0], [5, 0], [1000, 1000], [3000, 10]])
    cell_type = np.array([CANCER, LYMPHOCYTE, LYMPHOCYTE, 7])
    out = slide_stats(xy, cell_type, Stage1Params())
    assert out["count_Cancer cell"] == 1 and out["count_Lymphocytes"] == 2
    assert {
        "region_area_r200_mm2",
        "cancer_coverage_area_r15_mm2",
        K50,
        "number_of_Lymphocytes_near_Cancer cell_at_r100_to_r250",
        "region_area_r500_mm2",
        "K_inhom_s500_Cancer cell_to_Lymphocytes_r50",
    } <= set(out)


KI50 = "K_inhom_s500_Cancer cell_to_Lymphocytes_r50"


def test_inhomogeneous_k_close_to_homogeneous_for_uniform_points():
    # Uniform cells over a 3 mm square: the local intensities are about constant, so the
    # inhomogeneous K is about the homogeneous K = K_unnorm · |W| (≈ π r² under CSR).
    rng = np.random.default_rng(0)
    cancer = rng.uniform(0, 3000, (3000, 2)).astype(np.float32)
    lymph = rng.uniform(0, 3000, (3000, 2)).astype(np.float32)
    both = np.vstack([cancer, lymph])
    p = Stage1Params()
    area = coverage_areas_mm2(both, [200], p.mc_points, p.mc_seed, "region")["region_area_r200_mm2"]
    k_hom = cross_k_unnorm(cancer, lymph, [50])[K50] * area * 1e6
    k_inhom = inhomogeneous_cross_k(cancer, lymph, both, area, p)[KI50]
    assert k_inhom == pytest.approx(k_hom, rel=0.02)
    assert k_inhom == pytest.approx(np.pi * 50**2, rel=0.03)


def test_inhomogeneous_k_undefined_without_one_of_the_types():
    xy = _xy([[0, 0]])
    assert inhomogeneous_cross_k(xy, _xy(np.empty((0, 2))), xy, 1.0, Stage1Params()) == {KI50: None}


def test_load_centroids_converts_yx_pixels_to_xy_micrometres(tmp_path):
    path = tmp_path / "class_inst.json"
    path.write_text(json.dumps({"1": [CANCER, [10.0, 20.0]], "2": [LYMPHOCYTE, [30.0, 40.0]]}))
    xy, cell_type = load_centroids(path, mpp=0.5)
    assert xy.dtype == np.float32
    assert xy.tolist() == [[10.0, 5.0], [20.0, 15.0]]
    assert cell_type.tolist() == [CANCER, LYMPHOCYTE]


def _write_slide(root, svs, cells):
    d = root / svs
    d.mkdir(parents=True)
    (d / "class_inst.json").write_text(json.dumps(cells))


def test_slide_table_and_stage1_run_resume(tmp_path):
    cents = tmp_path / "centroids"
    cells = {
        "1": [CANCER, [0.0, 0.0]],
        "2": [LYMPHOCYTE, [0.0, 10.0]],
        "3": [CANCER, [400.0, 400.0]],
    }
    _write_slide(cents, "a.svs", cells)
    _write_slide(cents / "Extra", "b.svs", cells)
    meta = tmp_path / "meta.csv"
    pd.DataFrame(
        {"ppid": ["P2", "P1", "P3"], "svs_filename": ["a.svs", "b.svs", "missing.svs"]}
    ).to_csv(meta, index=False)
    slides = build_slide_table(meta, cents)
    assert slides["ppid"].tolist() == ["P1", "P2"]
    assert slides["centroids"].tolist() == [
        str(cents / "Extra/b.svs/class_inst.json"),
        str(cents / "a.svs/class_inst.json"),
    ]

    out = tmp_path / "stage1"
    table = run(slides, out, Stage1Params(), workers=1)
    assert table.index.tolist() == ["P1", "P2"]
    assert table.loc["P1", K50] == table.loc["P2", K50] == pytest.approx(1 / 2)

    (out / "slides" / "a.svs.json").unlink()
    again = run(slides, out, Stage1Params(), workers=1)
    pd.testing.assert_frame_equal(table, again)
    with pytest.raises(ValueError, match="different parameters"):
        run(slides, out, Stage1Params(mc_seed=4), workers=1)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (57, 57.0),
        (1.0, 1.0),
        ("positive", 1.0),
        ("borderline", 0.0),
        ("unknown", None),
        (999, None),
        (-99, None),
        (float("nan"), None),
        (True, 1.0),
        (np.bool_(False), 0.0),
        ("T14-1", "T14-1"),
    ],
)
def test_convert_label(raw, expected):
    assert convert_label(raw) == expected


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"inhom_window_radius": 250}, "must be one of"),
        ({"inhom_sigma": 40}, "must be larger than"),
        ({"tissue_radii": [0, 200]}, "must be positive"),
    ],
)
def test_stage1_params_reject_bad_config(overrides, message):
    with pytest.raises(ValueError, match=message):
        Stage1Params.from_config({"stage1": overrides})


def test_stage1_params_round_trip_through_params_json(tmp_path):
    p = Stage1Params.from_config({"stage1": {"mc_seed": 5, "tissue_radii": [100, 200]}})
    (tmp_path / "params.json").write_text(json.dumps(p.to_dict()))
    assert Stage1Params.from_stage1_dir(tmp_path) == p
    old = {k: v for k, v in p.to_dict().items() if k != "inhom_sigma"}
    (tmp_path / "params.json").write_text(json.dumps(old))
    with pytest.raises(ValueError, match="missing \\['inhom_sigma'\\]"):
        Stage1Params.from_stage1_dir(tmp_path)
