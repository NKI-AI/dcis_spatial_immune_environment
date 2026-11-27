"""The public data file: export anonymisation, Stage 1 on it, and the univariable Stage 2 run."""

import copy
import os

import numpy as np
import pandas as pd
import pytest

from dcis_spatial import public_data
from dcis_spatial.analysis.preprocessing import ANALYSIS_DEFAULTS
from dcis_spatial.spatial_stats import Stage1Params

ANALYSIS = {
    "tissue_area_radius": ANALYSIS_DEFAULTS["tissue_area_radius"],
    "h_sensitivity_radii": ANALYSIS_DEFAULTS["h_sensitivity_radii"],
}
PARAMS = Stage1Params(mc_points=2000)


def _slide(rng: np.random.Generator, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Cells on a 0.5 µm grid (as from pixel centroids), types 1, 2 and others."""
    xy = (rng.integers(0, 4000, size=(n, 2)) * 0.5 + 10_000).astype(np.float32)
    return xy, rng.choice([0, 1, 2, 5], size=n, p=[0.2, 0.4, 0.3, 0.1]).astype(np.int64)


@pytest.fixture(scope="module")
def doc():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(
        [
            {"cacoset": s, "case": int(j == 0), "ppid": f"p{s}_{j}" if j else f"case{s}"}
            for s in range(12)
            for j in range(3)
        ]
    )
    rows.loc[rows["ppid"] == "p1_1", "ppid"] = "p0_1"  # a control in two sets
    slides = {p: _slide(rng) for p in rows["ppid"].unique()}
    d = public_data.build_cells_doc(rows, slides.__getitem__, PARAMS, ANALYSIS, rng)
    return public_data.add_stats(d, workers=1), slides


def test_cells_are_anonymised(doc):
    d, slides = doc
    assert len(d["sets"]) == 12 and all(len(s["controls"]) == 2 for s in d["sets"])
    assert list(d) == [
        "format",
        "version",
        "description",
        "units",
        "cell_types",
        "stage1_params",
        "analysis",
        "stats_definitions",
        "sets",
    ]
    for _, _, e in public_data.entries(d):
        assert set(e) == {"cells", "stats"}
        c = e["cells"]
        assert set(c) == {"x", "y", "type"} and set(c["type"]) <= {1, 2}
        for v in (min(c["x"]), min(c["y"])):  # the offset: a whole number of µm in [0, 1000)
            assert v == int(v) and 0 <= v < public_data.MAX_OFFSET_UM
    assert "case0" not in str(d) and "p0_1" not in str(d)


def _original_stats(slides):
    return [
        public_data._entry_stats(
            {"x": xy[:, 0].tolist(), "y": xy[:, 1].tolist(), "type": t.tolist()}, PARAMS, ANALYSIS
        )
        for xy, t in slides.values()
    ]


def test_stats_match_the_original_slide_exactly(doc):
    """Translation, cell order and dropping other cell types leave every statistic unchanged:
    each entry's stats equal, exactly, those of one original (unshifted, all cell types) slide."""
    d, slides = doc
    originals = _original_stats(slides)
    for _, _, e in public_data.entries(d):
        assert sum(e["stats"] == o for o in originals) == 1


def test_sets_keep_their_members(doc):
    """Each set keeps its own case and controls (by their exact stats), in shuffled order."""
    d, slides = doc
    stats = dict(zip(slides, _original_stats(slides)))

    def key(st):
        return st[public_data.H_KEY]["50"]

    want = sorted(
        (
            key(stats[f"case{s}"]),
            tuple(sorted(key(stats[p]) for p in (f"p{s}_1" if s != 1 else "p0_1", f"p{s}_2"))),
        )
        for s in range(12)
    )
    got = sorted(
        (key(x["case"]["stats"]), tuple(sorted(key(c["stats"]) for c in x["controls"])))
        for x in d["sets"]
    )
    assert got == want
    order = [key(x["case"]["stats"]) for x in d["sets"]]
    assert order != [key(stats[f"case{s}"]) for s in range(12)]  # set order shuffled


def test_roundtrip_and_frame(doc, tmp_path):
    d, _ = doc
    path = tmp_path / "public.json.gz"
    public_data.write(path, d)
    assert public_data.is_public_file(path)
    header = path.read_bytes()[:10]
    assert not header[3] & 0x08 and header[4:8] == b"\0\0\0\0"  # no file name, no mtime
    assert not public_data.is_public_file(tmp_path / "config.yaml")
    cc = public_data.to_casecontrol_frame(public_data.read(path))
    assert len(cc) == 36 and cc["case"].sum() == 12 and cc["ppid"].is_unique
    assert cc.groupby("cacoset")["case"].sum().eq(1).all()
    assert {public_data.h_col(r) for r in ANALYSIS["h_sensitivity_radii"]} <= set(cc.columns)
    assert cc[public_data.DENSITY_COL].notna().all()


def test_frame_needs_stats():
    d = {"analysis": ANALYSIS, "sets": [{"case": {"cells": {}}, "controls": []}]}
    with pytest.raises(ValueError, match="dcis-spatial-stats"):
        public_data.to_casecontrol_frame(d)


def test_public_stage2_runs(doc, tmp_path):
    import yaml

    from dcis_spatial.analysis.casecontrol import run_casecontrol_public
    from dcis_spatial.cli.run_analysis import BUNDLED_CONFIG

    cfg = yaml.safe_load(BUNDLED_CONFIG.read_text())
    cfg["analysis"] = ANALYSIS
    run_casecontrol_public(public_data.to_casecontrol_frame(doc[0]), cfg, tmp_path)
    assert (tmp_path / "univariate_forest" / "forest_univariate_full.png").exists()
    tex = (tmp_path / "sensitivity" / "radius_sensitivity.tex").read_text()
    assert "Univariable" in tex and "Multivariable" not in tex


def test_export_is_reproducible_from_its_seed():
    rng = np.random.default_rng(1)
    rows = pd.DataFrame(
        [
            {"cacoset": s, "case": int(j == 0), "ppid": f"p{s}_{j}"}
            for s in range(4)
            for j in range(3)
        ]
    )
    slides = {p: _slide(rng, 50) for p in rows["ppid"]}

    def export(seed):
        return public_data.build_cells_doc(
            rows, slides.__getitem__, PARAMS, ANALYSIS, np.random.default_rng(seed)
        )

    assert export(7) == export(7) and export(7) != export(8)


def test_cli_auto_detection(doc, tmp_path):
    """Both stages recognise the public file given as --config; bad names fail before output."""
    import subprocess

    d, _ = doc
    cells = {
        **d,
        "sets": [
            {
                "case": {"cells": x["case"]["cells"]},
                "controls": [{"cells": c["cells"]} for c in x["controls"]],
            }
            for x in d["sets"]
        ],
    }
    path = tmp_path / "cells.json.gz"
    public_data.write(path, cells)

    def run(*args):
        return subprocess.run(list(args), capture_output=True, text=True)

    out = tmp_path / "res"
    r = run("dcis-run-analysis", "--config", str(path), "--output-dir", str(out))
    assert r.returncode != 0 and "dcis-spatial-stats" in r.stderr and not out.exists()
    r = run("dcis-spatial-stats", "--config", str(path), "--output", str(tmp_path / "x.gz"))
    assert r.returncode != 0 and ".json.gz" in r.stderr
    r = run("dcis-spatial-stats", "--config", str(path), "--workers", "1")
    assert r.returncode == 0, r.stderr
    stage1 = tmp_path / "cells_stage1.json.gz"
    assert public_data.read(stage1)["sets"] == d["sets"]  # same stats as add_stats
    r = run("dcis-run-analysis", "--config", str(stage1), "--output-dir", str(out))
    assert r.returncode == 0, r.stderr
    (run_dir,) = out.iterdir()
    assert sorted(p.name for p in (run_dir / "assets" / "supplement").iterdir()) == [
        "forest_univariate_full.png",
        "h_radius_sensitivity.tex",
    ]
    assert not (
        run_dir / "conditional_logistic" / "univariate" / "univariate_density_Lymphocytes_r0_to_250"
    ).exists()


def test_is_public_file(tmp_path):
    (tmp_path / "c.yaml").write_text("name: x")
    assert not public_data.is_public_file(tmp_path / "c.yaml")
    (tmp_path / "c.json").write_text('{"name": "x"}')
    with pytest.raises(ValueError, match="not a"):
        public_data.is_public_file(tmp_path / "c.json")
    with pytest.raises(ValueError, match=r"\.json\.gz"):
        public_data.is_public_file(tmp_path / "c.gz")


def _die(cells, params, analysis):
    os._exit(1)  # as a worker killed for lack of memory


def test_dead_worker_fails_instead_of_hanging(doc, monkeypatch):
    monkeypatch.setattr(public_data, "_entry_stats", _die)
    with pytest.raises(RuntimeError, match="fewer --workers"):
        public_data.add_stats(copy.deepcopy(doc[0]), workers=2)
