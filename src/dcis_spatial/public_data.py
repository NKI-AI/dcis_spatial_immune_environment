"""The public data file: an anonymised sample that reproduces the paper's univariable analysis.

Format (one JSON file, gzipped if the name ends in `.gz`)::

    {"format": "dcis-spatial-public", "version": 1, "description": str, "units": "µm",
     "cell_types": {"1": "DCIS (cancer) cell", "2": "lymphocyte"},
     "stage1_params": {...}, "analysis": {...}, "stats_definitions": {...},
     "sets": [{"case": ENTRY, "controls": [ENTRY, ...]}, ...]}

    ENTRY = {"cells": {"x": [...], "y": [...], "type": [...]},
             "stats": {"n_dcis_cells": int, "n_lymphocytes": int, "tissue_area_mm2": float,
                       "lymphocyte_density_0_250um_per_mm2": float,
                       "besag_h": {"<r>": H(r), ...}}}   # "stats": added by dcis-spatial-stats

The sets are the main model's rows (complete clinical data, H(50) and density; sets with a
case and a control). The file holds no clinical data and no identifiers. Set, control and cell
order are shuffled, and each entry is shifted to start at (0, 0) plus a random whole-µm offset
(seeded by `public_export.seed` in the private config). A translation leaves every Stage 1
statistic unchanged, so the statistics equal those of the private Stage 1 run. A patient in several sets appears once per set.

Commands (the last two take a public file as `--config` and recognise it):
  dcis-public-export --config PRIVATE.yaml --output cells.json.gz   cells only, from the private data
  dcis-spatial-stats --config cells.json.gz --output public.json.gz  adds "stats" from the cells only
  dcis-run-analysis  --config public.json.gz                         univariable analysis from "stats"

Stage 2 assigns internal patient IDs and runs, on all rows of the file: the univariable forest
plot of the spatial variables, the univariable H(r) models and the univariable column of the
radius table. Model variables come from the bundled `nki_89_05.yaml`; `tissue_area_radius` and
`h_sensitivity_radii` from the file. ORs, their CIs and p-values equal the private run's to
~1e-8 (row order changes the last digits of the SEs). Concordance point estimates are equal;
their bootstrap CIs differ slightly, because the bootstrap draws sets in file order.
The full pipeline's `univariate_<variable>` models use all 214 matched sets and are skipped.
"""

from __future__ import annotations

import gzip
import json
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd

from dcis_spatial.spatial_stats import CANCER, LYMPHOCYTE, Stage1Params, _tuples, slide_stats

FORMAT, VERSION = "dcis-spatial-public", 1
CELL_TYPES = {str(CANCER): "DCIS (cancer) cell", str(LYMPHOCYTE): "lymphocyte"}
MAX_OFFSET_UM = 1000  # random shift per entry: a whole number of µm in [0, MAX_OFFSET_UM)

# "stats" keys -> the package's internal column names (Stage 2)
H_KEY, DENSITY_KEY, AREA_KEY = "besag_h", "lymphocyte_density_0_250um_per_mm2", "tissue_area_mm2"
COUNT_KEYS = {"n_dcis_cells": "count_Cancer cell", "n_lymphocytes": "count_Lymphocytes"}
DENSITY_COL = "density_Lymphocytes_r0_to_250"


def h_col(r: int) -> str:
    return f"H_stroma_Cancer cell_to_Lymphocytes_r{r}"


STATS_DOC = {
    "n_dcis_cells": "number of DCIS (cancer) cells",
    "n_lymphocytes": "number of lymphocytes",
    AREA_KEY: "tissue area |T| (mm²): area within `tissue_area_radius` µm of any DCIS cell or "
    "lymphocyte (Monte Carlo estimate)",
    DENSITY_KEY: "lymphocytes within 250 µm of a DCIS cell per mm² of the region within 250 µm "
    "of any DCIS cell",
    H_KEY: "Besag's H(r) of DCIS cells -> lymphocytes (µm), r in µm as keys: "
    "sqrt(K(r)/pi) - r, K normalised by the tissue area",
}


# ----------------------------------------------------------------------------- file I/O


def read(path: Path) -> dict:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file")
    if doc.get("version") != VERSION:
        raise ValueError(f"{path}: format version {doc.get('version')}, expected {VERSION}")
    return doc


def write(path: Path, doc: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    with open(tmp, "wb") as raw:
        if path.suffix == ".gz":
            # no file name or timestamp in the gzip header: the file carries no metadata
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
                f.write(text)
        else:
            raw.write(text)
    os.replace(tmp, path)


SUFFIXES = (".json", ".json.gz")
_MAGIC = f'{{"format":"{FORMAT}"'  # every file `write` makes starts with this


def check_suffix(path: Path) -> None:
    if not Path(path).name.endswith(SUFFIXES):
        raise ValueError(f"{path}: a public data file must end in .json or .json.gz")


def is_public_file(path: Path) -> bool:
    """True for a public data file, False for a config (anything not named `.json` / `.gz`).
    Reads only the start of the file; `read` validates the whole of it."""
    path = Path(path)
    if not path.name.endswith(SUFFIXES + (".gz",)):
        return False
    check_suffix(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        head = f.read(len(_MAGIC))
    if head != _MAGIC:
        raise ValueError(f"{path} is not a {FORMAT} file")
    return True


def entries(doc: dict):
    """(set index, is_case, entry) for every entry, in file order."""
    for i, s in enumerate(doc["sets"]):
        yield i, True, s["case"]
        for e in s["controls"]:
            yield i, False, e


# ----------------------------------------------------------------------------- export


def _anonymised_cells(xy: np.ndarray, cell_type: np.ndarray, rng: np.random.Generator) -> dict:
    """DCIS cells and lymphocytes only, in random order, shifted to start at (0, 0) plus a random
    whole-µm offset. Coordinates are multiples of the pixel size, so the shift is exact in
    float32, the precision Stage 1 computes in."""
    keep = np.isin(cell_type, [CANCER, LYMPHOCYTE])
    xy, cell_type = xy[keep], cell_type[keep]
    order = rng.permutation(len(xy))
    xy, cell_type = xy[order], cell_type[order]
    offset = rng.integers(0, MAX_OFFSET_UM, size=2).astype(np.float32)
    xy = (xy - xy.min(axis=0)) + offset
    return {
        "x": [float(v) for v in xy[:, 0]],
        "y": [float(v) for v in xy[:, 1]],
        "type": [int(t) for t in cell_type],
    }


def build_cells_doc(
    rows: pd.DataFrame, load_cells, params: Stage1Params, analysis: dict, rng: np.random.Generator
) -> dict:
    """The cells-only public file from the main model's rows (`cacoset`, `case`, `ppid`).

    `load_cells(ppid) -> (xy_um, cell_type)` reads a patient's centroids."""
    sets = []
    for _, grp in rows.groupby("cacoset"):
        cases = grp[grp["case"] == 1]
        if len(cases) != 1:
            raise ValueError(f"matched set {grp['cacoset'].iloc[0]} has {len(cases)} cases")
        controls = grp.loc[grp["case"] == 0, "ppid"].to_numpy()
        sets.append(
            {
                "case": cases["ppid"].iloc[0],
                "controls": [controls[j] for j in rng.permutation(len(controls))],
            }
        )
    sets = [sets[i] for i in rng.permutation(len(sets))]
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def entry(ppid: str) -> dict:
        if ppid not in cache:
            cache[ppid] = load_cells(ppid)
        return {"cells": _anonymised_cells(*cache[ppid], rng)}

    out = []
    for k, s in enumerate(sets, 1):
        out.append({"case": entry(s["case"]), "controls": [entry(p) for p in s["controls"]]})
        print(f"  [{k}/{len(sets)}] set exported", flush=True)
    return {
        "format": FORMAT,
        "version": VERSION,
        "description": (
            "Matched case-control sets of DCIS patients (case = ipsilateral invasive recurrence), "
            "with the DCIS cells and lymphocytes of each patient's H&E slide. No clinical data and "
            "no identifiers; set, control and cell order are random and every patient's "
            "coordinates are shifted by a random offset. A patient in several sets appears once "
            "per set."
        ),
        "units": "µm",
        "cell_types": CELL_TYPES,
        "stage1_params": json.loads(json.dumps(params.to_dict())),
        "analysis": analysis,
        "stats_definitions": STATS_DOC,
        "sets": out,
    }


# ----------------------------------------------------------------------------- Stage 1


def _entry_stats(cells: dict, params: Stage1Params, analysis: dict) -> dict:
    from dcis_spatial.analysis.preprocessing import (
        _compute_h_stroma,
        _compute_k_stroma,
        _compute_radial_density,
    )

    xy = np.column_stack([cells["x"], cells["y"]]).astype(np.float32)
    s = pd.DataFrame([slide_stats(xy, np.asarray(cells["type"], dtype=np.int64), params)])
    area_col = f"region_area_r{int(analysis['tissue_area_radius'])}_mm2"
    s = _compute_radial_density(_compute_h_stroma(_compute_k_stroma(s, area_col)))
    row = s.iloc[0]
    return {
        **{k: int(row[c]) for k, c in COUNT_KEYS.items()},
        AREA_KEY: float(row[area_col]),
        DENSITY_KEY: float(row[DENSITY_COL]),
        H_KEY: {str(r): float(row[h_col(r)]) for r in analysis["h_sensitivity_radii"]},
    }


def add_stats(doc: dict, workers: int) -> dict:
    """Stage 1 on a public file: recompute every entry's "stats" from its cells only."""
    params = Stage1Params(**{k: _tuples(v) for k, v in doc["stage1_params"].items()})
    missing = [r for r in doc["analysis"]["h_sensitivity_radii"] if r not in params.ripley_radii]
    if missing:
        raise ValueError(f"h_sensitivity_radii {missing} are not among ripley_radii")
    todo = [e for _, _, e in entries(doc)]
    print(f"{len(doc['sets'])} matched sets, {len(todo)} entries", flush=True)
    workers = max(1, workers)
    ex = ProcessPoolExecutor(workers)
    ok = False
    try:
        # a few entries in flight at a time: with all of them queued, a worker that dies (e.g.
        # killed for lack of memory) leaves the pool stuck instead of raising
        pending: dict = {}
        queue = iter(todo)
        n_done = 0
        while True:
            for e in queue:
                pending[ex.submit(_entry_stats, e["cells"], params, doc["analysis"])] = e
                if len(pending) >= 2 * workers:
                    break
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                pending.pop(fut)["stats"] = fut.result()
                n_done += 1
                if n_done % 50 == 0 or n_done == len(todo):
                    print(f"  [{n_done}/{len(todo)}] entries done", flush=True)
        ok = True
    except BrokenProcessPool as err:
        raise RuntimeError(
            "a worker process died, most likely for lack of memory: run again with fewer --workers"
        ) from err
    finally:
        ex.shutdown(wait=ok, cancel_futures=True)
    return doc


# ----------------------------------------------------------------------------- Stage 2


def to_casecontrol_frame(doc: dict) -> pd.DataFrame:
    """One row per set membership, as Stage 2's matched data: `cacoset` (1..n), `case`, an internal
    `ppid` (one per entry) and the statistics under the package's column names."""
    rows = []
    for i, s in enumerate(doc["sets"], 1):
        for role, e in [("case", s["case"])] + [
            (f"control{j}", c) for j, c in enumerate(s["controls"], 1)
        ]:
            if "stats" not in e:
                raise ValueError(
                    "this public file has no statistics yet: run dcis-spatial-stats on it first"
                )
            rows.append(_row(i, role, e["stats"], doc["analysis"]))
    return pd.DataFrame(rows)


def _row(i: int, role: str, st: dict, analysis: dict) -> dict:
    return {
        "cacoset": i,
        "case": int(role == "case"),
        "ppid": f"set{i:03d}_{role}",
        **{c: st[k] for k, c in COUNT_KEYS.items()},
        f"region_area_r{int(analysis['tissue_area_radius'])}_mm2": st[AREA_KEY],
        DENSITY_COL: st[DENSITY_KEY],
        **{h_col(int(r)): v for r, v in st[H_KEY].items()},
    }
