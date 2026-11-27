"""Per-slide spatial statistics of cancer cells and lymphocytes.

Coordinates are in µm and kept in float32, the precision all statistics are defined on.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import KDTree

CANCER = 1
LYMPHOCYTE = 2
CELL_TYPE_NAMES = {CANCER: "Cancer cell", LYMPHOCYTE: "Lymphocytes"}


@dataclass(frozen=True)
class Stage1Params:
    mpp: float = 0.5
    mc_points: int = 10000
    mc_seed: int = 3
    tissue_radii: tuple[float, ...] = (50.0, 100.0, 150.0, 200.0, 300.0, 500.0)
    cancer_coverage_radii: tuple[float, ...] = (15, 50, 100, 150, 200, 250)
    ripley_radii: tuple[float, ...] = (5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 250)
    neighbour_radii: tuple = field(
        default=(
            15.0,
            (15.0, 50.0),
            (50.0, 100.0),
            (100.0, 250.0),
            (100.0, 150.0),
            (150.0, 200.0),
            (200.0, 250.0),
        )
    )
    # Inhomogeneous cross-K (see `inhomogeneous_cross_k`): radius, Gaussian kernel bandwidth
    # and window (the region within `inhom_window_radius`; must be one of `tissue_radii`), in µm.
    inhom_radius: float = 50.0
    inhom_sigma: float = 500.0
    inhom_window_radius: float = 200.0

    def __post_init__(self) -> None:
        """Reject parameters Stage 1 cannot use (before anything is written to stage1_dir)."""
        positive: dict[str, Sequence[float]] = {
            "mpp": [self.mpp],
            "mc_points": [self.mc_points],
            "tissue_radii": self.tissue_radii,
            "cancer_coverage_radii": self.cancer_coverage_radii,
            "ripley_radii": self.ripley_radii,
            "inhom_radius": [self.inhom_radius],
            "inhom_sigma": [self.inhom_sigma],
            "inhom_window_radius": [self.inhom_window_radius],
        }
        for name, values in positive.items():
            if len(values) == 0 or not all(v > 0 for v in values):
                raise ValueError(f"stage1.{name} must be positive (and non-empty): {values}")
        if self.inhom_window_radius not in self.tissue_radii:
            raise ValueError(
                f"stage1.inhom_window_radius ({self.inhom_window_radius}) must be one of "
                f"stage1.tissue_radii {self.tissue_radii}"
            )
        if self.inhom_sigma <= self.inhom_radius:
            raise ValueError(
                f"stage1.inhom_sigma ({self.inhom_sigma}) must be larger than stage1.inhom_radius "
                f"({self.inhom_radius}): the kernel would absorb the co-location K measures"
            )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_config(cls, cfg: dict) -> Stage1Params:
        """Defaults, overridden by the config's optional `stage1:` block (used by Stage 1)."""
        overrides = cfg.get("stage1", {}) or {}
        unknown = set(overrides) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown stage1 parameters: {sorted(unknown)}")
        return cls(**{k: _tuples(v) for k, v in overrides.items()})

    @classmethod
    def from_stage1_dir(cls, stage1_dir: Path) -> Stage1Params:
        """The parameters a Stage 1 output was computed with (`<stage1_dir>/params.json`), as
        Stage 2 uses them. Every parameter must be recorded there."""
        path = Path(stage1_dir) / "params.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: not a Stage 1 output directory")
        recorded = json.loads(path.read_text())
        names = {f.name for f in fields(cls)}
        missing, unknown = names - set(recorded), set(recorded) - names
        if missing or unknown:
            raise ValueError(
                f"{path} does not match this version of Stage 1 (missing {sorted(missing)}, "
                f"unknown {sorted(unknown)}); rerun dcis-spatial-stats into a new stage1_dir"
            )
        return cls(**{k: _tuples(v) for k, v in recorded.items()})


def _tuples(v):
    """Lists (from YAML/JSON) as tuples, recursively."""
    return tuple(_tuples(x) for x in v) if isinstance(v, list) else v


def load_centroids(path: Path, mpp: float) -> tuple[np.ndarray, np.ndarray]:
    """Read a converted `class_inst.json` ({id: [class, [y, x]]}) into (xy_um float32, cell_type int64)."""
    with open(path) as f:
        cells = json.load(f)
    arr = np.array([[v[0], v[1][1], v[1][0]] for v in cells.values()]).astype(np.float32)
    return arr[:, 1:] * np.float32(mpp), arr[:, 0].astype(np.int64)


def coverage_areas_mm2(
    xy: np.ndarray, radii, n_points: int, seed: int, prefix: str
) -> dict[str, float]:
    """Monte Carlo area (mm²) of the region within r of any point, for each r.

    Uniform points in the bounding box of `xy`; the same points (one fresh `default_rng(seed)`) are used
    for every radius.
    """
    if len(xy) == 0:
        return {f"{prefix}_area_r{int(r)}_mm2": 0.0 for r in sorted(radii)}
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    bbox_um2 = (hi[0] - lo[0]) * (hi[1] - lo[1])
    points = np.random.default_rng(seed).uniform(
        low=[lo[0], lo[1]], high=[hi[0], hi[1]], size=(n_points, 2)
    )
    dist, _ = KDTree(xy).query(points)
    return {
        f"{prefix}_area_r{int(r)}_mm2": np.sum(dist <= r) / n_points * bbox_um2 / 1_000_000
        for r in sorted(radii)
    }


def _pairs_within(source: np.ndarray, target: np.ndarray, r: float):
    """(source index, target index, float32 distance) of the source–target pairs that a KD-tree
    query at `r` returns (pairs at distance about r may need a final `dist <= r` filter)."""
    neighbours = KDTree(target).query_ball_point(source, r)
    lengths = np.fromiter((len(n) for n in neighbours), dtype=np.int64, count=len(neighbours))
    src_idx = np.repeat(np.arange(len(source)), lengths)
    tgt_idx = np.fromiter(
        (j for n in neighbours for j in n), dtype=np.int64, count=int(lengths.sum())
    )
    diff = source[src_idx] - target[tgt_idx]
    return src_idx, tgt_idx, np.sqrt(diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1])


def cross_k_unnorm(source: np.ndarray, target: np.ndarray, radii) -> dict[str, float | None]:
    """Unnormalised cross-type Ripley K: (# source–target pairs within r) / (n_source · n_target).

    Pair distances are float32 Euclidean norms of the float32 difference vectors.
    """
    name = f"{CELL_TYPE_NAMES[CANCER]}_to_{CELL_TYPE_NAMES[LYMPHOCYTE]}"
    radii = sorted(radii)
    if len(source) == 0 or len(target) == 0:
        return {f"K_unnorm_{name}_r{int(r)}": None for r in radii}
    _, _, dist = _pairs_within(source, target, max(radii))
    n_pairs = len(source) * len(target)
    return {f"K_unnorm_{name}_r{int(r)}": float(np.sum(dist <= r)) / n_pairs for r in radii}


_INHOM_FINE = 10.0  # µm, pixel of the raster holding the window


def _window_raster(xy: np.ndarray, origin: np.ndarray, shape, radius: float) -> np.ndarray:
    """Boolean raster (`_INHOM_FINE` µm pixels) of the points within `radius` of any cell."""
    occ = np.zeros(shape, dtype=bool)
    ij = np.floor((xy - origin) / _INHOM_FINE).astype(int)
    occ[ij[:, 0], ij[:, 1]] = True
    return ndimage.distance_transform_edt(~occ) * _INHOM_FINE <= radius


def _block_mean(a: np.ndarray, f: int) -> np.ndarray:
    nx, ny = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:nx, :ny].reshape(nx // f, f, ny // f, f).mean(axis=(1, 3))


def _kernel_intensity(pts: np.ndarray, origin: np.ndarray, window: np.ndarray, sigma: float):
    """Leave-one-out, Diggle edge-corrected Gaussian kernel intensity at `pts` (unnormalised).

    Computed on a raster with pixel ≈ sigma/10 and read off bilinearly; floored at 1e-3 × the
    median so that isolated cells do not get infinite weights.
    """
    f = max(1, round(sigma / 10 / _INHOM_FINE))
    res = _INHOM_FINE * f
    win = _block_mean(window.astype(np.float32), f)  # fraction of each coarse pixel inside W
    shape = win.shape
    ij = np.floor((pts - origin) / res).astype(int)
    ij[:, 0] = np.clip(ij[:, 0], 0, shape[0] - 1)
    ij[:, 1] = np.clip(ij[:, 1], 0, shape[1] - 1)
    counts = np.zeros(shape, dtype=np.float64)
    np.add.at(counts, (ij[:, 0], ij[:, 1]), 1.0)
    s_px = sigma / res
    num = ndimage.gaussian_filter(counts, s_px, mode="constant", truncate=4.0)
    den = ndimage.gaussian_filter(win.astype(np.float64), s_px, mode="constant", truncate=4.0)
    coords = ((pts - origin) / res - 0.5).T  # pixel-centre coordinates
    num_at = ndimage.map_coordinates(num, coords, order=1, mode="nearest")
    den_at = ndimage.map_coordinates(den, coords, order=1, mode="nearest")
    self_mass = 1.0 / (2 * np.pi * s_px**2)  # each point's own kernel peak (leave-one-out)
    lam = np.maximum(num_at - self_mass, 0.0) / np.maximum(den_at, 1e-6)
    return np.maximum(lam, 1e-3 * np.median(lam[lam > 0]) if np.any(lam > 0) else 1e-12)


def inhomogeneous_cross_k(
    source: np.ndarray,
    target: np.ndarray,
    both: np.ndarray,
    window_area_mm2: float,
    p: Stage1Params,
) -> dict[str, float | None]:
    """Inhomogeneous cross-type K (Baddeley, Møller & Waagepetersen 2000), cancer → lymphocyte, at
    `p.inhom_radius`, without border correction (like `cross_k_unnorm`):

        K_inhom(r) = 1/|W| · Σ_i Σ_{j: d_ij ≤ r} 1 / (λ_source(x_i) λ_target(x_j))

    W is the region within `p.inhom_window_radius` of any cell in `both` (area `window_area_mm2`);
    λ is a Gaussian kernel intensity with bandwidth `p.inhom_sigma` (`_kernel_intensity`),
    renormalised so that Σ 1/λ(x_i) = |W| (spatstat's normpower = 2). With a constant λ this is
    the homogeneous K = K_unnorm · |W|.
    """
    name = (
        f"K_inhom_s{int(p.inhom_sigma)}_{CELL_TYPE_NAMES[CANCER]}_to_"
        f"{CELL_TYPE_NAMES[LYMPHOCYTE]}_r{int(p.inhom_radius)}"
    )
    if len(source) == 0 or len(target) == 0:
        return {name: None}
    r, w = p.inhom_radius, p.inhom_window_radius
    src, tgt, dist = _pairs_within(source, target, r)
    keep = dist <= r
    src, tgt = src[keep], tgt[keep]
    area_um2 = window_area_mm2 * 1e6
    # raster extent from the float32 coordinates (the shape must not depend on the precision)
    origin = both.min(axis=0).astype(np.float64) - w - 2 * _INHOM_FINE
    shape = tuple(
        np.ceil((both.max(axis=0) + w + 2 * _INHOM_FINE - origin) / _INHOM_FINE).astype(int)
    )
    window = _window_raster(both.astype(np.float64), origin, shape, w)
    lam_s = _kernel_intensity(source.astype(np.float64), origin, window, p.inhom_sigma)
    lam_t = _kernel_intensity(target.astype(np.float64), origin, window, p.inhom_sigma)
    lam_s *= np.sum(1 / lam_s) / area_um2
    lam_t *= np.sum(1 / lam_t) / area_um2
    return {name: float(np.sum((1 / lam_s)[src] * (1 / lam_t)[tgt]) / area_um2)}


def neighbour_counts(query: np.ndarray, target: np.ndarray, radii) -> dict[str, int]:
    """Number of target cells with at least one query cell within r (or between r_min and r_max)."""
    if len(query) == 0 or len(target) == 0:
        nearest = np.empty(0)
    else:
        nearest, _ = KDTree(query).query(target)

    def within(r: float) -> int:
        return int(np.sum(nearest <= r))

    prefix = f"number_of_{CELL_TYPE_NAMES[LYMPHOCYTE]}_near_{CELL_TYPE_NAMES[CANCER]}_at"
    out = {}
    for spec in radii:
        if isinstance(spec, (list, tuple)):
            r_min, r_max = spec
            out[f"{prefix}_r{int(r_min)}_to_r{int(r_max)}"] = within(r_max) - within(r_min)
        else:
            out[f"{prefix}_r{int(spec)}"] = within(spec)
    return out


def slide_stats(xy: np.ndarray, cell_type: np.ndarray, p: Stage1Params) -> dict:
    cancer = xy[cell_type == CANCER]
    lymph = xy[cell_type == LYMPHOCYTE]
    both = xy[np.isin(cell_type, [CANCER, LYMPHOCYTE])]
    regions = coverage_areas_mm2(both, p.tissue_radii, p.mc_points, p.mc_seed, "region")
    return {
        f"count_{CELL_TYPE_NAMES[CANCER]}": len(cancer),
        f"count_{CELL_TYPE_NAMES[LYMPHOCYTE]}": len(lymph),
        **regions,
        **coverage_areas_mm2(
            cancer, p.cancer_coverage_radii, p.mc_points, p.mc_seed, "cancer_coverage"
        ),
        **cross_k_unnorm(cancer, lymph, p.ripley_radii),
        **neighbour_counts(cancer, lymph, p.neighbour_radii),
        **inhomogeneous_cross_k(
            cancer, lymph, both, regions[f"region_area_r{int(p.inhom_window_radius)}_mm2"], p
        ),
    }
