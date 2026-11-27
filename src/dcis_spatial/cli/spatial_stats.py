"""Stage 1: spatial statistics for every slide in the slide table.

Writes, under `stage1_dir`:
  params.json            the statistics' parameters (a rerun into the same directory must use the same ones)
  slides/<slide>.json    one result per slide, written as soon as the slide is done; slides that already
                         have a result are skipped, so an interrupted run resumes where it stopped
  spatial_stats.parquet  all slides, one row per patient (index `ppid`), sorted by ppid

Usage: dcis-spatial-stats --config CONFIG [--workers N]

Given the public data file instead of a config (`--config public.json.gz`, see
`dcis_spatial.public_data`), it recomputes every entry's statistics from its cells and writes the
file with them to `--output` (default: `<name>_stage1.json.gz` next to the input).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

from dcis_spatial import public_data
from dcis_spatial.cli._common import check_config, clean_file_errors, positive_int
from dcis_spatial.spatial_stats import Stage1Params, load_centroids, slide_stats


def _json_params(p: Stage1Params) -> dict:
    return json.loads(json.dumps(p.to_dict()))


def compute_slide(centroids: str, p: Stage1Params) -> dict:
    xy, cell_type = load_centroids(Path(centroids), p.mpp)
    return slide_stats(xy, cell_type, p)


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def run(slides: pd.DataFrame, out_dir: Path, p: Stage1Params, workers: int) -> pd.DataFrame:
    slide_dir = out_dir / "slides"
    slide_dir.mkdir(parents=True, exist_ok=True)
    params_file = out_dir / "params.json"
    if params_file.exists():
        if json.loads(params_file.read_text()) != _json_params(p):
            raise ValueError(f"{params_file} holds different parameters; use a new stage1_dir")
    else:
        _write_json(params_file, _json_params(p))

    todo = [
        r
        for r in slides.itertuples(index=False)
        if not (slide_dir / f"{r.svs_filename}.json").exists()
    ]
    print(
        f"{len(slides)} slides, {len(slides) - len(todo)} already done, {len(todo)} to compute",
        flush=True,
    )
    t0 = time.time()
    with ProcessPoolExecutor(max(1, workers)) as ex:
        futures = {ex.submit(compute_slide, r.centroids, p): r for r in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            r = futures[fut]
            _write_json(
                slide_dir / f"{r.svs_filename}.json",
                {"ppid": r.ppid, "svs_filename": r.svs_filename, **fut.result()},
            )
            print(f"  [{i}/{len(todo)}] {r.svs_filename} ({time.time() - t0:.0f} s)", flush=True)

    records = [
        json.loads((slide_dir / f"{svs}.json").read_text()) for svs in slides["svs_filename"]
    ]
    table = pd.DataFrame(records).set_index("ppid").sort_index()
    if table.index.duplicated().any():
        raise ValueError(
            f"patients with several slides: {sorted(table.index[table.index.duplicated()])}"
        )
    return table


def _usable_cpus() -> int:
    """CPUs this process may run on (fewer than os.cpu_count() under SLURM or taskset)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        return os.cpu_count() or 1


@clean_file_errors
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--config", required=True, type=Path, help="config YAML, or the public data file"
    )
    ap.add_argument(
        "--workers",
        type=positive_int,
        default=_usable_cpus(),
        help="parallel processes (default: the CPUs this process may use)",
    )
    ap.add_argument("--output", type=Path, help="public data file only: where to write the result")
    args = ap.parse_args()
    check_config(ap, args.config, public_ok=True)
    if public_data.is_public_file(args.config):
        out = args.output or args.config.with_name(
            args.config.name.removesuffix(".gz").removesuffix(".json") + "_stage1.json.gz"
        )
        public_data.check_suffix(out)
        if out.resolve() == args.config.resolve():
            raise ValueError("--output must differ from the input file")
        doc = public_data.add_stats(public_data.read(args.config), args.workers)
        public_data.write(out, doc)
        print(f"Wrote {out}")
        return
    if args.output:
        ap.error("--output is only for the public data file")
    cfg = yaml.safe_load(args.config.read_text())
    slides = pd.read_csv(cfg["slides_csv"])
    out_dir = Path(cfg["stage1_dir"])
    table = run(slides, out_dir, Stage1Params.from_config(cfg), args.workers)
    table.to_parquet(out_dir / "spatial_stats.parquet")
    print(
        f"Wrote {out_dir / 'spatial_stats.parquet'}: {table.shape[0]} patients × {table.shape[1]} columns"
    )


if __name__ == "__main__":
    main()
