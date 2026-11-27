"""Build the slide table: one row per slide with its patient and converted-centroid file.

Reads `metadata_csv` (columns `ppid`, `svs_filename`) and looks up each slide's
`<svs_filename>/class_inst.json` in `centroids_dir`, first at the top level and then one directory
down (e.g. `Extra/`). Writes `slides_csv` with columns ppid, svs_filename, centroids.

Usage: dcis-slide-table --config CONFIG
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from dcis_spatial.cli._common import check_config, clean_file_errors


def find_centroids(centroids_dir: Path, svs_filename: str) -> list[Path]:
    top = centroids_dir / svs_filename / "class_inst.json"
    if top.exists():
        return [top]
    return sorted(centroids_dir.glob(f"*/{svs_filename}/class_inst.json"))


def build_slide_table(metadata_csv: Path, centroids_dir: Path) -> pd.DataFrame:
    meta = pd.read_csv(metadata_csv, usecols=["ppid", "svs_filename"]).dropna(
        subset=["svs_filename"]
    )
    rows, missing = [], []
    for ppid, svs in meta.itertuples(index=False):
        found = find_centroids(centroids_dir, svs)
        if not found:
            missing.append(svs)
            continue
        if len(found) > 1:
            raise ValueError(f"{svs}: several centroid files {found}")
        rows.append({"ppid": ppid, "svs_filename": svs, "centroids": str(found[0])})
    table = pd.DataFrame(rows).sort_values(["ppid", "svs_filename"], ignore_index=True)
    print(
        f"{len(table)} slides ({table['ppid'].nunique()} patients); {len(missing)} slides without centroids"
    )
    return table


@clean_file_errors
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    check_config(ap, args.config)
    cfg = yaml.safe_load(args.config.read_text())
    table = build_slide_table(Path(cfg["metadata_csv"]), Path(cfg["centroids_dir"]))
    out = Path(cfg["slides_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
