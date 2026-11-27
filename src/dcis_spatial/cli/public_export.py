"""Export the cells-only public data file from the private data (see `dcis_spatial.public_data`).

Takes exactly the rows of the main (complete) conditional logistic model, i.e. the matched sets
of the paper's univariable analysis, and writes their DCIS cells and lymphocytes, anonymised.
Running `dcis-spatial-stats --config <output>` on the result adds the statistics: that file is
the one to release.

The randomisation (set, control and cell order, coordinate offsets) is drawn from
`public_export.seed` in the config: keep it in the private local config only, so the export is
reproducible for you but the original set order cannot be recovered from the public file.

Usage: dcis-public-export --config PRIVATE_CONFIG --output cells.json.gz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dcis_spatial import public_data
from dcis_spatial.analysis.preprocessing import (
    analysis_params,
    build_patient_table,
    load_cohort,
    prepare_casecontrol_data,
    stage1_params,
)
from dcis_spatial.analysis.sensitivity import complete_rows
from dcis_spatial.cli._common import check_config, clean_file_errors
from dcis_spatial.spatial_stats import load_centroids


@clean_file_errors
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True, type=Path, help="the private config YAML")
    ap.add_argument(
        "--output", required=True, type=Path, help="the cells-only public file (.json or .json.gz)"
    )
    args = ap.parse_args()
    check_config(ap, args.config)
    public_data.check_suffix(args.output)
    cfg = yaml.safe_load(args.config.read_text())
    seed = (cfg.get("public_export") or {}).get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        ap.error(
            f"{args.config} needs public_export.seed (an integer, kept private), e.g. "
            "python -c 'import secrets; print(secrets.randbits(64))'"
        )

    df, caco_df = load_cohort(cfg)
    cc = prepare_casecontrol_data(build_patient_table(df, caco_df), caco_df)
    clin = (
        cfg.get("casecontrol", {}).get("baseline_variables") or cfg["models"]["baseline_variables"]
    )
    rows = complete_rows(cc, clin + cfg["models"]["independent_variables"])
    print(
        f"  Main model rows: {rows['cacoset'].nunique()} sets, {int(rows['case'].sum())} cases, "
        f"{int((rows['case'] == 0).sum())} control memberships, {rows['ppid'].nunique()} patients"
    )

    params = stage1_params(cfg)
    slides = pd.read_csv(cfg["slides_csv"]).set_index("ppid")["centroids"]

    def load_cells(ppid: str):
        return load_centroids(Path(slides[ppid]), params.mpp)

    a = analysis_params(cfg)
    analysis = {
        "tissue_area_radius": a["tissue_area_radius"],
        "h_sensitivity_radii": a["h_sensitivity_radii"],
    }
    doc = public_data.build_cells_doc(
        rows, load_cells, params, analysis, np.random.default_rng(seed)
    )
    public_data.write(args.output, doc)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
