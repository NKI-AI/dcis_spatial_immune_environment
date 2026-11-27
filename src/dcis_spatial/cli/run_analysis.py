#!/usr/bin/env python3
"""
Stage 2: run the full DCIS spatial cell statistics analysis pipeline.

Loads pre-computed spatial statistics (`spatial_stats.parquet`, produced by `dcis-spatial-stats`),
applies preprocessing, and saves all plots and tables to a timestamped output
directory.

The NKI cohort is described by a copy of config/nki_89_05.yaml with the real paths filled in
(see the README), passed as --config.

Given the public data file instead of a config (`--config public.json.gz`, see
`dcis_spatial.public_data`), it runs the univariable analysis only, from the statistics in that
file, with the bundled config's model variables and analysis parameters.

Usage:
    dcis-run-analysis --config dcis_public.json.gz --output-dir results_public
    dcis-run-analysis --config src/dcis_spatial/config/nki_89_05_local.yaml --output-dir /path/to/results
"""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for saving figures

import yaml

from dcis_spatial.cli._common import check_config, clean_file_errors

# model variables and analysis parameters for the public data file
BUNDLED_CONFIG = Path(__file__).resolve().parent.parent / "config" / "nki_89_05.yaml"

from dcis_spatial import public_data
from dcis_spatial.analysis.casecontrol import run_casecontrol, run_casecontrol_public
from dcis_spatial.analysis.descriptive import run_all_analyses
from dcis_spatial.analysis.preprocessing import build_patient_table, load_cohort
from dcis_spatial.utils.export import export_overleaf_assets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="the public data file, or the dataset/analysis YAML with real paths (see the README)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./results",
        help="Parent output directory (default: %(default)s)",
    )
    parser.add_argument(
        "--stage1-dir",
        type=str,
        default=None,
        help="Override stage1_dir from the config (directory holding spatial_stats.parquet)",
    )
    args = parser.parse_args()
    check_config(parser, Path(args.config), public_ok=True)
    if args.stage1_dir and public_data.is_public_file(Path(args.config)):
        parser.error("--stage1-dir does not apply to the public data file")
    return args


@clean_file_errors
def main() -> None:
    args = parse_args()

    config_path = Path(args.config)
    public = public_data.is_public_file(config_path)
    if public:
        doc = public_data.read(config_path)
        cc = public_data.to_casecontrol_frame(doc)  # validated before any output is written
    else:
        # load the private data first, so missing input paths fail before any output is written
        with open(config_path) as f:
            data_desc_nki = yaml.safe_load(f)
        if args.stage1_dir:
            # one Stage 1 directory for everything (statistics and its params.json)
            data_desc_nki["stage1_dir"] = args.stage1_dir
        df_caco, caco_df = load_cohort(data_desc_nki)

    output_root = Path(args.output_dir)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_out = output_root / timestamp
    run_out.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {run_out}")

    if public:
        print(f"Public data file {config_path}: univariable analysis only (no clinical data)")
        cfg = yaml.safe_load(BUNDLED_CONFIG.read_text())
        cfg["analysis"] = {
            "tissue_area_radius": doc["analysis"]["tissue_area_radius"],
            "h_sensitivity_radii": doc["analysis"]["h_sensitivity_radii"],
        }
        run_casecontrol_public(cc, cfg, run_out / "conditional_logistic")
        export_overleaf_assets(run_out)
        print(f"\nDone. All outputs saved to: {run_out}")
        return

    # -------------------------------------------------------------------
    # NKI dataset (primary — ALL analyses restricted to CaCo set)
    # -------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"Dataset: {data_desc_nki['display_name']}")
    print(f"{'=' * 60}")
    print(f"  CaCo set: {len(df_caco)} patients")

    # One row per patient, case/control flag from the CaCo design. Reused for
    # both the descriptive analyses below and the regression specs further down.
    df_patients = build_patient_table(df_caco, caco_df)

    dataset_out = run_out / data_desc_nki["name"]

    # Descriptive, cell density, KW, Ripley, radial density — all on df_patients
    run_all_analyses(df_patients, data_desc_nki, dataset_out)

    # -------------------------------------------------------------------
    # Conditional logistic regression (matched design)
    # -------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print("Conditional logistic regression analysis")
    print(f"{'=' * 60}")
    run_casecontrol(df_patients, caco_df, data_desc_nki, run_out / "conditional_logistic")

    export_overleaf_assets(run_out)
    print(f"\nDone. All outputs saved to: {run_out}")


if __name__ == "__main__":
    main()
