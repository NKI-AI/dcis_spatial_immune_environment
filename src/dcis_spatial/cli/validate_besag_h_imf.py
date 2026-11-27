#!/usr/bin/env python3
"""
Standalone CLI for dcis_spatial.analysis.imf_h_validation.compute_imf_h_summary --
validates the pipeline's WSI/HistoPLUS-derived Besag's H(50) against IMF-derived
per-cell coordinates.

This same computation runs automatically as part of `dcis-run-analysis` (see
dcis_spatial.analysis.descriptive.run_validation); use this script for a quick
standalone check without running the full pipeline. Requires validation.imf_coords_tsv
and validation.tils_csv to be set in your config YAML (see config/nki_89_05.yaml).

Usage:
    dcis-validate-besag-h --config CONFIG [--output-dir DIR]
"""

import argparse
from pathlib import Path

import yaml

from dcis_spatial.analysis.imf_h_validation import compute_imf_h_summary
from dcis_spatial.analysis.preprocessing import load_cohort
from dcis_spatial.analysis.table_maker import _write_besag_h_imf_table
from dcis_spatial.cli._common import check_config, clean_file_errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="the dataset/analysis YAML with real paths (see the README)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./results/imf_validation",
        help="Directory to save the summary table (default: %(default)s)",
    )
    args = parser.parse_args()
    check_config(parser, Path(args.config))
    return args


@clean_file_errors
def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        data_desc_nki = yaml.safe_load(f)

    print("Loading and preprocessing the Stage 1 (WSI-derived) data...")
    df_caco, _ = load_cohort(data_desc_nki)

    print("Computing Besag H(50) IMF validation summary...")
    summary = compute_imf_h_summary(df_caco, data_desc_nki)
    if summary is None:
        raise FileNotFoundError(
            "imf_coords_tsv/tils_csv not configured or not found; check "
            "validation.imf_coords_tsv in nki_89_05.yaml"
        )

    print(summary.to_string())

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_besag_h_imf_table(summary, out_dir / "besag_h_imf_summary.tex")
    print(f"\nSaved summary table to {out_dir / 'besag_h_imf_summary'}.{{csv,tex}}")


if __name__ == "__main__":
    main()
