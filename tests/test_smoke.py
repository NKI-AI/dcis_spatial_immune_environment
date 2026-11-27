"""Smoke tests: every module imports cleanly and every console script's --help runs."""

import subprocess
import sys

import pytest

MODULES = [
    "dcis_spatial",
    "dcis_spatial.spatial_stats",
    "dcis_spatial.clinical",
    "dcis_spatial.analysis.preprocessing",
    "dcis_spatial.analysis.labels",
    "dcis_spatial.analysis.descriptive",
    "dcis_spatial.analysis.spatial",
    "dcis_spatial.analysis.casecontrol",
    "dcis_spatial.analysis.sensitivity",
    "dcis_spatial.analysis.table_maker",
    "dcis_spatial.analysis.imf_h_validation",
    "dcis_spatial.utils.export",
    "dcis_spatial.utils.io",
    "dcis_spatial.utils.plotting",
    "dcis_spatial.utils.prediction_models",
    "dcis_spatial.utils.stats",
    "dcis_spatial.cli.convert_histoplus",
    "dcis_spatial.cli.slide_table",
    "dcis_spatial.cli.spatial_stats",
    "dcis_spatial.cli.run_analysis",
    "dcis_spatial.cli.validate_besag_h_imf",
    "dcis_spatial.cli.public_export",
    "dcis_spatial.public_data",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    __import__(module)


CONSOLE_SCRIPTS = [
    "dcis-convert-histoplus",
    "dcis-slide-table",
    "dcis-spatial-stats",
    "dcis-run-analysis",
    "dcis-validate-besag-h",
    "dcis-public-export",
]


@pytest.mark.parametrize("script", CONSOLE_SCRIPTS)
def test_console_script_help(script):
    result = subprocess.run([script, "--help"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_cli_modules_runnable_with_python_dash_m():
    result = subprocess.run(
        [sys.executable, "-m", "dcis_spatial.cli.spatial_stats", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
