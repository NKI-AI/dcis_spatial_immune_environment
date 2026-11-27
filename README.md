# DCIS Spatial Immune Environment

Code accompanying **"Lymphocyte spatial arrangement is associated with invasive
recurrence after ductal carcinoma in situ"** (Oerlemans, Mulder, Wesseling,
Menezes, Brunekreef, Lips).

An automated pipeline from H&E whole-slide images to spatial statistics of the
DCIS immune microenvironment, related to invasive recurrence with
conditional logistic regression on a matched case-control cohort. Cells are
segmented with [HistoPLUS](https://github.com/owkin/histoplus); everything else
is computed from the cell centroids.

The clinical data and slides are not public (see
[Data availability](#data-availability)). An anonymised public sample reproduces
the univariable analysis: see [Public data](#public-data).

## Installation

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone --recurse-submodules https://github.com/NKI-AI/dcis_spatial_immune_environment.git
cd dcis_spatial_immune_environment
uv sync --frozen
source .venv/bin/activate
```

The submodule (`third_party/histoplus`) is only needed for cell segmentation in the full
pipeline; for the public data, `--recurse-submodules` can be left out.

## Public data

`dcis_public.json.gz` (189 MB, on [Zenodo](https://doi.org/10.5281/zenodo.24163874)) holds the 181 matched case-control sets of
the paper's main model: per patient the DCIS cells and lymphocytes (x, y in µm, cell
type) and their spatial statistics. No clinical data, no identifiers. Its format is
described in `src/dcis_spatial/public_data.py`. Download it into the repository folder and run,
from there:

```bash
# univariable analysis from the statistics in the file (under a minute)
dcis-run-analysis --config dcis_public.json.gz --output-dir results_public

# optional: recompute the statistics from the cells first (all Stage 1 statistics;
# takes hours)
dcis-spatial-stats --config dcis_public.json.gz --output recomputed.json.gz
dcis-run-analysis --config recomputed.json.gz --output-dir results_recomputed
```

`dcis-spatial-stats` uses all CPUs available to it; set `--workers N` to use fewer.

Expected outcome, in the timestamped folder `<output-dir>/<timestamp>/`:

- `assets/supplement/forest_univariate_full.png`: the univariable forest plot, without the
  clinical rows (181 cases, 392 controls). Besag's H(50) OR 0.82 (0.67–0.99); lymphocyte
  density 0–250 µm OR 1.09 (0.91–1.30).
- `conditional_logistic/univariate_forest/forest_univariate_full.csv`: the same ORs with
  their p-values: H(50) p = 0.040, density p = 0.367.
- `assets/supplement/h_radius_sensitivity.tex`: the H(r) radius
  table, OR 0.78–0.89 for r = 20–200 µm.

All ORs are per standard deviation of the variable (each variable is standardised over the
rows of its model before fitting). ORs, CIs and p-values equal the paper's. "392 controls" counts set memberships: a patient
can be a control in more than one set, and some cases are also a control in another set.
Concordances (C, in the log and in `conditional_logistic/summary_table.md`) equal the
paper's; their bootstrap CIs differ slightly, because the bootstrap draws sets in file order.
Everything else needs the clinical data; the log lists it as `skip (not found)`. Recomputed
statistics are identical to those in the file.

## Full pipeline (private data)

Copy `src/dcis_spatial/config/nki_89_05.yaml` to `nki_89_05_local.yaml` (gitignored) in
the same folder and fill in `metadata_csv` (one row per patient: `ppid`, `svs_filename` and
the labels in `clinical.py::LABEL_KEYS`), `centroids_dir`, `slides_csv`, `stage1_dir` and
`casecontrol.excel` (the matched design: `precision_identifier`, `cacoset`, `controles`);
optionally `validation.*` (IMF/TILs validation) and `tissue_mask_areas_csv`. Pass it to
every command as `--config`.

1. **Segment cells with HistoPLUS** (GPU, own venv). The submodule `third_party/histoplus`
   is a fork with the fix for [owkin/histoplus#26](https://github.com/owkin/histoplus/issues/26)
   ([upstream PR](https://github.com/owkin/histoplus/pull/36)). Weights: HuggingFace
   [`Owkin-Bioptimus/histoplus` at commit `cde2eee`](https://huggingface.co/Owkin-Bioptimus/histoplus/tree/cde2eee81af9e39b03802fc33d4f284733b5ee5e)
   (access request needed).

   ```bash
   uv venv --python 3.10 .venv-histoplus && source .venv-histoplus/bin/activate
   uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
   uv pip install xformers==0.0.32.post2
   uv pip install -e third_party/histoplus
   hf auth login
   histoplus --slides "/path/to/slides/*.svs" --export_dir /path/to/histoplus_output --batch_size 32
   deactivate && source .venv/bin/activate
   ```

2. **Convert** to centroids (confidence ≥ 0.95):
   `dcis-convert-histoplus /path/to/histoplus_output /path/to/centroids_dir`
3. **Slide table** (which slides to use): `dcis-slide-table --config CONFIG`
4. **Stage 1**, spatial statistics per slide (resumable): `dcis-spatial-stats --config CONFIG`
5. **Stage 2**, the analysis (figures, tables, models):
   `dcis-run-analysis --config CONFIG --output-dir /path/to/results`

Stage 2 writes a timestamped folder with all figures and tables, and
`assets/{results,supplement}/` with the paper's figures and tables.

Stage 2 includes the validation of Besag's H(50) against immunofluorescence (IMF) cell
coordinates when `validation.imf_coords_tsv` and `validation.tils_csv` are set. To run only
that validation: `dcis-validate-besag-h --config CONFIG --output-dir /path/to/out`.

The public file was made from the private data with

```bash
dcis-public-export --config <private config with public_export.seed> --output cells.json.gz
dcis-spatial-stats --config cells.json.gz --output dcis_public.json.gz
```

## Development

```bash
uv sync --frozen --extra dev
ruff check src/ tests/ && ruff format --check src/ tests/ && mypy src/ && pytest
```

CI runs these on Python 3.10 and 3.12.

## Data availability

Clinical data and slides: from the corresponding author on reasonable request, with a
data-sharing agreement. Public sample: [Zenodo](https://doi.org/10.5281/zenodo.24163874), DOI 10.5281/zenodo.24163874.

## Citation

Please cite the paper (details to be added on publication).
