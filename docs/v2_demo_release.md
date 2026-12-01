# Retail Intelligence Platform V2 public demo release

## Release assessment

The Streamlit source button at [the existing public URL](https://retail-decision-support-demo.streamlit.app/) resolved to `Jaletarfasa/retail-decision-support-system`, branch `main`, entrypoint `app/streamlit_app.py`. The public app displayed the original 19-view menu and an empty Data Architecture Control Centre. The public source link identified the configured branch and file. The exact deployed SHA and configured Python version require owner-side confirmation.

The clean clone started from `43bac78` on `main`, which already contains the V2 checkpoint `562cd7a` and Windows validation `a4a7e39`. The older `fabric-n8n-merge` remote branch was present. The release is isolated on `feature/v2-demo-release`. This audit covers the GitHub source and the accessible public app. Uncommitted files on other devices were inaccessible.

| Status | Scope |
| --- | --- |
| Implemented upstream | Bronze source snapshots, Silver dimensions and daily sales fact, Gold store sales aggregate, DuckDB Parquet with Zstandard compression, source contracts, dataset lineage, run-level diagnostics, demo launcher isolation and legacy CSV and SQLite exports. |
| Included in this release | Eight dashboard sections with existing views preserved, executive KPIs with source and units, layer-filtered catalog, row previews, source contract checks, per-layer stored bytes, benchmark records and model, forecast, inventory, site, commercial and monitoring outputs from one bundled V2 run. |
| Prototype or planned | Live Fabric and n8n execution, external contract enforcement, column-level lineage, historical dimensions, access enforcement, cloud orchestration, retention and recovery from abrupt termination. |

## Data and metric provenance

- The generated run `run_20261201_093334_132444` used `RETAIL_RUNTIME_MODE=demo` against the pipeline at `43bac78` on Linux with Python 3.12.14, DuckDB 2.0.0 and CPU PyTorch 2.15.0. The bundle retains the manifest, all nine Parquet files and nine dashboard-facing CSV exports. It omits the run's database, feature sample and duplicate CSV source snapshots. The manifest's Parquet paths and sizes match the bundle.
- V2 demo model comparison selected ElasticNet. The public legacy executive summary reports LightGBM from a different synthetic decision snapshot. The legacy model-comparison table and executive test results also report distinct exports and should retain their own labels. WMAPE is displayed as a percentage on the executive cards and remains a ratio in the model-comparison export.
- The legacy executive cards use the corresponding rows in `dashboard_executive_summary.csv`. The selected-site count can be cross-checked with `outputs/optimized_site_selection.csv`. Legacy forecast-unit totals sum `forecast_units` within each table's grain. Legacy inventory units sum `recommended_reorder_qty`. Model and monitoring row counts come from their page tables under the active filters. The legacy best MAE is the minimum `mae` in the model-comparison table.
- The bundled V2 site result uses the existing fractional linear optimization. The legacy public site example uses a distinct binary budget scenario. Promotion comparisons are descriptive. V2 monitoring displays recorded checks and decisions. Layer row totals count records across datasets with different grains.
- `retail_v2_benchmarks.csv` transcribes the four timed samples from [the milestone record](retail_v2_milestones.md). Performance varies across samples. The new snapshot has its own run identifier.

## Preview and release

1. Review the branch diff and run tests in a full pipeline environment. For a UI-only Linux preview, install root `requirements.txt` with Python 3.12 and run `python -m streamlit run app/streamlit_app.py`. The Windows model environment remains documented in the [demo runbook](demo_runbook.md).
2. Verify the configured Python version in the existing Streamlit workspace. Check the release branch in a Linux environment matching it before a production merge. The browser can inspect the public source settings, while the owner workspace exposes the runtime and build logs.
3. After approval, merge through GitHub using the existing `main` deployment. Keep the existing app and URL. Check build logs and exercise the Architecture, Forecasting, Inventory and Monitoring views on the public URL.
4. If smoke checks fail, revert the release commit or merge commit through a normal GitHub PR. Preserve Git history and the app configuration. After the revert deploys, verify the original dashboard and source binding at the same URL.

## Validation results

- Local Linux full suite passed all 19 tests. Navigation coverage traversed all 24 views and exercised layer selection and Parquet previews. Artifact checks verified all nine file sizes and row counts, the five passing contracts, consistent Bronze, Silver and Gold unit totals, and the model selected by minimum MAE.
- Python 3.12.14 in a fresh Linux virtual environment installed the five direct Cloud requirements, passed `pip check`, returned a healthy local Streamlit endpoint and loaded all 24 views without importing the training stack.
- A fresh standard-mode run `run_20261201_093511_374711` completed on Linux and evaluated seven candidates. Histogram Gradient Boosting was selected. Bronze, Silver, Gold and SQLite each reconciled to 155,450 sold units. These results corroborate the recorded standard-run checks. The public bundle uses the smaller demo run.
- The public bundle contains 192,871 bytes of files, including 182,622 bytes of Parquet. No additional training dependencies, persistent database or duplicate source CSVs are shipped with it.

## Confirmed Community Cloud runtime

The existing app's startup logs report Python 3.14.10. The follow-up release commit uses the pandas and Matplotlib versions observed in those logs for Python 3.14 and pins PyArrow 24.0.0 to match Streamlit's replacement. A clean Linux Python 3.14.10 environment installed the requirements from wheels, passed dependency checks, loaded all 24 views in the two dashboard release tests, and returned a healthy local Streamlit endpoint. The original full pipeline suite was validated separately on Python 3.12.
