# Retail V2 milestone record

## November 27, 2026 · Baseline recovery

The checkout was clean on `feature/data-architecture-v2` at `5c85c98`. The supplied PDF records an earlier state with missing PyTorch. The existing Python 3.12.12 environment already contained CPU PyTorch 2.15.0+cpu and passed the 64-package compatibility check. Free space at intake was about 8.99 GB.

The runtime resolver gives `RETAIL_RUNTIME_MODE` precedence over YAML. The original PowerShell demo launcher left that override in the calling session. The launcher now restores the previous environment and working directory even on failure, accepts an explicit interpreter, and propagates a failed pipeline exit. The runtime tests isolate YAML defaults and separately exercise an intentional override. The baseline suite passed all 15 tests, and the measured demo restored the caller's `standard` setting.

## Dependency lock and benchmark

`requirements-baseline.lock.txt` captures the verified Windows Python 3.12.12 environment. `requirements-v2.lock.txt` includes that snapshot and pins DuckDB 2.0.0. The DuckDB wheel download was 14.7 MiB and used no retained package cache. The V2 environment passed the 65-package compatibility check. See the [demo runbook](demo_runbook.md) for the explicit interpreter and CPU wheel source.

| Demo run | Wall time | Run files | Total bytes | Parquet bytes |
| --- | ---: | ---: | ---: | ---: |
| `run_20261127_055131` · legacy | 39.61 s | 20 | 1,172,732 | 0 |
| `run_20261127_055336_190711` · V2 | 24.52 s | 29 | 1,358,479 | 182,499 |

Timings are single PowerShell stopwatch samples covering launcher startup, model fitting, optimization, monitoring and file writes. Both runs used the same demo YAML and generated 4,320 sales rows. Runtime variance and cache effects were uncontrolled. The V2 files added 185,747 bytes in total, or 15.8% over the legacy run.

| Model | MAE | RMSE | WMAPE | Bias | R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| ElasticNet | 0.907260 | 1.164786 | 72.5376% | 0.007467 | 0.044568 |
| MLP | 0.934772 | 1.199161 | 74.7373% | 0.041629 | -0.012656 |
| Entity embedding | 0.955288 | 1.222170 | 76.3776% | 0.024215 | -0.051891 |

Both runs selected ElasticNet and produced identical model comparison metrics. The WMAPE column above displays the stored ratio as a percentage.

## Storage, modelling and governance

- Bronze stores five pipeline source snapshots, including the two calculated sales measures already used in legacy exports.
- Silver uses run-scoped store and SKU dimension snapshots. The daily sales fact references their existing identifiers and has one row per date, store and SKU.
- Gold publishes additive units, sales and gross-margin measures at date and store grain. Forecasting and optimization continue through their existing orchestration and export paths.
- DuckDB writes one Zstandard-compressed Parquet file per dataset and reads previews in process. Its connections are limited to one thread. Parquet and manifest files are published through temporary files followed by replacement. There is no persistent DuckDB copy of the data. CSV and SQLite remain available to existing consumers.
- The versioned source contract checks presence, required keys, nulls, uniqueness, identifier types, sales dates, units and prices, and store/SKU reference integrity. Invalid source data is logged, the manifest records a failed run, and Silver and Gold publication stops.
- The run manifest records dataset grain, path, counts, size, parent datasets, contract version, quality results, ownership and synthetic classification. The Streamlit Data Architecture Control Centre displays those records and previews up to 100 rows. Old manifests remain selectable.

The local warehouse and fixture testing patterns were informed by the MIT-licensed [dlt-dbt-duckdb template](https://github.com/Ddscully/dlt-dbt-duckdb-template). Contract metadata draws on the [Open Data Contract Standard](https://bitol.io/odcs/), and Parquet storage uses the documented [DuckDB APIs](https://duckdb.org/docs/data/parquet). No upstream project code was imported. The template requires Python 3.13 and a larger stack, so the implementation uses the current Python 3.12.12 project and adds DuckDB alone.

## Open issues

- Use more controlled, paired samples before drawing performance conclusions. Both measured workloads are synthetic.
- The lock was verified on Windows with Python 3.12.12. Cross-platform verification remains open.
- Contract metadata applies to synthetic run data. Historical dimension tracking, external-source contracts, column-level lineage and access enforcement remain future work.
- An abrupt process kill, power loss, or storage failure can still leave a run marked `started`. Outputs remain in the run directory for inspection. No automatic retention or cleanup is enabled.


## Verification

- The final full suite passed 17 tests in 26.19 seconds with the demo environment override present.
- Integration coverage includes Parquet round trips, recorded file sizes, Gold unit reconciliation, legacy SQLite reads, and rejection of duplicate sales keys before Silver and Gold publication.
- All 17 legacy CSV exports outside the expanded quality report matched byte for byte, including model comparison and site optimization outputs.
- Streamlit AppTest verified navigation, the V2 catalogue, a 100-row preview, and the legacy-run fallback.

## November 30, 2026 · Standard-mode benchmark

Executed the normal entry point from the repository root with Python 3.12.12 and no `RETAIL_RUNTIME_MODE` override. The standard configuration ran all seven forecasting candidates and completed as `run_20261130_000435_999640` in **328.32 seconds**. The stopwatch covered process startup, the full pipeline, and artifact writes. This is one synthetic standard-mode sample.

The run wrote **29 files totaling 30,770,436 bytes**, including **5,286,046 bytes of Parquet** across nine Bronze, Silver, and Gold datasets. DuckDB verified every Parquet row count against the manifest. All five source contracts passed. The 144,000-row Silver fact and 3,600-row Gold aggregate both totaled 155,450 units, matching legacy SQLite sales. The legacy site optimization export was present.

| Model | MAE | RMSE | WMAPE | Bias | R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Histogram Gradient Boosting | 0.835762 | 1.077355 | 76.9972% | -0.001284 | 0.067615 |
| XGBoost | 0.838059 | 1.078311 | 77.2089% | 0.002464 | 0.065959 |
| ElasticNet | 0.841890 | 1.087003 | 77.5618% | -0.002025 | 0.050842 |
| MLP | 0.845529 | 1.079860 | 77.8971% | 0.042625 | 0.063274 |
| Entity embedding | 0.855646 | 1.091276 | 78.8291% | 0.033496 | 0.043364 |
| Random Forest | 0.870424 | 1.102982 | 80.1906% | 0.085161 | 0.022731 |
| Extra Trees | 0.876407 | 1.111650 | 80.7418% | 0.080895 | 0.007310 |

The selected model was Histogram Gradient Boosting. The V2 lock still resolved offline with no changes to the existing environment, and all 65 packages remained compatible. All 17 tests passed in 23.48 seconds, and Streamlit AppTest verified the standard-run catalogue and 100-row preview. The repeat standard run is recorded below. A fresh Windows Python 3.12.12 environment installed all 65 pinned packages and passed all 17 tests.

## November 30, 2026 · Failed-run diagnostics and retry

Once the initial run manifest exists, the orchestrator records caught exceptions and keyboard interrupts as `failed`. The manifest includes the failing stage, exception type and message, source validation results already available, and the catalogue entries for Parquet files already published. The original exception is raised so the CLI still exits unsuccessfully. If recording the failed manifest also fails, the original exception carries a note about the manifest write.

The Data Architecture Control Centre shows the failing stage and exception, and keeps the previews available for published files. The smoke test exercises a duplicate source key and a forecasting exception. It verifies that a subsequent successful invocation gets a new directory and leaves the earlier failed manifest and feature sample intact. All 17 tests passed, and Streamlit AppTest displayed the forecasting error and retained Parquet preview.

## November 30, 2026 · Repeat standard-mode benchmark

The same standard entry point completed as `run_20261130_001439_327670` in **218.63 seconds** after the diagnostics change, versus 328.32 seconds for the first sample. Both samples used Python 3.12.12, the pinned package set, and the same synthetic standard configuration. Runtime varied between these two samples, which were taken under uncontrolled conditions.

The repeat produced 29 files totaling 30,770,468 bytes, including 5,286,046 Parquet bytes. All 18 CSV files, including model comparison and site optimization, matched the first standard run byte for byte. DuckDB verified all nine manifest row counts, and the 144,000 Silver sales rows reconciled to 155,450 units in Gold and legacy SQLite.
