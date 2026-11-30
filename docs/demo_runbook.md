# Demo Runbook

Run these commands from the repository root.

## 1. Use the Python 3.12.12 environment

```powershell
$python = "$env:LOCALAPPDATA\retail-architecture-v2-venv\Scripts\python.exe"
& $python --version
uv pip check --python $python
```

When rebuilding a Windows Python 3.12.12 environment, install the CPU wheel first and then the V2 lock. Reuse the checkpoint environment when available.

```powershell
uv pip install --no-cache --python $python "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
uv pip install --no-cache --python $python -r requirements-v2.lock.txt
uv pip check --python $python
```

## 2. Run tests

```powershell
& $python -m pytest tests -q
```

## 3. Run the demo pipeline

```powershell
.\run_demo_pipeline.ps1 -Python $python
```

Demo mode uses smaller synthetic datasets, faster deep-model settings, serial-safe classical model settings, and explicit small-sample handling in drift monitoring. The launcher scopes the override to the demo invocation. Direct execution with `& $python -m src.orchestrator` uses `config/app_config.yaml` unless `RETAIL_RUNTIME_MODE` is set.

New runs publish Bronze, Silver and Gold Parquet alongside the existing CSV and SQLite outputs. Set `medallion_enabled: false` in `config/storage_config.yaml` to run without generating additional Parquet files.

## 4. Launch the dashboard

```powershell
& $python -m streamlit run app/streamlit_app.py
```

Choose **Data Architecture Control Centre** in the sidebar and select a pipeline run. The page shows run status, quality results, lineage, and dataset previews. See the [V2 milestone record](retail_v2_milestones.md) for benchmark results and the data model.
