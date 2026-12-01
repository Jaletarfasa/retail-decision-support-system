import json
from pathlib import Path

import duckdb
import pandas as pd
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "artifacts/demo/v2"


def test_bundled_run_reconciles():
    manifest = json.loads((SNAPSHOT / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    architecture = manifest["architecture"]
    assert architecture["classification"] == "synthetic"
    assert len(architecture["validation"]) == 5
    assert not any(architecture["validation"].values())
    assert len(architecture["datasets"]) == 9

    with duckdb.connect(config={"threads": 1}) as connection:
        for entry in architecture["datasets"]:
            path = SNAPSHOT / entry["path"]
            assert path.stat().st_size == entry["bytes"]
            assert connection.read_parquet(str(path)).count("*").fetchall() == [(entry["rows"],)]
        totals = [
            connection.read_parquet(str(SNAPSHOT / source)).sum("units_sold").fetchall()
            for source in (
                "bronze/sales_transactions.parquet",
                "silver/fact_daily_sales.parquet",
                "gold/daily_store_sales.parquet",
            )
        ]
        assert totals[0] == totals[1] == totals[2]
    comparison = pd.read_csv(SNAPSHOT / "selection/model_comparison.csv")
    assert comparison.loc[comparison["mae"].idxmin(), "model_name"] == manifest["champion_model"]


def test_dashboard_navigation_and_preview(monkeypatch):
    monkeypatch.chdir(ROOT.parent)
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=20).run()
    assert not app.exception
    summary = pd.read_csv(ROOT / "dashboard_executive_summary.csv").set_index("metric")["value"]
    assert [metric.value for metric in app.metric] == [
        summary["champion_model_type"],
        f"{float(summary['champion_test_mae']):.4f}",
        f"{float(summary['champion_test_wmape']):.2%}",
        f"{float(summary['num_selected_sites']):,.0f}",
    ]

    sections = app.sidebar.selectbox[0].options
    assert len(sections) == 8
    for section in sections:
        app.sidebar.selectbox[0].select(section).run()
        assert not app.exception, section
        for view in app.sidebar.radio[0].options:
            app.sidebar.radio[0].set_value(view).run()
            assert not app.exception, view
            assert not app.error, view
            if view.startswith("V2 Run") or view == "Promotion and Assortment":
                assert app.dataframe, view

    app.sidebar.selectbox[0].select("Data Architecture").run()
    app.sidebar.radio[0].set_value("Data Architecture Control Centre").run()
    assert not app.exception
    assert any(len(table.value) == 100 for table in app.dataframe)
    layer = next(box for box in app.selectbox if box.label == "Storage layer")
    layer.select("gold").run()
    preview = next(box for box in app.selectbox if box.label == "Preview up to 100 rows")
    assert preview.options == ["gold/daily_store_sales"]
    assert not app.error
    assert any(len(table.value) == 100 for table in app.dataframe)
