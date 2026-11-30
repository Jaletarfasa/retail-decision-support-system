from __future__ import annotations

import os
from pathlib import Path
import yaml
import pandas as pd

from src.utils import make_run_id
from src.storage import RunStorage
from src.data_generation import (
    generate_store_metadata,
    generate_sku_metadata,
    generate_inventory_snapshot,
    generate_candidate_sites,
    generate_daily_sales,
)
from src.validation import SALES_KEY, SOURCE_KEYS, run_source_validations
from src.feature_engineering import build_features
from src.forecasting import time_split, fit_and_score_models
from src.model_selection import build_model_comparison, select_champion_and_challenger
from src.promotion_analytics import build_promotion_summary
from src.assortment_health import build_assortment_health_summary
from src.inventory import build_inventory_recommendations
from src.site_scoring import score_candidate_sites
from src.optimization import optimize_sites
from src.monitoring import run_drift_monitor
from src.retraining import should_retrain, build_retraining_audit
from src.reporting import build_executive_summary
from src.dashboard_data import build_store_dashboard, build_department_dashboard


def _deep_merge_dict(base: dict, overrides: dict) -> dict:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_runtime_settings(app_cfg: dict, model_cfg: dict, monitoring_cfg: dict) -> tuple[str, dict, dict, dict]:
    runtime_mode = os.environ.get("RETAIL_RUNTIME_MODE", app_cfg.get("runtime_mode", "standard")).strip().lower()
    data_defaults = {
        "n_stores": 30,
        "n_skus": 60,
        "n_sites": 20,
        "n_days": 120,
        "budget_limit": 75000.0,
    }

    if runtime_mode == "demo":
        data_cfg = _deep_merge_dict(data_defaults, app_cfg.get("demo_data", {}))
        runtime_model_cfg = _deep_merge_dict(model_cfg, model_cfg.get("demo_overrides", {}))
        runtime_monitoring_cfg = _deep_merge_dict(monitoring_cfg, monitoring_cfg.get("demo_overrides", {}))
        return runtime_mode, data_cfg, runtime_model_cfg, runtime_monitoring_cfg

    return runtime_mode, data_defaults, model_cfg, monitoring_cfg


def main() -> None:
    app_cfg = yaml.safe_load(Path("config/app_config.yaml").read_text())
    model_cfg = yaml.safe_load(Path("config/model_config.yaml").read_text())
    monitoring_cfg = yaml.safe_load(Path("config/monitoring_config.yaml").read_text())
    storage_cfg = yaml.safe_load(Path("config/storage_config.yaml").read_text())
    runtime_mode, data_cfg, runtime_model_cfg, runtime_monitoring_cfg = _resolve_runtime_settings(app_cfg, model_cfg, monitoring_cfg)

    medallion = storage_cfg.get("medallion_enabled", False)
    run_id = make_run_id()
    storage = RunStorage(storage_cfg["artifact_root"], run_id)
    manifest = {
        "run_id": run_id, "status": "started", "app_version": app_cfg["app_version"],
        "runtime_mode": runtime_mode,
    }
    storage.write_manifest(manifest)

    try:
        _run_pipeline(storage, manifest, data_cfg, runtime_model_cfg, runtime_monitoring_cfg, medallion)
        manifest["stage"] = "publish_manifest"
        manifest["status"] = "completed"
        storage.write_manifest(manifest)
    except (Exception, KeyboardInterrupt) as error:
        manifest["status"] = "failed"
        manifest["error"] = {"type": type(error).__name__, "message": str(error)}
        try:
            storage.write_manifest(manifest)
        except Exception as manifest_error:
            error.add_note(f"Could not record the failed run: {manifest_error}")
        raise

    print(f"Run complete: {run_id}")


def _run_pipeline(
    storage: RunStorage, manifest: dict, data_cfg: dict,
    runtime_model_cfg: dict, runtime_monitoring_cfg: dict, medallion: bool,
) -> None:
    datasets = []
    if medallion:
        manifest["architecture"] = {
            "contract_version": "1",
            "owner": "Retail Intelligence Platform",
            "classification": "synthetic",
            "validation": {},
            "datasets": datasets,
        }

    manifest["stage"] = "generate_sources"
    stores = generate_store_metadata(data_cfg["n_stores"])
    skus = generate_sku_metadata(data_cfg["n_skus"])
    inventory = generate_inventory_snapshot(stores["store_id"], skus["sku_id"])
    sites = generate_candidate_sites(data_cfg["n_sites"])
    sales = generate_daily_sales(stores, skus, n_days=data_cfg["n_days"])
    sales["sales_dollars"] = sales["units_sold"] * sales["price"]
    sales["gross_margin_dollars"] = sales["sales_dollars"] * sales["margin_pct"]

    source_tables = {
        "sales_transactions": sales,
        "store_metadata": stores,
        "sku_metadata": skus,
        "inventory_snapshot": inventory,
        "candidate_sites": sites,
    }
    manifest["stage"] = "write_sources"
    for name, df in source_tables.items():
        if medallion:
            datasets.append(storage.save_parquet(
                df, "bronze", name, grain=SOURCE_KEYS[name], inputs=["src.data_generation"]
            ))
        storage.save_table_sqlite(df, name)
        storage.save_csv(df, f"{name}.csv", "source")

    manifest["stage"] = "validate_sources"
    validation_results = run_source_validations(source_tables, require_dimensions=medallion)
    if medallion:
        manifest["architecture"]["validation"] = validation_results
    pd.DataFrame([
        {"table": k, "errors": "; ".join(v)} for k, v in validation_results.items()
    ]).to_csv(storage.paths["logs"] / "validation_results.csv", index=False)

    if medallion:
        if any(validation_results.values()):
            raise ValueError("Source contract failed. See logs/validation_results.csv.")

        manifest["stage"] = "write_silver_gold"
        fact = sales[[*SALES_KEY, "units_sold", "price", "promo", "sales_dollars", "gross_margin_dollars"]]
        for frame, dataset, source in (
            (stores, "dim_store", "store_metadata"),
            (skus, "dim_sku", "sku_metadata"),
            (fact, "fact_daily_sales", "sales_transactions"),
        ):
            datasets.append(storage.save_parquet(
                frame, "silver", dataset, grain=SOURCE_KEYS[source], inputs=[f"bronze/{source}"]
            ))
        daily = fact.groupby(["date", "store_id"], as_index=False)[
            ["units_sold", "sales_dollars", "gross_margin_dollars"]
        ].sum()
        datasets.append(storage.save_parquet(
            daily, "gold", "daily_store_sales", grain=["date", "store_id"], inputs=["silver/fact_daily_sales"]
        ))

    manifest["stage"] = "build_features"
    feat = build_features(sales, stores)
    storage.save_csv(feat.head(5000), "feature_sample.csv", "features")

    manifest["stage"] = "forecast"
    train_df, test_df = time_split(feat, test_days=runtime_model_cfg["test_days"])
    feature_cols = [
        "store_id", "sku_id", "price", "promo", "lag_1", "lag_7", "lag_28",
        "rolling_mean_7", "rolling_mean_28", "rolling_std_28", "assortment_size",
        "active_skus_28d_avg", "units_28d_avg", "assortment_health_ratio", "traffic_index", "site_score"
    ]
    target_col = "units_sold"

    results = fit_and_score_models(
        train_df,
        test_df,
        feature_cols,
        target_col,
        model_config=runtime_model_cfg,
        candidate_model_names=runtime_model_cfg.get("candidate_models"),
    )
    comp = build_model_comparison(results)
    champion, challenger = select_champion_and_challenger(results)

    storage.save_csv(comp, "model_comparison.csv", "selection")
    storage.save_table_sqlite(comp, "dashboard_model_comparison")

    manifest["stage"] = "decision_analytics"
    scored = test_df.copy()
    scored["forecast_units"] = champion.preds

    promotion = build_promotion_summary(scored)
    assortment = build_assortment_health_summary(feat)
    inv = build_inventory_recommendations(scored[["store_id", "sku_id", "forecast_units"]], inventory)
    site_scores = score_candidate_sites(sites)
    site_opt = optimize_sites(site_scores, budget_limit=float(data_cfg["budget_limit"]))

    drift = run_drift_monitor(
        train_df,
        test_df,
        runtime_monitoring_cfg["monitored_features"],
        runtime_monitoring_cfg["p_threshold"],
        min_sample_size=runtime_monitoring_cfg.get("min_sample_size", 2),
    )
    retrain = should_retrain(drift, champion.metrics["wmape"], baseline_wmape=champion.metrics["wmape"] - 0.01,
                             wmape_degradation_threshold=runtime_monitoring_cfg["wmape_degradation_threshold"],
                             min_drifted_features=runtime_monitoring_cfg["min_drifted_features"])
    retrain_audit = build_retraining_audit(retrain, champion.model_name, challenger.model_name if challenger else None)

    executive = build_executive_summary(champion.model_name, challenger.model_name if challenger else None, champion.metrics, retrain)
    store_dash = build_store_dashboard(scored)
    dept_dash = build_department_dashboard(scored)

    outputs = [
        (promotion, "promotion_analytics.csv", "promotion", "promotion_analytics"),
        (assortment, "assortment_health.csv", "assortment", "assortment_health"),
        (inv, "inventory_recommendations.csv", "inventory", "inventory_recommendations"),
        (site_scores, "site_selection_rankings.csv", "site", "site_selection_rankings"),
        (site_opt, "optimized_site_selection.csv", "optimization", "optimized_site_selection"),
        (drift, "drift_monitor.csv", "monitoring", "drift_monitor"),
        (retrain_audit, "retraining_audit.csv", "retraining", "retraining_audit"),
        (executive, "dashboard_executive_summary.csv", "dashboard", "dashboard_executive_summary"),
        (store_dash, "dashboard_store_forecast.csv", "dashboard", "dashboard_store_forecast"),
        (dept_dash, "dashboard_department_forecast.csv", "dashboard", "dashboard_department_forecast"),
    ]

    manifest["stage"] = "write_outputs"
    for df, fn, section, table in outputs:
        storage.save_csv(df, fn, section)
        storage.save_table_sqlite(df, table)

    manifest["champion_model"] = champion.model_name


if __name__ == "__main__":
    main()
