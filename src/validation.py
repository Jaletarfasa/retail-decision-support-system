from __future__ import annotations

import pandas as pd


def validate_non_empty(df: pd.DataFrame, name: str) -> list[str]:
    return [f"{name} is empty."] if df is None or df.empty else []


def validate_required_columns(df: pd.DataFrame, name: str, required: list[str]) -> list[str]:
    missing = [c for c in required if c not in df.columns]
    return [f"{name} is missing required columns: {missing}"] if missing else []


def validate_positive_numeric(df: pd.DataFrame, col: str, name: str) -> list[str]:
    if col in df.columns and (df[col] <= 0).any():
        return [f"{name}.{col} contains non-positive values."]
    return []


SALES_KEY = ["date", "store_id", "sku_id"]
SALES_NUMERIC = ["units_sold", "price"]
SOURCE_KEYS = {
    "sales_transactions": SALES_KEY,
    "store_metadata": ["store_id"],
    "sku_metadata": ["sku_id"],
    "inventory_snapshot": ["store_id", "sku_id"],
    "candidate_sites": ["candidate_site_id"],
}


def run_source_validations(
    source_tables: dict[str, pd.DataFrame], *, require_dimensions: bool = False
) -> dict[str, list[str]]:
    results: dict[str, list[str]] = {}
    for name, key in SOURCE_KEYS.items():
        if name not in source_tables and name != "sales_transactions" and not require_dimensions:
            continue
        frame = source_tables.get(name)
        if frame is None:
            results[name] = [f"{name} is missing."]
            continue

        required = key + (SALES_NUMERIC if name == "sales_transactions" else [])
        missing = validate_required_columns(frame, name, required)
        errors = validate_non_empty(frame, name) + missing
        results[name] = errors
        if missing or frame.empty:
            continue
        if frame[required].isna().any().any():
            errors.append(f"{name} contains null required values.")
        if frame.duplicated(key).any():
            errors.append(f"{name} contains duplicate keys at grain {key}.")

        for column in set(key) & {"store_id", "sku_id", "candidate_site_id"}:
            if not pd.api.types.is_integer_dtype(frame[column]):
                errors.append(f"{name}.{column} must be an integer identifier.")
        if name != "sales_transactions":
            continue

        dates = pd.to_datetime(frame["date"], errors="coerce")
        if pd.api.types.is_numeric_dtype(frame["date"]) or dates.isna().any() or (dates != dates.dt.normalize()).any():
            errors.append(f"{name}.date must contain valid calendar dates.")
        units = frame["units_sold"]
        if not pd.api.types.is_integer_dtype(units) or (units < 0).any():
            errors.append(f"{name}.units_sold must contain non-negative integers.")
        price = frame["price"]
        if not pd.api.types.is_numeric_dtype(price) or not price.between(0, float("inf"), inclusive="neither").all():
            errors.append(f"{name}.price must contain finite positive numbers.")

    for name in ("sales_transactions", "inventory_snapshot"):
        frame = source_tables.get(name)
        if frame is None or results.get(name):
            continue
        for dimension, column in (("store_metadata", "store_id"), ("sku_metadata", "sku_id")):
            keys = source_tables.get(dimension)
            if keys is not None and not results.get(dimension) and not frame[column].isin(keys[column]).all():
                results[name].append(f"{name}.{column} contains keys missing from {dimension}.")
    return results
