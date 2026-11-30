import pandas as pd

from src.validation import run_source_validations


def test_sales_contract_reports_missing_table_and_columns():
    assert run_source_validations({}) == {"sales_transactions": ["sales_transactions is missing."]}
    assert "missing required columns" in run_source_validations(
        {"sales_transactions": pd.DataFrame({"date": ["2024-01-01"]})}
    )["sales_transactions"][0]


def test_sales_contract_checks_types_ranges_and_foreign_keys():
    sales = pd.DataFrame({
        "date": ["invalid"],
        "store_id": [1],
        "sku_id": [1],
        "units_sold": [-1],
        "price": [float("inf")],
    })
    tables = {"sales_transactions": sales, "store_metadata": pd.DataFrame({"store_id": [2]})}
    errors = run_source_validations(tables)["sales_transactions"]
    assert all(any(field in error for error in errors) for field in ["date", "units_sold", "price"])
    sales.loc[0, ["date", "units_sold", "price"]] = ["2024-01-01", 1, 1.0]
    assert "missing from store_metadata" in run_source_validations(tables)["sales_transactions"][0]
