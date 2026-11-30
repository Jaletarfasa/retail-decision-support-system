from __future__ import annotations

import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
import pandas as pd
import sqlite3

from src.utils import ensure_dir, write_json


class RunStorage:
    def __init__(self, artifact_root: str | Path, run_id: str) -> None:
        self.artifact_root = Path(artifact_root)
        self.run_id = run_id
        self.run_dir = ensure_dir(self.artifact_root / "runs" / run_id)
        self.paths = {name: ensure_dir(self.run_dir / name) for name in [
            "source","features","models","tuning","selection","promotion","assortment",
            "inventory","site","optimization","monitoring","retraining","retrieval",
            "routing","dashboard","logs","exports"
        ]}
        self.sqlite_path = self.run_dir / "retail_system.db"

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        with NamedTemporaryFile(dir=self.run_dir, suffix=".json", delete=False) as pending:
            temporary = Path(pending.name)
        try:
            write_json(manifest, temporary)
            temporary.replace(self.run_dir / "manifest.json")
        finally:
            temporary.unlink(missing_ok=True)

    def save_csv(self, df: pd.DataFrame, filename: str, section: str) -> Path:
        out = self.paths[section] / filename
        df.to_csv(out, index=False)
        return out

    def save_table_sqlite(self, df: pd.DataFrame, table_name: str) -> None:
        with sqlite3.connect(self.sqlite_path) as conn:
            df.to_sql(table_name, conn, if_exists="replace", index=False)

    def read_sql(self, query: str) -> pd.DataFrame:
        with sqlite3.connect(self.sqlite_path) as conn:
            return pd.read_sql(query, conn)


    @staticmethod
    def _layer_path(run_dir: Path, layer: str, name: str) -> Path:
        if layer not in {"bronze", "silver", "gold"} or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError("Invalid layer or dataset name")
        return run_dir / layer / f"{name}.parquet"

    def save_parquet(
        self, df: pd.DataFrame, layer: str, name: str, *, grain: list[str], inputs: list[str]
    ) -> dict[str, Any]:
        import duckdb

        destination = self._layer_path(self.run_dir, layer, name)
        ensure_dir(destination.parent)
        with NamedTemporaryFile(dir=destination.parent, suffix=".parquet", delete=False) as pending:
            temporary = Path(pending.name)
        try:
            with duckdb.connect(config={"threads": 1}) as conn:
                conn.register("batch", df)
                conn.table("batch").write_parquet(str(temporary), compression="zstd")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

        return {
            "layer": layer,
            "dataset": name,
            "path": destination.relative_to(self.run_dir).as_posix(),
            "rows": len(df),
            "bytes": destination.stat().st_size,
            "grain": grain,
            "inputs": inputs,
        }

    @classmethod
    def preview_parquet(cls, run_dir: Path, layer: str, name: str, limit: int = 100) -> pd.DataFrame:
        import duckdb

        if not 1 <= limit <= 1000:
            raise ValueError("Preview limit must be between 1 and 1000")
        path = cls._layer_path(run_dir, layer, name)
        with duckdb.connect(config={"threads": 1}) as conn:
            return conn.read_parquet(str(path)).limit(limit).df()
