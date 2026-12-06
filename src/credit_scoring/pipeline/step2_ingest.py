"""Step 2: convert the Kaggle CSVs to Parquet (data/raw -> data/interim).

Parquet is typed, compressed and read column by column, so later steps load only what
they need. Tables already converted are skipped.

    python -m credit_scoring.pipeline.step2_ingest
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from credit_scoring.config import KAGGLE_TABLES, get_paths, load_config, setup_logging
from credit_scoring.tracking import progress, stage

log = logging.getLogger(__name__)


def ingest(cfg: dict) -> None:
    paths = get_paths(cfg)
    for i, (name, csv_name) in enumerate(KAGGLE_TABLES.items(), start=1):
        parquet = paths.interim / f"{name}.parquet"
        if not parquet.exists():
            csv_to_parquet(paths.raw / csv_name, parquet)
        log.info("%-22s %11s rows", name, f"{count_rows(parquet):,}")
        progress("ingest", i, len(KAGGLE_TABLES), "tables")


def csv_to_parquet(csv: Path, parquet: Path) -> None:
    """Streamed conversion: the CSV never has to fit in memory.

    Column types are inferred from the whole file, because some columns look like
    integers for millions of rows before their first decimal value.
    """
    pl.scan_csv(csv, infer_schema_length=None).sink_parquet(parquet)


def count_rows(parquet: Path) -> int:
    return pl.scan_parquet(parquet).select(pl.len()).collect().item()


def main() -> None:
    setup_logging()
    with stage("ingest"):
        ingest(load_config())


if __name__ == "__main__":
    main()
