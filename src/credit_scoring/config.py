"""Project settings: the YAML config, the folders, the Kaggle tables and logging.

Every pipeline step starts the same way:

    cfg = load_config()        # configs/config.yaml, or the file in $CREDIT_SCORING_CONFIG
    paths = get_paths(cfg)     # paths.raw, paths.processed, paths.models, ...
    setup_logging()            # console + dashboard
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"

# The Kaggle tables: name used in data/interim -> CSV file of the Kaggle archive
KAGGLE_TABLES = {
    "application_train": "application_train.csv",  # labelled applicants (TARGET)
    "application_test": "application_test.csv",  # unlabelled applicants
    "bureau": "bureau.csv",  # loans at other lenders
    "bureau_balance": "bureau_balance.csv",  # their monthly status
    "previous_application": "previous_application.csv",  # earlier Home Credit applications
    "installments_payments": "installments_payments.csv",  # their repayments
    "pos_cash_balance": "POS_CASH_balance.csv",  # monthly POS and cash loan status
    "credit_card_balance": "credit_card_balance.csv",  # monthly credit card status
}


def load_config(path: str | Path | None = None) -> dict:
    """Read the YAML config.

    Precedence: the `path` argument, then the CREDIT_SCORING_CONFIG environment
    variable (handy for test runs on other folders), then configs/config.yaml.
    """
    path = path or os.environ.get("CREDIT_SCORING_CONFIG") or DEFAULT_CONFIG
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def get_paths(cfg: dict) -> SimpleNamespace:
    """The folders of cfg["paths"] as absolute paths, created when missing."""
    paths = {}
    for name, folder in cfg["paths"].items():
        paths[name] = PROJECT_ROOT / folder  # an absolute folder stays as it is
        paths[name].mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(**paths)


def setup_logging() -> None:
    """Log to the console and to the events file that feeds the dashboard."""
    from credit_scoring.tracking import EventLogHandler  # here: tracking imports this module

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(EventLogHandler())
