"""Step 1: download the Kaggle competition data into data/raw.

    python -m credit_scoring.pipeline.step1_download [--wait-minutes 120]

Needs a Kaggle API token in ~/.kaggle and the competition rules accepted once:
https://www.kaggle.com/competitions/home-credit-default-risk/rules
Until they are accepted Kaggle answers 403. With --wait-minutes the step retries every
30 s meanwhile, and the dashboard shows a link to the rules page.
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

from credit_scoring.config import KAGGLE_TABLES, get_paths, load_config, setup_logging
from credit_scoring.tracking import emit, progress, stage

log = logging.getLogger(__name__)

RETRY_SECONDS = 30


def download(cfg: dict, wait_minutes: float = 0) -> None:
    raw = get_paths(cfg).raw
    competition = cfg["data"]["kaggle_competition"]

    # 1. Nothing to do when the CSVs are already there
    if all((raw / csv).exists() for csv in KAGGLE_TABLES.values()):
        log.info("Data already in %s", raw)
        return

    # 2. Download the archive, showing its size on the dashboard
    with reporting_size_of(raw):
        download_archive(competition, raw, wait_minutes)

    # 3. Unzip, then delete the archive
    archive = raw / f"{competition}.zip"
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(raw)
    archive.unlink()
    log.info("Downloaded and unzipped to %s", raw)


def download_archive(competition: str, folder: Path, wait_minutes: float) -> None:
    """Download the competition zip; retry while Kaggle answers 403 (rules not accepted)."""
    from kaggle.api.kaggle_api_extended import KaggleApi  # imported here: it logs in on import

    api = KaggleApi()
    api.authenticate()
    rules_url = f"https://www.kaggle.com/competitions/{competition}/rules"
    give_up_at = time.time() + 60 * wait_minutes

    while True:
        try:
            api.competition_download_files(competition, path=str(folder), quiet=True)
            return
        except Exception as exc:  # the Kaggle client raises generic exceptions
            rules_not_accepted = "403" in str(exc)
            if not rules_not_accepted or time.time() > give_up_at:
                raise SystemExit(
                    f"Kaggle refused the download ({exc}). Accept the rules: {rules_url}"
                ) from exc

        log.warning("Kaggle rules not accepted yet, retrying in %d s: %s", RETRY_SECONDS, rules_url)
        emit(
            "stage",
            stage="download",
            status="waiting",
            note="Accept the Kaggle competition rules",
            url=rules_url,
        )
        time.sleep(RETRY_SECONDS)
        emit("stage", stage="download", status="running")


@contextmanager
def reporting_size_of(folder: Path, every_seconds: float = 2):
    """While the block runs, report the size of the partial download every few seconds."""
    finished = threading.Event()

    def report() -> None:
        while not finished.wait(every_seconds):
            try:
                size_mb = sum(f.stat().st_size for f in folder.glob("*.zip*")) / 1e6
            except OSError:  # the partial file was renamed between glob and stat
                continue
            progress("download", round(size_mb), unit="MB downloaded")

    threading.Thread(target=report, daemon=True).start()
    try:
        yield
    finally:
        finished.set()


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--wait-minutes", type=float, default=0, help="keep retrying while the rules are not accepted"
    )
    args = parser.parse_args()
    with stage("download"):
        download(load_config(), args.wait_minutes)


if __name__ == "__main__":
    main()
