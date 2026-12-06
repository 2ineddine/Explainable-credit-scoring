"""Live run tracking: every pipeline step appends JSON events to logs/events.jsonl.

The dashboard (credit_scoring.dashboard) polls that file, so a run can be followed
in the browser without slowing it down.

Event types
    run        a new run starts (the file was emptied just before)
    plan       the models the training step is going to fit
    stage      a step is running | waiting | done | failed
    progress   `done` out of `total` units inside a step
    iteration  one evaluation of a boosting model: validation AUC and log loss
    model      a trained model: metrics, calibration table, top features
    log        a copy of a log message
Every event also carries `t` (unix time) and `rss_mb` (memory of the process).

Start a new run (empties the events file):

    python -m credit_scoring.tracking new-run
"""

from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from credit_scoring.config import get_paths, load_config

_events_path: Path | None = None  # resolved on first use


# ============================================================================
# 1. Writing events
# ============================================================================
def events_file() -> Path:
    """logs/events.jsonl, as set in the config."""
    global _events_path
    if _events_path is None:
        _events_path = get_paths(load_config()).logs / "events.jsonl"
    return _events_path


def emit(event_type: str, **fields) -> None:
    """Append one event. Never raises: tracking must never break a run."""
    event = {"t": round(time.time(), 3), "type": event_type, "rss_mb": memory_mb(), **fields}
    try:
        with open(events_file(), "a", encoding="utf-8") as f:
            f.write(json.dumps(event, default=_to_json) + "\n")
    except OSError:
        pass


def _to_json(value):
    """numpy numbers -> Python numbers; anything else -> its text."""
    return value.item() if isinstance(value, np.generic) else str(value)


def memory_mb() -> float | None:
    """Resident memory of this process in MB (read from Linux /proc; None elsewhere)."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)  # the file gives kB
    except OSError:
        pass
    return None


# ============================================================================
# 2. Helpers for the pipeline steps
# ============================================================================
@contextmanager
def stage(name: str):
    """Wrap a pipeline step: reports it running, then done or failed (with the error)."""
    emit("stage", stage=name, status="running")
    start = time.time()
    try:
        yield
    except BaseException as exc:
        seconds = round(time.time() - start, 1)
        emit("stage", stage=name, status="failed", seconds=seconds, error=repr(exc)[:500])
        raise
    emit("stage", stage=name, status="done", seconds=round(time.time() - start, 1))


def progress(stage_name: str, done: float, total: float | None = None, unit: str = "") -> None:
    """Report progress inside a step, e.g. progress("ingest", 3, 8, "tables")."""
    emit("progress", stage=stage_name, done=done, total=total, unit=unit)


class EventLogHandler(logging.Handler):
    """Copy every log message into the events file (the dashboard's log panel)."""

    def emit(self, record: logging.LogRecord) -> None:
        emit("log", level=record.levelname, logger=record.name, message=record.getMessage())


# ============================================================================
# 3. Command line
# ============================================================================
def new_run() -> None:
    """Empty the events file and mark the start of a run."""
    events_file().write_text("", encoding="utf-8")
    emit("run")
    print(f"New run: {events_file()}")


if __name__ == "__main__":
    if sys.argv[1:] != ["new-run"]:
        sys.exit("usage: python -m credit_scoring.tracking new-run")
    new_run()
