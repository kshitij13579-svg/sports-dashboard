"""
pipeline/dashboard_loader.py
─────────────────────────────
Reads the JSON files produced by daily_runner.py so the Streamlit
dashboard can display pre-computed analysis and Claude reports.

Usage from app.py:
    from pipeline.dashboard_loader import load_latest_data
    data = load_latest_data()
    # data["analysis"], data["report"], data["history"], etc.
"""

from __future__ import annotations
import json
import logging
from pathlib import Path
from datetime import datetime

log = logging.getLogger("pipeline.loader")

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        log.warning(f"Failed to load {path}: {e}")
        return None


def load_latest_data(data_dir: Path = DEFAULT_DATA_DIR) -> dict:
    """
    Load all latest JSON outputs from the pipeline.
    Returns a dict the dashboard can unpack:

    {
        "analysis":  dict | None,    # Full analysis (arbs, movement, stocks, etc.)
        "report":    dict | None,    # Claude-generated report
        "history":   list | None,    # Rolling 30-day history
        "odds_raw":  dict | None,    # Raw odds records
        "stale":     bool,           # True if data > 6 hours old
        "last_run":  str | None,     # ISO timestamp of latest analysis
    }
    """
    analysis = _load_json(data_dir / "analysis_latest.json")
    report = _load_json(data_dir / "report_latest.json")
    history = _load_json(data_dir / "history.json")
    odds_raw = _load_json(data_dir / "odds_raw_latest.json")

    # Staleness check
    stale = True
    last_run = None
    if analysis and "generated_at" in analysis:
        last_run = analysis["generated_at"]
        try:
            gen_dt = datetime.fromisoformat(last_run.replace("Z", "+00:00"))
            age_hours = (datetime.now(gen_dt.tzinfo) - gen_dt).total_seconds() / 3600
            stale = age_hours > 6
        except (ValueError, TypeError):
            pass

    return {
        "analysis": analysis,
        "report": report,
        "history": history,
        "odds_raw": odds_raw,
        "stale": stale,
        "last_run": last_run,
    }


def get_report_text(data_dir: Path = DEFAULT_DATA_DIR) -> str:
    """Convenience: return just the Claude report markdown, or a fallback."""
    report = _load_json(data_dir / "report_latest.json")
    if report and report.get("full_report"):
        return report["full_report"]
    return "No report available. Run `python -m pipeline.daily_runner` to generate one."


def get_history(data_dir: Path = DEFAULT_DATA_DIR) -> list[dict]:
    """Return rolling history list, or empty list."""
    history = _load_json(data_dir / "history.json")
    return history if isinstance(history, list) else []
