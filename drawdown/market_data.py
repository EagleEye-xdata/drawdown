"""Market-data catalog and freshness helpers for the offline-first dashboard."""
from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path

import pandas as pd


def metadata_for(frame: pd.DataFrame, path: str | Path, *, source: str = "bundled historical prices",
                 provider: str = "skfolio") -> dict:
    metadata_path = Path(path)
    fetched_at = None
    if metadata_path.exists():
        try:
            fetched_at = json.loads(metadata_path.read_text(encoding="utf-8")).get("fetched_at")
        except (OSError, json.JSONDecodeError):
            fetched_at = None
    return {
        "source": source,
        "provider": provider,
        "status": "offline" if source.startswith("bundled") else "ingested",
        "start_date": str(frame.index[0].date()),
        "as_of": str(frame.index[-1].date()),
        "observations": len(frame),
        "symbols": [column for column in frame.columns if column != "MARKET"],
        "benchmark": "MARKET" if "MARKET" in frame.columns else frame.columns[-1],
        "fetched_at": fetched_at,
    }


def freshness(metadata: dict, today: date | None = None, max_age_days: int = 3) -> dict:
    today = today or date.today()
    as_of = date.fromisoformat(metadata["as_of"])
    age_days = max((today - as_of).days, 0)
    return {"age_days": age_days, "max_age_days": max_age_days,
            "status": "fresh" if age_days <= max_age_days else "stale",
            "alert": age_days > max_age_days}


def write_metadata(path: str | Path, metadata: dict) -> None:
    payload = {**metadata, "fetched_at": datetime.now(timezone.utc).isoformat()}
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def point_in_time_universe(path: str | Path, as_of: date) -> list[dict]:
    """Return members active on a date from the declared universe catalog."""
    frame = pd.read_csv(path, parse_dates=["valid_from", "valid_to"])
    selected = frame[(frame["valid_from"].dt.date <= as_of) & (frame["valid_to"].dt.date >= as_of)]
    return selected.drop(columns=["valid_from", "valid_to"]).to_dict(orient="records")
