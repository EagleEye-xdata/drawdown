"""Reproducible daily risk-report generation."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from drawdown import market_data, risk, validation


def generate_daily_report(prices, weights: dict[str, float], metadata_path: str | Path) -> dict:
    report = risk.analyse(prices, weights)
    metadata = market_data.metadata_for(prices, metadata_path)
    return {"report_type": "daily-portfolio-risk", "generated_at": datetime.now(timezone.utc).isoformat(),
            "dataset": metadata, "weights": weights, "risk": report,
            "validation": validation.summarize(report)}


def write_daily_report(report: dict, output: str | Path) -> Path:
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return destination
