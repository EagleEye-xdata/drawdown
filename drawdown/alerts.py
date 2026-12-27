"""Deterministic risk alert evaluation built from calculated portfolio outputs."""
from __future__ import annotations

from datetime import datetime, timezone


def evaluate(report: dict, weights: dict[str, float], sectors: dict[str, str],
             var_limit: float = .05, drawdown_limit: float = .20,
             sector_limits: dict[str, float] | None = None) -> dict:
    alerts = []
    if report["var"] > var_limit:
        alerts.append({"code": "VAR_LIMIT_BREACH", "severity": "high", "metric": "var",
                       "value": report["var"], "limit": var_limit})
    if abs(report["max_drawdown"]) > drawdown_limit:
        alerts.append({"code": "DRAWDOWN_LIMIT_BREACH", "severity": "high", "metric": "max_drawdown",
                       "value": abs(report["max_drawdown"]), "limit": drawdown_limit})
    totals: dict[str, float] = {}
    total = sum(max(0.0, value) for value in weights.values()) or 1.0
    for ticker, value in weights.items():
        sector = sectors.get(ticker, "Other")
        totals[sector] = totals.get(sector, 0.0) + max(0.0, value) / total
    for sector, limit in (sector_limits or {}).items():
        if totals.get(sector, 0.0) > limit:
            alerts.append({"code": "SECTOR_LIMIT_BREACH", "severity": "medium", "metric": sector,
                           "value": totals[sector], "limit": limit})
    return {"status": "breached" if alerts else "clear", "generated_at": datetime.now(timezone.utc).isoformat(),
            "alerts": alerts, "sector_exposure": totals}
