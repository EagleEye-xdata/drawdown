"""Reproducible risk-model validation summaries."""
from __future__ import annotations


def summarize(report: dict) -> dict:
    backtests = []
    for name, result in report.get("var_backtest", {}).items():
        backtests.append({"model": name, "status": result["status"], "days": result["days"],
                          "breaches": result["breaches"], "expected_breaches": result["expected"],
                          "breach_rate": result["breaches"] / result["days"] if result["days"] else None,
                          "kupiec_p_value": result["p_rate"],
                          "christoffersen_p_value": result["p_clustering"]})
    return {"status": "validated" if all(row["status"] == "validated" for row in backtests) else "insufficient_data",
            "backtests": backtests,
            "risk_models": [{"name": model["name"], "methodology": model["methodology"],
                             "limitations": model["limitations"]} for model in report.get("risk_models", [])]}
