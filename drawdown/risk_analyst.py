"""Grounded risk explanations over an already-calculated portfolio report."""
from __future__ import annotations


def answer(question: str, report: dict) -> dict:
    text = question.lower().strip()
    if "regime" in text or "correlation" in text:
        current = report.get("regime", {}).get("current")
        if not current:
            return {"status": "insufficient_data", "answer": "There is not enough history to classify the current regime.", "evidence": []}
        return {"status": "grounded", "answer": f"The current regime is {current['label']}.",
                "evidence": [current]}
    if "anomal" in text or "unusual" in text:
        anomaly = report.get("anomaly", {})
        return {"status": "grounded", "answer": "The latest observation is flagged for review." if anomaly.get("is_anomaly") else "The latest observation is not flagged as anomalous.",
                "evidence": [anomaly]}
    if "model" in text or "backtest" in text:
        evidence = report.get("var_backtest", {})
        failed = [name for name, result in evidence.items() if result.get("status") != "validated"]
        answer_text = f"{len(failed)} backtest model(s) lack sufficient validation data." if failed else "All available backtest models have sufficient validation data."
        return {"status": "grounded", "answer": answer_text, "evidence": evidence}
    if "risk" in text or "var" in text:
        return {"status": "grounded", "answer": f"Portfolio VaR is {report['var']:.2%} and Expected Shortfall is {report['expected_shortfall']:.2%}.",
                "evidence": [{"var": report["var"], "expected_shortfall": report["expected_shortfall"]}]}
    return {"status": "unsupported", "answer": "I can explain portfolio risk, regimes, anomalies, or model backtests from the calculated report.", "evidence": []}
