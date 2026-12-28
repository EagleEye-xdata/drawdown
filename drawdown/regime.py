"""Explainable rolling volatility and correlation regime detection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from drawdown.risk import YEAR


def detect(returns: pd.DataFrame, window: int = 60) -> dict:
    if len(returns) < window or returns.shape[1] < 2:
        return {"status": "insufficient_data", "current": None, "history": []}
    rolling_vol = returns.mean(axis=1).rolling(window).std(ddof=1) * np.sqrt(YEAR)
    rolling_corr = returns.rolling(window).corr().groupby(level=0).mean().mean(axis=1)
    valid = pd.DataFrame({"volatility": rolling_vol, "correlation": rolling_corr}).dropna()
    if valid.empty:
        return {"status": "insufficient_data", "current": None, "history": []}
    vol_low, vol_high = valid.volatility.quantile(.33), valid.volatility.quantile(.67)
    corr_high = valid.correlation.quantile(.67)

    def label(row):
        vol_label = "high_volatility" if row.volatility >= vol_high else "low_volatility" if row.volatility <= vol_low else "normal_volatility"
        corr_label = "high_correlation" if row.correlation >= corr_high else "normal_correlation"
        return f"{vol_label}+{corr_label}"

    history = [{"date": str(index.date()), "volatility": float(row.volatility),
                "correlation": float(row.correlation), "label": label(row)}
               for index, row in valid.tail(30).iterrows()]
    return {"status": "validated", "current": history[-1], "history": history,
            "thresholds": {"volatility_low": float(vol_low), "volatility_high": float(vol_high),
                           "correlation_high": float(corr_high)}}
