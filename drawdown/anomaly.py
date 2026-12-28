"""Statistical portfolio anomaly detection with an explainable fallback."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def detect(returns: pd.Series, window: int = 250) -> dict:
    values = returns.dropna().tail(window)
    if len(values) < 30:
        return {"status": "insufficient_data", "is_anomaly": False, "score": 0.0}
    features = pd.DataFrame({"return": values, "abs_return": values.abs(),
                             "rolling_vol": values.rolling(20).std()}).dropna()
    model = IsolationForest(n_estimators=100, contamination="auto", random_state=42)
    model.fit(features)
    latest = features.iloc[[-1]]
    prediction = int(model.predict(latest)[0])
    score = float(-model.score_samples(latest)[0])
    return {"status": "validated", "is_anomaly": prediction == -1, "score": score,
            "date": str(latest.index[0].date()), "return": float(latest["return"].iloc[0]),
            "rolling_volatility": float(latest["rolling_vol"].iloc[0])}
