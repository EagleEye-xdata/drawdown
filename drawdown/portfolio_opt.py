"""Constrained portfolio optimization with a simple out-of-sample check."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from drawdown.risk import YEAR, covariance


def _constraints(expected: np.ndarray, target_return: float | None = None):
    constraints = [{"type": "eq", "fun": lambda weights: float(weights.sum() - 1)}]
    if target_return is not None:
        constraints.append({"type": "eq", "fun": lambda weights: float(weights @ expected - target_return)})
    return constraints


def optimize_weights(returns: pd.DataFrame, method: str = "min_variance", target_return: float | None = None) -> np.ndarray:
    expected = returns.mean().to_numpy(dtype=float) * YEAR
    cov = covariance(returns)
    count = len(expected)
    initial = np.full(count, 1 / count)

    def variance(weights):
        return float(weights @ cov @ weights)

    def negative_sharpe(weights):
        volatility = np.sqrt(max(variance(weights), 1e-16))
        return float(-(weights @ expected) / volatility)

    def risk_parity(weights):
        volatility = np.sqrt(max(variance(weights), 1e-16))
        contributions = weights * (cov @ weights) / volatility
        target = volatility / count
        return float(((contributions - target) ** 2).sum())

    def cvar(weights):
        losses = -(returns.to_numpy(dtype=float) @ weights)
        threshold = np.quantile(losses, .95)
        tail = losses[losses >= threshold]
        return float(tail.mean() if len(tail) else threshold)

    if method == "min_variance":
        objective = variance
    elif method == "max_sharpe":
        objective = negative_sharpe
    elif method == "risk_parity":
        objective = risk_parity
    elif method == "cvar_minimization":
        objective = cvar
    elif method == "efficient_frontier":
        if target_return is None:
            raise ValueError("target_return is required for efficient_frontier")
        objective = variance
    else:
        raise ValueError("method must be min_variance, max_sharpe, risk_parity, cvar_minimization, or efficient_frontier")
    result = minimize(objective, initial, method="SLSQP", bounds=[(0.0, 1.0)] * count,
                      constraints=_constraints(expected, target_return),
                      options={"maxiter": 500, "ftol": 1e-12})
    if not result.success:
        raise ValueError(f"optimization failed: {result.message}")
    weights = np.clip(result.x, 0, 1)
    return weights / weights.sum()


def optimize_report(prices: pd.DataFrame, tickers: list[str], method: str = "min_variance",
                    target_return: float | None = None) -> dict:
    returns = prices[tickers].pct_change().dropna()
    split = max(int(len(returns) * .8), 2)
    train, test = returns.iloc[:split], returns.iloc[split:]
    weights = optimize_weights(train, method, target_return)
    in_sample = train.to_numpy() @ weights
    out_sample = test.to_numpy() @ weights

    def stats(values):
        return {"annual_return": float(values.mean() * YEAR),
                "annual_volatility": float(values.std(ddof=1) * np.sqrt(YEAR)),
                "sharpe": float(values.mean() / values.std(ddof=1) * np.sqrt(YEAR))}

    return {"method": method, "tickers": tickers,
            "weights": {ticker: float(weight) for ticker, weight in zip(tickers, weights) if weight > 1e-6},
            "in_sample": stats(in_sample), "out_of_sample": stats(out_sample),
            "train_end": str(train.index[-1].date()), "test_start": str(test.index[0].date())}
