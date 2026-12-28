"""Constrained portfolio optimization with a simple out-of-sample check."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from drawdown.risk import YEAR, covariance


def _constraints(expected: np.ndarray, target_return: float | None = None,
                 current: np.ndarray | None = None, max_turnover: float = 2.0,
                 groups: list[str] | None = None, allocation_limits: dict[str, float] | None = None,
                 group_constraints: list[tuple[list[str], dict[str, float]]] | None = None):
    constraints = [{"type": "eq", "fun": lambda weights: float(weights.sum() - 1)}]
    if target_return is not None:
        constraints.append({"type": "eq", "fun": lambda weights: float(weights @ expected - target_return)})
    if current is not None:
        constraints.append({"type": "ineq", "fun": lambda weights: float(max_turnover - np.abs(weights - current).sum())})
    for group, limit in (allocation_limits or {}).items():
        constraints.append({"type": "ineq", "fun": lambda weights, group=group, limit=limit:
                            float(limit - weights[np.array(groups) == group].sum())})
    for group_names, limits in (group_constraints or []):
        for group, limit in limits.items():
            constraints.append({"type": "ineq", "fun": lambda weights, group=group, limit=limit, group_names=group_names:
                                float(limit - weights[np.array(group_names) == group].sum())})
    return constraints


def optimize_weights(returns: pd.DataFrame, method: str = "min_variance", target_return: float | None = None,
                     current_weights: np.ndarray | None = None, max_turnover: float = 2.0,
                     transaction_cost_bps: float = 0.0, expected_override: np.ndarray | None = None,
                     allocation_limits: dict[str, float] | None = None,
                     groups: list[str] | None = None,
                     group_constraints: list[tuple[list[str], dict[str, float]]] | None = None) -> np.ndarray:
    expected = expected_override if expected_override is not None else returns.mean().to_numpy(dtype=float) * YEAR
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

    def turnover(weights):
        return float(np.abs(weights - current_weights).sum()) if current_weights is not None else 0.0

    if method == "min_variance":
        objective = lambda weights: variance(weights) + transaction_cost_bps / 10_000 * turnover(weights)
    elif method == "max_sharpe":
        objective = lambda weights: negative_sharpe(weights) + transaction_cost_bps / 10_000 * turnover(weights)
    elif method == "risk_parity":
        objective = lambda weights: risk_parity(weights) + transaction_cost_bps / 10_000 * turnover(weights)
    elif method == "cvar_minimization":
        objective = lambda weights: cvar(weights) + transaction_cost_bps / 10_000 * turnover(weights)
    elif method == "black_litterman":
        objective = lambda weights: negative_sharpe(weights) + transaction_cost_bps / 10_000 * turnover(weights)
    elif method == "efficient_frontier":
        if target_return is None:
            raise ValueError("target_return is required for efficient_frontier")
        objective = lambda weights: variance(weights) + transaction_cost_bps / 10_000 * turnover(weights)
    else:
        raise ValueError("method must be min_variance, max_sharpe, risk_parity, cvar_minimization, black_litterman, or efficient_frontier")
    result = minimize(objective, current_weights if current_weights is not None else initial, method="SLSQP",
                      bounds=[(0.0, 1.0)] * count,
                      constraints=_constraints(expected, target_return, current_weights, max_turnover, groups, allocation_limits, group_constraints),
                      options={"maxiter": 500, "ftol": 1e-12})
    if not result.success:
        raise ValueError(f"optimization failed: {result.message}")
    weights = np.clip(result.x, 0, 1)
    return weights / weights.sum()


def optimize_report(prices: pd.DataFrame, tickers: list[str], method: str = "min_variance",
                    target_return: float | None = None, current_weights: dict[str, float] | None = None,
                    max_turnover: float = 2.0, transaction_cost_bps: float = 0.0,
                    views: dict[str, float] | None = None, view_confidence: float = .60,
                    allocation_limits: dict[str, float] | None = None,
                    groups: dict[str, str] | None = None,
                    asset_class_limits: dict[str, float] | None = None,
                    asset_classes: dict[str, str] | None = None) -> dict:
    returns = prices[tickers].pct_change().dropna()
    split = max(int(len(returns) * .8), 2)
    train, test = returns.iloc[:split], returns.iloc[split:]
    current = None
    if current_weights:
        current = np.array([max(0.0, float(current_weights.get(ticker, 0.0))) for ticker in tickers], dtype=float)
        if current.sum() <= 0:
            raise ValueError("current_weights must contain a positive allocation")
        current /= current.sum()
    expected_override = None
    if method == "black_litterman":
        cov = covariance(train)
        prior = current if current is not None else np.full(len(tickers), 1 / len(tickers))
        tau, risk_aversion = .05, 2.5
        equilibrium = risk_aversion * cov @ prior
        view_rows = [(ticker, value) for ticker, value in (views or {}).items() if ticker in tickers]
        if view_rows:
            P = np.zeros((len(view_rows), len(tickers)))
            q = np.zeros(len(view_rows))
            for row, (ticker, value) in enumerate(view_rows):
                P[row, tickers.index(ticker)] = 1.0
                q[row] = value
            omega = np.diag(np.maximum((1 - view_confidence) * tau * np.diag(cov)[[tickers.index(t) for t, _ in view_rows]], 1e-10))
            precision = np.linalg.inv(tau * cov)
            posterior_precision = precision + P.T @ np.linalg.inv(omega) @ P
            expected_override = np.linalg.solve(posterior_precision, precision @ equilibrium + P.T @ np.linalg.solve(omega, q))
        else:
            expected_override = equilibrium
    sector_groups = [groups.get(ticker, "Other") for ticker in tickers] if groups else None
    asset_groups = [asset_classes.get(ticker, "Equity") for ticker in tickers] if asset_classes else None
    weights = optimize_weights(train, method, target_return, current, max_turnover, transaction_cost_bps,
                               expected_override, allocation_limits, sector_groups,
                               [(asset_groups, asset_class_limits)] if asset_groups and asset_class_limits else None)
    in_sample = train.to_numpy() @ weights
    out_sample = test.to_numpy() @ weights

    def stats(values):
        return {"annual_return": float(values.mean() * YEAR),
                "annual_volatility": float(values.std(ddof=1) * np.sqrt(YEAR)),
                "sharpe": float(values.mean() / values.std(ddof=1) * np.sqrt(YEAR))}

    turnover = float(np.abs(weights - current).sum()) if current is not None else 0.0
    return {"method": method, "tickers": tickers,
            "weights": {ticker: float(weight) for ticker, weight in zip(tickers, weights) if weight > 1e-6},
            "rebalance": {"turnover": turnover, "transaction_cost_bps": transaction_cost_bps,
                          "estimated_cost_fraction": turnover * transaction_cost_bps / 10_000,
                          "max_turnover": max_turnover},
            "views": views or {},
            "in_sample": stats(in_sample), "out_of_sample": stats(out_sample),
            "train_end": str(train.index[-1].date()), "test_start": str(test.index[0].date())}
