"""Can a model call the next five days? A walk-forward test against the baseline that matters.

Stocks rise more often than they fall, so "it'll go up" is right more than half the time. A model's
accuracy means nothing until it is compared with that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZON = 5
FEATURES = ["r1", "r5", "r20", "r60", "vol20", "vol_ratio", "gap50", "rsi14", "market5", "market_vol"]


def features(prices: pd.DataFrame, market: str = "MARKET") -> pd.DataFrame:
    """One row per (date, ticker). Features use prices up to the close of `date`; the label comes after."""
    logp = np.log(prices)
    mr = logp[market].diff()
    frames = []
    for t in prices.columns.drop(market):
        p, r = prices[t], logp[t].diff()
        up, down = r.clip(lower=0).rolling(14).mean(), (-r.clip(upper=0)).rolling(14).mean()
        f = pd.DataFrame({
            "r1": r, "r5": logp[t].diff(5), "r20": logp[t].diff(20), "r60": logp[t].diff(60),
            "vol20": r.rolling(20).std(), "vol_ratio": r.rolling(10).std() / r.rolling(60).std(),
            "gap50": p / p.rolling(50).mean() - 1, "rsi14": up / (up + down),
            "market5": mr.rolling(5).sum(), "market_vol": mr.rolling(20).std(),
            "future": p.shift(-HORIZON) / p - 1})
        f["ticker"] = t
        frames.append(f)
    out = pd.concat(frames).dropna()
    out.index.name = "date"
    return out.reset_index().sort_values(["date", "ticker"], ignore_index=True)


def walk_forward(dates: np.ndarray, start_year: int, gap: int = HORIZON):
    """Yearly folds. The last `gap` trading days before each test year are dropped from training,
    because their labels are computed from prices inside the test year."""
    days = np.unique(dates)
    years = pd.DatetimeIndex(days).year
    for y in range(start_year, years.max() + 1):
        first = np.searchsorted(years, y)
        if first - gap <= 0 or first >= len(days):
            continue
        yield y, dates < days[first - gap], pd.DatetimeIndex(dates).year == y


def block_bootstrap(diff_by_day: np.ndarray, block: int = 20, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for a daily mean. Resamples whole blocks, since neighbouring days share outcomes."""
    rng, n = np.random.default_rng(seed), len(diff_by_day)
    starts = rng.integers(0, n - block + 1, size=(draws, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    lo, hi = np.quantile(diff_by_day[idx].mean(axis=1), [0.025, 0.975])
    return float(lo), float(hi)


def evaluate(prices: pd.DataFrame, start_year: int = 2013, cost_bps: float = 10) -> dict:
    data = features(prices)
    X, dates = data[FEATURES].to_numpy(), data["date"].to_numpy()
    y = (data["future"] > 0).to_numpy().astype(int)
    models = {
        "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1)),
        "Gradient boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120,
                                                                    l2_regularization=5, random_state=0)}
    proba = {m: np.full(len(y), np.nan) for m in models}
    base = np.full(len(y), np.nan)
    for _, tr, te in walk_forward(dates, start_year):
        base[te] = y[tr].mean() >= 0.5
        for m, make in models.items():
            proba[m][te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    seen = ~np.isnan(base)
    d, yt, fut, tick = dates[seen], y[seen], data["future"].to_numpy()[seen], data["ticker"].to_numpy()[seen]
    base_hit = base[seen] == yt
    out = {"from": str(pd.Timestamp(d.min()).date()), "to": str(pd.Timestamp(d.max()).date()), "predictions": int(seen.sum()),
           "horizon_days": HORIZON, "cost_bps": cost_bps, "baseline_accuracy": float(base_hit.mean()), "models": []}
    rebalance = np.isin(d, np.unique(d)[::HORIZON])  # one position every five days, so holdings never overlap
    weeks = pd.DataFrame({"d": d, "t": tick, "fut": fut})[rebalance].pivot(index="d", columns="t", values="fut").fillna(0)
    hold = weeks.mean(axis=1)
    out["hold_growth_per_year"] = _annual(hold)
    for m in models:
        call = proba[m][seen] > 0.5
        hit = call == yt
        daily = pd.Series(hit.astype(float) - base_hit, index=d).groupby(level=0).mean().to_numpy()
        lo, hi = block_bootstrap(daily)
        pos = pd.DataFrame({"d": d, "t": tick, "c": call.astype(float)})[rebalance].pivot(index="d", columns="t", values="c").fillna(0)
        pos /= weeks.shape[1]  # fixed slot per stock; a "down" call leaves that slot in cash
        traded = pos.diff().abs().sum(axis=1).fillna(pos.iloc[0].sum())
        out["models"].append({"name": m, "accuracy": float(hit.mean()), "edge": float(daily.mean()), "edge_low": lo,
                              "edge_high": hi, "beats_baseline": lo > 0,
                              "growth_per_year": _annual((pos * weeks).sum(axis=1) - traded * cost_bps / 1e4)})
    return out


def _annual(period_returns: pd.Series) -> float:
    return float((1 + period_returns).prod() ** (252 / HORIZON / len(period_returns)) - 1)
