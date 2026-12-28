"""Portfolio risk. Every function takes daily simple returns as a DataFrame or array, oldest first."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

YEAR = 252


def covariance(returns: pd.DataFrame) -> np.ndarray:
    """Annualised Ledoit-Wolf covariance. Shrinkage steadies the estimate when history is short."""
    return LedoitWolf().fit(returns.to_numpy()).covariance_ * YEAR


def volatility_contributions(weights: np.ndarray, cov: np.ndarray) -> tuple[float, np.ndarray]:
    """Euler decomposition: w_i * (Cov w)_i / vol. The parts add up to portfolio volatility exactly.

    Weighting each stock's own volatility instead would ignore correlation, and would never show that
    a volatile holding can lower the total.
    """
    vol = float(np.sqrt(weights @ cov @ weights))
    if vol <= np.finfo(float).eps:
        return 0.0, np.zeros_like(weights, dtype=float)
    return vol, weights * (cov @ weights) / vol


def drawdown(returns: pd.Series) -> pd.Series:
    """How far below its previous peak the portfolio is, each day. The starting value counts as a peak."""
    wealth = (1 + returns).cumprod()
    return wealth / np.maximum(wealth.cummax(), 1.0) - 1


def var_es(returns: np.ndarray, level: float = 0.99) -> tuple[float, float]:
    """Historical value at risk and expected shortfall, both as positive losses."""
    losses = np.sort(-np.asarray(returns))[::-1]
    k = max(1, int(np.ceil(len(losses) * (1 - level) - 1e-9)))
    return float(losses[k - 1]), float(losses[:k].mean())


def parametric_var_es(returns: np.ndarray, level: float = 0.99) -> tuple[float, float]:
    """Normal-parametric VaR and ES for a return series, both as positive losses."""
    values = np.asarray(returns, dtype=float)
    mean, sigma = float(values.mean()), float(values.std(ddof=1))
    if not np.isfinite(sigma) or sigma <= np.finfo(float).eps:
        return max(0.0, -mean), max(0.0, -mean)
    z = float(stats.norm.ppf(level))
    var = z * sigma - mean
    es = sigma * float(stats.norm.pdf(z)) / (1 - level) - mean
    return max(0.0, var), max(0.0, es)


def monte_carlo_var_es(returns: np.ndarray, level: float = 0.99, simulations: int = 20_000,
                       seed: int = 7) -> tuple[float, float]:
    """Monte Carlo normal VaR and ES with a reproducible seed for auditability."""
    values = np.asarray(returns, dtype=float)
    mean, sigma = float(values.mean()), float(values.std(ddof=1))
    if not np.isfinite(sigma) or sigma <= np.finfo(float).eps:
        return max(0.0, -mean), max(0.0, -mean)
    simulated = np.random.default_rng(seed).normal(mean, sigma, int(simulations))
    return var_es(simulated, level)


def student_t_var_es(returns: np.ndarray, level: float = 0.99) -> tuple[float, float]:
    """Student-t VaR and ES fitted to returns, retaining a heavier tail than Normal."""
    values = np.asarray(returns, dtype=float)
    df, loc, scale = stats.t.fit(values)
    if not np.isfinite(scale) or scale <= np.finfo(float).eps or df <= 1:
        return max(0.0, -float(values.mean())), max(0.0, -float(values.mean()))
    tail_probability = 1 - level
    quantile = float(stats.t.ppf(tail_probability, df))
    tail_mean = -((df + quantile**2) / (df - 1)) * float(stats.t.pdf(quantile, df)) / tail_probability
    return max(0.0, -(loc + scale * quantile)), max(0.0, -(loc + scale * tail_mean))


def liquidity_adjusted_var(returns: np.ndarray, level: float = 0.99, liquidation_days: int = 5,
                           market_impact_bps: float = 25) -> tuple[float, float]:
    """Scale tail loss by liquidation horizon and add an explicit impact-cost proxy."""
    if liquidation_days < 1 or market_impact_bps < 0:
        raise ValueError("liquidation_days must be positive and market_impact_bps cannot be negative")
    historical_var, historical_es = var_es(returns, level)
    impact = market_impact_bps / 10_000
    horizon = np.sqrt(liquidation_days)
    return float(historical_var * horizon + impact), float(historical_es * horizon + impact)


def evt_var_es(returns: np.ndarray, level: float = 0.99, threshold_quantile: float = .95) -> tuple[float, float]:
    """Peaks-over-threshold VaR/ES using a Generalized Pareto tail fit."""
    losses = -np.asarray(returns, dtype=float)
    threshold = float(np.quantile(losses, threshold_quantile))
    excesses = losses[losses > threshold] - threshold
    if len(excesses) < 20:
        return var_es(returns, level)
    shape, _, scale = stats.genpareto.fit(excesses, floc=0)
    tail_rate = len(excesses) / len(losses)
    tail_probability = 1 - level
    if abs(shape) < 1e-8:
        quantile_excess = scale * np.log(tail_rate / tail_probability)
    else:
        quantile_excess = scale / shape * ((tail_rate / tail_probability) ** shape - 1)
    var = threshold + quantile_excess
    if shape >= 1:
        expected_excess = quantile_excess
    else:
        expected_excess = (scale + shape * quantile_excess) / (1 - shape)
    return max(0.0, float(var)), max(0.0, float(threshold + expected_excess))


def garch_volatility(returns: np.ndarray, annualization: int = YEAR) -> float:
    """Estimate next-day GARCH(1,1) volatility with constrained QMLE."""
    values = np.asarray(returns, dtype=float)
    if len(values) < 30:
        return float(values.std(ddof=1) * np.sqrt(annualization))
    centered = values - values.mean()
    variance = float(np.var(centered, ddof=1))

    def objective(params):
        omega, alpha, beta = params
        conditional = np.empty(len(centered))
        conditional[0] = variance
        for index in range(1, len(centered)):
            conditional[index] = omega + alpha * centered[index - 1] ** 2 + beta * conditional[index - 1]
        return float(np.sum(np.log(conditional) + centered**2 / conditional))

    result = minimize(
        objective,
        x0=[variance * .05, .08, .88],
        bounds=[(variance * 1e-8, variance), (1e-6, .3), (1e-6, .999)],
        constraints={"type": "ineq", "fun": lambda p: .999 - p[1] - p[2]},
        method="SLSQP",
        options={"maxiter": 300, "ftol": 1e-12},
    )
    omega, alpha, beta = result.x if result.success else (variance * .05, .08, .88)
    next_variance = omega + alpha * centered[-1] ** 2 + beta * variance
    return float(np.sqrt(max(next_variance, 0.0) * annualization))


def var_attribution(returns: pd.DataFrame, weights: np.ndarray, level: float = 0.99) -> list[dict]:
    """Parametric VaR marginal, component, and leave-one-out incremental attribution."""
    values = returns.to_numpy(dtype=float)
    mean = values.mean(axis=0)
    cov = np.cov(values, rowvar=False, ddof=1)
    portfolio_returns = values @ weights
    portfolio_var = parametric_var_es(portfolio_returns, level)[0]
    port_sigma = float(portfolio_returns.std(ddof=1))
    if port_sigma <= np.finfo(float).eps:
        marginal = np.zeros_like(weights)
    else:
        marginal = float(stats.norm.ppf(level)) * (cov @ weights) / port_sigma - mean
    output = []
    for index, weight in enumerate(weights):
        remaining = weights.copy()
        remaining[index] = 0.0
        remaining /= remaining.sum()
        without_var = parametric_var_es(values @ remaining, level)[0]
        output.append({
            "ticker": returns.columns[index],
            "marginal_var": float(marginal[index]),
            "component_var": float(weight * marginal[index]),
            "incremental_var": float(portfolio_var - without_var),
        })
    return output


def factor_risk(portfolio_returns: pd.Series, factor_returns: pd.Series) -> dict:
    """Single-factor market decomposition of portfolio volatility."""
    aligned = pd.concat([portfolio_returns, factor_returns], axis=1).dropna()
    portfolio = aligned.iloc[:, 0].to_numpy(dtype=float)
    factor = aligned.iloc[:, 1].to_numpy(dtype=float)
    factor_variance = float(np.var(factor, ddof=1))
    portfolio_variance = float(np.var(portfolio, ddof=1))
    if factor_variance <= np.finfo(float).eps:
        return {"beta": 0.0, "r_squared": 0.0, "systematic_volatility": 0.0,
                "idiosyncratic_volatility": float(np.sqrt(max(portfolio_variance, 0.0) * YEAR))}
    beta = float(np.cov(portfolio, factor, ddof=1)[0, 1] / factor_variance)
    correlation = float(np.corrcoef(portfolio, factor)[0, 1])
    systematic_variance = beta**2 * factor_variance
    return {
        "beta": beta,
        "r_squared": max(0.0, min(1.0, correlation**2)),
        "systematic_volatility": float(np.sqrt(max(systematic_variance, 0.0) * YEAR)),
        "idiosyncratic_volatility": float(np.sqrt(max(portfolio_variance - systematic_variance, 0.0) * YEAR)),
    }


def factor_model_var(portfolio_returns: pd.Series, factor_returns: pd.Series,
                     level: float = 0.99) -> dict:
    """Normal factor VaR split into market-driven and idiosyncratic components."""
    aligned = pd.concat([portfolio_returns, factor_returns], axis=1).dropna()
    portfolio = aligned.iloc[:, 0].to_numpy(dtype=float)
    factor = aligned.iloc[:, 1].to_numpy(dtype=float)
    if len(portfolio) < 2:
        return {"status": "insufficient_data", "var": 0.0, "expected_shortfall": 0.0,
                "factor_component": 0.0, "idiosyncratic_component": 0.0, "beta": 0.0}
    factor_variance = float(np.var(factor, ddof=1))
    if factor_variance <= np.finfo(float).eps:
        beta = 0.0
    else:
        beta = float(np.cov(portfolio, factor, ddof=1)[0, 1] / factor_variance)
    residual = portfolio - beta * factor
    factor_sigma = abs(beta) * float(np.std(factor, ddof=1))
    residual_sigma = float(np.std(residual, ddof=1))
    sigma = float(np.sqrt(factor_sigma**2 + residual_sigma**2))
    z = float(stats.norm.ppf(level))
    mean = float(portfolio.mean())
    return {"status": "validated", "var": max(0.0, z * sigma - mean),
            "expected_shortfall": max(0.0, sigma * float(stats.norm.pdf(z)) / (1 - level) - mean),
            "factor_component": z * factor_sigma, "idiosyncratic_component": z * residual_sigma,
            "beta": beta}


def multi_factor_var(portfolio_returns: pd.Series, factors: pd.DataFrame, level: float = .99) -> dict:
    """OLS factor VaR using market/sector factors and an idiosyncratic residual."""
    aligned = pd.concat([portfolio_returns.rename("portfolio"), factors], axis=1).dropna()
    if len(aligned) < 30 or factors.shape[1] == 0:
        return {"status": "insufficient_data", "var": 0.0, "expected_shortfall": 0.0,
                "factor_components": {}, "idiosyncratic_component": 0.0}
    y = aligned["portfolio"].to_numpy(dtype=float)
    x = aligned[factors.columns].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(x)), x])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    exposures = coefficients[1:]
    residual = y - design @ coefficients
    factor_cov = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
    factor_sigma = np.sqrt(max(float(exposures @ factor_cov @ exposures), 0.0))
    idio_sigma = float(np.std(residual, ddof=1))
    z = float(stats.norm.ppf(level))
    total_sigma = np.sqrt(factor_sigma**2 + idio_sigma**2)
    factor_components = {name: float(z * abs(exposure) * np.std(x[:, index], ddof=1))
                         for index, (name, exposure) in enumerate(zip(factors.columns, exposures))}
    return {"status": "validated", "var": max(0.0, z * total_sigma - float(y.mean())),
            "expected_shortfall": max(0.0, total_sigma * float(stats.norm.pdf(z)) / (1 - level) - float(y.mean())),
            "factor_components": factor_components, "idiosyncratic_component": float(z * idio_sigma)}


def rolling_var(returns: pd.Series, level: float = 0.99, window: int = 500, decay: float = 0.94) -> pd.DataFrame:
    """One-day-ahead VaR two ways. Each forecast uses only days strictly before the one it is for."""
    hist = -returns.rolling(window).quantile(1 - level).shift(1)
    vol = np.sqrt((returns ** 2).ewm(alpha=1 - decay, adjust=False).mean()).shift(1)
    # Filtered: the tail of past returns measured in units of that day's own volatility.
    scaled = (returns / vol).rolling(window).quantile(1 - level).shift(1)
    return pd.DataFrame({"historical": hist, "volatility_scaled": -scaled * vol}).dropna()


def kupiec(breaches: np.ndarray, level: float) -> float:
    """p-value that the breach rate equals 1 - level. Small means the model is miscalibrated."""
    n, x, p = len(breaches), int(breaches.sum()), 1 - level
    if n == 0:
        return float("nan")
    def ll(q):
        return stats.binom.logpmf(x, n, q)
    return float(stats.chi2.sf(max(0.0, 2 * (ll(x / n) - ll(p))), 1))


def christoffersen(breaches: np.ndarray) -> float:
    """p-value that breaches don't cluster. Small means bad days arrive in runs the model misses."""
    b = np.asarray(breaches, dtype=int)
    if len(b) < 2:
        return float("nan")
    pairs = np.zeros((2, 2))
    np.add.at(pairs, (b[:-1], b[1:]), 1)
    if pairs[0].sum() == 0 or pairs[1].sum() == 0:
        return float("nan")

    def ll(ok, bad, q):
        return (ok * np.log(1 - q) if ok else 0) + (bad * np.log(q) if bad else 0)
    q01, q11 = pairs[0, 1] / pairs[0].sum(), pairs[1, 1] / pairs[1].sum()
    q = pairs[:, 1].sum() / pairs.sum()
    lr = 2 * (ll(*pairs[0], q01) + ll(*pairs[1], q11) - ll(*pairs.sum(axis=0), q))
    return float(stats.chi2.sf(max(0.0, lr), 1))


def backtest_var(returns: pd.Series, level: float = 0.99) -> dict:
    forecasts, out = rolling_var(returns, level), {}
    if forecasts.empty:
        return {name: {"status": "insufficient_data", "days": 0, "breaches": 0, "expected": 0.0,
                       "p_rate": None, "p_clustering": None} for name in ("historical", "volatility_scaled")}
    actual = returns.loc[forecasts.index]
    for name in forecasts:
        hit = (-actual > forecasts[name]).to_numpy()
        valid = len(hit) >= 100 and 0 < hit.sum() < len(hit)
        out[name] = {"status": "validated" if valid else "insufficient_data", "days": len(hit),
                     "breaches": int(hit.sum()), "expected": len(hit) * (1 - level),
                     "p_rate": kupiec(hit, level) if valid else None,
                     "p_clustering": christoffersen(hit) if valid else None}
    return out


CRISES = {"2008 financial crisis": ("2008-09-01", "2009-03-09"), "2011 US debt downgrade": ("2011-07-22", "2011-10-03"),
          "2018 year-end fall": ("2018-09-20", "2018-12-24"), "2020 Covid crash": ("2020-02-19", "2020-03-23"),
          "2022 rate rises": ("2022-01-03", "2022-10-12")}


def analyse(prices: pd.DataFrame, weights: dict[str, float], market: str = "MARKET", level: float = 0.99,
            factor_map: dict[str, str] | None = None) -> dict:
    """Full report for a portfolio rebalanced daily to `weights`."""
    names = [k for k, v in weights.items() if v > 0]
    w = np.array([weights[k] for k in names], dtype=float)
    w /= w.sum()
    rets = prices[names].pct_change().dropna()
    port = pd.Series(rets.to_numpy() @ w, index=rets.index)
    recent = rets.iloc[-2 * YEAR:]
    factor = prices[market].pct_change().reindex(rets.index) if market in prices else pd.Series(0.0, index=rets.index)
    vol, parts = volatility_contributions(w, covariance(recent))
    alone = recent.std().to_numpy() * np.sqrt(YEAR)
    dd = drawdown(port)
    bottom = dd.idxmin()
    top = (1 + port).cumprod().loc[:bottom].idxmax()
    back = dd.loc[bottom:][lambda s: s >= -1e-12]
    var, es = var_es(port.to_numpy(), level)
    parametric_var, parametric_es = parametric_var_es(port.to_numpy(), level)
    monte_carlo_var, monte_carlo_es = monte_carlo_var_es(port.to_numpy(), level)
    student_t_var, student_t_es = student_t_var_es(port.to_numpy(), level)
    liquidity_var, liquidity_es = liquidity_adjusted_var(port.to_numpy(), level)
    evt_var, evt_es = evt_var_es(port.to_numpy(), level)
    garch_sigma = garch_volatility(port.to_numpy(), annualization=1)
    garch_z = float(stats.norm.ppf(level))
    garch_var = max(0.0, garch_z * garch_sigma - float(port.mean()))
    garch_es = max(0.0, garch_sigma * float(stats.norm.pdf(garch_z)) / (1 - level) - float(port.mean()))
    factor_var = factor_model_var(port.loc[recent.index], factor.loc[recent.index], level)
    factor_frame = pd.DataFrame({"MARKET": factor.loc[recent.index]})
    if factor_map:
        for sector in sorted({factor_map.get(name, "Other") for name in names}):
            members = [name for name in names if factor_map.get(name, "Other") == sector]
            factor_frame[sector] = recent[members].mean(axis=1)
    multi_factor = multi_factor_var(port.loc[recent.index], factor_frame, level)
    from drawdown import regime
    from drawdown import anomaly
    regime_report = regime.detect(recent)
    anomaly_report = anomaly.detect(port)
    weekly = dd.resample("W").min().dropna()
    crises = []
    for label, (a, b) in CRISES.items():
        seg = port.loc[a:b]
        if len(seg) > 5 and port.index[0] <= pd.Timestamp(a) + pd.Timedelta(days=7):
            row = {"name": label, "portfolio": float((1 + seg).prod() - 1)}
            if market in prices:
                m = prices[market].pct_change().loc[a:b]
                row["market"] = float((1 + m).prod() - 1)
            crises.append(row)
    return {
        "from": str(port.index[0].date()), "to": str(port.index[-1].date()),
        "growth_per_year": float((1 + port).prod() ** (YEAR / len(port)) - 1),
        "volatility": vol, "var": var, "expected_shortfall": es, "level": level,
        "max_drawdown": float(dd.min()), "peak": str(top.date()), "trough": str(bottom.date()),
        "recovered": str(back.index[0].date()) if len(back) else None,
        "underwater": [[str(d.date()), round(float(v), 4)] for d, v in weekly.items()],
        "holdings": sorted(({"ticker": n, "weight": float(a), "risk_share": float(p / vol), "own_volatility": float(s)}
                            for n, a, p, s in zip(names, w, parts, alone)), key=lambda h: -h["risk_share"]),
        "correlation": {"names": names, "matrix": recent.corr().round(2).to_numpy().tolist()},
        "crises": crises, "var_backtest": backtest_var(port, level),
        "risk_models": [
            {"name": "historical", "var": var, "expected_shortfall": es,
             "methodology": "Empirical return distribution", "limitations": "Sensitive to historical regime"},
            {"name": "parametric_normal", "var": parametric_var, "expected_shortfall": parametric_es,
             "methodology": "Normal return assumption", "limitations": "Understates fat tails"},
            {"name": "monte_carlo_normal", "var": monte_carlo_var, "expected_shortfall": monte_carlo_es,
             "methodology": "20,000 seeded normal draws", "limitations": "Simulation inherits normal assumption"},
            {"name": "student_t", "var": student_t_var, "expected_shortfall": student_t_es,
             "methodology": "Fitted Student-t distribution", "limitations": "Fit is sensitive to short samples"},
            {"name": "garch_normal", "var": garch_var, "expected_shortfall": garch_es,
             "methodology": "GARCH(1,1) conditional volatility", "limitations": "Normal innovations; fitted to recent history"},
            {"name": "liquidity_adjusted", "var": liquidity_var, "expected_shortfall": liquidity_es,
             "methodology": "5-day liquidation horizon + 25 bps impact", "limitations": "Impact is a configurable proxy; no volume curve"},
            {"name": "evt_gpd", "var": evt_var, "expected_shortfall": evt_es,
             "methodology": "Peaks-over-threshold Generalized Pareto tail", "limitations": "Needs enough independent tail exceedances"},
            {"name": "factor_market", "var": factor_var["var"], "expected_shortfall": factor_var["expected_shortfall"],
             "methodology": "Single-market-factor regression", "limitations": "Omits sector, rates, FX, and other factors"},
            {"name": "factor_multi", "var": multi_factor["var"], "expected_shortfall": multi_factor["expected_shortfall"],
             "methodology": "Market plus sector-factor regression", "limitations": "Factors are proxies derived from the bundled equity universe"},
        ],
        "var_attribution": var_attribution(recent, w, level),
        "factor_risk": {**factor_risk(port.loc[recent.index], factor.loc[recent.index]), "var_model": factor_var,
                        "multi_factor_model": multi_factor},
        "regime": regime_report,
        "anomaly": anomaly_report,
    }
