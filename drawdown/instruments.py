"""Educational fixed-income and option analytics for the risk platform."""
from __future__ import annotations

import math
from scipy.stats import norm


def bond_metrics(face: float, coupon_rate: float, maturity_years: float, yield_rate: float,
                 frequency: int = 2) -> dict:
    if min(face, maturity_years, frequency) <= 0 or coupon_rate < 0 or yield_rate <= -1:
        raise ValueError("bond inputs are outside supported ranges")
    periods = int(round(maturity_years * frequency))
    coupon = face * coupon_rate / frequency
    discount = 1 + yield_rate / frequency
    cashflows = [coupon] * periods
    cashflows[-1] += face
    pv = [cashflow / discount ** period for period, cashflow in enumerate(cashflows, 1)]
    price = sum(pv)
    macaulay = sum((period / frequency) * value for period, value in enumerate(pv, 1)) / price
    modified = macaulay / discount
    convexity = sum(value * period * (period + 1) / (frequency**2 * discount**2) for period, value in enumerate(pv, 1)) / price
    return {"price": price, "macaulay_duration": macaulay, "modified_duration": modified,
            "convexity": convexity, "dv01": modified * price * .0001}


def option_greeks(spot: float, strike: float, rate: float, volatility: float, time_years: float,
                  option_type: str = "call", dividend_yield: float = 0.0) -> dict:
    if min(spot, strike, volatility, time_years) <= 0 or option_type not in {"call", "put"}:
        raise ValueError("option inputs are outside supported ranges")
    root_time = math.sqrt(time_years)
    d1 = (math.log(spot / strike) + (rate - dividend_yield + .5 * volatility**2) * time_years) / (volatility * root_time)
    d2 = d1 - volatility * root_time
    discount = math.exp(-rate * time_years)
    carry = math.exp(-dividend_yield * time_years)
    if option_type == "call":
        price = spot * carry * norm.cdf(d1) - strike * discount * norm.cdf(d2)
        delta = carry * norm.cdf(d1)
        rho = strike * time_years * discount * norm.cdf(d2)
    else:
        price = strike * discount * norm.cdf(-d2) - spot * carry * norm.cdf(-d1)
        delta = carry * (norm.cdf(d1) - 1)
        rho = -strike * time_years * discount * norm.cdf(-d2)
    gamma = carry * norm.pdf(d1) / (spot * volatility * root_time)
    vega = spot * carry * norm.pdf(d1) * root_time
    theta = -(spot * carry * norm.pdf(d1) * volatility / (2 * root_time))
    theta += (-rate * strike * discount * norm.cdf(d2)) if option_type == "call" else (rate * strike * discount * norm.cdf(-d2))
    return {"price": price, "delta": delta, "gamma": gamma, "vega": vega,
            "theta": theta, "rho": rho}


def futures_margin(notional: float, initial_margin_rate: float, price_change: float = 0.0) -> dict:
    if notional <= 0 or not 0 < initial_margin_rate <= 1 or not -1 <= price_change <= 1:
        raise ValueError("futures inputs are outside supported ranges")
    return {"notional": notional, "initial_margin": notional * initial_margin_rate,
            "price_change": price_change, "mark_to_market_pnl": notional * price_change}


def fx_exposure(notional: float, fx_rate: float, shock: float = 0.0) -> dict:
    if notional <= 0 or fx_rate <= 0 or not -1 <= shock <= 1:
        raise ValueError("FX inputs are outside supported ranges")
    return {"notional": notional, "fx_rate": fx_rate, "shock": shock,
            "base_currency_value": notional * fx_rate,
            "shocked_value": notional * fx_rate * (1 + shock),
            "shock_pnl": notional * fx_rate * shock}


def etf_tracking_error(etf_returns: list[float], benchmark_returns: list[float], annualization: int = 252) -> dict:
    if len(etf_returns) != len(benchmark_returns) or len(etf_returns) < 2:
        raise ValueError("ETF and benchmark returns must have equal length with at least two observations")
    active = [etf - benchmark for etf, benchmark in zip(etf_returns, benchmark_returns)]
    import numpy as np
    tracking_error = float(np.std(active, ddof=1) * np.sqrt(annualization))
    return {"observations": len(active), "tracking_error": tracking_error,
            "mean_active_return": float(np.mean(active) * annualization)}


def commodity_sensitivity(notional: float, price: float, shock: float = 0.0) -> dict:
    if notional <= 0 or price <= 0 or not -1 <= shock <= 1:
        raise ValueError("commodity inputs are outside supported ranges")
    units = notional / price
    return {"notional": notional, "price": price, "units": units, "shock": shock,
            "shocked_price": price * (1 + shock), "shock_pnl": notional * shock}
