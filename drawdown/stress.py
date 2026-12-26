"""Configurable, educational portfolio stress scenarios."""
from __future__ import annotations

SECTORS = {
    "AAPL": "Technology", "AMD": "Technology", "MSFT": "Technology",
    "BAC": "Financials", "JPM": "Financials", "CVX": "Energy", "XOM": "Energy", "RRC": "Energy",
    "JNJ": "Healthcare", "LLY": "Healthcare", "MRK": "Healthcare", "PFE": "Healthcare", "UNH": "Healthcare",
    "BBY": "Consumer", "HD": "Consumer", "KO": "Consumer", "PEP": "Consumer", "PG": "Consumer", "WMT": "Consumer",
    "GE": "Industrials",
}

SCENARIOS = {
    "global_crash": {"label": "Global equity crash", "global_shock": -.30},
    "technology_selloff": {"label": "Technology sector selloff", "global_shock": -.10, "sector_shocks": {"Technology": -.25}},
    "rate_proxy": {"label": "Interest-rate shock proxy", "global_shock": -.08, "sector_shocks": {"Financials": -.15, "Technology": -.15}},
    "liquidity_deterioration": {"label": "Liquidity deterioration", "global_shock": -.05, "liquidity_bps": 150},
    "correlation_one": {"label": "Correlations approach one", "global_shock": -.20, "correlation_shock": True},
}


def stress_portfolio(weights: dict[str, float], portfolio_value: float, global_shock: float = 0.0,
                     sector_shocks: dict[str, float] | None = None, ticker_shocks: dict[str, float] | None = None,
                     liquidity_bps: float = 0.0, correlation_shock: bool = False,
                     breach_threshold: float = .20) -> dict:
    """Apply additive market/sector/name shocks to a normalized portfolio."""
    total = sum(value for value in weights.values() if value > 0)
    if total <= 0 or portfolio_value <= 0:
        raise ValueError("portfolio value and at least one positive weight are required")
    sector_shocks = sector_shocks or {}
    ticker_shocks = ticker_shocks or {}
    impacts = []
    total_loss = 0.0
    for ticker, raw_weight in weights.items():
        weight = max(0.0, raw_weight) / total
        shock = global_shock
        shock += sector_shocks.get(SECTORS.get(ticker, "Other"), 0.0)
        shock += ticker_shocks.get(ticker, 0.0)
        if correlation_shock:
            shock = min(shock, global_shock)
        liquidity_cost = liquidity_bps / 10_000 * weight
        loss = portfolio_value * weight * max(0.0, -shock) + portfolio_value * liquidity_cost
        total_loss += loss
        impacts.append({"ticker": ticker, "weight": weight, "shock": shock, "loss": loss})
    loss_pct = total_loss / portfolio_value
    return {
        "portfolio_value": portfolio_value, "loss": total_loss, "loss_pct": loss_pct,
        "post_stress_value": portfolio_value - total_loss, "breached": loss_pct >= breach_threshold,
        "threshold": breach_threshold, "impacts": sorted(impacts, key=lambda row: -row["loss"]),
    }


def reverse_stress(weights: dict[str, float], portfolio_value: float, target_loss: float = .20) -> dict:
    """Find the uniform market shock that reaches a target portfolio loss."""
    if not 0 < target_loss < 1:
        raise ValueError("target_loss must be between zero and one")
    result = stress_portfolio(weights, portfolio_value, global_shock=-target_loss, breach_threshold=target_loss)
    return {"target_loss": target_loss, "required_market_shock": -result["loss_pct"], "result": result}
