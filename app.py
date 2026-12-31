"""Web app.  python app.py  then open http://127.0.0.1:8002"""
from functools import lru_cache
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from drawdown import alerts, auth, forecast, instruments, market_data, portfolio_opt, risk, risk_analyst, stress, validation
from drawdown.ledger import Ledger

HERE = Path(__file__).parent
app = FastAPI(title="Drawdown")
ledger = Ledger(HERE / "data" / "ledger.sqlite3")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
        "font-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; "
        "base-uri 'self'; frame-ancestors 'none'"
    )
    return response


def error_response(status_code: int, code: str, message: str, details: list[dict] | None = None):
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "details": details or []}},
    )


@app.exception_handler(HTTPException)
async def http_error(_: Request, exc: HTTPException):
    message = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return error_response(exc.status_code, "REQUEST_ERROR", message)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    details = [
        {"field": ".".join(str(part) for part in error["loc"]), "reason": error["msg"]}
        for error in exc.errors()
    ]
    return error_response(422, "VALIDATION_ERROR", "The request body is invalid.", details)


@lru_cache(maxsize=1)
def prices() -> pd.DataFrame:
    return pd.read_csv(HERE / "data" / "prices.csv", index_col="date", parse_dates=True)


class Portfolio(BaseModel):
    weights: dict[str, Annotated[float, Field(ge=0, le=1e6, allow_inf_nan=False)]]


class PreTrade(BaseModel):
    weights: dict[str, Annotated[float, Field(ge=0, le=1e6, allow_inf_nan=False)]]
    ticker: str
    notional: Annotated[float, Field(gt=0, le=1e9, allow_inf_nan=False)]
    portfolio_value: Annotated[float, Field(gt=0, le=1e12, allow_inf_nan=False)] = 10_000_000
    sector_limit: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)] = .40


class Trade(BaseModel):
    ticker: str
    side: Literal["BUY", "SELL"]
    quantity: Annotated[float, Field(gt=0, le=1e9, allow_inf_nan=False)]
    price: Annotated[float | None, Field(gt=0, le=1e9, allow_inf_nan=False)] = None
    fees: Annotated[float, Field(ge=0, le=1e9, allow_inf_nan=False)] = 0
    currency: str = "USD"
    fx_rate: Annotated[float, Field(gt=0, le=1e6, allow_inf_nan=False)] = 1.0
    trade_date: str | None = None


class ApprovedTrade(Trade):
    approval_id: str


class LedgerEvent(BaseModel):
    ticker: str
    amount: Annotated[float, Field(gt=0, le=1e9, allow_inf_nan=False)]
    currency: str = "USD"
    fx_rate: Annotated[float, Field(gt=0, le=1e6, allow_inf_nan=False)] = 1.0
    trade_date: str | None = None


class ReconciliationRequest(BaseModel):
    expected_positions: dict[str, Annotated[float, Field(ge=0, le=1e12, allow_inf_nan=False)]] = {}
    expected_cash: Annotated[float, Field(ge=0, le=1e15, allow_inf_nan=False)] = 10_000_000
    tolerance: Annotated[float, Field(gt=0, le=1e9, allow_inf_nan=False)] = .01


class ModelVersionRequest(BaseModel):
    name: str
    version: str
    model_type: str
    metrics: dict[str, Annotated[float, Field(allow_inf_nan=False)]]
    status: Literal["CHAMPION", "CHALLENGER", "RETIRED"] = "CHALLENGER"


class ModelComparisonRequest(BaseModel):
    champion_id: str
    challenger_id: str
    metric: str = "validation_loss"


class RiskAnalystRequest(BaseModel):
    weights: dict[str, Annotated[float, Field(ge=0, le=1e6, allow_inf_nan=False)]]
    question: str = "Why has portfolio risk changed?"


class LoginRequest(BaseModel):
    username: str
    password: str


class AlertAcknowledgement(BaseModel):
    comment: str | None = None


class RebalanceRequest(BaseModel):
    current_weights: dict[str, Annotated[float, Field(ge=0, le=1e6, allow_inf_nan=False)]]
    target_weights: dict[str, Annotated[float, Field(ge=0, le=1e6, allow_inf_nan=False)]]
    portfolio_value: Annotated[float, Field(gt=0, le=1e12, allow_inf_nan=False)] = 10_000_000
    transaction_cost_bps: Annotated[float, Field(ge=0, le=10_000, allow_inf_nan=False)] = 0


class ApprovalDecision(BaseModel):
    status: Literal["APPROVED", "REJECTED"]
    reviewer: str = "senior-risk"
    comment: str | None = None


class StressRequest(BaseModel):
    weights: dict[str, Annotated[float, Field(ge=0, le=1e6, allow_inf_nan=False)]]
    scenario: str | None = None
    portfolio_value: Annotated[float, Field(gt=0, le=1e12, allow_inf_nan=False)] = 10_000_000
    global_shock: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)] = 0
    sector_shocks: dict[str, Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]] = {}
    ticker_shocks: dict[str, Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]] = {}
    liquidity_bps: Annotated[float, Field(ge=0, le=10_000, allow_inf_nan=False)] = 0
    breach_threshold: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] = .20


class ReverseStressRequest(BaseModel):
    weights: dict[str, Annotated[float, Field(ge=0, le=1e6, allow_inf_nan=False)]]
    portfolio_value: Annotated[float, Field(gt=0, le=1e12, allow_inf_nan=False)] = 10_000_000
    target_loss: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] = .20


class OptimizationRequest(BaseModel):
    tickers: list[str] | None = None
    method: Literal["min_variance", "max_sharpe", "risk_parity", "cvar_minimization", "black_litterman", "efficient_frontier"] = "min_variance"
    target_return: Annotated[float | None, Field(gt=-1, lt=10, allow_inf_nan=False)] = None
    current_weights: dict[str, Annotated[float, Field(ge=0, le=1e6, allow_inf_nan=False)]] | None = None
    max_turnover: Annotated[float, Field(gt=0, le=2, allow_inf_nan=False)] = 2.0
    transaction_cost_bps: Annotated[float, Field(ge=0, le=10_000, allow_inf_nan=False)] = 0.0
    views: dict[str, Annotated[float, Field(gt=-1, lt=10, allow_inf_nan=False)]] | None = None
    view_confidence: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)] = .60
    sector_limits: dict[str, Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]] | None = None
    asset_class_limits: dict[str, Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]] | None = None
    asset_classes: dict[str, str] | None = None


class BondRequest(BaseModel):
    face: Annotated[float, Field(gt=0, le=1e12, allow_inf_nan=False)]
    coupon_rate: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    maturity_years: Annotated[float, Field(gt=0, le=100, allow_inf_nan=False)]
    yield_rate: Annotated[float, Field(gt=-1, le=10, allow_inf_nan=False)]
    frequency: Annotated[int, Field(gt=0, le=12)] = 2


class OptionRequest(BaseModel):
    spot: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    strike: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    rate: Annotated[float, Field(ge=-1, le=10, allow_inf_nan=False)]
    volatility: Annotated[float, Field(gt=0, le=10, allow_inf_nan=False)]
    time_years: Annotated[float, Field(gt=0, le=100, allow_inf_nan=False)]
    option_type: Literal["call", "put"] = "call"
    dividend_yield: Annotated[float, Field(ge=0, le=10, allow_inf_nan=False)] = 0


class FuturesRequest(BaseModel):
    notional: Annotated[float, Field(gt=0, le=1e12, allow_inf_nan=False)]
    initial_margin_rate: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
    price_change: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)] = 0


class FxRequest(BaseModel):
    notional: Annotated[float, Field(gt=0, le=1e12, allow_inf_nan=False)]
    fx_rate: Annotated[float, Field(gt=0, le=1e6, allow_inf_nan=False)]
    shock: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)] = 0


class EtfRequest(BaseModel):
    etf_returns: list[float]
    benchmark_returns: list[float]


class CommodityRequest(BaseModel):
    notional: Annotated[float, Field(gt=0, le=1e12, allow_inf_nan=False)]
    price: Annotated[float, Field(gt=0, le=1e9, allow_inf_nan=False)]
    shock: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)] = 0


class OptionPosition(BaseModel):
    contracts: Annotated[float, Field(gt=0, le=1e9, allow_inf_nan=False)] = 1
    option: OptionRequest


class RiskAlertRequest(BaseModel):
    weights: dict[str, Annotated[float, Field(ge=0, le=1e6, allow_inf_nan=False)]]
    var_limit: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] = .05
    drawdown_limit: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] = .20
    sector_limits: dict[str, Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]] | None = None


SECTORS = {
    "AAPL": "Technology", "AMD": "Technology", "MSFT": "Technology",
    "BAC": "Financials", "JPM": "Financials", "CVX": "Energy", "XOM": "Energy", "RRC": "Energy",
    "JNJ": "Healthcare", "LLY": "Healthcare", "MRK": "Healthcare", "PFE": "Healthcare", "UNH": "Healthcare",
    "BBY": "Consumer", "HD": "Consumer", "KO": "Consumer", "PEP": "Consumer", "PG": "Consumer", "WMT": "Consumer",
    "GE": "Industrials",
}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/healthz")
def healthz():
    return {"status": "ok", "prices": len(prices()), "latest": str(prices().index[-1].date())}


@app.get("/readyz")
def readyz():
    checks = {"prices": False, "ledger": False}
    try:
        frame = prices()
        checks["prices"] = len(frame) > 0 and "MARKET" in frame.columns
    except (OSError, ValueError, KeyError):
        pass
    try:
        ledger.transactions()
        checks["ledger"] = True
    except OSError:
        pass
    status = "ready" if all(checks.values()) else "not_ready"
    return {"status": status, "checks": checks}


@app.get("/api/auth/me")
def auth_me(request: Request):
    return {"role": auth.current_role(request), "authentication_enabled": bool(auth._configured_keys())}


@app.post("/api/auth/login")
def auth_login(credentials: LoginRequest):
    return auth.login(credentials.username, credentials.password)


@app.get("/api/tickers")
def tickers():
    return [c for c in prices().columns if c != "MARKET"]


@app.get("/api/data-metadata")
def data_metadata():
    frame = prices()
    metadata = market_data.metadata_for(frame, HERE / "data" / "metadata.json")
    metadata["freshness"] = market_data.freshness(metadata)
    return metadata


@app.get("/api/universe")
def point_in_time_universe(as_of: date | None = None):
    selected_date = as_of or prices().index[-1].date()
    members = market_data.point_in_time_universe(HERE / "data" / "universe.csv", selected_date)
    return {
        "as_of": selected_date.isoformat(),
        "coverage": "declared bundled universe; survivor bias remains for this dataset",
        "members": members,
    }


@app.get("/api/market-pulse")
def market_pulse():
    """Return a compact, offline-safe quote tape for the workspace rail."""
    frame = prices()
    benchmark = "MARKET" if "MARKET" in frame.columns else frame.columns[-1]
    symbols = [column for column in frame.columns if column != benchmark][:3]
    latest = frame.iloc[-1]
    prior = frame.iloc[-2]
    week = frame.iloc[-6] if len(frame) >= 6 else frame.iloc[0]
    return {
        "as_of": str(frame.index[-1].date()),
        "items": [
            {
                "ticker": symbol,
                "label": "S&P 500" if symbol == benchmark and benchmark == "MARKET" else symbol,
                "price": round(float(latest[symbol]), 2),
                "day_change": round(float(latest[symbol] / prior[symbol] - 1), 5),
                "week_change": round(float(latest[symbol] / week[symbol] - 1), 5),
            }
            for symbol in [benchmark, *symbols]
        ],
    }


@app.post("/api/risk")
def portfolio_risk(p: Portfolio):
    unknown = sorted(set(p.weights) - set(tickers()))
    if unknown:
        raise HTTPException(400, f"No price history for {', '.join(unknown)}.")
    if sum(p.weights.values()) <= 0:
        raise HTTPException(400, "Give at least one stock a weight above zero.")
    return risk.analyse(prices(), p.weights, factor_map=SECTORS)


def _risk_report(weights: dict[str, float], request: Request) -> dict:
    auth.require_role(request, {"analyst", "risk_manager", "admin"})
    unknown = sorted(set(weights) - set(tickers()))
    if unknown:
        raise HTTPException(400, f"No price history for {', '.join(unknown)}.")
    if sum(weights.values()) <= 0:
        raise HTTPException(400, "Give at least one stock a weight above zero.")
    report = risk.analyse(prices(), weights, factor_map=SECTORS)
    return {"report_type": "portfolio-risk", "generated_at": pd.Timestamp.now("UTC").isoformat(),
            "dataset_as_of": str(prices().index[-1].date()), "weights": weights, "report": report}


@app.post("/api/reports/risk.json")
def export_risk_json(p: Portfolio, request: Request):
    return _risk_report(p.weights, request)


@app.post("/api/reports/risk.csv")
def export_risk_csv(p: Portfolio, request: Request):
    payload = _risk_report(p.weights, request)
    rows = ["model,var,expected_shortfall,methodology,limitations"]
    rows.extend(
        f'{model["name"]},{model["var"]},{model["expected_shortfall"]},'
        f'"{model["methodology"]}","{model["limitations"]}"'
        for model in payload["report"]["risk_models"]
    )
    return Response("\n".join(rows) + "\n", media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=drawdown-risk-report.csv"})


@app.post("/api/validation")
def validation_report(p: Portfolio, request: Request):
    payload = _risk_report(p.weights, request)
    return {"report_type": "risk-model-validation", "generated_at": payload["generated_at"],
            "dataset_as_of": payload["dataset_as_of"], "validation": validation.summarize(payload["report"])}


@app.post("/api/risk-analyst")
def grounded_risk_analyst(query: RiskAnalystRequest, request: Request):
    payload = _risk_report(query.weights, request)
    return {"question": query.question, "dataset_as_of": payload["dataset_as_of"],
            "response": risk_analyst.answer(query.question, payload["report"])}


@app.post("/api/rebalance/proposals")
def propose_rebalance(query: RebalanceRequest, request: Request):
    role = auth.require_role(request, {"analyst", "risk_manager", "admin"})
    unknown = sorted((set(query.current_weights) | set(query.target_weights)) - set(tickers()))
    if unknown:
        raise HTTPException(400, f"No price history for {', '.join(unknown)}.")
    current_total = sum(query.current_weights.values())
    target_total = sum(query.target_weights.values())
    if current_total <= 0 or target_total <= 0:
        raise HTTPException(400, "Current and target weights must contain a positive allocation.")
    current = {ticker: value / current_total for ticker, value in query.current_weights.items()}
    target = {ticker: value / target_total for ticker, value in query.target_weights.items()}
    latest = prices().iloc[-1]
    orders = []
    for ticker in sorted(set(current) | set(target)):
        delta = target.get(ticker, 0.0) - current.get(ticker, 0.0)
        if abs(delta) < 1e-9:
            continue
        notional = abs(delta) * query.portfolio_value
        orders.append({"ticker": ticker, "side": "BUY" if delta > 0 else "SELL",
                       "target_weight": target.get(ticker, 0.0), "current_weight": current.get(ticker, 0.0),
                       "notional": notional, "quantity": notional / float(latest[ticker]),
                       "price": float(latest[ticker]), "estimated_fees": notional * query.transaction_cost_bps / 10_000})
    audit = ledger.audit("REBALANCE_PROPOSAL", {"orders": orders, "portfolio_value": query.portfolio_value}, role)
    approval = ledger.create_approval(audit["id"])
    return {"status": "REQUIRES_APPROVAL", "audit_id": audit["id"], "approval_id": approval["id"],
            "orders": orders, "estimated_cost": sum(order["estimated_fees"] for order in orders)}


@app.post("/api/pre-trade")
def pre_trade(p: PreTrade):
    available = set(tickers())
    unknown = sorted((set(p.weights) | {p.ticker}) - available)
    if unknown:
        raise HTTPException(400, f"No price history for {', '.join(unknown)}.")
    if sum(p.weights.values()) <= 0:
        raise HTTPException(400, "Give the current portfolio at least one positive weight.")
    current_dollars = {ticker: weight / sum(p.weights.values()) * p.portfolio_value for ticker, weight in p.weights.items()}
    proposed_dollars = {**current_dollars, p.ticker: current_dollars.get(p.ticker, 0.0) + p.notional}
    proposed_weights = {ticker: value / sum(proposed_dollars.values()) for ticker, value in proposed_dollars.items()}
    before = risk.analyse(prices(), p.weights, factor_map=SECTORS)
    after = risk.analyse(prices(), proposed_weights, factor_map=SECTORS)

    def sector_exposure(dollars):
        total = sum(dollars.values())
        grouped = {}
        for ticker, value in dollars.items():
            sector = SECTORS.get(ticker, "Other")
            grouped[sector] = grouped.get(sector, 0.0) + value / total
        return grouped

    before_sectors, after_sectors = sector_exposure(current_dollars), sector_exposure(proposed_dollars)
    sector = SECTORS.get(p.ticker, "Other")
    breach = after_sectors.get(sector, 0.0) > p.sector_limit
    audit = ledger.audit("PRE_TRADE_ASSESSMENT", {
        "ticker": p.ticker, "notional": p.notional, "decision": "REQUIRES_APPROVAL" if breach else "APPROVED_SIMULATION",
        "sector": sector, "sector_exposure": after_sectors.get(sector, 0.0), "sector_limit": p.sector_limit,
        "before_var": before["var"], "after_var": after["var"],
    }, actor="risk-analyst")
    approval = ledger.create_approval(audit["id"]) if breach else None
    return {
        "audit_id": audit["id"], "approval_id": approval["id"] if approval else None,
        "ticker": p.ticker, "notional": p.notional, "portfolio_value": p.portfolio_value,
        "before": {"var": before["var"], "volatility": before["volatility"], "sector_exposure": before_sectors},
        "after": {"var": after["var"], "volatility": after["volatility"], "sector_exposure": after_sectors},
        "impact": {"var_change": after["var"] - before["var"], "volatility_change": after["volatility"] - before["volatility"],
                   "sector": sector, "sector_limit": p.sector_limit, "sector_breached": breach},
        "decision": "REQUIRES_APPROVAL" if breach else "APPROVED_SIMULATION",
        "explanation": f"{sector} exposure is {after_sectors.get(sector, 0):.1%} after the trade against a {p.sector_limit:.1%} limit.",
    }


@app.get("/api/stress-scenarios")
def stress_scenarios():
    return {"scenarios": [{"id": key, **value} for key, value in stress.SCENARIOS.items()]}


@app.post("/api/stress-test")
def stress_test(request: StressRequest):
    unknown = sorted(set(request.weights) - set(tickers()))
    if unknown:
        raise HTTPException(400, f"No price history for {', '.join(unknown)}.")
    scenario = stress.SCENARIOS.get(request.scenario or "", {})
    try:
        result = stress.stress_portfolio(
            request.weights, request.portfolio_value,
            global_shock=request.global_shock if request.global_shock else scenario.get("global_shock", 0),
            sector_shocks=request.sector_shocks or scenario.get("sector_shocks", {}),
            ticker_shocks=request.ticker_shocks,
            liquidity_bps=request.liquidity_bps or scenario.get("liquidity_bps", 0),
            correlation_shock=scenario.get("correlation_shock", False),
            breach_threshold=request.breach_threshold,
        )
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    result["scenario"] = request.scenario or "custom"
    result["label"] = scenario.get("label", "Custom stress scenario")
    return result


@app.post("/api/reverse-stress")
def reverse_stress_test(request: ReverseStressRequest):
    unknown = sorted(set(request.weights) - set(tickers()))
    if unknown:
        raise HTTPException(400, f"No price history for {', '.join(unknown)}.")
    try:
        return stress.reverse_stress(request.weights, request.portfolio_value, request.target_loss)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/optimization")
def optimization(request: OptimizationRequest):
    selected = request.tickers or tickers()[:8]
    unknown = sorted(set(selected) - set(tickers()))
    if unknown or len(selected) < 2:
        raise HTTPException(400, "Choose at least two tickers with price history.")
    try:
        return portfolio_opt.optimize_report(prices(), selected, request.method, request.target_return,
                                             request.current_weights, request.max_turnover,
                                             request.transaction_cost_bps, request.views, request.view_confidence,
                                             request.sector_limits, {ticker: SECTORS.get(ticker, "Other") for ticker in selected},
                                             request.asset_class_limits, request.asset_classes)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/instruments/bond")
def bond_analytics(request: BondRequest):
    try:
        return instruments.bond_metrics(**request.model_dump())
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/instruments/option")
def option_analytics(request: OptionRequest):
    try:
        return instruments.option_greeks(**request.model_dump())
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/instruments/futures")
def futures_analytics(request: FuturesRequest):
    try:
        return instruments.futures_margin(**request.model_dump())
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/instruments/fx")
def fx_analytics(request: FxRequest):
    try:
        return instruments.fx_exposure(**request.model_dump())
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/instruments/etf")
def etf_analytics(request: EtfRequest):
    try:
        return instruments.etf_tracking_error(request.etf_returns, request.benchmark_returns)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/instruments/commodity")
def commodity_analytics(request: CommodityRequest):
    try:
        return instruments.commodity_sensitivity(**request.model_dump())
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/instruments/options/portfolio")
def option_portfolio_analytics(positions: list[OptionPosition]):
    if not positions:
        raise HTTPException(400, "Provide at least one option position.")
    totals = {key: 0.0 for key in ("price", "delta", "gamma", "vega", "theta", "rho")}
    try:
        for position in positions:
            greeks = instruments.option_greeks(**position.option.model_dump())
            for key in totals:
                totals[key] += greeks[key] * position.contracts
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    return {"positions": len(positions), "aggregate": totals}


@app.post("/api/risk-alerts")
def risk_alerts(request: RiskAlertRequest):
    unknown = sorted(set(request.weights) - set(tickers()))
    if unknown:
        raise HTTPException(400, f"No price history for {', '.join(unknown)}.")
    if sum(request.weights.values()) <= 0:
        raise HTTPException(400, "Give at least one stock a weight above zero.")
    report = risk.analyse(prices(), request.weights, factor_map=SECTORS)
    result = alerts.evaluate(report, request.weights, SECTORS, request.var_limit,
                             request.drawdown_limit, request.sector_limits)
    audit = ledger.audit("RISK_ALERT_EVALUATION", result)
    notification_ids = []
    for alert in result["alerts"]:
        notification = ledger.create_notification("RISK_ALERT", alert["severity"], alert["code"],
                                                  {**alert, "audit_id": audit["id"]})
        notification_ids.append(notification["id"])
    return {**result, "audit_id": audit["id"], "notification_ids": notification_ids}


@app.get("/api/risk-alert-history")
def risk_alert_history(request: Request):
    auth.require_role(request, {"analyst", "risk_manager", "admin"})
    events = [event for event in ledger.audit_events() if event["event_type"] == "RISK_ALERT_EVALUATION"]
    return {"events": events}


@app.post("/api/risk-alert-history/{alert_id}/acknowledge")
def acknowledge_risk_alert(alert_id: str, acknowledgement: AlertAcknowledgement, request: Request):
    role = auth.require_role(request, {"analyst", "risk_manager", "admin"})
    events = {event["id"] for event in ledger.audit_events() if event["event_type"] == "RISK_ALERT_EVALUATION"}
    if alert_id not in events:
        raise HTTPException(404, "Risk alert was not found.")
    return ledger.acknowledge_alert(alert_id, role, acknowledgement.comment)


@app.get("/api/risk-alert-acknowledgements")
def risk_alert_acknowledgements(request: Request):
    auth.require_role(request, {"analyst", "risk_manager", "admin"})
    return {"acknowledgements": ledger.alert_acknowledgements()}


@app.get("/api/notifications")
def list_notifications(request: Request):
    auth.require_role(request, {"analyst", "risk_manager", "admin"})
    notifications = ledger.notifications()
    return {"notifications": notifications, "unread": sum(notification["read_at"] is None for notification in notifications)}


@app.post("/api/notifications/{notification_id}/read")
def mark_notification_read(notification_id: str, request: Request):
    auth.require_role(request, {"analyst", "risk_manager", "admin"})
    notification = ledger.mark_notification_read(notification_id)
    if not notification:
        raise HTTPException(404, "Notification was not found.")
    return notification


@app.get("/api/ledger/transactions")
def ledger_transactions():
    return {"transactions": ledger.transactions()}


@app.get("/api/risk-limits")
def risk_limits():
    return {"limits": ledger.limits()}


@app.get("/api/audit-events")
def audit_events():
    return {"events": ledger.audit_events()}


@app.get("/api/approvals")
def approvals():
    return {"approvals": ledger.approvals()}


@app.post("/api/approvals/{approval_id}")
def decide_approval(approval_id: str, decision: ApprovalDecision, request: Request):
    auth.require_role(request, {"risk_manager", "admin"})
    try:
        return ledger.decide_approval(approval_id, decision.status, decision.reviewer, decision.comment)
    except ValueError as error:
        raise HTTPException(409, str(error)) from error


@app.post("/api/ledger/transactions")
def create_trade(trade: Trade, request: Request):
    auth.require_role(request, {"trader", "analyst", "admin"})
    ticker = trade.ticker.upper()
    if ticker not in set(tickers()):
        raise HTTPException(400, f"No price history for {ticker}.")
    price = trade.price if trade.price is not None else float(prices().iloc[-1][ticker])
    try:
        return ledger.record(ticker, trade.side, trade.quantity, price, trade.fees, trade.trade_date,
                             trade.currency, trade.fx_rate)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/ledger/dividends")
def record_dividend(event: LedgerEvent, request: Request):
    auth.require_role(request, {"analyst", "admin"})
    try:
        return ledger.record_event("DIVIDEND", **event.model_dump())
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/ledger/corporate-actions/split")
def record_split(event: LedgerEvent, request: Request):
    auth.require_role(request, {"analyst", "admin"})
    try:
        return ledger.record_event("SPLIT", **event.model_dump())
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/ledger/execute")
def execute_approved_trade(trade: ApprovedTrade, request: Request):
    role = auth.require_role(request, {"trader", "admin"})
    approval = ledger.approval(trade.approval_id)
    if not approval:
        raise HTTPException(404, "Approval was not found.")
    if approval["status"] != "APPROVED":
        raise HTTPException(409, f"Trade cannot execute while approval is {approval['status']}.")
    transaction = create_trade(Trade(**trade.model_dump(exclude={"approval_id"})), request)
    audit = ledger.audit("TRADE_EXECUTED", {"approval_id": trade.approval_id, "transaction_id": transaction["id"]}, role)
    return {**transaction, "approval_id": trade.approval_id, "audit_id": audit["id"]}


@app.get("/api/portfolio/snapshot")
def portfolio_snapshot():
    latest = {ticker: float(prices().iloc[-1][ticker]) for ticker in tickers()}
    try:
        return ledger.snapshot(latest)
    except ValueError as error:
        raise HTTPException(409, str(error)) from error


@app.post("/api/portfolio/reconciliation")
def reconcile_portfolio(request: ReconciliationRequest):
    snapshot = portfolio_snapshot()
    actual_positions = {position["ticker"]: position["quantity"] for position in snapshot["positions"]}
    mismatches = []
    for ticker in sorted(set(actual_positions) | set(request.expected_positions)):
        actual, expected = actual_positions.get(ticker, 0.0), request.expected_positions.get(ticker, 0.0)
        if abs(actual - expected) > request.tolerance:
            mismatches.append({"type": "position", "ticker": ticker, "actual": actual, "expected": expected,
                               "difference": actual - expected})
    if abs(snapshot["cash"] - request.expected_cash) > request.tolerance:
        mismatches.append({"type": "cash", "actual": snapshot["cash"], "expected": request.expected_cash,
                           "difference": snapshot["cash"] - request.expected_cash})
    return {"status": "matched" if not mismatches else "mismatch", "mismatches": mismatches,
            "transaction_count": snapshot["transaction_count"], "event_count": snapshot["event_count"]}


@app.post("/api/models")
def register_model(request: ModelVersionRequest, http_request: Request):
    auth.require_role(http_request, {"analyst", "risk_manager", "admin"})
    try:
        return ledger.register_model(**request.model_dump())
    except ValueError as error:
        raise HTTPException(409, str(error)) from error


@app.get("/api/models")
def list_models(http_request: Request):
    auth.require_role(http_request, {"analyst", "risk_manager", "admin"})
    return {"models": ledger.models()}


@app.post("/api/models/compare")
def compare_models(request: ModelComparisonRequest, http_request: Request):
    auth.require_role(http_request, {"analyst", "risk_manager", "admin"})
    models = {model["id"]: model for model in ledger.models()}
    champion, challenger = models.get(request.champion_id), models.get(request.challenger_id)
    if not champion or not challenger:
        raise HTTPException(404, "Both model versions must exist.")
    champion_metric = champion["metrics"].get(request.metric)
    challenger_metric = challenger["metrics"].get(request.metric)
    if champion_metric is None or challenger_metric is None:
        raise HTTPException(400, f"Both models must provide metric '{request.metric}'.")
    winner = challenger if challenger_metric < champion_metric else champion
    return {"metric": request.metric, "champion": champion, "challenger": challenger,
            "winner_id": winner["id"], "challenger_improvement": champion_metric - challenger_metric}


@lru_cache(maxsize=1)
def _forecast() -> dict:
    years = prices().index.year
    return forecast.evaluate(prices(), start_year=int(max(years.min() + 3, years.max() - 9)))


@app.get("/api/forecast")
def forecast_report():
    return _forecast()


app.mount("/static", StaticFiles(directory=HERE / "static"))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8002)
