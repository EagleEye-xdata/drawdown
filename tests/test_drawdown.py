import numpy as np
import pandas as pd
import pytest

from drawdown import forecast, risk

rng = np.random.default_rng(3)


def series(x):
    return pd.Series(x, index=pd.bdate_range("2010-01-01", periods=len(x)))


def test_risk_shares_add_up_and_see_a_hedge():
    cov = np.array([[.09, -.05], [-.05, .04]])
    vol, parts = risk.volatility_contributions(np.array([.8, .2]), cov)
    assert parts.sum() == pytest.approx(vol)
    assert parts[1] < 0  # volatile on its own, yet it lowers portfolio risk


def test_zero_volatility_contributions_are_finite():
    vol, parts = risk.volatility_contributions(np.array([.5, .5]), np.zeros((2, 2)))
    assert vol == 0
    assert np.all(parts == 0)


def test_drawdown_counts_a_loss_on_day_one():
    assert risk.drawdown(series([-.1, .05])).tolist() == pytest.approx([-.1, -.055])


def test_var_es_on_known_losses():
    v, es = risk.var_es(-np.arange(1, 101) / 100, .95)
    assert (v, es) == (pytest.approx(.96), pytest.approx(.98))


def test_parametric_and_monte_carlo_risk_models_are_finite_and_reproducible():
    returns = rng.normal(.0002, .01, 2_000)
    parametric = risk.parametric_var_es(returns, .99)
    first = risk.monte_carlo_var_es(returns, .99, simulations=5_000)
    second = risk.monte_carlo_var_es(returns, .99, simulations=5_000)
    assert all(np.isfinite(value) and value >= 0 for value in parametric + first)
    assert first == second
    student_t = risk.student_t_var_es(returns, .99)
    assert all(np.isfinite(value) and value >= 0 for value in student_t)
    assert np.isfinite(risk.garch_volatility(returns)) and risk.garch_volatility(returns) > 0
    liquidity = risk.liquidity_adjusted_var(returns, .99, liquidation_days=5, market_impact_bps=25)
    assert liquidity[0] > risk.var_es(returns, .99)[0]
    evt = risk.evt_var_es(returns, .99)
    assert all(np.isfinite(value) and value >= 0 for value in evt)


def test_var_attribution_has_component_sum_and_incremental_positions():
    frame = market(900, k=3).drop(columns="MARKET")
    weights = np.array([.5, .3, .2])
    rows = risk.var_attribution(frame.pct_change().dropna(), weights)
    assert len(rows) == 3
    assert sum(row["component_var"] for row in rows) == pytest.approx(
        risk.parametric_var_es(frame.pct_change().dropna().to_numpy() @ weights)[0], abs=1e-9
    )
    assert all(np.isfinite(row["marginal_var"]) for row in rows)


def test_factor_risk_reports_market_beta_and_volatility_split():
    factor = pd.Series(rng.normal(0, .01, 1_000), index=pd.bdate_range("2010-01-01", periods=1_000))
    portfolio = factor * 1.4 + pd.Series(rng.normal(0, .002, 1_000), index=factor.index)
    result = risk.factor_risk(portfolio, factor)
    assert result["beta"] == pytest.approx(1.4, abs=.1)
    assert 0 <= result["r_squared"] <= 1
    assert result["systematic_volatility"] > result["idiosyncratic_volatility"]


def test_ledger_tracks_cash_positions_and_pnl(tmp_path):
    from drawdown.ledger import Ledger
    ledger = Ledger(tmp_path / "ledger.sqlite3")
    ledger.record("AAPL", "BUY", 100, 100, fees=10, trade_date="2022-01-03")
    ledger.record("AAPL", "SELL", 25, 120, fees=5, trade_date="2022-02-03")
    snapshot = ledger.snapshot({"AAPL": 130})
    assert snapshot["transaction_count"] == 2
    assert snapshot["positions"][0]["quantity"] == pytest.approx(75)
    assert snapshot["realized_pnl"] == pytest.approx(492.5)
    assert snapshot["unrealized_pnl"] > 0


def test_ledger_persists_limits_and_audit_events(tmp_path):
    from drawdown.ledger import Ledger
    ledger = Ledger(tmp_path / "controls.sqlite3")
    assert ledger.limits()[0]["threshold"] == pytest.approx(.40)
    event = ledger.audit("PRE_TRADE_ASSESSMENT", {"decision": "REQUIRES_APPROVAL"}, actor="risk-analyst")
    assert event["actor"] == "risk-analyst"
    assert ledger.audit_events()[0]["payload"]["decision"] == "REQUIRES_APPROVAL"
    approval = ledger.create_approval(event["id"])
    assert ledger.decide_approval(approval["id"], "APPROVED", "senior-risk", "Within mandate")["status"] == "APPROVED"


def test_ledger_api_records_trade_and_returns_snapshot(tmp_path):
    import app as app_module
    from drawdown.ledger import Ledger
    from fastapi.testclient import TestClient
    app_module.ledger = Ledger(tmp_path / "api-ledger.sqlite3")
    client = TestClient(app_module.app)
    response = client.post("/api/ledger/transactions", json={"ticker": "AAPL", "side": "BUY", "quantity": 10, "price": 100})
    assert response.status_code == 200
    snapshot = client.get("/api/portfolio/snapshot").json()
    assert snapshot["positions"][0]["ticker"] == "AAPL"
    assert snapshot["positions"][0]["quantity"] == 10
    assert client.get("/api/ledger/transactions").json()["transactions"][0]["side"] == "BUY"


def test_stress_engine_calculates_scenario_loss_and_reverse_stress():
    from drawdown.stress import reverse_stress, stress_portfolio
    weights = {"AAPL": 50, "JNJ": 50}
    result = stress_portfolio(weights, 10_000_000, global_shock=-.30)
    assert result["loss_pct"] == pytest.approx(.30)
    assert result["breached"] is True
    reverse = reverse_stress(weights, 10_000_000, .20)
    assert reverse["required_market_shock"] == pytest.approx(-.20)


def test_stress_api_runs_named_and_reverse_scenarios():
    from fastapi.testclient import TestClient
    from app import app
    client = TestClient(app)
    scenarios = client.get("/api/stress-scenarios").json()["scenarios"]
    assert any(item["id"] == "global_crash" for item in scenarios)
    result = client.post("/api/stress-test", json={"weights": {"AAPL": 50, "JNJ": 50}, "scenario": "global_crash"})
    assert result.status_code == 200 and result.json()["loss_pct"] == pytest.approx(.30)
    reverse = client.post("/api/reverse-stress", json={"weights": {"AAPL": 50, "JNJ": 50}, "target_loss": .2})
    assert reverse.status_code == 200 and reverse.json()["required_market_shock"] == pytest.approx(-.2)


def test_portfolio_optimization_returns_constrained_out_of_sample_report():
    from drawdown.portfolio_opt import optimize_report
    prices = market(900, k=3).drop(columns="MARKET")
    report = optimize_report(prices, ["S0", "S1", "S2"], "min_variance")
    assert sum(report["weights"].values()) == pytest.approx(1)
    assert report["test_start"] > report["train_end"]
    assert np.isfinite(report["out_of_sample"]["sharpe"])


def test_optimization_api_returns_selected_method_and_weights():
    from fastapi.testclient import TestClient
    from app import app
    client = TestClient(app)
    response = client.post("/api/optimization", json={"tickers": ["AAPL", "JNJ", "MSFT"], "method": "risk_parity"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["method"] == "risk_parity"
    assert sum(payload["weights"].values()) == pytest.approx(1)


def test_cvar_optimization_api_returns_constrained_weights():
    from fastapi.testclient import TestClient
    from app import app
    response = TestClient(app).post("/api/optimization", json={
        "tickers": ["AAPL", "JNJ", "MSFT"], "method": "cvar_minimization",
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["method"] == "cvar_minimization"
    assert sum(payload["weights"].values()) == pytest.approx(1)


def test_optimization_respects_turnover_limit_and_reports_costs():
    from fastapi.testclient import TestClient
    from app import app
    response = TestClient(app).post("/api/optimization", json={
        "tickers": ["AAPL", "JNJ", "MSFT"], "method": "min_variance",
        "current_weights": {"AAPL": 1}, "max_turnover": .2, "transaction_cost_bps": 15,
    })
    assert response.status_code == 200
    rebalance = response.json()["rebalance"]
    assert rebalance["turnover"] <= .2 + 1e-6
    assert rebalance["transaction_cost_bps"] == 15


def test_black_litterman_optimization_accepts_views():
    from fastapi.testclient import TestClient
    from app import app
    response = TestClient(app).post("/api/optimization", json={
        "tickers": ["AAPL", "JNJ", "MSFT"], "method": "black_litterman",
        "views": {"AAPL": .12}, "view_confidence": .7,
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["method"] == "black_litterman"
    assert payload["views"] == {"AAPL": .12}
    assert sum(payload["weights"].values()) == pytest.approx(1)


def test_optimization_enforces_sector_limits():
    from fastapi.testclient import TestClient
    from app import app
    response = TestClient(app).post("/api/optimization", json={
        "tickers": ["AAPL", "MSFT", "JNJ"], "method": "min_variance",
        "sector_limits": {"Technology": .4},
    })
    assert response.status_code == 200
    payload = response.json()["weights"]
    assert payload.get("AAPL", 0) + payload.get("MSFT", 0) <= .4 + 1e-6


def test_optimization_enforces_asset_class_limits():
    from fastapi.testclient import TestClient
    from app import app
    response = TestClient(app).post("/api/optimization", json={
        "tickers": ["AAPL", "JNJ", "MSFT"], "method": "min_variance",
        "asset_class_limits": {"Equity": .8},
        "asset_classes": {"AAPL": "Equity", "JNJ": "Bond", "MSFT": "Equity"},
    })
    assert response.status_code == 200
    payload = response.json()["weights"]
    assert payload.get("AAPL", 0) + payload.get("MSFT", 0) <= .8 + 1e-6


def test_market_data_pipeline_rejects_invalid_and_writes_valid_data(tmp_path):
    import pandas as pd
    from drawdown.data_pipeline import atomic_write_prices, validate_prices
    invalid = pd.DataFrame({"AAPL": [1.0], "MARKET": [2.0]}, index=pd.to_datetime(["2020-01-01"]))
    with pytest.raises(ValueError, match="at least 1500"):
        validate_prices(invalid)
    dates = pd.date_range("2000-01-01", periods=1500, freq="D")
    valid = pd.DataFrame({"AAPL": np.arange(1500, dtype=float) + 1, "MARKET": np.arange(1500, dtype=float) + 2}, index=dates)
    output = tmp_path / "prices.csv"
    atomic_write_prices(valid, output)
    assert output.exists() and not (tmp_path / "prices.csv.tmp").exists()


def test_bond_and_option_instrument_analytics():
    from drawdown.instruments import bond_metrics, option_greeks
    bond = bond_metrics(1_000_000, .05, 5, .04)
    assert bond["price"] > 1_000_000 and bond["dv01"] > 0
    option = option_greeks(100, 100, .04, .2, 1, "call")
    assert option["price"] > 0 and 0 < option["delta"] < 1 and option["gamma"] > 0


def test_futures_and_fx_instrument_analytics_api():
    from fastapi.testclient import TestClient
    from app import app
    client = TestClient(app)
    futures = client.post("/api/instruments/futures", json={"notional": 1_000_000, "initial_margin_rate": .12, "price_change": -.03})
    fx = client.post("/api/instruments/fx", json={"notional": 1_000_000, "fx_rate": 1.08, "shock": .05})
    assert futures.status_code == 200 and futures.json()["initial_margin"] == pytest.approx(120_000)
    assert futures.json()["mark_to_market_pnl"] == pytest.approx(-30_000)
    assert fx.status_code == 200 and fx.json()["shock_pnl"] == pytest.approx(54_000)


def test_etf_and_commodity_analytics_api():
    from fastapi.testclient import TestClient
    from app import app
    client = TestClient(app)
    etf = client.post("/api/instruments/etf", json={"etf_returns": [.01, -.02, .015], "benchmark_returns": [.009, -.018, .01]})
    commodity = client.post("/api/instruments/commodity", json={"notional": 1_000_000, "price": 80, "shock": .25})
    assert etf.status_code == 200 and etf.json()["tracking_error"] > 0
    assert commodity.status_code == 200 and commodity.json()["shock_pnl"] == pytest.approx(250_000)


def test_portfolio_option_greeks_aggregate_positions():
    from fastapi.testclient import TestClient
    from app import app
    response = TestClient(app).post("/api/instruments/options/portfolio", json=[
        {"contracts": 10, "option": {"spot": 100, "strike": 100, "rate": .04, "volatility": .2, "time_years": 1}},
        {"contracts": 5, "option": {"spot": 100, "strike": 105, "rate": .04, "volatility": .2, "time_years": 1}},
    ])
    assert response.status_code == 200
    payload = response.json()
    assert payload["positions"] == 2 and payload["aggregate"]["delta"] > 0


def test_risk_alerts_return_limit_breaches():
    from fastapi.testclient import TestClient
    from app import app
    response = TestClient(app).post("/api/risk-alerts", json={
        "weights": {"AAPL": 80, "JNJ": 20}, "var_limit": .00001,
        "sector_limits": {"Technology": .4},
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "breached"
    assert {alert["code"] for alert in payload["alerts"]} >= {"VAR_LIMIT_BREACH", "SECTOR_LIMIT_BREACH"}
    assert payload["audit_id"]


def test_risk_alert_history_persists_evaluations(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    client = TestClient(app)
    client.post("/api/risk-alerts", json={"weights": {"AAPL": 80, "JNJ": 20}})
    history = client.get("/api/risk-alert-history")
    assert history.status_code == 200
    assert history.json()["events"]
    assert history.json()["events"][0]["event_type"] == "RISK_ALERT_EVALUATION"


def test_risk_alert_can_be_acknowledged(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    client = TestClient(app)
    alert = client.post("/api/risk-alerts", json={"weights": {"AAPL": 80, "JNJ": 20}}).json()
    acknowledged = client.post(f"/api/risk-alert-history/{alert['audit_id']}/acknowledge", json={"comment": "Reviewed"})
    assert acknowledged.status_code == 200
    assert client.get("/api/risk-alert-acknowledgements").json()["acknowledgements"]


def test_risk_alert_creates_readable_in_app_notifications(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    client = TestClient(app)
    alert = client.post("/api/risk-alerts", json={"weights": {"AAPL": 80, "JNJ": 20}, "var_limit": .00001}).json()
    notifications = client.get("/api/notifications").json()
    assert notifications["unread"] >= 1
    notification_id = alert["notification_ids"][0]
    marked = client.post(f"/api/notifications/{notification_id}/read")
    assert marked.status_code == 200 and marked.json()["read_at"]


def test_daily_report_generation_contains_risk_and_validation(tmp_path):
    from drawdown.reporting import generate_daily_report, write_daily_report
    frame = market(240, k=3)
    report = generate_daily_report(frame, {"S0": 50, "S1": 50}, tmp_path / "metadata.json")
    output = write_daily_report(report, tmp_path / "daily.json")
    assert output.exists()
    assert report["report_type"] == "daily-portfolio-risk"
    assert report["risk"]["var"] >= 0 and report["validation"]["backtests"]


def test_auth_is_disabled_for_local_development_by_default(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    response = TestClient(app).get("/api/auth/me")
    assert response.status_code == 200
    assert response.json() == {"role": "local", "authentication_enabled": False}


def test_auth_requires_key_and_enforces_roles(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.setenv("DRAWDOWN_API_KEYS", "risk-key:risk_manager,trader-key:trader")
    client = TestClient(app)
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/auth/me", headers={"X-API-Key": "trader-key"}).json()["role"] == "trader"
    assert client.post("/api/approvals/missing", json={"status": "APPROVED"}, headers={"X-API-Key": "trader-key"}).status_code == 403


def test_auth_login_returns_expiring_signed_session(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    monkeypatch.setenv("DRAWDOWN_USERS", "analyst:secret:analyst")
    monkeypatch.setenv("DRAWDOWN_SESSION_SECRET", "test-secret")
    client = TestClient(app)
    login = client.post("/api/auth/login", json={"username": "analyst", "password": "secret"})
    assert login.status_code == 200
    token = login.json()["access_token"]
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).json()["role"] == "analyst"
    assert client.post("/api/auth/login", json={"username": "analyst", "password": "wrong"}).status_code == 401


def test_readiness_probe_checks_prices_and_ledger():
    from fastapi.testclient import TestClient
    from app import app
    response = TestClient(app).get("/readyz")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"prices": True, "ledger": True}}


def test_refresh_job_builds_safe_fetch_command(monkeypatch):
    import refresh_job
    captured = {}
    monkeypatch.setattr(refresh_job.subprocess, "run", lambda command, cwd, check: captured.update(command=command, cwd=cwd, check=check))
    refresh_job.refresh(["AAPL", "MSFT"], market="SPY", start="2020-01-01")
    assert captured["command"][1].endswith("fetch.py")
    assert captured["command"][-2:] == ["AAPL", "MSFT"]
    assert captured["check"] is True


def test_risk_report_exports_json_and_csv(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    client = TestClient(app)
    payload = {"weights": {"AAPL": 60, "JNJ": 40}}
    report = client.post("/api/reports/risk.json", json=payload)
    csv = client.post("/api/reports/risk.csv", json=payload)
    assert report.status_code == 200 and report.json()["report_type"] == "portfolio-risk"
    assert csv.status_code == 200 and csv.headers["content-type"].startswith("text/csv")
    assert "model,var,expected_shortfall" in csv.text and "historical," in csv.text


def test_trade_execution_requires_approved_pretrade(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    client = TestClient(app)
    assessment = client.post("/api/pre-trade", json={
        "weights": {"AAPL": 50, "JNJ": 50}, "ticker": "MSFT", "notional": 500_000,
    }).json()
    pending = client.post("/api/ledger/execute", json={
        "approval_id": assessment["approval_id"], "ticker": "MSFT", "side": "BUY", "quantity": 10,
    })
    assert pending.status_code == 409
    decided = client.post(f"/api/approvals/{assessment['approval_id']}", json={"status": "APPROVED"})
    assert decided.status_code == 200
    executed = client.post("/api/ledger/execute", json={
        "approval_id": assessment["approval_id"], "ticker": "MSFT", "side": "BUY", "quantity": 10,
    })
    assert executed.status_code == 200 and executed.json()["audit_id"]


def test_multicurrency_trade_tracks_native_cash_and_base_nav(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    client = TestClient(app)
    trade = client.post("/api/ledger/transactions", json={
        "ticker": "AAPL", "side": "BUY", "quantity": 2, "price": 100,
        "currency": "EUR", "fx_rate": 1.1,
    })
    assert trade.status_code == 200
    snapshot = client.get("/api/portfolio/snapshot").json()
    assert snapshot["cash_by_currency"]["EUR"] <= -200
    assert snapshot["cash"] < 10_000_000


def test_dividend_and_split_events_update_ledger_snapshot(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    client = TestClient(app)
    client.post("/api/ledger/transactions", json={"ticker": "JNJ", "side": "BUY", "quantity": 10, "price": 100})
    dividend = client.post("/api/ledger/dividends", json={"ticker": "JNJ", "amount": 2})
    split = client.post("/api/ledger/corporate-actions/split", json={"ticker": "JNJ", "amount": 2})
    snapshot = client.get("/api/portfolio/snapshot").json()
    jnj = next(position for position in snapshot["positions"] if position["ticker"] == "JNJ")
    assert dividend.status_code == 200 and split.status_code == 200
    assert jnj["quantity"] >= 20
    assert snapshot["event_count"] >= 2


def test_reconciliation_reports_position_and_cash_mismatches(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    client = TestClient(app)
    response = client.post("/api/portfolio/reconciliation", json={
        "expected_positions": {"AAPL": 999}, "expected_cash": 1,
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "mismatch"
    assert {mismatch["type"] for mismatch in payload["mismatches"]} >= {"position", "cash"}


def test_regime_detector_returns_current_volatility_correlation_state():
    from drawdown.regime import detect
    frame = market(240, k=3).drop(columns="MARKET").pct_change().dropna()
    result = detect(frame, window=60)
    assert result["status"] == "validated"
    assert result["current"]["label"]
    assert len(result["history"]) <= 30


def test_anomaly_detector_returns_explainable_latest_observation():
    from drawdown.anomaly import detect
    series = market(240, k=3).drop(columns="MARKET").pct_change().mean(axis=1).dropna()
    result = detect(series)
    assert result["status"] == "validated"
    assert isinstance(result["is_anomaly"], bool)
    assert result["date"]


def test_validation_endpoint_reports_backtest_results_and_limitations(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    response = TestClient(app).post("/api/validation", json={"weights": {"AAPL": 60, "JNJ": 40}})
    assert response.status_code == 200
    payload = response.json()
    assert payload["validation"]["backtests"]
    assert payload["validation"]["risk_models"]
    assert all("limitations" in model for model in payload["validation"]["risk_models"])


def test_grounded_risk_analyst_answers_from_calculated_evidence(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    response = TestClient(app).post("/api/risk-analyst", json={
        "weights": {"AAPL": 60, "JNJ": 40}, "question": "What is the current risk?",
    })
    assert response.status_code == 200
    payload = response.json()["response"]
    assert payload["status"] == "grounded"
    assert payload["evidence"][0]["var"] >= 0


def test_rebalance_proposal_creates_orders_audit_and_approval(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    response = TestClient(app).post("/api/rebalance/proposals", json={
        "current_weights": {"AAPL": 100}, "target_weights": {"AAPL": 50, "JNJ": 50},
        "transaction_cost_bps": 10,
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "REQUIRES_APPROVAL"
    assert payload["approval_id"] and payload["audit_id"]
    assert {order["ticker"] for order in payload["orders"]} == {"AAPL", "JNJ"}


def test_model_registry_versions_and_champion_challenger_comparison(monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    monkeypatch.delenv("DRAWDOWN_API_KEYS", raising=False)
    client = TestClient(app)
    champion = client.post("/api/models", json={"name": "var", "version": "1.0", "model_type": "historical", "metrics": {"validation_loss": .12}, "status": "CHAMPION"}).json()
    challenger = client.post("/api/models", json={"name": "var", "version": "2.0", "model_type": "student_t", "metrics": {"validation_loss": .08}}).json()
    comparison = client.post("/api/models/compare", json={"champion_id": champion["id"], "challenger_id": challenger["id"]})
    assert comparison.status_code == 200 and comparison.json()["winner_id"] == challenger["id"]
    assert client.get("/api/models").json()["models"]


def test_instrument_analytics_api_returns_duration_and_greeks():
    from fastapi.testclient import TestClient
    from app import app
    client = TestClient(app)
    bond = client.post("/api/instruments/bond", json={"face": 1_000_000, "coupon_rate": .05, "maturity_years": 5, "yield_rate": .04})
    option = client.post("/api/instruments/option", json={"spot": 100, "strike": 100, "rate": .04, "volatility": .2, "time_years": 1})
    assert bond.status_code == 200 and bond.json()["dv01"] > 0
    assert option.status_code == 200 and option.json()["gamma"] > 0


def test_var_forecast_never_uses_the_day_it_predicts():
    r = series(rng.normal(0, .01, 900))
    before = risk.rolling_var(r)
    r2 = r.copy()
    r2.iloc[800:] = -.5
    pd.testing.assert_frame_equal(before.loc[:r.index[800]], risk.rolling_var(r2).loc[:r.index[800]])


def test_kupiec_accepts_right_rate_and_rejects_wrong_one():
    good, bad = np.zeros(2000, bool), np.zeros(2000, bool)
    good[::100] = bad[::25] = True
    assert risk.kupiec(good, .99) > .9 and risk.kupiec(bad, .99) < .001


def test_christoffersen_spots_clusters():
    spread, runs = np.zeros(2000, int), np.zeros(2000, int)
    spread[50::100] = 1
    runs[500:510] = runs[1500:1510] = 1
    assert risk.christoffersen(spread) > .05 and risk.christoffersen(runs) < .001


def test_backtest_handles_insufficient_history():
    result = risk.backtest_var(series([.01, -.01]), .99)
    assert result["historical"]["days"] == 0
    assert result["historical"]["status"] == "insufficient_data"
    assert result["historical"]["p_rate"] is None


def test_backtest_does_not_validate_all_breach_sequences():
    returns = series(np.full(160, -.02))
    result = risk.backtest_var(returns, .99)
    assert result["historical"]["status"] == "insufficient_data"
    assert result["historical"]["p_clustering"] is None


def market(n=1800, k=4, signal=0.0):
    r = rng.normal(.0002, .01, (n, k + 1))
    for i in range(1, n):  # optional momentum, so the evaluator has something real to find
        r[i] += signal * r[i - 1]
    cols = [f"S{i}" for i in range(k)] + ["MARKET"]
    return pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=pd.bdate_range("2010-01-01", periods=n), columns=cols)


def test_features_do_not_look_ahead():
    p = market(400)
    q = p.copy()
    q.iloc[300:] *= 3
    a, b = forecast.features(p), forecast.features(q)
    cut = p.index[299]
    pd.testing.assert_frame_equal(a[a.date <= cut][forecast.FEATURES], b[b.date <= cut][forecast.FEATURES])


def test_training_labels_end_before_the_test_year():
    p = market(1000)
    d = forecast.features(p)["date"].to_numpy()
    for _, tr, te in forecast.walk_forward(d, 2012):
        last = p.index.get_loc(pd.Timestamp(d[tr].max()))
        assert p.index[last + forecast.HORIZON] <= pd.Timestamp(d[te].min())


def test_evaluator_finds_a_planted_signal_but_not_noise():
    assert forecast.evaluate(market(signal=.6), 2013)["models"][0]["beats_baseline"]
    assert not forecast.evaluate(market(), 2013)["models"][0]["beats_baseline"]


def test_api():
    from fastapi.testclient import TestClient
    from app import app
    c = TestClient(app)
    r = c.post("/api/risk", json={"weights": {"AAPL": 50, "JNJ": 50}}).json()
    assert sum(h["risk_share"] for h in r["holdings"]) == pytest.approx(1)
    assert [model["name"] for model in r["risk_models"]] == ["historical", "parametric_normal", "monte_carlo_normal", "student_t", "garch_normal", "liquidity_adjusted", "evt_gpd", "factor_market", "factor_multi"]
    assert c.post("/api/risk", json={"weights": {"NOPE": 1}}).status_code == 400
    assert c.post("/api/risk", json={"weights": {"AAPL": 0}}).status_code == 400
    assert c.post("/api/risk", json={"weights": {"AAPL": -1, "JNJ": 2}}).status_code == 422


def test_api_health_and_structured_validation_error():
    from fastapi.testclient import TestClient
    from app import app
    c = TestClient(app)
    health = c.get("/healthz")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    error = c.post("/api/risk", json={"weights": {"AAPL": -1}})
    assert error.status_code == 422
    assert error.json()["error"]["code"] == "VALIDATION_ERROR"


def test_pre_trade_reports_impact_and_sector_limit_decision():
    from fastapi.testclient import TestClient
    from app import app
    c = TestClient(app)
    response = c.post("/api/pre-trade", json={
        "weights": {"AAPL": 50, "JNJ": 50}, "ticker": "MSFT", "notional": 500_000,
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["decision"] == "REQUIRES_APPROVAL"
    assert payload["impact"]["sector"] == "Technology"
    assert payload["after"]["var"] > 0
    assert payload["audit_id"]
    assert payload["approval_id"]
    assert c.get("/api/audit-events").json()["events"][0]["event_type"] == "PRE_TRADE_ASSESSMENT"
    assert c.get("/api/risk-limits").json()["limits"][0]["metric"] == "sector_exposure"
    approval = c.get("/api/approvals").json()["approvals"][0]
    decided = c.post(f"/api/approvals/{approval['id']}", json={"status": "APPROVED", "reviewer": "senior-risk"})
    assert decided.status_code == 200 and decided.json()["status"] == "APPROVED"


def test_market_pulse_returns_quote_tape_from_bundled_prices():
    from fastapi.testclient import TestClient
    from app import app
    c = TestClient(app)
    response = c.get("/api/market-pulse")
    assert response.status_code == 200
    payload = response.json()
    assert payload["as_of"] == "2022-12-28"
    assert [item["ticker"] for item in payload["items"]] == ["MARKET", "AAPL", "AMD", "BAC"]
    assert all("day_change" in item and "week_change" in item for item in payload["items"])


def test_data_metadata_describes_the_loaded_dataset():
    from fastapi.testclient import TestClient
    from app import app
    c = TestClient(app)
    response = c.get("/api/data-metadata")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "offline"
    assert payload["start_date"] == "2007-01-03"
    assert payload["as_of"] == "2022-12-28"
    assert payload["observations"] > 1000
    assert payload["benchmark"] == "MARKET"
    assert "AAPL" in payload["symbols"]
    assert payload["freshness"]["status"] == "stale"
    assert payload["freshness"]["alert"] is True


def test_market_data_freshness_marks_recent_data_fresh():
    from datetime import date
    from drawdown.market_data import freshness
    metadata = {"as_of": "2026-12-27"}
    result = freshness(metadata, today=date(2026, 12, 28), max_age_days=3)
    assert result == {"age_days": 1, "max_age_days": 3, "status": "fresh", "alert": False}


def test_point_in_time_universe_returns_dated_membership():
    from fastapi.testclient import TestClient
    from app import app
    response = TestClient(app).get("/api/universe?as_of=2022-12-28")
    assert response.status_code == 200
    payload = response.json()
    assert payload["as_of"] == "2022-12-28"
    assert "survivor bias" in payload["coverage"]
    assert any(member["ticker"] == "AAPL" for member in payload["members"])
    assert all(member["selection_status"] == "bundled_survivor" for member in payload["members"])
