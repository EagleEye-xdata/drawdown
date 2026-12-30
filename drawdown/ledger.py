"""Small persistent transaction ledger for the institutional simulation."""
from __future__ import annotations

import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class Ledger:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._create_schema()

    def _connect(self):
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _create_schema(self):
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS transactions (
                    id TEXT PRIMARY KEY,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
                    quantity REAL NOT NULL CHECK (quantity > 0),
                    price REAL NOT NULL CHECK (price > 0),
                    fees REAL NOT NULL DEFAULT 0 CHECK (fees >= 0),
                    currency TEXT NOT NULL DEFAULT 'USD',
                    fx_rate REAL NOT NULL DEFAULT 1 CHECK (fx_rate > 0),
                    trade_date TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS risk_limits (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    scope TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    threshold REAL NOT NULL CHECK (threshold > 0),
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS audit_events (
                    id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS approvals (
                    id TEXT PRIMARY KEY,
                    audit_id TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED')),
                    reviewer TEXT,
                    comment TEXT,
                    created_at TEXT NOT NULL,
                    decided_at TEXT
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS cash_events (
                    id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL CHECK (event_type IN ('DIVIDEND', 'SPLIT')),
                    ticker TEXT NOT NULL,
                    amount REAL NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'USD',
                    fx_rate REAL NOT NULL DEFAULT 1 CHECK (fx_rate > 0),
                    trade_date TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS model_versions (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    version TEXT NOT NULL,
                    model_type TEXT NOT NULL,
                    metrics TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('CHAMPION', 'CHALLENGER', 'RETIRED')),
                    created_at TEXT NOT NULL,
                    UNIQUE(name, version)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS alert_acknowledgements (
                    alert_id TEXT PRIMARY KEY,
                    actor TEXT NOT NULL,
                    comment TEXT,
                    acknowledged_at TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS notifications (
                    id TEXT PRIMARY KEY,
                    notification_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    read_at TEXT,
                    created_at TEXT NOT NULL
                )
            """)
            connection.execute("""
                INSERT OR IGNORE INTO risk_limits (id, name, scope, metric, threshold, created_at)
                VALUES ('technology-exposure', 'Technology exposure', 'Technology', 'sector_exposure', .40, ?)
            """, (datetime.now(timezone.utc).isoformat(),))

            columns = {row[1] for row in connection.execute("PRAGMA table_info(transactions)")}
            if "currency" not in columns:
                connection.execute("ALTER TABLE transactions ADD COLUMN currency TEXT NOT NULL DEFAULT 'USD'")
            if "fx_rate" not in columns:
                connection.execute("ALTER TABLE transactions ADD COLUMN fx_rate REAL NOT NULL DEFAULT 1")

    def record(self, ticker: str, side: str, quantity: float, price: float, fees: float = 0,
               trade_date: str | None = None, currency: str = "USD", fx_rate: float = 1.0) -> dict:
        ticker, side = ticker.upper(), side.upper()
        currency = currency.upper()
        if side not in {"BUY", "SELL"}:
            raise ValueError("side must be BUY or SELL")
        if quantity <= 0 or price <= 0 or fees < 0 or not currency.isalpha() or len(currency) != 3 or fx_rate <= 0:
            raise ValueError("quantity and price must be positive; fees cannot be negative; currency and FX rate are invalid")
        now = datetime.now(timezone.utc).isoformat()
        transaction = {
            "id": str(uuid4()), "ticker": ticker, "side": side,
            "quantity": float(quantity), "price": float(price), "fees": float(fees),
            "currency": currency, "fx_rate": float(fx_rate),
            "trade_date": trade_date or now[:10], "created_at": now,
        }
        with self._connect() as connection:
            connection.execute("""
                INSERT INTO transactions (id, ticker, side, quantity, price, fees, currency, fx_rate, trade_date, created_at)
                VALUES (:id, :ticker, :side, :quantity, :price, :fees, :currency, :fx_rate, :trade_date, :created_at)
            """, transaction)
        return transaction

    def transactions(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM transactions ORDER BY trade_date, created_at, id").fetchall()
        return [dict(row) for row in rows]

    def record_event(self, event_type: str, ticker: str, amount: float, currency: str = "USD",
                     fx_rate: float = 1.0, trade_date: str | None = None) -> dict:
        event_type, ticker, currency = event_type.upper(), ticker.upper(), currency.upper()
        if event_type not in {"DIVIDEND", "SPLIT"} or amount <= 0 or not currency.isalpha() or len(currency) != 3 or fx_rate <= 0:
            raise ValueError("invalid corporate action or dividend event")
        now = datetime.now(timezone.utc).isoformat()
        event = {"id": str(uuid4()), "event_type": event_type, "ticker": ticker, "amount": float(amount),
                 "currency": currency, "fx_rate": float(fx_rate), "trade_date": trade_date or now[:10], "created_at": now}
        with self._connect() as connection:
            connection.execute("""
                INSERT INTO cash_events (id, event_type, ticker, amount, currency, fx_rate, trade_date, created_at)
                VALUES (:id, :event_type, :ticker, :amount, :currency, :fx_rate, :trade_date, :created_at)
            """, event)
        return event

    def events(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM cash_events ORDER BY trade_date, created_at, id").fetchall()
        return [dict(row) for row in rows]

    def register_model(self, name: str, version: str, model_type: str, metrics: dict,
                       status: str = "CHALLENGER") -> dict:
        if status not in {"CHAMPION", "CHALLENGER", "RETIRED"} or not name or not version or not model_type:
            raise ValueError("invalid model version record")
        record = {"id": str(uuid4()), "name": name, "version": version, "model_type": model_type,
                  "metrics": metrics, "status": status, "created_at": datetime.now(timezone.utc).isoformat()}
        with self._connect() as connection:
            if status == "CHAMPION":
                connection.execute("UPDATE model_versions SET status = 'RETIRED' WHERE name = ? AND status = 'CHAMPION'", (name,))
            try:
                connection.execute("""
                    INSERT INTO model_versions (id, name, version, model_type, metrics, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (record["id"], name, version, model_type, json.dumps(metrics), status, record["created_at"]))
            except sqlite3.IntegrityError as error:
                raise ValueError("model version already exists") from error
        return record

    def models(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM model_versions ORDER BY name, created_at DESC").fetchall()
        return [{**dict(row), "metrics": json.loads(row["metrics"])} for row in rows]

    def acknowledge_alert(self, alert_id: str, actor: str, comment: str | None = None) -> dict:
        record = {"alert_id": alert_id, "actor": actor, "comment": comment,
                  "acknowledged_at": datetime.now(timezone.utc).isoformat()}
        with self._connect() as connection:
            connection.execute("""
                INSERT INTO alert_acknowledgements (alert_id, actor, comment, acknowledged_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(alert_id) DO UPDATE SET actor=excluded.actor, comment=excluded.comment,
                acknowledged_at=excluded.acknowledged_at
            """, (alert_id, actor, comment, record["acknowledged_at"]))
        return record

    def alert_acknowledgements(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM alert_acknowledgements ORDER BY acknowledged_at DESC").fetchall()
        return [dict(row) for row in rows]

    def create_notification(self, notification_type: str, severity: str, title: str, payload: dict) -> dict:
        record = {"id": str(uuid4()), "notification_type": notification_type, "severity": severity,
                  "title": title, "payload": payload, "read_at": None,
                  "created_at": datetime.now(timezone.utc).isoformat()}
        with self._connect() as connection:
            connection.execute("""
                INSERT INTO notifications (id, notification_type, severity, title, payload, read_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (record["id"], record["notification_type"], record["severity"], record["title"],
                  json.dumps(payload), record["read_at"], record["created_at"]))
        return record

    def notifications(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM notifications ORDER BY created_at DESC").fetchall()
        return [{**dict(row), "payload": json.loads(row["payload"])} for row in rows]

    def mark_notification_read(self, notification_id: str) -> dict | None:
        read_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            cursor = connection.execute("UPDATE notifications SET read_at = ? WHERE id = ?", (read_at, notification_id))
            if cursor.rowcount != 1:
                return None
            row = connection.execute("SELECT * FROM notifications WHERE id = ?", (notification_id,)).fetchone()
        return {**dict(row), "payload": json.loads(row["payload"])}

    def limits(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM risk_limits WHERE enabled = 1 ORDER BY name").fetchall()
        return [dict(row) for row in rows]

    def audit(self, event_type: str, payload: dict, actor: str = "system") -> dict:
        event = {"id": str(uuid4()), "event_type": event_type, "actor": actor,
                 "payload": payload, "created_at": datetime.now(timezone.utc).isoformat()}
        with self._connect() as connection:
            connection.execute("""
                INSERT INTO audit_events (id, event_type, actor, payload, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (event["id"], event["event_type"], event["actor"], json.dumps(payload), event["created_at"]))
        return event

    def audit_events(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM audit_events ORDER BY created_at DESC, id DESC").fetchall()
        return [{**dict(row), "payload": json.loads(row["payload"])} for row in rows]

    def audit_event(self, event_id: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM audit_events WHERE id = ?", (event_id,)).fetchone()
        return {**dict(row), "payload": json.loads(row["payload"])} if row else None

    def create_approval(self, audit_id: str) -> dict:
        approval = {"id": str(uuid4()), "audit_id": audit_id, "status": "PENDING",
                    "reviewer": None, "comment": None, "created_at": datetime.now(timezone.utc).isoformat(),
                    "decided_at": None}
        with self._connect() as connection:
            connection.execute("""
                INSERT INTO approvals (id, audit_id, status, reviewer, comment, created_at, decided_at)
                VALUES (:id, :audit_id, :status, :reviewer, :comment, :created_at, :decided_at)
            """, approval)
        return approval

    def approvals(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM approvals ORDER BY created_at DESC, id DESC").fetchall()
        return [dict(row) for row in rows]

    def approval(self, approval_id: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        return dict(row) if row else None

    def decide_approval(self, approval_id: str, status: str, reviewer: str, comment: str | None = None) -> dict:
        if status not in {"APPROVED", "REJECTED"}:
            raise ValueError("approval status must be APPROVED or REJECTED")
        decided_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            cursor = connection.execute("""
                UPDATE approvals SET status = ?, reviewer = ?, comment = ?, decided_at = ?
                WHERE id = ? AND status = 'PENDING'
            """, (status, reviewer, comment, decided_at, approval_id))
            if cursor.rowcount != 1:
                raise ValueError("approval was not found or is already decided")
            row = connection.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        return dict(row)

    def snapshot(self, current_prices: dict[str, float], initial_cash: float = 10_000_000) -> dict:
        positions: dict[str, dict[str, float]] = {}
        cash, realized = float(initial_cash), 0.0
        cash_by_currency = {"USD": float(initial_cash)}
        for transaction in self.transactions():
            ticker = transaction["ticker"]
            position = positions.setdefault(ticker, {"quantity": 0.0, "average_cost": 0.0})
            quantity, price, fees = transaction["quantity"], transaction["price"], transaction["fees"]
            currency, fx_rate = transaction.get("currency", "USD"), transaction.get("fx_rate", 1.0)
            base_price, base_fees = price * fx_rate, fees * fx_rate
            native_value = quantity * price + fees
            cash_by_currency.setdefault(currency, 0.0)
            if transaction["side"] == "BUY":
                total_cost = position["quantity"] * position["average_cost"] + quantity * base_price + base_fees
                position["quantity"] += quantity
                position["average_cost"] = total_cost / position["quantity"]
                cash -= quantity * base_price + base_fees
                cash_by_currency[currency] -= native_value
            else:
                if quantity > position["quantity"] + 1e-9:
                    raise ValueError(f"Sell exceeds position in {ticker}")
                realized += (base_price - position["average_cost"]) * quantity - base_fees
                position["quantity"] -= quantity
                cash += quantity * base_price - base_fees
                cash_by_currency[currency] += quantity * price - fees
        for event in self.events():
            position = positions.setdefault(event["ticker"], {"quantity": 0.0, "average_cost": 0.0})
            if event["event_type"] == "DIVIDEND":
                native_dividend = position["quantity"] * event["amount"]
                cash_by_currency.setdefault(event["currency"], 0.0)
                cash_by_currency[event["currency"]] += native_dividend
                cash += native_dividend * event["fx_rate"]
            elif position["quantity"] > 0:
                position["quantity"] *= event["amount"]
                position["average_cost"] /= event["amount"]
        output_positions = []
        market_value = 0.0
        unrealized = 0.0
        for ticker, position in positions.items():
            if position["quantity"] <= 1e-9:
                continue
            mark = float(current_prices.get(ticker, position["average_cost"]))
            value = position["quantity"] * mark
            pnl = (mark - position["average_cost"]) * position["quantity"]
            market_value += value
            unrealized += pnl
            output_positions.append({"ticker": ticker, "quantity": position["quantity"],
                                     "average_cost": position["average_cost"], "mark": mark,
                                     "market_value": value, "unrealized_pnl": pnl})
        return {"cash": cash, "cash_by_currency": cash_by_currency, "market_value": market_value, "nav": cash + market_value,
                "realized_pnl": realized, "unrealized_pnl": unrealized,
                "positions": sorted(output_positions, key=lambda row: row["ticker"]),
                "transaction_count": len(self.transactions()), "event_count": len(self.events())}
