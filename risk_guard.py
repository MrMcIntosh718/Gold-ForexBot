"""Deterministic pre-trade risk guard + idempotent order ledger.

Sits between ONNX/RL policy inference and broker adapters
(Robinhood Trading MCP, OANDA REST v20). Enforces:
- daily drawdown lockout (default -2.5% of start-of-day equity)
- asset-specific bid-ask spread limits
- single-trade notional cap (default 15% of equity)
- per-symbol entry cooldown
- SQLite-backed idempotency: AUTHORIZED is journaled BEFORE the
  network call, so retries/restarts never double-fire an order.

Saved 2026-12-26 from material Danavan shared, with fixes:
- broken indentation in execute_guarded repaired
- ledger defaults to I:/TradingData (E: unconfirmed, C: nearly full)
- cooldown_seconds is now actually enforced (was defined, never used)
- journal insert uses INSERT OR IGNORE + rowcount check so two
  concurrent identical intents cannot both pass
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Callable, Optional


@dataclass(frozen=True)
class OrderIntent:
    """Normalized order intent from RL/ONNX policy + contract selector."""

    broker: str  # "robinhood_mcp" | "oanda_v20"
    account_id: str  # e.g. "RH_AGENTIC" or "OANDA_SCALP_SUB"
    asset_class: str  # "option" | "stock" | "crypto" | "forex"
    symbol: str  # e.g. "SPY260109C00600000" or "EUR_USD"
    side: str  # "BUY" | "SELL"
    quantity: Decimal  # contracts, shares, or exact OANDA units
    bid: Decimal
    ask: Decimal
    bar_timestamp_utc: str  # ISO-8601 bar/tick timestamp (idempotency)
    strategy_tag: str = "ppo_v1"  # "scalp" | "intraday" | "swing"


@dataclass
class RiskConfig:
    """Hard deterministic limits enforced before any broker network I/O."""

    max_daily_loss_pct: Decimal = Decimal("0.025")  # 2.5% daily kill-switch
    max_position_notional_pct: Decimal = Decimal("0.15")  # 15% equity/trade
    max_option_spread_pct: Decimal = Decimal("0.05")  # (ask-bid)/mid > 5%
    max_stock_spread_pct: Decimal = Decimal("0.003")  # > 0.30%
    max_crypto_spread_pct: Decimal = Decimal("0.005")  # > 0.50%
    max_forex_spread_pips: Decimal = Decimal("1.8")  # > 1.8 pips
    cooldown_seconds: int = 15  # min seconds between entries per symbol


class PreTradeRiskGuard:
    """Deterministic pre-trade firewall and idempotent order ledger."""

    def __init__(
        self,
        db_path: str = "I:/TradingData/risk_ledger.db",
        config: Optional[RiskConfig] = None,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cfg = config or RiskConfig()
        self._manual_kill_switch = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_equity_anchors (
                    trading_date TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    start_equity TEXT NOT NULL,
                    locked_out INTEGER NOT NULL DEFAULT 0,
                    lockout_reason TEXT,
                    PRIMARY KEY (trading_date, account_id)
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS order_journal (
                    client_order_id TEXT PRIMARY KEY,
                    created_at_utc TEXT NOT NULL,
                    broker TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    broker_order_id TEXT,
                    rejection_reason TEXT,
                    payload_json TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def build_idempotency_key(intent: OrderIntent) -> str:
        canonical = (
            f"{intent.broker}|{intent.account_id}|{intent.symbol}|"
            f"{intent.side}|{intent.quantity}|{intent.bar_timestamp_utc}|"
            f"{intent.strategy_tag}"
        )
        return "rl_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

    def trigger_kill_switch(self, reason: str = "Manual operator halt") -> None:
        self._manual_kill_switch = True
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connect() as conn:
            conn.execute(
                "UPDATE daily_equity_anchors SET locked_out = 1, "
                "lockout_reason = ? WHERE trading_date = ?;",
                (reason, today),
            )

    def check_daily_loss(
        self, account_id: str, current_equity: Decimal
    ) -> tuple[bool, str]:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT start_equity, locked_out, lockout_reason "
                "FROM daily_equity_anchors "
                "WHERE trading_date = ? AND account_id = ?;",
                (today, account_id),
            ).fetchone()

            if row is None:
                conn.execute(
                    "INSERT INTO daily_equity_anchors "
                    "(trading_date, account_id, start_equity) VALUES (?, ?, ?);",
                    (today, account_id, str(current_equity)),
                )
                return True, "OK"

            start_equity = Decimal(row[0])
            if bool(row[1]):
                return False, f"ACCOUNT_LOCKED: {row[2]}"

            if start_equity > 0:
                drawdown_pct = (start_equity - current_equity) / start_equity
                if drawdown_pct >= self.cfg.max_daily_loss_pct:
                    reason = (
                        f"DailyMaxLoss tripped "
                        f"({drawdown_pct:.2%} >= {self.cfg.max_daily_loss_pct:.2%})"
                    )
                    conn.execute(
                        "UPDATE daily_equity_anchors SET locked_out = 1, "
                        "lockout_reason = ? "
                        "WHERE trading_date = ? AND account_id = ?;",
                        (reason, today, account_id),
                    )
                    return False, reason

        return True, "OK"

    def check_spread_and_size(
        self, intent: OrderIntent, current_equity: Decimal
    ) -> tuple[bool, str]:
        if intent.bid <= 0 or intent.ask <= 0 or intent.ask < intent.bid:
            return False, f"INVALID_QUOTE: bid={intent.bid}, ask={intent.ask}"

        mid = (intent.bid + intent.ask) * Decimal("0.5")
        spread = intent.ask - intent.bid
        spread_pct = spread / mid

        if intent.asset_class == "option":
            if spread_pct > self.cfg.max_option_spread_pct:
                return False, (
                    f"OPTION_SPREAD_TOO_WIDE: {spread_pct:.2%} > "
                    f"{self.cfg.max_option_spread_pct:.2%}"
                )
            notional = intent.ask * intent.quantity * Decimal("100")
        elif intent.asset_class == "stock":
            if spread_pct > self.cfg.max_stock_spread_pct:
                return False, (
                    f"STOCK_SPREAD_TOO_WIDE: {spread_pct:.3%} > "
                    f"{self.cfg.max_stock_spread_pct:.3%}"
                )
            notional = intent.ask * intent.quantity
        elif intent.asset_class == "crypto":
            if spread_pct > self.cfg.max_crypto_spread_pct:
                return False, (
                    f"CRYPTO_SPREAD_TOO_WIDE: {spread_pct:.3%} > "
                    f"{self.cfg.max_crypto_spread_pct:.3%}"
                )
            notional = intent.ask * intent.quantity
        elif intent.asset_class == "forex":
            pip_size = Decimal("0.01") if "JPY" in intent.symbol else Decimal("0.0001")
            spread_pips = spread / pip_size
            if spread_pips > self.cfg.max_forex_spread_pips:
                return False, (
                    f"FOREX_SPREAD_TOO_WIDE: {spread_pips:.2f} pips > "
                    f"{self.cfg.max_forex_spread_pips} pips"
                )
            notional = intent.quantity / Decimal("50")  # ~US 50:1 margin
        else:
            return False, f"UNSUPPORTED_ASSET_CLASS: {intent.asset_class}"

        max_notional = current_equity * self.cfg.max_position_notional_pct
        if notional > max_notional:
            return False, (
                f"POSITION_SIZE_EXCEEDED: notional={notional:.2f} > "
                f"cap={max_notional:.2f}"
            )

        return True, "OK"

    def check_cooldown(self, intent: OrderIntent) -> tuple[bool, str]:
        """Block entries on the same symbol inside the cooldown window."""
        if self.cfg.cooldown_seconds <= 0:
            return True, "OK"
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(created_at_utc) FROM order_journal "
                "WHERE account_id = ? AND symbol = ? "
                "AND status IN ('AUTHORIZED', 'SUBMITTED', 'FILLED');",
                (intent.account_id, intent.symbol),
            ).fetchone()
        if row and row[0]:
            last = datetime.fromisoformat(row[0])
            elapsed = (datetime.now(timezone.utc) - last).total_seconds()
            if elapsed < self.cfg.cooldown_seconds:
                return False, (
                    f"COOLDOWN_ACTIVE: {intent.symbol} entered "
                    f"{elapsed:.0f}s ago < {self.cfg.cooldown_seconds}s"
                )
        return True, "OK"

    def execute_guarded(
        self,
        intent: OrderIntent,
        current_equity: Decimal,
        dispatch_fn: Callable[[OrderIntent, str], dict[str, Any]],
    ) -> dict[str, Any]:
        if self._manual_kill_switch:
            return {"accepted": False, "reason": "GLOBAL_KILL_SWITCH_ACTIVE"}

        client_order_id = self.build_idempotency_key(intent)
        now_iso = datetime.now(timezone.utc).isoformat()

        # 1. Idempotency: reject duplicate client_order_id immediately
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT status, broker_order_id FROM order_journal "
                "WHERE client_order_id = ?;",
                (client_order_id,),
            ).fetchone()
            if existing is not None:
                return {
                    "accepted": False,
                    "reason": f"DUPLICATE_ORDER_BLOCKED (status={existing[0]})",
                    "client_order_id": client_order_id,
                    "broker_order_id": existing[1],
                }

        # 2. Daily drawdown circuit breaker
        ok_dd, reason_dd = self.check_daily_loss(intent.account_id, current_equity)
        if not ok_dd:
            self._record_journal(
                client_order_id, now_iso, intent, "REJECTED", None, reason_dd
            )
            return {
                "accepted": False,
                "reason": reason_dd,
                "client_order_id": client_order_id,
            }

        # 3. Spread & notional sizing filter
        ok_liq, reason_liq = self.check_spread_and_size(intent, current_equity)
        if not ok_liq:
            self._record_journal(
                client_order_id, now_iso, intent, "REJECTED", None, reason_liq
            )
            return {
                "accepted": False,
                "reason": reason_liq,
                "client_order_id": client_order_id,
            }

        # 4. Cooldown
        ok_cd, reason_cd = self.check_cooldown(intent)
        if not ok_cd:
            self._record_journal(
                client_order_id, now_iso, intent, "REJECTED", None, reason_cd
            )
            return {
                "accepted": False,
                "reason": reason_cd,
                "client_order_id": client_order_id,
            }

        # 5. Journal AUTHORIZED BEFORE network call (at-most-once).
        #    INSERT OR IGNORE + rowcount closes the concurrent race.
        inserted = self._record_journal(
            client_order_id, now_iso, intent, "AUTHORIZED", None, None
        )
        if not inserted:
            return {
                "accepted": False,
                "reason": "DUPLICATE_ORDER_BLOCKED (concurrent)",
                "client_order_id": client_order_id,
            }

        # 6. Dispatch to broker adapter
        try:
            broker_resp = dispatch_fn(intent, client_order_id)
            broker_id = str(broker_resp.get("id", ""))
            self._update_journal_status(client_order_id, "SUBMITTED", broker_id, None)
            return {
                "accepted": True,
                "client_order_id": client_order_id,
                "broker_order_id": broker_id,
                "response": broker_resp,
            }
        except Exception as exc:
            self._update_journal_status(client_order_id, "FAILED", None, str(exc))
            return {
                "accepted": False,
                "reason": f"BROKER_DISPATCH_ERROR: {exc}",
                "client_order_id": client_order_id,
            }

    def _record_journal(
        self,
        client_order_id: str,
        created_at_utc: str,
        intent: OrderIntent,
        status: str,
        broker_order_id: Optional[str],
        rejection_reason: Optional[str],
    ) -> bool:
        payload = json.dumps(
            {
                "broker": intent.broker,
                "account_id": intent.account_id,
                "asset_class": intent.asset_class,
                "symbol": intent.symbol,
                "side": intent.side,
                "quantity": str(intent.quantity),
                "bid": str(intent.bid),
                "ask": str(intent.ask),
                "bar_timestamp_utc": intent.bar_timestamp_utc,
                "strategy_tag": intent.strategy_tag,
            }
        )
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO order_journal (
                    client_order_id, created_at_utc, broker, account_id,
                    symbol, side, quantity, status, broker_order_id,
                    rejection_reason, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    client_order_id,
                    created_at_utc,
                    intent.broker,
                    intent.account_id,
                    intent.symbol,
                    intent.side,
                    str(intent.quantity),
                    status,
                    broker_order_id,
                    rejection_reason,
                    payload,
                ),
            )
            return cur.rowcount == 1

    def _update_journal_status(
        self,
        client_order_id: str,
        status: str,
        broker_order_id: Optional[str],
        rejection_reason: Optional[str],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE order_journal SET status = ?, broker_order_id = ?, "
                "rejection_reason = ? WHERE client_order_id = ?;",
                (status, broker_order_id, rejection_reason, client_order_id),
            )
