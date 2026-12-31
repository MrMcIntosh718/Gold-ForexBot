"""Deterministic offline long-option simulator with an optional Gymnasium adapter."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
from math import log
from numbers import Integral

import numpy as np

from options_rl_rules import (
    OPT_IN_FLAGS, RESEARCH, RiskLimits, finite, long_entry_costs, observed_spread,
    research_overrides, trading_date,
)
from options_walk_forward import ClosedTrade


@dataclass(frozen=True)
class Decision:
    action: int
    estimated_profit_probability: float | None = None
    contracts: int = RESEARCH.max_contracts


@dataclass(frozen=True)
class Candidate:
    symbol: str
    premium: float
    debit_per_contract: float
    worst_case_per_contract: float
    price_source: str
    expires_at: datetime


@dataclass(frozen=True)
class Snapshot:
    timestamp: datetime
    observation: np.ndarray
    call: Candidate | None
    put: Candidate | None
    active_contract: str | None
    cash: float
    daily_loss_remaining: float


def snapshot_hash(snapshot: Snapshot) -> str:
    """Hash the pre-decision observation and the other fields available to the policy."""
    observation = np.asarray(snapshot.observation, dtype="<f4", order="C")
    metadata = {
        "schema": "options_snapshot_v1", "shape": observation.shape,
        "timestamp": snapshot.timestamp.astimezone(timezone.utc).isoformat(),
        "call": asdict(snapshot.call) if snapshot.call else None,
        "put": asdict(snapshot.put) if snapshot.put else None,
        "active_contract": snapshot.active_contract, "cash": snapshot.cash,
        "daily_loss_remaining": snapshot.daily_loss_remaining,
    }
    header = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False,
                        default=lambda value: value.astimezone(timezone.utc).isoformat())
    return sha256(header.encode("utf-8") + b"\n" + observation.tobytes()).hexdigest()


@dataclass
class Position:
    symbol: str
    action: int
    contracts: int
    expires_at: datetime
    entered_at: datetime
    debit: Decimal
    loss_reserve: Decimal
    quote_at: datetime
    bid: Decimal
    log_index: int


@dataclass
class DailyRisk:
    realized_pnl: Decimal = Decimal(0)
    peak_committed_loss: Decimal = Decimal(0)
    blocked_entries: int = 0
    breached: bool = False


class OptionsTradingEnv:
    """Decide at the current tick and execute at a strictly later tick.

    Stale quotes cannot value or fill a position. Unpriced expiry or fold-end
    closes use a zero recovery in the research ledger.
    """

    def __init__(self, dataset, window_size=64, *, risk: RiskLimits | None = None,
                 probability_model_id: str | None = None):
        if not isinstance(window_size, Integral) or not 1 <= window_size < len(dataset["timestamps"]):
            raise ValueError("Require an observation window and at least one later timestamp")
        self.timestamps = tuple(dataset["timestamps"])
        if (any(timestamp.utcoffset() is None for timestamp in self.timestamps)
                or any(a >= b for a, b in zip(self.timestamps, self.timestamps[1:]))):
            raise ValueError("Use unique, increasing, time-zone-aware timestamps")
        self.features = np.asarray(dataset["features"], dtype=np.float32)
        if (self.features.ndim != 2 or len(self.features) != len(self.timestamps)
                or not np.isfinite(self.features).all() or len(dataset["candidates"]) != len(self.timestamps)):
            raise ValueError("Observation rows and candidates must align with timestamps")
        self.market = dataset["market"]
        self.candidates = dataset["candidates"]
        self.market_policy = dataset["market_policy"]
        self.window_size = window_size
        self.probability_model_id = probability_model_id
        self.risk = risk if risk is not None else RiskLimits()
        self.fee = Decimal(str(self.risk.contract_fee))
        self.cash_start = Decimal(str(self.risk.initial_balance))
        self.debit_cap = Decimal(str(self.risk.max_trade_debit))
        self.loss_cap = Decimal(str(self.risk.max_premium_loss))
        self.daily_cap = Decimal(str(self.risk.max_daily_loss))
        self.slippage = Decimal(str(self.risk.fallback_slippage_pct))
        self.run_overrides = {
            "risk": research_overrides(self.risk),
            "market": research_overrides(self.market_policy),
        }
        self.reset()

    def reset(self, *, seed=None, options=None):
        self.current_step = self.window_size - 1
        self.cash = self.equity = self.peak_equity = self.cash_start
        self.position = None
        self.events = Counter()
        self.trades = []
        self.probability_entries = []
        self._updated_probability_entry = None
        self.days = {}
        self.quantity_adjustment = None
        self.done = False
        self._record_daily(self.timestamps[self.current_step])
        return self.snapshot().observation, {"research_overrides": self.run_overrides}

    def continue_from(self, previous):
        """Carry the closed OOS account, its peak and day ledger into a later fold."""
        first_decision = self.timestamps[self.current_step]
        if (not previous.done or previous.position is not None or self.position is not None
                or self.trades or previous.timestamps[-1] > first_decision
                or self.risk != previous.risk or self.market_policy != previous.market_policy):
            raise ValueError("Continuation requires a completed, flat and earlier fold with identical settings")
        self.cash = self.equity = previous.cash
        self.peak_equity = previous.peak_equity
        self.days = {day: replace(state) for day, state in previous.days.items()}
        self._record_daily(first_decision)

    def _committed_loss(self, day):
        realized_loss = max(Decimal(0), -day.realized_pnl)
        reserve = self.position.loss_reserve if self.position is not None else Decimal(0)
        return realized_loss + reserve

    def _record_daily(self, timestamp):
        day = self.days.setdefault(trading_date(timestamp), DailyRisk())
        committed = self._committed_loss(day)
        day.peak_committed_loss = max(day.peak_committed_loss, committed)
        day.breached = day.breached or committed > self.daily_cap
        return day

    def daily_report(self):
        return {
            date.isoformat(): {
                "realized_net_pnl": float(state.realized_pnl),
                "peak_committed_loss": float(state.peak_committed_loss),
                "blocked_entries": state.blocked_entries,
                "breach": state.breached,
            }
            for date, state in sorted(self.days.items())
        }

    def _row(self, timestamp, symbol):
        row = self.market.get(timestamp, {}).get(symbol)
        if (row is not None and row.get("timestamp") == timestamp and row.get("symbol") == symbol
                and self.market_policy.reject_reason(row) is None):
            return row
        return None

    def _entry_row(self, timestamp, symbol, side):
        row = self._row(timestamp, symbol)
        if (row is None or row["opt_type"] != side
                or not self.market_policy.permits_expiry(timestamp, row["expiry_timestamp"])):
            return None
        if self.market_policy.quote_source(row) == "observed_quote":
            if observed_spread(row["bid"], row["ask"]) >= RESEARCH.max_entry_spread:
                return None
        return row

    def _candidate(self, side):
        timestamp = self.timestamps[self.current_step]
        symbol = self.candidates[self.current_step].get(side)
        row = self._entry_row(timestamp, symbol, side)
        if row is None:
            return None
        _, ask, source = self._prices(row)
        debit, reserve = long_entry_costs(ask, self.fee)
        return Candidate(symbol, float(ask), float(debit), float(reserve),
                         source, row["expiry_timestamp"])

    def snapshot(self):
        call, put = self._candidate("C"), self._candidate("P")
        position = self.position
        timestamp = self.timestamps[self.current_step]
        day = self.days[trading_date(timestamp)]
        remaining = max(Decimal(0), self.daily_cap - self._committed_loss(day))
        market_value = float(self._position_value())
        position_return = market_value / float(position.debit) - 1 if position else 0
        state = np.array([
            position.action if position else 0, np.clip(position_return, -1, 5),
            float(self.cash / self.cash_start), float(call is not None), float(put is not None),
            float(remaining / self.daily_cap),
            call.worst_case_per_contract / float(self.loss_cap) if call else 0,
            put.worst_case_per_contract / float(self.loss_cap) if put else 0,
        ], dtype=np.float32)
        start = self.current_step - self.window_size + 1
        feature_window = self.features[start:self.current_step + 1].flatten()
        observation = np.concatenate((feature_window, state))
        return Snapshot(timestamp, observation, call, put,
                        position.symbol if position else None, float(self.cash), float(remaining))

    def _prices(self, row):
        source = self.market_policy.quote_source(row)
        if source == "observed_quote":
            return Decimal(str(row["bid"])), Decimal(str(row["ask"])), source
        close = Decimal(str(row["close"]))
        return close * (1 - self.slippage), close * (1 + self.slippage), source

    def _enter(self, decision, row, timestamp, decision_snapshot=None):
        probability = decision.estimated_profit_probability
        if not finite(probability) or not RESEARCH.profit_probability_threshold < Decimal(str(probability)) <= 1:
            self.events["probability_gate"] += 1
            return
        if not isinstance(decision.contracts, Integral) or isinstance(decision.contracts, bool):
            self.events["invalid_quantity"] += 1
            return

        bid, ask, source = self._prices(row)
        entry_cost, reserve_per_contract = long_entry_costs(ask, self.fee)
        requested = int(decision.contracts)
        clamped = max(RESEARCH.min_contracts, min(RESEARCH.max_contracts, requested))
        if clamped != requested:
            self.events["quantity_clamped_to_range"] += 1
        self.quantity_adjustment = {"requested": requested, "range_clamped": clamped, "filled": 0}
        affordable = min(
            clamped,
            int(self.cash // reserve_per_contract),
            int(self.debit_cap // entry_cost),
            int(self.loss_cap // reserve_per_contract),
        )
        day = self._record_daily(timestamp)
        daily_remaining = max(Decimal(0), self.daily_cap - self._committed_loss(day))
        daily_quantity = int(daily_remaining // reserve_per_contract)
        if not daily_remaining or (affordable >= RESEARCH.min_contracts > daily_quantity):
            day.blocked_entries += 1
            self.events["daily_loss_entry_blocked"] += 1
            return
        if self.position is not None:
            self.events["additional_position_blocked"] += 1
            return
        if affordable < RESEARCH.min_contracts:
            self.events["minimum_size_unaffordable"] += 1
            return
        quantity = min(affordable, daily_quantity)
        if affordable < clamped:
            self.events["quantity_reduced_by_cash_or_position_caps"] += 1
        if quantity < affordable:
            self.events["quantity_reduced_by_daily_cap"] += 1
        self.quantity_adjustment["filled"] = quantity
        debit = entry_cost * quantity
        if decision_snapshot is None:
            raise ValueError("A point-in-time decision snapshot is required for a fill")
        log_index = len(self.probability_entries)
        self.probability_entries.append({
            "schema_version": 1, "sequence": log_index + 1, "split": "standalone",
            "model_id": self.probability_model_id, "contract": row["symbol"],
            "decision_at": decision_snapshot.timestamp.astimezone(timezone.utc).isoformat(),
            "entry_at": timestamp.astimezone(timezone.utc).isoformat(),
            "features_sha256": snapshot_hash(decision_snapshot),
            "probability": float(probability), "calibration_status": "uncalibrated",
            "quantity": quantity, "entry_price_source": source,
            "exit_at": None, "exit_reason": None, "net_pnl": None, "outcome_label": None,
            "label_status": "open",
        })
        self._updated_probability_entry = log_index
        self.cash -= debit
        self.position = Position(row["symbol"], decision.action, quantity, row["expiry_timestamp"],
                                 timestamp, debit, reserve_per_contract * quantity, timestamp, bid, log_index)
        self._record_daily(timestamp)
        self.events[f"entry_{source}"] += 1
        self.events["entry_probability_uncalibrated"] += 1
        self._record_fill_flags(row)

    def _record_fill_flags(self, row):
        for flag in sorted(OPT_IN_FLAGS.intersection(row["quality_flags"])):
            self.events[f"fill_opt_in_{flag}"] += 1
        if row["volume"] is None:
            self.events["fill_opt_in_missing_volume"] += 1
        if trading_date(row["timestamp"]) == trading_date(row["expiry_timestamp"]):
            self.events["fill_opt_in_0dte"] += 1

    def _close(self, timestamp, credit, reason):
        position = self.position
        day = self._record_daily(timestamp)
        pnl = credit - position.debit
        entry = self.probability_entries[position.log_index]
        observed = reason == "exit_observed_quote" and entry["entry_price_source"] == "observed_quote"
        entry.update(exit_at=timestamp.astimezone(timezone.utc).isoformat(), exit_reason=reason,
                     net_pnl=float(pnl), outcome_label=int(pnl > 0) if observed else None,
                     label_status="observed_quote_replay" if observed else "unverified_outcome")
        self._updated_probability_entry = position.log_index
        self.cash += credit
        self.trades.append(ClosedTrade(position.entered_at, timestamp, float(pnl)))
        self.position = None
        day.realized_pnl += pnl
        self._record_daily(timestamp)
        self.events[reason] += 1

    def _position_value(self):
        if (self.position is None
                or self.timestamps[self.current_step] - self.position.quote_at > self.risk.max_quote_age):
            return Decimal(0)
        return max(Decimal(0), (self.position.bid * RESEARCH.contract_multiplier - self.fee)
                   * self.position.contracts)

    def _manage_position(self, action, timestamp, ending):
        position = self.position
        if timestamp >= position.expires_at:
            self._close(position.expires_at, Decimal(0), "expiry_unpriced_writeoff")
            return
        row = self._row(timestamp, position.symbol)
        if row is not None and row["expiry_timestamp"] == position.expires_at:
            bid, _, source = self._prices(row)
            position.quote_at, position.bid = timestamp, bid
            if ending or action != position.action:
                credit = (bid * RESEARCH.contract_multiplier - self.fee) * position.contracts
                self._record_fill_flags(row)
                self._close(timestamp, credit, f"exit_{source}")
        elif ending:
            self._close(timestamp, Decimal(0), "fold_end_unpriced_writeoff")
        else:
            if timestamp - position.quote_at > self.risk.max_quote_age:
                self.events["stale_quote_zero_mark"] += 1
            if action != position.action:
                self.events["exit_no_fresh_quote"] += 1

    def step(self, decision: Decision):
        if self.done:
            raise RuntimeError("Reset before starting another episode")
        if (not isinstance(decision, Decision) or not isinstance(decision.action, Integral)
                or isinstance(decision.action, bool) or decision.action not in (0, 1, 2)):
            raise ValueError("Expected a Decision with action 0=flat, 1=call or 2=put")

        now = self.timestamps[self.current_step]
        side = {1: "C", 2: "P"}.get(decision.action)
        was_flat = self.position is None
        decision_snapshot = self.snapshot() if side and was_flat else None
        candidate = None
        if decision_snapshot is not None:
            candidate = decision_snapshot.call if side == "C" else decision_snapshot.put
        previous_equity = self.equity
        self.quantity_adjustment = None
        self._updated_probability_entry = None
        self.current_step += 1
        timestamp = self.timestamps[self.current_step]
        self.done = self.current_step == len(self.timestamps) - 1
        if not was_flat:
            self._manage_position(decision.action, timestamp, self.done)
        elif candidate is not None and not self.done:
            row = self._entry_row(timestamp, candidate.symbol, side)
            if (row is None or row["expiry_timestamp"] != candidate.expires_at
                    or timestamp - now > self.risk.max_entry_delay):
                self.events["entry_no_fresh_quote"] += 1
            else:
                self._enter(decision, row, timestamp, decision_snapshot)

        self.equity = self.cash + self._position_value()
        day = self._record_daily(timestamp)
        self.peak_equity = max(self.peak_equity, self.equity)
        drawdown = float((self.peak_equity - self.equity) / self.peak_equity)
        reward = log(float(max(self.equity, Decimal(".01")) /
                           max(previous_equity, Decimal(".01"))))
        reward -= 15 * max(0.0, drawdown - .025) ** 2
        position = self.position
        info = {
            "cash": float(self.cash),
            "equity": float(self.equity),
            "drawdown": drawdown,
            "active_contract": position.symbol if position else None,
            "contracts": position.contracts if position else 0,
            "entry_debit": float(position.debit) if position else None,
            "open_worst_case_reserve": float(position.loss_reserve) if position else 0.0,
            "trading_date": trading_date(timestamp).isoformat(),
            "daily_realized_net_pnl": float(day.realized_pnl),
            "daily_loss_remaining": float(max(Decimal(0), self.daily_cap - self._committed_loss(day))),
            "daily_loss_blocked_entries": day.blocked_entries,
            "daily_loss_breach": day.breached,
            "quantity_adjustment": self.quantity_adjustment,
            "research_overrides": self.run_overrides,
            "execution_events": dict(self.events),
        }
        if self._updated_probability_entry is not None:
            info["probability_entry"] = dict(self.probability_entries[self._updated_probability_entry])
        return self.snapshot().observation, reward, self.done, False, info

    def as_gymnasium(self, estimate_probability):
        """Expose Gymnasium spaces; the injected estimator sees only the current snapshot."""
        import gymnasium as gym

        simulator = self

        class GymAdapter(gym.Env):
            def __init__(self):
                self.action_space = gym.spaces.Discrete(3)
                self.observation_space = gym.spaces.Box(
                    -np.inf, np.inf, shape=simulator.snapshot().observation.shape, dtype=np.float32
                )

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                return simulator.reset(seed=seed, options=options)

            def step(self, action):
                probability = estimate_probability(simulator.snapshot(), action) if action else None
                return simulator.step(Decision(action, probability))

        return GymAdapter()
