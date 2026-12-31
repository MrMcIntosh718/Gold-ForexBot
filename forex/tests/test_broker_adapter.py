"""Tests for the unified BrokerAdapter interface and boundary rules."""
import ast
from pathlib import Path
import pytest

from forexgoldbot.broker_adapter import (
    BrokerAdapter,
    MT5BrokerAdapter,
    OandaBrokerAdapter,
    PaperBrokerAdapter,
)
from forexgoldbot.config import INSTRUMENTS


def test_broker_adapter_abstract_methods():
    expected = {"market_order", "close_position", "positions", "balance"}
    assert expected.issubset(BrokerAdapter.__abstractmethods__)


def test_paper_adapter_lifecycle():
    adapter = PaperBrokerAdapter(INSTRUMENTS["EUR/USD"], starting_balance=10000.0)
    assert adapter.balance() == 10000.0
    assert adapter.positions() == []

    pos = adapter.market_order("BUY", 1.0, 1.1000, 1.0950, 1.1050)
    assert pos is not None
    assert len(adapter.positions()) == 1
    assert adapter.positions()[0].id == pos.id

    assert adapter.close_position("nonexistent-id") is False
    assert adapter.close_position(pos.id, price=pos.entry_price) is True
    assert adapter.positions() == []
    assert adapter.balance() == pytest.approx(10000.0)


def test_paper_adapter_close_updates_balance():
    inst = INSTRUMENTS["EUR/USD"]
    adapter = PaperBrokerAdapter(inst, starting_balance=10000.0)
    pos = adapter.market_order("BUY", 1.0, 1.1000, 1.0900, 1.1200)
    assert pos is not None

    exit_price = pos.entry_price + 0.0010
    assert adapter.close_position(pos.id, price=exit_price) is True
    expected_pnl = 0.0010 * 1.0 * inst.contract_size
    assert adapter.balance() == pytest.approx(10000.0 + expected_pnl)


@pytest.mark.parametrize("adapter_cls,expected_word", [
    (OandaBrokerAdapter, "OANDA"),
    (MT5BrokerAdapter, "MT5"),
])
def test_stub_adapters_raise_not_implemented(adapter_cls, expected_word):
    adapter = adapter_cls()
    for call in (
        lambda: adapter.market_order("BUY", 1.0, 1.1, 1.09, 1.11),
        lambda: adapter.close_position("abc"),
        lambda: adapter.positions(),
        lambda: adapter.balance(),
    ):
        with pytest.raises(NotImplementedError, match=expected_word):
            call()


def test_strategy_modules_do_not_import_broker_mt5():
    src_dir = Path(__file__).resolve().parent.parent / "src" / "forexgoldbot"
    strategy_files = ["signals.py", "indicators.py", "backtest.py", "risk.py", "data.py"]
    offenders = []

    for filename in strategy_files:
        path = src_dir / filename
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "broker_mt5" in alias.name:
                        offenders.append(f"{filename}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "broker_mt5" in mod:
                    offenders.append(f"{filename}:{node.lineno}")

    assert offenders == [], f"Strategy modules must not import broker_mt5: {offenders}"
