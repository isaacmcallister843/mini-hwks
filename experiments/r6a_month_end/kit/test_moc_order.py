"""Mocked tests for moc_order.py (no TWS, no network):  .venv-arm\\Scripts\\python -m pytest experiments/r6a_month_end/kit"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moc_order as M  # noqa: E402


class FakeTrade:
    def __init__(self, order):
        self.order = order
        order.orderId = 4242


class FakeIB:
    def __init__(self, accounts):
        self.accounts, self.placed, self.connected = accounts, [], None

    def connect(self, host, port, clientId, readonly):
        self.connected = (host, port)

    def managedAccounts(self):
        return self.accounts

    def placeOrder(self, contract, order):
        self.placed.append((contract, order))
        return FakeTrade(order)

    def disconnect(self):
        pass


def test_first_row_of_calendar():
    o = M.order_for("2026-12-23", 2500, price=92.06)
    assert o["action"] == "BUY" and o["totalQuantity"] == 27 and o["orderType"] == "MOC" and o["tif"] == "DAY"
    assert M.order_for("2026-12-31", shares=27)["action"] == "SELL"


def test_not_a_calendar_date_and_sell_needs_shares():
    with pytest.raises(M.Refused):
        M.order_for("2026-12-24", price=92)
    with pytest.raises(M.Refused):
        M.order_for("2026-12-31")


@pytest.mark.parametrize("port", [7496, 4001, 4000, 7498, 80])
def test_refuses_other_ports(port, tmp_path):
    ib = FakeIB(["DU1234567"])
    with pytest.raises(M.Refused):
        M.send_paper(M.order_for("2026-12-23", price=92), port, ib=ib, log=tmp_path / "l")
    assert ib.connected is None and not ib.placed


def test_refuses_other_host():
    with pytest.raises(M.Refused):
        M.check_connection(7497, host="192.168.1.5")


@pytest.mark.parametrize("accts", [["U1234567"], ["DU1234567", "U7654321"], []])
def test_refuses_non_paper_accounts(accts, tmp_path):
    ib = FakeIB(accts)
    with pytest.raises(M.Refused):
        M.send_paper(M.order_for("2026-12-23", price=92), 7497, ib=ib, log=tmp_path / "l")
    assert not ib.placed


@pytest.mark.parametrize("port", M.PAPER_PORTS)
def test_paper_order_fields(port, tmp_path):
    ib = FakeIB(["DU1234567"])
    oid = M.send_paper(M.order_for("2026-12-23", price=92.06), port, ib=ib, log=tmp_path / "l")
    (c, o), = ib.placed
    assert oid == 4242 and ib.connected == ("127.0.0.1", port)
    assert (c.symbol, c.exchange, c.currency) == ("IEF", "SMART", "USD")
    assert (o.action, o.totalQuantity, o.orderType, o.tif) == ("BUY", 27, "MOC", "DAY")
    assert "orderId=4242" in (tmp_path / "l").read_text()


def test_dry_run_is_default(capsys):
    assert M.main(["--date", "2026-12-23", "--price", "92.06"]) == 0
    assert "nothing sent" in capsys.readouterr().out


def test_no_live_switch_in_code():
    src = (Path(__file__).parent / "moc_order.py").read_text()
    assert "7496" not in src.replace("live ports 7496/4001 are refused", "")
    assert "--live" not in src and "os.environ" not in src and "getenv" not in src
