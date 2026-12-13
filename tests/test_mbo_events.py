import numpy as np
import pandas as pd

from minihawks.book import book_timeline, reconstruct_top_of_book
from minihawks.data.mbo import normalise_mbo
from minihawks.events import EventType, MBOEventEncoder


def _mbo(records):
    df = pd.DataFrame(records, columns=["ts", "action", "side", "price", "size", "order_id"])
    df["order_id"] = df["order_id"].astype("uint64")
    return df


RECORDS = [
    (1, "A", "B", 10.00, 100, 1),   # bid 10.00
    (2, "A", "A", 10.05, 200, 2),   # ask 10.05 (5 tick spread)
    (3, "A", "B", 10.01, 100, 3),   # improves bid -> LO_BID
    (4, "A", "B", 9.98, 100, 4),    # deeper bid -> ignored
    (5, "T", "A", 10.01, 60, 0),    # sell aggressor, two prints at the same ts
    (5, "T", "A", 10.01, 40, 0),
    (5, "F", "B", 10.01, 100, 3),
    (5, "C", "B", 10.01, 100, 3),   # fill-induced cancel -> not a CX event
    (6, "C", "A", 10.05, 200, 2),   # real cancel at best ask -> CX_ASK, ask side empty
]


def test_book_events_and_timeline():
    book = reconstruct_top_of_book(_mbo(RECORDS))
    assert book.loc[2, "bid_px"] == 10.01
    assert book.loc[7, "bid_px"] == 10.00            # order 3 removed after its fill
    assert np.isnan(book.loc[8, "ask_px"])
    ev = MBOEventEncoder().fit_transform(book)
    assert list(ev["etype"]) == [EventType.LO_BID, EventType.LO_ASK, EventType.LO_BID,
                                 EventType.MO_SELL, EventType.CX_ASK]
    mo = ev[ev["etype"] == EventType.MO_SELL].iloc[0]
    assert mo["size"] == 100 and mo["bid_px_before"] == 10.01
    tl = book_timeline(book)
    # the timeline only shows the book after each timestamp's last record
    at5 = tl[tl.ts == 5].iloc[0]
    assert at5["bid_px"] == 10.00 and at5["ask_px"] == 10.05
    assert 4 not in set(tl.ts)                         # deeper add changed nothing at the top


def test_modify_and_clear():
    book = reconstruct_top_of_book(_mbo([
        (1, "A", "B", 10.00, 100, 1),
        (2, "M", "B", 10.02, 50, 1),    # order moves up
        (3, "R", "N", 0.0, 0, 0),       # clear book
    ]))
    assert book.loc[1, "bid_px"] == 10.02 and book.loc[1, "bid_sz"] == 50
    assert np.isnan(book.loc[2, "bid_px"])


def test_normalise_fixed_point_prices():
    raw = pd.DataFrame({"ts_recv": [1_700_000_000_000_000_000], "action": ["A"], "side": ["B"],
                        "price": [10_010_000_000], "size": [5], "order_id": [7]})
    out = normalise_mbo(raw)
    assert out.loc[0, "price"] == 10.01 and out.loc[0, "ts"] == 1_700_000_000_000_000_000
