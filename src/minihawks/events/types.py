"""Event type definitions."""
from enum import IntEnum

__all__ = ["EventType", "EVENT_NAMES"]


class EventType(IntEnum):
    """The six signed event types (Bacry, Jaisson and Muzy 2016 use eight;
    we fold 'limit order inside the spread' into the add types)."""
    MO_BUY = 0    # aggressive buy: trade with aggressor side B
    MO_SELL = 1   # aggressive sell: trade with aggressor side A
    LO_BID = 2    # limit buy added at or above the best bid
    LO_ASK = 3    # limit sell added at or below the best ask
    CX_BID = 4    # cancel at the best bid (not caused by a fill)
    CX_ASK = 5    # cancel at the best ask (not caused by a fill)


EVENT_NAMES = [e.name for e in EventType]
