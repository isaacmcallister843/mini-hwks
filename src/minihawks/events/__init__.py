"""Event definitions and encoders.

* ``EventType``: the 6 signed MBO event types used by direction 1.
* ``MBOEventEncoder`` / ``build_event_table``: book records -> events.
* ``classify_states`` / ``STATES``: phase 1's 6 states from BBO snapshots.
"""
from .bbo_states import IDLE, STATES, classify_states
from .mbo import MBOEventEncoder, build_event_table
from .types import EVENT_NAMES, EventType

__all__ = ["EventType", "EVENT_NAMES", "MBOEventEncoder", "build_event_table",
           "STATES", "IDLE", "classify_states"]
