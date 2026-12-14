"""Direction 1: passive quoting with a toxicity filter (markout study).

Pipeline parts, each replaceable by anything with the same interface:

    prepare_day:  book -> events -> timeline -> InsideSpreadQuoter fills -> add_markouts
    scorer:       HawkesFlowScorer | TradeImbalanceScorer | your own (fit/score)
    study:        WalkForwardStudy(scorer).run(days)
"""
from .costs import CostModel
from .markout import add_markouts
from .pipeline import prepare_day
from .quoting import InsideSpreadQuoter, LadderQuoter
from .scorers import HawkesFlowScorer, TradeImbalanceScorer
from .study import DayData, WalkForwardStudy, summarise_fills

__all__ = ["CostModel", "InsideSpreadQuoter", "LadderQuoter", "add_markouts", "prepare_day", "DayData",
           "HawkesFlowScorer", "TradeImbalanceScorer", "WalkForwardStudy", "summarise_fills"]
