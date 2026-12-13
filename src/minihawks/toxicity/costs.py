"""Per-share costs of a passive (maker) fill.

STAND-IN NUMBERS, not a quote from any broker: roughly a US retail broker's
lowest-volume per-share tier. They are kept in one object so every result
states its assumptions and the fee line is reported on its own (see
``add_markouts``), which makes it easy to see how much fees cost and to
rerun with different values once a broker is chosen.
"""
from dataclasses import dataclass

__all__ = ["CostModel"]


@dataclass(frozen=True)
class CostModel:
    commission_per_share: float = 0.0035    # broker commission (stand-in)
    clearing_per_share: float = 0.0002      # clearing / pass-through fees (stand-in)
    maker_rebate_per_share: float = 0.0020  # exchange rebate for adding liquidity (stand-in)
    other_per_share: float = 0.0            # regulatory fees, slippage buffer, ...

    @property
    def fees_per_share(self) -> float:
        """Everything we pay per share (positive number)."""
        return self.commission_per_share + self.clearing_per_share + self.other_per_share

    def net_per_share(self) -> float:
        """Rebate minus fees for one passive fill (negative = net cost)."""
        return self.maker_rebate_per_share - self.fees_per_share
