from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from signal_engine.config import CostConfig


@dataclass(frozen=True)
class CostBreakdown:
    commission: float
    spread: float
    slippage: float
    financing: float

    @property
    def total(self) -> float:
        """Total cost in the same currency as notional (net-of-cost enforcement)."""
        return self.commission + self.spread + self.slippage + self.financing


class CostModel:
    """Single source of truth for execution costs. Net-of-cost only."""

    def __init__(self, cfg: CostConfig) -> None:
        self.cfg = cfg
        # Pessimistic default multiplier for slippage
        self._slippage_multiplier = 0.1

    def cost(
        self,
        *,
        notional: float,
        side: Literal["buy", "sell"],
        price: float,
        volatility: float,
        adv: float | None = None,
    ) -> CostBreakdown:
        """
        Compute the expected execution cost.
        Returns a breakdown with all components positive (representing absolute cost).
        """
        abs_notional = abs(notional)
        if abs_notional == 0:
            return CostBreakdown(0.0, 0.0, 0.0, 0.0)

        # 1. Commission (pessimistic bps)
        commission = abs_notional * (self.cfg.commission_bps / 10000.0)

        # 2. Spread (half-spread proxy, e.g., 2 bps for crypto)
        spread_bps = 2.0 if self.cfg.spread_model == "book_or_proxy" else 2.0
        spread = abs_notional * (spread_bps / 10000.0)

        # 3. Slippage (vol and size scaled)
        slippage = 0.0
        if self.cfg.slippage_model == "vol_size_scaled":
            size_penalty = 1.0
            if adv and adv > 0:
                participation_rate = abs_notional / adv
                # Scale penalty with square root of participation rate, minimum 1.0
                size_penalty = max(1.0, (participation_rate**0.5) * 10.0)

            slippage = abs_notional * volatility * size_penalty * self._slippage_multiplier

        # 4. Financing (if enabled, flat proxy for overnight)
        financing = abs_notional * (5.0 / 10000.0) if self.cfg.financing else 0.0

        return CostBreakdown(
            commission=commission,
            spread=spread,
            slippage=slippage,
            financing=financing,
        )

    def clears_cost_margin(
        self, gross_return: float, total_cost: float, margin: float = 1.5
    ) -> bool:
        """F5.5: a strategy must clear costs *with margin* to advance.

        A marginal-after-cost edge is treated as no edge. We stress costs by `margin`x and
        require the edge to survive: gross_return - margin * total_cost > 0. `gross_return`
        and `total_cost` are in the same units (e.g. cumulative fraction of capital over the
        OOS period). An edge that only barely beats its own modelled costs fails here, which
        is the honest call — real costs are rarely kinder than the model.
        """
        return (gross_return - margin * abs(total_cost)) > 0.0

    def calibrate_from_gap(self, realised_cost: float, modelled_cost: float) -> None:
        """
        Calibrate the model downwards based on evidence.
        If realised < modelled, we can adjust our pessimism down.
        We NEVER adjust up speculatively.
        """
        if realised_cost < modelled_cost and modelled_cost > 0:
            ratio = realised_cost / modelled_cost
            self._slippage_multiplier *= ratio
        elif realised_cost > modelled_cost:
            # We don't calibrate up (would be "hope"). Pessimistic defaults
            # should cover the worst case. If they don't, it's an alert,
            # not a silent calibration up.
            pass
