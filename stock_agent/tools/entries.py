"""Deterministic one-opening paper entry rules, shared by research and replay."""
from __future__ import annotations

from dataclasses import dataclass
import math

MIN_RR = 1.5
MAX_GAP = 0.02


def local_leg_bps(ticker: str) -> int:
    return 17 if ticker.endswith((".NS", ".BO")) else 5


@dataclass(frozen=True)
class EntryPlan:
    reference: float
    stop: float
    target: float
    leg_bps: float
    side: str = "LONG"

    def __post_init__(self):
        if self.side not in ("LONG", "SHORT") or not 0 <= self.leg_bps < 10000:
            raise ValueError("Invalid side or cost.")
        if not all(math.isfinite(x) and x > 0 for x in (self.reference,self.stop,self.target)):
            raise ValueError("Positive, finite levels required.")
        if not (self.stop < self.reference < self.target if self.side=="LONG"
                else self.target < self.reference < self.stop):
            raise ValueError("Invalid reference and barriers.")

    def net_return(self, fill, exit_price):
        fee = self.leg_bps / 10000
        if self.side == "LONG":
            return exit_price*(1-fee)/(fill*(1+fee)) - 1
        return 1 - fee - exit_price*(1+fee)/fill

    def bounds(self):
        f = self.leg_bps / 10000
        low = self.reference*(1-MAX_GAP)
        high = self.reference*(1+MAX_GAP)
        cutoff = (self.target + MIN_RR*self.stop)/(1+MIN_RR)
        if self.side == "LONG":
            return max(low, self.stop), min(high, cutoff*(1-f)/(1+f))
        return max(low, cutoff*(1+f)/(1-f)), min(high, self.stop)

    def check(self, opening, *, session=1):
        """Return the decision code and post-cost ratio at the next opening auction."""
        if session != 1:
            return "EXPIRED", None
        if not math.isfinite(opening) or opening <= 0:
            raise ValueError("Invalid opening price.")
        if not min(self.stop,self.target) < opening < max(self.stop,self.target):
            return "BARRIER", None
        ratio = self.net_return(opening, self.target) / -self.net_return(opening, self.stop)
        if abs(opening/self.reference-1) > MAX_GAP + 1e-12:
            return "GAP", ratio
        if ratio < MIN_RR - 1e-12:
            return "LOW_RR", ratio
        return "FILLED", ratio

    def describe(self):
        low, high = self.bounds()
        if low >= high:
            raise ValueError("No opening range meets post-cost reward/risk.")
        return {"min_open":low, "max_open":high, "expiry":"NEXT_OPEN_ONLY",
                "leg_bps":self.leg_bps, "max_gap":MAX_GAP, "min_net_rr":MIN_RR,
                "barriers_excluded":True}
