"""How one session fills an exit; the study and the shadow book share it (technical prereg 4)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Bar:
    """One stock's session; its prices and the stop share one basis, raw or adjusted."""

    open: float
    high: float
    low: float
    traded: bool
    limit_up_open: bool
    limit_down_close: bool

    @property
    def buyable(self) -> bool:
        return self.traded and not self.limit_up_open

    @property
    def sellable(self) -> bool:
        """False on a halt and on a session locked at limit down."""
        return self.traded and not (self.limit_down_close and self.high == self.low)


@dataclass(frozen=True)
class Fill:
    """at_open tells whether the proceeds are there for the same open's entries."""

    price: float
    at_open: bool
    stopped: bool


def exit_fill(bar: Bar, stop: float | None, leaving: bool) -> Fill | None:
    """The session's exit: a due sale or a gapped stop at the open, else the stop when touched.

    None keeps the position; what a missed exit means for the next session is the book's rule.
    """
    if not bar.sellable:
        return None
    if leaving:
        return Fill(bar.open, at_open=True, stopped=False)
    if stop is None:
        return None
    if bar.open <= stop:
        return Fill(bar.open, at_open=True, stopped=True)
    if bar.low <= stop:
        return Fill(stop, at_open=False, stopped=True)
    return None


def rebase(price: float, factor_then: float, factor_now: float) -> float:
    """A raw price set under one adj_factor, in the raw prices of a later day."""
    return price * factor_then / factor_now


def missed_stop(bar: Bar, stop: float | None) -> bool:
    """A locked session that touched the stop; a halt shows no price to judge."""
    return bar.traded and not bar.sellable and stop is not None and bar.low <= stop
