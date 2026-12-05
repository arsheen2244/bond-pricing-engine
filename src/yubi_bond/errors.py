"""Typed errors. Every rejected input raises a subclass of :class:`BondError`."""

from __future__ import annotations


class BondError(ValueError):
    """Base class for all engine errors. ``code`` is stable and machine-readable."""

    code = "BOND_ERROR"


class InvalidTermSheet(BondError):
    code = "INVALID_TERM_SHEET"


class UnknownDayCount(BondError):
    code = "UNKNOWN_DAY_COUNT"


class UnknownCalendar(BondError):
    code = "UNKNOWN_CALENDAR"


class InvalidDate(BondError):
    code = "INVALID_DATE"


class SettlementError(BondError):
    code = "INVALID_SETTLEMENT"


class InvalidPrice(BondError):
    code = "INVALID_PRICE"


class InvalidYield(BondError):
    code = "INVALID_YIELD"


class YieldUndefined(BondError):
    """Price does not depend on yield (all remaining cash flows at t = 0)."""

    code = "YIELD_UNDEFINED"


class NoConvergence(BondError):
    code = "NO_CONVERGENCE"


class InvalidCurve(BondError):
    code = "INVALID_CURVE"


class InvalidDemandData(BondError):
    code = "INVALID_DEMAND_DATA"


class InvalidRequest(BondError):
    code = "INVALID_REQUEST"
