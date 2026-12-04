"""Typed error hierarchy.

Every rejection raised by the engine derives from :class:`BondEngineError`, so
callers can separate "your input is unacceptable" from a programming fault.
The engine never signals a problem by returning NaN or infinity silently.
"""


class BondEngineError(ValueError):
    """Base class for every deliberate rejection made by the engine."""


class TermSheetError(BondEngineError):
    """The term sheet is incomplete, contradictory or out of range."""


class SettlementError(BondEngineError):
    """The settlement date lies outside the bond's life."""


class MarketDataError(BondEngineError):
    """Market data is missing, malformed or implies arbitrage."""


class StaleMarketDataError(MarketDataError):
    """Market data is older than the configured tolerance."""


class QuoteError(BondEngineError):
    """A price, yield or spread quote is outside its mathematical domain."""


class SolverError(BondEngineError):
    """No root exists in the solver's domain."""


class DemandModelError(BondEngineError):
    """Demand-model parameters or the pricing range are invalid."""
