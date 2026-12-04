"""Investor demand as a function of price or yield, and its price elasticity.

Price elasticity of demand is ``E = (dQ/dP) * (P/Q) = d ln Q / d ln P``. P is the
dirty price, the cash an investor pays.

How elasticity connects to duration. Investors in fixed income respond to
yield, so spread models specify the semi-elasticity ``d ln Q / dy``. A bond's
price moves with yield by ``d ln P / dy = -D*`` (modified duration). Dividing:

    E = (d ln Q / dy) / (d ln P / dy) = -(d ln Q / dy) / D*

For the same yield appetite, long bonds have *less* price-elastic demand: a 1%
price cut buys the investor fewer basis points when duration is high.

Assumptions: one representative investor base, demand falls as price rises
(all sensitivities are positive), and parameters are inputs estimated elsewhere
(order books, auction bids). Nothing here is calibrated or defaulted.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import Decimal
from typing import Protocol

from src.errors import DemandModelError
from src.numeric import ONE, exact, to_decimal


class DemandModel(Protocol):
    """What the elasticity analytics need from a demand curve."""

    def quantity(self, price: Decimal, ytm: Decimal) -> Decimal:
        """Face amount demanded when the bond costs ``price`` and yields ``ytm``."""
        ...

    def price_elasticity(self, price: Decimal, ytm: Decimal, modified_duration: Decimal) -> Decimal:
        """Analytic ``d ln Q / d ln P`` (negative)."""
        ...


def _require(model: object, limits: dict[str, tuple[int, int]]) -> None:
    """Convert every field to Decimal and enforce open-closed ranges."""
    for f in fields(model):  # type: ignore[arg-type]
        value = to_decimal(getattr(model, f.name), f.name, DemandModelError)
        low, high = limits[f.name]
        if not low < value <= high:
            raise DemandModelError(f"{f.name}: must be in ({low}, {high}], got {value}")
        object.__setattr__(model, f.name, value)


@dataclass(frozen=True, slots=True)
class ConstantElasticityDemand:
    """``Q = A * P^(-e)``, so ``E = -e`` at every price."""

    scale: Decimal  # A
    elasticity: Decimal  # e > 0

    def __post_init__(self) -> None:
        _require(self, {"scale": (0, 10**60), "elasticity": (0, 1000)})

    @exact
    def quantity(self, price: Decimal, ytm: Decimal) -> Decimal:
        return self.scale * (-self.elasticity * price.ln()).exp()

    @exact
    def price_elasticity(self, price: Decimal, ytm: Decimal, modified_duration: Decimal) -> Decimal:
        return -self.elasticity


@dataclass(frozen=True, slots=True)
class LogLinearSpreadDemand:
    """``ln Q = ln Q0 + b * (y - y_benchmark)``: each 1bp of spread adds b/10000 to ln Q."""

    base_quantity: Decimal  # demand at zero spread
    sensitivity: Decimal  # b > 0, per unit of yield
    benchmark_yield: Decimal

    def __post_init__(self) -> None:
        _require(self, {"base_quantity": (0, 10**30), "sensitivity": (0, 10**5), "benchmark_yield": (-1, 1)})

    @exact
    def quantity(self, price: Decimal, ytm: Decimal) -> Decimal:
        return self.base_quantity * (self.sensitivity * (ytm - self.benchmark_yield)).exp()

    @exact
    def price_elasticity(self, price: Decimal, ytm: Decimal, modified_duration: Decimal) -> Decimal:
        return -self.sensitivity / modified_duration


@dataclass(frozen=True, slots=True)
class LogitSpreadDemand:
    """``Q = M * q`` with ``q = 1 / (1 + exp(-(a + b * (y - y_benchmark))))``.

    q is the share of investable money M won by the issue. Demand saturates, so
    ``d ln Q / dy = b * (1 - q)`` and elasticity fades as the book fills.
    """

    market_size: Decimal  # M
    intercept: Decimal  # a: log-odds of investing at zero spread
    sensitivity: Decimal  # b > 0
    benchmark_yield: Decimal

    def __post_init__(self) -> None:
        _require(self, {
            "market_size": (0, 10**30), "intercept": (-1000, 1000),
            "sensitivity": (0, 10**5), "benchmark_yield": (-1, 1),
        })

    def share(self, ytm: Decimal) -> Decimal:
        utility = self.intercept + self.sensitivity * (ytm - self.benchmark_yield)
        return ONE / (ONE + (-utility).exp())

    @exact
    def quantity(self, price: Decimal, ytm: Decimal) -> Decimal:
        return self.market_size * self.share(ytm)

    @exact
    def price_elasticity(self, price: Decimal, ytm: Decimal, modified_duration: Decimal) -> Decimal:
        return -self.sensitivity * (ONE - self.share(ytm)) / modified_duration


@exact
def arc_elasticity(p1: Decimal, q1: Decimal, p2: Decimal, q2: Decimal) -> Decimal:
    """Midpoint (Allen) elasticity between two observed points; symmetric in their order."""
    if p1 == p2 or min(p1, p2, q1, q2) <= 0:
        raise DemandModelError("arc elasticity needs two distinct positive prices and positive quantities")
    return ((q2 - q1) / (q1 + q2)) / ((p2 - p1) / (p1 + p2))
