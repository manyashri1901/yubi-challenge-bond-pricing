"""Elasticity of a specific bond, and the issuer's pricing decision.

The bond supplies the map between price and yield; the demand model supplies
quantity. Both are evaluated along the bond's own price-yield curve.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from src.errors import DemandModelError
from src.demand.models import DemandModel, arc_elasticity
from src.instruments.termsheet import TermSheet
from src.market.curve import DiscountCurve
from src.numeric import HUNDRED, ONE, ZERO, exact, publish, to_decimal
from src.pricing.flows import FlowSet, remaining_flows
from src.pricing.solver import moments, solve_rate

SCAN_INTERVALS = 64  # resolution for separating multiple local optima
BISECTIONS = 80  # halves the bracket to ~1e-24 of its width


@dataclass(frozen=True, slots=True)
class DemandPoint:
    """One point on the demand curve. Prices are dirty, per 100."""

    price: Decimal
    ytm: Decimal
    modified_duration: Decimal
    quantity: Decimal
    elasticity: Decimal


@dataclass(frozen=True, slots=True)
class ElasticityReport:
    point: DemandPoint
    numeric_elasticity: Decimal  # central difference through full repricing
    arc_elasticity: Decimal  # over the requested price move
    moved: DemandPoint  # the other end of the arc
    yield_semi_elasticity: Decimal  # d ln Q / dy = -E * D*
    proceeds: Decimal  # P * Q / 100


@dataclass(frozen=True, slots=True)
class IssuePriceDecision:
    optimum: DemandPoint
    proceeds: Decimal  # P * Q / 100
    surplus: Decimal  # (P - C) * Q / 100, the maximised objective
    at_bound: str | None  # "low" / "high" when the optimum is a corner of the price range


def _point(model: DemandModel, flows: FlowSet, x: Decimal) -> DemandPoint:
    m0, m1, _ = moments(flows.tau, flows.amounts, x)
    growth = x.exp()
    ytm = flows.compounding * (growth - ONE)
    duration = m1 / (flows.compounding * growth * m0)
    return DemandPoint(
        m0, ytm, duration, model.quantity(m0, ytm), model.price_elasticity(m0, ytm, duration)
    )


def _published(p: DemandPoint) -> DemandPoint:
    return DemandPoint(*(publish(v) for v in (p.price, p.ytm, p.modified_duration, p.quantity, p.elasticity)))


def _positive_price(value: object, name: str) -> Decimal:
    price = to_decimal(value, name, DemandModelError)
    if price <= 0:
        raise DemandModelError(f"{name}: must be positive, got {price}")
    return price


@exact
def elasticity_report(
    ts: TermSheet,
    settlement: date,
    dirty_price: object,
    model: DemandModel,
    *,
    price_change: object,
    projection: DiscountCurve | None = None,
) -> ElasticityReport:
    """Point (analytic and numeric) and arc elasticity at a price.

    ``price_change`` is the relative move for the arc, e.g. -0.01 for a 1% cut.
    """
    price = _positive_price(dirty_price, "price")
    change = to_decimal(price_change, "price_change", DemandModelError)
    if change == 0 or change <= -1:
        raise DemandModelError("price_change: must be non-zero and above -100%")
    flows = remaining_flows(ts, settlement, projection=projection)

    def at(p: Decimal) -> DemandPoint:
        return _point(model, flows, solve_rate(flows.tau, flows.amounts, p))

    here, moved = at(price), at(price * (ONE + change))
    h = Decimal("1e-8")
    up, down = at(price * h.exp()), at(price * (-h).exp())
    numeric = (up.quantity.ln() - down.quantity.ln()) / (2 * h)
    return ElasticityReport(
        point=_published(here), numeric_elasticity=publish(numeric),
        arc_elasticity=publish(arc_elasticity(here.price, here.quantity, moved.price, moved.quantity)),
        moved=_published(moved), yield_semi_elasticity=publish(-here.elasticity * here.modified_duration),
        proceeds=publish(here.price * here.quantity / HUNDRED),
    )


@exact
def optimal_issue_price(
    ts: TermSheet,
    settlement: date,
    model: DemandModel,
    *,
    price_low: object,
    price_high: object,
    funding_cost: object = ZERO,
    projection: DiscountCurve | None = None,
) -> IssuePriceDecision:
    """Price in [low, high] maximising the issuer's surplus ``(P - C) * Q(P)``.

    C is the issuer's reservation value per 100: the present value of the
    promised cash flows at its alternative cost of funds. C = 0 maximises gross
    proceeds. The first-order condition in ln P is

        phi(P) = P / (P - C) + E(P) = 0

    which is E = -1 for C = 0, and the Lerner rule P* = C e / (e - 1) under
    constant elasticity e > 1. phi may change sign more than once, so the range
    is scanned and every + to - crossing is refined by bisection; corners are
    always candidates. Constant elasticity with C = 0 has no interior optimum
    and is correctly reported as a corner.
    """
    low, high = _positive_price(price_low, "price_low"), _positive_price(price_high, "price_high")
    cost = to_decimal(funding_cost, "funding_cost", DemandModelError)
    if not ZERO <= cost < low < high:
        raise DemandModelError("need 0 <= funding_cost < price_low < price_high")
    flows = remaining_flows(ts, settlement, projection=projection)
    # Work in x = ln(1 + y/m): each evaluation is then a price, not a root search.
    x_low = solve_rate(flows.tau, flows.amounts, low)  # low price = high yield
    x_high = solve_rate(flows.tau, flows.amounts, high)

    def phi(p: DemandPoint) -> Decimal:
        return p.price / (p.price - cost) + p.elasticity

    def surplus(p: DemandPoint) -> Decimal:
        return (p.price - cost) * p.quantity / HUNDRED

    xs = [x_low + (x_high - x_low) * i / SCAN_INTERVALS for i in range(SCAN_INTERVALS + 1)]
    points = [_point(model, flows, x) for x in xs]
    candidates: list[tuple[DemandPoint, str | None]] = [(points[0], "low"), (points[-1], "high")]
    for i in range(SCAN_INTERVALS):
        if phi(points[i]) > 0 >= phi(points[i + 1]):
            a, b = xs[i], xs[i + 1]
            for _ in range(BISECTIONS):
                mid = (a + b) / 2
                if phi(_point(model, flows, mid)) > 0:
                    a = mid
                else:
                    b = mid
            candidates.append((_point(model, flows, (a + b) / 2), None))
    best, bound = max(candidates, key=lambda c: surplus(c[0]))
    return IssuePriceDecision(
        _published(best), publish(best.price * best.quantity / HUNDRED), publish(surplus(best)), bound
    )


@exact
def market_clearing_price(
    ts: TermSheet,
    settlement: date,
    model: DemandModel,
    issue_size: object,
    *,
    price_low: object,
    price_high: object,
    projection: DiscountCurve | None = None,
) -> DemandPoint:
    """Highest price at which the whole ``issue_size`` is placed.

    Demand is strictly decreasing in price, so bisection is sufficient.
    """
    size = _positive_price(issue_size, "issue_size")
    low, high = _positive_price(price_low, "price_low"), _positive_price(price_high, "price_high")
    if low >= high:
        raise DemandModelError("need price_low < price_high")
    flows = remaining_flows(ts, settlement, projection=projection)
    a = solve_rate(flows.tau, flows.amounts, low)
    b = solve_rate(flows.tau, flows.amounts, high)
    if _point(model, flows, a).quantity < size:
        raise DemandModelError(f"demand is below {size} even at the lowest price {low}")
    if _point(model, flows, b).quantity >= size:
        return _published(_point(model, flows, b))
    for _ in range(BISECTIONS):
        mid = (a + b) / 2
        if _point(model, flows, mid).quantity >= size:
            a = mid
        else:
            b = mid
    return _published(_point(model, flows, a))
