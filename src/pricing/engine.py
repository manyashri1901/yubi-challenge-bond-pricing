"""Exact (Decimal) pricer: the reference every other path is checked against.

Prices are per 100 of principal outstanding at settlement. With x = ln(1 + y/m)
and the moments M_k from :mod:`src.pricing.solver`:

    dirty price         P    = M_0
    Macaulay duration   D    = M_1 / (m P)                          (years)
    modified duration   D*   = D / (1 + y/m)           = -P'(y) / P
    convexity           C    = (M_1 + M_2) / (m^2 (1 + y/m)^2 P)  = P''(y) / P
    DV01                     = D* P / 10000
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal

from src.errors import QuoteError, SolverError
from src.instruments.termsheet import TermSheet
from src.market.curve import DiscountCurve
from src.market.snapshot import MarketSnapshot
from src.numeric import BASIS_POINT, HUNDRED, MAX_PRICE, MIN_PRICE, ONE, exact, publish, to_decimal
from src.pricing.flows import FlowSet, remaining_flows
from src.pricing.solver import X_MAX, X_MIN, moments, solve_rate


@dataclass(frozen=True, slots=True)
class PricingResult:
    """Valuation of one bond. ``clean + accrued == dirty`` holds exactly.

    Yield measures are None only when a curve price has no yield (for example a
    30/360 bond settling on the 30th and maturing on the 31st). Spread fields
    are None when no curve was used.
    """

    bond_id: str
    currency: str
    settlement: date
    clean_price: Decimal
    accrued_interest: Decimal
    dirty_price: Decimal
    outstanding: Decimal
    market_value: Decimal
    ytm: Decimal | None
    macaulay_duration: Decimal | None
    modified_duration: Decimal | None
    convexity: Decimal | None
    dv01: Decimal | None
    z_spread: Decimal | None = None
    spread_duration: Decimal | None = None
    curve_dv01: Decimal | None = None  # full revaluation, +/-1bp parallel zero shift
    warnings: tuple[str, ...] = ()


def rate_from_yield(y: Decimal, compounding: int) -> Decimal:
    """x = ln(1 + y/m), rejecting yields at or below -m."""
    growth = ONE + y / compounding
    if growth <= 0:
        raise QuoteError(f"yield {y} is not above -{compounding} (-100% per compounding period)")
    x = growth.ln()
    if not X_MIN <= x <= X_MAX:
        raise QuoteError(f"yield {y} is outside the supported range")
    return x


def check_price_range(dirty: Decimal) -> Decimal:
    """Reject dirty prices outside the supported window."""
    if not MIN_PRICE <= dirty <= MAX_PRICE:
        raise QuoteError(f"dirty price {dirty:.6g} is outside [{MIN_PRICE}, {MAX_PRICE}] per 100")
    return dirty


def _result(
    ts: TermSheet, flows: FlowSet, dirty: Decimal, x: Decimal | None, y: Decimal | None = None
) -> PricingResult:
    """Assemble published values; risk numbers come from the moments at ``x``."""
    dirty, accrued = publish(check_price_range(dirty)), publish(flows.accrued)
    risk: dict[str, Decimal | None] = dict.fromkeys(
        ("ytm", "macaulay_duration", "modified_duration", "convexity", "dv01")
    )
    if x is not None:
        m = flows.compounding
        growth = x.exp()
        m0, m1, m2 = moments(flows.tau, flows.amounts, x)
        macaulay = m1 / (m * m0)
        modified = macaulay / growth
        risk = {
            "ytm": publish(m * (growth - ONE) if y is None else y),
            "macaulay_duration": publish(macaulay),
            "modified_duration": publish(modified),
            "convexity": publish((m1 + m2) / (m * m * growth * growth * m0)),
            "dv01": publish(modified * m0 * BASIS_POINT),
        }
    warnings = []
    if not ts.calendar.is_business_day(flows.settlement):
        warnings.append(f"settlement {flows.settlement} is not a business day on {ts.calendar.name}")
    return PricingResult(
        bond_id=ts.bond_id, currency=ts.currency, settlement=flows.settlement,
        clean_price=dirty - accrued, accrued_interest=accrued, dirty_price=dirty,
        outstanding=flows.outstanding, market_value=publish(dirty * flows.outstanding / HUNDRED),
        warnings=tuple(warnings), **risk,
    )


@exact
def price_from_yield(
    ts: TermSheet, settlement: date, ytm: object, *, projection: DiscountCurve | None = None
) -> PricingResult:
    """Street-convention price at a quoted yield."""
    y = to_decimal(ytm, "yield", QuoteError)
    flows = remaining_flows(ts, settlement, projection=projection)
    x = rate_from_yield(y, flows.compounding)
    return _result(ts, flows, moments(flows.tau, flows.amounts, x)[0], x, y)


def dirty_from_clean(clean_price: object, flows: FlowSet) -> Decimal:
    clean = to_decimal(clean_price, "clean price", QuoteError)
    dirty = clean + publish(flows.accrued)
    if clean <= 0:
        raise QuoteError(f"clean price must be positive, got {clean}")
    return check_price_range(dirty)


@exact
def yield_from_price(
    ts: TermSheet, settlement: date, clean_price: object, *, projection: DiscountCurve | None = None
) -> PricingResult:
    """Yield to maturity and risk from a quoted clean price."""
    flows = remaining_flows(ts, settlement, projection=projection)
    dirty = dirty_from_clean(clean_price, flows)
    return _result(ts, flows, dirty, solve_rate(flows.tau, flows.amounts, dirty))


def _discounted(flows: FlowSet, curve: DiscountCurve) -> tuple[list[Decimal], list[Decimal]]:
    """Years to payment and flows discounted from payment date to settlement."""
    base = curve.neg_log_df(flows.settlement)
    years = [Decimal((d - flows.settlement).days) / 365 for d in flows.pay_dates]
    values = [c * (base - curve.neg_log_df(d)).exp() for c, d in zip(flows.amounts, flows.pay_dates)]
    return years, values


def _with_curve_measures(
    result: PricingResult, ts: TermSheet, flows: FlowSet, market: MarketSnapshot, spread: Decimal
) -> PricingResult:
    """Add spread duration (analytic) and curve DV01 (full revaluation).

    Curve DV01 re-projects floating coupons on the bumped curve, which is why a
    floater shows a small value here and a large spread duration.
    """
    years, values = _discounted(flows, market.curve)
    m0, m1, _ = moments(years, values, spread)

    def value(shift: Decimal) -> Decimal:
        curve = market.curve.shifted(shift)
        bumped = remaining_flows(ts, flows.settlement, projection=curve)
        return moments(*_discounted(bumped, curve), spread)[0]

    warnings = result.warnings
    if market.curve.extrapolates(flows.pay_dates[-1]):
        warnings += (f"cash flows after the last curve pillar ({market.curve.times[-1]:.2f}y) are extrapolated",)
    return replace(
        result, z_spread=publish(spread), spread_duration=publish(m1 / m0),
        curve_dv01=publish((value(-BASIS_POINT) - value(BASIS_POINT)) / 2), warnings=warnings,
    )


@exact
def price_from_curve(
    ts: TermSheet, settlement: date, market: MarketSnapshot, *, spread: object | None = None
) -> PricingResult:
    """Discount on the curve plus a continuously compounded spread.

    ``P = sum CF_i * DF(t_i) / DF(t_settle) * exp(-s * tau_i)``; ``spread``
    defaults to the snapshot's credit spread. The implied YTM is reported too.
    """
    market.require_usable(settlement)
    market.require_currency(ts.currency)
    s = market.credit_spread if spread is None else to_decimal(spread, "spread", QuoteError)
    if abs(s) >= 1:
        raise QuoteError(f"spread: expected a fraction (0.01 = 100bp), got {s}")
    flows = remaining_flows(ts, settlement, projection=market.curve)
    dirty = publish(moments(*_discounted(flows, market.curve), s)[0])
    x: Decimal | None
    note: tuple[str, ...] = ()
    try:
        x = solve_rate(flows.tau, flows.amounts, dirty)
    except SolverError as exc:
        x, note = None, (f"no yield to maturity: {exc}",)
    result = _result(ts, flows, dirty, x)
    result = replace(result, warnings=result.warnings + note)
    return _with_curve_measures(result, ts, flows, market, s)


@exact
def z_spread_from_price(
    ts: TermSheet, settlement: date, clean_price: object, market: MarketSnapshot
) -> PricingResult:
    """Constant spread over the zero curve that reproduces a quoted clean price."""
    market.require_usable(settlement)
    market.require_currency(ts.currency)
    flows = remaining_flows(ts, settlement, projection=market.curve)
    dirty = dirty_from_clean(clean_price, flows)
    spread = solve_rate(*_discounted(flows, market.curve), dirty)
    result = _result(ts, flows, dirty, solve_rate(flows.tau, flows.amounts, dirty))
    return _with_curve_measures(result, ts, flows, market, spread)
