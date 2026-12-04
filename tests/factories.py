"""Term-sheet builders and hypothesis strategies shared by the suite."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import strategies as st

from src.conventions.calendars import BusinessDayConvention, HolidayCalendar
from src.conventions.daycount import DayCount
from src.instruments.termsheet import (
    Amortization,
    AmortizationKind,
    CouponBasis,
    StubRule,
    TermSheet,
)


def d(text: str) -> date:
    return date.fromisoformat(text)


def bond(**overrides) -> TermSheet:
    """A plain 10-year 6% semi-annual bond unless overridden."""
    terms = dict(
        bond_id="TEST", issue_date=d("2024-03-15"), maturity_date=d("2034-03-15"),
        face=Decimal(1000), coupon_rate=Decimal("0.06"), frequency=2,
    )
    terms.update(overrides)
    return TermSheet(**terms)


HOLIDAYS = HolidayCalendar("TEST", frozenset({d("2025-08-15"), d("2026-01-26"), d("2030-10-02")}))
rates = st.decimals(Decimal(0), Decimal("0.15"), places=5)
yields = st.decimals(Decimal("-0.02"), Decimal("0.30"), places=6)


@st.composite
def term_sheets(
    draw, *, amortizing: bool = True, stubs: bool = True, zeros: bool = True, min_days: int = 1
) -> TermSheet:
    """Random valid fixed-rate, zero-coupon and amortising bonds, all conventions."""
    issue = draw(st.dates(date(1990, 1, 1), date(2035, 12, 31)))
    maturity = issue + timedelta(days=draw(st.integers(min_days, 365 * 40)))
    frequency = draw(st.sampled_from([0, 1, 2, 4, 12] if zeros else [1, 2, 4, 12]))
    terms = dict(
        bond_id="RANDOM", issue_date=issue, maturity_date=maturity,
        face=draw(st.sampled_from([Decimal(100), Decimal(1000), Decimal("1234567.89")])),
        frequency=frequency,
        coupon_rate=draw(rates) if frequency else Decimal(0),
        day_count=draw(st.sampled_from(list(DayCount))),
        end_of_month=draw(st.booleans()),
        business_day=draw(st.sampled_from(list(BusinessDayConvention))),
        calendar=HOLIDAYS,
        coupon_basis=draw(st.sampled_from([None, CouponBasis.PERIODIC, CouponBasis.DAY_COUNT])),
        yield_frequency=draw(st.sampled_from([None, 1, 2])),
    )
    terms["adjust_accrual"] = terms["coupon_basis"] is not CouponBasis.PERIODIC and draw(st.booleans())
    terms["ex_coupon_days"] = draw(st.sampled_from([0, 0, 7]))
    if stubs and frequency:
        terms["stub"] = draw(st.sampled_from([None, *StubRule]))
    if amortizing and frequency and draw(st.integers(0, 3)) == 0:
        terms["amortization"] = Amortization(AmortizationKind.LINEAR)
    return TermSheet(**terms)


@st.composite
def settled_bonds(draw, **kwargs) -> tuple[TermSheet, date]:
    """A term sheet with a settlement date inside its life.

    The last week is left out: a preceding-adjusted maturity payment or a
    30/360 tie can legitimately leave nothing to discount there. Those cases
    have dedicated tests.
    """
    ts = draw(term_sheets(min_days=8, **kwargs))
    life = (ts.maturity_date - ts.issue_date).days
    return ts, ts.issue_date + timedelta(days=draw(st.integers(0, life - 8)))
