"""Schedule generation: rolls, stubs, amortisation and term-sheet validation."""

from decimal import Decimal

import pytest
from hypothesis import given

from src.conventions.calendars import BusinessDayConvention as BDC
from src.conventions.daycount import DayCount
from src.errors import TermSheetError
from src.instruments.schedule import build_schedule
from src.instruments.termsheet import (
    Amortization,
    AmortizationKind,
    CouponBasis,
    ExerciseRight,
    FloatingTerms,
    StubRule,
)
from tests.factories import bond, d, term_sheets


def ends(ts):
    return [p.end.isoformat() for p in build_schedule(ts).periods]


@given(term_sheets())
def test_schedule_invariants(ts):
    schedule = build_schedule(ts)
    periods = schedule.periods
    assert periods[0].start == ts.issue_date and periods[-1].end == ts.maturity_date
    assert all(p.start < p.end for p in periods)
    assert all(a.end == b.start for a, b in zip(periods, periods[1:]))
    assert all(a.payment_date <= b.payment_date for a, b in zip(periods, periods[1:]))
    assert all(p.regular for p in periods[1:-1])
    assert sum(schedule.principal) == ts.face
    assert all(x >= 0 for x in schedule.principal)
    if ts.business_day is not BDC.UNADJUSTED:
        assert all(ts.calendar.is_business_day(p.payment_date) for p in periods)


def test_backward_generation_has_no_month_end_drift():
    ts = bond(issue_date=d("2023-08-31"), maturity_date=d("2025-08-31"), frequency=4)
    assert ends(ts) == [
        "2023-11-30", "2024-02-29", "2024-05-31", "2024-08-31",
        "2024-11-30", "2025-02-28", "2025-05-31", "2025-08-31",
    ]


def test_end_of_month_rule():
    terms = dict(issue_date=d("2024-04-30"), maturity_date=d("2026-04-30"))
    assert ends(bond(**terms))[0] == "2024-10-30"
    assert ends(bond(**terms, end_of_month=True))[0] == "2024-10-31"


STUB_TERMS = dict(issue_date=d("2024-01-10"), maturity_date=d("2025-09-15"))


@pytest.mark.parametrize("stub,expected", [
    (None, ["2024-03-15", "2024-09-15", "2025-03-15", "2025-09-15"]),
    (StubRule.SHORT_FIRST, ["2024-03-15", "2024-09-15", "2025-03-15", "2025-09-15"]),
    (StubRule.LONG_FIRST, ["2024-09-15", "2025-03-15", "2025-09-15"]),
    (StubRule.SHORT_LAST, ["2024-07-10", "2025-01-10", "2025-07-10", "2025-09-15"]),
    (StubRule.LONG_LAST, ["2024-07-10", "2025-01-10", "2025-09-15"]),
])
def test_stub_rules(stub, expected):
    assert ends(bond(**STUB_TERMS, stub=stub)) == expected


def test_explicit_first_and_last_coupon_dates():
    ts = bond(**STUB_TERMS, first_coupon_date=d("2024-07-01"), last_coupon_date=d("2025-07-01"))
    assert ends(ts) == ["2024-07-01", "2025-01-01", "2025-07-01", "2025-09-15"]
    implied_back_stub = bond(**STUB_TERMS, first_coupon_date=d("2024-07-01"))
    assert ends(implied_back_stub) == ends(ts)
    clashing = dict(first_coupon_date=d("2024-07-01"), last_coupon_date=d("2025-07-02"))
    with pytest.raises(TermSheetError, match="whole number"):
        build_schedule(bond(**STUB_TERMS, **clashing))


def test_stub_coupon_fraction_uses_notional_periods():
    ts = bond(
        issue_date=d("2002-08-15"), maturity_date=d("2004-01-15"), first_coupon_date=d("2003-07-15")
    )
    first, second = build_schedule(ts).periods
    assert abs(first.fraction - Decimal("0.915760869565")) < Decimal("1e-12")  # ISDA paper example
    assert second.fraction == Decimal("0.5")


def test_unadjusted_accrual_versus_adjusted_accrual():
    terms = dict(
        issue_date=d("2025-01-31"), maturity_date=d("2026-01-31"), day_count=DayCount.ACT_360,
        business_day=BDC.FOLLOWING,
    )
    plain = build_schedule(bond(**terms)).periods
    moved = build_schedule(bond(**terms, adjust_accrual=True)).periods
    assert plain[-1].payment_date == moved[-1].payment_date == d("2026-02-02")
    assert plain[-1].accrual_end == d("2026-01-31") and moved[-1].accrual_end == d("2026-02-02")
    assert moved[-1].fraction > plain[-1].fraction


def test_coupon_basis():
    act = dict(day_count=DayCount.ACT_365F)
    varying = {p.fraction for p in build_schedule(bond(**act)).periods}
    level = {
        p.fraction for p in build_schedule(bond(**act, coupon_basis=CouponBasis.PERIODIC)).periods
    }
    assert len(varying) > 1 and level == {Decimal("0.5")}


def test_linear_and_annuity_amortization():
    linear = build_schedule(
        bond(frequency=1, maturity_date=d("2031-03-15"), amortization=Amortization(AmortizationKind.LINEAR))
    )
    assert len(set(linear.principal[:-1])) == 1 and sum(linear.principal) == 1000
    ts = bond(amortization=Amortization(AmortizationKind.ANNUITY))
    schedule = build_schedule(ts)
    outstanding, totals = ts.face, []
    for period, principal in zip(schedule.periods, schedule.principal):
        totals.append(outstanding * ts.coupon_rate * period.fraction + principal)
        outstanding -= principal
    assert outstanding == 0 and max(totals) - min(totals) < Decimal("1e-8")


def test_custom_sinking_fund():
    def sinking(*rows):
        return bond(amortization=Amortization(
            AmortizationKind.CUSTOM, tuple((d(when), Decimal(amount)) for when, amount in rows)
        ))

    assert build_schedule(sinking(("2026-03-15", 300), ("2030-03-15", 200))).principal[-1] == 500
    for rows, message in [
        ([("2026-03-16", 300)], "not a coupon date"),
        ([("2026-03-15", 1001)], "exceed"),
        ([("2026-03-15", -1)], "positive"),
        ([("2026-03-15", 300), ("2034-03-15", 200)], "disagree"),
    ]:
        with pytest.raises(TermSheetError, match=message):
            build_schedule(sinking(*rows))


@pytest.mark.parametrize("overrides,message", [
    (dict(maturity_date=d("2024-03-15")), "after issue_date"),
    (dict(maturity_date=None), "required"),
    (dict(face=0), "face"), (dict(face="-5"), "face"), (dict(face="1e16"), "face"),
    (dict(face=float("nan")), "finite"), (dict(face="abc"), "number"), (dict(face=True), "number"),
    (dict(coupon_rate=6), "fraction"), (dict(coupon_rate="-0.01"), "fraction"),
    (dict(coupon_rate=float("inf")), "finite"),
    (dict(frequency=3), "frequency"), (dict(frequency=0), "zero-coupon"),
    (dict(currency="inr"), "ISO"), (dict(bond_id=" "), "bond_id"),
    (dict(yield_frequency=7), "yield_frequency"),
    (dict(ex_coupon_days=-1), "ex_coupon_days"), (dict(ex_coupon_days=1.5), "ex_coupon_days"),
    (dict(stub=StubRule.LONG_FIRST, first_coupon_date=d("2024-09-15")), "not both"),
    (dict(first_coupon_date=d("2040-01-01")), "strictly inside"),
    (dict(calls=(ExerciseRight(d("2035-01-01")),)), "call dates"),
    (dict(puts=(ExerciseRight(d("2030-01-01")), ExerciseRight(d("2029-01-01")))), "put dates"),
    (dict(floating=FloatingTerms()), "floating"),
    (dict(frequency=0, coupon_rate=0, amortization=Amortization(AmortizationKind.LINEAR)), "amortization"),
    (dict(adjust_accrual=True, coupon_basis=CouponBasis.PERIODIC), "adjust_accrual"),
])
def test_invalid_term_sheets_rejected(overrides, message):
    with pytest.raises(TermSheetError, match=message):
        bond(**overrides)


def test_invalid_components_rejected():
    with pytest.raises(TermSheetError):
        ExerciseRight(d("2030-01-01"), Decimal(0))
    with pytest.raises(TermSheetError):
        FloatingTerms(spread=Decimal(150))
    with pytest.raises(TermSheetError):
        Amortization(AmortizationKind.CUSTOM)


def test_float_input_is_read_as_its_decimal_literal():
    assert bond(coupon_rate=0.07).coupon_rate == Decimal("0.07")
