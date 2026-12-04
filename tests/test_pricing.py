"""Core pricing guarantees on the exact (Decimal) path."""

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal, localcontext

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from src.conventions.calendars import BusinessDayConvention as BDC
from src.conventions.daycount import DayCount
from src.errors import BondEngineError, MarketDataError, QuoteError, SettlementError, SolverError, TermSheetError
from src.instruments.schedule import build_schedule
from src.instruments.termsheet import (
    Amortization,
    AmortizationKind,
    CallStyle,
    CouponBasis,
    ExerciseRight,
    FloatingTerms,
)
from src.market.curve import DiscountCurve, Interpolation
from src.market.snapshot import MarketSnapshot
from src.numeric import EXACT_CONTEXT, publish
from src.pricing.engine import price_from_curve, price_from_yield, yield_from_price, z_spread_from_price
from src.pricing.flows import remaining_flows
from src.pricing.workout import yield_to_worst
from tests.factories import bond, d, rates, settled_bonds, yields

LINEAR = Amortization(AmortizationKind.LINEAR)


def market(as_of, rate_list=("0.05", "0.06", "0.065"), spread="0", **kw):
    curve = DiscountCurve.from_zero_rates(
        as_of, [Decimal(1), Decimal(5), Decimal(20)], list(rate_list), **kw
    )
    return MarketSnapshot(curve, Decimal(spread))


# -- published reference values ------------------------------------------------


def test_published_spreadsheet_examples():
    """Worked examples from the Excel documentation of PRICE, YIELD, DURATION, MDURATION."""
    us = dict(frequency=2, day_count=DayCount.THIRTY_360_US)
    ts = bond(issue_date=d("2007-11-15"), maturity_date=d("2017-11-15"), coupon_rate="0.0575", **us)
    assert round(price_from_yield(ts, d("2008-02-15"), "0.065").clean_price, 8) == Decimal("94.63436162")
    ts = bond(issue_date=d("2007-11-15"), maturity_date=d("2016-11-15"), coupon_rate="0.0575", **us)
    assert round(yield_from_price(ts, d("2008-02-15"), "95.04287").ytm, 7) == Decimal("0.0650000")
    ts = bond(issue_date=d("2018-01-01"), maturity_date=d("2048-01-01"), coupon_rate="0.08")
    got = price_from_yield(ts, d("2018-07-01"), "0.09").macaulay_duration
    assert round(got, 7) == Decimal("10.9191453")
    ts = bond(issue_date=d("2008-01-01"), maturity_date=d("2016-01-01"), coupon_rate="0.08")
    got = price_from_yield(ts, d("2008-01-01"), "0.09").modified_duration
    assert round(got, 5) == Decimal("5.73567")


# -- identities ----------------------------------------------------------------


@given(
    rates, st.sampled_from([1, 2, 4, 12]), st.integers(1, 40), st.integers(0, 39),
    st.sampled_from(list(DayCount)), st.sampled_from([None, LINEAR]),
)
def test_coupon_equal_to_yield_prices_at_exactly_par(c, freq, years, age, convention, amortization):
    ts = bond(
        issue_date=d("2020-02-29"), maturity_date=d("2020-02-29") + timedelta(days=365 * years),
        coupon_rate=c, frequency=freq, day_count=convention, coupon_basis=CouponBasis.PERIODIC,
        amortization=amortization,
    )
    periods = [p for p in build_schedule(ts).periods if p.regular]
    assume(periods)
    on_coupon_date = periods[min(age, len(periods) - 1)].start
    result = price_from_yield(ts, on_coupon_date, c)
    assert result.clean_price == 100 and result.accrued_interest == 0


@given(settled_bonds(), yields)
def test_clean_plus_accrued_is_dirty_and_accrued_is_bounded(case, y):
    ts, settle = case
    result = price_from_yield(ts, settle, y)
    assert result.clean_price + result.accrued_interest == result.dirty_price
    schedule = build_schedule(ts)
    i = next(i for i, p in enumerate(schedule.periods) if settle < p.accrual_end)
    period = schedule.periods[i]
    assume(settle < period.ex_date)  # negative accrued is tested separately
    balance = ts.face - sum(schedule.principal[:i])
    with localcontext(EXACT_CONTEXT):
        coupon = publish(100 * balance * ts.coupon_rate * period.fraction / result.outstanding)
    assert 0 <= result.accrued_interest <= coupon
    if coupon and ts.resolved_coupon_basis is CouponBasis.DAY_COUNT and not ts.day_count.is_thirty_360:
        assert result.accrued_interest < coupon  # strict whenever each day earns interest


@given(settled_bonds(), yields, st.decimals(Decimal("0.0001"), Decimal("0.05"), places=4))
def test_price_strictly_decreases_in_yield_and_convexity_is_non_negative(case, y, bump):
    ts, settle = case
    low, high = price_from_yield(ts, settle, y), price_from_yield(ts, settle, y + bump)
    assert high.dirty_price < low.dirty_price
    assert low.convexity >= 0 and low.modified_duration > 0 and low.dv01 > 0


@given(settled_bonds(), yields)
def test_yield_price_round_trip(case, y):
    ts, settle = case
    priced = price_from_yield(ts, settle, y)
    assume(priced.clean_price > 0)
    solved = yield_from_price(ts, settle, priced.clean_price)
    assert abs(solved.ytm - y) < Decimal("1e-10")
    again = price_from_yield(ts, settle, solved.ytm)
    assert abs(again.clean_price - priced.clean_price) < Decimal("1e-10")


@given(settled_bonds(), st.decimals(Decimal("0.01"), Decimal(1000), places=2))
def test_solver_converges_or_rejects_for_any_price(case, clean):
    """No hang, no divergence, no garbage: a root that reprices, or a clear error."""
    ts, settle = case
    try:
        solved = yield_from_price(ts, settle, clean)
    except SolverError:
        return
    with localcontext(EXACT_CONTEXT):
        repriced = price_from_yield(ts, settle, solved.ytm).clean_price
        assert abs(repriced / clean - 1) < Decimal("1e-9")


@given(settled_bonds(), yields)
def test_analytic_risk_matches_finite_differences(case, y):
    ts, settle = case
    h = Decimal("1e-8")
    down, mid, up = (price_from_yield(ts, settle, y + k * h) for k in (-1, 0, 1))
    with localcontext(EXACT_CONTEXT):
        slope = (up.dirty_price - down.dirty_price) / (2 * h)
        assert abs(-slope / mid.dirty_price / mid.modified_duration - 1) < Decimal("1e-8")
        # A wider step for the second difference: published prices carry 20 decimals.
        h = Decimal("1e-5")
        down, up = (price_from_yield(ts, settle, y + k * h) for k in (-1, 1))
        curvature = (up.dirty_price - 2 * mid.dirty_price + down.dirty_price) / (h * h)
        assert abs(curvature / mid.dirty_price / mid.convexity - 1) < Decimal("1e-4")
        assert abs(mid.dv01 - mid.modified_duration * mid.dirty_price / 10000) < Decimal("1e-19")


@given(
    st.integers(1, 365 * 60), yields, st.sampled_from([1, 2, 4, 12]),
    st.sampled_from([DayCount.ACT_365F, DayCount.ACT_360, DayCount.THIRTY_E_360]),
)
def test_zero_coupon_matches_closed_form_exactly(days, y, m, convention):
    from src.conventions.daycount import year_fraction

    settle = d("2024-03-15")
    ts = bond(
        maturity_date=settle + timedelta(days=days), coupon_rate=0, frequency=0,
        yield_frequency=m, day_count=convention,
    )
    with localcontext(EXACT_CONTEXT):
        t = year_fraction(convention, settle, ts.maturity_date)
        closed_form = publish(100 / (1 + y / m) ** (m * t))
    result = price_from_yield(ts, settle, y)
    assert result.dirty_price == result.clean_price == closed_form
    if t:
        assert abs(result.macaulay_duration - t) < Decimal("1e-19")


@given(rates, st.integers(1, 100), st.sampled_from([1, 2, 4, 12]), yields)
def test_annuity_closed_form(c, years, f, y):
    """Independent check of the summation against the geometric-series formula."""
    assume(y != 0)
    ts = bond(maturity_date=d(f"{2024 + years}-03-15"), coupon_rate=c, frequency=f)
    with localcontext(EXACT_CONTEXT):
        v = (1 + y / f) ** (-years * f)
        expected = 100 * c / f * (1 - v) / (y / f) + 100 * v
        assert abs(price_from_yield(ts, ts.issue_date, y).dirty_price - expected) < Decimal("1e-19")


def test_zero_and_negative_yields():
    ts = bond()
    flat = price_from_yield(ts, ts.issue_date, 0)
    assert flat.dirty_price == 160  # undiscounted: 20 coupons of 3 plus 100
    assert price_from_yield(ts, ts.issue_date, "-0.01").dirty_price > 160
    assert yield_from_price(ts, ts.issue_date, 170).ytm < 0


def test_scale_invariance_in_face():
    small = price_from_yield(bond(face=1), d("2025-01-10"), "0.07")
    large = price_from_yield(bond(face="1e12"), d("2025-01-10"), "0.07")
    assert small.clean_price == large.clean_price
    assert abs(large.market_value - small.market_value * 10**12) < Decimal("1e-7")


# -- settlement edge cases -----------------------------------------------------


@pytest.mark.parametrize("settle,message", [
    ("2034-03-15", "on or after maturity"), ("2040-01-01", "on or after maturity"),
    ("2024-03-14", "before issue"),
])
def test_settlement_outside_life_rejected(settle, message):
    with pytest.raises(SettlementError, match=message):
        price_from_yield(bond(), d(settle), "0.05")


def test_one_day_and_hundred_year_maturities():
    ts = bond(maturity_date=d("2124-03-15"), frequency=12)
    assert yield_from_price(ts, ts.issue_date, 100).ytm == Decimal("0.06")
    assert price_from_yield(ts, d("2124-03-14"), "0.06").clean_price < 100


def test_settling_on_a_coupon_date_excludes_that_coupon():
    before = remaining_flows(bond(), d("2024-09-14"))
    on = remaining_flows(bond(), d("2024-09-15"))
    assert len(before.amounts) == 20 and len(on.amounts) == 19
    assert before.accrued > 0 and on.accrued == 0


def test_thirty_360_tie_has_a_price_but_no_yield():
    ts = bond(
        issue_date=d("2020-07-31"), maturity_date=d("2025-07-31"), day_count=DayCount.THIRTY_360_US
    )
    settle = d("2025-07-30")  # 30th and 31st are the same day in 30/360
    assert price_from_yield(ts, settle, "0.05").dirty_price == 103
    with pytest.raises(SolverError, match="undefined"):
        yield_from_price(ts, settle, 100)
    valued = price_from_curve(ts, settle, market(settle))
    assert valued.ytm is None and any("no yield" in w for w in valued.warnings)


def test_preceding_payment_before_maturity():
    ts = bond(issue_date=d("2020-05-31"), maturity_date=d("2025-05-31"), business_day=BDC.PRECEDING)
    with pytest.raises(SettlementError, match="already paid"):
        price_from_yield(ts, d("2025-05-30"), "0.05")  # paid on Friday the 30th


def test_last_two_payments_rolled_back_to_settlement():
    """Coupon on Saturday and maturity on Sunday are both paid on Friday the 18th."""
    ts = bond(issue_date=d("2023-03-23"), maturity_date=d("2025-04-20"), frequency=12,
              first_coupon_date=d("2025-04-19"), business_day=BDC.PRECEDING)
    with pytest.raises(SettlementError, match="already paid"):
        price_from_yield(ts, d("2025-04-18"), "0.05")
    assert price_from_yield(ts, d("2025-04-17"), "0.05").dirty_price > 100


def test_accrued_is_capped_at_the_coupon():
    """184 days of ACT/360 accrue 3.07 on a level coupon of 3.00; the holder is owed 3.00."""
    ts = bond(day_count=DayCount.ACT_360, coupon_basis=CouponBasis.PERIODIC)
    assert price_from_yield(ts, d("2024-09-14"), "0.06").accrued_interest == 3
    assert price_from_yield(ts, d("2024-06-13"), "0.06").accrued_interest == Decimal("1.5")


def test_yield_frequency_different_from_coupon_frequency():
    """Semi-annual coupons, annually compounded yield: exponents are k/2 years."""
    ts = bond(yield_frequency=1)
    with localcontext(EXACT_CONTEXT):
        v = 1 / Decimal("1.07")
        expected = sum(3 * v ** (Decimal(k) / 2) for k in range(1, 21)) + 100 * v**10
    assert abs(price_from_yield(ts, ts.issue_date, "0.07").dirty_price - expected) < Decimal("1e-18")


def test_ex_coupon_window():
    ts = bond(ex_coupon_days=7)
    cum, ex = d("2024-09-07"), d("2024-09-08")
    assert price_from_yield(ts, cum, "0.06").accrued_interest > 0
    inside = price_from_yield(ts, ex, "0.06")
    assert inside.accrued_interest < 0  # buyer is compensated for the coupon the seller keeps
    assert inside.clean_price + inside.accrued_interest == inside.dirty_price
    with localcontext(EXACT_CONTEXT):
        expected = Decimal(3) * (177 - 184) / 184
    assert abs(inside.accrued_interest - expected) < Decimal("1e-19")
    # The clean price stays continuous across the ex-date even though dirty drops by a coupon.
    assert abs(inside.clean_price - price_from_yield(ts, cum, "0.06").clean_price) < Decimal("0.01")
    business = bond(ex_coupon_days=7, ex_coupon_business_days=True)
    assert build_schedule(business).periods[0].ex_date == d("2024-09-05")


# -- input rejection -----------------------------------------------------------


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "x", None, True, -2, -3, "1e30", "-1.9999"])
def test_bad_yields_rejected(bad):
    with pytest.raises(QuoteError):
        price_from_yield(bond(), d("2025-01-10"), bad)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), "", "1e500000"])
def test_bad_prices_rejected(bad):
    with pytest.raises(BondEngineError):
        yield_from_price(bond(), d("2025-01-10"), bad)


# -- curve pricing -------------------------------------------------------------


@given(settled_bonds(), st.decimals(Decimal("-0.02"), Decimal("0.10"), places=4),
       st.sampled_from(list(Interpolation)))
def test_z_spread_round_trip(case, spread, scheme):
    ts, settle = case
    snapshot = market(settle, interpolation=scheme)
    priced = price_from_curve(ts, settle, snapshot, spread=spread)
    assume(priced.clean_price > 0)
    solved = z_spread_from_price(ts, settle, priced.clean_price, snapshot)
    assert abs(solved.z_spread - spread) < Decimal("1e-12")


def test_flat_curve_agrees_with_yield_pricing():
    """Annual coupons with no leap day inside the life: both exponents are whole years."""
    ts = bond(issue_date=d("2025-03-15"), maturity_date=d("2027-03-15"), frequency=1)
    with localcontext(EXACT_CONTEXT):
        r = Decimal("1.07").ln()
    on_curve = price_from_curve(ts, ts.issue_date, market(ts.issue_date, [r, r, r]))
    assert abs(on_curve.clean_price - price_from_yield(ts, ts.issue_date, "0.07").clean_price) < Decimal("1e-18")


def test_curve_dv01_matches_spread_duration_for_fixed_bonds():
    ts, settle = bond(), d("2025-01-10")
    r = price_from_curve(ts, settle, market(settle, spread="0.01"))
    assert r.z_spread == Decimal("0.01")
    assert abs(r.curve_dv01 - r.spread_duration * r.dirty_price / 10000) < Decimal("1e-6")


def test_stale_curve_and_bad_spread_rejected():
    with pytest.raises(MarketDataError, match="days old"):
        price_from_curve(bond(), d("2025-03-01"), market(d("2025-01-10")))
    with pytest.raises(QuoteError, match="fraction"):
        price_from_curve(bond(), d("2025-01-10"), market(d("2025-01-10")), spread=150)


def test_extrapolation_is_reported():
    ts = bond(maturity_date=d("2074-03-15"))
    r = price_from_curve(ts, d("2025-01-10"), market(d("2025-01-10")))
    assert any("extrapolated" in w for w in r.warnings)


# -- floating, amortising, callable --------------------------------------------


def floater(**kw):
    return bond(
        coupon_rate=0, frequency=4, day_count=DayCount.ACT_360, floating=FloatingTerms(**kw)
    )


def test_floater_without_spread_is_worth_par_on_a_reset_date():
    settle = d("2024-06-15")
    r = price_from_curve(floater(), settle, market(settle))
    assert r.clean_price == 100 and r.accrued_interest == 0
    assert abs(r.curve_dv01) < Decimal("1e-15") and r.spread_duration > 6


def test_floater_needs_fixing_and_curve():
    settle = d("2024-07-01")
    with pytest.raises(TermSheetError, match="current_fixing"):
        price_from_curve(floater(), settle, market(settle))
    with pytest.raises(MarketDataError, match="projection"):
        price_from_yield(floater(current_fixing="0.05"), settle, "0.05")
    r = price_from_curve(floater(current_fixing="0.05", spread="0.01"), settle, market(settle))
    assert r.clean_price > 100 and r.accrued_interest > 0


def test_floater_coupon_is_floored():
    settle = d("2024-06-15")
    negative = market(settle, ["-0.02", "-0.02", "-0.02"])
    assert sum(remaining_flows(floater(), settle, projection=negative.curve).amounts) == 100


def test_amortising_bond_quotes_on_outstanding_principal():
    ts = bond(amortization=LINEAR)
    assert remaining_flows(ts, d("2024-03-15")).outstanding == 1000
    later = remaining_flows(ts, d("2029-03-15"))
    assert later.outstanding == 500
    assert abs(sum(later.amounts) - 100 - Decimal("0.03") * 10 * sum(range(1, 11))) < Decimal("1e-30")
    bullet = price_from_yield(bond(), d("2025-01-10"), "0.07")
    assert price_from_yield(ts, d("2025-01-10"), "0.07").modified_duration < bullet.modified_duration


CALLABLE = bond(calls=(ExerciseRight(d("2028-03-15"), Decimal(102)), ExerciseRight(d("2030-03-15"))))


def test_yield_to_worst_premium_and_discount():
    settle = d("2025-03-15")
    worst, options = yield_to_worst(CALLABLE, settle, 110)
    assert worst.kind == "CALL" and worst.ytm == min(o.ytm for o in options)
    assert worst.ytm < yield_from_price(CALLABLE, settle, 110).ytm
    worst, _ = yield_to_worst(CALLABLE, settle, 90)
    assert worst.kind == "MATURITY" and worst.ytm == yield_from_price(CALLABLE, settle, 90).ytm
    assert yield_to_worst(CALLABLE, settle, 100)[0].ytm == Decimal("0.06")


def test_american_call_covers_coupon_dates_in_the_window():
    american = replace(CALLABLE, call_style=CallStyle.AMERICAN)
    settle = d("2025-03-15")
    _, options = yield_to_worst(american, settle, 110)
    assert len(options) == 4 + 8 + 1
    assert yield_to_worst(american, settle, 110)[0].ytm <= yield_to_worst(CALLABLE, settle, 110)[0].ytm


def test_mid_period_call_pays_accrued():
    ts = bond(calls=(ExerciseRight(d("2028-06-01")),))
    worst, _ = yield_to_worst(ts, d("2025-03-15"), 110)
    flows = remaining_flows(ts, d("2025-03-15"), workout=ts.calls[0])
    assert worst.kind == "CALL" and 101 < flows.amounts[-1] < 102


def test_put_protects_the_holder():
    ts = bond(puts=(ExerciseRight(d("2028-03-15")),))
    settle = d("2025-03-15")
    worst, _ = yield_to_worst(ts, settle, 90)
    assert worst.kind == "PUT" and worst.ytm > yield_from_price(ts, settle, 90).ytm
    assert yield_to_worst(ts, settle, 110)[0].kind == "MATURITY"
    both = bond(puts=(ExerciseRight(d("2030-03-15")),), calls=(ExerciseRight(d("2028-03-15")),))
    assert yield_to_worst(both, settle, 110)[0].kind == "CALL"
    # A call that can only happen after the holder has put the bond is irrelevant.
    put_first = bond(puts=(ExerciseRight(d("2027-03-15")),), calls=(ExerciseRight(d("2030-03-15")),))
    assert yield_to_worst(put_first, settle, 90)[0].kind == "PUT"


def test_past_calls_are_ignored():
    worst, options = yield_to_worst(CALLABLE, d("2031-01-10"), 110)
    assert [o.kind for o in options] == ["MATURITY"] and worst is options[0]


def test_ambient_decimal_context_does_not_leak_in():
    reference = price_from_yield(bond(), d("2025-01-10"), "0.07")
    with localcontext() as ctx:
        ctx.prec = 5
        assert price_from_yield(bond(), d("2025-01-10"), "0.07") == reference
