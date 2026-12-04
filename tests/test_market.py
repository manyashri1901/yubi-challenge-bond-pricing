"""Curve construction, interpolation, bootstrap and data-quality gates."""

from datetime import timedelta
from decimal import Decimal, localcontext

import pytest
from hypothesis import given
from hypothesis import strategies as st

from src.conventions.calendars import WEEKENDS_ONLY
from src.errors import MarketDataError, StaleMarketDataError
from src.market.bootstrap import bootstrap_par_yields
from src.market.curve import DiscountCurve, Interpolation, tenor_years
from src.market.snapshot import MarketSnapshot, settlement_date
from src.numeric import EXACT_CONTEXT
from tests.factories import d

AS_OF = d("2025-01-01")
TIMES = [Decimal(t) for t in ("1", "2", "5", "10")]
RATES = [Decimal(r) for r in ("0.06", "0.062", "0.066", "0.07")]
EVERY = pytest.mark.parametrize("scheme", list(Interpolation))


def curve(scheme=Interpolation.LINEAR_ZERO, rates=RATES, **kw):
    return DiscountCurve.from_zero_rates(AS_OF, TIMES, rates, scheme, **kw)


def zero_at(c, days):
    with localcontext(EXACT_CONTEXT):
        return c.neg_log_df(AS_OF + timedelta(days=days)) * 365 / days


@EVERY
def test_curve_reproduces_its_pillars(scheme):
    c = curve(scheme)
    for t, r in zip(TIMES, RATES):
        assert abs(zero_at(c, int(t) * 365) - r) < Decimal("1e-30")
    assert c.discount_factor(AS_OF) == 1


def test_linear_and_log_linear_midpoints():
    days = 365 * 3 + 183
    t = Decimal(days) / 365
    linear = Decimal("0.062") + Decimal("0.004") * (t - 2) / 3
    assert abs(zero_at(curve(), days) - linear) < Decimal("1e-25")
    forward = (Decimal("0.066") * 5 - Decimal("0.062") * 2) / 3
    log_linear = (Decimal("0.062") * 2 + forward * (t - 2)) / t
    assert abs(zero_at(curve(Interpolation.LOG_LINEAR_DF), days) - log_linear) < Decimal("1e-25")


def test_cubic_spline_is_smooth_and_exact_on_straight_lines():
    straight = [Decimal("0.05") + Decimal("0.001") * t for t in TIMES]
    c = curve(Interpolation.CUBIC_ZERO, straight)
    assert abs(zero_at(c, 365 * 7) - Decimal("0.057")) < Decimal("1e-30")
    bent = curve(Interpolation.CUBIC_ZERO)
    with localcontext(EXACT_CONTEXT):
        for i in range(2, len(bent.breaks) - 1):  # interior knots: value, slope, curvature match
            a, b, c2, c3 = bent.cubics[i - 1]
            u = bent.breaks[i] - bent.breaks[i - 1]
            right = bent.cubics[i]
            assert abs(a + u * (b + u * (c2 + u * c3)) - right[0]) < Decimal("1e-30")
            assert abs(b + u * (2 * c2 + 3 * u * c3) - right[1]) < Decimal("1e-30")
            assert abs(2 * c2 + 6 * u * c3 - 2 * right[2]) < Decimal("1e-30")


@EVERY
def test_flat_curve_is_flat_under_every_scheme_including_extrapolation(scheme):
    c = curve(scheme, [Decimal("0.05")] * 4)
    for days in (1, 100, 900, 3650, 9000):
        assert abs(zero_at(c, days) - Decimal("0.05")) < Decimal("1e-30")


def test_compounding_conversion():
    c = DiscountCurve.from_zero_rates(AS_OF, [Decimal(1)], [Decimal("0.08")], compounding=2)
    with localcontext(EXACT_CONTEXT):
        expected = 1 / Decimal("1.04") ** 2
    assert abs(c.discount_factor(d("2026-01-01")) - expected) < Decimal("1e-35")


@given(st.lists(st.decimals(Decimal("-0.01"), Decimal("0.15"), places=4), min_size=2, max_size=20))
def test_par_bootstrap_reprices_every_input(quotes):
    times = [Decimal(i + 1) for i in range(len(quotes))]
    try:
        grid, zeros = bootstrap_par_yields(times, quotes, 1)
    except MarketDataError as exc:
        assert "arbitrage" in str(exc)
        return
    with localcontext(EXACT_CONTEXT):
        factors = [(-z * t).exp() for z, t in zip(zeros, grid)]
        for n, c in enumerate(quotes, start=1):
            assert abs(c * sum(factors[:n]) + factors[n - 1] - 1) < Decimal("1e-30")


def test_par_bootstrap_with_deposits_and_gaps():
    times = [tenor_years(t) for t in ("3M", "6M", "1Y", "5Y")]
    grid, zeros = bootstrap_par_yields(times, ["0.06", "0.061", "0.062", "0.066"], 2)
    assert len(grid) == 11 and all(0 < z < Decimal("0.07") for z in zeros)
    with pytest.raises(MarketDataError, match="whole number"):
        bootstrap_par_yields([Decimal("1.3")], ["0.05"], 2)


@pytest.mark.parametrize("times,rates,message", [
    ([], [], "at least one"), (TIMES, RATES[:3], "as many"),
    (TIMES[::-1], RATES, "increasing"), ([Decimal(0)], ["0.05"], "positive"),
    (TIMES[:1], [None], "missing"), (TIMES[:1], [""], "missing"),
    (TIMES[:1], ["6.5"], "fraction"), (TIMES[:1], [float("nan")], "finite"),
])
def test_malformed_curves_rejected(times, rates, message):
    with pytest.raises(MarketDataError, match=message):
        DiscountCurve.from_zero_rates(AS_OF, times, rates)


@pytest.mark.parametrize("tenor", ["0M", "-1Y", "Y", "300Y", "abc", None])
def test_bad_tenors_rejected(tenor):
    with pytest.raises(MarketDataError):
        tenor_years(tenor)


def test_extrapolation_can_be_disabled():
    strict = curve(allow_extrapolation=False)
    strict.neg_log_df(d("2034-12-01"))
    with pytest.raises(MarketDataError, match="extrapolation"):
        strict.neg_log_df(d("2040-01-01"))
    with pytest.raises(MarketDataError, match="before"):
        strict.neg_log_df(d("2024-12-31"))


def test_stale_and_future_curves_rejected():
    snapshot = MarketSnapshot(curve(), max_age_days=3)
    snapshot.require_usable(d("2025-01-04"))
    with pytest.raises(StaleMarketDataError, match="4 days old"):
        snapshot.require_usable(d("2025-01-05"))
    with pytest.raises(MarketDataError, match="after"):
        snapshot.require_usable(d("2024-12-31"))


def test_settlement_lag():
    assert settlement_date(d("2025-05-30"), 1, WEEKENDS_ONLY) == d("2025-06-02")
    assert settlement_date(d("2025-05-30"), 0, WEEKENDS_ONLY) == d("2025-05-30")
    with pytest.raises(MarketDataError):
        settlement_date(d("2025-05-30"), -1, WEEKENDS_ONLY)
