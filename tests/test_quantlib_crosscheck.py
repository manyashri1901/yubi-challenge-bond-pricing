"""Cross-check against QuantLib, an independent implementation.

QuantLib is a test-only dependency: nothing in ``src`` imports it, and this
module is skipped when it is not installed.
"""

import random
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from src.conventions.daycount import DayCount
from src.instruments.schedule import build_schedule
from src.instruments.termsheet import CouponBasis
from src.market.curve import DiscountCurve
from src.market.snapshot import MarketSnapshot
from src.pricing.engine import price_from_curve, price_from_yield
from src.pricing.flows import remaining_flows
from tests.factories import bond

TOLERANCE = 1e-10  # per 100
BONDS_PER_CONVENTION = 60


def test_quantlib_is_not_used_by_the_engine():
    source = Path(__file__).resolve().parents[1] / "src"
    assert not [p.name for p in source.rglob("*.py") if "quantlib" in p.read_text(encoding="utf-8").lower()]


@pytest.mark.parametrize("convention", list(DayCount), ids=lambda c: c.value)
def test_random_bonds_match_quantlib(convention):
    """Accrued interest, cash flows and curve prices; also yield prices and risk
    for ACT/ACT ICMA, where both libraries use the street yield formula."""
    ql = pytest.importorskip("QuantLib")
    rng = random.Random(2025)
    frequencies = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}

    def to_ql(d: date):
        return ql.Date(d.day, d.month, d.year)

    checked = 0
    while checked < BONDS_PER_CONVENTION:
        f, eom = rng.choice([1, 2, 4, 12]), rng.random() < 0.5
        maturity = date(2026, 1, 1) + timedelta(days=rng.randrange(15_000))
        issue = maturity - timedelta(days=rng.randrange(60, 10_000))
        settle = issue + timedelta(days=rng.randrange((maturity - issue).days - 10))
        coupon, y = rng.randrange(1, 1200) / 10_000, rng.randrange(1, 1500) / 10_000
        # Coupons by day count are what QuantLib computes for every convention.
        ts = bond(
            issue_date=issue, maturity_date=maturity, coupon_rate=coupon, frequency=f,
            day_count=convention, end_of_month=eom, coupon_basis=CouponBasis.DAY_COUNT,
        )
        if len(build_schedule(ts).periods) < 2:
            continue  # QuantLib infers the ICMA notional period from neighbouring dates
        checked += 1

        schedule = ql.Schedule(
            to_ql(issue), to_ql(maturity), ql.Period(frequencies[f]), ql.NullCalendar(),
            ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, eom,
        )
        day_counter = {
            DayCount.ACT_365F: ql.Actual365Fixed(),
            DayCount.ACT_360: ql.Actual360(),
            DayCount.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
            DayCount.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA, schedule),
            DayCount.THIRTY_360_US: ql.Thirty360(ql.Thirty360.USA if eom else ql.Thirty360.BondBasis),
            DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.EurobondBasis),
        }[convention]
        ql.Settings.instance().evaluationDate = to_ql(settle)
        reference = ql.FixedRateBond(0, 100.0, schedule, [coupon], day_counter, ql.Unadjusted, 100.0, to_ql(issue))

        ours = price_from_yield(ts, settle, y)
        case = (issue, maturity, settle, f, eom, coupon, y)
        assert abs(float(ours.accrued_interest) - reference.accruedAmount(to_ql(settle))) < TOLERANCE, case
        future = sum(cf.amount() for cf in reference.cashflows() if cf.date() > to_ql(settle))
        assert abs(float(sum(remaining_flows(ts, settle).amounts)) - future) < TOLERANCE, case

        zeros = [0.05, 0.06, 0.065]
        curve = DiscountCurve.from_zero_rates(settle, [Decimal(1), Decimal(5), Decimal(50)], zeros)
        ql_curve = ql.ZeroCurve(
            [to_ql(settle) + 365 * years for years in (0, 1, 5, 50)], [zeros[0], *zeros],
            ql.Actual365Fixed(), ql.NullCalendar(), ql.Linear(), ql.Continuous,
        )
        reference.setPricingEngine(ql.DiscountingBondEngine(ql.YieldTermStructureHandle(ql_curve)))
        priced = price_from_curve(ts, settle, MarketSnapshot(curve))
        assert abs(float(priced.dirty_price) - reference.dirtyPrice()) < TOLERANCE, case

        if convention is DayCount.ACT_ACT_ICMA:
            rate = ql.InterestRate(y, day_counter, ql.Compounded, frequencies[f])
            clean = reference.cleanPrice(y, day_counter, ql.Compounded, frequencies[f])
            assert abs(float(ours.clean_price) - clean) < TOLERANCE, case
            duration = ql.BondFunctions.duration(reference, rate, ql.Duration.Modified)
            assert abs(float(ours.modified_duration) - duration) < TOLERANCE, case
            convexity = ql.BondFunctions.convexity(reference, rate)
            assert abs(float(ours.convexity) / convexity - 1) < TOLERANCE, case
