"""Batch path: parity with the exact path, isolation between rows, error flags."""

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.batch.calendar_math import Dates, RollTable, civil_date, day_number, days_30_360
from src.batch.compiler import BondColumns, Status
from src.batch.portfolio import BatchResult, CompiledPortfolio, batch_yield_to_worst
from src.benchmarks.synthetic import SETTLEMENT, synthetic_bonds, synthetic_market, synthetic_yields
from src.conventions.calendars import BusinessDayConvention
from src.conventions.dates import add_months, is_month_end
from src.conventions.daycount import days_30_360_us, days_30e_360
from src.errors import BondEngineError, QuoteError, StaleMarketDataError
from src.instruments.termsheet import CallStyle, ExerciseRight, FloatingTerms
from src.market.curve import DiscountCurve, Interpolation
from src.market.snapshot import MarketSnapshot
from src.pricing.engine import price_from_curve, price_from_yield, yield_from_price, z_spread_from_price
from src.pricing.workout import yield_to_worst
from tests.factories import HOLIDAYS, bond, d, settled_bonds, yields

# Documented parity tolerance between the float64 and Decimal paths.
PRICE_TOLERANCE = 1e-11  # relative
YIELD_TOLERANCE = 1e-11  # absolute, scaled up for very short bonds (see close_yield)
PRICE_FIELDS = ("clean_price", "accrued_interest", "dirty_price")
RISK_FIELDS = ("macaulay_duration", "modified_duration", "convexity", "dv01")


def close(fast: float, exact: Decimal, scale: float, tolerance: float = PRICE_TOLERANCE) -> bool:
    return abs(fast - float(exact)) <= tolerance * max(scale, abs(float(exact)))


def close_yield(fast: float, exact) -> bool:
    """A price error of 1 ulp moves the yield by ulp / duration, hence the scaling."""
    return abs(fast - float(exact.ytm)) <= YIELD_TOLERANCE * max(1.0, 1 / float(exact.modified_duration))


def assert_parity(result: BatchResult, i: int, exact) -> None:
    scale = float(exact.dirty_price)
    for name in PRICE_FIELDS:
        assert close(getattr(result, name)[i], getattr(exact, name), scale), name
    for name in RISK_FIELDS:
        assert close(getattr(result, name)[i], getattr(exact, name), 0.0, 1e-10), name
    assert close_yield(result.ytm[i], exact)


@given(settled_bonds(), yields)
def test_parity_with_exact_path_for_any_bond(case, y):
    ts, settle = case
    exact = price_from_yield(ts, settle, y)
    portfolio = CompiledPortfolio.from_term_sheets([ts], settle)
    assert_parity(portfolio.price_from_yield(float(y)), 0, exact)
    if exact.clean_price > 0:
        assert_parity(portfolio.yield_from_price(float(exact.clean_price)), 0, exact)


@settings(max_examples=40)
@given(settled_bonds(), st.sampled_from(list(Interpolation)), st.decimals(0, Decimal("0.05"), places=4))
def test_curve_parity_with_exact_path(case, scheme, spread):
    ts, settle = case
    curve = DiscountCurve.from_zero_rates(
        settle - timedelta(days=2), [Decimal("0.5"), Decimal(2), Decimal(10), Decimal(30)],
        ["0.05", "0.055", "0.065", "0.06"], scheme,
    )
    market = MarketSnapshot(curve)
    portfolio = CompiledPortfolio.from_term_sheets([ts], settle, projection=curve)
    exact = price_from_curve(ts, settle, market, spread=spread)
    got = portfolio.price_from_curve(market, float(spread))
    assert_parity(got, 0, exact)
    assert close(got.spread_duration[0], exact.spread_duration, 0.0, 1e-10)
    if exact.clean_price > 0:
        solved = portfolio.z_spread_from_price(float(exact.clean_price), market)
        reference = z_spread_from_price(ts, settle, exact.clean_price, market)
        slack = 1e-11 * max(1.0, 1 / float(exact.spread_duration))
        assert abs(solved.z_spread[0] - float(reference.z_spread)) <= slack


SIZE = 2000
COLS = synthetic_bonds(SIZE, seed=99)
YIELDS = synthetic_yields(SIZE, seed=99)


def take(cols: BondColumns, index) -> BondColumns:
    return replace(cols, **{name: getattr(cols, name)[index] for name in cols.array_names()})


def same_bits(a: BatchResult, b: BatchResult, index=slice(None)) -> bool:
    names = (*BatchResult.value_names(), "status")
    return all(np.array_equal(getattr(a, n)[index], getattr(b, n), equal_nan=True) for n in names)


def test_synthetic_portfolio_matches_exact_path_row_by_row():
    portfolio = CompiledPortfolio.from_columns(COLS, SETTLEMENT)
    priced = portfolio.price_from_yield(YIELDS)
    solved = portfolio.yield_from_price(np.abs(priced.clean_price))
    assert np.abs(solved.ytm - YIELDS).max() < 1e-10
    for i in range(0, SIZE, 10):
        exact = price_from_yield(COLS.term_sheet(i), SETTLEMENT, float(YIELDS[i]))
        assert_parity(priced, i, exact)


def test_column_and_term_sheet_inputs_agree_bit_for_bit():
    sheets = [COLS.term_sheet(i) for i in range(300)]
    from_sheets = CompiledPortfolio.from_term_sheets(sheets, SETTLEMENT).price_from_yield(YIELDS[:300])
    from_columns = CompiledPortfolio.from_columns(take(COLS, slice(300)), SETTLEMENT).price_from_yield(YIELDS[:300])
    assert same_bits(from_sheets, from_columns)


@pytest.mark.parametrize("method", ["price", "yield", "curve", "spread"])
def test_results_do_not_depend_on_neighbours_or_order(method):
    market = synthetic_market(3)

    def run(index):
        p = CompiledPortfolio.from_columns(take(COLS, index), SETTLEMENT)
        if method == "price":
            return p.price_from_yield(YIELDS[index])
        if method == "curve":
            return p.price_from_curve(market, 0.01)
        quotes = p.price_from_yield(YIELDS[index]).clean_price
        return p.yield_from_price(quotes) if method == "yield" else p.z_spread_from_price(quotes, market)

    everything = np.arange(SIZE)
    shuffled = np.random.default_rng(0).permutation(SIZE)
    base = run(everything)
    assert same_bits(base, run(everything))
    assert same_bits(base, run(shuffled), shuffled)
    assert same_bits(base, run(everything[:37]), slice(37))


# -- extremes ------------------------------------------------------------------


def test_extreme_quotes_solve_or_are_flagged_but_never_silently_wrong():
    portfolio = CompiledPortfolio.from_columns(COLS, SETTLEMENT, strict=False)
    rng = np.random.default_rng(5)
    for clean in (1e-6, 0.01, 1.0, 1e3, 1e6, 10 ** (rng.random(SIZE) * 8 - 4)):
        got = portfolio.yield_from_price(clean)
        ok = got.status == Status.OK
        assert np.isfinite(got.ytm[ok]).all() and np.isnan(got.ytm[~ok]).all()
        again = portfolio.price_from_yield(np.where(ok, got.ytm, 0.05))
        target = np.broadcast_to(clean, SIZE) + got.accrued_interest
        error = np.abs(again.dirty_price / target - 1)[ok & (np.abs(got.ytm) < 10)]
        assert error.max() < 1e-8


def test_bad_quotes_and_rows_are_flagged_and_isolated():
    cols = take(COLS, slice(8))
    coupon, maturity, issue, frequency = (
        getattr(cols, n).copy() for n in ("coupon_rate", "maturity", "issue", "frequency")
    )
    coupon[0], maturity[1], issue[2], frequency[3] = np.nan, np.datetime64(SETTLEMENT), np.datetime64("NaT"), 3
    cols = replace(cols, coupon_rate=coupon, maturity=maturity, issue=issue, frequency=frequency)
    quotes = np.array([100, 100, 100, 100, np.nan, np.inf, -5, 100.0])
    loose = CompiledPortfolio.from_columns(cols, SETTLEMENT, strict=False).yield_from_price(quotes)
    assert loose.status.tolist() == [1, 2, 1, 1, 3, 3, 3, 0]
    assert np.isnan(loose.ytm[:7]).all() and np.isfinite(loose.ytm[7])
    with pytest.raises(BondEngineError, match="4 of 8 rows"):
        CompiledPortfolio.from_columns(cols, SETTLEMENT)
    with pytest.raises(BondEngineError, match="3 of 4 rows"):
        CompiledPortfolio.from_columns(take(cols, slice(4, 8)), SETTLEMENT).yield_from_price(quotes[4:])


def test_bad_yields_flagged():
    portfolio = CompiledPortfolio.from_columns(take(COLS, slice(5)), SETTLEMENT, strict=False)
    got = portfolio.price_from_yield([np.nan, np.inf, -13.0, 1e30, 0.05])
    assert got.status.tolist() == [3, 3, 3, 3, 0]


def test_shape_dates_and_staleness_errors():
    portfolio = CompiledPortfolio.from_columns(COLS, SETTLEMENT, with_dates=False)
    with pytest.raises(QuoteError, match="expected a number"):
        portfolio.price_from_yield([0.05, 0.06])
    with pytest.raises(QuoteError, match="expected a number"):
        portfolio.price_from_yield("abc")
    with pytest.raises(BondEngineError, match="with_dates"):
        portfolio.price_from_curve(synthetic_market(1))
    with pytest.raises(StaleMarketDataError):
        portfolio.price_from_curve(synthetic_market(1, settlement=SETTLEMENT - timedelta(days=30)))
    with pytest.raises(BondEngineError, match="expected"):
        replace(COLS, coupon_rate=np.zeros(3))


def test_empty_portfolio():
    empty = CompiledPortfolio.from_term_sheets([], SETTLEMENT)
    assert empty.price_from_yield(0.05).clean_price.size == 0
    assert empty.price_from_curve(synthetic_market(1)).clean_price.size == 0


def test_rolled_back_payment_uses_the_exact_route():
    """Maturity on a Saturday paid on Friday: the bond is finished on Friday."""
    ts = bond(issue_date=d("2020-05-31"), maturity_date=d("2025-05-31"),
              business_day=BusinessDayConvention.PRECEDING)
    got = CompiledPortfolio.from_term_sheets([ts], d("2025-05-30"), strict=False)
    assert got.status[0] == Status.BAD_SETTLEMENT and "already paid" in got.messages[0]


def test_bonds_without_a_yield_still_have_a_curve_price():
    from src.conventions.daycount import DayCount

    ts = bond(issue_date=d("2020-07-31"), maturity_date=d("2025-07-31"), day_count=DayCount.THIRTY_E_360)
    settle = d("2025-07-30")
    portfolio = CompiledPortfolio.from_term_sheets([ts], settle, strict=False)
    got = portfolio.price_from_curve(synthetic_market(1, settlement=settle))
    assert got.status[0] == 0 and got.clean_price[0] > 99 and np.isnan(got.ytm[0])
    assert portfolio.yield_from_price(100).status[0] == Status.NO_SOLUTION


def test_mixed_structures_match_exact_path():
    settle = d("2025-06-16")
    market = synthetic_market(4, settlement=settle)
    sheets = [
        bond(), bond(ex_coupon_days=10), bond(yield_frequency=1), bond(calendar=HOLIDAYS, frequency=4),
        bond(first_coupon_date=d("2024-11-01")),
        bond(coupon_rate=0, frequency=4, floating=FloatingTerms(spread="0.01", current_fixing="0.055")),
    ]
    portfolio = CompiledPortfolio.from_term_sheets(sheets, settle, projection=market.curve)
    got = portfolio.price_from_curve(market)
    for i, ts in enumerate(sheets):
        assert_parity(got, i, price_from_curve(ts, settle, market))


def test_batch_yield_to_worst_matches_exact():
    settle = d("2025-06-16")
    calls = (ExerciseRight(d("2028-03-15"), Decimal(102)), ExerciseRight(d("2030-06-01")))
    puts = (ExerciseRight(d("2029-03-15")),)
    sheets = [bond(calls=calls), bond(calls=calls, call_style=CallStyle.AMERICAN), bond(puts=puts),
              bond(calls=calls, puts=puts), bond()] * 2
    prices = [112.0] * 5 + [88.0] * 5
    for ts, clean, got in zip(sheets, prices, batch_yield_to_worst(sheets, settle, prices)):
        exact, _ = yield_to_worst(ts, settle, clean)
        assert (got.kind, got.date) == (exact.kind, exact.date)
        assert abs(got.ytm - float(exact.ytm)) < 1e-12


# -- vectorised calendar against the scalar one --------------------------------

date_lists = st.lists(st.dates(date(1950, 1, 1), date(2200, 1, 1)), min_size=2, max_size=30)


def to_dates(values) -> Dates:
    return Dates.from_days(np.array([day_number(v) for v in values], dtype=np.int64))


@given(date_lists, st.integers(-600, 600), st.booleans())
def test_month_shift_parity(values, months, eom):
    dates = to_dates(values)
    sticky = dates.is_month_end & eom
    assert dates.is_month_end.tolist() == [is_month_end(v) for v in values]
    shifted = dates.shift(np.full(len(values), months), sticky)
    expected = [add_months(v, months, end_of_month=eom) for v in values]
    assert [civil_date(x) for x in shifted.days] == expected
    again = Dates.from_days(shifted.days)
    assert np.array_equal(again.month, shifted.month) and np.array_equal(again.dom, shifted.dom)


@given(date_lists, st.booleans())
def test_thirty_360_parity(values, eom):
    values = sorted(values)
    start, end = to_dates(values[:-1]), to_dates(values[1:])
    flags = np.full(len(values) - 1, eom)
    us = [days_30_360_us(a, b, end_of_month=eom) for a, b in zip(values, values[1:])]
    assert days_30_360(start, end, us=True, end_of_month=flags).tolist() == us
    european = [days_30e_360(a, b) for a, b in zip(values, values[1:])]
    assert days_30_360(start, end, us=False, end_of_month=flags).tolist() == european


@pytest.mark.parametrize("convention", list(BusinessDayConvention))
def test_roll_table_parity(convention):
    first, last = day_number(d("2024-12-20")), day_number(d("2031-01-10"))
    table = RollTable.build(HOLIDAYS, convention, first, last)
    days = np.arange(first, last + 1)
    expected = [day_number(HOLIDAYS.adjust(civil_date(x), convention)) for x in days]
    assert table(days).tolist() == expected


def test_single_yield_solve_parity_on_long_monthly_bond():
    ts = bond(maturity_date=d("2124-03-15"), frequency=12)
    got = CompiledPortfolio.from_term_sheets([ts], d("2024-06-16")).yield_from_price(37.5)
    assert_parity(got, 0, yield_from_price(ts, d("2024-06-16"), "37.5"))
