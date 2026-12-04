"""Seeded synthetic portfolios for benchmarks, stress runs and tests.

Generation uses only integer draws and exactly specified arithmetic, so a seed
denotes the same portfolio on every machine. No value here feeds the pricer:
the portfolio is an input, as a user's file would be.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import numpy as np

from src.batch.compiler import BUSINESS_DAYS, DAY_COUNTS, BondColumns
from src.conventions.calendars import WEEKENDS_ONLY, HolidayCalendar
from src.market.curve import DiscountCurve, Interpolation
from src.market.snapshot import MarketSnapshot

SETTLEMENT = date(2025, 6, 16)
MAX_TERM_DAYS = 365 * 30


def synthetic_bonds(
    size: int, seed: int, *, settlement: date = SETTLEMENT, calendar: HolidayCalendar = WEEKENDS_ONLY
) -> BondColumns:
    """Mixed portfolio: every frequency, day count, roll rule and coupon basis.

    Remaining life is uniform on 8 days to 30 years, age uniform on 0 to 10
    years, coupons uniform on 0% to 12% in whole basis points.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    settle = np.datetime64(settlement, "D")
    frequency = np.array([0, 1, 2, 2, 2, 4, 12])[rng.integers(0, 7, size)]
    coupon = rng.integers(0, 1201, size) / 10_000.0
    return BondColumns(
        issue=settle - rng.integers(0, 3650, size).astype("timedelta64[D]"),
        maturity=settle + rng.integers(8, MAX_TERM_DAYS, size).astype("timedelta64[D]"),
        coupon_rate=np.where(frequency == 0, 0.0, coupon),
        frequency=frequency,
        day_count=rng.integers(0, len(DAY_COUNTS), size),
        compounding=np.where(frequency == 0, 1, frequency),
        periodic=rng.integers(0, 2, size) == 1,
        end_of_month=rng.integers(0, 2, size) == 1,
        business_day=rng.integers(0, len(BUSINESS_DAYS), size),
        calendar=calendar,
    )


def synthetic_yields(size: int, seed: int) -> np.ndarray:
    """Yields uniform on 0.50% to 14.50% in hundredths of a basis point."""
    rng = np.random.Generator(np.random.PCG64([seed, 1]))
    return rng.integers(5_000, 145_001, size) / 1_000_000.0


def synthetic_market(seed: int, *, settlement: date = SETTLEMENT) -> MarketSnapshot:
    """Upward-sloping zero curve with seeded increments, pillars out to 30 years."""
    rng = np.random.Generator(np.random.PCG64([seed, 2]))
    years = [Decimal(t) for t in ("0.25", "0.5", "1", "2", "3", "5", "7", "10", "15", "20", "30")]
    steps = rng.integers(0, 40, len(years))
    rates = [Decimal(500 + int(s)) / 10_000 for s in np.cumsum(steps)]
    curve = DiscountCurve.from_zero_rates(
        settlement - timedelta(days=1), years, rates, Interpolation.LINEAR_ZERO
    )
    return MarketSnapshot(curve)
