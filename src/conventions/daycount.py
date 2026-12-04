"""Day-count conventions: how calendar time becomes a fraction of a year.

References: ISDA 2006 Definitions section 4.16 and ICMA Rule 251.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from enum import Enum

from src.conventions.dates import is_month_end
from src.errors import BondEngineError
from src.numeric import ZERO, exact


class DayCount(Enum):
    """Supported conventions; values are the canonical term-sheet spellings."""

    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"

    @property
    def is_thirty_360(self) -> bool:
        return self in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360)


def days_30_360_us(start: date, end: date, *, end_of_month: bool = False) -> int:
    """30/360 US (Bond Basis) day number.

    The February adjustments apply only to bonds that follow the end-of-month
    rule, as specified in the SIFMA standard formulas.
    """
    d1, d2 = start.day, end.day
    if end_of_month and start.month == 2 and is_month_end(start):
        if end.month == 2 and is_month_end(end):
            d2 = 30
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    d1 = min(d1, 30)
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + d2 - d1


def days_30e_360(start: date, end: date) -> int:
    """30E/360 (Eurobond basis): both 31sts become the 30th, February untouched."""
    d1, d2 = min(start.day, 30), min(end.day, 30)
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + d2 - d1


def _days_in_year(year: int) -> int:
    return (date(year + 1, 1, 1) - date(year, 1, 1)).days


def _act_act_isda(start: date, end: date) -> Decimal:
    """Days in leap years over 366 plus days in other years over 365."""
    if start.year == end.year:
        return Decimal((end - start).days) / _days_in_year(start.year)
    head = Decimal((date(start.year + 1, 1, 1) - start).days) / _days_in_year(start.year)
    tail = Decimal((end - date(end.year, 1, 1)).days) / _days_in_year(end.year)
    return head + (end.year - start.year - 1) + tail


def _act_act_icma(start: date, end: date, quasi_dates: Sequence[date], frequency: int) -> Decimal:
    """Sum over notional coupon periods of days-accrued / (frequency * days-in-period)."""
    if quasi_dates[0] > start or quasi_dates[-1] < end:
        raise BondEngineError("ACT/ACT ICMA: notional periods do not cover the accrual period")
    total = ZERO
    for lo, hi in zip(quasi_dates, quasi_dates[1:]):
        overlap = (min(end, hi) - max(start, lo)).days
        if overlap > 0:
            total += Decimal(overlap) / (frequency * (hi - lo).days)
    return total


@exact
def year_fraction(
    convention: DayCount,
    start: date,
    end: date,
    *,
    end_of_month: bool = False,
    quasi_dates: Sequence[date] | None = None,
    frequency: int | None = None,
) -> Decimal:
    """Fraction of a year between two dates.

    ACT/ACT ICMA depends on the bond's coupon grid, so it needs ``quasi_dates``
    (consecutive notional coupon dates covering the interval) and ``frequency``.
    """
    if end < start:
        raise BondEngineError(f"year fraction needs start <= end, got {start} > {end}")
    if convention is DayCount.ACT_365F:
        return Decimal((end - start).days) / 365
    if convention is DayCount.ACT_360:
        return Decimal((end - start).days) / 360
    if convention is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if convention is DayCount.THIRTY_360_US:
        return Decimal(days_30_360_us(start, end, end_of_month=end_of_month)) / 360
    if convention is DayCount.THIRTY_E_360:
        return Decimal(days_30e_360(start, end)) / 360
    if not quasi_dates or len(quasi_dates) < 2 or not frequency:
        raise BondEngineError("ACT/ACT ICMA needs notional coupon dates and a frequency")
    return _act_act_icma(start, end, quasi_dates, frequency)
