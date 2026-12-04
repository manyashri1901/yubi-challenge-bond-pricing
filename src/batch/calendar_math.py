"""Integer calendar arithmetic on whole arrays of dates.

Mirrors ``src.conventions`` and is checked against it in the tests. A date is
kept in two forms at once: its day number (days since 1970-01-01) and its month
index plus day of month, because schedules need the second and day counts both.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from src.conventions.calendars import BusinessDayConvention, HolidayCalendar
from src.conventions.dates import MAX_YEAR, MIN_YEAR
from src.conventions.daycount import DayCount
from src.errors import TermSheetError

I64 = NDArray[np.int64]
F64 = NDArray[np.float64]
Bool = NDArray[np.bool_]

# First day of every month in the supported window, plus two years of margin
# because notional coupon dates can fall outside a bond's life. Computed once.
_BASE_YEAR = MIN_YEAR - 2
_MONTH_START: I64 = (
    np.arange(f"{_BASE_YEAR}-01", f"{MAX_YEAR + 2}-01", dtype="datetime64[M]")
    .astype("datetime64[D]")
    .astype(np.int64)
)
_BASE_MONTH = (_BASE_YEAR - 1970) * 12
_EPOCH = date(1970, 1, 1).toordinal()

MIN_DAY = date(MIN_YEAR, 1, 1).toordinal() - _EPOCH
MAX_DAY = date(MAX_YEAR, 1, 1).toordinal() - _EPOCH  # exclusive


def day_number(d: date) -> int:
    return d.toordinal() - _EPOCH


def civil_date(day: int) -> date:
    return date.fromordinal(int(day) + _EPOCH)


@dataclass(frozen=True, slots=True)
class Dates:
    """Array of civil dates: day number, month index (from January of the base year), day."""

    days: I64
    month: I64
    dom: I64

    @classmethod
    def from_days(cls, days: I64) -> Dates:
        month = days.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64) - _BASE_MONTH
        return cls(days, month, days - _MONTH_START[month] + 1)

    @property
    def is_month_end(self) -> Bool:
        return self.days + 1 == _MONTH_START[self.month + 1]

    def shift(self, months: I64, sticky_month_end: Bool) -> Dates:
        """Add months from this anchor; month-end rows flagged sticky stay at month end."""
        month = self.month + months
        start = _MONTH_START[month]
        length = _MONTH_START[month + 1] - start
        dom = np.where(sticky_month_end, length, np.minimum(self.dom, length))
        return Dates(start + dom - 1, month, dom)

    def take(self, selection: slice | I64 | Bool) -> Dates:
        return Dates(self.days[selection], self.month[selection], self.dom[selection])

    @staticmethod
    def where(condition: Bool, a: Dates, b: Dates) -> Dates:
        return Dates(
            np.where(condition, a.days, b.days),
            np.where(condition, a.month, b.month),
            np.where(condition, a.dom, b.dom),
        )


def days_30_360(start: Dates, end: Dates, *, us: bool, end_of_month: Bool) -> I64:
    """30/360 day numbers; ``us`` selects the US rule, otherwise 30E/360."""
    d1, d2 = start.dom, end.dom
    if us:
        february_start = end_of_month & (start.month % 12 == 1) & start.is_month_end
        february_end = february_start & (end.month % 12 == 1) & end.is_month_end
        d1 = np.where(february_start, 30, d1)
        d2 = np.where(february_end | ((d2 == 31) & (d1 >= 30)), 30, d2)
    else:
        d2 = np.minimum(d2, 30)
    return 30 * (end.month - start.month) + d2 - np.minimum(d1, 30)


def _year_position(d: Dates) -> tuple[I64, F64]:
    """Calendar year index and the fraction of that year elapsed."""
    year = d.month // 12
    start = _MONTH_START[year * 12]
    return year, (d.days - start) / (_MONTH_START[year * 12 + 12] - start)


def year_fraction(convention: DayCount, start: Dates, end: Dates, end_of_month: Bool) -> F64:
    """Day-count fraction for every convention except ICMA, which needs the coupon grid."""
    if convention is DayCount.ACT_365F:
        return (end.days - start.days) / 365.0
    if convention is DayCount.ACT_360:
        return (end.days - start.days) / 360.0
    if convention is DayCount.ACT_ACT_ISDA:
        (y1, f1), (y2, f2) = _year_position(start), _year_position(end)
        return (y2 - y1) + (f2 - f1)
    if convention.is_thirty_360:
        us = convention is DayCount.THIRTY_360_US
        return days_30_360(start, end, us=us, end_of_month=end_of_month) / 360.0
    raise ValueError(f"{convention} needs the coupon grid")


@dataclass(frozen=True)
class RollTable:
    """Business-day adjustment precomputed for every day in a range.

    Turning a per-date rule into one array lookup is what keeps holiday handling
    out of the inner loop.
    """

    first_day: int
    adjusted: I64

    @classmethod
    def build(
        cls, calendar: HolidayCalendar, convention: BusinessDayConvention, first: int, last: int
    ) -> RollTable:
        margin = 400  # no market closes for a year; checked below
        lo, hi = first - margin, last + margin
        days = np.arange(lo, hi + 1, dtype=np.int64)
        if convention is BusinessDayConvention.UNADJUSTED:
            return cls(lo, days)
        open_days = ~np.isin((days + 3) % 7, np.array(calendar.weekend))  # 1970-01-01 was a Thursday
        for holiday in calendar.holidays:
            offset = day_number(holiday) - lo
            if 0 <= offset < days.size:
                open_days[offset] = False
        after = np.minimum.accumulate(np.where(open_days, days, hi + 1)[::-1])[::-1]
        before = np.maximum.accumulate(np.where(open_days, days, lo - 1))
        span = slice(margin, margin + last - first + 1)
        if after[span].max() > hi or before[span].min() < lo:
            raise TermSheetError(f"calendar {calendar.name}: no business day within {margin} days")
        if convention is BusinessDayConvention.PRECEDING:
            return cls(lo, before)
        if convention is BusinessDayConvention.FOLLOWING:
            return cls(lo, after)
        rolled = np.minimum(after, hi)
        same_month = Dates.from_days(rolled).month == Dates.from_days(days).month
        return cls(lo, np.where(same_month, rolled, before))

    def __call__(self, days: I64) -> I64:
        return self.adjusted[days - self.first_day]
