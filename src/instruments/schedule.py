"""Coupon schedule generation.

Everything hangs off a :class:`RollGrid`: the infinite, evenly spaced sequence
of notional coupon dates obtained by shifting one anchor date. Regular periods
are cells of the grid and stubs are pieces of cells, so day-count fractions and
yield exponents for irregular periods need no special cases.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from functools import lru_cache

from src.conventions.dates import add_months
from src.conventions.daycount import DayCount, days_30_360_us, days_30e_360, year_fraction
from src.errors import TermSheetError
from src.instruments.termsheet import AmortizationKind, CouponBasis, StubRule, TermSheet
from src.numeric import ONE, ZERO, exact

PRINCIPAL_QUANTUM = Decimal("1e-10")  # instalments are exact at this scale, so they sum to face


@dataclass(frozen=True, slots=True)
class RollGrid:
    """Notional coupon dates ``date_at(k) = anchor + k * step_months``."""

    anchor: date
    step_months: int
    end_of_month: bool

    def date_at(self, k: int) -> date:
        return add_months(self.anchor, k * self.step_months, end_of_month=self.end_of_month)

    def cell(self, d: date) -> int:
        """Index k with ``date_at(k) <= d < date_at(k + 1)``."""
        months = (d.year - self.anchor.year) * 12 + d.month - self.anchor.month
        k = months // self.step_months
        while self.date_at(k) > d:
            k -= 1
        while self.date_at(k + 1) <= d:
            k += 1
        return k

    def contains(self, d: date) -> bool:
        return self.date_at(self.cell(d)) == d

    def covering(self, start: date, end: date) -> list[date]:
        """Consecutive grid dates spanning ``[start, end]``."""
        k = self.cell(start)
        dates = [self.date_at(k)]
        while dates[-1] < end or len(dates) < 2:
            k += 1
            dates.append(self.date_at(k))
        return dates


@dataclass(frozen=True, slots=True)
class CouponPeriod:
    """One accrual period. ``end`` is the unadjusted coupon date."""

    start: date
    end: date
    accrual_start: date
    accrual_end: date
    payment_date: date
    ex_date: date  # a buyer settling on or after this date does not get the coupon
    fraction: Decimal  # year fraction the coupon is paid on
    regular: bool

    @property
    def cutoff(self) -> date:
        """Principal due in this period belongs to holders settling before this date."""
        return min(self.accrual_end, self.payment_date)


@dataclass(frozen=True, slots=True)
class Schedule:
    """Periods plus principal repaid at the end of each (sums exactly to face)."""

    grid: RollGrid
    periods: tuple[CouponPeriod, ...]
    principal: tuple[Decimal, ...]


def _choose_grid(ts: TermSheet) -> RollGrid:
    step = 12 // ts.grid_frequency
    if ts.last_coupon_date is not None:
        anchor = ts.last_coupon_date
    elif ts.stub in (StubRule.SHORT_LAST, StubRule.LONG_LAST):
        anchor = ts.issue_date
    else:
        anchor = ts.maturity_date
    grid = RollGrid(anchor, step, ts.end_of_month)
    first = ts.first_coupon_date
    if first is not None and not grid.contains(first):
        if ts.last_coupon_date is not None:
            raise TermSheetError(
                f"{ts.bond_id}: first_coupon_date {first} and last_coupon_date {ts.last_coupon_date} "
                f"are not a whole number of coupon periods apart"
            )
        # First coupon off the maturity grid implies an irregular last period.
        grid = RollGrid(first, step, ts.end_of_month)
    return grid


def _boundaries(ts: TermSheet, grid: RollGrid) -> list[date]:
    """Unadjusted period boundaries from issue to maturity."""
    if ts.is_zero_coupon:
        return [ts.issue_date, ts.maturity_date]
    interior = []
    k = grid.cell(ts.issue_date) + 1
    while (d := grid.date_at(k)) < ts.maturity_date:
        interior.append(d)
        k += 1
    if ts.first_coupon_date is not None:
        interior = [d for d in interior if d >= ts.first_coupon_date]
    if ts.last_coupon_date is not None:
        interior = [d for d in interior if d <= ts.last_coupon_date]
    if interior and ts.stub is StubRule.LONG_FIRST and not grid.contains(ts.issue_date):
        interior.pop(0)
    if interior and ts.stub is StubRule.LONG_LAST and not grid.contains(ts.maturity_date):
        interior.pop()
    return [ts.issue_date, *interior, ts.maturity_date]


def accrual_fraction(ts: TermSheet, grid: RollGrid, start: date, end: date) -> Decimal:
    """Year fraction under the bond's own day count."""
    quasi = grid.covering(start, end) if ts.day_count is DayCount.ACT_ACT_ICMA else None
    return year_fraction(
        ts.day_count, start, end,
        end_of_month=ts.end_of_month, quasi_dates=quasi, frequency=ts.grid_frequency,
    )


@exact
def grid_coordinate(ts: TermSheet, grid: RollGrid, d: date) -> Decimal:
    """Position of ``d`` measured in coupon periods; whole numbers on grid dates.

    Differences of coordinates are the exponents of the street-convention yield
    formula. The fraction inside a cell follows the bond's basis (30/360 days or
    actual days), as the SIFMA/ICMA formulas prescribe.
    """
    k = grid.cell(d)
    lo = grid.date_at(k)
    if ts.day_count.is_thirty_360:
        if ts.day_count is DayCount.THIRTY_E_360:
            days = days_30e_360(lo, d)
        else:
            days = days_30_360_us(lo, d, end_of_month=ts.end_of_month)
        return k + min(Decimal(days * ts.grid_frequency) / 360, ONE)
    return k + Decimal((d - lo).days) / (grid.date_at(k + 1) - lo).days


def _build_period(ts: TermSheet, grid: RollGrid, start: date, end: date) -> CouponPeriod:
    cal, bdc = ts.calendar, ts.business_day
    payment = cal.adjust(end, bdc)
    acc_start, acc_end = start, end
    if ts.adjust_accrual:
        acc_start = start if start == ts.issue_date else max(cal.adjust(start, bdc), ts.issue_date)
        acc_end = max(payment, acc_start)
    regular = (
        not ts.is_zero_coupon and grid.contains(start) and grid.date_at(grid.cell(start) + 1) == end
    )
    if ts.is_zero_coupon:
        fraction = ZERO
    elif regular and ts.resolved_coupon_basis is CouponBasis.PERIODIC:
        fraction = ONE / ts.grid_frequency
    else:
        fraction = accrual_fraction(ts, grid, acc_start, acc_end)
    if ts.ex_coupon_days and ts.ex_coupon_business_days:
        ex_date = cal.add_business_days(acc_end, -ts.ex_coupon_days)
    else:
        ex_date = acc_end - timedelta(days=ts.ex_coupon_days)
    return CouponPeriod(
        start=start, end=end, accrual_start=acc_start, accrual_end=acc_end, payment_date=payment,
        ex_date=min(ex_date, payment), fraction=fraction, regular=regular,
    )


def _principal_profile(ts: TermSheet, periods: tuple[CouponPeriod, ...]) -> tuple[Decimal, ...]:
    """Principal repaid per period.

    The last instalment is the remainder, so the sum equals face exactly
    whatever rounding the earlier instalments needed.
    """
    n = len(periods)
    amort = ts.amortization
    paid = [ZERO] * n
    if amort is None:
        pass
    elif amort.kind is AmortizationKind.CUSTOM:
        position = {p.end: i for i, p in enumerate(periods)}
        for when, amount in amort.instalments:
            if when not in position:
                raise TermSheetError(f"{ts.bond_id}: instalment date {when} is not a coupon date")
            if amount <= 0 or paid[position[when]]:
                raise TermSheetError(f"{ts.bond_id}: instalments must be positive with distinct dates")
            paid[position[when]] = amount
        if sum(paid) > ts.face or (paid[-1] and sum(paid) != ts.face):
            raise TermSheetError(
                f"{ts.bond_id}: instalments must not exceed, or disagree with, face {ts.face}"
            )
    elif amort.kind is AmortizationKind.LINEAR or ts.coupon_rate == 0:
        paid = [(ts.face / n).quantize(PRINCIPAL_QUANTUM)] * n
    else:  # level payment A = F * r / (1 - (1 + r)^-n); principal = A - interest
        r = ts.coupon_rate / ts.grid_frequency
        level = ts.face * r / (ONE - (ONE + r) ** -n)
        outstanding = ts.face
        for i, period in enumerate(periods):
            interest = outstanding * ts.coupon_rate * period.fraction
            paid[i] = min(max(level - interest, ZERO), outstanding).quantize(PRINCIPAL_QUANTUM)
            outstanding -= paid[i]
    paid[-1] = ts.face - sum(paid[:-1], ZERO)
    if paid[-1] < 0:
        raise TermSheetError(f"{ts.bond_id}: face is too small to amortise over {n} periods")
    return tuple(paid)


@lru_cache(maxsize=65_536)
@exact
def build_schedule(ts: TermSheet) -> Schedule:
    """Generate the full schedule. Cached: term sheets are immutable."""
    grid = _choose_grid(ts)
    bounds = _boundaries(ts, grid)
    periods = tuple(_build_period(ts, grid, a, b) for a, b in zip(bounds, bounds[1:]))
    return Schedule(grid, periods, _principal_profile(ts, periods))
