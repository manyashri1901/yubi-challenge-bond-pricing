"""What a buyer settling on a given date will actually receive.

A :class:`FlowSet` is the interface between contract conventions and valuation
mathematics: after this point no code knows about calendars, stubs or
ex-coupon rules. The exact pricer and the batch compiler both consume it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from src.errors import MarketDataError, SettlementError, TermSheetError
from src.instruments.schedule import (
    CouponPeriod,
    Schedule,
    accrual_fraction,
    build_schedule,
    grid_coordinate,
)
from src.instruments.termsheet import ExerciseRight, TermSheet
from src.market.curve import DiscountCurve
from src.numeric import HUNDRED, ONE, ZERO, exact


@dataclass(frozen=True, slots=True)
class FlowSet:
    """Remaining cash flows per 100 of principal outstanding at settlement.

    ``tau`` is the time to each flow in yield-compounding periods, the exponent
    in ``P = sum CF_i / (1 + y/m)^tau_i``.
    """

    settlement: date
    compounding: int
    tau: tuple[Decimal, ...]
    amounts: tuple[Decimal, ...]
    pay_dates: tuple[date, ...]
    accrued: Decimal
    outstanding: Decimal  # currency amount


def _period_rate(
    ts: TermSheet, period: CouponPeriod, settlement: date, projection: DiscountCurve | None
) -> Decimal:
    """Annual coupon rate of a period; floating periods reset off the curve.

    A future reset is the simple forward ``(DF(s)/DF(e) - 1) / alpha``. The
    running period must use its published fixing, which no curve can supply.
    """
    terms = ts.floating
    if terms is None:
        return ts.coupon_rate
    if period.accrual_start <= settlement and terms.current_fixing is not None:
        index = terms.current_fixing
    elif period.accrual_start < settlement:
        raise TermSheetError(f"{ts.bond_id}: floating.current_fixing is required for the running period")
    elif projection is None:
        raise MarketDataError(f"{ts.bond_id}: a projection curve is required for a floating-rate note")
    elif not period.fraction:
        return ZERO
    else:
        growth = projection.neg_log_df(period.accrual_end) - projection.neg_log_df(period.accrual_start)
        index = (growth.exp() - ONE) / period.fraction
    return max(index + terms.spread, terms.floor)


def _accrued_fraction(ts: TermSheet, schedule: Schedule, period: CouponPeriod, on: date) -> Decimal:
    """Year fraction earned so far, never more than the period will pay.

    The cap matters for 30/360 and for PERIODIC coupons on ACT bases, where the
    raw count can exceed the nominal period near its end.
    """
    if ts.is_zero_coupon or on <= period.accrual_start:
        return ZERO
    return min(accrual_fraction(ts, schedule.grid, period.accrual_start, on), period.fraction)


@exact
def remaining_flows(
    ts: TermSheet,
    settlement: date,
    *,
    projection: DiscountCurve | None = None,
    workout: ExerciseRight | None = None,
) -> FlowSet:
    """Cash flows a buyer settling on ``settlement`` is entitled to.

    Interest belongs to the buyer only before the ex-coupon date; from then on
    accrued interest is negative, because the seller keeps a coupon that partly
    covers days the buyer owns the bond. ``workout`` truncates the bond at a
    call or put date.
    """
    if settlement < ts.issue_date:
        raise SettlementError(f"{ts.bond_id}: settlement {settlement} is before issue {ts.issue_date}")
    if settlement >= ts.maturity_date:
        raise SettlementError(
            f"{ts.bond_id}: settlement {settlement} is on or after maturity {ts.maturity_date}"
        )
    schedule = build_schedule(ts)
    periods = schedule.periods
    first = next((i for i, p in enumerate(periods) if settlement < p.accrual_end), len(periods))
    paid = SettlementError(f"{ts.bond_id}: every cash flow is already paid by {settlement}")
    if first == len(periods):
        raise paid
    current = periods[first]
    balance = ts.face - sum(schedule.principal[:first], ZERO)
    outstanding = balance - (schedule.principal[first] if settlement >= current.cutoff else ZERO)
    if outstanding <= 0:
        raise paid
    rate = _period_rate(ts, current, settlement, projection)
    accrued = balance * rate * _accrued_fraction(ts, schedule, current, settlement)
    if settlement >= current.ex_date:
        accrued -= balance * rate * current.fraction

    origin = ZERO if ts.is_zero_coupon else grid_coordinate(ts, schedule.grid, settlement)
    per_coupon_period = Decimal(ts.compounding) / ts.grid_frequency

    def exponent(d: date) -> Decimal:
        if ts.is_zero_coupon:
            # Zeros have no coupon grid: time is the bond's own day count.
            return ts.compounding * accrual_fraction(ts, schedule.grid, settlement, d)
        return max(grid_coordinate(ts, schedule.grid, d) - origin, ZERO) * per_coupon_period

    tau: list[Decimal] = []
    amounts: list[Decimal] = []
    pay_dates: list[date] = []

    def add(d: date, pay_date: date, cash: Decimal) -> None:
        if cash:
            tau.append(exponent(d))
            amounts.append(cash * HUNDRED / outstanding)
            pay_dates.append(pay_date)

    for i in range(first, len(periods)):
        period = periods[i]
        if workout is not None and workout.date < period.end:
            break
        rate = _period_rate(ts, period, settlement, projection)
        cash = balance * rate * period.fraction if settlement < period.ex_date else ZERO
        if settlement < period.cutoff:
            cash += schedule.principal[i]
        add(period.end, period.payment_date, cash)
        balance -= schedule.principal[i]

    if workout is not None and balance:
        pay_date = ts.calendar.adjust(workout.date, ts.business_day)
        if min(workout.date, pay_date) <= settlement:
            raise SettlementError(f"{ts.bond_id}: workout date {workout.date} is not after settlement")
        cash = balance * workout.price / HUNDRED
        if workout.date > period.start:  # redeemed mid-period: accrued interest is paid too
            rate = _period_rate(ts, period, settlement, projection)
            cash += balance * rate * _accrued_fraction(ts, schedule, period, workout.date)
        add(workout.date, pay_date, cash)

    if not tau:  # e.g. the last two payments both rolled back to this date
        raise paid
    return FlowSet(
        settlement, ts.compounding, tuple(tau), tuple(amounts), tuple(pay_dates),
        accrued * HUNDRED / outstanding, outstanding,
    )
