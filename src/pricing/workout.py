"""Yield-to-worst for bonds with call and put schedules.

This is the deterministic market convention: value each possible redemption
date as if it were certain. It is not an option model; an OAS would need a rate
volatility input that the problem does not supply.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from src.instruments.schedule import build_schedule
from src.instruments.termsheet import CallStyle, ExerciseRight, TermSheet
from src.market.curve import DiscountCurve
from src.numeric import HUNDRED, ONE, exact, publish
from src.pricing.engine import dirty_from_clean
from src.pricing.flows import remaining_flows
from src.pricing.solver import solve_rate


@dataclass(frozen=True, slots=True)
class Workout:
    """A possible redemption: ``kind`` is CALL, PUT or MATURITY."""

    kind: str
    right: ExerciseRight


@dataclass(frozen=True, slots=True)
class WorkoutYield:
    """Yield if the bond is redeemed on ``date`` at ``price``."""

    kind: str
    date: date
    price: Decimal
    ytm: Decimal | float  # float when produced by the batch path


def candidate_workouts(ts: TermSheet, settlement: date) -> list[Workout]:
    """Redemption dates to test, maturity last.

    An AMERICAN call is continuously exercisable from each listed date. Between
    coupon dates the price is constant and yield is monotone in the date, so it
    is enough to test the window start and the coupon dates inside the window.
    """
    schedule = build_schedule(ts)
    calls = {c.date: c.price for c in ts.calls}
    if ts.call_style is CallStyle.AMERICAN:
        ends = [*(c.date for c in ts.calls[1:]), ts.maturity_date]
        for call, window_end in zip(ts.calls, ends):
            for period in schedule.periods:
                if call.date < period.end < window_end:
                    calls[period.end] = call.price
    found = [Workout("CALL", ExerciseRight(d, p)) for d, p in sorted(calls.items())]
    found += [Workout("PUT", right) for right in ts.puts]

    def usable(w: Workout) -> bool:
        if min(w.right.date, ts.calendar.adjust(w.right.date, ts.business_day)) <= settlement:
            return False
        # Inside an ex-coupon window the running coupon is already assigned to
        # the seller, so a redemption before that coupon date is not quotable.
        return not any(
            p.ex_date <= settlement < p.accrual_end and w.right.date < p.end for p in schedule.periods
        )

    return [w for w in found if usable(w)] + [Workout("MATURITY", ExerciseRight(ts.maturity_date))]


def worst_of(options: Sequence[WorkoutYield]) -> WorkoutYield:
    """Outcome under optimal exercise by both sides.

    The holder commits to a put date (or maturity); the issuer may call first.
    The holder gets max over plans of min(plan, every earlier call). Without
    puts this is ordinary yield-to-worst; without calls, the best put.
    """
    plans = [o for o in options if o.kind != "CALL"]
    calls = [o for o in options if o.kind == "CALL"]

    def outcome(plan: WorkoutYield) -> WorkoutYield:
        return min([plan, *(c for c in calls if c.date <= plan.date)], key=lambda o: (o.ytm, o.date))

    return max((outcome(p) for p in plans), key=lambda o: o.ytm)


@exact
def yield_to_worst(
    ts: TermSheet, settlement: date, clean_price: object, *, projection: DiscountCurve | None = None
) -> tuple[WorkoutYield, list[WorkoutYield]]:
    """Worst outcome and the full list of workout yields at a clean price."""
    dirty = dirty_from_clean(clean_price, remaining_flows(ts, settlement, projection=projection))
    options = []
    for w in candidate_workouts(ts, settlement):
        right = None if w.kind == "MATURITY" else w.right
        flows = remaining_flows(ts, settlement, projection=projection, workout=right)
        x = solve_rate(flows.tau, flows.amounts, dirty)
        ytm = publish(flows.compounding * (x.exp() - ONE))
        options.append(WorkoutYield(w.kind, w.right.date, right.price if right else HUNDRED, ytm))
    return worst_of(options), options
