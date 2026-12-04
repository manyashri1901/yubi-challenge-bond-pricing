"""Turn bonds into :class:`~src.batch.kernel.Block` arrays.

Two routes lead to the same block format:

* plain bonds (fixed or zero coupon, bullet, at most a short first period) have
  their schedules generated for whole arrays at once;
* everything else (amortising, floating, other stubs, ex-coupon, ...) goes
  through the exact engine's ``remaining_flows`` and is then packed.

Compilation is the expensive part and does not depend on prices or yields, so a
compiled portfolio is the schedule cache for any number of revaluations.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import IntEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.batch.calendar_math import (
    F64, I64, MAX_DAY, MIN_DAY, Bool, Dates, RollTable, day_number, days_30_360, year_fraction,
)
from src.batch.kernel import Block, active_counts
from src.conventions.calendars import WEEKENDS_ONLY, BusinessDayConvention, HolidayCalendar
from src.conventions.daycount import DayCount
from src.errors import TermSheetError
from src.instruments.termsheet import CouponBasis, Frequency, StubRule, TermSheet
from src.pricing.flows import FlowSet

BLOCK_SIZE = 4096  # bonds per block: long enough to hide call overhead, small enough for cache

DAY_COUNTS = tuple(DayCount)
BUSINESS_DAYS = tuple(BusinessDayConvention)


class Status(IntEnum):
    """Why a row has no result. Anything but OK comes with NaN outputs."""

    OK = 0
    BAD_TERMS = 1
    BAD_SETTLEMENT = 2
    BAD_QUOTE = 3
    NO_SOLUTION = 4


@dataclass(frozen=True)
class BondColumns:
    """Struct-of-arrays input for plain bonds; one entry per bond.

    ``day_count`` and ``business_day`` index DAY_COUNTS and BUSINESS_DAYS;
    ``compounding`` is the yield frequency; ``periodic`` selects CouponBasis.
    """

    issue: np.ndarray  # datetime64[D]
    maturity: np.ndarray  # datetime64[D]
    coupon_rate: F64
    frequency: I64  # 0 for zero-coupon
    day_count: I64
    compounding: I64
    periodic: Bool
    end_of_month: Bool
    business_day: I64
    calendar: HolidayCalendar = WEEKENDS_ONLY

    def __post_init__(self) -> None:
        dtypes: dict[str, Any] = {
            "issue": "datetime64[D]", "maturity": "datetime64[D]", "coupon_rate": np.float64,
            "periodic": np.bool_, "end_of_month": np.bool_,
        }
        size = np.asarray(self.issue).size
        for name in self.array_names():
            array = np.asarray(getattr(self, name), dtype=dtypes.get(name, np.int64))
            if array.shape != (size,):
                raise TermSheetError(f"column {name}: expected {size} values, got shape {array.shape}")
            object.__setattr__(self, name, array)

    @staticmethod
    def array_names() -> tuple[str, ...]:
        return (
            "issue", "maturity", "coupon_rate", "frequency", "day_count", "compounding",
            "periodic", "end_of_month", "business_day",
        )

    def __len__(self) -> int:
        return int(self.issue.size)

    def term_sheet(self, i: int) -> TermSheet:
        """Row ``i`` as a term sheet, for rows that need the exact route."""
        return TermSheet(
            bond_id=f"row {i}", issue_date=self.issue[i].item(), maturity_date=self.maturity[i].item(),
            coupon_rate=Decimal(repr(float(self.coupon_rate[i]))), frequency=Frequency(int(self.frequency[i])),
            day_count=DAY_COUNTS[self.day_count[i]], yield_frequency=int(self.compounding[i]),
            coupon_basis=CouponBasis.PERIODIC if self.periodic[i] else CouponBasis.DAY_COUNT,
            end_of_month=bool(self.end_of_month[i]), business_day=BUSINESS_DAYS[self.business_day[i]],
            calendar=self.calendar,
        )


def is_plain(ts: TermSheet) -> bool:
    """Can the vectorised schedule generator handle this bond? (Options do not matter here.)"""
    return (
        ts.amortization is None and ts.floating is None
        and ts.stub in (None, StubRule.SHORT_FIRST)
        and ts.first_coupon_date is None and ts.last_coupon_date is None
        and not ts.adjust_accrual and ts.ex_coupon_days == 0
        and ts.compounding == ts.grid_frequency
    )


def columns_from_term_sheets(sheets: Sequence[TermSheet]) -> BondColumns:
    """Columns for plain term sheets that share one calendar."""
    day_codes = {d: i for i, d in enumerate(DAY_COUNTS)}
    roll_codes = {b: i for i, b in enumerate(BUSINESS_DAYS)}

    def column(get: Callable[[TermSheet], Any], dtype: Any) -> np.ndarray:
        return np.array([get(t) for t in sheets], dtype=dtype)

    return BondColumns(
        issue=column(lambda t: t.issue_date, "datetime64[D]"),
        maturity=column(lambda t: t.maturity_date, "datetime64[D]"),
        coupon_rate=column(lambda t: t.coupon_rate, np.float64),
        frequency=column(lambda t: t.frequency, np.int64),
        day_count=column(lambda t: day_codes[t.day_count], np.int64),
        compounding=column(lambda t: t.compounding, np.int64),
        periodic=column(lambda t: t.resolved_coupon_basis is CouponBasis.PERIODIC, np.bool_),
        end_of_month=column(lambda t: t.end_of_month, np.bool_),
        business_day=column(lambda t: roll_codes[t.business_day], np.int64),
        calendar=sheets[0].calendar,
    )


def validate_columns(cols: BondColumns, settlement: int) -> I64:
    """Status per row; the same rules TermSheet and remaining_flows enforce."""
    issue, maturity = cols.issue.astype(np.int64), cols.maturity.astype(np.int64)
    frequency, compounding = cols.frequency, cols.compounding
    valid = (
        (issue >= MIN_DAY) & (maturity < MAX_DAY) & (issue < maturity)  # NaT is the minimum integer
        & (cols.coupon_rate >= 0) & (cols.coupon_rate <= 1)  # False for NaN
        & np.isin(frequency, [int(f) for f in Frequency]) & np.isin(compounding, (1, 2, 4, 12))
        & ((frequency > 0) | (cols.coupon_rate == 0))
        & (cols.day_count >= 0) & (cols.day_count < len(DAY_COUNTS))
        & (cols.business_day >= 0) & (cols.business_day < len(BUSINESS_DAYS))
    )
    status = np.where(valid, int(Status.OK), int(Status.BAD_TERMS))
    outside = (settlement < issue) | (settlement >= maturity)
    return np.where(valid & outside, int(Status.BAD_SETTLEMENT), status)


@dataclass(frozen=True)
class _Plan:
    """Per-row facts needed to lay out coupon dates, all counted back from maturity."""

    rows: I64  # positions in the input columns
    maturity: Dates
    sticky: Bool  # month-end maturity under the end-of-month rule
    step: I64  # months per grid cell
    grid_frequency: I64
    count: I64  # grid dates in (settlement, maturity]
    zero: Bool
    periodic: Bool

    def grid_date(self, back: I64) -> Dates:
        """The grid date ``back`` periods before maturity."""
        return self.maturity.shift(-back * self.step, self.sticky)

    def take(self, pick: slice | I64) -> _Plan:
        return _Plan(
            self.rows[pick], self.maturity.take(pick), self.sticky[pick], self.step[pick],
            self.grid_frequency[pick], self.count[pick], self.zero[pick], self.periodic[pick],
        )


def _plan(cols: BondColumns, rows: I64, settle: int) -> _Plan:
    frequency = cols.frequency[rows]
    grid_frequency = np.where(frequency > 0, frequency, cols.compounding[rows])
    step = 12 // grid_frequency
    maturity = Dates.from_days(cols.maturity[rows].astype(np.int64))
    sticky = cols.end_of_month[rows] & maturity.is_month_end
    # Estimate the count from whole months, then correct by at most one, because
    # only the day of the month can move the boundary.
    settle_month = Dates.from_days(np.array([settle])).month[0]
    count = (maturity.month - settle_month) // step
    count += maturity.shift(-count * step, sticky).days > settle
    # ICMA coupons on a regular grid are rate/frequency under either basis.
    icma = cols.day_count[rows] == DAY_COUNTS.index(DayCount.ACT_ACT_ICMA)
    return _Plan(
        rows, maturity, sticky, step, grid_frequency, count, frequency == 0, cols.periodic[rows] | icma
    )


def compile_columns(
    cols: BondColumns, rows: I64, settlement: date, *, with_dates: bool
) -> tuple[list[Block], I64]:
    """Compile valid rows. Returns blocks and the rows that need the exact route.

    Rows are grouped so that each block has a single day count and coupon basis;
    the date arithmetic inside a block is then branch-free.
    """
    if not rows.size:
        return [], rows
    settle = day_number(settlement)
    plan = _plan(cols, rows, settle)
    codes = cols.business_day[rows]
    last = int(plan.maturity.days.max())
    tables = {
        int(code): RollTable.build(cols.calendar, BUSINESS_DAYS[code], settle, last)
        for code in np.unique(codes)
    }

    # The exact route handles a payment rolled back to or before settlement
    # (already made) and yields compounded at another frequency than the coupon.
    next_payment = np.where(plan.zero, plan.maturity.days, plan.grid_date(plan.count - 1).days)
    irregular = ~plan.zero & (plan.grid_frequency != cols.compounding[rows])
    for code, table in tables.items():
        mine = codes == code
        irregular[mine] |= table(next_payment[mine]) <= settle

    flows = np.where(plan.zero, 1, plan.count)
    group = cols.day_count[rows] * 4 + plan.periodic * 2 + plan.zero
    order = np.lexsort((-flows, group))
    order = order[~irregular[order]]
    starts = np.flatnonzero(np.diff(group[order], prepend=-1))
    pieces = [
        order[i : min(i + BLOCK_SIZE, end)]
        for begin, end in zip(starts, [*starts[1:], order.size])
        for i in range(begin, end, BLOCK_SIZE)
    ]
    blocks = [_build_block(cols, plan.take(piece), settle, tables if with_dates else None) for piece in pieces]
    return merge_small_blocks(blocks), rows[irregular]


def _build_block(cols: BondColumns, plan: _Plan, settle: int, tables: dict[int, RollTable] | None) -> Block:
    """One block of bonds sharing day count, coupon basis and zero/coupon type."""
    convention = DAY_COUNTS[cols.day_count[plan.rows[0]]]
    eom = cols.end_of_month[plan.rows]
    f = plan.grid_frequency
    at = Dates.from_days(np.full(plan.rows.size, settle, dtype=np.int64))
    cell_start, cell_end = plan.grid_date(plan.count), plan.grid_date(plan.count - 1)
    cell_days = cell_end.days - cell_start.days
    if convention.is_thirty_360:
        us = convention is DayCount.THIRTY_360_US
        elapsed = days_30_360(cell_start, at, us=us, end_of_month=eom) * f / 360.0
        to_next = 1.0 - np.minimum(elapsed, 1.0)
    else:
        to_next = (cell_end.days - settle) / cell_days

    if plan.zero[0]:
        lengths = np.ones_like(f)
        if convention is DayCount.ACT_ACT_ICMA:
            first_tau = (plan.count - 1) + to_next
        else:
            first_tau = f * year_fraction(convention, at, plan.maturity, eom)
        accrued = np.zeros(f.size)
        cash: F64 = np.full((1, f.size), 100.0)
    else:
        lengths = plan.count
        first_tau = to_next
        coupon = 100.0 * cols.coupon_rate[plan.rows]
        # The running period is a grid cell, or a short stub that starts at issue.
        issue = Dates.from_days(cols.issue[plan.rows].astype(np.int64))
        stub = issue.days > cell_start.days
        begin = Dates.where(stub, issue, cell_start)
        if convention is DayCount.ACT_ACT_ICMA:
            whole = (cell_end.days - begin.days) / (f * cell_days)
            earned = (settle - begin.days) / (f * cell_days)
        else:
            whole = year_fraction(convention, begin, cell_end, eom)
            earned = year_fraction(convention, begin, at, eom)
        if plan.periodic[0]:
            whole = np.where(stub, whole, 1.0 / f)
        accrued = coupon * np.minimum(earned, whole)
        cash = _coupon_matrix(plan, convention, eom, coupon, whole)
        cash[lengths - 1, np.arange(f.size)] += 100.0

    return Block(
        rows=plan.rows, lengths=lengths, active=active_counts(lengths), cash=cash,
        first_tau=first_tau, tau=None, last_tau=first_tau + (lengths - 1), accrued=accrued,
        compounding=f.astype(np.float64),
        pay_days=None if tables is None else _payment_days(cols, plan, lengths, tables),
    )


def _coupon_matrix(plan: _Plan, convention: DayCount, eom: Bool, coupon: F64, first_fraction: F64) -> F64:
    """Coupon amounts, shape (flows, bonds); cells past a bond's maturity stay 0."""
    active = active_counts(plan.count)
    cash = np.zeros((len(active), coupon.size))
    cash[0] = coupon * first_fraction
    if plan.periodic[0]:
        level = coupon / plan.grid_frequency
        for j in range(1, len(active)):
            cash[j, : active[j]] = level[: active[j]]
        return cash
    previous = plan.grid_date(plan.count - 1)
    for j in range(1, len(active)):
        live = slice(active[j])
        part = plan.take(live)
        current = part.grid_date(part.count - 1 - j)
        cash[j, live] = coupon[live] * year_fraction(convention, previous.take(live), current, eom[live])
        previous = current
    return cash


def _payment_days(
    cols: BondColumns, plan: _Plan, lengths: I64, tables: dict[int, RollTable]
) -> NDArray[np.int32]:
    """Business-day adjusted payment day numbers, shape (flows, bonds)."""
    active = active_counts(lengths)
    codes = cols.business_day[plan.rows]
    masks = [(table, codes == code) for code, table in tables.items()]
    pay = np.zeros((len(active), lengths.size), dtype=np.int32)
    for j, k in enumerate(active):
        part = plan.take(slice(k))
        days = part.grid_date(lengths[:k] - 1 - j).days
        for table, mask in masks:
            pay[j, :k][mask[:k]] = table(days[mask[:k]])
    return pay


def merge_small_blocks(blocks: list[Block]) -> list[Block]:
    """Combine regular blocks that are less than half full.

    The compiler needs one convention per block but the kernel does not, and its
    cost per block is mostly fixed. Without this, a book of 1,000 bonds spread
    over two dozen conventions costs almost as much as one of 10,000.
    """
    full = [b for b in blocks if 2 * b.rows.size >= BLOCK_SIZE]
    group: list[Block] = []
    for block in (b for b in blocks if 2 * b.rows.size < BLOCK_SIZE):
        if sum(b.rows.size for b in group) + block.rows.size > BLOCK_SIZE:
            full.append(_merge(group))
            group = []
        group.append(block)
    return [*full, _merge(group)] if group else full


def _merge(blocks: list[Block]) -> Block:
    if len(blocks) == 1:
        return blocks[0]
    lengths = np.concatenate([b.lengths for b in blocks])
    order = np.argsort(-lengths, kind="stable")
    width = int(lengths.max())

    def stack(parts: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((width, lengths.size), dtype=parts[0].dtype)
        start = 0
        for part in parts:
            out[: part.shape[0], start : start + part.shape[1]] = part
            start += part.shape[1]
        return out[:, order]

    def join(name: str) -> np.ndarray:
        return np.concatenate([getattr(b, name) for b in blocks])[order]

    lengths = lengths[order]
    payments = [b.pay_days for b in blocks if b.pay_days is not None]
    return Block(
        rows=join("rows"), lengths=lengths, active=active_counts(lengths), cash=stack([b.cash for b in blocks]),
        first_tau=join("first_tau"), tau=None, last_tau=join("last_tau"), accrued=join("accrued"),
        compounding=join("compounding"), pay_days=stack(payments) if payments else None,
    )


def pack_flow_sets(rows: Sequence[int], flow_sets: Sequence[FlowSet]) -> list[Block]:
    """Pack exact-engine cash flows into general (arbitrary exponent) blocks."""
    order = sorted(range(len(rows)), key=lambda i: -len(flow_sets[i].tau))
    blocks = []
    for begin in range(0, len(order), BLOCK_SIZE):
        chosen = [flow_sets[i] for i in order[begin : begin + BLOCK_SIZE]]
        width, size = len(chosen[0].tau), len(chosen)
        cash, tau = np.zeros((width, size)), np.zeros((width, size))
        pay = np.zeros((width, size), dtype=np.int32)
        for i, flows in enumerate(chosen):
            n = len(flows.tau)
            cash[:n, i] = [float(a) for a in flows.amounts]
            tau[:n, i] = [float(t) for t in flows.tau]
            pay[:n, i] = [day_number(d) for d in flows.pay_dates]
        lengths = np.array([len(flows.tau) for flows in chosen])
        blocks.append(Block(
            rows=np.array([rows[i] for i in order[begin : begin + BLOCK_SIZE]], dtype=np.int64),
            lengths=lengths, active=active_counts(lengths),
            cash=cash, first_tau=tau[0], tau=tau, last_tau=tau[lengths - 1, np.arange(size)],
            accrued=np.array([float(flows.accrued) for flows in chosen]),
            compounding=np.array([flows.compounding for flows in chosen], dtype=np.float64),
            pay_days=pay,
        ))
    return blocks
