"""Batch API: compile a portfolio once, then revalue it at array speed."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import date

import numpy as np

from src.batch import fpmath
from src.batch.calendar_math import F64, I64, civil_date, day_number
from src.batch.compiler import (
    BondColumns, Status, columns_from_term_sheets, compile_columns, is_plain, pack_flow_sets,
    validate_columns,
)
from src.batch.kernel import Block, general_moments, solve, undiscounted_moments
from src.errors import BondEngineError, QuoteError, SettlementError
from src.instruments.termsheet import TermSheet
from src.market.curve import DiscountCurve
from src.market.snapshot import MarketSnapshot
from src.numeric import MAX_PRICE, MIN_PRICE
from src.pricing.flows import FlowSet, remaining_flows
from src.pricing.solver import X_MAX, X_MIN
from src.pricing.workout import WorkoutYield, candidate_workouts, worst_of


@dataclass(frozen=True)
class BatchResult:
    """Column-wise results, aligned with the input order.

    Rows with ``status != 0`` hold NaN everywhere and are explained in
    ``messages``; rows with status 0 are always finite, except that yield
    measures are NaN for a curve-priced bond that has no yield.
    """

    clean_price: F64
    accrued_interest: F64
    dirty_price: F64
    ytm: F64
    macaulay_duration: F64
    modified_duration: F64
    convexity: F64
    dv01: F64
    z_spread: F64
    spread_duration: F64
    status: I64
    messages: dict[int, str] = field(default_factory=dict)

    @classmethod
    def empty(cls, status: I64, messages: dict[int, str]) -> BatchResult:
        numbers = {name: np.full(status.size, np.nan) for name in cls.value_names()}
        return cls(**numbers, status=status.copy(), messages=dict(messages))

    @staticmethod
    def value_names() -> tuple[str, ...]:
        return tuple(f.name for f in fields(BatchResult) if f.name not in ("status", "messages"))


def quote_column(values: object, size: int, name: str) -> F64:
    """One float per bond from a scalar or a sequence of matching length."""
    try:
        return np.broadcast_to(np.asarray(values, dtype=np.float64), (size,))
    except (TypeError, ValueError):
        raise QuoteError(f"{name}: expected a number or {size} numbers") from None


def _price_in_range(dirty: F64) -> np.ndarray:
    return (dirty >= float(MIN_PRICE)) & (dirty <= float(MAX_PRICE))  # False for NaN


class CompiledPortfolio:
    """Schedules of a portfolio at one settlement date, ready for repeated pricing.

    With ``strict`` (the default) any bad row raises; otherwise it is flagged in
    the result and the remaining rows are still priced.
    """

    def __init__(
        self, size: int, settlement: date, blocks: list[Block], status: I64,
        messages: dict[int, str], *, strict: bool, currencies: frozenset[str] = frozenset(),
    ) -> None:
        self.size = size
        self.settlement = settlement
        self.blocks = blocks
        self.status = status
        self.messages = messages
        self.strict = strict
        self.currencies = currencies  # empty for column input, which carries none
        self._raise_if_strict(status, messages)

    # -- construction -------------------------------------------------------

    @classmethod
    def from_columns(
        cls, cols: BondColumns, settlement: date, *,
        with_dates: bool = True, strict: bool = True,
    ) -> CompiledPortfolio:
        """Compile plain bonds given as arrays. ``with_dates=False`` skips payment
        dates, which yield-based pricing does not need."""
        status = validate_columns(cols, day_number(settlement))
        rows = np.flatnonzero(status == Status.OK)
        blocks, exact_rows = compile_columns(cols, rows, settlement, with_dates=with_dates)
        messages: dict[int, str] = {}
        sheets = {int(i): cols.term_sheet(int(i)) for i in exact_rows}
        blocks += _compile_exactly(sheets, settlement, None, status, messages)
        return cls(len(cols), settlement, blocks, status, messages, strict=strict)

    @classmethod
    def from_term_sheets(
        cls, sheets: Sequence[TermSheet], settlement: date, *,
        projection: DiscountCurve | None = None, strict: bool = True,
    ) -> CompiledPortfolio:
        """Compile any mix of bonds; floating-rate notes need a projection curve."""
        status = np.zeros(len(sheets), dtype=np.int64)
        messages: dict[int, str] = {}
        by_calendar: dict[object, list[int]] = {}
        exact: dict[int, TermSheet] = {}
        for i, ts in enumerate(sheets):
            if is_plain(ts):
                by_calendar.setdefault(ts.calendar, []).append(i)
            else:
                exact[i] = ts
        blocks: list[Block] = []
        for positions in by_calendar.values():
            index = np.array(positions, dtype=np.int64)
            cols = columns_from_term_sheets([sheets[i] for i in positions])
            local_status = validate_columns(cols, day_number(settlement))
            status[index] = local_status
            good = np.flatnonzero(local_status == Status.OK)
            compiled, exact_rows = compile_columns(cols, good, settlement, with_dates=True)
            blocks += [_relabel(b, index) for b in compiled]
            exact |= {positions[i]: sheets[positions[i]] for i in exact_rows}
        blocks += _compile_exactly(exact, settlement, projection, status, messages)
        currencies = frozenset(ts.currency for ts in sheets)
        return cls(len(sheets), settlement, blocks, status, messages, strict=strict, currencies=currencies)

    # -- valuation ----------------------------------------------------------

    def price_from_yield(self, ytm: object) -> BatchResult:
        """Prices and risk from yields (scalar or one per bond)."""
        quotes = quote_column(ytm, self.size, "yield")

        def run(block: Block, out: BatchResult) -> None:
            y = quotes[block.rows]
            growth = 1.0 + y / block.compounding
            valid = growth > 0.0
            x = fpmath.log1p(np.where(valid, y, 0.0) / block.compounding)
            valid &= (x >= X_MIN) & (x <= X_MAX)
            x = np.where(valid, x, 0.0)
            dirty = self._fill_yield_measures(block, out, x, y)
            self._fill_prices(block, out, dirty, dirty - block.accrued)
            valid &= _price_in_range(dirty)
            self._flag(block.rows, ~valid, Status.BAD_QUOTE, out)

        return self._run(run)

    def yield_from_price(self, clean_price: object) -> BatchResult:
        """Yields and risk from clean prices."""
        quotes = quote_column(clean_price, self.size, "clean price")

        def run(block: Block, out: BatchResult) -> None:
            clean, dirty, valid = self._market_price(block, quotes)
            x, solved = block.solve(dirty)
            self._fill_yield_measures(block, out, x, None)
            self._fill_prices(block, out, dirty, clean)
            self._flag(block.rows, ~solved, Status.NO_SOLUTION, out)
            self._flag(block.rows, ~valid, Status.BAD_QUOTE, out)

        return self._run(run)

    def price_from_curve(
        self, market: MarketSnapshot, spread: object | None = None, *, with_yield: bool = True
    ) -> BatchResult:
        """Discount on the curve plus a spread; ``with_yield`` also solves the implied YTM."""
        discount = self._discount_table(market)
        spreads = quote_column(float(market.credit_spread) if spread is None else spread, self.size, "spread")

        def run(block: Block, out: BatchResult) -> None:
            s = spreads[block.rows]
            valid = np.abs(s) < 1.0
            values, years = discount(block)
            m0, m1 = general_moments(values, years, block.active, np.where(valid, s, 0.0), 1)
            valid &= _price_in_range(m0)
            if with_yield:
                x, solved = block.solve(np.where(valid, m0, 100.0))
                self._fill_yield_measures(block, out, x, None)
                for name in ("ytm", "macaulay_duration", "modified_duration", "convexity", "dv01"):
                    getattr(out, name)[block.rows[~solved]] = np.nan
            self._fill_prices(block, out, m0, m0 - block.accrued)
            out.z_spread[block.rows] = s
            out.spread_duration[block.rows] = m1 / m0
            self._flag(block.rows, ~valid, Status.BAD_QUOTE, out)

        return self._run(run)

    def z_spread_from_price(self, clean_price: object, market: MarketSnapshot) -> BatchResult:
        """Z-spread, yield and risk from clean prices."""
        discount = self._discount_table(market)
        quotes = quote_column(clean_price, self.size, "clean price")

        def run(block: Block, out: BatchResult) -> None:
            clean, dirty, valid = self._market_price(block, quotes)
            x, solved = block.solve(dirty)
            self._fill_yield_measures(block, out, x, None)
            values, years = discount(block)
            s, found = solve(
                lambda r, order: general_moments(values, years, block.active, r, order),
                undiscounted_moments(values, years, years[0]), years[0], years.max(axis=0), dirty,
            )
            m0, m1 = general_moments(values, years, block.active, s, 1)
            self._fill_prices(block, out, dirty, clean)
            out.z_spread[block.rows] = s
            out.spread_duration[block.rows] = m1 / m0
            self._flag(block.rows, ~(solved & found), Status.NO_SOLUTION, out)
            self._flag(block.rows, ~valid, Status.BAD_QUOTE, out)

        return self._run(run)

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _market_price(block: Block, quotes: F64) -> tuple[F64, F64, np.ndarray]:
        """Clean and dirty prices with unusable quotes replaced by par (and masked)."""
        clean = quotes[block.rows]
        dirty = clean + block.accrued
        valid = (clean > 0.0) & _price_in_range(dirty)
        return clean, np.where(valid, dirty, 100.0), valid

    @staticmethod
    def _fill_yield_measures(block: Block, out: BatchResult, x: F64, y: F64 | None) -> F64:
        """Same formulas as ``src.pricing.engine``; returns the dirty price at x."""
        m0, m1, m2 = block.moments(x, 2)
        m, rows = block.compounding, block.rows
        growth = fpmath.exp(x)
        macaulay = m1 / (m * m0)
        modified = macaulay / growth
        out.ytm[rows] = m * fpmath.expm1(x) if y is None else y
        out.macaulay_duration[rows] = macaulay
        out.modified_duration[rows] = modified
        out.convexity[rows] = (m1 + m2) / (m * m * growth * growth * m0)
        out.dv01[rows] = modified * m0 * 1e-4
        return m0

    @staticmethod
    def _fill_prices(block: Block, out: BatchResult, dirty: F64, clean: F64) -> None:
        out.dirty_price[block.rows] = dirty
        out.clean_price[block.rows] = clean
        out.accrued_interest[block.rows] = block.accrued

    def _discount_table(self, market: MarketSnapshot) -> Callable[[Block], tuple[F64, F64]]:
        """Discount factors from settlement for every day any bond pays on.

        A portfolio has millions of cash flows but at most tens of thousands of
        distinct dates, so each factor is computed once and looked up.
        """
        market.require_usable(self.settlement)
        for currency in sorted(self.currencies):
            market.require_currency(currency)
        curve, settle = market.curve, day_number(self.settlement)
        last = max((int(b.pay_days.max()) for b in self.blocks if b.pay_days is not None), default=settle)
        if any(b.pay_days is None for b in self.blocks):
            raise BondEngineError("curve pricing needs a portfolio compiled with with_dates=True")
        curve.check_horizon(civil_date(last))
        t = (np.arange(settle, last + 1) - day_number(curve.as_of)) / 365.0
        breaks = np.array([float(b) for b in curve.breaks])
        c0, c1, c2, c3 = np.array([[float(c) for c in cubic] for cubic in curve.cubics]).T
        i = np.searchsorted(breaks, t, side="right") - 1
        u = t - breaks[i]
        h = c0[i] + u * (c1[i] + u * (c2[i] + u * c3[i]))
        g = h * t if curve.on_zero_rates else h
        factors = fpmath.exp(g[0] - g)

        def discount(block: Block) -> tuple[F64, F64]:
            assert block.pay_days is not None
            offset = np.maximum(block.pay_days - settle, 0)  # unused cells hold 0 and have no cash
            return block.cash * factors[offset], offset / 365.0

        return discount

    def _run(self, fn: Callable[[Block, BatchResult], None]) -> BatchResult:
        out = BatchResult.empty(self.status, self.messages)

        # Bad quotes are masked and flagged explicitly, so warnings add nothing.
        with np.errstate(all="ignore"):
            for block in self.blocks:
                fn(block, out)
        self._raise_if_strict(out.status, out.messages)
        return out

    @staticmethod
    def _flag(rows: I64, bad: np.ndarray, status: Status, out: BatchResult) -> None:
        if bad.any():
            failed = rows[bad]
            out.status[failed] = int(status)
            for name in BatchResult.value_names():
                getattr(out, name)[failed] = np.nan

    def _raise_if_strict(self, status: I64, messages: dict[int, str]) -> None:
        bad = np.flatnonzero(status)
        if self.strict and bad.size:
            first = int(bad[0])
            reason = messages.get(first, Status(int(status[first])).name)
            raise BondEngineError(f"{bad.size} of {status.size} rows rejected; row {first}: {reason}")


def _relabel(block: Block, index: I64) -> Block:
    """Map block rows from a calendar group back to portfolio positions."""
    return replace(block, rows=index[block.rows])


def _compile_exactly(
    sheets: dict[int, TermSheet], settlement: date, projection: DiscountCurve | None,
    status: I64, messages: dict[int, str],
) -> list[Block]:
    """Exact-engine cash flows for bonds outside the vectorised route."""
    rows: list[int] = []
    flow_sets: list[FlowSet] = []
    for i, ts in sorted(sheets.items()):
        try:
            flow_sets.append(remaining_flows(ts, settlement, projection=projection))
            rows.append(i)
        except SettlementError as exc:
            status[i], messages[i] = int(Status.BAD_SETTLEMENT), str(exc)
        except BondEngineError as exc:
            status[i], messages[i] = int(Status.BAD_TERMS), str(exc)
    return pack_flow_sets(rows, flow_sets)


def batch_yield_to_worst(
    sheets: Sequence[TermSheet], settlement: date, clean_price: Sequence[float], *,
    projection: DiscountCurve | None = None,
) -> list[WorkoutYield | None]:
    """Yield-to-worst for many optionable bonds.

    Each possible redemption becomes its own row, all rows are solved together,
    and the exact engine's decision rule picks the worst per bond. None marks a
    bond with no solution for some workout.
    """
    flow_sets: list[FlowSet] = []
    prices: list[float] = []
    spans = []
    for ts, clean in zip(sheets, clean_price, strict=True):
        workouts = candidate_workouts(ts, settlement)
        spans.append((len(flow_sets), workouts))
        for w in workouts:
            right = None if w.kind == "MATURITY" else w.right
            flow_sets.append(remaining_flows(ts, settlement, projection=projection, workout=right))
            prices.append(float(clean))
    size = len(flow_sets)
    blocks = pack_flow_sets(range(size), flow_sets)
    status = np.zeros(size, dtype=np.int64)
    solved = CompiledPortfolio(size, settlement, blocks, status, {}, strict=False)
    ytm = solved.yield_from_price(np.array(prices)).ytm
    results: list[WorkoutYield | None] = []
    for start, workouts in spans:
        own = ytm[start : start + len(workouts)]
        if np.isnan(own).any():
            results.append(None)
            continue
        results.append(worst_of([
            WorkoutYield(w.kind, w.right.date, w.right.price, float(y)) for w, y in zip(workouts, own)
        ]))
    return results
