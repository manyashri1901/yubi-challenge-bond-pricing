"""Bounded-memory, multi-process valuation of very large portfolios.

A compiled portfolio keeps every cash flow in memory (about 1 KB per bond). For
one-off valuations it is better to compile, price and discard one shard at a
time, and shards are independent, so they can run in separate processes.

Processes rather than threads: each NumPy call here lasts about a microsecond,
too short to outweigh contention for the GIL. Threads were measured to be
slower than serial execution.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from multiprocessing import get_context

import numpy as np

from src.batch.compiler import BondColumns
from src.batch.portfolio import BatchResult, CompiledPortfolio, quote_column
from src.errors import BondEngineError, QuoteError
from src.market.snapshot import MarketSnapshot

SHARD_SIZE = 100_000
MEASURES = ("yield", "clean_price", "spread")


@dataclass(frozen=True)
class _Task:
    columns: BondColumns
    settlement: date
    quote_type: str
    quotes: np.ndarray
    market: MarketSnapshot | None
    strict: bool


def _value_shard(task: _Task) -> BatchResult:
    portfolio = CompiledPortfolio.from_columns(
        task.columns, task.settlement, with_dates=task.market is not None, strict=task.strict
    )
    if task.quote_type == "yield":
        return portfolio.price_from_yield(task.quotes)
    if task.quote_type == "spread":
        assert task.market is not None
        return portfolio.price_from_curve(task.market, task.quotes)
    if task.market is not None:
        return portfolio.z_spread_from_price(task.quotes, task.market)
    return portfolio.yield_from_price(task.quotes)


def value_columns(
    cols: BondColumns, settlement: date, quote_type: str, quotes: object, *,
    market: MarketSnapshot | None = None, strict: bool = True,
    workers: int = 1, shard_size: int = SHARD_SIZE,
) -> BatchResult:
    """Value plain bonds from ``quotes`` of type "yield", "clean_price" or "spread".

    Clean prices also give Z-spreads when ``market`` is supplied. Results are
    identical bit for bit for any ``workers`` and ``shard_size``.
    """
    if quote_type not in MEASURES:
        raise QuoteError(f"quote_type must be one of {MEASURES}, got {quote_type!r}")
    if quote_type == "spread" and market is None:
        raise QuoteError("spread quotes need market data")
    if workers < 1 or shard_size < 1:
        raise BondEngineError("workers and shard_size must be at least 1")
    size = len(cols)
    values = quote_column(quotes, size, quote_type)
    tasks = []
    starts = range(0, max(size, 1), shard_size)
    for start in starts:
        part = slice(start, start + shard_size)
        shard = replace(cols, **{name: getattr(cols, name)[part] for name in cols.array_names()})
        tasks.append(_Task(shard, settlement, quote_type, values[part], market, strict))
    if workers == 1 or len(tasks) == 1:
        results = [_value_shard(task) for task in tasks]
    else:
        # "spawn" behaves the same on Linux, macOS and Windows.
        with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context("spawn")) as pool:
            results = list(pool.map(_value_shard, tasks))
    arrays = {
        name: np.concatenate([getattr(r, name) for r in results])
        for name in (*BatchResult.value_names(), "status")
    }
    messages = {start + i: text for start, r in zip(starts, results) for i, text in r.messages.items()}
    return BatchResult(**arrays, messages=messages)
