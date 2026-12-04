"""Throughput and latency measurements.

    python -m src.benchmarks.run_benchmarks [--quick]

The full run writes ``src/benchmarks/results.md``. Every figure printed is timed
in this process on this machine. Throughput is the median of repeated runs with
the range alongside it; latency percentiles come from individual calls on
distinct synthetic bonds, generated from a fixed seed that no tuning used.
"""

from __future__ import annotations

import argparse
import gc
import os
import platform
import sys
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path
from time import perf_counter

import numpy as np

from src.batch.portfolio import CompiledPortfolio
from src.batch.sharded import value_columns
from src.benchmarks.synthetic import SETTLEMENT, synthetic_bonds, synthetic_market, synthetic_yields
from src.instruments.schedule import build_schedule
from src.pricing.engine import price_from_yield, yield_from_price
from src.report import table

SEED = 20_250_616
RESULTS = Path(__file__).with_name("results.md")


def cpu_name() -> str:
    """Marketing name of the CPU where the platform exposes it."""
    try:
        if sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def environment() -> list[tuple[str, str]]:
    return [
        ("CPU", cpu_name()), ("Logical cores", str(os.cpu_count())), ("OS", platform.platform()),
        ("Python", platform.python_version()), ("NumPy", np.__version__), ("Seed", str(SEED)),
    ]


def timed(fn: Callable[[], object], repeats: int) -> list[float]:
    """Wall-clock seconds of each repeat, with collection pauses kept outside."""
    times = []
    for _ in range(repeats):
        gc.collect()
        start = perf_counter()
        fn()
        times.append(perf_counter() - start)
    return times


def throughput_row(label: str, size: int, times: list[float]) -> tuple[str, ...]:
    middle = float(np.median(times))
    return (
        label, f"{size:,}", str(len(times)), f"{middle:.3f}", f"{min(times):.3f}-{max(times):.3f}",
        f"{size / middle:,.0f}", f"{middle / size * 1e6:.2f}",
    )


def latency_row(label: str, samples: list[float]) -> tuple[str, ...]:
    p50, p95, p99 = np.percentile(samples, [50, 95, 99]) * 1e6
    return label, f"{len(samples):,}", f"{p50:,.0f}", f"{p95:,.0f}", f"{p99:,.0f}"


def each(fn: Callable[[int], object], count: int) -> list[float]:
    """Time ``fn(0) ... fn(count - 1)`` individually."""
    samples = []
    for i in range(count):
        start = perf_counter()
        fn(i)
        samples.append(perf_counter() - start)
    return samples


THROUGHPUT_HEADERS = ("Operation", "Bonds", "Runs", "Median s", "Range s", "Bonds/s", "us/bond")
LATENCY_HEADERS = ("Call", "Samples", "p50 us", "p95 us", "p99 us")


def stage_throughput(size: int, repeats: int) -> list[tuple[str, ...]]:
    """Single-process cost of each stage on one compiled portfolio."""
    cols, ytm, market = synthetic_bonds(size, SEED), synthetic_yields(size, SEED), synthetic_market(SEED)
    portfolio = CompiledPortfolio.from_columns(cols, SETTLEMENT)
    clean = portfolio.price_from_yield(ytm).clean_price
    stages: list[tuple[str, Callable[[], object]]] = [
        ("compile schedules", lambda: CompiledPortfolio.from_columns(cols, SETTLEMENT)),
        ("yield -> price + risk", lambda: portfolio.price_from_yield(ytm)),
        ("price -> yield + risk", lambda: portfolio.yield_from_price(clean)),
        ("curve + spread -> price", lambda: portfolio.price_from_curve(market, 0.01, with_yield=False)),
        ("price -> yield + Z-spread", lambda: portfolio.z_spread_from_price(clean, market)),
    ]
    return [throughput_row(name, size, timed(fn, repeats)) for name, fn in stages]


def sharded_throughput(size: int, workers: tuple[int, ...], repeats: int) -> list[tuple[str, ...]]:
    """End to end from raw columns, including schedule generation and process start-up."""
    cols, ytm = synthetic_bonds(size, SEED + 1), synthetic_yields(size, SEED + 1)
    clean = value_columns(cols, SETTLEMENT, "yield", ytm).clean_price
    rows = []
    for count in workers:
        times = timed(
            lambda: value_columns(cols, SETTLEMENT, "clean_price", clean, workers=count),  # noqa: B023
            repeats,
        )
        rows.append(throughput_row(f"columns -> yield + risk, {count} proc", size, times))
    return rows


def latencies(count: int, batch_calls: int) -> list[tuple[str, ...]]:
    """Per-call latency: exact path on single bonds, batch path on small books."""
    cols, ytm = synthetic_bonds(count, SEED + 2), synthetic_yields(count, SEED + 2)
    sheets = [cols.term_sheet(i) for i in range(count)]
    quotes = [Decimal(repr(float(y))) for y in ytm]
    build_schedule.cache_clear()
    cold = each(lambda i: price_from_yield(sheets[i], SETTLEMENT, quotes[i]), count)
    warm = each(lambda i: price_from_yield(sheets[i], SETTLEMENT, quotes[i]), count)
    clean = [price_from_yield(ts, SETTLEMENT, y).clean_price for ts, y in zip(sheets, quotes)]
    solve = each(lambda i: yield_from_price(sheets[i], SETTLEMENT, clean[i]), count)
    rows = [
        latency_row("exact: yield -> price + risk, new bond", cold),
        latency_row("exact: yield -> price + risk, cached schedule", warm),
        latency_row("exact: price -> yield + risk, cached schedule", solve),
    ]
    for size in (1, 1_000, 10_000):
        book = CompiledPortfolio.from_columns(synthetic_bonds(size, SEED + 3), SETTLEMENT)
        prices = book.price_from_yield(synthetic_yields(size, SEED + 3)).clean_price
        calls = each(lambda _: book.yield_from_price(prices), batch_calls)  # noqa: B023
        rows.append(latency_row(f"batch: price -> yield + risk, {size:,} bonds", calls))
    return rows


def parity(count: int) -> tuple[float, float]:
    """Largest batch-versus-exact gap: price per 100, and yield in basis points."""
    cols, ytm = synthetic_bonds(count, SEED + 4), synthetic_yields(count, SEED + 4)
    book = CompiledPortfolio.from_columns(cols, SETTLEMENT)
    priced = book.price_from_yield(ytm)
    price_gap = yield_gap = 0.0
    references = [price_from_yield(cols.term_sheet(i), SETTLEMENT, float(ytm[i])) for i in range(count)]
    solved = book.yield_from_price([float(r.clean_price) for r in references])
    for i, exact in enumerate(references):
        price_gap = max(price_gap, abs(float(Decimal(float(priced.dirty_price[i])) - exact.dirty_price)))
        yield_gap = max(yield_gap, abs(solved.ytm[i] - ytm[i]) * 1e4)
    return price_gap, yield_gap


def markdown(headers: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> str:
    lines = [headers, ("---",) * len(headers), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def run(*, quick: bool) -> None:
    """Print all measurements; the full run also writes results.md."""
    if quick:
        stages = stage_throughput(100_000, 3)
        sharded: list[tuple[str, ...]] = []
        latency = latencies(200, 30)
        checked = 200
    else:
        stages = stage_throughput(100_000, 9) + stage_throughput(500_000, 5)
        sharded = sharded_throughput(1_000_000, (1, 2, 4, 8), 5)
        latency = latencies(2_000, 500)
        checked = 2_000
    price_gap, yield_gap = parity(checked)

    print("Environment: " + ", ".join(f"{k} {v}" for k, v in environment()))
    print("\nThroughput, one process (batch path)")
    print(table(THROUGHPUT_HEADERS, stages))
    if sharded:
        print("\nThroughput, end to end")
        print(table(THROUGHPUT_HEADERS, sharded))
    print("\nLatency per call")
    print(table(LATENCY_HEADERS, latency))
    print(
        f"\nLargest batch-versus-exact gap over {checked:,} bonds: "
        f"{price_gap:.1e} per 100 in price, {yield_gap:.1e} bp in yield"
    )
    if quick:
        return

    sections = [
        "# Benchmark results\n\nWritten by `python -m src.benchmarks.run_benchmarks`. Do not edit by hand.",
        "## Environment\n\n" + markdown(("Parameter", "Value"), environment()),
        "## Workload\n\nSynthetic, seeded portfolios (`src/benchmarks/synthetic.py`): remaining life uniform "
        "on 8 days to 30 years, coupons 0-12%, yields 0.5-14.5%; zero, annual, semi-annual, quarterly and "
        "monthly bonds in the ratio 1:1:3:1:1; all six day counts and four business-day rules equally likely.",
        "## Throughput, one process\n\nEach row reuses a compiled portfolio except `compile schedules`. "
        "`risk` means Macaulay and modified duration, convexity and DV01.\n\n"
        + markdown(THROUGHPUT_HEADERS, stages),
        "## Throughput, end to end from raw columns\n\nIncludes validation, schedule generation, process "
        "start-up and data transfer.\n\n" + markdown(THROUGHPUT_HEADERS, sharded),
        "## Latency per call\n\n`exact` is the 40-digit Decimal path; `batch` is the float64 path.\n\n"
        + markdown(LATENCY_HEADERS, latency),
        f"## Accuracy\n\nLargest gap between the two paths over {checked:,} bonds: {price_gap:.1e} per 100 in "
        f"dirty price and {yield_gap:.1e} bp in yield.",
    ]
    RESULTS.write_text("\n\n".join(sections) + "\n", encoding="utf-8", newline="\n")
    print(f"\nWrote {RESULTS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--quick", action="store_true", help="small run; does not write results.md")
    run(quick=parser.parse_args().quick)
