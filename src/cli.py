"""Command line interface: ``python -m src.cli <command> --help``.

Exit codes: 0 success, 1 batch finished with rejected rows, 2 invalid input.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from src import report
from src.batch.job import render, run_job
from src.conventions.dates import parse_date
from src.demand.issuance import elasticity_report, market_clearing_price, optimal_issue_price
from src.errors import BondEngineError, DemandModelError, QuoteError, SettlementError
from src.instruments.termsheet import TermSheet
from src.loaders import (
    Calendars, calendars_from_dict, demand_from_dict, market_from_dict, read_json, read_records,
    term_sheet_from_dict,
)
from src.market.snapshot import MarketSnapshot, settlement_date
from src.pricing.engine import PricingResult, price_from_curve, price_from_yield, yield_from_price, z_spread_from_price
from src.pricing.flows import remaining_flows
from src.pricing.workout import yield_to_worst


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description="Bond pricing engine")
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--settlement", help="settlement date, YYYY-MM-DD")
    shared.add_argument("--curve", help="market data JSON")
    shared.add_argument("--calendars", help="holiday calendars JSON")

    single = argparse.ArgumentParser(add_help=False)
    single.add_argument("--termsheet", required=True, help="term sheet JSON")
    single.add_argument("--trade-date", help="alternative to --settlement, with --settlement-lag")
    single.add_argument("--settlement-lag", type=int, default=1, help="business days, default 1")
    single.add_argument("--json", action="store_true", help="machine-readable output")

    quote = argparse.ArgumentParser(add_help=False)
    group = quote.add_mutually_exclusive_group()
    group.add_argument("--yield", dest="ytm", help="yield as a fraction, 0.07 = 7%%")
    group.add_argument("--clean-price", help="clean price per 100")
    group.add_argument("--spread", help="spread over the curve as a fraction (default: the curve file's)")

    commands.add_parser("price", parents=[shared, single, quote], help="price one bond")
    commands.add_parser("schedule", parents=[shared, single], help="list the remaining cash flows")

    batch = commands.add_parser("batch", parents=[shared], help="value a CSV or JSON file of bonds")
    batch.add_argument("--input", required=True, help="CSV or JSON records")
    batch.add_argument("--output", help="result file, .csv or .json (default: CSV on stdout)")

    demand = commands.add_parser("elasticity", parents=[shared, single, quote], help="price elasticity of demand")
    demand.add_argument("--demand", help="demand model JSON")
    demand.add_argument("--model", choices=["constant_elasticity", "log_linear", "logit"])
    demand.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help="demand parameter")
    demand.add_argument("--price-change", default="-0.01", help="relative move for arc elasticity")
    demand.add_argument("--price-low", help="lowest issue price considered (dirty, per 100)")
    demand.add_argument("--price-high", help="highest issue price considered")
    demand.add_argument("--funding-cost", default="0", help="issuer's reservation value per 100")
    demand.add_argument("--issue-size", help="also find the price that places this face amount")

    bench = commands.add_parser("bench", help="measure throughput and latency on this machine")
    bench.add_argument("--quick", action="store_true", help="smaller run; does not write results.md")
    commands.add_parser("demo", help="end-to-end run on the bundled sample data")
    return parser


def _context(args: argparse.Namespace) -> tuple[date, MarketSnapshot | None, Calendars]:
    calendars = calendars_from_dict(read_json(args.calendars)) if args.calendars else {}
    market = market_from_dict(read_json(args.curve)) if args.curve else None
    if not args.settlement:
        raise SettlementError("--settlement is required (or --trade-date for single-bond commands)")
    return parse_date(args.settlement, "--settlement", SettlementError), market, calendars


def _single(args: argparse.Namespace) -> tuple[TermSheet, date, MarketSnapshot | None]:
    calendars = calendars_from_dict(read_json(args.calendars)) if args.calendars else {}
    ts = term_sheet_from_dict(read_json(args.termsheet), calendars)
    if args.trade_date:
        if args.settlement:
            raise SettlementError("give --settlement or --trade-date, not both")
        trade = parse_date(args.trade_date, "--trade-date", SettlementError)
        args.settlement = settlement_date(trade, args.settlement_lag, ts.calendar).isoformat()
    settle, market, _ = _context(args)
    return ts, settle, market


def _price(args: argparse.Namespace, ts: TermSheet, settle: date, market: MarketSnapshot | None) -> PricingResult:
    projection = market.curve if market else None
    if market is not None:
        market.require_usable(settle)
    if args.ytm is not None:
        return price_from_yield(ts, settle, args.ytm, projection=projection)
    if args.clean_price is not None:
        if market is not None:
            return z_spread_from_price(ts, settle, args.clean_price, market)
        return yield_from_price(ts, settle, args.clean_price)
    if market is None:
        raise QuoteError("give --yield, --clean-price, or a --curve to discount on")
    return price_from_curve(ts, settle, market, spread=args.spread)


def _cmd_price(args: argparse.Namespace) -> int:
    ts, settle, market = _single(args)
    result = _price(args, ts, settle, market)
    worst = None
    if ts.calls or ts.puts:
        worst = yield_to_worst(ts, settle, result.clean_price, projection=market.curve if market else None)
    print(report.pricing_json(result, worst) if args.json else report.pricing_text(result, worst))
    return 0


def _cmd_schedule(args: argparse.Namespace) -> int:
    ts, settle, market = _single(args)
    flows = remaining_flows(ts, settle, projection=market.curve if market else None)
    print(report.schedule_json(ts, flows) if args.json else report.schedule_text(ts, flows))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    settle, market, calendars = _context(args)
    rows = run_job(read_records(args.input), settle, market=market, calendars=calendars)
    text = render(rows, as_json=bool(args.output) and Path(args.output).suffix.lower() == ".json")
    if args.output:
        try:
            Path(args.output).write_text(text, encoding="utf-8", newline="\n")
        except OSError as exc:
            raise BondEngineError(f"cannot write {args.output}: {exc}") from None
    else:
        sys.stdout.write(text)
    rejected = sum(row["status"] != "OK" for row in rows)
    print(f"{len(rows) - rejected} priced, {rejected} rejected", file=sys.stderr)
    return 1 if rejected else 0


def _cmd_elasticity(args: argparse.Namespace) -> int:
    ts, settle, market = _single(args)
    if bool(args.demand) == bool(args.model):
        raise DemandModelError("give either --demand FILE or --model with --param NAME=VALUE")
    if args.demand:
        if args.param:
            raise DemandModelError("--param goes with --model, not --demand")
        spec = read_json(args.demand)
    else:
        pairs = [p.partition("=") for p in args.param]
        if any(not sep for _, sep, _ in pairs) or len({name for name, _, _ in pairs}) != len(pairs):
            raise DemandModelError("--param: expected distinct NAME=VALUE pairs")
        spec = {"model": args.model, **{name: value for name, _, value in pairs}}
    model = demand_from_dict(spec)
    projection = market.curve if market else None
    priced = _price(args, ts, settle, market)
    analysis = elasticity_report(
        ts, settle, priced.dirty_price, model, price_change=args.price_change, projection=projection
    )
    decision = clearing = None
    if (args.price_low is None) != (args.price_high is None):
        raise DemandModelError("--price-low and --price-high go together")
    if args.price_low is not None:
        bounds = {"price_low": args.price_low, "price_high": args.price_high, "projection": projection}
        decision = optimal_issue_price(ts, settle, model, funding_cost=args.funding_cost, **bounds)
        if args.issue_size is not None:
            clearing = market_clearing_price(ts, settle, model, args.issue_size, **bounds)
    elif args.issue_size is not None:
        raise DemandModelError("--issue-size needs --price-low and --price-high")
    render_fn = report.elasticity_json if args.json else report.elasticity_text
    print(render_fn(ts, analysis, decision, clearing))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from src.benchmarks.run_benchmarks import run

    run(quick=args.quick)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from src.demo import run

    return run()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handler = {
        "price": _cmd_price, "schedule": _cmd_schedule, "batch": _cmd_batch,
        "elasticity": _cmd_elasticity, "bench": _cmd_bench, "demo": _cmd_demo,
    }[args.command]
    try:
        return handler(args)
    except BondEngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
