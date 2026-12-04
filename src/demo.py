"""End-to-end run on the bundled sample data; this is what ``make run`` executes.

Everything above the benchmark section is deterministic, byte for byte.
"""

from __future__ import annotations

import hashlib
from decimal import Decimal
from pathlib import Path

from src import report
from src.batch.job import run_job
from src.batch.portfolio import BatchResult, CompiledPortfolio
from src.benchmarks import run_benchmarks
from src.benchmarks.synthetic import SETTLEMENT, synthetic_bonds, synthetic_yields
from src.conventions.dates import parse_date
from src.demand.issuance import elasticity_report, market_clearing_price, optimal_issue_price
from src.demand.models import ConstantElasticityDemand
from src.loaders import calendars_from_dict, demand_from_dict, market_from_dict, read_json, term_sheet_from_dict
from src.pricing.engine import price_from_curve, price_from_yield, yield_from_price, z_spread_from_price
from src.pricing.workout import yield_to_worst

DATA = Path(__file__).with_name("sample_data")
DIGEST_SIZE, DIGEST_SEED = 20_000, 7


def heading(text: str) -> None:
    print(f"\n{text}\n{'=' * len(text)}")


def results_digest(result: BatchResult) -> str:
    """SHA-256 over the raw IEEE bytes of every output column."""
    digest = hashlib.sha256()
    for name in BatchResult.value_names():
        digest.update(getattr(result, name).astype("<f8").tobytes())
    return digest.hexdigest()


def reference_digest() -> str:
    """Price a seeded portfolio both ways and fingerprint the bits."""
    portfolio = CompiledPortfolio.from_columns(synthetic_bonds(DIGEST_SIZE, DIGEST_SEED), SETTLEMENT)
    priced = portfolio.price_from_yield(synthetic_yields(DIGEST_SIZE, DIGEST_SEED))
    solved = portfolio.yield_from_price(priced.clean_price)
    return hashlib.sha256((results_digest(priced) + results_digest(solved)).encode()).hexdigest()


def run() -> int:
    """Price the samples on both paths and report. Returns 1 if the paths disagree."""
    calendars = calendars_from_dict(read_json(DATA / "calendars.json"))
    market = market_from_dict(read_json(DATA / "curve.json"))
    records = read_json(DATA / "portfolio.json")
    settlement = parse_date("2025-06-16", "settlement")

    heading(f"1. Sample portfolio, exact Decimal path, settlement {settlement}")
    rows, exact = [], []
    for record in records:
        terms = dict(record)
        quote_type, quote = terms.pop("quote_type"), terms.pop("quote")
        ts = term_sheet_from_dict(terms, calendars)
        if quote_type == "yield":
            r = price_from_yield(ts, settlement, quote, projection=market.curve)
        elif quote_type == "spread":
            r = price_from_curve(ts, settlement, market, spread=quote)
        else:
            r = z_spread_from_price(ts, settlement, quote, market)
        exact.append(r)
        worst = None
        if ts.calls or ts.puts:
            worst, _ = yield_to_worst(ts, settlement, r.clean_price, projection=market.curve)
        rows.append((
            r.bond_id, quote_type, report.fixed(r.clean_price, 5), report.fixed(r.accrued_interest, 5),
            report.percent(r.ytm, 4), report.percent(worst.ytm, 4) if worst else "-",
            report.fixed(r.modified_duration, 4), report.fixed(r.convexity, 3), report.fixed(r.dv01, 5),
            report.percent(r.z_spread, 3) if r.z_spread is not None else "-",
        ))
    print(report.table(
        ("Bond", "Quoted as", "Clean", "Accrued", "YTM", "YTW", "Mod dur", "Convexity", "DV01", "Z-spread"), rows
    ))

    heading("2. Same portfolio, vectorised batch path")
    batch = run_job(records, settlement, market=market, calendars=calendars)
    gap = max(abs(Decimal(b["dirty_price"]) - e.dirty_price) for b, e in zip(batch, exact))
    yield_gap = max(abs(Decimal(b["ytm"]) - e.ytm) for b, e in zip(batch, exact) if e.ytm is not None)
    agree = gap < Decimal("1e-9") and yield_gap < Decimal("1e-11")
    print(f"Largest gap to the exact path: {gap:.1e} per 100 in price, {yield_gap:.1e} in yield -> "
          f"{'OK' if agree else 'FAILED'}")

    heading("3. Analytic risk against finite differences")
    ts = term_sheet_from_dict(read_json(DATA / "termsheet.json"), calendars)
    issue = price_from_curve(ts, settlement, market)
    assert issue.ytm is not None and issue.modified_duration is not None
    h = Decimal("1e-6")
    up, down = (price_from_yield(ts, settlement, issue.ytm + s * h).dirty_price for s in (1, -1))
    print(report.table(("Measure", "Analytic", "Finite difference"), [
        ("Modified duration", report.fixed(issue.modified_duration, 8),
         report.fixed((down - up) / (2 * h * issue.dirty_price), 8)),
        ("Convexity", report.fixed(issue.convexity, 5),
         report.fixed((up - 2 * issue.dirty_price + down) / (h * h * issue.dirty_price), 5)),
    ]))
    back = yield_from_price(ts, settlement, issue.clean_price).ytm
    assert back is not None
    print(f"Round trip yield -> price -> yield error: {abs(back - issue.ytm):.1e}")

    heading("4. Price elasticity of demand")
    plan = read_json(DATA / "issuance.json")
    bounds = {"price_low": plan["price_low"], "price_high": plan["price_high"]}
    cost = plan["funding_cost"]
    logit = demand_from_dict(read_json(DATA / "demand.json"))
    analysis = elasticity_report(ts, settlement, issue.dirty_price, logit, price_change=plan["arc_price_change"])
    decision = optimal_issue_price(ts, settlement, logit, funding_cost=cost, **bounds)
    clearing = market_clearing_price(ts, settlement, logit, plan["issue_size"], **bounds)
    print(f"Logit demand in yield spread; issuer's reservation value {cost} per 100")
    print(report.elasticity_text(ts, analysis, decision, clearing))
    constant = demand_from_dict(read_json(DATA / "demand_constant.json"))
    assert isinstance(constant, ConstantElasticityDemand)
    e = constant.elasticity
    best = optimal_issue_price(ts, settlement, constant, funding_cost=cost, **bounds).optimum
    print()
    print(f"Constant elasticity Q = A P^-e with e = {e}, same reservation value")
    print(f"  optimal price {report.fixed(best.price)}; Lerner rule C e / (e - 1) = {report.fixed(cost * e / (e - 1))}")

    heading("5. Determinism")
    first, second = reference_digest(), reference_digest()
    print(f"{DIGEST_SIZE:,} synthetic bonds priced twice, SHA-256 of all output bits:\n  {first}\n  {second}")
    print("identical" if first == second else "DIFFERENT")

    heading("6. Benchmark on this machine (small run)")
    run_benchmarks.run(quick=True)
    ok = agree and first == second
    print(f"\n{'All checks passed.' if ok else 'A CHECK FAILED.'}")
    return 0 if ok else 1
