"""Console and JSON rendering. Rounding happens here and nowhere else."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, is_dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Any

from src.demand.issuance import DemandPoint, ElasticityReport, IssuePriceDecision
from src.instruments.termsheet import TermSheet
from src.numeric import EXACT_CONTEXT, exact
from src.pricing.engine import PricingResult
from src.pricing.flows import FlowSet
from src.pricing.workout import WorkoutYield

WorstCase = tuple[WorkoutYield, list[WorkoutYield]]


@exact
def fixed(value: Decimal | float | None, places: int = 6) -> str:
    """Round half-even to ``places`` decimals with thousands separators."""
    if value is None:
        return "n/a"
    number = value if isinstance(value, Decimal) else Decimal(repr(float(value)))
    rounded = number.quantize(Decimal(1).scaleb(-places), ROUND_HALF_EVEN)
    return f"{abs(rounded) if not rounded else rounded:,f}"


@exact
def percent(value: Decimal | float | None, places: int = 6) -> str:
    if value is None:
        return "n/a"
    number = value if isinstance(value, Decimal) else Decimal(repr(float(value)))
    return fixed(number * 100, places) + "%"


def table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Plain text table; first column left-aligned, the rest right-aligned."""
    widths = [max(len(r[i]) for r in (headers, *rows)) for i in range(len(headers))]

    def line(cells: Sequence[str]) -> str:
        parts = [c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(cells, widths))]
        return "  ".join(parts).rstrip()

    return "\n".join([line(headers), line(["-" * w for w in widths]), *map(line, rows)])


def _jsonable(value: Any) -> Any:
    """Decimals become plain-notation strings so no digit is lost to binary floats."""
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Decimal):
        text = f"{value.normalize(EXACT_CONTEXT):f}"
        return "0" if text == "-0" else text
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def dumps(value: Any) -> str:
    return json.dumps(_jsonable(value), indent=2, allow_nan=False)


# -- pricing -------------------------------------------------------------------


def pricing_json(result: PricingResult, worst: WorstCase | None) -> str:
    payload = asdict(result)
    if worst is not None:
        payload["yield_to_worst"], payload["workouts"] = asdict(worst[0]), [asdict(o) for o in worst[1]]
    return dumps(payload)


def pricing_text(result: PricingResult, worst: WorstCase | None) -> str:
    r = result
    rows = [
        ("Clean price (per 100)", fixed(r.clean_price, 8)),
        ("Accrued interest", fixed(r.accrued_interest, 8)),
        ("Dirty price", fixed(r.dirty_price, 8)),
        ("Outstanding principal", f"{r.currency} {fixed(r.outstanding, 2)}"),
        ("Market value", f"{r.currency} {fixed(r.market_value, 2)}"),
        ("Yield to maturity", percent(r.ytm, 8)),
        ("Macaulay duration (years)", fixed(r.macaulay_duration)),
        ("Modified duration", fixed(r.modified_duration)),
        ("Convexity", fixed(r.convexity)),
        ("DV01 (per 100)", fixed(r.dv01, 8)),
    ]
    if r.z_spread is not None:
        rows += [
            ("Z-spread", percent(r.z_spread)),
            ("Spread duration", fixed(r.spread_duration)),
            ("Curve DV01 (per 100)", fixed(r.curve_dv01, 8)),
        ]
    if worst is not None:
        w = worst[0]
        rows.append(("Yield to worst", f"{percent(w.ytm, 8)} ({w.kind.lower()} {w.date} at {fixed(w.price, 2)})"))
    text = f"{r.bond_id}  settlement {r.settlement}\n" + "\n".join(f"  {k:<27}{v}" for k, v in rows)
    return text + "".join(f"\n  warning: {w}" for w in r.warnings)


# -- schedule ------------------------------------------------------------------


def schedule_json(ts: TermSheet, flows: FlowSet) -> str:
    cash = [
        {"pay_date": d, "amount_per_100": a, "periods": t}
        for d, a, t in zip(flows.pay_dates, flows.amounts, flows.tau)
    ]
    return dumps({
        "bond_id": ts.bond_id, "settlement": flows.settlement, "accrued_interest": flows.accrued,
        "outstanding": flows.outstanding, "cash_flows": cash,
    })


def schedule_text(ts: TermSheet, flows: FlowSet) -> str:
    rows = [
        (d.isoformat(), fixed(a, 8), fixed(t, 8))
        for d, a, t in zip(flows.pay_dates, flows.amounts, flows.tau)
    ]
    head = (
        f"{ts.bond_id}  settlement {flows.settlement}  accrued {fixed(flows.accrued, 8)}  "
        f"outstanding {ts.currency} {fixed(flows.outstanding, 2)}\n"
    )
    return head + table(["Payment date", "Cash flow per 100", "Yield periods"], rows)


# -- elasticity ----------------------------------------------------------------


def elasticity_json(
    ts: TermSheet, analysis: ElasticityReport, decision: IssuePriceDecision | None, clearing: DemandPoint | None
) -> str:
    return dumps({
        "bond_id": ts.bond_id, "elasticity": analysis, "issue_price": decision, "market_clearing": clearing,
    })


def elasticity_text(
    ts: TermSheet, analysis: ElasticityReport, decision: IssuePriceDecision | None, clearing: DemandPoint | None
) -> str:
    p, moved = analysis.point, analysis.moved
    rows = [
        ("Price (dirty, per 100)", fixed(p.price)),
        ("Yield / modified duration", f"{percent(p.ytm, 4)} / {fixed(p.modified_duration, 4)}"),
        ("Quantity demanded", f"{ts.currency} {fixed(p.quantity, 2)}"),
        ("Point elasticity, analytic", fixed(p.elasticity)),
        ("Point elasticity, numeric", fixed(analysis.numeric_elasticity)),
        ("Arc elasticity", f"{fixed(analysis.arc_elasticity)} (price to {fixed(moved.price, 4)}, "
                           f"quantity to {fixed(moved.quantity, 2)})"),
        ("Yield semi-elasticity", f"{fixed(analysis.yield_semi_elasticity, 4)} = -E x modified duration"),
        ("Proceeds", f"{ts.currency} {fixed(analysis.proceeds, 2)}"),
    ]
    if decision is not None:
        best = decision.optimum
        where = f"at the {decision.at_bound} end of the range" if decision.at_bound else "interior optimum"
        rows += [
            ("Optimal issue price", f"{fixed(best.price)} ({where})"),
            ("  yield / elasticity", f"{percent(best.ytm, 4)} / {fixed(best.elasticity)}"),
            ("  proceeds / surplus", f"{fixed(decision.proceeds, 2)} / {fixed(decision.surplus, 2)}"),
        ]
    if clearing is not None:
        rows.append((
            "Market-clearing price",
            f"{fixed(clearing.price)} at yield {percent(clearing.ytm, 4)} for {fixed(clearing.quantity, 2)}",
        ))
    return f"{ts.bond_id}  price elasticity of demand\n" + "\n".join(f"  {k:<27}{v}" for k, v in rows)
