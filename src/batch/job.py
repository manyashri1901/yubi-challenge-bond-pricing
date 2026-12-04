"""File-oriented batch job: records in, one result row per record out.

A bad record never stops the job and never disappears: it comes back with
``status`` ERROR and the reason, and all numeric fields empty.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from datetime import date
from typing import Any

import numpy as np

from src.batch.compiler import Status
from src.batch.portfolio import BatchResult, CompiledPortfolio, batch_yield_to_worst
from src.batch.sharded import MEASURES
from src.errors import BondEngineError, QuoteError
from src.instruments.termsheet import TermSheet
from src.loaders import Calendars, Record, term_sheet_from_dict
from src.market.snapshot import MarketSnapshot
from src.numeric import to_decimal

OUTPUT_FIELDS = (
    "bond_id", "status", "message", "currency", *BatchResult.value_names(),
    "yield_to_worst", "workout_date", "workout_kind",
)
_REASONS = {
    Status.BAD_TERMS: "invalid term sheet",
    Status.BAD_SETTLEMENT: "settlement is outside the bond's life",
    Status.BAD_QUOTE: "quote is outside its valid range",
    Status.NO_SOLUTION: "no yield or spread reproduces this price",
}


def _parse(record: Record, calendars: Calendars | None) -> tuple[TermSheet, str, float]:
    if "_error" in record:
        raise BondEngineError(record["_error"])
    terms = dict(record)
    quote_type = terms.pop("quote_type", None)
    quote = terms.pop("quote", None)
    if quote_type not in MEASURES:
        raise QuoteError(f"quote_type: must be one of {', '.join(MEASURES)}, got {quote_type!r}")
    return term_sheet_from_dict(terms, calendars), quote_type, float(to_decimal(quote, "quote", QuoteError))


def run_job(
    records: Sequence[Record], settlement: date, *,
    market: MarketSnapshot | None = None, calendars: Calendars | None = None,
) -> list[dict[str, Any]]:
    """Value every record at one settlement date; output order equals input order."""
    if market is not None:
        market.require_usable(settlement)
    output: list[dict[str, Any]] = []
    groups: dict[str, list[tuple[int, TermSheet, float]]] = {name: [] for name in MEASURES}
    for i, record in enumerate(records):
        row = dict.fromkeys(OUTPUT_FIELDS)
        row |= {"bond_id": record.get("bond_id"), "status": "ERROR"}
        output.append(row)
        try:
            ts, quote_type, quote = _parse(record, calendars)
            if quote_type == "spread" and market is None:
                raise QuoteError("spread quotes need a curve")
            if market is not None:
                market.require_currency(ts.currency)
            groups[quote_type].append((i, ts, quote))
            row["currency"] = ts.currency
        except BondEngineError as exc:
            row["message"] = str(exc)
    for quote_type, members in groups.items():
        if members:
            _value_group(quote_type, members, settlement, market, output)
    return output


def _value_group(
    quote_type: str, members: list[tuple[int, TermSheet, float]], settlement: date,
    market: MarketSnapshot | None, output: list[dict[str, Any]],
) -> None:
    sheets = [ts for _, ts, _ in members]
    quotes = np.array([quote for _, _, quote in members])
    projection = market.curve if market else None
    portfolio = CompiledPortfolio.from_term_sheets(sheets, settlement, projection=projection, strict=False)
    if quote_type == "yield":
        result = portfolio.price_from_yield(quotes)
    elif quote_type == "spread":
        assert market is not None
        result = portfolio.price_from_curve(market, quotes)
    elif market is not None:
        result = portfolio.z_spread_from_price(quotes, market)
    else:
        result = portfolio.yield_from_price(quotes)

    optionable = []
    for k, (i, ts, _) in enumerate(members):
        status = Status(int(result.status[k]))
        if status is not Status.OK:
            output[i]["message"] = result.messages.get(k, _REASONS[status])
            continue
        output[i]["status"] = "OK"
        if market is not None and quote_type != "yield" and market.curve.extrapolates(ts.maturity_date):
            output[i]["message"] = "warning: matures after the last curve pillar, curve extrapolated"
        for name in BatchResult.value_names():
            value = float(getattr(result, name)[k])
            output[i][name] = value if np.isfinite(value) else None
        if (ts.calls or ts.puts) and result.clean_price[k] > 0:
            optionable.append(k)
    worst = batch_yield_to_worst(
        [sheets[k] for k in optionable], settlement, [float(result.clean_price[k]) for k in optionable],
        projection=projection,
    )
    for k, outcome in zip(optionable, worst):
        if outcome is not None:
            output[members[k][0]] |= {
                "yield_to_worst": float(outcome.ytm), "workout_date": outcome.date.isoformat(),
                "workout_kind": outcome.kind,
            }


def render(rows: Sequence[dict[str, Any]], *, as_json: bool) -> str:
    """Serialise results. Floats use their shortest round-trip form, so equal
    results always give identical bytes."""
    if as_json:
        return json.dumps(list(rows), indent=2, allow_nan=False) + "\n"
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, OUTPUT_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: repr(v) if isinstance(v, float) else v for k, v in row.items()} for row in rows)
    return buffer.getvalue()
