"""Parsing of term sheets, curves, calendars and demand models from JSON and CSV.

Numbers are read as Decimal literals and never pass through binary floats.
Unknown or duplicate keys are errors: a misspelt optional field that was
silently ignored would price the wrong contract.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import fields
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

from src.conventions.calendars import WEEKENDS_ONLY, BusinessDayConvention, HolidayCalendar
from src.conventions.dates import parse_date
from src.conventions.daycount import DayCount
from src.demand.models import ConstantElasticityDemand, DemandModel, LogitSpreadDemand, LogLinearSpreadDemand
from src.errors import BondEngineError, DemandModelError, MarketDataError, TermSheetError
from src.instruments.termsheet import (
    Amortization, AmortizationKind, CallStyle, CouponBasis, ExerciseRight, FloatingTerms, Frequency,
    StubRule, TermSheet,
)
from src.market.bootstrap import bootstrap_par_yields
from src.market.curve import DiscountCurve, Interpolation, tenor_years
from src.market.snapshot import DEFAULT_MAX_AGE_DAYS, MarketSnapshot
from src.numeric import to_decimal

E = TypeVar("E", bound=Enum)
Calendars = Mapping[str, HolidayCalendar]
Record = dict[str, Any]

_DAY_COUNT_ALIASES = {
    "ACT/365": DayCount.ACT_365F, "ACT/365 FIXED": DayCount.ACT_365F,
    "30/360": DayCount.THIRTY_360_US, "ACT/ACT ISMA": DayCount.ACT_ACT_ICMA,
}
_DEMAND_MODELS: dict[str, type] = {
    "constant_elasticity": ConstantElasticityDemand,
    "log_linear": LogLinearSpreadDemand,
    "logit": LogitSpreadDemand,
}


# -- files ---------------------------------------------------------------------


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> Record:
    out: Record = {}
    for key, value in pairs:
        if key in out:
            raise BondEngineError(f"duplicate key {key!r} in JSON input")
        out[key] = value
    return out


def _reject_constant(token: str) -> None:
    raise BondEngineError(f"{token} is not allowed in JSON input")


def read_json(path: str | Path) -> Any:
    """Strict JSON: Decimal numbers, no NaN or Infinity, no duplicate keys."""
    try:
        return json.loads(
            Path(path).read_text(encoding="utf-8-sig"), parse_float=Decimal,
            parse_constant=_reject_constant, object_pairs_hook=_reject_duplicates,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BondEngineError(f"cannot read {path}: {exc}") from None


def read_records(path: str | Path) -> list[Record]:
    """Batch input: a JSON list of objects, or CSV with a header row."""
    if Path(path).suffix.lower() == ".json":
        data = read_json(path)
        if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
            raise BondEngineError(f"{path}: expected a JSON list of objects")
        return data
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            names = reader.fieldnames or []
            if len(set(names)) != len(names):
                raise BondEngineError(f"{path}: duplicate column names")
            return [_from_csv_row(row) for row in reader]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise BondEngineError(f"cannot read {path}: {exc}") from None


def _from_csv_row(row: Mapping[Any, Any]) -> Record:
    """Drop empty cells and rename nested fields.

    Schedules are written ``date:value;date:value``. Structure errors are kept
    in the record, so one malformed row cannot stop the rest of a batch.
    """
    if None in row or None in row.values():
        return {"bond_id": row.get("bond_id"), "_error": "wrong number of columns"}
    out: Record = {k.strip(): v.strip() for k, v in row.items() if v.strip()}
    try:
        for name, value_key in (("calls", "price"), ("puts", "price"), ("instalments", "amount")):
            if name in out:
                cells = [cell.split(":") for cell in out[name].split(";")]
                out[name] = [{"date": when.strip(), value_key: value.strip()} for when, value in cells]
    except ValueError:
        return {"bond_id": out.get("bond_id"), "_error": f"{name}: expected date:value;date:value"}
    if "amortization" in out:
        amortization: Record = {"kind": out["amortization"]}
        if "instalments" in out:
            amortization["instalments"] = out.pop("instalments")
        out["amortization"] = amortization
    floating = {k: out.pop(f"floating_{k}") for k in ("spread", "current_fixing", "floor") if f"floating_{k}" in out}
    if floating:
        out["floating"] = floating
    return out


# -- field helpers -------------------------------------------------------------


def _check_keys(data: Any, allowed: Iterable[str], where: str, error: type[BondEngineError]) -> None:
    if not isinstance(data, dict):
        raise error(f"{where}: expected an object")
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise error(f"{where}: unknown field(s) {', '.join(map(str, unknown))}")


def _enum(kind: type[E], value: Any, field: str, error: type[BondEngineError]) -> E:
    """Match an enum member by value or name, ignoring case."""
    text = str(value).strip().upper()
    for member in kind:
        if text in (str(member.value).upper(), member.name):
            return member
    raise error(f"{field}: {value!r} is not one of {', '.join(str(m.value) for m in kind)}")


def _day_count(value: Any) -> DayCount:
    text = str(value).strip().upper()
    if text in ("ACT/ACT", "ACTUAL/ACTUAL"):
        raise TermSheetError("day_count: ACT/ACT is ambiguous, use 'ACT/ACT ICMA' or 'ACT/ACT ISDA'")
    return _DAY_COUNT_ALIASES.get(text) or _enum(DayCount, value, "day_count", TermSheetError)


def _integer(value: Any, field: str, error: type[BondEngineError]) -> int:
    number = to_decimal(value, field, error)
    if number != number.to_integral_value() or abs(number) > 10**6:
        raise error(f"{field}: expected a whole number, got {value!r}")
    return int(number)


def _boolean(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "false"):
        return text == "true"
    raise TermSheetError(f"{field}: expected true or false, got {value!r}")


def _frequency(value: Any) -> Frequency:
    if isinstance(value, str) and value.strip().upper() in Frequency.__members__:
        return Frequency[value.strip().upper()]
    try:
        return Frequency(_integer(value, "frequency", TermSheetError))
    except ValueError as exc:
        if isinstance(exc, TermSheetError):
            raise
        raise TermSheetError(f"frequency: must be 0, 1, 2, 4 or 12, got {value!r}") from None


def _dated_values(rows: Any, value_key: str, where: str) -> list[tuple[Any, Any]]:
    if not isinstance(rows, list):
        raise TermSheetError(f"{where}: expected a list")
    for row in rows:
        _check_keys(row, ("date", value_key), where, TermSheetError)
        if len(row) != 2:
            raise TermSheetError(f"{where}: each entry needs 'date' and '{value_key}'")
    return [(parse_date(r["date"], where, TermSheetError), r[value_key]) for r in rows]


def _rights(rows: Any, where: str) -> tuple[ExerciseRight, ...]:
    return tuple(ExerciseRight(when, price) for when, price in _dated_values(rows, "price", where))


def _amortization(data: Any) -> Amortization:
    _check_keys(data, ("kind", "instalments"), "amortization", TermSheetError)
    rows = _dated_values(data.get("instalments", []), "amount", "instalments")
    return Amortization(
        _enum(AmortizationKind, data.get("kind"), "amortization kind", TermSheetError),
        tuple((when, to_decimal(amount, "instalment", TermSheetError)) for when, amount in rows),
    )


def _floating(data: Any) -> FloatingTerms:
    _check_keys(data, ("spread", "current_fixing", "floor"), "floating", TermSheetError)
    return FloatingTerms(**data)


# -- domain objects ------------------------------------------------------------

_REQUIRED = ("bond_id", "issue_date", "maturity_date", "frequency", "day_count")


def term_sheet_from_dict(data: Record, calendars: Calendars | None = None) -> TermSheet:
    """Build a validated term sheet; every field outside the model is rejected."""
    known = {"WEEKENDS": WEEKENDS_ONLY, **(calendars or {})}

    def calendar(name: Any) -> HolidayCalendar:
        if name not in known:
            raise TermSheetError(f"calendar: {name!r} is not defined (known: {', '.join(sorted(known))})")
        return known[name]

    converters: dict[str, Callable[[Any], Any]] = {
        "frequency": _frequency,
        "day_count": _day_count,
        "coupon_basis": lambda v: _enum(CouponBasis, v, "coupon_basis", TermSheetError),
        "yield_frequency": lambda v: _integer(v, "yield_frequency", TermSheetError),
        "business_day": lambda v: _enum(BusinessDayConvention, v, "business_day", TermSheetError),
        "calendar": calendar,
        "end_of_month": lambda v: _boolean(v, "end_of_month"),
        "adjust_accrual": lambda v: _boolean(v, "adjust_accrual"),
        "ex_coupon_business_days": lambda v: _boolean(v, "ex_coupon_business_days"),
        "ex_coupon_days": lambda v: _integer(v, "ex_coupon_days", TermSheetError),
        "stub": lambda v: _enum(StubRule, v, "stub", TermSheetError),
        "call_style": lambda v: _enum(CallStyle, v, "call_style", TermSheetError),
        "calls": lambda v: _rights(v, "calls"),
        "puts": lambda v: _rights(v, "puts"),
        "amortization": _amortization,
        "floating": _floating,
    }
    _check_keys(data, TermSheet.__dataclass_fields__, "term sheet", TermSheetError)
    missing = [name for name in _REQUIRED if data.get(name) is None]
    if missing:
        raise TermSheetError(f"term sheet: missing field(s) {', '.join(missing)}")
    converted: Record = {
        name: converters[name](value) if name in converters else value
        for name, value in data.items() if value is not None
    }
    return TermSheet(**converted)


def calendars_from_dict(data: Any) -> dict[str, HolidayCalendar]:
    """``{"NAME": {"weekend": [5, 6], "holidays": ["2025-01-26", ...]}}``"""
    if not isinstance(data, dict):
        raise TermSheetError("calendars: expected an object of named calendars")
    out = {}
    for name, spec in data.items():
        _check_keys(spec, ("weekend", "holidays"), f"calendar {name}", TermSheetError)
        holidays = frozenset(parse_date(d, f"calendar {name}", TermSheetError) for d in spec.get("holidays", []))
        weekend = tuple(_integer(d, f"calendar {name} weekend", TermSheetError) for d in spec.get("weekend", [5, 6]))
        out[name] = HolidayCalendar(name, holidays, weekend)
    return out


_CURVE_FIELDS = (
    "as_of", "type", "interpolation", "compounding", "frequency", "points", "credit_spread",
    "max_age_days", "extrapolate", "currency",
)


def market_from_dict(data: Any) -> MarketSnapshot:
    """Curve file: ``type`` is "zero" (default) or "par"; points are tenor/rate pairs."""
    _check_keys(data, _CURVE_FIELDS, "curve", MarketDataError)
    as_of = parse_date(data.get("as_of"), "curve as_of", MarketDataError)
    points = data.get("points")
    if not isinstance(points, list) or not points:
        raise MarketDataError("curve: 'points' must be a non-empty list")
    for point in points:
        _check_keys(point, ("tenor", "rate"), "curve point", MarketDataError)
    times = [tenor_years(p.get("tenor")) for p in points]
    rates = [p.get("rate") for p in points]
    kind = data.get("type", "zero")
    if kind == "par":
        if "compounding" in data:
            raise MarketDataError("curve: par curves take 'frequency', not 'compounding'")
        frequency = _integer(data.get("frequency"), "curve frequency", MarketDataError)
        times, rates = bootstrap_par_yields(times, rates, frequency)
        compounding = 0
    elif kind == "zero":
        if "frequency" in data:
            raise MarketDataError("curve: zero curves take 'compounding', not 'frequency'")
        compounding = _integer(data.get("compounding", 0), "curve compounding", MarketDataError)
    else:
        raise MarketDataError(f"curve: type must be 'zero' or 'par', got {kind!r}")
    extrapolate = data.get("extrapolate", True)
    if not isinstance(extrapolate, bool):
        raise MarketDataError("curve: extrapolate must be true or false")
    scheme = _enum(Interpolation, data.get("interpolation", "LINEAR_ZERO"), "interpolation", MarketDataError)
    curve = DiscountCurve.from_zero_rates(
        as_of, times, rates, scheme, compounding=compounding, allow_extrapolation=extrapolate
    )
    return MarketSnapshot(
        curve, to_decimal(data.get("credit_spread", 0), "credit_spread", MarketDataError),
        _integer(data.get("max_age_days", DEFAULT_MAX_AGE_DAYS), "max_age_days", MarketDataError),
        data.get("currency"),
    )


def demand_from_dict(data: Any) -> DemandModel:
    """``{"model": "logit", ...parameters}``; every parameter is mandatory."""
    if not isinstance(data, dict) or data.get("model") not in _DEMAND_MODELS:
        raise DemandModelError(f"demand: 'model' must be one of {', '.join(_DEMAND_MODELS)}")
    model = _DEMAND_MODELS[data["model"]]
    parameters = {k: v for k, v in data.items() if k != "model"}
    expected = {f.name for f in fields(model)}
    if set(parameters) != expected:
        raise DemandModelError(
            f"demand: model {data['model']} takes exactly {', '.join(sorted(expected))}; "
            f"got {', '.join(sorted(parameters)) or 'nothing'}"
        )
    return model(**parameters)
