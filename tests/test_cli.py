"""File loading, the batch job and the command line."""

import csv
import json
from decimal import Decimal
from pathlib import Path

import pytest

from src.batch.job import OUTPUT_FIELDS, run_job
from src.batch.portfolio import CompiledPortfolio
from src.cli import main
from src.demand.models import LogitSpreadDemand
from src.errors import BondEngineError, DemandModelError, MarketDataError, TermSheetError
from src.loaders import (
    calendars_from_dict,
    demand_from_dict,
    market_from_dict,
    read_json,
    read_records,
    term_sheet_from_dict,
)
from src.pricing.engine import price_from_curve, price_from_yield
from tests.factories import d

DATA = Path(__file__).resolve().parents[1] / "src" / "sample_data"
SETTLE = "2025-06-16"
TERMS = {
    "bond_id": "X", "issue_date": "2024-03-15", "maturity_date": "2034-03-15", "frequency": 2,
    "coupon_rate": Decimal("0.06"), "day_count": "ACT/ACT ICMA",
}
CURVE = {"as_of": "2025-06-13", "points": [{"tenor": "1Y", "rate": Decimal("0.05")}]}


def cli(capsys, *args):
    code = main([str(a) for a in args])
    out = capsys.readouterr()
    return code, out.out, out.err


def single(command, *extra):
    return (command, "--termsheet", DATA / "termsheet.json", "--calendars", DATA / "calendars.json",
            "--settlement", SETTLE, *extra)


# -- commands ------------------------------------------------------------------


def test_price_command(capsys):
    code, out, _ = cli(capsys, *single("price", "--curve", DATA / "curve.json", "--json"))
    result = json.loads(out)
    assert code == 0 and result["z_spread"] == "0.0085" and result["yield_to_worst"]["kind"] == "CALL"
    assert Decimal(result["clean_price"]) + Decimal(result["accrued_interest"]) == Decimal(result["dirty_price"])
    code, out, _ = cli(capsys, *single("price", "--yield", "0.0815"))
    assert code == 0 and "Yield to worst" in out and "Modified duration" in out
    code, out, _ = cli(capsys, *single("price", "--clean-price", "101.5", "--curve", DATA / "curve.json"))
    assert code == 0 and "101.50000000" in out and "Z-spread" in out


def test_trade_date_settles_on_the_bond_calendar(capsys):
    args = ["price", "--termsheet", DATA / "termsheet.json", "--calendars", DATA / "calendars.json",
            "--trade-date", "2025-08-14", "--yield", "0.08", "--json"]
    _, out, _ = cli(capsys, *args)  # the 15th is a holiday, then a weekend
    assert json.loads(out)["settlement"] == "2025-08-18"


def test_schedule_command(capsys):
    code, out, _ = cli(capsys, *single("schedule", "--json"))
    flows = json.loads(out)["cash_flows"]
    assert code == 0 and len(flows) == 20 and flows[-1]["amount_per_100"] == "104.075"
    assert flows[-1]["pay_date"] == "2035-03-30"  # 31 March 2035 is a Saturday: modified following
    assert "Payment date" in cli(capsys, *single("schedule"))[1]


def test_elasticity_command(capsys):
    common = single("elasticity", "--yield", "0.08", "--price-low", 70, "--price-high", 140)
    code, out, _ = cli(capsys, *common, "--demand", DATA / "demand.json", "--issue-size", "5e9", "--json")
    result = json.loads(out)
    assert code == 0 and Decimal(result["elasticity"]["point"]["elasticity"]) < 0
    assert abs(Decimal(result["market_clearing"]["quantity"]) - Decimal("5e9")) < Decimal("1e-6")
    code, out, _ = cli(capsys, *common, "--model", "constant_elasticity", "--param", "scale=1e12",
                       "--param", "elasticity=3", "--funding-cost", "60")
    assert code == 0 and "-3.000000" in out and "90.000000 (interior optimum)" in out


@pytest.mark.parametrize("extra,message", [
    ([], "either --demand"),
    (["--model", "logit", "--param", "x"], "NAME=VALUE"),
    (["--model", "logit", "--param", "market_size=1"], "takes exactly"),
    (["--demand", DATA / "demand.json", "--param", "a=1"], "goes with --model"),
    (["--demand", DATA / "demand.json", "--price-low", "90"], "go together"),
    (["--demand", DATA / "demand.json", "--issue-size", "90"], "needs --price-low"),
])
def test_elasticity_argument_errors(capsys, extra, message):
    code, out, err = cli(capsys, *single("elasticity", "--yield", "0.08", *extra))
    assert code == 2 and message in err and not out


def test_batch_command(capsys, tmp_path):
    target = tmp_path / "out.csv"
    code, _, err = cli(capsys, "batch", "--input", DATA / "portfolio.csv", "--curve", DATA / "par_curve.json",
                       "--settlement", SETTLE, "--output", target)
    assert code == 1 and "4 priced, 1 rejected" in err
    rows = list(csv.DictReader(target.open(newline="")))
    assert tuple(rows[0]) == OUTPUT_FIELDS and [r["status"] for r in rows] == ["OK"] * 4 + ["ERROR"]
    assert "settlement" in rows[-1]["message"] and rows[-1]["clean_price"] == ""
    target = tmp_path / "out.json"
    code, _, _ = cli(capsys, "batch", "--input", DATA / "portfolio.json", "--curve", DATA / "curve.json",
                     "--calendars", DATA / "calendars.json", "--settlement", SETTLE, "--output", target)
    assert code == 0 and len(json.loads(target.read_text())) == 11


@pytest.mark.parametrize("args,message", [
    (("price", "--termsheet", "missing.json", "--settlement", SETTLE, "--yield", "0.05"), "cannot read"),
    (single("price"), "--yield"),
    (single("price", "--yield", "abc"), "number"),
    (single("price", "--yield", "0.05", "--trade-date", SETTLE), "not both"),
    (("price", "--termsheet", DATA / "termsheet.json", "--calendars", DATA / "calendars.json",
      "--yield", "0.05"), "--settlement is required"),
    (("price", "--termsheet", DATA / "termsheet.json", "--settlement", SETTLE, "--yield", "0.05"), "not defined"),
    (("batch", "--input", DATA / "portfolio.csv", "--settlement", "2025-13-01"), "YYYY-MM-DD"),
    (("batch", "--input", DATA / "portfolio.csv", "--settlement", "2026-01-01", "--curve", DATA / "curve.json"),
     "days old"),
])
def test_user_errors_exit_with_code_2_and_one_line(capsys, args, message):
    code, out, err = cli(capsys, *args)
    assert code == 2 and message in err and not out and err.count("\n") == 1


# -- batch job isolation -------------------------------------------------------


def test_every_bad_record_is_reported_and_good_ones_still_price():
    good = {**TERMS, "quote_type": "yield", "quote": "0.07"}
    records = [
        good,
        {**good, "quote_type": "price"},
        {**good, "quote": None},
        {**good, "coupon_rate": "6"},
        {**good, "typo_field": 1},
        {**good, "quote": "-5"},
        {**good, "maturity_date": "2025-01-01"},
        {"bond_id": "EMPTY"},
        {**good, "quote_type": "spread"},
        {**good, "quote_type": "clean_price", "quote": "-1"},
        {**good, "day_count": "ACT/ACT"},
        {**good, "frequency": 4, "coupon_rate": 0, "floating": {"spread": "0.01"}},
        good,
    ]
    rows = run_job(records, d(SETTLE))
    assert [r["status"] for r in rows] == ["OK", *["ERROR"] * 11, "OK"]
    assert all(r["message"] for r in rows[1:-1]) and rows[0] == rows[-1]
    expected = price_from_yield(term_sheet_from_dict(TERMS), d(SETTLE), "0.07")
    assert abs(rows[0]["clean_price"] - float(expected.clean_price)) < 1e-11


def test_malformed_csv_rows_are_isolated(tmp_path):
    path = tmp_path / "in.csv"
    header = "bond_id,issue_date,maturity_date,coupon_rate,frequency,day_count,calls,quote_type,quote\n"
    path.write_text(header + "A,2024-03-15,2034-03-15,0.06,2,30/360,,yield,0.06\n"
                    "B,2024-03-15,2034-03-15\nC,2024-03-15,2034-03-15,0.06,2,30/360,2030-03-15,yield,0.06\n"
                    "D,2024-03-15,2034-03-15,0.06,2,30/360,,yield,0.06,extra\n")
    rows = run_job(read_records(path), d(SETTLE))
    assert [r["status"] for r in rows] == ["OK", "ERROR", "ERROR", "ERROR"]
    assert "columns" in rows[1]["message"] and "date:value" in rows[2]["message"]


def test_batch_reports_curve_extrapolation():
    record = {**TERMS, "quote_type": "spread", "quote": 0}
    row = run_job([record], d(SETTLE), market=market_from_dict(CURVE))[0]
    assert row["status"] == "OK" and "extrapolated" in row["message"]


def test_currency_mismatch_rejected():
    market = market_from_dict({**CURVE, "currency": "USD"})
    with pytest.raises(MarketDataError, match="INR bond"):
        price_from_curve(term_sheet_from_dict(TERMS), d(SETTLE), market)
    with pytest.raises(MarketDataError, match="INR bond"):
        CompiledPortfolio.from_term_sheets([term_sheet_from_dict(TERMS)], d(SETTLE)).price_from_curve(market)
    row = run_job([{**TERMS, "quote_type": "spread", "quote": 0}], d(SETTLE), market=market)[0]
    assert row["status"] == "ERROR" and "USD curve" in row["message"]


# -- loaders -------------------------------------------------------------------


def test_numbers_survive_json_without_binary_rounding(tmp_path):
    path = tmp_path / "t.json"
    path.write_text('{"a": 0.1234567890123456789012345}')
    assert read_json(path)["a"] == Decimal("0.1234567890123456789012345")


@pytest.mark.parametrize("text", ['{"a": NaN}', '{"a": Infinity}', '{"a": 1, "a": 2}', "{", ""])
def test_unsafe_json_rejected(tmp_path, text):
    path = tmp_path / "t.json"
    path.write_text(text)
    with pytest.raises(BondEngineError):
        read_json(path)


@pytest.mark.parametrize("change,message", [
    ({"maturty_date": "x"}, "unknown"), ({"day_count": None}, "missing"), ({"day_count": "ACT/ACT"}, "ambiguous"),
    ({"day_count": "BUS/252"}, "not one of"), ({"frequency": 5}, "frequency"), ({"frequency": "2.5"}, "whole"),
    ({"end_of_month": "maybe"}, "true or false"), ({"calendar": "MARS"}, "not defined"),
    ({"calls": "2030"}, "list"), ({"calls": [{"date": "2030-03-15"}]}, "needs"),
    ({"amortization": {"kind": "BALLOON"}}, "not one of"), ({"floating": {"cap": 1}}, "unknown"),
])
def test_term_sheet_field_errors(change, message):
    with pytest.raises(TermSheetError, match=message):
        term_sheet_from_dict({**TERMS, **change})


@pytest.mark.parametrize("change,message", [
    ({"points": []}, "non-empty"), ({"points": [{"tenor": "1Y", "rate": None}]}, "missing"),
    ({"as_of": None}, "as_of"), ({"type": "swap"}, "type"), ({"type": "par"}, "frequency"),
    ({"interpolation": "MAGIC"}, "not one of"), ({"compounding": 3}, "compounding"), ({"rates": 1}, "unknown"),
    ({"frequency": 2}, "compounding"), ({"extrapolate": "yes"}, "extrapolate"), ({"credit_spread": 85}, "fraction"),
    ({"max_age_days": -1}, "max_age_days"),
])
def test_curve_field_errors(change, message):
    with pytest.raises(MarketDataError, match=message):
        market_from_dict({**CURVE, **change})


def test_demand_and_calendar_loading():
    assert isinstance(demand_from_dict(read_json(DATA / "demand.json")), LogitSpreadDemand)
    with pytest.raises(DemandModelError, match="model"):
        demand_from_dict({"model": "guess"})
    calendars = calendars_from_dict(read_json(DATA / "calendars.json"))
    assert not calendars["INDIA_SAMPLE"].is_business_day(d("2030-08-15"))
    with pytest.raises(TermSheetError):
        calendars_from_dict({"X": {"holidays": ["2025-99-01"]}})
