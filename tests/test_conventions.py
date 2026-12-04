"""Day counts (published known answers), month arithmetic and calendars."""

from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from src.conventions.calendars import BusinessDayConvention as BDC
from src.conventions.calendars import WEEKENDS_ONLY, HolidayCalendar
from src.conventions.dates import add_months, is_month_end, parse_date
from src.conventions.daycount import DayCount, days_30_360_us, days_30e_360, year_fraction
from src.errors import BondEngineError, TermSheetError


def d(text: str) -> date:
    return date.fromisoformat(text)


# Worked examples from the ISDA paper "EMU and Market Conventions: Recent
# Developments" (1998): start, end, ICMA notional dates, frequency, ISDA, ICMA.
ISDA_PAPER = [
    ("2003-11-01", "2004-05-01", ["2003-11-01", "2004-05-01"], 2, "0.497724380567", "0.5"),
    ("1999-02-01", "1999-07-01", ["1998-07-01", "1999-07-01"], 1, "0.410958904110", "0.410958904110"),
    ("1999-07-01", "2000-07-01", ["1999-07-01", "2000-07-01"], 1, "1.001377348604", "1"),
    ("2002-08-15", "2003-07-15", ["2002-07-15", "2003-01-15", "2003-07-15"], 2, "0.915068493151", "0.915760869565"),
    ("2003-07-15", "2004-01-15", ["2003-07-15", "2004-01-15"], 2, "0.504004790778", "0.5"),
    ("1999-07-30", "2000-01-30", ["1999-07-30", "2000-01-30"], 2, "0.503892506924", "0.5"),
    ("2000-01-30", "2000-06-30", ["2000-01-30", "2000-07-30"], 2, "0.415300546448", "0.417582417582"),
    ("1999-11-30", "2000-04-30", ["1999-11-30", "2000-02-29", "2000-05-31"], 4, "0.415540085335", "0.415760869565"),
]


@pytest.mark.parametrize("start,end,quasi,freq,isda,icma", ISDA_PAPER)
def test_act_act_published_examples(start, end, quasi, freq, isda, icma):
    tol = Decimal("1e-12")
    got_isda = year_fraction(DayCount.ACT_ACT_ISDA, d(start), d(end))
    got_icma = year_fraction(
        DayCount.ACT_ACT_ICMA, d(start), d(end), quasi_dates=[d(q) for q in quasi], frequency=freq
    )
    assert abs(got_isda - Decimal(isda)) < tol
    assert abs(got_icma - Decimal(icma)) < tol


# start, end, 30E/360, 30/360 US without EOM rule, 30/360 US with EOM rule
THIRTY_360 = [
    ("2006-08-20", "2007-02-20", 180, 180, 180),
    ("2006-08-31", "2007-02-28", 178, 178, 178),
    ("2007-02-28", "2007-08-31", 182, 183, 180),
    ("2007-08-31", "2008-02-29", 179, 179, 179),
    ("2008-02-29", "2008-08-31", 181, 182, 180),
    ("2008-02-29", "2009-02-28", 359, 359, 360),
    ("2006-01-31", "2006-02-28", 28, 28, 28),
    ("2006-02-28", "2006-03-03", 5, 5, 3),
    ("2006-09-30", "2006-10-31", 30, 30, 30),
    ("2006-09-29", "2006-10-31", 31, 32, 32),
    ("2006-10-31", "2006-11-28", 28, 28, 28),
    ("2008-02-28", "2008-08-31", 182, 183, 183),  # 28 Feb is not month-end in a leap year
]


@pytest.mark.parametrize("start,end,e30,us,us_eom", THIRTY_360)
def test_thirty_360_month_end_and_february(start, end, e30, us, us_eom):
    assert days_30e_360(d(start), d(end)) == e30
    assert days_30_360_us(d(start), d(end)) == us
    assert days_30_360_us(d(start), d(end), end_of_month=True) == us_eom


def test_actual_fixed_denominators_across_leap_day():
    assert year_fraction(DayCount.ACT_360, d("2024-02-28"), d("2024-03-01")) * 360 == 2
    assert year_fraction(DayCount.ACT_365F, d("2023-02-28"), d("2024-02-28")) == 1
    assert year_fraction(DayCount.ACT_365F, d("2024-01-01"), d("2025-01-01")) > 1


def test_isda_multi_year_span():
    got = year_fraction(DayCount.ACT_ACT_ISDA, d("2019-07-01"), d("2025-07-01"))
    assert abs(got - (Decimal(184) / 365 + 5 + Decimal(181) / 365)) < Decimal("1e-30")


dates = st.dates(date(1950, 1, 1), date(2150, 1, 1))


@given(dates, dates, st.sampled_from([c for c in DayCount if c is not DayCount.ACT_ACT_ICMA]))
def test_year_fraction_non_negative_and_close_to_calendar_time(a, b, convention):
    a, b = min(a, b), max(a, b)
    fraction = year_fraction(convention, a, b)
    years = Decimal((b - a).days) / Decimal("365.25")
    assert fraction >= 0
    assert abs(fraction - years) <= Decimal("0.02") + years * Decimal("0.015")


def test_reversed_dates_and_missing_icma_grid_rejected():
    with pytest.raises(BondEngineError, match="start <= end"):
        year_fraction(DayCount.ACT_360, d("2025-01-02"), d("2025-01-01"))
    with pytest.raises(BondEngineError, match="ICMA"):
        year_fraction(DayCount.ACT_ACT_ICMA, d("2025-01-01"), d("2025-01-02"))
    with pytest.raises(BondEngineError, match="cover"):
        year_fraction(
            DayCount.ACT_ACT_ICMA, d("2024-01-01"), d("2025-01-01"),
            quasi_dates=[d("2024-06-01"), d("2025-06-01")], frequency=1,
        )


def test_add_months_clipping_and_eom():
    assert add_months(d("2024-01-31"), 1) == d("2024-02-29")
    assert add_months(d("2023-08-31"), 6) == d("2024-02-29")
    assert add_months(d("2024-04-30"), 6) == d("2024-10-30")
    assert add_months(d("2024-04-30"), 6, end_of_month=True) == d("2024-10-31")
    assert add_months(d("2024-02-29"), -12) == d("2023-02-28")
    assert add_months(d("2024-02-28"), 12, end_of_month=True) == d("2025-02-28")


@given(dates, st.integers(-600, 600))
def test_eom_rule_preserves_month_end(start, months):
    shifted = add_months(start, months, end_of_month=True)
    if is_month_end(start):
        assert is_month_end(shifted)


def test_business_day_rolls():
    saturday = d("2025-05-31")  # last day of the month
    assert WEEKENDS_ONLY.adjust(saturday, BDC.UNADJUSTED) == saturday
    assert WEEKENDS_ONLY.adjust(saturday, BDC.FOLLOWING) == d("2025-06-02")
    assert WEEKENDS_ONLY.adjust(saturday, BDC.MODIFIED_FOLLOWING) == d("2025-05-30")
    assert WEEKENDS_ONLY.adjust(saturday, BDC.PRECEDING) == d("2025-05-30")


def test_pluggable_holidays_and_weekends():
    cal = HolidayCalendar("X", frozenset({d("2025-06-02")}))
    assert cal.adjust(d("2025-05-31"), BDC.FOLLOWING) == d("2025-06-03")
    assert cal.add_business_days(d("2025-05-30"), 1) == d("2025-06-03")
    assert cal.add_business_days(d("2025-06-03"), -1) == d("2025-05-30")
    assert cal.add_business_days(d("2025-05-31"), 0) == d("2025-06-03")
    gulf = HolidayCalendar("GULF", weekend=(4, 5))
    assert not gulf.is_business_day(d("2025-05-30")) and gulf.is_business_day(d("2025-06-01"))
    with pytest.raises(TermSheetError, match="working day"):
        HolidayCalendar("NEVER", weekend=tuple(range(7)))


@pytest.mark.parametrize("bad", ["2025-02-30", "01/02/2025", "", None, 20250101, "1850-01-01", "2025-1-1"])
def test_bad_dates_rejected(bad):
    with pytest.raises(BondEngineError):
        parse_date(bad, "field")
