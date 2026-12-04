"""Calendar-month arithmetic shared by schedules and tenors."""

from __future__ import annotations

from calendar import monthrange
from datetime import date

from src.errors import BondEngineError

# Supported civil-date window. It bounds every schedule and every day table;
# dates outside it are far more likely to be typos than bonds.
MIN_YEAR = 1900
MAX_YEAR = 2400


def is_month_end(d: date) -> bool:
    """True if ``d`` is the last calendar day of its month."""
    return d.day == monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, *, end_of_month: bool = False) -> date:
    """Shift ``d`` by whole months, clipping to the target month's length.

    With ``end_of_month`` a month-end date maps to a month-end date (the EOM
    rule: 30-Apr + 6M = 31-Oct). Always shift from a fixed anchor, never
    iteratively, or 31-Jan -> 28-Feb -> 28-Mar drift appears.
    """
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    length = monthrange(year, month + 1)[1]
    if end_of_month and is_month_end(d):
        return date(year, month + 1, length)
    return date(year, month + 1, min(d.day, length))


def parse_date(value: object, field: str, error: type[BondEngineError] = BondEngineError) -> date:
    """Parse an ISO ``YYYY-MM-DD`` string (or pass a date through)."""
    if type(value) is date:
        parsed = value
    else:
        try:
            if not isinstance(value, str) or len(value.strip()) != 10:
                raise ValueError
            parsed = date.fromisoformat(value.strip())
        except ValueError:
            raise error(f"{field}: expected a YYYY-MM-DD date, got {value!r}") from None
    if not MIN_YEAR <= parsed.year < MAX_YEAR:
        raise error(f"{field}: year must be in [{MIN_YEAR}, {MAX_YEAR}), got {parsed}")
    return parsed
