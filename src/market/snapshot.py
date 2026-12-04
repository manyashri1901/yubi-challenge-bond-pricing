"""Market snapshot: a curve plus the rules for when it may be used."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from src.conventions.calendars import HolidayCalendar
from src.errors import MarketDataError, StaleMarketDataError
from src.market.curve import DiscountCurve
from src.numeric import ZERO

DEFAULT_MAX_AGE_DAYS = 5  # long weekend plus T+1; override per curve file


@dataclass(frozen=True)
class MarketSnapshot:
    """Curve, default credit spread (continuous, fraction) and a staleness limit."""

    curve: DiscountCurve
    credit_spread: Decimal = ZERO
    max_age_days: int = DEFAULT_MAX_AGE_DAYS
    currency: str | None = None  # None: not stated, so not checked

    def __post_init__(self) -> None:
        if abs(self.credit_spread) >= 1:
            raise MarketDataError(f"credit_spread: expected a fraction, got {self.credit_spread}")
        if isinstance(self.max_age_days, bool) or not isinstance(self.max_age_days, int) or self.max_age_days < 0:
            raise MarketDataError(f"max_age_days: must be a non-negative integer, got {self.max_age_days!r}")

    def require_usable(self, on: date) -> None:
        """Raise unless the curve is neither from the future nor older than allowed.

        The reference is the date being priced for, never the wall clock, so a
        historical run gives the same answer tomorrow.
        """
        age = (on - self.curve.as_of).days
        if age < 0:
            raise MarketDataError(f"curve dated {self.curve.as_of} is after {on}")
        if age > self.max_age_days:
            raise StaleMarketDataError(
                f"curve dated {self.curve.as_of} is {age} days old on {on} (limit {self.max_age_days})"
            )

    def require_currency(self, currency: str) -> None:
        """Refuse to discount one currency on another's curve."""
        if self.currency is not None and self.currency != currency:
            raise MarketDataError(f"a {currency} bond cannot be valued on a {self.currency} curve")


def settlement_date(trade_date: date, lag_business_days: int, calendar: HolidayCalendar) -> date:
    """T+n settlement on the given calendar."""
    if lag_business_days < 0:
        raise MarketDataError("settlement lag must be >= 0 business days")
    return calendar.add_business_days(trade_date, lag_business_days)
