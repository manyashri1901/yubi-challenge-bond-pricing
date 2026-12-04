"""Business-day calendars and roll conventions.

No national holiday tables are embedded: holidays change by government notice,
so they are data supplied by the user (see ``src/sample_data/calendars.json``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum

from src.errors import TermSheetError

_ONE_DAY = timedelta(days=1)


class BusinessDayConvention(Enum):
    """What to do when a payment date is not a business day."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable (hence hashable and cacheable) calendar.

    ``weekend`` uses Monday=0 ... Sunday=6, so (4, 5) models a Gulf weekend.
    """

    name: str = "WEEKENDS"
    holidays: frozenset[date] = frozenset()
    weekend: tuple[int, ...] = (5, 6)

    def __post_init__(self) -> None:
        days = set(self.weekend)
        if not days <= set(range(7)) or len(days) == 7:
            raise TermSheetError(
                f"calendar {self.name}: weekend must be weekday numbers 0-6 and leave a "
                f"working day, got {self.weekend}"
            )

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def _roll(self, d: date, step: timedelta) -> date:
        while not self.is_business_day(d):
            d += step
        return d

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Apply a roll convention to ``d``."""
        if convention is BusinessDayConvention.UNADJUSTED:
            return d
        if convention is BusinessDayConvention.PRECEDING:
            return self._roll(d, -_ONE_DAY)
        rolled = self._roll(d, _ONE_DAY)
        if convention is BusinessDayConvention.MODIFIED_FOLLOWING and rolled.month != d.month:
            return self._roll(d, -_ONE_DAY)
        return rolled

    def add_business_days(self, d: date, count: int) -> date:
        """Move ``count`` business days; a zero shift rolls forward if needed."""
        if count == 0:
            return self._roll(d, _ONE_DAY)
        step = _ONE_DAY if count > 0 else -_ONE_DAY
        for _ in range(abs(count)):
            d = self._roll(d + step, step)
        return d


WEEKENDS_ONLY = HolidayCalendar()
