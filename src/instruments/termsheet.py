"""Validated, immutable description of a bond.

A :class:`TermSheet` that exists is valid: every contradiction is rejected in
``__post_init__``, so downstream code never re-checks contract terms. All
classes are frozen and hashable, which is what makes schedule caching safe.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum, IntEnum

from src.conventions.calendars import WEEKENDS_ONLY, BusinessDayConvention, HolidayCalendar
from src.conventions.dates import parse_date
from src.conventions.daycount import DayCount
from src.errors import TermSheetError
from src.numeric import HUNDRED, ZERO, to_decimal

MAX_FACE = Decimal("1e15")  # keeps currency amounts exact at 20 decimal places
MAX_EX_COUPON_DAYS = 60


class Frequency(IntEnum):
    """Coupons per year."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class StubRule(Enum):
    """Where the irregular period goes when the life is not a whole number of coupons."""

    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


class CouponBasis(Enum):
    """How a full regular coupon is computed.

    PERIODIC pays exactly ``rate / frequency`` each period (government and most
    corporate bonds). DAY_COUNT pays ``rate * year_fraction`` so coupons vary
    with the days in the period (money-market style and floating-rate notes).
    """

    PERIODIC = "PERIODIC"
    DAY_COUNT = "DAY_COUNT"


class AmortizationKind(Enum):
    """How principal is repaid before maturity."""

    LINEAR = "LINEAR"  # equal principal instalments on every coupon date
    ANNUITY = "ANNUITY"  # level total payment (coupon + principal)
    CUSTOM = "CUSTOM"  # explicit sinking-fund schedule


class CallStyle(Enum):
    """BERMUDAN: only on listed dates. AMERICAN: from each listed date onward."""

    BERMUDAN = "BERMUDAN"
    AMERICAN = "AMERICAN"


@dataclass(frozen=True, slots=True)
class Amortization:
    """Principal repayment profile; ``instalments`` (date, amount) for CUSTOM only."""

    kind: AmortizationKind
    instalments: tuple[tuple[date, Decimal], ...] = ()

    def __post_init__(self) -> None:
        if (self.kind is AmortizationKind.CUSTOM) != bool(self.instalments):
            raise TermSheetError("amortization: instalments are required for CUSTOM and only for CUSTOM")


@dataclass(frozen=True, slots=True)
class ExerciseRight:
    """One row of a call or put schedule; ``price`` is per 100 of outstanding principal."""

    date: date
    price: Decimal = HUNDRED

    def __post_init__(self) -> None:
        object.__setattr__(self, "price", to_decimal(self.price, "exercise price", TermSheetError))
        if not ZERO < self.price <= 1000:
            raise TermSheetError(f"exercise price must be in (0, 1000], got {self.price}")


@dataclass(frozen=True, slots=True)
class FloatingTerms:
    """Index + spread coupon. ``current_fixing`` is the index rate already reset
    for the running period; later resets are projected from a supplied curve."""

    spread: Decimal = ZERO
    current_fixing: Decimal | None = None
    floor: Decimal = ZERO  # on the all-in coupon; investors do not pay the issuer

    def __post_init__(self) -> None:
        for name in ("spread", "current_fixing", "floor"):
            value = getattr(self, name)
            if value is not None:
                value = to_decimal(value, f"floating {name}", TermSheetError)
                if abs(value) > 1:
                    raise TermSheetError(f"floating {name}: expected a fraction (0.02 = 2%), got {value}")
                object.__setattr__(self, name, value)
        if self.floor < 0:
            raise TermSheetError("floating floor: must be >= 0")


@dataclass(frozen=True, slots=True, kw_only=True)
class TermSheet:
    """Contract terms of one bond. Rates are fractions (0.05 means 5%)."""

    bond_id: str
    issue_date: date
    maturity_date: date
    face: Decimal = HUNDRED
    coupon_rate: Decimal = ZERO
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCount = DayCount.ACT_ACT_ICMA
    currency: str = "INR"
    coupon_basis: CouponBasis | None = None  # None: market default for the day count
    yield_frequency: int | None = None  # None: coupon frequency (annual for zeros)

    business_day: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    calendar: HolidayCalendar = WEEKENDS_ONLY
    end_of_month: bool = False
    adjust_accrual: bool = False  # True: period ends move with the payment date
    stub: StubRule | None = None
    first_coupon_date: date | None = None
    last_coupon_date: date | None = None  # last coupon before maturity
    ex_coupon_days: int = 0
    ex_coupon_business_days: bool = False

    amortization: Amortization | None = None
    calls: tuple[ExerciseRight, ...] = ()
    puts: tuple[ExerciseRight, ...] = ()
    call_style: CallStyle = CallStyle.BERMUDAN
    floating: FloatingTerms | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.bond_id, str) or not self.bond_id.strip():
            raise TermSheetError("bond_id: must be a non-empty string")
        try:
            self._normalise()
            self._validate_dates()
            self._validate_coupon()
            self._validate_principal_and_options()
        except TermSheetError as exc:
            raise TermSheetError(f"{self.bond_id}: {exc}") from None

    # -- derived properties -------------------------------------------------

    @property
    def is_zero_coupon(self) -> bool:
        return self.frequency is Frequency.ZERO

    @property
    def compounding(self) -> int:
        """Compounding periods per year of the quoted yield."""
        return self.yield_frequency or int(self.frequency) or 1

    @property
    def grid_frequency(self) -> int:
        """Frequency of the notional coupon grid (zeros use the yield's frequency)."""
        return int(self.frequency) or self.compounding

    @property
    def resolved_coupon_basis(self) -> CouponBasis:
        """Explicit basis if given, else the usual one for the day count."""
        if self.coupon_basis is not None:
            return self.coupon_basis
        periodic = self.day_count.is_thirty_360 or self.day_count is DayCount.ACT_ACT_ICMA
        if periodic and self.floating is None and not self.adjust_accrual:
            return CouponBasis.PERIODIC
        return CouponBasis.DAY_COUNT

    # -- validation ---------------------------------------------------------

    def _normalise(self) -> None:
        def put(name: str, value: object) -> None:
            object.__setattr__(self, name, value)

        for name in ("issue_date", "maturity_date", "first_coupon_date", "last_coupon_date"):
            value = getattr(self, name)
            if value is not None:
                put(name, parse_date(value, name, TermSheetError))
            elif name in ("issue_date", "maturity_date"):
                raise TermSheetError(f"{name}: is required")
        put("face", to_decimal(self.face, "face", TermSheetError))
        put("coupon_rate", to_decimal(self.coupon_rate, "coupon_rate", TermSheetError))
        try:
            put("frequency", Frequency(self.frequency))
        except ValueError:
            allowed = [int(f) for f in Frequency]
            raise TermSheetError(f"frequency: must be one of {allowed}, got {self.frequency!r}") from None

    def _validate_dates(self) -> None:
        if self.maturity_date <= self.issue_date:
            raise TermSheetError(
                f"maturity_date {self.maturity_date} must be after issue_date {self.issue_date}"
            )
        explicit = [d for d in (self.first_coupon_date, self.last_coupon_date) if d is not None]
        if explicit and self.stub is not None:
            raise TermSheetError("give either a stub rule or explicit first/last coupon dates, not both")
        if explicit and self.is_zero_coupon:
            raise TermSheetError("zero-coupon bonds have no first/last coupon date")
        for d in explicit:
            if not self.issue_date < d < self.maturity_date:
                raise TermSheetError(f"first/last coupon date {d} must lie strictly inside the bond's life")
        if len(explicit) == 2 and explicit[0] > explicit[1]:
            raise TermSheetError("first_coupon_date must not be after last_coupon_date")
        ex = self.ex_coupon_days
        if isinstance(ex, bool) or not isinstance(ex, int) or not 0 <= ex <= MAX_EX_COUPON_DAYS:
            raise TermSheetError(f"ex_coupon_days: must be an integer in [0, {MAX_EX_COUPON_DAYS}]")

    def _validate_coupon(self) -> None:
        if not ZERO < self.face <= MAX_FACE:
            raise TermSheetError(f"face: must be in (0, {MAX_FACE}], got {self.face}")
        if not ZERO <= self.coupon_rate <= 1:
            raise TermSheetError(
                f"coupon_rate: expected a fraction in [0, 1] (0.05 = 5%), got {self.coupon_rate}"
            )
        ccy = self.currency
        if not (isinstance(ccy, str) and len(ccy) == 3 and ccy.isascii() and ccy.isalpha() and ccy.isupper()):
            raise TermSheetError(f"currency: expected a three-letter ISO code, got {ccy!r}")
        if self.yield_frequency is not None and self.yield_frequency not in (1, 2, 4, 12):
            raise TermSheetError(f"yield_frequency: must be 1, 2, 4 or 12, got {self.yield_frequency!r}")
        if self.is_zero_coupon and self.coupon_rate != 0:
            raise TermSheetError("a zero-coupon bond (frequency 0) cannot have a coupon_rate")
        if self.adjust_accrual and self.coupon_basis is CouponBasis.PERIODIC:
            raise TermSheetError("adjust_accrual needs DAY_COUNT coupons: PERIODIC ignores period length")
        if self.floating is not None:
            if self.is_zero_coupon:
                raise TermSheetError("a floating-rate note needs a coupon frequency")
            if self.coupon_rate != 0:
                raise TermSheetError("a floating-rate note takes its coupon from 'floating', not coupon_rate")
            if self.coupon_basis is CouponBasis.PERIODIC:
                raise TermSheetError("floating-rate coupons always use DAY_COUNT basis")

    def _validate_principal_and_options(self) -> None:
        amort = self.amortization
        if amort is not None:
            if self.is_zero_coupon:
                raise TermSheetError("amortization needs a coupon schedule; frequency is 0")
            if amort.kind is AmortizationKind.ANNUITY and self.resolved_coupon_basis is not CouponBasis.PERIODIC:
                raise TermSheetError("ANNUITY amortization needs fixed PERIODIC coupons")
        for label, rights in (("call", self.calls), ("put", self.puts)):
            previous = self.issue_date
            for right in rights:
                if not previous < right.date < self.maturity_date:
                    raise TermSheetError(
                        f"{label} dates must be strictly increasing and inside the bond's life, "
                        f"got {right.date}"
                    )
                previous = right.date
