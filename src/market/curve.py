"""Discount curve.

All three interpolation schemes are stored as one thing: a piecewise cubic
polynomial ``h(t)`` where ``h`` is either the zero rate or ``-ln DF``. The
Decimal path and the NumPy path evaluate the same coefficients, so the two
cannot disagree about what "the curve" is.

Time is ACT/365F from the curve date; rates are continuously compounded
internally, so ``DF(t) = exp(-z(t) * t)``.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from src.errors import MarketDataError
from src.numeric import ONE, ZERO, exact, to_decimal

Cubic = tuple[Decimal, Decimal, Decimal, Decimal]
_TENOR = re.compile(r"(\d+)([DWMY])")


class Interpolation(Enum):
    LINEAR_ZERO = "LINEAR_ZERO"
    LOG_LINEAR_DF = "LOG_LINEAR_DF"  # piecewise-constant forwards
    CUBIC_ZERO = "CUBIC_ZERO"  # natural cubic spline on zero rates


@exact
def tenor_years(tenor: object) -> Decimal:
    """'6M' -> 0.5, '10Y' -> 10, '1W' -> 7/365; plain numbers are years."""
    match = _TENOR.fullmatch(tenor.strip().upper()) if isinstance(tenor, str) else None
    if match:
        count, unit = Decimal(match[1]), match[2]
        years = {"D": count / 365, "W": count * 7 / 365, "M": count / 12, "Y": count}[unit]
    else:
        years = to_decimal(tenor, "tenor", MarketDataError)
    if not ZERO < years <= 200:
        raise MarketDataError(f"tenor must be in (0, 200] years, got {tenor!r}")
    return years


def _natural_spline(x: Sequence[Decimal], y: Sequence[Decimal]) -> list[Cubic]:
    """Natural cubic spline coefficients (Thomas algorithm on the second derivatives)."""
    n = len(x) - 1
    h = [x[i + 1] - x[i] for i in range(n)]
    slope = [(y[i + 1] - y[i]) / h[i] for i in range(n)]
    m = [ZERO] * (n + 1)  # second derivatives; zero at both ends
    upper, rhs = [ZERO] * (n + 1), [ZERO] * (n + 1)
    for i in range(1, n):
        pivot = 2 * (h[i - 1] + h[i]) - h[i - 1] * upper[i - 1]
        upper[i] = h[i] / pivot
        rhs[i] = (6 * (slope[i] - slope[i - 1]) - h[i - 1] * rhs[i - 1]) / pivot
    for i in range(n - 1, 0, -1):
        m[i] = rhs[i] - upper[i] * m[i + 1]
    return [
        (y[i], slope[i] - h[i] * (2 * m[i] + m[i + 1]) / 6, m[i] / 2, (m[i + 1] - m[i]) / (6 * h[i]))
        for i in range(n)
    ]


@dataclass(frozen=True)
class DiscountCurve:
    """Immutable curve; build it with :meth:`from_zero_rates`."""

    as_of: date
    times: tuple[Decimal, ...]
    zeros: tuple[Decimal, ...]  # continuously compounded
    interpolation: Interpolation
    allow_extrapolation: bool
    breaks: tuple[Decimal, ...]  # segment start times; the last segment is open-ended
    cubics: tuple[Cubic, ...]

    @classmethod
    @exact
    def from_zero_rates(
        cls,
        as_of: date,
        times: Sequence[Decimal],
        rates: Sequence[object],
        interpolation: Interpolation = Interpolation.LINEAR_ZERO,
        *,
        compounding: int = 0,
        allow_extrapolation: bool = True,
    ) -> DiscountCurve:
        """Build from zero rates quoted with ``compounding`` periods a year (0 = continuous)."""
        if not times or len(times) != len(rates):
            raise MarketDataError("curve: needs at least one point and as many rates as tenors")
        if any(b <= a for a, b in zip((ZERO, *times), times)):
            raise MarketDataError("curve: tenors must be positive and strictly increasing")
        if compounding not in (0, 1, 2, 4, 12):
            raise MarketDataError(f"curve: compounding must be 0, 1, 2, 4 or 12, got {compounding!r}")
        zeros = []
        for t, raw in zip(times, rates):
            if raw is None or raw == "":
                raise MarketDataError(f"curve: missing rate at {t:.4f} years")
            r = to_decimal(raw, f"curve rate at {t:.4f} years", MarketDataError)
            if abs(r) >= 1:
                raise MarketDataError(f"curve: expected a fraction (0.05 = 5%), got {r} at {t:.4f} years")
            zeros.append(compounding * (ONE + r / compounding).ln() if compounding else r)
        breaks, cubics = cls._segments(times, zeros, interpolation)
        return cls(
            as_of, tuple(times), tuple(zeros), interpolation, allow_extrapolation, breaks, cubics
        )

    @staticmethod
    def _segments(
        times: Sequence[Decimal], zeros: Sequence[Decimal], interpolation: Interpolation
    ) -> tuple[tuple[Decimal, ...], tuple[Cubic, ...]]:
        """Segments covering [0, inf): flat zero rate before the first pillar;
        after the last, flat forward (log-linear) or flat zero rate (others)."""
        if interpolation is Interpolation.LOG_LINEAR_DF:
            t = (ZERO, *times)
            g = [ZERO, *(z * s for z, s in zip(zeros, times))]  # g = -ln DF
            forwards = [(g[i + 1] - g[i]) / (t[i + 1] - t[i]) for i in range(len(times))]
            forwards.append(forwards[-1])
            return t, tuple((g[i], forwards[i], ZERO, ZERO) for i in range(len(t)))
        flat_left: Cubic = (zeros[0], ZERO, ZERO, ZERO)
        flat_right: Cubic = (zeros[-1], ZERO, ZERO, ZERO)
        if interpolation is Interpolation.CUBIC_ZERO:
            inner = _natural_spline(times, zeros)
        else:
            inner = [
                (zeros[i], (zeros[i + 1] - zeros[i]) / (times[i + 1] - times[i]), ZERO, ZERO)
                for i in range(len(times) - 1)
            ]
        return (ZERO, *times), (flat_left, *inner, flat_right)

    @property
    def on_zero_rates(self) -> bool:
        """True if the polynomial is the zero rate, False if it is ``-ln DF``."""
        return self.interpolation is not Interpolation.LOG_LINEAR_DF

    def check_horizon(self, latest: date) -> None:
        """Reject dates before the curve, or past it when extrapolation is off."""
        if latest < self.as_of:
            raise MarketDataError(f"date {latest} is before the curve date {self.as_of}")
        if not self.allow_extrapolation and (latest - self.as_of).days > self.times[-1] * 365:
            raise MarketDataError(
                f"{latest} is beyond the last curve pillar and extrapolation is disabled"
            )

    def extrapolates(self, d: date) -> bool:
        return (d - self.as_of).days > self.times[-1] * 365

    @exact
    def neg_log_df(self, d: date) -> Decimal:
        """``-ln DF`` at a date; additive, so forward discounting is a subtraction."""
        self.check_horizon(d)
        t = Decimal((d - self.as_of).days) / 365
        i = bisect_right(self.breaks, t) - 1
        c0, c1, c2, c3 = self.cubics[i]
        u = t - self.breaks[i]
        h = c0 + u * (c1 + u * (c2 + u * c3))
        return h * t if self.on_zero_rates else h

    @exact
    def discount_factor(self, d: date) -> Decimal:
        return (-self.neg_log_df(d)).exp()

    @exact
    def shifted(self, amount: Decimal) -> DiscountCurve:
        """Parallel shift of the continuously compounded zero rates."""
        return DiscountCurve.from_zero_rates(
            self.as_of, self.times, [z + amount for z in self.zeros], self.interpolation,
            allow_extrapolation=self.allow_extrapolation,
        )
