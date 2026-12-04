"""Par-yield to zero-rate bootstrap."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from src.errors import MarketDataError
from src.numeric import ONE, ZERO, exact, to_decimal


@exact
def bootstrap_par_yields(
    times: Sequence[Decimal], par_yields: Sequence[object], frequency: int
) -> tuple[list[Decimal], list[Decimal]]:
    """Return (times, continuously compounded zero rates) on the coupon grid.

    A par bond with coupon c paid f times a year is worth 1, hence

        1 = (c/f) * sum_{i<=n} DF_i + DF_n
        DF_n = (1 - (c/f) * sum_{i<n} DF_i) / (1 + c/f)

    Par yields are interpolated linearly onto the coupon grid first. Pillars
    shorter than one coupon period are simple-interest deposits.
    """
    if frequency not in (1, 2, 4, 12):
        raise MarketDataError(f"par curve: frequency must be 1, 2, 4 or 12, got {frequency!r}")
    if not times or len(times) != len(par_yields):
        raise MarketDataError("par curve: needs at least one point and as many yields as tenors")
    if any(b <= a for a, b in zip((ZERO, *times), times)):
        raise MarketDataError("par curve: tenors must be positive and strictly increasing")
    quotes = []
    for t, raw in zip(times, par_yields):
        c = to_decimal(raw, f"par yield at {t:.4f} years", MarketDataError)
        if abs(c) >= 1:
            raise MarketDataError(f"par curve: expected a fraction (0.05 = 5%), got {c}")
        if t * frequency > 1 and abs(t * frequency - round(t * frequency)) > Decimal("1e-20"):
            raise MarketDataError(f"par curve: tenor {t:.4f}y is not a whole number of coupon periods")
        quotes.append((t, c))

    step = ONE / frequency
    out_times: list[Decimal] = []
    factors: list[Decimal] = []
    for t, c in quotes:  # deposits
        if t * frequency < 1 - Decimal("1e-20"):
            out_times.append(t)
            factors.append(ONE / (ONE + c * t))

    annuity = ZERO
    for n in range(1, round(times[-1] * frequency) + 1):
        t = n * step
        c = _interpolate(quotes, t)
        df = (ONE - c * step * annuity) / (ONE + c * step)
        if df <= 0:
            raise MarketDataError(f"par curve: no positive discount factor at {t:.4f}y (arbitrage)")
        annuity += df
        out_times.append(t)
        factors.append(df)
    return out_times, [-df.ln() / t for t, df in zip(out_times, factors)]


def _interpolate(points: Sequence[tuple[Decimal, Decimal]], t: Decimal) -> Decimal:
    """Linear interpolation, flat outside the quoted range."""
    if t <= points[0][0]:
        return points[0][1]
    for (t0, y0), (t1, y1) in zip(points, points[1:]):
        if t <= t1:
            return y0 + (y1 - y0) * (t - t0) / (t1 - t0)
    return points[-1][1]
