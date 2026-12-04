"""Cash-flow moments and the root finder behind YTM and Z-spread.

Every valuation quantity is a function of the moments

    M_k(x) = sum_i tau_i^k * CF_i * exp(-x * tau_i)

For a yield, ``x = ln(1 + y/m)`` and tau counts compounding periods. For a
Z-spread, CF_i is the curve-discounted flow, ``x`` the spread, tau in years.

Why solve on ``g(x) = ln M_0(x) - ln P``: it is a log-sum-exp, hence convex and
strictly decreasing, and it is nearly a straight line (slope = -duration).
Newton started left of the root therefore climbs to it monotonically and cannot
overshoot or diverge. Two classical bounds give that start and a rigorous
bracket, with S = sum CF_i and tau_bar = sum tau_i CF_i / S:

    Jensen:            M_0(x) >= S * exp(-x * tau_bar)   ->  root >= ln(S/P) / tau_bar
    extreme maturity:  root <= ln(S/P) / tau_min  (S > P)  or  ln(S/P) / tau_max  (S < P)
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from src.errors import SolverError
from src.numeric import ZERO, exact

# Domain for x. Per period it spans yields from about -100% to 1e17, far beyond
# any tradable quote; it exists so that published yields keep full precision.
X_MIN = -20
X_MAX = 40
MAX_ITERATIONS = 200
STEP_TOLERANCE = Decimal("1e-24")  # Newton is quadratic, so the error after this step is ~1e-48


@exact
def moments(
    tau: Sequence[Decimal], amounts: Sequence[Decimal], x: Decimal
) -> tuple[Decimal, Decimal, Decimal]:
    """(M_0, M_1, M_2) at ``x``."""
    m0 = m1 = m2 = ZERO
    for t, cash in zip(tau, amounts):
        value = cash * (-x * t).exp()
        m0 += value
        m1 += value * t
        m2 += value * t * t
    return m0, m1, m2


@exact
def solve_rate(tau: Sequence[Decimal], amounts: Sequence[Decimal], target: Decimal) -> Decimal:
    """Find x with ``M_0(x) = target`` by bracketed Newton with bisection fallback."""
    if target <= 0:
        raise SolverError(f"dirty price must be positive, got {target}")
    total = sum(amounts, ZERO)
    weighted = sum((t * c for t, c in zip(tau, amounts)), ZERO)
    if weighted <= 0:
        raise SolverError("yield is undefined: no cash flow lies in the future under this day count")
    log_ratio = (total / target).ln()
    lo = log_ratio * total / weighted
    extreme = min(tau) if log_ratio > 0 else max(tau)
    hi = log_ratio / extreme if extreme > 0 else Decimal(X_MAX)
    lo, hi = max(lo, Decimal(X_MIN)), min(max(hi, lo), Decimal(X_MAX))

    def gap(x: Decimal) -> tuple[Decimal, Decimal]:
        """g(x) and the Newton step -g/g'."""
        m0, m1, _ = moments(tau, amounts, x)
        g = (m0 / target).ln()
        return g, g * m0 / m1

    slack = Decimal("1e-30")
    if lo > hi or gap(lo)[0] < -slack or gap(hi)[0] > slack:
        raise SolverError(f"no yield in the supported range reproduces a dirty price of {target:.6f}")

    x = lo
    for _ in range(MAX_ITERATIONS):
        g, step = gap(x)
        if g > 0:
            lo = x
        else:
            hi = x
        candidate = x + step
        if not lo <= candidate <= hi:
            candidate = (lo + hi) / 2
        moved = abs(candidate - x)
        x = candidate
        if moved <= STEP_TOLERANCE:
            return x
    raise SolverError(f"solver did not converge in {MAX_ITERATIONS} iterations")  # pragma: no cover
