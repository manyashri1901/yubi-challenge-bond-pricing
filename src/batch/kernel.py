"""Vectorised moments and root finder: the float64 twin of ``src.pricing.solver``.

Layout. A :class:`Block` holds a few thousand bonds sorted by descending number
of remaining flows, with flow j of every bond contiguous in memory (shape
``(flows, bonds)``). At step j only the first ``active[j]`` columns still have a
flow, so ragged schedules need neither padding arithmetic nor per-bond loops.

Regular blocks exploit that consecutive exponents differ by exactly 1. With
v = exp(-x), Horner's scheme from the last flow backwards gives

    A <- A v + c_j,   B <- (B + A) v,   C <- (C + 2B + A) v

for the sums of c, j*c and j^2*c times v^j. One exponential per bond replaces
one per cash flow, and all terms are non-negative, so nothing cancels.

Reproducibility. Every operation is elementwise and uses only exactly specified
arithmetic, so a bond's result depends neither on its neighbours nor on how the
portfolio is split across processes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.batch import fpmath
from src.pricing.solver import X_MAX, X_MIN

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

MAX_ITERATIONS = 100
# Newton's error after a step dx is about (tau dx)^2 / 2, so accepting a step
# with tau*dx below 1e-8 leaves an error below double precision.
STEP_TOLERANCE = 1e-8
RESIDUAL_TOLERANCE = 1e-7  # |ln(model / market)| before the last step of a genuine root


def active_counts(lengths: I64) -> tuple[int, ...]:
    """For each flow index j, how many bonds (a prefix) have more than j flows."""
    return tuple(int(k) for k in np.searchsorted(-lengths, -np.arange(lengths[0]), side="left"))


@dataclass(frozen=True, slots=True)
class Block:
    """Cash flows of a group of bonds, per 100 of outstanding principal."""

    rows: I64  # positions in the caller's portfolio
    lengths: I64  # number of flows per bond, non-increasing
    active: tuple[int, ...]  # bonds that still have a j-th flow; see active_counts
    cash: F64  # (flows, bonds)
    first_tau: F64  # exponent of the first flow, in compounding periods
    tau: F64 | None  # all exponents; None for a regular block (first_tau + j)
    last_tau: F64
    accrued: F64
    compounding: F64
    pay_days: NDArray[np.int32] | None  # day numbers of payments, for curve pricing

    def solve(self, dirty: F64) -> tuple[F64, NDArray[np.bool_]]:
        """Per-period log yield for each dirty price, and a success mask."""
        at_zero = undiscounted_moments(self.cash, self.tau, self.first_tau)
        return solve(self.moments, at_zero, self.first_tau, self.last_tau, dirty)

    def moments(self, x: F64, order: int) -> tuple[F64, ...]:
        """(M_0, ..., M_order) at x, for order 1 or 2."""
        if self.tau is not None:
            return general_moments(self.cash, self.tau, self.active, x, order)
        v = fpmath.exp(-x)
        a = np.zeros_like(x)
        b = np.zeros_like(x)
        c = np.zeros_like(x)
        for j in range(len(self.active) - 1, -1, -1):
            n = self.active[j]
            aj, bj, vj = a[:n], b[:n], v[:n]
            if order == 2:
                cj = c[:n]
                cj += bj
                cj += bj
                cj += aj
                cj *= vj
            bj += aj
            bj *= vj
            aj *= vj
            aj += self.cash[j, :n]
        w = self.first_tau
        front = fpmath.exp(-x * w)
        m0, m1 = front * a, front * (w * a + b)
        return (m0, m1, front * (w * (w * a + 2.0 * b) + c)) if order == 2 else (m0, m1)


def general_moments(cash: F64, tau: F64, active: tuple[int, ...], x: F64, order: int) -> tuple[F64, ...]:
    """Moments for arbitrary exponents: one exponential per cash flow."""
    out = tuple(np.zeros_like(x) for _ in range(order + 1))
    for j, n in enumerate(active):
        t = tau[j, :n]
        term = cash[j, :n] * fpmath.exp(-x[:n] * t)
        out[0][:n] += term
        for total in out[1:]:
            term *= t
            total[:n] += term
    return out


Moments = Callable[[F64, int], tuple[F64, ...]]


def undiscounted_moments(cash: F64, tau: F64 | None, first_tau: F64) -> tuple[F64, F64, F64]:
    """(M_0, M_1, M_2) at x = 0, where no exponentials are needed."""
    m0, m1, m2 = (np.zeros_like(first_tau) for _ in range(3))
    for j in range(cash.shape[0]):
        t = first_tau + j if tau is None else tau[j]
        term = cash[j] * t
        m0 += cash[j]
        m1 += term
        m2 += term * t
    return m0, m1, m2


def solve(
    moments: Moments, at_zero: tuple[F64, F64, F64], first_tau: F64, last_tau: F64, target: F64
) -> tuple[F64, NDArray[np.bool_]]:
    """Solve ``M_0(x) = target`` for every bond at once.

    Same bracket and log-Newton iteration as the exact solver (see there for why
    it cannot diverge). Converged bonds are frozen, so extra iterations needed
    by a neighbour never change them. Returns roots and a success mask.

    The starting point keeps one more term than the exact solver's. With L =
    ln(S/P) and the mean and variance of tau under weights CF_i, the expansion
    ``ln M_0(x) = ln S - mean x + var x^2 / 2`` hits the target at
    ``x = 2L / (mean + sqrt(mean^2 - 2 var L))``, which saves about one iteration.
    """
    total, weighted, squared = at_zero
    log_ratio = fpmath.log(total / target)
    mean = weighted / total
    lo = log_ratio / mean
    extreme = np.where(log_ratio > 0, first_tau, last_tau)
    hi = np.where(extreme > 0, log_ratio / extreme, float(X_MAX))
    lo = np.maximum(lo, float(X_MIN))
    hi = np.minimum(np.maximum(hi, lo), float(X_MAX))
    lo = np.minimum(lo, hi)
    variance = squared / total - mean * mean
    root = np.sqrt(np.maximum(mean * mean - 2.0 * variance * log_ratio, 0.0))
    x = 2.0 * log_ratio / (mean + root)
    x = np.where((x >= lo) & (x <= hi), x, lo)

    done = np.zeros(x.shape, dtype=bool)
    residual = np.full_like(x, np.inf)
    for _ in range(MAX_ITERATIONS):
        m0, m1 = moments(x, 1)
        gap = fpmath.log(m0 / target)
        residual = np.where(done, residual, np.abs(gap))
        lo = np.where(gap > 0, x, lo)
        hi = np.where(gap > 0, hi, x)
        candidate = x + gap * m0 / m1
        inside = (candidate >= lo) & (candidate <= hi)  # False for NaN as well
        candidate = np.where(inside, candidate, 0.5 * (lo + hi))
        small = np.abs(candidate - x) * last_tau <= STEP_TOLERANCE
        x = np.where(done, x, candidate)
        done |= small
        if done.all():
            break
    # The step that ended the iteration was tiny, so the residual measured just
    # before it bounds the residual at x. It is large only if no root exists.
    return x, done & (residual <= RESIDUAL_TOLERANCE)
