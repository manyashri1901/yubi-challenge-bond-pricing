"""Reproducible exp and log for NumPy arrays.

``np.exp`` and ``np.log`` choose a different kernel for AVX2, AVX-512 or NEON,
and those kernels may differ in the last bit. IEEE 754 fully specifies only
+, -, *, / (and exact operations such as rint), so these versions use nothing
else. The batch path therefore returns the same bits on any machine, which is
verified in the tests by switching NumPy's SIMD kernels off.

Accuracy is about 1 ulp; cost is roughly that of a dozen multiplications.
"""

from __future__ import annotations

from math import factorial

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]

# ln 2 split so that k * LN2_HI is exact for |k| < 2^20 (the low 21 bits are zero).
LN2_HI = float.fromhex("0x1.62e42feep-1")
LN2_LO = float.fromhex("0x1.a39ef35793c76p-33")
INV_LN2 = float.fromhex("0x1.71547652b82fep+0")
SQRT_HALF = float.fromhex("0x1.6a09e667f3bcdp-1")

EXP_MAX = 709.0  # e^709 is just below the largest double
EXP_MIN = -708.0  # below this the result would be subnormal; returned as 0
_ROUNDING_SHIFT = 6755399441055744.0  # 1.5 * 2^52

# Taylor terms of e^r on |r| <= ln2/2: the first omitted one is below 5e-18.
_EXP_TERMS = [1.0 / factorial(n) for n in range(13, -1, -1)]
# atanh series of ln(1+f) = 2s(1 + z/3 + z^2/5 + ...), z = s^2 <= 0.0295.
_LOG_TERMS = [1.0 / (2 * n + 1) for n in range(11, 0, -1)]


def exp(x: F64) -> F64:
    """e^x. Arguments below EXP_MIN give 0; above EXP_MAX give inf (caught by callers)."""
    r = np.maximum(x, EXP_MIN)
    np.minimum(r, EXP_MAX, out=r)
    # Adding 1.5 * 2^52 rounds to the nearest integer k and leaves k in the low
    # mantissa bits, from where it is shifted into the exponent field to make 2^k.
    shifted = r * INV_LN2
    shifted += _ROUNDING_SHIFT
    k = shifted - _ROUNDING_SHIFT
    r -= k * LN2_HI
    k *= LN2_LO
    r -= k
    out = r * _EXP_TERMS[0]
    out += _EXP_TERMS[1]
    for term in _EXP_TERMS[2:]:
        out *= r
        out += term
    bits = shifted.view(np.int64)
    bits += 1023
    bits <<= 52
    out *= shifted  # its bit pattern is now 2^k
    if x.size and (x.min() < EXP_MIN or x.max() > EXP_MAX):
        out[x < EXP_MIN] = 0.0
        out[x > EXP_MAX] = np.inf
    return out


def _log(u: F64, correction: F64 | float) -> F64:
    """ln(u) + correction for u > 0."""
    mantissa, exponent = np.frexp(u)
    small = mantissa < SQRT_HALF
    mantissa = np.where(small, mantissa * 2.0, mantissa)
    k = (exponent - small).astype(np.float64)
    f = mantissa - 1.0
    s = f / (2.0 + f)
    z = s * s
    series = np.full_like(z, _LOG_TERMS[0])
    for term in _LOG_TERMS[1:]:
        series *= z
        series += term
    series *= z
    # 2s = f - f*s keeps the leading term exact, so small |f| loses no accuracy.
    tail = 2.0 * s * series - f * s
    return k * LN2_HI + (f + (tail + (k * LN2_LO + correction)))


def log(u: F64) -> F64:
    """Natural logarithm of positive values."""
    return _log(u, 0.0)


def log1p(x: F64) -> F64:
    """ln(1 + x) for x > -1, accurate for tiny x."""
    u = 1.0 + x
    # Rounding error of 1 + x, recovered exactly with Knuth's two-sum.
    virtual = u - 1.0
    error = (1.0 - (u - virtual)) + (x - virtual)
    return _log(u, error / u)


def expm1(x: F64) -> F64:
    """e^x - 1, accurate for tiny x (direct series where cancellation would bite)."""
    series = np.full_like(x, 1.0 / factorial(14))
    for n in range(13, 0, -1):
        series = series * x + 1.0 / factorial(n)
    return np.where(np.abs(x) < 0.35, series * x, exp(x) - 1.0)
