"""Decimal arithmetic policy for the exact (reference) path.

Why Decimal: libmpdec's exp/ln are correctly rounded and implemented in integer
arithmetic, so results do not depend on the CPU or the C library.

Why two precisions: intermediate work carries 40 significant digits while
published values are quantised to 20 decimal places. The spare digits absorb
rounding noise, so identities such as "par bond prices at exactly 100" hold
with ``==`` rather than within a tolerance.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from typing import ParamSpec, TypeVar

from src.errors import BondEngineError

P = ParamSpec("P")
R = TypeVar("R")

EXACT_CONTEXT = Context(
    prec=40,
    rounding=ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    traps=[InvalidOperation, DivisionByZero, Overflow],
)
PUBLISHED_QUANTUM = Decimal("1e-20")
QUANTISE_LIMIT = Decimal("1e19")  # 40 digits cannot hold 20 decimals beyond this

# Supported dirty prices per 100. Outside this window a quote is an input error,
# and inside it published prices and the float64 path keep their accuracy.
MIN_PRICE = Decimal("1e-9")
MAX_PRICE = Decimal("1e12")

ZERO = Decimal(0)
ONE = Decimal(1)
HUNDRED = Decimal(100)
BASIS_POINT = Decimal("0.0001")


def exact(fn: Callable[P, R]) -> Callable[P, R]:
    """Run ``fn`` under the engine's context, ignoring the caller's ambient one."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with localcontext(EXACT_CONTEXT):
            return fn(*args, **kwargs)

    return wrapper


def publish(value: Decimal) -> Decimal:
    """Quantise a result to the published precision (20 decimal places).

    Amounts too large for that keep the context's 40 significant digits.
    """
    if abs(value) >= QUANTISE_LIMIT:
        return EXACT_CONTEXT.plus(value)
    quantised = value.quantize(PUBLISHED_QUANTUM, context=EXACT_CONTEXT)
    return quantised if quantised else abs(quantised)  # never publish "-0"


def to_decimal(
    value: object, field: str, error: type[BondEngineError] = BondEngineError
) -> Decimal:
    """Convert user input to a finite Decimal or raise ``error``.

    Floats go through ``repr`` (shortest round-trip form), so 0.05 becomes
    exactly 0.05 and not its 55-digit binary expansion.
    """
    if isinstance(value, bool) or value is None:
        raise error(f"{field}: expected a number, got {value!r}")
    try:
        number = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)  # type: ignore[arg-type]
    except (InvalidOperation, TypeError, ValueError):
        raise error(f"{field}: expected a number, got {value!r}") from None
    if not number.is_finite():
        raise error(f"{field}: must be finite, got {value!r}")
    return number
