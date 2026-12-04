"""Accuracy of the reproducible exp/log against correctly rounded Decimal values."""

from decimal import Decimal

import numpy as np
import pytest

from src.batch import fpmath

EPS = np.finfo(float).eps


def worst_error(fast, exact, xs):
    """Largest relative error, in units of machine epsilon."""
    got = fast(np.asarray(xs))
    return max(
        abs(float((Decimal(float(g)) - exact(Decimal(float(x)))) / exact(Decimal(float(x))))) / EPS
        for g, x in zip(got, xs)
        if exact(Decimal(float(x)))
    )


RNG = np.random.default_rng(1)
WIDE = np.concatenate([RNG.random(2000) * 1400 - 700, RNG.random(2000) - 0.5, RNG.random(500) * 1e-8])


def test_exp_accuracy():
    assert worst_error(fpmath.exp, lambda x: x.exp(), WIDE) < 2


def test_log_accuracy():
    xs = np.concatenate([np.abs(WIDE) + 1e-300, 1 + RNG.random(2000) * 1e-3, 1 - RNG.random(2000) * 0.5])
    assert worst_error(fpmath.log, lambda x: x.ln(), xs) < 2


def test_log1p_and_expm1_accuracy_near_zero():
    xs = np.concatenate([RNG.random(2000) * 2 - 0.9, (RNG.random(2000) - 0.5) * 1e-6, [1e-17, -1e-17]])

    def exact_log1p(x):
        return (1 + x).ln() if abs(x) > Decimal("1e-15") else x - x * x / 2

    def exact_expm1(x):
        return x.exp() - 1 if abs(x) > Decimal("1e-5") else x + x * x / 2 + x**3 / 6

    assert worst_error(fpmath.log1p, exact_log1p, xs) < 2.5
    assert worst_error(fpmath.expm1, exact_expm1, xs) < 4


def test_special_values():
    got = fpmath.exp(np.array([0.0, -1e4, 1e4, 709.0, -708.0]))
    assert got[0] == 1.0 and got[1] == 0.0 and got[2] == np.inf
    assert got[3] == pytest.approx(np.exp(709.0), rel=1e-14)
    assert got[4] == pytest.approx(np.exp(-708.0), rel=1e-14)
    assert fpmath.log(np.array([1.0]))[0] == 0.0
    assert fpmath.exp(np.array([])).size == 0
