"""Price elasticity of demand and issue-price optimisation."""

from decimal import Decimal, localcontext

import pytest
from hypothesis import given
from hypothesis import strategies as st

from src.demand.issuance import elasticity_report, market_clearing_price, optimal_issue_price
from src.demand.models import (
    ConstantElasticityDemand,
    LogitSpreadDemand,
    LogLinearSpreadDemand,
    arc_elasticity,
)
from src.errors import DemandModelError
from src.numeric import EXACT_CONTEXT
from src.pricing.engine import price_from_yield
from tests.factories import bond, d

SETTLE = d("2025-03-15")
TS = bond()
LOGIT = LogitSpreadDemand("1e9", "-1", "150", "0.06")
LOG_LINEAR = LogLinearSpreadDemand("5e8", "120", "0.06")
CONSTANT = ConstantElasticityDemand("1e12", "2.5")
decimals = st.decimals

models = st.one_of(
    st.builds(ConstantElasticityDemand, decimals(1, 10**9, places=2), decimals("0.1", 20, places=2)),
    st.builds(LogLinearSpreadDemand, decimals(1, 10**9, places=2), decimals(1, 500, places=1),
              decimals("0", "0.1", places=3)),
    st.builds(LogitSpreadDemand, decimals(1, 10**9, places=2), decimals(-3, 3, places=2),
              decimals(1, 500, places=1), decimals("0", "0.1", places=3)),
)


@given(models, decimals(60, 140, places=2))
def test_analytic_elasticity_matches_numerical_derivative(model, price):
    report = elasticity_report(TS, SETTLE, price, model, price_change="-0.01")
    e = report.point.elasticity
    assert e < 0  # demand falls as price rises
    assert abs(report.numeric_elasticity / e - 1) < Decimal("1e-10")


@given(models, decimals(60, 140, places=2))
def test_arc_elasticity_converges_to_point_elasticity(model, price):
    wide = elasticity_report(TS, SETTLE, price, model, price_change="0.02")
    tight = elasticity_report(TS, SETTLE, price, model, price_change="0.00002")
    e = wide.point.elasticity
    assert abs(tight.arc_elasticity / e - 1) < Decimal("0.005")
    assert abs(tight.arc_elasticity - e) <= abs(wide.arc_elasticity - e) + Decimal("1e-6")


@given(decimals("0.1", 20, places=2), decimals(1, 500, places=2))
def test_constant_elasticity_is_constant_and_matches_the_formula(e, price):
    model = ConstantElasticityDemand(1000, e)
    with localcontext(EXACT_CONTEXT):
        assert abs(model.quantity(price, None) / (1000 * price**-e) - 1) < Decimal("1e-30")
    assert model.price_elasticity(price, None, None) == -e


def test_elasticity_duration_link():
    """Same yield appetite, longer bond: less price-elastic demand."""
    long_bond = bond(maturity_date=d("2054-03-15"))
    short = elasticity_report(TS, SETTLE, 100, LOG_LINEAR, price_change="-0.01")
    long = elasticity_report(long_bond, SETTLE, 100, LOG_LINEAR, price_change="-0.01")
    assert abs(long.point.elasticity) < abs(short.point.elasticity)
    for r in (short, long):
        assert abs(r.yield_semi_elasticity - 120) < Decimal("1e-15")
        assert abs(r.point.elasticity * r.point.modified_duration + 120) < Decimal("1e-15")


def test_logit_limits():
    """Empty book: behaves like the log-linear model. Full book: perfectly inelastic."""
    empty = LogitSpreadDemand(100, -60, 150, "0.06")
    full = LogitSpreadDemand(100, 60, 150, "0.06")
    y, duration = Decimal("0.06"), Decimal(7)
    with localcontext(EXACT_CONTEXT):
        assert abs(empty.price_elasticity(None, y, duration) + Decimal(150) / 7) < Decimal("1e-20")
    assert abs(full.price_elasticity(None, y, duration)) < Decimal("1e-20")
    assert abs(full.quantity(None, y) - 100) < Decimal("1e-20")


def test_arc_elasticity_is_symmetric_and_validated():
    forward, back = arc_elasticity(*map(Decimal, (100, 50, 90, 60))), arc_elasticity(*map(Decimal, (90, 60, 100, 50)))
    assert forward == back < 0
    with pytest.raises(DemandModelError):
        arc_elasticity(*map(Decimal, (100, 50, 100, 60)))


# -- issuer's decision ---------------------------------------------------------


def test_lerner_rule_is_recovered():
    """Constant elasticity has the closed form P* = C e / (e - 1)."""
    got = optimal_issue_price(TS, SETTLE, CONSTANT, price_low=80, price_high=200, funding_cost=60)
    assert abs(got.optimum.price - 100) < Decimal("1e-15") and got.at_bound is None


@pytest.mark.parametrize("e,corner", [("0.5", "high"), ("2.5", "low")])
def test_gross_proceeds_under_constant_elasticity_are_a_corner(e, corner):
    got = optimal_issue_price(TS, SETTLE, ConstantElasticityDemand("1e9", e), price_low=80, price_high=120)
    assert got.at_bound == corner


def test_logit_revenue_optimum_has_unit_elasticity_and_beats_the_grid():
    got = optimal_issue_price(TS, SETTLE, LOGIT, price_low=40, price_high=140)
    assert got.at_bound is None and abs(got.optimum.elasticity + 1) < Decimal("1e-15")
    for y in range(1, 20):
        p = price_from_yield(TS, SETTLE, Decimal(y) / 100).dirty_price
        if 40 <= p <= 140:
            assert p * LOGIT.quantity(p, Decimal(y) / 100) / 100 <= got.proceeds


def test_market_clearing_price():
    point = market_clearing_price(TS, SETTLE, LOGIT, "4e8", price_low=50, price_high=150)
    assert abs(point.quantity - Decimal("4e8")) < Decimal("1e-8")
    easy = market_clearing_price(TS, SETTLE, LOGIT, 1, price_low=50, price_high=101)
    assert abs(easy.price - 101) < Decimal("1e-15")
    with pytest.raises(DemandModelError, match="below"):
        market_clearing_price(TS, SETTLE, LOGIT, "2e9", price_low=50, price_high=150)


@pytest.mark.parametrize("build", [
    lambda: ConstantElasticityDemand(1, -2), lambda: ConstantElasticityDemand(0, 2),
    lambda: ConstantElasticityDemand(float("nan"), 2), lambda: LogLinearSpreadDemand(1, 0, "0.05"),
    lambda: LogitSpreadDemand(1, 0, -5, "0.05"), lambda: LogitSpreadDemand(1, 0, 5, "6"),
    lambda: elasticity_report(TS, SETTLE, 100, CONSTANT, price_change=0),
    lambda: elasticity_report(TS, SETTLE, 0, CONSTANT, price_change="0.01"),
    lambda: optimal_issue_price(TS, SETTLE, CONSTANT, price_low=90, price_high=80),
    lambda: optimal_issue_price(TS, SETTLE, CONSTANT, price_low=90, price_high=110, funding_cost=95),
])
def test_invalid_demand_inputs_rejected(build):
    with pytest.raises(DemandModelError):
        build()
