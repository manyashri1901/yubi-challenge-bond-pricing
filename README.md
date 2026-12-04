# High-Precision Bond Pricing Engine

Yubi Engineering Campus Challenge, Problem 1. The engine turns a term sheet and
market data into prices, yields, risk numbers and price elasticity of demand. It
has two implementations of the same mathematics: an exact one in 40-digit decimal
arithmetic, and a vectorised one for portfolios of 100,000 to 1,000,000 bonds.
Tests hold the two together.

## Run it

```bash
make run
```

This creates `.venv`, installs the one pinned runtime dependency (NumPy), prices the
sample data end to end and prints a summary with a small benchmark. It needs Python
3.12 and an internet connection for the first install. On Windows use `mingw32-make run` from
MinGW, or the container, which needs neither Make nor Python:

```bash
docker build -t yubi . && docker run --rm yubi
```

| Task | Command |
| --- | --- |
| Tests | `make test` |
| Tests in a container | `docker build --target test -t bond-pricing-tests . && docker run --rm bond-pricing-tests` |
| Full benchmark; rewrites `src/benchmarks/results.md` | `make bench` |

Test tools, including QuantLib as an independent reference, are pinned in the same
`requirements.txt` but installed only by `make test`.

## Execution flow

```mermaid
flowchart TD
    TS[Term sheet JSON / CSV] --> V[TermSheet<br/>validated on construction]
    MD[Curve JSON<br/>zero or par points] --> C[DiscountCurve + MarketSnapshot<br/>bootstrap, interpolation, staleness check]
    V --> S[Schedule<br/>roll grid, stubs, day counts, calendars, principal]
    S --> F[FlowSet<br/>what a buyer at this settlement date receives]
    C -- floating resets --> F
    F --> X[Exact path: Decimal, 40 digits]
    V -- plain bonds --> VC[Vectorised compiler<br/>schedules for whole arrays]
    F -- all other structures --> B
    VC --> B[Block arrays]
    B --> K[Batch path: float64 kernel]
    C --> X
    C --> K
    X --> R[Price, accrued, YTM, duration, convexity,<br/>DV01, Z-spread, yield to worst]
    K --> R
    X --> D[Demand models<br/>elasticity, optimal issue price]
    X -. parity tests .- K
```

`FlowSet` is the boundary that keeps this manageable. Before it, code knows about
calendars, stubs and ex-coupon rules. After it, everything is a function of one sum:

```
M_k(x) = Σ τ_i^k · CF_i · exp(−x·τ_i)
```

| Quantity | Formula | x and τ |
| --- | --- | --- |
| Dirty price P | `M_0` | `x = ln(1 + y/m)`, τ in compounding periods |
| Accrued interest | `rate × day-count fraction × principal`, less the coupon once ex | |
| Macaulay duration | `M_1 / (m·P)` | |
| Modified duration D* | `Macaulay / (1 + y/m)` | |
| Convexity | `(M_1 + M_2) / (m²·(1 + y/m)²·P)` | |
| DV01 | `D*·P / 10,000` | |
| YTM | root of `ln M_0(x) = ln P` | same |
| Z-spread | the same root, with CF_i already discounted on the curve | x = spread, τ in years |

The solver works on the logarithm of price, which is convex and almost straight in
x. Newton's method started on the left of the root cannot overshoot; Jensen's
inequality supplies that start and a bracket, and bisection is the fallback.

## Module map

| Path | Responsibility |
| --- | --- |
| `src/numeric.py`, `src/errors.py` | Decimal context and rounding; typed errors |
| `src/conventions/` | Month arithmetic, day counts, business-day calendars |
| `src/instruments/` | `TermSheet` and its components; schedule generation |
| `src/market/` | Curve and interpolation, par bootstrap, staleness and currency checks |
| `src/pricing/flows.py` | Remaining cash flows, accrued interest, ex-coupon, floating resets |
| `src/pricing/solver.py` | Moments and the root finder, with the convergence argument |
| `src/pricing/engine.py` | Exact pricing from yield, price, curve and spread; risk numbers |
| `src/pricing/workout.py` | Yield to worst for calls and puts |
| `src/demand/models.py` | Constant-elasticity, log-linear and logit demand; arc elasticity |
| `src/demand/issuance.py` | Elasticity of a given bond, optimal and market-clearing issue price |
| `src/batch/fpmath.py` | exp and log that give the same bits on every CPU |
| `src/batch/calendar_math.py`, `compiler.py` | Vectorised dates, day counts and schedules |
| `src/batch/kernel.py`, `portfolio.py` | Vectorised moments and solver; batch API |
| `src/batch/sharded.py`, `job.py` | Multi-process valuation; CSV/JSON batch files |
| `src/loaders.py`, `report.py`, `cli.py`, `demo.py` | Input parsing, output, commands |
| `src/benchmarks/`, `src/sample_data/` | Benchmarks and results; illustrative inputs |

## Command line

With the environment active (`.venv/bin/activate`, or `.venv\Scripts\activate` on
Windows) and `D=src/sample_data`:

```bash
# One bond: from a curve plus spread, from a yield, or from a price (gives YTM and Z-spread)
python -m src.cli price --termsheet $D/termsheet.json --calendars $D/calendars.json \
    --curve $D/curve.json --settlement 2025-06-16
python -m src.cli price --termsheet $D/termsheet.json --calendars $D/calendars.json \
    --trade-date 2025-06-13 --clean-price 106.25 --json

# Remaining cash flows
python -m src.cli schedule --termsheet $D/termsheet.json --calendars $D/calendars.json --settlement 2025-06-16

# A file of bonds, CSV or JSON in and out
python -m src.cli batch --input $D/portfolio.json --calendars $D/calendars.json \
    --curve $D/curve.json --settlement 2025-06-16 --output results.csv

# Price elasticity of demand and the issuer's pricing decision
python -m src.cli elasticity --termsheet $D/termsheet.json --calendars $D/calendars.json \
    --settlement 2025-06-16 --yield 0.08 --demand $D/demand.json \
    --price-low 95 --price-high 140 --funding-cost 90 --issue-size 5e9
python -m src.cli elasticity --termsheet $D/termsheet.json --calendars $D/calendars.json \
    --settlement 2025-06-16 --yield 0.08 --model constant_elasticity --param scale=1e21 --param elasticity=6
```

Exit code 0 is success, 1 is a batch that finished with rejected rows (each is
reported in the output) and 2 is invalid input.

From Python:

```python
from src.batch.sharded import value_columns
from src.benchmarks.synthetic import SETTLEMENT, synthetic_bonds, synthetic_yields

bonds = synthetic_bonds(1_000_000, seed=1)  # BondColumns: one NumPy array per term-sheet field
result = value_columns(bonds, SETTLEMENT, "yield", synthetic_yields(1_000_000, seed=1))
result.clean_price, result.modified_duration
```

To use `workers=4`, call it from a script under `if __name__ == "__main__":`, as
`multiprocessing` requires.

## Price elasticity of demand

`E = (dQ/dP)·(P/Q)`, with P the dirty price, because that is the cash investors pay.

| Model | Demand | Elasticity |
| --- | --- | --- |
| Constant elasticity | `Q = A·P^(−e)` | `−e` |
| Log-linear in spread | `ln Q = ln Q₀ + b·(y − y_bench)` | `−b / D*` |
| Logit in spread | `Q = M / (1 + exp(−(a + b·(y − y_bench))))` | `−b·(1 − Q/M) / D*` |

**Link to duration.** Investors respond to yield, and price moves with yield by
`d ln P/dy = −D*`, so `E = −(d ln Q/dy) / D*`. For the same yield appetite, demand
for a long bond is less price-elastic than for a short one.

**Issuer's decision.** With C the issuer's reservation value (the present value of
the promised payments at its alternative cost of funds), the engine maximises
`(P − C)·Q(P)`. The condition is `P/(P − C) + E(P) = 0`: unit elasticity when
C = 0, and `P = C·e/(e − 1)` under constant elasticity. A constant-elasticity curve
with C = 0 has no interior optimum, and the result says which bound it stopped at.

**Assumptions.** One representative investor base, demand that falls as price rises,
no competitor reaction, and parameters supplied by the user through a file or
arguments. The engine does not estimate demand parameters.

## Conventions and choices

- **Prices** are per 100 of principal outstanding at settlement; rates are fractions
  (`0.07` is 7%).
- **Yields** use the street convention: exponents count coupon periods on unadjusted
  dates. A bond in its last coupon period uses the same compounding formula, not
  simple interest.
- **Coupon basis.** `PERIODIC` pays rate/frequency in every regular period and is the
  default for 30/360 and ACT/ACT ICMA. `DAY_COUNT` pays rate × year fraction and is
  the default for ACT/365F, ACT/360, ACT/ACT ISDA and floaters. Either can be chosen
  with `coupon_basis`. A bond whose coupon equals its yield prices at exactly 100 on a
  coupon date when coupons are level, that is, under `PERIODIC`.
- **Zero-coupon bonds** are discounted over the year fraction of their own day count.
- **Ex-coupon.** From the ex-date, accrued interest is negative. In normal trading it
  is at least 0 and below the coupon; under 30/360 it can equal the coupon on the 30th
  when the period ends on the 31st, because the convention gives those days the same number.
- **Curves** use ACT/365F time and continuous compounding internally. Interpolation
  is linear on zero rates, log-linear on discount factors, or a natural cubic spline
  on zero rates. Beyond the last pillar the curve is extended and the result carries
  a warning; `"extrapolate": false` makes it an error.
- **Holiday calendars** are input files. No national calendar is built in.
- **Calls and puts** are valued by yield to worst, assuming each redemption date in
  turn is certain. There is no volatility model, so no option-adjusted spread.

## Guarantees and where they are tested

| Guarantee | Test file |
| --- | --- |
| Cash flows, accrued interest, curve prices and ICMA yield prices match QuantLib within 1e-10 (test-only; skipped if not installed) | `test_quantlib_crosscheck.py` |
| Published ISDA, ICMA and spreadsheet reference values are reproduced | `test_conventions.py`, `test_pricing.py` |
| Clean + accrued = dirty, exactly; price strictly falls in yield; convexity ≥ 0 | `test_pricing.py` |
| Yield → price → yield returns within 1e-10 | `test_pricing.py`, `test_batch.py` |
| The solver reprices its target or raises an error | `test_pricing.py`, `test_batch.py` |
| Batch and exact paths agree: relative 1e-11 in price, 1e-10 in risk, absolute 1e-11 in yield (divided by modified duration when it is below 1) | `test_batch.py` |
| Schedules are strictly increasing, end at maturity and repay exactly face | `test_schedule.py` |
| The same input gives the same bits across runs, orderings, shards, processes and SIMD instruction sets | `test_determinism.py`, `test_batch.py` |
| Bad input is rejected with a message and never becomes a silent NaN | all |
| Analytic elasticity equals the numerical derivative; Lerner rule and limiting cases | `test_demand.py` |