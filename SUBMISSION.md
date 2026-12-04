# Problem 1: High-Precision Bond Pricing Engine

- **Candidate Name:** Manya Shrivastava
- **Institution & Roll Identifier:** VIT Vellore | 23BKT0122
- **GitHub Repository Link:** https://github.com/manyashri1901/yubi-challenge-bond-pricing
- **Target Commit Hash:** ef91a144e554153f9368554b0994b375d26cbbc9 (code frozen here; later commits change documentation only)

## 1. Problem Definition

Bond prices depend on contract details such as day counts, stubs, holidays and ex-coupon dates, where small errors cost real money. The task is a deterministic engine that handles these terms, prices large books quickly, and links price to investor demand.

## 2. Solution Approach with usecase

A credit desk prices a callable corporate bond:

1. Describe the bond in JSON; contradictory fields are rejected.
2. Supply a zero or par curve; stale, missing or wrong-currency data is rejected.
3. Receive price, accrued interest, YTM, yield to worst, duration, convexity, DV01 and Z-spread.
4. Supply demand parameters; receive elasticity and the optimal issue price.
5. Revalue the book from CSV; bad rows are reported, never dropped.

Trade-offs:

- **Decimal and NumPy paths:** exact reference plus speed, bound by parity tests.
- **Own exp/log in batch:** NumPy's can differ between CPUs; ours is about 2x slower.
- **Yield to worst, not OAS:** no volatility input exists.

## 3. User Interface Design

`make run` runs everything (`mingw32-make run` on Windows); `docker build -t yubi . && docker run --rm yubi` also works. Commands: `price`, `schedule`, `batch`, `elasticity`, `bench`, `demo`.

```
python -m src.cli price --termsheet T.json --curve C.json --settlement 2025-06-16
```

Batch reads and writes CSV or JSON.

## 4. System Architecture & Technical Approach

Term sheet → schedule → remaining cash flows → valuation, using one function:

`M_k(x) = Σ τᵢᵏ CFᵢ e^(−xτᵢ)`, with `x = ln(1 + y/m)`

- Dirty price `P = M₀`; clean = dirty − accrued; accrued = rate × day-count fraction × principal.
- Modified duration `D* = M₁ / (mP(1 + y/m))`; convexity `(M₁ + M₂) / (m²(1 + y/m)²P)`.
- YTM solves `ln M₀(x) = ln P`. This is convex and nearly linear, so Newton from a lower bound (Jensen's inequality) converges monotonically; bisection is the fallback. Z-spread reuses the solver.
- Elasticity `E = d ln Q / d ln P`: `−e` for `Q = AP^(−e)`, and `−b(1 − q)/D*` for logit demand with market share `q`.
- The issuer maximises `(P − C)Q`, giving `P/(P − C) + E = 0`.

Batch data is struct-of-arrays, sorted by cash-flow count in blocks of 4,096. Horner's scheme needs two exponentials per bond per evaluation. Discount factors are computed once per distinct date.

## 5. Invariants, Concurrency & Edge Conditions

Guaranteed: identical bits across orderings, shard sizes, processes and SIMD kernels; clean + accrued = dirty exactly; price strictly falls as yield rises; convexity ≥ 0 for plain bullets; 1e-10 round trips; invalid input raises a named error, never NaN. Coupon = yield gives par for level coupons (other day counts need `coupon_basis: PERIODIC`).

Tests: published ISDA values, random bonds against QuantLib (test-only), month-end and Feb 29 dates, negative yields, ex-coupon windows (accrued can be negative), settlement at maturity, and 24 injected bugs, all caught.

## 6. Empirical Benchmarks & Performance Metrics

Intel i5-1240P, 16 logical cores, Windows 11, Python 3.12.5, NumPy 2.2.6, seed 20250616. Synthetic bonds: 8 days to 30 years, all conventions. Medians; ranges in `src/benchmarks/results.md`.

Batch throughput, bonds/s:

- Yield → price + risk, compiled, 500,000 bonds: 1,674,513
- Price → yield + risk, compiled, 500,000 bonds: 646,729
- Raw columns → yield + risk, 1,000,000 bonds: 233,690 (1 process), 469,832 (4 processes)

Latency, p50/p95/p99:

- Exact price, new bond: 2.3/15.8/27.7 ms
- Batch yield, 1,000 bonds: 13.4/24.7/28.0 ms

Largest gap between paths over 2,000 bonds: 3.9e-12 per 100.

## 7. Trade-Off Analysis & Scalability Limits

At 10 million bonds:

- **Schedule generation** dominates; keep compiled portfolios resident and recompile only when settlement changes.
- **Memory:** about 1 KB per bond, so 10 GB; shard across machines.
- **Process scaling** stopped at four; use shared memory, then a compiled kernel.
- **Complex structures** build flows one bond at a time (about 1 ms each); vectorise amortising schedules next.

Limits: no OAS, no demand-parameter estimation, no simple-interest final-period yield. The determinism hash matched on Windows and Linux (Docker, WSL2) on one x86 CPU; ARM is untested.

## 8. AI Assistance Audit Log
- **Tools:** Claude Code (Claude Opus 5.5) wrote the code, tests and draft documentation; QuantLib only as a test oracle.
- **Flaw found and fixed:** The AI's code mishandled a bond whose last two payments both rolled back onto the settlement date, leaving no cash flows: the batch path crashed and the exact path raised a misleading error. The tests missed it; a randomized comparison of both paths, run by the AI, exposed it. `remaining_flows` now raises a clear `SettlementError`, with a regression test.

