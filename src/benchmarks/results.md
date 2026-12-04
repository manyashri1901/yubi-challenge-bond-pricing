# Benchmark results

Written by `python -m src.benchmarks.run_benchmarks`. Do not edit by hand.

## Environment

| Parameter | Value |
| --- | --- |
| CPU | 12th Gen Intel(R) Core(TM) i5-1240P |
| Logical cores | 16 |
| OS | Windows-11-10.0.26300-SP0 |
| Python | 3.12.5 |
| NumPy | 2.2.6 |
| Seed | 20250616 |

## Workload

Synthetic, seeded portfolios (`src/benchmarks/synthetic.py`): remaining life uniform on 8 days to 30 years, coupons 0-12%, yields 0.5-14.5%; zero, annual, semi-annual, quarterly and monthly bonds in the ratio 1:1:3:1:1; all six day counts and four business-day rules equally likely.

## Throughput, one process

Each row reuses a compiled portfolio except `compile schedules`. `risk` means Macaulay and modified duration, convexity and DV01.

| Operation | Bonds | Runs | Median s | Range s | Bonds/s | us/bond |
| --- | --- | --- | --- | --- | --- | --- |
| compile schedules | 100,000 | 9 | 0.379 | 0.363-0.408 | 264,112 | 3.79 |
| yield -> price + risk | 100,000 | 9 | 0.040 | 0.038-0.042 | 2,473,521 | 0.40 |
| price -> yield + risk | 100,000 | 9 | 0.167 | 0.164-0.184 | 598,406 | 1.67 |
| curve + spread -> price | 100,000 | 9 | 0.364 | 0.345-0.435 | 274,784 | 3.64 |
| price -> yield + Z-spread | 100,000 | 9 | 1.203 | 1.169-1.343 | 83,092 | 12.03 |
| compile schedules | 500,000 | 5 | 1.763 | 1.484-1.891 | 283,614 | 3.53 |
| yield -> price + risk | 500,000 | 5 | 0.155 | 0.154-0.189 | 3,219,631 | 0.31 |
| price -> yield + risk | 500,000 | 5 | 0.493 | 0.485-0.503 | 1,014,702 | 0.99 |
| curve + spread -> price | 500,000 | 5 | 0.782 | 0.714-0.800 | 639,457 | 1.56 |
| price -> yield + Z-spread | 500,000 | 5 | 3.121 | 3.034-3.201 | 160,224 | 6.24 |

## Throughput, end to end from raw columns

Includes validation, schedule generation, process start-up and data transfer.

| Operation | Bonds | Runs | Median s | Range s | Bonds/s | us/bond |
| --- | --- | --- | --- | --- | --- | --- |
| columns -> yield + risk, 1 proc | 1,000,000 | 5 | 3.553 | 3.465-4.562 | 281,422 | 3.55 |
| columns -> yield + risk, 2 proc | 1,000,000 | 5 | 2.421 | 2.339-2.499 | 413,048 | 2.42 |
| columns -> yield + risk, 4 proc | 1,000,000 | 5 | 1.787 | 1.705-1.922 | 559,467 | 1.79 |
| columns -> yield + risk, 8 proc | 1,000,000 | 5 | 1.655 | 1.585-1.704 | 604,060 | 1.66 |

## Latency per call

`exact` is the 40-digit Decimal path; `batch` is the float64 path.

| Call | Samples | p50 us | p95 us | p99 us |
| --- | --- | --- | --- | --- |
| exact: yield -> price + risk, new bond | 2,000 | 1,845 | 13,726 | 21,060 |
| exact: yield -> price + risk, cached schedule | 2,000 | 1,124 | 8,642 | 13,153 |
| exact: price -> yield + risk, cached schedule | 2,000 | 3,829 | 29,090 | 49,039 |
| batch: price -> yield + risk, 1 bonds | 500 | 1,170 | 1,574 | 1,939 |
| batch: price -> yield + risk, 1,000 bonds | 500 | 6,563 | 8,040 | 11,448 |
| batch: price -> yield + risk, 10,000 bonds | 500 | 47,543 | 60,773 | 75,570 |

## Accuracy

Largest gap between the two paths over 2,000 bonds: 3.9e-12 per 100 in dirty price and 1.6e-11 bp in yield.
