"""Identical input must give identical bits: across runs, processes and CPUs."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.batch.portfolio import BatchResult
from src.batch.sharded import value_columns
from src.benchmarks.synthetic import SETTLEMENT, synthetic_bonds, synthetic_market, synthetic_yields
from src.demo import reference_digest
from src.errors import BondEngineError

ROOT = Path(__file__).resolve().parents[1]
DATA = "src/sample_data"

# Fingerprint of 20,000 seeded bonds priced from yields and solved back. It may
# change only together with a deliberate change to the batch arithmetic.
GOLDEN = "8af6ca0ac967263b5c27cc37564bb8edd66acfa41987ce745e8b819c659467e5"


def python(*args: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args], cwd=ROOT, env={**os.environ, **env}, capture_output=True, check=False
    )


def dispatched_simd_features() -> list[str]:
    """Optional SIMD kernels NumPy would use on this CPU."""
    from numpy._core import _multiarray_umath as umath

    return [f for f in umath.__cpu_dispatch__ if umath.__cpu_features__.get(f)]


def test_batch_bits_match_the_committed_fingerprint():
    assert reference_digest() == GOLDEN


def test_batch_bits_do_not_depend_on_simd_kernels():
    """Emulates an older CPU by switching off NumPy's optional kernels."""
    features = dispatched_simd_features()
    if not features:
        pytest.skip("this CPU has no optional SIMD kernels to disable")
    code = "from src.demo import reference_digest; print(reference_digest())"
    run = python("-c", code, NPY_DISABLE_CPU_FEATURES=" ".join(features))
    assert run.returncode == 0, run.stderr.decode()
    assert run.stdout.decode().strip() == GOLDEN


@pytest.mark.parametrize("command", [
    ["batch", "--input", f"{DATA}/portfolio.json", "--curve", f"{DATA}/curve.json",
     "--calendars", f"{DATA}/calendars.json", "--settlement", "2025-06-16"],
    ["price", "--termsheet", f"{DATA}/termsheet.json", "--curve", f"{DATA}/curve.json",
     "--calendars", f"{DATA}/calendars.json", "--settlement", "2025-06-16", "--json"],
])
def test_cli_output_is_byte_identical_across_processes(command):
    runs = [python("-m", "src.cli", *command, PYTHONHASHSEED=seed) for seed in ("1", "2")]
    assert all(r.returncode == 0 for r in runs), runs[0].stderr.decode()
    assert runs[0].stdout == runs[1].stdout and runs[0].stdout


def equal(a: BatchResult, b: BatchResult) -> bool:
    names = (*BatchResult.value_names(), "status")
    return all(np.array_equal(getattr(a, n), getattr(b, n), equal_nan=True) for n in names)


def test_results_do_not_depend_on_sharding_or_process_count():
    size = 3_000
    cols, ytm, market = synthetic_bonds(size, 11), synthetic_yields(size, 11), synthetic_market(11)
    for quote_type, quotes, curve in [("yield", ytm, None), ("clean_price", 97.5, market), ("spread", 0.01, market)]:
        whole = value_columns(cols, SETTLEMENT, quote_type, quotes, market=curve)
        sharded = value_columns(cols, SETTLEMENT, quote_type, quotes, market=curve, shard_size=700)
        assert equal(whole, sharded)
    parallel = value_columns(cols, SETTLEMENT, "spread", 0.01, market=market, shard_size=1_000, workers=2)
    assert equal(whole, parallel)


def test_sharded_errors():
    cols = synthetic_bonds(10, 1)
    with pytest.raises(BondEngineError, match="quote_type"):
        value_columns(cols, SETTLEMENT, "price", 100)
    with pytest.raises(BondEngineError, match="market"):
        value_columns(cols, SETTLEMENT, "spread", 0.01)
    with pytest.raises(BondEngineError, match="workers"):
        value_columns(cols, SETTLEMENT, "yield", 0.05, workers=0)
    with pytest.raises(BondEngineError, match="expected"):
        value_columns(cols, SETTLEMENT, "yield", [0.05, 0.06])
