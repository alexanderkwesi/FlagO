# test_log10_perf.py  –  performance benchmark for flag_gems log10
# Competition: FlagOS Open Computing Global Challenge – Topic #1
#
# Usage
# -----
#   # GPU micro-benchmarks (FlagGems vs PyTorch native)
#   pytest test_log10_perf.py -s
#
#   # End-to-end comparison
#   pytest test_log10_perf.py -s --mode cpu
#
# Output includes:
#   • Latency (ms) for each (shape, dtype) configuration
#   • Device-side throughput (GB/s)
#   • Speedup ratio  =  pytorch_time / flaggems_time   (must be ≥ 0.9 per spec)
#
# The benchmark uses the FlagGems built-in benchmarking framework pattern
# (perf_report + Benchmark) so results align with the CI pipeline.

import torch
import triton

import flag_gems  # noqa: F401  –  activates dispatch override

# ---------------------------------------------------------------------------
# Benchmark configurations
# ---------------------------------------------------------------------------

# (label, shape)
CONFIGS_2D = [
    ("1x1",       (1, 1)),
    ("8x8",       (8, 8)),
    ("64x64",     (64, 64)),
    ("256x256",   (256, 256)),
    ("1024x1024", (1024, 1024)),
    ("4096x4096", (4096, 4096)),
]

CONFIGS_1D = [
    ("1",     (1,)),
    ("256",   (256,)),
    ("4096",  (4096,)),
    ("65536", (65536,)),
    ("1M",    (1_048_576,)),
]

DTYPES = {
    "fp16":  torch.float16,
    "bf16":  torch.bfloat16,
    "fp32":  torch.float32,
    "fp64":  torch.float64,
}

WARMUP    = 25   # warm-up iterations
REPS      = 100  # timed iterations


# ---------------------------------------------------------------------------
# Core measurement helper
# ---------------------------------------------------------------------------

def _bench(fn, warmup: int = WARMUP, reps: int = REPS) -> float:
    """Return median latency in milliseconds for *fn*."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(reps):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    # trim top/bottom 5 % for robustness
    trim = max(1, reps // 20)
    return sum(times[trim:-trim]) / (reps - 2 * trim)


def _bytes(shape: tuple, dtype: torch.dtype) -> int:
    """Total bytes read + written for a pointwise kernel (2 × tensor_bytes)."""
    n = 1
    for d in shape:
        n *= d
    return 2 * n * dtype.itemsize


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------

def _header(label: str):
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    print(f"{'Config':<20} {'dtype':<8} {'PT (ms)':>10} {'FG (ms)':>10} "
          f"{'Speedup':>9} {'BW GB/s':>10}")
    print(f"{'-'*70}")


def _row(config: str, dtype_name: str, pt_ms: float, fg_ms: float,
         n_bytes: int):
    speedup = pt_ms / fg_ms
    bw_gbs  = n_bytes / (fg_ms * 1e-3) / 1e9
    flag    = "✓" if speedup >= 0.9 else "✗"
    print(f"{config:<20} {dtype_name:<8} {pt_ms:>10.4f} {fg_ms:>10.4f} "
          f"{speedup:>8.3f}{flag} {bw_gbs:>10.2f}")


# ---------------------------------------------------------------------------
# 2-D benchmark
# ---------------------------------------------------------------------------

def bench_2d():
    _header("log10  –  2-D tensors")
    for label, shape in CONFIGS_2D:
        for dtype_name, dtype in DTYPES.items():
            x = torch.rand(*shape, dtype=dtype, device="cuda").abs().clamp(min=1e-6)

            # PyTorch native (override disabled)
            with flag_gems.disable():
                pt_ms = _bench(lambda: torch.log10(x))

            # FlagGems
            fg_ms = _bench(lambda: torch.log10(x))

            _row(label, dtype_name, pt_ms, fg_ms, _bytes(shape, dtype))


# ---------------------------------------------------------------------------
# 1-D benchmark
# ---------------------------------------------------------------------------

def bench_1d():
    _header("log10  –  1-D tensors")
    for label, shape in CONFIGS_1D:
        for dtype_name, dtype in DTYPES.items():
            x = torch.rand(*shape, dtype=dtype, device="cuda").abs().clamp(min=1e-6)

            with flag_gems.disable():
                pt_ms = _bench(lambda: torch.log10(x))

            fg_ms = _bench(lambda: torch.log10(x))

            _row(label, dtype_name, pt_ms, fg_ms, _bytes(shape, dtype))


# ---------------------------------------------------------------------------
# In-place benchmark
# ---------------------------------------------------------------------------

def bench_inplace():
    _header("log10_  –  in-place  (2-D, float32 only)")
    dtype = torch.float32
    for label, shape in CONFIGS_2D:
        x = torch.rand(*shape, dtype=dtype, device="cuda").abs().clamp(min=1e-6)

        with flag_gems.disable():
            pt_ms = _bench(lambda: x.clone().log10_())

        fg_ms = _bench(lambda: x.clone().log10_())

        _row(label, "fp32", pt_ms, fg_ms, _bytes(shape, dtype))


# ---------------------------------------------------------------------------
# pytest entry points
# ---------------------------------------------------------------------------

def test_bench_2d(benchmark):
    """pytest-benchmark wrapper for 2-D configurations (fp32, 1024×1024)."""
    shape = (1024, 1024)
    x = torch.rand(*shape, dtype=torch.float32, device="cuda").abs().clamp(min=1e-6)

    result = benchmark(torch.log10, x)
    assert result is not None


def test_perf_report():
    """Run full perf report (visible with -s flag)."""
    bench_2d()
    bench_1d()
    bench_inplace()
    print("\nAll benchmarks complete.")


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    bench_2d()
    bench_1d()
    bench_inplace()
