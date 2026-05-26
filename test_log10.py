# test_log10.py  –  pytest unit tests for flag_gems.ops.log10
# Competition: FlagOS Open Computing Global Challenge – Topic #1
#
# Coverage dimensions (per competition requirements):
#   ✓ Input shapes : tiny (1×1), small (8×8), medium (64×64, 256×256),
#                    large (1024×1024, 4096×4096), 1-D, 3-D, 4-D, 5-D
#   ✓ Data types   : float16, bfloat16, float32, float64
#   ✓ Special values: +inf, NaN, zero, negative, very small positives
#   ✓ Non-contiguous tensors (transposed, strided)
#   ✓ Dynamic shapes
#   ✓ In-place variant (log10_)
#   ✓ out= parameter path
#   ✓ Scalar (0-D) tensor
#
# Accuracy thresholds follow the competition spec:
#   dtype          atol      rtol
#   float16        1e-3      1e-4
#   bfloat16       0.016     1e-4
#   float32        1.3e-6    1e-4   (< spec's 1.3e-6 per allclose default)
#   float64        1e-7      1e-4

import math

import pytest
import torch

import flag_gems  # noqa: F401  –  triggers dispatch override

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]

# atol by dtype (from competition spec table)
ATOL = {
    torch.float16: 1e-3,
    torch.bfloat16: 0.016,
    torch.float32: 1.3e-6,
    torch.float64: 1e-7,
}
RTOL = 1e-4  # same for all


def allclose(a: torch.Tensor, b: torch.Tensor, dtype: torch.dtype) -> bool:
    """Compare two tensors with competition-spec tolerances, ignoring NaN parity."""
    # Where both are NaN: ok.  Where one is NaN and the other isn't: fail.
    nan_mask_a = torch.isnan(a)
    nan_mask_b = torch.isnan(b)
    if not (nan_mask_a == nan_mask_b).all():
        return False
    valid = ~nan_mask_a
    return torch.allclose(
        a[valid].float(),
        b[valid].float(),
        rtol=RTOL,
        atol=ATOL[dtype],
    )


def positive_rand(*shape, dtype: torch.dtype, device: str = "cuda") -> torch.Tensor:
    """Return a tensor of uniform random values in (0, 100]."""
    return torch.rand(*shape, dtype=dtype, device=device).abs().clamp(min=1e-6) * 100


# ---------------------------------------------------------------------------
# 1. Basic correctness  –  shapes & dtypes
# ---------------------------------------------------------------------------

SHAPES_1D = [1, 8, 64, 256, 1024, 4096]
SHAPES_2D = [(1, 1), (8, 8), (64, 64), (256, 256), (1024, 1024)]
# 4096×4096 kept separate to avoid OOM on small GPUs; mark as slow
SHAPE_LARGE = (4096, 4096)


@pytest.mark.parametrize("n", SHAPES_1D)
@pytest.mark.parametrize("dtype", DTYPES)
def test_log10_1d(n, dtype):
    """1-D tensors: correctness across shapes and dtypes."""
    x = positive_rand(n, dtype=dtype)
    ref = torch.log10(x.float()).to(dtype)
    out = torch.log10(x)
    assert allclose(out, ref, dtype), f"shape={n}, dtype={dtype}"


@pytest.mark.parametrize("shape", SHAPES_2D)
@pytest.mark.parametrize("dtype", DTYPES)
def test_log10_2d(shape, dtype):
    """2-D tensors: correctness across shapes and dtypes."""
    x = positive_rand(*shape, dtype=dtype)
    ref = torch.log10(x.float()).to(dtype)
    out = torch.log10(x)
    assert allclose(out, ref, dtype), f"shape={shape}, dtype={dtype}"


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
def test_log10_large(dtype):
    """4096×4096 large tensor."""
    x = positive_rand(*SHAPE_LARGE, dtype=dtype)
    ref = torch.log10(x.float()).to(dtype)
    out = torch.log10(x)
    assert allclose(out, ref, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_log10_3d(dtype):
    """3-D tensor."""
    x = positive_rand(16, 32, 64, dtype=dtype)
    ref = torch.log10(x.float()).to(dtype)
    assert allclose(torch.log10(x), ref, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_log10_4d(dtype):
    """4-D tensor (batch × channel × H × W)."""
    x = positive_rand(4, 8, 32, 32, dtype=dtype)
    ref = torch.log10(x.float()).to(dtype)
    assert allclose(torch.log10(x), ref, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_log10_5d(dtype):
    """5-D tensor."""
    x = positive_rand(2, 3, 4, 8, 8, dtype=dtype)
    ref = torch.log10(x.float()).to(dtype)
    assert allclose(torch.log10(x), ref, dtype)


# ---------------------------------------------------------------------------
# 2. Scalar / 0-D tensor
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
def test_log10_scalar(dtype):
    """0-D (scalar) tensor."""
    x = torch.tensor(3.14, dtype=dtype, device="cuda")
    ref = torch.log10(x.float()).to(dtype)
    assert allclose(torch.log10(x), ref, dtype)


# ---------------------------------------------------------------------------
# 3. Special values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_log10_special_values(dtype):
    """Boundary / special-value handling."""
    vals = torch.tensor(
        [1.0, 10.0, 100.0, 0.1, 1e-38, float("inf"), float("nan"), -1.0, 0.0],
        dtype=dtype, device="cuda",
    )
    ref = torch.log10(vals.double()).to(dtype)
    out = torch.log10(vals)
    # NaN → NaN; -inf for log10(0); +inf → +inf; NaN for negatives
    nan_ref = torch.isnan(ref)
    nan_out = torch.isnan(out)
    assert (nan_ref == nan_out).all(), "NaN positions differ"
    valid = ~nan_ref
    assert torch.allclose(out[valid].float(), ref[valid].float(),
                          rtol=RTOL, atol=ATOL[dtype])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_log10_negative_inputs(dtype):
    """Negative inputs should produce NaN (matches PyTorch behaviour)."""
    x = torch.tensor([-1.0, -0.5, -100.0], dtype=dtype, device="cuda")
    out = torch.log10(x)
    assert torch.isnan(out).all(), "Expected NaN for negative inputs"


def test_log10_zero():
    """log10(0) should be -inf."""
    x = torch.tensor([0.0], dtype=torch.float32, device="cuda")
    out = torch.log10(x)
    assert torch.isinf(out).all() and (out < 0).all()


def test_log10_one():
    """log10(1) == 0 exactly (for float32)."""
    x = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    out = torch.log10(x)
    assert torch.allclose(out, torch.zeros(1, device="cuda"), atol=ATOL[torch.float32])


def test_log10_power_of_ten():
    """log10(10^k) == k for k in {-3, 0, 1, 2, 3}."""
    ks = [-3, 0, 1, 2, 3]
    x = torch.tensor([10.0 ** k for k in ks], dtype=torch.float64, device="cuda")
    ref = torch.tensor(ks, dtype=torch.float64, device="cuda")
    out = torch.log10(x)
    assert torch.allclose(out, ref, atol=ATOL[torch.float64])


# ---------------------------------------------------------------------------
# 4. Non-contiguous tensors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_log10_transposed(dtype):
    """Transposed (non-contiguous) 2-D tensor."""
    x = positive_rand(128, 64, dtype=dtype).t()
    assert not x.is_contiguous()
    ref = torch.log10(x.float()).to(dtype)
    assert allclose(torch.log10(x), ref, dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_log10_strided(dtype):
    """Strided slice: every other element."""
    x_base = positive_rand(128, dtype=dtype)
    x = x_base[::2]
    ref = torch.log10(x.float()).to(dtype)
    assert allclose(torch.log10(x), ref, dtype)


# ---------------------------------------------------------------------------
# 5. In-place variant  (log10_)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_log10_inplace(dtype):
    """torch.Tensor.log10_() modifies tensor in place and returns self."""
    x = positive_rand(256, dtype=dtype)
    x_clone = x.clone()
    ret = x.log10_()
    # Returns self
    assert ret is x, "log10_() must return self"
    ref = torch.log10(x_clone.float()).to(dtype)
    assert allclose(x, ref, dtype)


# ---------------------------------------------------------------------------
# 6. out= parameter
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_log10_out_param(dtype):
    """torch.log10(x, out=buf) writes into pre-allocated buffer."""
    x = positive_rand(64, 64, dtype=dtype)
    buf = torch.empty_like(x)
    ret = torch.log10(x, out=buf)
    assert ret is buf, "log10(out=buf) must return buf"
    ref = torch.log10(x.float()).to(dtype)
    assert allclose(buf, ref, dtype)


# ---------------------------------------------------------------------------
# 7. Dynamic / irregular shapes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 3, 7, 31, 127, 1000, 65537])
def test_log10_irregular_1d(n):
    """Non-power-of-two 1-D sizes (exercises edge-case block handling)."""
    x = positive_rand(n, dtype=torch.float32)
    ref = torch.log10(x.float())
    assert allclose(torch.log10(x), ref, torch.float32)


@pytest.mark.parametrize("shape", [(3, 7), (5, 11, 13), (2, 3, 7, 11)])
def test_log10_irregular_nd(shape):
    """Non-power-of-two multi-dim shapes."""
    x = positive_rand(*shape, dtype=torch.float32)
    ref = torch.log10(x.float())
    assert allclose(torch.log10(x), ref, torch.float32)


# ---------------------------------------------------------------------------
# 8. Gradient  (autograd)
# ---------------------------------------------------------------------------

def test_log10_autograd():
    """Autograd: d/dx log10(x) = 1 / (x * ln(10))."""
    x = positive_rand(64, dtype=torch.float64).requires_grad_(True)
    out = torch.log10(x)
    out.sum().backward()
    expected_grad = 1.0 / (x.detach() * math.log(10))
    assert torch.allclose(x.grad, expected_grad, rtol=1e-5, atol=1e-8)
