# log10.py  –  FlagGems implementation of torch.log10
# Schema : log10(Tensor self) -> Tensor
# Category: Pointwise
# Competition: FlagOS Open Computing Global Challenge – Topic #1 (Easy)
#
# PyTorch reference: https://docs.pytorch.org/docs/stable/generated/torch.log10.html
# Mathematical definition:  y_i = log10(x_i)
#
# Implementation strategy
# -----------------------
# log10(x) = log(x) / log(10) = log(x) * LOG10E   (where LOG10E ≈ 0.4342944819)
# We compute in float32 internally for numerical safety, then cast back.
# The @pointwise_dynamic decorator from FlagGems handles:
#   • arbitrary input shapes & broadcasting
#   • memory-layout awareness (contiguous / non-contiguous)
#   • kernel block-size auto-tuning via LibEntry
#   • in-place (out=) support
#
# Supported dtypes  : float16, bfloat16, float32, float64
# In-place variant  : torch.log10_(input)   (out parameter path)

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic


# ---------------------------------------------------------------------------
# Triton kernel  (used by the @pointwise_dynamic path automatically)
# ---------------------------------------------------------------------------

# LOG10E = 1 / ln(10)
_LOG10E: tl.constexpr = 0.4342944819032518


@pointwise_dynamic(promotion_methods=[("self", "DEFAULT")])
@triton.jit
def log10_kernel(x):
    """Element-wise log base-10.

    Args:
        x: Input element (any floating-point dtype).

    Returns:
        log10(x) as the same promoted dtype.
    """
    # Upcast to float32 for numerically stable log computation
    x_fp32 = x.to(tl.float32)
    # tl.log is natural logarithm; multiply by 1/ln(10) to get log10
    result = tl.log(x_fp32) * _LOG10E
    return result


# ---------------------------------------------------------------------------
# Public API – mirrors torch.log10 exactly
# ---------------------------------------------------------------------------

def log10(self: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Compute the base-10 logarithm of each element of *self*.

    Implements ``torch.log10`` via a Triton pointwise kernel.

    Args:
        self (Tensor): The input tensor.  Must be a floating-point dtype.
        out  (Tensor, optional): If provided, the result is written into
            this tensor (in-place output).  Must be broadcastable with
            the result shape.

    Returns:
        Tensor: A new tensor (or *out*) with ``y_i = log10(x_i)``.

    Example::

        >>> import torch, flag_gems
        >>> flag_gems.enable()
        >>> a = torch.tensor([1.0, 10.0, 100.0, 0.1])
        >>> torch.log10(a)
        tensor([ 0.,  1.,  2., -1.])
    """
    return log10_kernel(self, out0=out)


def log10_(self: torch.Tensor) -> torch.Tensor:
    """In-place version of :func:`log10`.

    Writes ``log10(x_i)`` into *self* and returns it.

    Args:
        self (Tensor): Input tensor, modified in place.

    Returns:
        Tensor: *self* after the operation.
    """
    return log10_kernel(self, out0=self)
