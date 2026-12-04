"""Row softmax with the RPB (and the attention-width bias) fused into one kernel.

`dynamic_attention` evaluates `softmax(attn + rpb)` twice per block; doing the
add and the softmax as two passes costs one extra read+write of the full
attention tensor per branch, which is the largest single elementwise traffic in
the eager path at large batch.
"""
import torch
import triton
import triton.language as tl

from .launcher import plan_fast


@triton.jit
def _softmax_bias(X, BIAS, VB, Y, NROW, NPIX, XS,
                  K: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
                  HAS_B: tl.constexpr, HAS_VB: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BH + tl.arange(0, BH)
    k = tl.arange(0, BK)
    rm = r < NROW
    km = k < K
    m = rm[:, None] & km[None, :]
    x = tl.load(X + r[:, None] * XS + k[None, :], mask=m, other=-float("inf"))
    # same association as the reference: (attn + width bias) + rpb
    if HAS_VB:
        x += tl.load(VB + k, mask=km, other=0.0)[None, :]
    if HAS_B:
        bi = r % NPIX
        x += tl.load(BIAS + bi[:, None] * K + k[None, :], mask=m, other=0.0)
    mx = tl.max(x, 1)
    e = tl.exp(x - mx[:, None])
    s = tl.sum(e, 1)
    p = e / s[:, None]
    tl.store(Y + r[:, None] * K + k[None, :], p, mask=m)


def softmax_bias(x, bias=None, width_bias=None, k=None, out=None):
    """softmax over the first `k` entries of the last dim of `x` (B, heads, H, W, K'),
    with an optional RPB."""
    assert not torch.is_grad_enabled(), 'softmax_bias is inference-only'
    if x.stride(-1) != 1:
        # the `_ALGEBRA=ref` layout has the window dim as a non-unit stride
        x = x.contiguous()
    if not x.is_contiguous():
        xs = x.stride(-2)
    else:
        xs = x.shape[-1]
    K = k if k is not None else x.shape[-1]
    nrow = x.numel() // x.shape[-1]
    y = out if out is not None else torch.empty((*x.shape[:-1], K), dtype=x.dtype,
                                                device=x.device)
    b = bias if bias is not None else x
    vb = width_bias if width_bias is not None else x
    npix = bias.numel() // K if bias is not None else 1
    BH = 32
    BK = triton.next_power_of_2(K)
    key = ("sm", nrow, npix, xs, K, BH, BK, bias is not None,
           width_bias is not None, x.device.index)
    args = (x, b, vb, y, nrow, npix, xs)
    plan_fast(_softmax_bias, key, (triton.cdiv(nrow, BH),), args, num_warps=4,
              K=K, BH=BH, BK=BK, HAS_B=bias is not None,
              HAS_VB=width_bias is not None)(args)
    return y
