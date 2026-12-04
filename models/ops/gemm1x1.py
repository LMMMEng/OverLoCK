"""1x1 convolution (= one batched GEMM) in Triton, with bias.

The backbone's 1x1 convs (`expand`, `proj`, `gate`, `mlp`, `high_level_proj`,
`head`) cost ~60 us of *host* time each through cuDNN's dispatch, which is a
large share of the eager path at small batch.
This kernel does the same arithmetic as one launch:

    Y[b] = W @ X[b] + bias        X (B, K, HW),  W (N, K),  Y (B, N, HW)

`fp16` inputs (AMP) accumulate in fp32, like cuDNN.
"""
import weakref

import torch
import triton
import triton.language as tl

from .launcher import aligned, plan_fast

_CAST = {}


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


@triton.jit
def _gemm_1x1(X, W, B, ADD, SCL, Y, K: tl.constexpr, N: tl.constexpr, HW: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, HAS_B: tl.constexpr,
              HAS_ADD: tl.constexpr, ACT: tl.constexpr, HAS_SCL: tl.constexpr,
              TF32: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < HW
    nm = rn < N
    xptr = X + b * K * HW
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        km = rk < K
        x = tl.load(xptr + rk[None, :] * HW + rm[:, None], mask=km[None, :] & mm[:, None], other=0.0)
        if HAS_SCL:
            s = tl.load(SCL + b * K + rk, mask=km, other=0.0)
            # the reference multiplies in fp32 (se_gate is fp32) and cuDNN then
            # rounds the conv input back to fp16 under autocast
            x = (x.to(tl.float32) * s[None, :]).to(X.dtype.element_ty)
        w = tl.load(W + rn[:, None] * K + rk[None, :], mask=nm[:, None] & km[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w), allow_tf32=TF32)
    if HAS_B:
        acc += tl.load(B + rn, mask=nm, other=0.0)[None, :]
    if ACT == 1:                                  # SiLU
        acc = acc / (1.0 + tl.exp(-acc))
    elif ACT == 2:                                # GELU (exact, erf)
        acc = 0.5 * acc * (1.0 + tl.math.erf(acc * 0.7071067811865476))
    elif ACT == 3:                                # sigmoid
        acc = 1.0 / (1.0 + tl.exp(-acc))
    if HAS_ADD:
        acc += tl.load(ADD + b * N * HW + rn[None, :] * HW + rm[:, None],
                       mask=nm[None, :] & mm[:, None], other=0.0)
    tl.store(Y + b * N * HW + rn[None, :] * HW + rm[:, None], acc,
             mask=nm[None, :] & mm[:, None])


_GEMM_WARPS = 4
# the shipped path is fp16 (fp32 1x1 convs go through cuDNN); the flag keeps the
# kernel's fp32 behaviour explicit for the operator tests
_GEMM_TF32 = True


def _cfg(N, HW, K):
    # tl.dot needs every tile dimension >= 16; the masks take care of the padding.
    # bn up to 256 measured best on the large-batch/large-channel shapes;
    # smaller N keeps its own tile.
    # bm stays at 64 even for tiny maps: a [32, 256] fp32 dot (e.g. a 5x5 stage map)
    # makes triton 2.3.1 abort in ConvertLayoutOpToLLVM ("UNREACHABLE").
    bm = 64
    bn = max(16, min(256, _next_pow2(N)))
    bk = max(16, 32 if K >= 32 else _next_pow2(K))
    return bm, bn, bk


def _weight(conv_w, dt):
    """(N, K) view of the weight in the compute dtype.

    Cached per (storage identity, version, dtype) and held through a weak reference
    to the source tensor: a plain `data_ptr` key would leak every model ever run
    (the entry keeps the weight alive) and could hand a new model the previous
    model's cast when the allocator reuses the address.
    """
    key = (conv_w.data_ptr(), -1 if conv_w.is_inference() else conv_w._version, dt)
    ent = _CAST.get(key)
    if ent is not None:
        src, c = ent
        if src() is conv_w:
            return c
        _CAST.pop(key, None)
    c = conv_w.reshape(conv_w.shape[0], -1)
    if c.dtype != dt:
        c = c.to(dt).contiguous()
    if len(_CAST) > 512:                   # ad-hoc eviction bound
        _CAST.clear()
    _CAST[key] = (weakref.ref(conv_w), c)
    return c


def fused_conv1x1(x, weight, bias=None, add=None, act=0, scale=None):
    """1x1 conv (stride 1) over NCHW `x` as one batched GEMM.

    No autograd: call it from an inference path.  (`_weight` caches a cast copy per
    weight version, so an in-place `param.data` edit that does not bump the version
    counter would go unnoticed.)
    """
    assert not torch.is_grad_enabled(), 'fused_conv1x1 is inference-only'
    B, K, H, Wd = x.shape
    N = weight.shape[0]
    HW = H * Wd
    if HW <= 1:
        y = torch.nn.functional.conv2d(x * scale if scale is not None else x,
                                       weight, bias)
        if act == 1:
            y = torch.nn.functional.silu(y)
        elif act == 2:
            y = torch.nn.functional.gelu(y)
        elif act == 3:
            y = torch.sigmoid(y)
        return y if add is None else y + add
    if not x.is_contiguous():
        x = x.contiguous()
    x = aligned(x)
    xv = x.view(B, K, HW)
    # autocast makes the reference conv return fp16 even for an fp32 input (the
    # fused LayerNorm/GRN outputs are fp32)
    amp16 = (torch.is_autocast_enabled()
             and torch.get_autocast_gpu_dtype() == torch.float16)
    dt = torch.float16 if amp16 else xv.dtype
    if xv.dtype != dt:
        xv = xv.to(dt)
    w = _weight(weight, dt)
    b = bias if bias is not None else xv
    y = torch.empty((B, N, HW), dtype=dt, device=x.device)
    bm, bn, bk = _cfg(N, HW, K)
    if add is not None:
        assert add.shape == (B, N, H, Wd) and add.is_contiguous()
    a = add.view(B, N, HW) if add is not None else xv
    if scale is not None:
        sc = aligned(scale.reshape(B, K).contiguous())
    else:
        sc = xv
    args = (xv, w, b, a, sc, y)
    key = ('g1x1', B, K, HW, N, bm, bn, bk, bias is not None, add is not None,
           act, scale is not None, x.device.index)
    plan_fast(_gemm_1x1, key, (triton.cdiv(HW, bm), triton.cdiv(N, bn), B), args,
              num_warps=_GEMM_WARPS, K=K, N=N, HW=HW, BM=bm, BN=bn, BK=bk,
              HAS_B=bias is not None, HAS_ADD=add is not None, ACT=act,
              HAS_SCL=scale is not None, TF32=_GEMM_TF32)(args)
    return y.view(B, N, H, Wd)
