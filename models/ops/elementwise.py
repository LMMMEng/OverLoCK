"""Fused LayerScale residual and h_x/h_r scale-add over NCHW tensors."""
import torch
import triton
import triton.language as tl

from .launcher import aligned, plan_fast

_BLOCK = 1024


@triton.jit
def _residual(OUT, RES, W, B, Y, N, HW, C, MODE: tl.constexpr,
              HAS_W: tl.constexpr, HAS_B: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    c = (idx // HW) % C
    out = tl.load(OUT + idx, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(RES + idx, mask=mask, other=0.0).to(tl.float32)
    if HAS_W:
        w = tl.load(W + c, mask=mask, other=1.0).to(tl.float32)
    else:
        w = 1.0
    if HAS_B:
        b = tl.load(B + c, mask=mask, other=0.0).to(tl.float32)
    else:
        b = 0.0
    if MODE == 0:
        y = (res * w + b) + out
    else:
        y = res + (out * w + b)
    tl.store(Y + idx, y, mask=mask)


@triton.jit
def _scale_add(HX, HR, W1, B1, W2, B2, Y, N, HW, C,
               HAS_B1: tl.constexpr, HAS_B2: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    c = (idx // HW) % C
    hx = tl.load(HX + idx, mask=mask, other=0.0).to(tl.float32)
    hr = tl.load(HR + idx, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(W1 + c, mask=mask, other=1.0).to(tl.float32)
    w2 = tl.load(W2 + c, mask=mask, other=1.0).to(tl.float32)
    if HAS_B1:
        b1 = tl.load(B1 + c, mask=mask, other=0.0).to(tl.float32)
    else:
        b1 = 0.0
    if HAS_B2:
        b2 = tl.load(B2 + c, mask=mask, other=0.0).to(tl.float32)
    else:
        b2 = 0.0
    tl.store(Y + idx, (hx * w1 + b1) + (hr * w2 + b2), mask=mask)


@triton.jit
def _mul3(A, S, G, Y, N, HW, C, HAS_G: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    c = (idx // HW) % C
    a = tl.load(A + idx, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(S + (idx // HW), mask=mask, other=1.0).to(tl.float32)
    a = a * s
    if HAS_G:
        g = tl.load(G + idx, mask=mask, other=1.0).to(tl.float32)
        a = a * g
    tl.store(Y + idx, a, mask=mask)


def mul_scale_gate(a, scale, gate=None):
    """a * scale[b, c] (and * gate) in one pass; inference only."""
    assert not torch.is_grad_enabled(), "fused mul is inference-only"
    if not a.is_contiguous():
        a = a.contiguous()
    B, C, H, W = a.shape
    N = a.numel()
    HW = H * W
    y = torch.empty_like(a)
    sc = aligned(scale.reshape(B, C).contiguous())
    g = gate if gate is not None else a
    if gate is not None:
        assert gate.shape == a.shape and gate.is_contiguous()
    args = (a, sc, g, y, N, HW, C)
    key = ('mul3', N, HW, C, gate is not None, a.device.index)
    plan_fast(_mul3, key, (triton.cdiv(N, _BLOCK),), args, num_warps=4,
              HAS_G=gate is not None, BLOCK=_BLOCK)(args)
    return y


def _shape(t, C):
    return aligned(t.reshape(C).contiguous()) if t is not None else None


def residual(out, res, weight=None, bias=None, res_scale=True):
    assert not torch.is_grad_enabled(), "fused residual is inference-only"
    assert out.shape == res.shape
    if not out.is_contiguous():
        out = out.contiguous()
    if not res.is_contiguous():
        res = res.contiguous()
    B, C, H, W = out.shape
    N = out.numel()
    HW = H * W
    y = torch.empty_like(out)
    w = _shape(weight, C)
    b = _shape(bias, C)
    args = (out, res, w if w is not None else out, b if b is not None else out,
            y, N, HW, C)
    key = ('res', N, HW, C, bool(res_scale), w is not None, b is not None,
           out.device.index)
    plan_fast(_residual, key, (triton.cdiv(N, _BLOCK),), args, num_warps=4,
              MODE=0 if res_scale else 1, HAS_W=w is not None,
              HAS_B=b is not None, BLOCK=_BLOCK)(args)
    return y


def scale_add(h_x, h_r, w1, b1, w2, b2):
    assert not torch.is_grad_enabled(), "fused scale_add is inference-only"
    assert h_x.shape == h_r.shape
    if not h_x.is_contiguous():
        h_x = h_x.contiguous()
    if not h_r.is_contiguous():
        h_r = h_r.contiguous()
    B, C, H, W = h_x.shape
    N = h_x.numel()
    HW = H * W
    y = torch.empty_like(h_x)
    w1 = _shape(w1, C)
    w2 = _shape(w2, C)
    b1 = _shape(b1, C)
    b2 = _shape(b2, C)
    args = (h_x, h_r, w1, b1 if b1 is not None else h_x,
            w2, b2 if b2 is not None else h_x, y, N, HW, C)
    key = ('sadd', N, HW, C, b1 is not None, b2 is not None, h_x.device.index)
    plan_fast(_scale_add, key, (triton.cdiv(N, _BLOCK),), args, num_warps=4,
              HAS_B1=b1 is not None, HAS_B2=b2 is not None,
              BLOCK=_BLOCK)(args)
    return y
