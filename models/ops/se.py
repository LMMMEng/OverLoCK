"""Squeeze-excitation gate as three Triton kernels (mean, fc1+gelu, fc2+sigmoid).

The reference is `pool -> conv(C -> C/8) -> gelu -> conv(C/8 -> C) -> sigmoid`;
at bs1 the five launches cost more than the arithmetic, and at large batch the
intermediate 1x1 spatial tensors are pure overhead.
"""
import torch
import triton
import triton.language as tl

from .launcher import aligned, plan_fast

_BC = 32
_BHW = 512
_BO = 64


@triton.jit
def _se_mean(X, M, HW, C, BC: tl.constexpr, BHW: tl.constexpr):
    pid = tl.program_id(0)
    nc = tl.cdiv(C, BC)
    b = pid // nc
    c = (pid % nc) * BC + tl.arange(0, BC)
    cm = c < C
    acc = tl.zeros([BC], tl.float32)
    for h0 in range(0, HW, BHW):
        hw = h0 + tl.arange(0, BHW)
        hm = hw < HW
        x = tl.load(X + (b * C + c[:, None]) * HW + hw[None, :],
                    mask=cm[:, None] & hm[None, :], other=0.0)
        acc += tl.sum(x.to(tl.float32), 1)
    tl.store(M + b * C + c, acc / HW, mask=cm)


@triton.jit
def _se_fc(M, W, B, OUT, CIN, COUT, BO: tl.constexpr, BC: tl.constexpr,
           ACT: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)
    o = pid_o * BO + tl.arange(0, BO)
    om = o < COUT
    acc = tl.zeros([BO], tl.float32)
    for c0 in range(0, CIN, BC):
        c = c0 + tl.arange(0, BC)
        cm = c < CIN
        m = tl.load(M + pid_b * CIN + c, mask=cm, other=0.0)
        w = tl.load(W + o[:, None] * CIN + c[None, :],
                    mask=om[:, None] & cm[None, :], other=0.0)
        acc += tl.sum(w * m[None, :], 1)
    acc += tl.load(B + o, mask=om, other=0.0)
    if ACT == 1:      # GELU (exact)
        acc = 0.5 * acc * (1.0 + tl.math.erf(acc * 0.7071067811865476))
    elif ACT == 2:    # sigmoid
        acc = 1.0 / (1.0 + tl.exp(-acc))
    tl.store(OUT + pid_b * COUT + o, acc, mask=om)


def se_gate(x, w1, b1, w2, b2):
    """sigmoid(gelu(mean(x) @ W1^T + b1) @ W2^T + b2), shape (B, C, 1, 1)."""
    assert not torch.is_grad_enabled(), "fused SE gate is inference-only"
    x = aligned(x)
    B, C, H, W = x.shape
    HW = H * W
    c_in = w1.shape[1]
    inner = w1.shape[0]
    assert c_in == C and w2.shape[1] == inner and w2.shape[0] == C
    w1 = aligned(w1.reshape(inner, c_in))
    w2 = aligned(w2.reshape(C, inner))
    dev = x.device.index
    m = torch.empty((B, c_in), dtype=torch.float32, device=x.device)
    h = torch.empty((B, inner), dtype=torch.float32, device=x.device)
    y = torch.empty((B, C, 1, 1), dtype=torch.float32, device=x.device)
    plan_fast(_se_mean, ("se_mean", B, c_in, HW, dev),
              (B * triton.cdiv(c_in, _BC),), (x, m, HW, c_in), num_warps=4,
              BC=_BC, BHW=_BHW)((x, m, HW, c_in))
    plan_fast(_se_fc, ("se_fc1", B, c_in, inner, dev),
              (B, triton.cdiv(inner, _BO)), (m, w1, b1, h, c_in, inner),
              num_warps=4, BO=_BO, BC=_BC, ACT=1)((m, w1, b1, h, c_in, inner))
    plan_fast(_se_fc, ("se_fc2", B, inner, C, dev),
              (B, triton.cdiv(C, _BO)), (h, w2, b2, y, inner, C),
              num_warps=4, BO=_BO, BC=_BC, ACT=2)((h, w2, b2, y, inner, C))
    return y
