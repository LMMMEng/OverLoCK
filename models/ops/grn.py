"""GRN (ConvNeXt-V2) in two Triton kernels: per-channel norm, then apply."""
import torch
import triton
import triton.language as tl

from .launcher import aligned, plan_fast

_BC = 16
_BHW = 256


@triton.jit
def _grn_norm(X, GX, HW, C, BC: tl.constexpr, BHW: tl.constexpr):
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
        x = x.to(tl.float32)
        acc += tl.sum(x * x, axis=1)
    tl.store(GX + b * C + c, tl.sqrt(acc), mask=cm)


@triton.jit
def _grn_apply(X, GX, GAMMA, BETA, Y, HW, C, BC: tl.constexpr,
               BHW: tl.constexpr, CP: tl.constexpr, HAS_BETA: tl.constexpr):
    pid = tl.program_id(0)
    nc = tl.cdiv(C, BC)
    b = pid // nc
    c = (pid % nc) * BC + tl.arange(0, BC)
    cm = c < C
    mc = tl.arange(0, CP)
    gx_all = tl.load(GX + b * C + mc, mask=mc < C, other=0.0)
    mean = tl.sum(gx_all) / C
    gx = tl.load(GX + b * C + c, mask=cm, other=0.0)
    gamma = tl.load(GAMMA + c, mask=cm, other=0.0)
    factor = gamma * (gx / (mean + 1e-6)) + 1.0
    if HAS_BETA:
        beta = tl.load(BETA + c, mask=cm, other=0.0)
    else:
        beta = tl.zeros([BC], tl.float32)
    for h0 in range(0, HW, BHW):
        hw = h0 + tl.arange(0, BHW)
        hm = hw < HW
        x = tl.load(X + (b * C + c[:, None]) * HW + hw[None, :],
                    mask=cm[:, None] & hm[None, :], other=0.0)
        y = factor[:, None] * x.to(tl.float32) + beta[:, None]
        tl.store(Y + (b * C + c[:, None]) * HW + hw[None, :], y,
                 mask=cm[:, None] & hm[None, :])


def grn(x, gamma, beta=None):
    """GRN over NCHW x; gamma/beta are (C,), output fp32 like the reference."""
    assert not torch.is_grad_enabled(), "fused GRN is inference-only"
    assert x.is_contiguous()
    B, C, H, W = x.shape
    HW = H * W
    gx = torch.empty((B, C), dtype=torch.float32, device=x.device)
    gamma = aligned(gamma.reshape(-1).contiguous())
    beta_t = aligned(beta.reshape(-1).contiguous()) if beta is not None else gamma
    x = aligned(x)
    grid = (B * triton.cdiv(C, _BC),)
    key = ('grn_norm', B, C, HW, x.device.index)
    plan_fast(_grn_norm, key, grid, (x, gx, HW, C), num_warps=4,
              BC=_BC, BHW=_BHW)((x, gx, HW, C))
    y = torch.empty((B, C, H, W), dtype=torch.float32, device=x.device)
    cp = 1
    while cp < C:
        cp *= 2
    key = ('grn_apply', B, C, HW, cp, beta is not None, x.device.index)
    plan_fast(_grn_apply, key, grid, (x, gx, gamma, beta_t, y, HW, C), num_warps=4,
              BC=_BC, BHW=_BHW, CP=cp, HAS_BETA=beta is not None)(
        (x, gx, gamma, beta_t, y, HW, C)
    )
    return y


# ---------------------------------------------------------------------------
# training: fwd + bwd.  y = (gamma * g/mean(g) + 1) * x + beta, g = ||x||_2 per
# (sample, channel).  Backward:
#   s_c  = sum_hw dy*gamma*x                 (per sample/channel)
#   p_c  = sum_hw dy*n*x,  q_c = sum_hw dy   (accumulated over the batch)
#   t    = mean_c(s_c * n_c)
#   dg_c = (s_c - t) / mean_b,   dx = (gamma*n + 1)*dy + dg_c * x / g_c
# ---------------------------------------------------------------------------
@triton.jit
def _grn_bwd_red(DY, X, GX, GAMMA, S, DGAM, DBETA, HW, C, CP: tl.constexpr,
                 BC: tl.constexpr, BHW: tl.constexpr):
    pid = tl.program_id(0)
    nc = tl.cdiv(C, BC)
    b = pid // nc
    c = (pid % nc) * BC + tl.arange(0, BC)
    cm = c < C
    mc = tl.arange(0, CP)
    mm = mc < C
    gx_all = tl.load(GX + b * C + mc, mask=mm, other=0.0)
    mean = tl.sum(gx_all) / C
    gx = tl.load(GX + b * C + c, mask=cm, other=0.0)
    n = gx / (mean + 1e-6)
    gamma = tl.load(GAMMA + c, mask=cm, other=0.0)
    s_acc = tl.zeros([BC], dtype=tl.float32)
    p_acc = tl.zeros([BC], dtype=tl.float32)
    q_acc = tl.zeros([BC], dtype=tl.float32)
    for h0 in range(0, HW, BHW):
        hw = h0 + tl.arange(0, BHW)
        hm = hw < HW
        off = (b * C + c[:, None]) * HW + hw[None, :]
        m2 = cm[:, None] & hm[None, :]
        x = tl.load(X + off, mask=m2, other=0.0).to(tl.float32)
        dy = tl.load(DY + off, mask=m2, other=0.0).to(tl.float32)
        s_acc += tl.sum(dy * gamma[:, None] * x, 1)
        p_acc += tl.sum(dy * n[:, None] * x, 1)
        q_acc += tl.sum(dy, 1)
    tl.store(S + b * C + c, s_acc, mask=cm)
    tl.atomic_add(DGAM + c, p_acc, mask=cm)
    tl.atomic_add(DBETA + c, q_acc, mask=cm)


@triton.jit
def _grn_bwd_dg(S, GX, DG, HW, C, CP: tl.constexpr, BC: tl.constexpr):
    b = tl.program_id(0)
    mc = tl.arange(0, CP)
    mm = mc < C
    gx_all = tl.load(GX + b * C + mc, mask=mm, other=0.0)
    mean = tl.sum(gx_all) / C
    s_all = tl.load(S + b * C + mc, mask=mm, other=0.0)
    n_all = gx_all / (mean + 1e-6)
    t = tl.sum(s_all * n_all) / C
    for c0 in range(0, C, BC):
        c = c0 + tl.arange(0, BC)
        cm = c < C
        s = tl.load(S + b * C + c, mask=cm, other=0.0)
        dg = (s - t) / (mean + 1e-6)
        tl.store(DG + b * C + c, dg, mask=cm)


@triton.jit
def _grn_bwd_dx(DY, X, GX, GAMMA, DG, DX, HW, C, CP: tl.constexpr,
                BC: tl.constexpr, BHW: tl.constexpr):
    pid = tl.program_id(0)
    nc = tl.cdiv(C, BC)
    b = pid // nc
    c = (pid % nc) * BC + tl.arange(0, BC)
    cm = c < C
    mc = tl.arange(0, CP)
    mm = mc < C
    gx_all = tl.load(GX + b * C + mc, mask=mm, other=0.0)
    mean = tl.sum(gx_all) / C
    gx = tl.load(GX + b * C + c, mask=cm, other=0.0)
    gamma = tl.load(GAMMA + c, mask=cm, other=0.0)
    dg = tl.load(DG + b * C + c, mask=cm, other=0.0)
    factor = gamma * (gx / (mean + 1e-6)) + 1.0
    gsafe = tl.maximum(gx, 1e-12)
    for h0 in range(0, HW, BHW):
        hw = h0 + tl.arange(0, BHW)
        hm = hw < HW
        off = (b * C + c[:, None]) * HW + hw[None, :]
        m2 = cm[:, None] & hm[None, :]
        x = tl.load(X + off, mask=m2, other=0.0).to(tl.float32)
        dy = tl.load(DY + off, mask=m2, other=0.0).to(tl.float32)
        dx = factor[:, None] * dy + (dg / gsafe)[:, None] * x
        tl.store(DX + off, dx, mask=m2)


class GRNFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, beta):
        B, C, H, W = x.shape
        HW = H * W
        g_shape = gamma.shape
        b_shape = beta.shape if beta is not None else None
        xc = x if x.is_contiguous() else x.contiguous()
        xc = aligned(xc)
        gamma = aligned(gamma.reshape(-1).contiguous())
        beta_t = aligned(beta.reshape(-1).contiguous()) if beta is not None else gamma
        gx = torch.empty((B, C), dtype=torch.float32, device=x.device)
        plan_fast(_grn_norm, ('grn_norm', B, C, HW, x.device.index),
                  (B * triton.cdiv(C, _BC),), (xc, gx, HW, C), num_warps=4,
                  BC=_BC, BHW=_BHW)((xc, gx, HW, C))
        y = torch.empty((B, C, H, W), dtype=torch.float32, device=x.device)
        cp = triton.next_power_of_2(C)
        plan_fast(_grn_apply, ('grn_apply', B, C, HW, cp, beta is not None,
                               x.device.index),
                  (B * triton.cdiv(C, _BC),), (xc, gx, gamma, beta_t, y, HW, C),
                  num_warps=4, BC=_BC, BHW=_BHW, CP=cp,
                  HAS_BETA=beta is not None)((xc, gx, gamma, beta_t, y, HW, C))
        ctx.save_for_backward(xc, gx, gamma, beta_t)
        ctx.has_beta = beta is not None
        ctx.g_shape = g_shape
        ctx.b_shape = b_shape
        return y

    @staticmethod
    def backward(ctx, dy):
        x, gx, gamma, beta = ctx.saved_tensors
        B, C, H, W = x.shape
        HW = H * W
        dy = dy if dy.is_contiguous() else dy.contiguous()
        dy = aligned(dy)
        cp = triton.next_power_of_2(C)
        s = torch.empty((B, C), dtype=torch.float32, device=x.device)
        dgam = torch.zeros(C, dtype=torch.float32, device=x.device)
        dbet = torch.zeros(C, dtype=torch.float32, device=x.device)
        grid = (B * triton.cdiv(C, _BC),)
        dev = x.device.index
        plan_fast(_grn_bwd_red, ('grn_red', B, C, HW, cp, dev), grid,
                  (dy, x, gx, gamma, s, dgam, dbet, HW, C), num_warps=4,
                  CP=cp, BC=_BC, BHW=_BHW)((dy, x, gx, gamma, s, dgam, dbet, HW, C))
        dg = torch.empty((B, C), dtype=torch.float32, device=x.device)
        plan_fast(_grn_bwd_dg, ('grn_dg', B, C, cp, dev), (B,),
                  (s, gx, dg, HW, C), num_warps=4, CP=cp, BC=_BC)(
            (s, gx, dg, HW, C))
        dx = torch.empty((B, C, H, W), dtype=torch.float32, device=x.device)
        plan_fast(_grn_bwd_dx, ('grn_dx', B, C, HW, cp, dev), grid,
                  (dy, x, gx, gamma, dg, dx, HW, C), num_warps=4,
                  CP=cp, BC=_BC, BHW=_BHW)((dy, x, gx, gamma, dg, dx, HW, C))
        return (dx if ctx.needs_input_grad[0] else None,
                dgam.view(ctx.g_shape) if ctx.needs_input_grad[1] else None,
                dbet.view(ctx.b_shape)
                if (ctx.has_beta and ctx.needs_input_grad[2]) else None)


def grn_train(x, gamma, beta=None):
    """Differentiable GRN; gamma/beta are (C,) or (1,C,1,1) views."""
    return GRNFunction.apply(x, gamma, beta)
