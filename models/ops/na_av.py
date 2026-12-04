"""Neighbourhood attention (NA2D) value phase in Triton: av, with its backward.

Replaces `natten.functional.na2d_av`, which costs 50-77 us of *host* time per
call (2 calls per block) because natten dispatches a cutlass kernel per tile and
wraps it in an autograd Function.  These kernels work directly on the model's
(B, heads, H, W, d) layouts, so the rearrange/chunk/cat chains around natten
disappear as well.

Semantics, reverse-engineered from natten 0.17 (tests/test_na_grad.py checks
all of it against natten on the model's real window/shape combinations):

  * The window is *never* masked: it slides to stay inside the image, in whole
    steps of the dilation, on the query's own sublattice:
        hi = size - 1 - (K - 1) * d
        j  = clamp(K // 2, ceil((p - hi) / d), p // d)
        start = p - j * d ,  taps = start + k * d,  k = 0 .. K - 1

Shape and batch are *runtime* arguments: one binary serves every resolution and
batch size (only the window, dilation and dtype are compiled in), which keeps the
first-call compile cost to two kernels per model.

Backward (training): `NAV` is an autograd Function whose gradients come from two
atomics-free kernels -- a query-centric gather (dattn) and a key-centric scatter
(dv) in which every key gathers the queries whose window contains it
(p = n + o*d, tap k = j(p) - o).
"""
import torch
import triton
import triton.language as tl

from .launcher import aligned, plan_fast, plan_for

_UNROLL = 8          # taps in flight per rolled iteration
_BHW = 32            # pixels per program
_WARPS = 4


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _bd(d):
    return max(16, _next_pow2(d))


@triton.jit
def _start_steps(p, size, K: tl.constexpr, d: tl.constexpr):
    """Window slide (in dilation steps) that keeps the window full and in bounds."""
    hi = size - 1 - (K - 1) * d
    jmin = tl.where(p <= hi, 0, (p - hi + d - 1) // d)
    return tl.minimum(tl.maximum(K // 2, jmin), p // d)


@triton.jit
def _na_av(ATT, V, V2, OUT, H, W, HW, NH: tl.constexpr,
           D: tl.constexpr, BD: tl.constexpr, BHW: tl.constexpr,
           KH: tl.constexpr, KW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr,
           K2: tl.constexpr, UNROLL: tl.constexpr, HAS_V2: tl.constexpr,
           OUT_MODE: tl.constexpr, BR: tl.constexpr, V2_PACKED: tl.constexpr):
    """sum_t attn[..., t] * (v + v_add)_shifted, written straight into the target layout."""
    pid = tl.program_id(0)
    tiles = tl.cdiv(HW, BHW)
    b = pid // (NH * tiles)
    h = (pid // tiles) % NH
    hw1 = (pid % tiles) * BHW + tl.arange(0, BHW)
    ok = hw1 < HW
    hw = tl.where(ok, hw1, 0)
    y = hw // W
    x = hw % W
    c = tl.arange(0, BD)
    cm = c < D
    base = (b * NH + h) * HW
    acc = tl.zeros([BHW, BD], dtype=tl.float32)
    jh = _start_steps(y, H, KH, DH)
    jw = _start_steps(x, W, KW, DW)
    sy = y - jh * DH
    sx = x - jw * DW
    ucols = tl.arange(0, UNROLL)
    for t0 in range(0, K2, UNROLL):
        # one vectorised row of K2-contiguous scores per pixel instead of one
        # 4-byte strided load per tap (8x fewer transactions on the attn side)
        atile = tl.load(ATT + (base + hw)[:, None] * K2 + (t0 + ucols)[None, :],
                        mask=ok[:, None] & (t0 + ucols < K2)[None, :], other=0.0)
        for dt in tl.static_range(UNROLL):
            t = t0 + dt
            m = ok & (t < K2)
            tc = tl.where(t < K2, t, 0)
            kh = tc // KW
            kw = tc % KW
            a = tl.sum(tl.where(ucols == dt, atile, 0.0), 1)
            voff = (base + (sy + kh * DH) * W + (sx + kw * DW))[:, None] * D + c[None, :]
            v = tl.load(V + voff, mask=m[:, None] & cm[None, :], other=0.0)
            if HAS_V2:
                if V2_PACKED:
                    # the addend is this buffer's branch-0 region, already written by
                    # the previous launch; it is read at the same *shifted* neighbour
                    hw2 = (sy + kh * DH) * W + (sx + kw * DW)
                    v2off = (((b.to(tl.int64) * 2 * NH + h) * D + c.to(tl.int64))[None, :]
                             * HW + hw2[:, None])
                    v += tl.load(V2 + v2off, mask=m[:, None] & cm[None, :], other=0.0)
                else:
                    v += tl.load(V2 + voff, mask=m[:, None] & cm[None, :], other=0.0)
            acc += a.to(tl.float32)[:, None] * v.to(tl.float32)
    if OUT_MODE == 0:                       # (B, nh, H*W, d)
        dst = (base + hw)[:, None] * D + c[None, :]
        msk = ok[:, None] & cm[None, :]
    elif OUT_MODE == 1:                     # (B, 2*nh*d, H*W): branch-major channels
        ch = (b.to(tl.int64) * 2 * NH + BR * NH) * D + h * D + c.to(tl.int64)
        dst = ch[None, :] * HW + hw[:, None]
        msk = ok[:, None] & cm[None, :]
    else:                                   # (B, 2*nh, d, H*W): head-major channels
        ch = (b.to(tl.int64) * 2 * NH + BR * NH + h) * D + c.to(tl.int64)
        dst = ch[None, :] * HW + hw[:, None]
        msk = ok[:, None] & cm[None, :]
    tl.store(OUT + dst, acc, mask=msk)


@triton.jit
def _na_bwd_gather(Q, K, V, ATT, DATT, DOUT, DQ, DATOUT, DS, H, W, HW,
                   NH: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, BHW: tl.constexpr,
                   KH: tl.constexpr, KW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr,
                   K2: tl.constexpr, UNROLL: tl.constexpr, DO_QK: tl.constexpr,
                   DO_AV: tl.constexpr):
    """Query-centric part of the backward, no atomics.

    DO_AV: dattn from the value phase (stored to DATOUT).  DO_QK: the softmax
    backward ds (stored to DS for the scatter pass) and dq; when both are set the
    av phase belongs to the same Function, so its dattn is added to the incoming
    one before the softmax backward.
    """
    pid = tl.program_id(0)
    tiles = tl.cdiv(HW, BHW)
    b = pid // (NH * tiles)
    h = (pid // tiles) % NH
    hw1 = (pid % tiles) * BHW + tl.arange(0, BHW)
    ok = hw1 < HW
    hw = tl.where(ok, hw1, 0)
    y = hw // W
    x = hw % W
    c = tl.arange(0, BD)
    cm = c < D
    base = (b * NH + h) * HW
    row = (base + hw)[:, None]
    lmask = ok[:, None] & cm[None, :]
    if DO_QK:
        q = tl.load(Q + row * D + c[None, :], mask=lmask, other=0.0).to(tl.float32)
    if DO_AV:
        dout = tl.load(DOUT + row * D + c[None, :], mask=lmask, other=0.0).to(tl.float32)
    jh = _start_steps(y, H, KH, DH)
    jw = _start_steps(x, W, KW, DW)
    sy = y - jh * DH
    sx = x - jw * DW
    ucols = tl.arange(0, UNROLL)
    s = tl.zeros([BHW], dtype=tl.float32)
    if DO_AV:                                   # pass 1: dattn, and sum(dattn_total * attn)
        for t0 in range(0, K2, UNROLL):
            m = ok[:, None] & (t0 + ucols < K2)[None, :]
            atile = tl.load(ATT + row * K2 + (t0 + ucols)[None, :], mask=m, other=0.0).to(tl.float32)
            dtile = tl.zeros([BHW, UNROLL], dtype=tl.float32)
            for dt in tl.static_range(UNROLL):
                t = t0 + dt
                mm = ok & (t < K2)
                tc = tl.where(t < K2, t, 0)
                kh = tc // KW
                kw = tc % KW
                noff = (base + (sy + kh * DH) * W + (sx + kw * DW))[:, None]
                v = tl.load(V + noff * D + c[None, :], mask=mm[:, None] & cm[None, :], other=0.0).to(tl.float32)
                da = tl.sum(dout.to(tl.float32) * v, 1)
                dtile = tl.where(ucols[None, :] == dt, da[:, None], dtile)
            tl.store(DATOUT + row * K2 + (t0 + ucols)[None, :], dtile.to(DATOUT.dtype.element_ty), mask=m)
            if DO_QK:
                dd = tl.load(DATT + row * K2 + (t0 + ucols)[None, :], mask=m, other=0.0).to(tl.float32)
                s += tl.sum((dd + dtile) * atile, 1)
    elif DO_QK:                                 # pass 1: sum(datt * attn)
        for t0 in range(0, K2, UNROLL):
            m = ok[:, None] & (t0 + ucols < K2)[None, :]
            a = tl.load(ATT + row * K2 + (t0 + ucols)[None, :], mask=m, other=0.0).to(tl.float32)
            dd = tl.load(DATT + row * K2 + (t0 + ucols)[None, :], mask=m, other=0.0).to(tl.float32)
            s += tl.sum(dd * a, 1)
    if DO_QK:                                   # pass 2: ds and dq
        dq = tl.zeros([BHW, BD], dtype=tl.float32)
        for t0 in range(0, K2, UNROLL):
            m = ok[:, None] & (t0 + ucols < K2)[None, :]
            a = tl.load(ATT + row * K2 + (t0 + ucols)[None, :], mask=m, other=0.0).to(tl.float32)
            dd = tl.load(DATT + row * K2 + (t0 + ucols)[None, :], mask=m, other=0.0).to(tl.float32)
            if DO_AV:
                dd += tl.load(DATOUT + row * K2 + (t0 + ucols)[None, :], mask=m, other=0.0).to(tl.float32)
            ds = a * (dd - s[:, None])
            tl.store(DS + row * K2 + (t0 + ucols)[None, :], ds, mask=m)
            for dt in tl.static_range(UNROLL):
                t = t0 + dt
                mm = ok & (t < K2)
                tc = tl.where(t < K2, t, 0)
                kh = tc // KW
                kw = tc % KW
                noff = (base + (sy + kh * DH) * W + (sx + kw * DW))[:, None]
                ds_t = tl.sum(tl.where(ucols[None, :] == dt, ds, 0.0), 1)
                k = tl.load(K + noff * D + c[None, :], mask=mm[:, None] & cm[None, :], other=0.0).to(tl.float32)
                dq += ds_t[:, None] * k
        tl.store(DQ + row * D + c[None, :], dq.to(DQ.dtype.element_ty), mask=lmask)


@triton.jit
def _na_bwd_scatter(Q, DOUT, ATT, DS, DK, DV, DRPB, H, W, HW,
                    NH: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, BHW: tl.constexpr,
                    KH: tl.constexpr, KW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr,
                    K2: tl.constexpr, RHP: tl.constexpr, UNROLL: tl.constexpr,
                    DO_QK: tl.constexpr, DO_AV: tl.constexpr, HAS_RPB: tl.constexpr):
    """Key-centric part of the backward, no atomics: every key gathers the queries
    whose window contains it.  A key n is reached by p = n + o*d with o = j(p) - k
    (o in [-(K-1), K-1]^2), tap k = j(p) - o; the relative-position index of that
    pair is (K-1-o), so drpb reduces to one add per (rh, rw) per program."""
    pid = tl.program_id(0)
    tiles = tl.cdiv(HW, BHW)
    b = pid // (NH * tiles)
    h = (pid // tiles) % NH
    hw1 = (pid % tiles) * BHW + tl.arange(0, BHW)
    ok = hw1 < HW
    hw = tl.where(ok, hw1, 0)
    y = hw // W
    x = hw % W
    c = tl.arange(0, BD)
    cm = c < D
    base = (b * NH + h) * HW
    row = (base + hw)[:, None]
    RH: tl.constexpr = 2 * KH - 1
    RW: tl.constexpr = 2 * KW - 1
    dk = tl.zeros([BHW, BD], dtype=tl.float32)
    dv = tl.zeros([BHW, BD], dtype=tl.float32)
    ro = tl.arange(0, RHP)
    racc = tl.zeros([RHP], dtype=tl.float32)
    for o0 in range(0, RH * RW, UNROLL):
        for u in tl.static_range(UNROLL):
            o = o0 + u
            oj = o // RW - (KH - 1)
            ow = o % RW - (KW - 1)
            py = y + oj * DH
            px = x + ow * DW
            inb = ok & (o < RH * RW) & (py >= 0) & (py < H) & (px >= 0) & (px < W)
            pyc = tl.where(inb, py, 0)
            pxc = tl.where(inb, px, 0)
            kh = _start_steps(pyc, H, KH, DH) - oj
            kw = _start_steps(pxc, W, KW, DW) - ow
            valid = inb & (kh >= 0) & (kh < KH) & (kw >= 0) & (kw < KW)
            pflat = base + pyc * W + pxc
            t = tl.where(valid, kh * KW + kw, 0)
            msk = valid[:, None] & cm[None, :]
            if DO_QK:
                ds_t = tl.load(DS + pflat * K2 + t, mask=valid, other=0.0).to(tl.float32)
                qv = tl.load(Q + pflat[:, None] * D + c[None, :], mask=msk, other=0.0).to(tl.float32)
                dk += ds_t[:, None] * qv
                if HAS_RPB:                  # rel index (K-1-oj, K-1-ow) = flattened RH*RW-1-o
                    racc += tl.where(ro == RH * RW - 1 - o, tl.sum(ds_t, 0), 0.0)
            if DO_AV:
                a_t = tl.load(ATT + pflat * K2 + t, mask=valid, other=0.0).to(tl.float32)
                dov = tl.load(DOUT + pflat[:, None] * D + c[None, :], mask=msk, other=0.0).to(tl.float32)
                dv += a_t[:, None] * dov
    lmask = ok[:, None] & cm[None, :]
    if DO_QK:
        tl.store(DK + row * D + c[None, :], dk.to(DK.dtype.element_ty), mask=lmask)
        if HAS_RPB:
            tl.atomic_add(DRPB + h * RH * RW + ro, racc, mask=ro < RH * RW)
    if DO_AV:
        tl.store(DV + row * D + c[None, :], dv.to(DV.dtype.element_ty), mask=lmask)


def _na_grad(q, k, v, attn, datt, dout, window, dilation, has_rpb, need_q, need_k, need_v,
             need_rpb, fused_av):
    """Gradients of attn = softmax(q.k + rpb) and (if fused_av) out = attn @ v, in two
    atomics-free kernels: a query-centric gather (dq, ds, dattn) and a key-centric
    scatter (dk, dv, drpb).  Returns dq, dk, dv, drpb, dattn."""
    B, NH, H, W, D = q.shape
    kh, kw = window
    dh, dw = dilation
    HW = H * W
    do_qk = need_q or need_k or need_rpb
    datt = datt.contiguous() if datt is not None else attn
    dout = dout.contiguous() if dout is not None else q
    v = v if v is not None else q
    assert v.shape[-1] == D and v.shape[2:4] == (H, W), (
        f'value {tuple(v.shape)} must be (B, NH, H, W, {D}) for the gradient kernels')
    dq = torch.empty_like(q) if do_qk else q
    ds = torch.empty(attn.shape, dtype=torch.float32, device=q.device) if do_qk else attn
    datout = (torch.empty(attn.shape, dtype=torch.float32, device=attn.device)
              if fused_av else attn)
    dk = torch.empty_like(k) if do_qk else k
    dv = torch.empty_like(v)
    drpb = (torch.zeros((NH, 2 * kh - 1, 2 * kw - 1),
                        dtype=torch.float32, device=q.device)
            if has_rpb else torch.empty((1,), dtype=torch.float32, device=q.device))
    # the key-centric scatter is bound by its per-offset loads: 64 pixels/program
    # measured 5-16% faster than the forward's 32 (K=13, 32x32, batch 64-128)
    bhw = max(_BHW, 64)
    grid = (B * NH * triton.cdiv(HW, bhw),)
    if do_qk or fused_av:
        args = (q, k, v, attn, datt, dout, dq, datout, ds, H, W, HW)
        plan_for(_na_bwd_gather, grid, args, num_warps=_WARPS, NH=NH, D=D, BD=_bd(D),
                 BHW=bhw, KH=kh, KW=kw, DH=dh, DW=dw, K2=kh * kw, UNROLL=_UNROLL,
                 DO_QK=do_qk, DO_AV=fused_av)(args)
        args = (q, dout, attn, ds, dk, dv, drpb, H, W, HW)
        plan_for(_na_bwd_scatter, grid, args, num_warps=_WARPS, NH=NH, D=D, BD=_bd(D),
                 BHW=bhw, KH=kh, KW=kw, DH=dh, DW=dw, K2=kh * kw,
                 RHP=_next_pow2((2 * kh - 1) * (2 * kw - 1)), UNROLL=_UNROLL,
                 DO_QK=do_qk, DO_AV=fused_av, HAS_RPB=has_rpb)(args)
    return (dq if need_q else None, dk if need_k else None, dv if (fused_av and need_v) else None,
            drpb if need_rpb else None, datout.to(attn.dtype) if fused_av else None)


def _na_av_run(attn, v, out, window, dilation, v_add=None, mode=0, branch=0,
               packed_add=False):
    B, NH, H, W, D = v.shape
    if not v.is_contiguous():
        v = v.contiguous()
    if v_add is not None and not packed_add:
        if not v_add.is_contiguous():
            v_add = v_add.contiguous()
        v_add = aligned(v_add)
    if not attn.is_contiguous():
        attn = attn.contiguous()
    attn = aligned(attn)
    v = aligned(v)
    if out.data_ptr() & 15 or not out.is_contiguous():
        raise ValueError("NA output must be contiguous and 16-byte aligned")
    kh, kw = window
    dh, dw = dilation
    assert kh % 2 == 1 and kw % 2 == 1, "NA semantics implemented for odd windows"
    assert kh * dh <= H and kw * dw <= W, (
        f'window*dilation ({kh}x{dh}, {kw}x{dw}) exceeds the {H}x{W} map')
    HW = H * W
    bhw = _BHW
    v2 = v_add if v_add is not None else v
    args = (attn, v, v2, out, H, W, HW)
    grid = (B * NH * triton.cdiv(HW, bhw),)
    key = ('av', B, NH, H, W, D, kh, kw, dh, dw, out.device.index, mode, branch,
           v_add is not None, packed_add)
    plan_fast(_na_av, key, grid, args, num_warps=_WARPS, NH=NH, D=D, BD=_bd(D), BHW=bhw,
              KH=kh, KW=kw, DH=dh, DW=dw, K2=kh * kw, UNROLL=_UNROLL,
              HAS_V2=v_add is not None, OUT_MODE=mode, BR=branch,
              V2_PACKED=packed_add)(args)
    return out


class NAV(torch.autograd.Function):
    """sum_t attn[..., t] * v_shifted with its gradients (dattn, dv) in Triton."""

    @staticmethod
    def forward(ctx, attn, v, window, dilation):
        attn = attn.contiguous()
        v = v.contiguous()
        out = torch.empty(tuple(v.shape), dtype=v.dtype, device=v.device)
        _na_av_run(attn, v, out, window, dilation)
        ctx.save_for_backward(attn, v)
        ctx.meta = (window, dilation)
        return out

    @staticmethod
    def backward(ctx, dout):
        attn, v = ctx.saved_tensors
        window, dilation = ctx.meta
        need_attn, need_v = ctx.needs_input_grad[:2]
        _, _, dv, _, dattn = _na_grad(v, v, v, attn, None, dout, window, dilation, False,
                                      False, False, need_v, False, fused_av=True)
        return dattn if need_attn else None, dv, None, None


def na_av(attn, v, window, dilation, v_add=None):
    """sum_t attn[..., t] * (v+v_add)_shifted, out (B, nh, H, W, d), natten semantics.

    The output is allocated dense even when `v` is a strided view: `empty_like`
    would copy the input's strides and the kernel writes flat.  Under autograd the
    Triton backward (dattn, dv) is used; the fused `v_add` is inference only.
    """
    if torch.is_grad_enabled() and (attn.requires_grad or v.requires_grad):
        assert v_add is None, 'v_add is fused into the forward only; add it before the call'
        return NAV.apply(attn, v, window, dilation)
    out = torch.empty(tuple(v.shape), dtype=v.dtype, device=v.device)
    return _na_av_run(attn, v, out, window, dilation, v_add)


def na_av_packed_chw(attn, v, out, branch, window, dilation, v_add=None,
                     packed_add=False):
    """Write one branch of (B, 2*nh*d, H, W) = cat(branches, dim=1) + `b n h w d -> b (n d) h w`.

    With packed_add, `v_add` is the same buffer's branch-0 region (read in place).
    """
    return _na_av_run(attn, v, out, window, dilation, v_add, mode=1, branch=branch,
                      packed_add=packed_add)


