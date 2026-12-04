"""Depthwise convolution as a packed tap-list sum.

A `DilatedReparamBlock` is either one large depthwise kernel (deploy) or the
large kernel plus several dilated branches (training format).  Both are a sum of
shifted, per-channel scaled inputs:

    y[b, c, p] = sum_t w[t, c] * x[b, c, p + off_t] + bias[c]

`off_t` is an integer (dh, dw) image offset; dilated branches need no special
handling.  Packing the branches into one tap list replaces the reference's
origin conv + 6..7 branch convs + 7 BN + 7 adds with one launch.

The padded kernel (`_mbdw_padded`) trades one memcpy of the input for a
branch-free tap loop: with the input zero-padded by the largest offset, every
tap is an unmasked contiguous load at a scalar offset, which is what the small-
and medium-batch cases are bound by.  The old masked kernel is kept as a
fallback for shapes the padded path does not tile.
"""

import torch
import triton
import triton.language as tl

from .launcher import aligned, plan_fast, plan_for


@triton.jit
def _mbdw_fwd(X, WT, BIAS, OFF, Y, H, W, C, T,
              BC: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr,
              HAS_BIAS: tl.constexpr, FP16_IN: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_t = tl.program_id(1)
    nc = tl.cdiv(C, BC)
    b = pid_bc // nc
    c = (pid_bc % nc) * BC + tl.arange(0, BC)
    cm = c < C

    tw_tiles = tl.cdiv(W, TW)
    hs = (pid_t // tw_tiles) * TH + tl.arange(0, TH)
    ws = (pid_t % tw_tiles) * TW + tl.arange(0, TW)
    hm = hs < H
    wm = ws < W
    out_m = cm[:, None, None] & hm[None, :, None] & wm[None, None, :]

    hw = H * W
    xb = X + b * C * hw
    acc = tl.zeros([BC, TH, TW], dtype=tl.float32)
    for t in range(T):
        dh = tl.load(OFF + 2 * t)
        dw = tl.load(OFF + 2 * t + 1)
        ih = hs + dh
        iw = ws + dw
        im = cm[:, None, None] & (ih[None, :, None] >= 0) & (ih[None, :, None] < H) \
            & (iw[None, None, :] >= 0) & (iw[None, None, :] < W) \
            & hm[None, :, None] & wm[None, None, :]
        xv = tl.load(
            xb + c[:, None, None] * hw + ih[None, :, None] * W + iw[None, None, :],
            mask=im, other=0.0,
        )
        if FP16_IN:
            xv = xv.to(tl.float16).to(tl.float32)
        wt = tl.load(WT + t * C + c, mask=cm, other=0.0).to(tl.float32)
        if FP16_IN:
            wt = wt.to(tl.float16).to(tl.float32)
        acc += xv * wt[:, None, None]

    if HAS_BIAS:
        acc += tl.load(BIAS + c, mask=cm, other=0.0)[:, None, None]
    yb = Y + b * C * hw
    tl.store(yb + c[:, None, None] * hw + hs[None, :, None] * W + ws[None, None, :],
             acc, mask=out_m)


@triton.jit
def _mbdw_padded(XP, WT, BIAS, OFF, Y, H, W, C, TP, WPP, HWPP, PAD,
                 BC: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr,
                 UNROLL: tl.constexpr, HAS_BIAS: tl.constexpr, FP16_IN: tl.constexpr):
    """Zero-padded tap sum: every tap is one unmasked load at a scalar offset."""
    pid_bc = tl.program_id(0)
    pid_t = tl.program_id(1)
    nc = C // BC
    b = pid_bc // nc
    cb = (pid_bc % nc) * BC
    c = cb + tl.arange(0, BC)
    tw_tiles = tl.cdiv(W, TW)
    hs = (pid_t // tw_tiles) * TH + tl.arange(0, TH)
    ws = (pid_t % tw_tiles) * TW + tl.arange(0, TW)
    base = (hs + PAD)[:, None] * WPP + (ws + PAD)[None, :]
    acc = tl.zeros([BC, TH, TW], dtype=tl.float32)
    hw = H * W
    pb = XP + b * C * HWPP + c[:, None, None] * HWPP + base[None, :, :]
    for t0 in range(0, TP, UNROLL):
        for dt in tl.static_range(UNROLL):
            t = t0 + dt
            off = tl.load(OFF + t)
            xv = tl.load(pb + off)
            if FP16_IN:
                xv = xv.to(tl.float16).to(tl.float32)
            wt = tl.load(WT + t * C + c).to(tl.float32)
            if FP16_IN:
                wt = wt.to(tl.float16).to(tl.float32)
            acc += xv * wt[:, None, None]
    if HAS_BIAS:
        acc += tl.load(BIAS + c)[:, None, None]
    hm = hs < H
    wm = ws < W
    yb = Y + b * C * hw
    tl.store(yb + c[:, None, None] * hw + hs[None, :, None] * W + ws[None, None, :],
             acc, mask=hm[None, :, None] & wm[None, None, :])


def _tile(H, W, C):
    """(BC, TH, TW, UNROLL, warps) measured on H100 at batch 128."""
    if C % 32 == 0 and H * W <= 64:
        return 32, 8, 8, 4, 8
    if H <= 16 and W <= 16:
        return 8, 16, 16, 8, 8
    tw = 32 if W >= 32 else max(8, triton.next_power_of_2(W))
    return 8, 8, tw, 4, 4


_PAD = {}          # (B, C, dtype, device, HP, WPP, H, W, P) -> zeroed padded buffer
_PAD_BYTES = [0]
_PAD_CAP = 12 << 30                # cached zero-padded buffer budget
_PADR = {}         # (offset ptr, version) -> (source ref, max |offset|)
_WT = {}           # (weight ptr, version, dtype, C, TP) -> (source ref, padded weights)
_OFF = {}          # (offset ptr, version, WPP, TP) -> (source ref, flat offsets)
_PREP_CAP = 256    # a model has ~50 tap call sites


def _ver(t):
    """Version counter, or None for inference tensors (they have none)."""
    return None if torch.is_inference(t) else t._version


def _prep_store(cache, key, value):
    while len(cache) >= _PREP_CAP:
        cache.pop(next(iter(cache)))
    cache[key] = value


def _pad_buffer(x, P, th, tw):
    B, C, H, W = x.shape
    HP, WPP = H + 2 * P + th, W + 2 * P + tw
    key = (B, C, x.dtype, x.device, HP, WPP, H, W, P)
    buf = _PAD.get(key)
    if buf is None:
        with torch.inference_mode(False):   # the buffer is updated outside it
            buf = torch.zeros((B, C, HP, WPP), dtype=x.dtype, device=x.device)
        _PAD[key] = buf
        _PAD_BYTES[0] += buf.numel() * buf.element_size()
        while _PAD_BYTES[0] > _PAD_CAP and len(_PAD) > 1:
            old_key = next(iter(_PAD))
            old = _PAD.pop(old_key)
            _PAD_BYTES[0] -= old.numel() * old.element_size()
    buf[:, :, P:P + H, P:P + W] = x
    return buf, HP, WPP


def _pad_radius(offsets):
    """Largest |offset|; needs one device sync, so only the first call pays it."""
    key = (offsets.data_ptr(), _ver(offsets))
    hit = _PADR.get(key)
    if hit is None:
        _prep_store(_PADR, key, (offsets, int(offsets.abs().max().item())))
        hit = _PADR[key]
    return hit[1]


def _flat_offsets(offsets, WPP, TP):
    key = (offsets.data_ptr(), _ver(offsets), int(WPP), int(TP))
    hit = _OFF.get(key)
    if hit is None:
        off = (offsets[:, 0] * WPP + offsets[:, 1]).to(torch.int32).contiguous()
        if off.shape[0] < TP:
            off = torch.cat([off, off.new_zeros(TP - off.shape[0])], 0)
        # keep the source alive: its address is the cache key
        _prep_store(_OFF, key, (offsets, off))
        hit = _OFF[key]
    return hit[1]


def _tap_weights(weights, TP, C):
    key = (weights.data_ptr(), _ver(weights), weights.dtype, C, TP)
    hit = _WT.get(key)
    if hit is None:
        if weights.shape[0] < TP:
            w = torch.cat([weights, weights.new_zeros(TP - weights.shape[0], C)], 0)
        else:
            w = weights
        # keep the source alive: its address is the cache key
        _prep_store(_WT, key, (weights, w))
        hit = _WT[key]
    return hit[1]


def multibranch_dw(x, weights, offsets, bias=None, fp16_in=False, out_dtype=None):
    """weights: (T, C) fp32/fp16, offsets: (T, 2) int32, bias: (C,) or None."""
    assert not torch.is_grad_enabled(), 'multibranch_dw is inference-only'
    assert x.is_contiguous()
    assert weights.is_contiguous() and offsets.is_contiguous()
    B, C, H, W = x.shape
    T = weights.shape[0]
    assert weights.shape == (T, C)
    assert offsets.shape == (T, 2)
    x = aligned(x)
    bias_t = bias if bias is not None else x
    y = torch.empty((B, C, H, W), dtype=out_dtype or x.dtype, device=x.device)
    if C % 8 == 0:
        bc, th, tw, unroll, nw = _tile(H, W, C)
        assert C % bc == 0
        TP = ((T + unroll - 1) // unroll) * unroll
        P = _pad_radius(offsets)
        xp, HP, WPP = _pad_buffer(x, P, th, tw)
        wt = _tap_weights(weights, TP, C)
        off = _flat_offsets(offsets, WPP, TP)
        grid = (B * (C // bc), triton.cdiv(H, th) * triton.cdiv(W, tw))
        args = (xp, wt, bias_t, off, y, H, W, C, TP, WPP, HP * WPP, P)
        key = ('mbdw', B, C, H, W, TP, WPP, P, bc, th, tw, unroll,
               bias is not None, fp16_in, x.device.index)
        plan_fast(_mbdw_padded, key, grid, args, num_warps=nw,
                  BC=bc, TH=th, TW=tw, UNROLL=unroll, HAS_BIAS=bias is not None,
                  FP16_IN=fp16_in)(args)
        return y
    bc = 16 if C >= 16 else triton.next_power_of_2(C)
    th, tw = (8, 32) if H * W > 256 else (triton.next_power_of_2(H), triton.next_power_of_2(W))
    nw = 4
    grid = (B * triton.cdiv(C, bc), triton.cdiv(H, th) * triton.cdiv(W, tw))
    args = (x, weights, bias_t, offsets, y, H, W, C, T)
    plan_for(_mbdw_fwd, grid, args, num_warps=nw,
             BC=bc, TH=th, TW=tw, HAS_BIAS=bias is not None, FP16_IN=fp16_in)(args)
    return y
