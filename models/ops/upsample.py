"""Bilinear resize (align_corners=False) in Triton for NCHW tensors."""
import torch
import triton
import triton.language as tl

from .launcher import aligned, plan_fast

_TH = 8
_TW = 32


@triton.jit
def _bilinear(X, Y, H0, W0, H, W, C, TH: tl.constexpr, TW: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_t = tl.program_id(1)
    b = pid_bc // C
    c = pid_bc % C
    tw_tiles = tl.cdiv(W, TW)
    hs = (pid_t // tw_tiles) * TH + tl.arange(0, TH)
    ws = (pid_t % tw_tiles) * TW + tl.arange(0, TW)
    hm = hs < H
    wm = ws < W
    # `x * 1.0` instead of `x.to(tl.float32)`: a dimension equal to 1 arrives as a
    # tl.constexpr (Triton specialises int arguments equal to 1), which has no `.to`
    sh = (H0 * 1.0) / (H * 1.0)
    sw = (W0 * 1.0) / (W * 1.0)
    ih = (hs.to(tl.float32) + 0.5) * sh - 0.5
    iw = (ws.to(tl.float32) + 0.5) * sw - 0.5
    ih = tl.maximum(ih, 0.0)
    iw = tl.maximum(iw, 0.0)
    ih0 = tl.math.floor(ih).to(tl.int32)
    iw0 = tl.math.floor(iw).to(tl.int32)
    ih1 = tl.minimum(ih0 + 1, H0 - 1)
    iw1 = tl.minimum(iw0 + 1, W0 - 1)
    wh = ih - ih0.to(tl.float32)
    ww = iw - iw0.to(tl.float32)
    base = (b * C + c) * H0 * W0
    m00 = hm[:, None] & wm[None, :]
    v00 = tl.load(X + base + ih0[:, None] * W0 + iw0[None, :], mask=m00, other=0.0)
    v01 = tl.load(X + base + ih0[:, None] * W0 + iw1[None, :], mask=m00, other=0.0)
    v10 = tl.load(X + base + ih1[:, None] * W0 + iw0[None, :], mask=m00, other=0.0)
    v11 = tl.load(X + base + ih1[:, None] * W0 + iw1[None, :], mask=m00, other=0.0)
    v00 = v00.to(tl.float32)
    v01 = v01.to(tl.float32)
    v10 = v10.to(tl.float32)
    v11 = v11.to(tl.float32)
    top = v00 * (1.0 - ww[None, :]) + v01 * ww[None, :]
    bot = v10 * (1.0 - ww[None, :]) + v11 * ww[None, :]
    y = top * (1.0 - wh[:, None]) + bot * wh[:, None]
    dst = (b * C + c) * H * W + hs[:, None] * W + ws[None, :]
    tl.store(Y + dst, y, mask=m00)


def bilinear(x, out_h, out_w):
    assert not torch.is_grad_enabled(), "fused bilinear is inference-only"
    assert x.is_contiguous()
    B, C, H0, W0 = x.shape
    x = aligned(x)
    y = torch.empty((B, C, out_h, out_w), dtype=x.dtype, device=x.device)
    grid = (B * C, triton.cdiv(out_h, _TH) * triton.cdiv(out_w, _TW))
    args = (x, y, H0, W0, out_h, out_w, C)
    key = ('bil', B, C, H0, W0, out_h, out_w, x.device.index)
    plan_fast(_bilinear, key, grid, args, num_warps=4, TH=_TH, TW=_TW)(args)
    return y
