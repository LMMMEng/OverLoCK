"""Fused depthwise convolution (NCHW) with residual / activation, fwd + bwd.

    MODE 0:  y = x + conv(x) + bias              (CPE:   x + cpe(x))
    MODE 1:  y = a + conv(a) + bias,  a = act(x) (FFN:   a = GELU(fc1(x)); a + dwconv(a))
    MODE 2:  y = act(conv(x) + bias [+ affine])  (dynamic block's fusion DW: SiLU)

conv: KxK depthwise, stride 1, padding K//2, dilation 1, fp32 accumulation.
`fp16_in=True` rounds inputs and weights to fp16 before the product, which is
what cuDNN computes under AMP autocast.

The conv input may be the channel slice [chan_off, chan_off + C) of a bigger
(B, Cx, H, W) tensor whose batch stride is `stride_b` (e.g. the value split of the
fused value tensor); the output is always dense (B, C, H, W).
"""
import torch
import triton
import triton.language as tl

from .launcher import aligned, launch, plan_fast


# tile shapes (TH, TW) and num_warps (measured winners)
_TILE_TH, _TILE_TW = 8, 32
_TILE_WARPS = 4


def _fwd_tile(H, W):
    if H * W < 256:
        return _next_pow2(H), _next_pow2(W), 4
    return _TILE_TH, _TILE_TW, _TILE_WARPS


_CONST = {}
_BUF = {}


def _buf(name, shape, dtype, device):
    key = (name, tuple(shape), dtype, str(device))
    b = _BUF.get(key)
    if b is None:
        b = torch.empty(shape, dtype=dtype, device=device)
        _BUF[key] = b
    return b


def _plan(key, jit_fn, grid, args, num_warps, **constexprs):
    # `key` pins the shapes/flags/device; plan_fast adds the per-call argument
    # signature (dtypes, 16-byte alignment, int specialisation) so a plan is
    # never reused across a dtype change.
    return plan_fast(jit_fn, key, grid, args, num_warps=num_warps, **constexprs)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _const_vec(value, C, device):
    key = (value, C, str(device))
    v = _CONST.get(key)
    if v is None:
        v = torch.full((C,), value, dtype=torch.float32, device=device)
        _CONST[key] = v
    return v


@triton.jit
def _act(x, ACT: tl.constexpr):
    if ACT == 1:      # SiLU
        return x / (1.0 + tl.exp(-x))
    if ACT == 2:      # GELU (exact, erf)
        return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
    return x


@triton.jit
def _act_grad(x, ACT: tl.constexpr):
    if ACT == 1:
        s = 1.0 / (1.0 + tl.exp(-x))
        return s * (1.0 + x * (1.0 - s))
    if ACT == 2:
        return (0.5 * (1.0 + tl.math.erf(x * 0.7071067811865476))
                + x * tl.exp(-0.5 * x * x) * 0.3989422804014327)
    return 0.0 * x + 1.0   # tensor-typed constant (triton infers the return type)


@triton.jit
def _dw_fwd(X, Wt, Bs, ASC, ASH, Y, A,
            H: tl.constexpr, W: tl.constexpr, SB: tl.constexpr, COFF: tl.constexpr,
            C: tl.constexpr, K: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr,
            MODE: tl.constexpr, PREACT: tl.constexpr, POSTACT: tl.constexpr,
            HAS_AFF: tl.constexpr, FP16_IN: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_t = tl.program_id(1)
    tw_tiles = tl.cdiv(W, TW)
    hs = (pid_t // tw_tiles) * TH + tl.arange(0, TH)
    ws = (pid_t % tw_tiles) * TW + tl.arange(0, TW)
    c = pid_bc % C
    ibase = (pid_bc // C) * SB + (c + COFF) * H * W
    obase = pid_bc * H * W
    inm = (hs[:, None] < H) & (ws[None, :] < W)
    acc = tl.zeros([TH, TW], dtype=tl.float32)
    wp = Wt + c * K * K
    for kh in tl.static_range(K):
        for kw in tl.static_range(K):
            hn = hs + (kh - K // 2)
            wn = ws + (kw - K // 2)
            msk = (hn[:, None] >= 0) & (hn[:, None] < H) & (wn[None, :] >= 0) & (wn[None, :] < W)
            xv = tl.load(X + ibase + hn[:, None] * W + wn[None, :], mask=msk, other=0.0)
            if MODE == 1:
                xv = _act(xv.to(tl.float32), PREACT).to(X.dtype.element_ty)
            wv = tl.load(wp + kh * K + kw)
            if FP16_IN:
                acc += xv.to(tl.float16).to(tl.float32) * wv.to(tl.float16).to(tl.float32)
            else:
                acc += xv.to(tl.float32) * wv.to(tl.float32)
    acc += tl.load(Bs + c).to(tl.float32)
    if MODE == 2:
        if HAS_AFF:
            acc = acc * tl.load(ASC + c) + tl.load(ASH + c)
        tl.store(A + obase + hs[:, None] * W + ws[None, :], acc, mask=inm)  # kept for backward
        y = _act(acc, POSTACT)
    else:
        xr = tl.load(X + ibase + hs[:, None] * W + ws[None, :], mask=inm, other=0.0).to(tl.float32)
        if MODE == 1:
            xr = _act(xr, PREACT)
        y = xr + acc
    tl.store(Y + obase + hs[:, None] * W + ws[None, :], y.to(Y.dtype.element_ty), mask=inm)


@triton.jit
def _dw_bwd_dx(DY, X, A, Wt, ASC, DX, DE, XE,
               H: tl.constexpr, W: tl.constexpr, SB: tl.constexpr, COFF: tl.constexpr,
               DXSB: tl.constexpr, DXCOFF: tl.constexpr,
               C: tl.constexpr, K: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr,
               MODE: tl.constexpr, PREACT: tl.constexpr, POSTACT: tl.constexpr,
               WRITE_DE: tl.constexpr, WRITE_XE: tl.constexpr, FP16_IN: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_t = tl.program_id(1)
    tw_tiles = tl.cdiv(W, TW)
    hs = (pid_t // tw_tiles) * TH + tl.arange(0, TH)
    ws = (pid_t % tw_tiles) * TW + tl.arange(0, TW)
    c = pid_bc % C
    ibase = (pid_bc // C) * SB + (c + COFF) * H * W
    obase = pid_bc * H * W
    # the gradient buffer has its own layout (dense for a sliced conv input)
    dbase = (pid_bc // C) * DXSB + (c + DXCOFF) * H * W
    inm = (hs[:, None] < H) & (ws[None, :] < W)
    dyc = tl.load(DY + obase + hs[:, None] * W + ws[None, :], mask=inm, other=0.0).to(tl.float32)
    af = tl.load(ASC + c)
    # materialise the exact operand of the weight gradient (cuDNN computes dw from
    # these buffers in a separate call); each element is written by its owner tile
    if WRITE_DE or WRITE_XE:
        off = obase + hs[:, None] * W + ws[None, :]
        ioff = ibase + hs[:, None] * W + ws[None, :]
        if WRITE_DE:
            de = dyc
            if MODE == 2:
                de = de * _act_grad(tl.load(A + off, mask=inm, other=0.0), POSTACT) * af
            tl.store(DE + off, de.to(DE.dtype.element_ty), mask=inm)
        if WRITE_XE:
            xe = tl.load(X + ioff, mask=inm, other=0.0).to(tl.float32)
            if MODE == 1:
                xe = _act(xe, PREACT)
            tl.store(XE + off, xe.to(XE.dtype.element_ty), mask=inm)
    acc = tl.zeros([TH, TW], dtype=tl.float32)
    wp = Wt + c * K * K
    for kh in tl.static_range(K):
        for kw in tl.static_range(K):
            # transposed convolution = correlation with the 180-degree flipped kernel
            hn = hs - (kh - K // 2)
            wn = ws - (kw - K // 2)
            msk = (hn[:, None] >= 0) & (hn[:, None] < H) & (wn[None, :] >= 0) & (wn[None, :] < W)
            dv = tl.load(DY + obase + hn[:, None] * W + wn[None, :], mask=msk, other=0.0).to(tl.float32)
            if MODE == 2:
                an = tl.load(A + obase + hn[:, None] * W + wn[None, :], mask=msk, other=0.0)
                dv *= _act_grad(an, POSTACT) * af
            wv = tl.load(wp + kh * K + kw).to(tl.float32)
            if FP16_IN:
                wv = wv.to(tl.float16).to(tl.float32)
            acc += dv * wv
    if MODE == 2:
        dx = acc
    elif MODE == 1:
        xr = tl.load(X + ibase + hs[:, None] * W + ws[None, :], mask=inm, other=0.0).to(tl.float32)
        dx = (dyc + acc) * _act_grad(xr, PREACT)
    else:
        dx = dyc + acc
    tl.store(DX + dbase + hs[:, None] * W + ws[None, :], dx.to(DX.dtype.element_ty), mask=inm)


class FusedDWConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, residual_mode, pre_act, post_affine, post_act,
                fp16_in, stride_b, chan_off, out_dtype):
        B, Cx, H, W = x.shape
        C, K = weight.shape[0], weight.shape[-1]
        wt = weight.reshape(C, K * K)
        bs = bias.float() if bias is not None else _const_vec(0.0, C, x.device)
        # grad mode is always off inside Function.forward, so the guard has to look
        # at the constants themselves
        if post_affine is not None:
            assert not (post_affine[0].requires_grad or post_affine[1].requires_grad), (
                "FusedDWConv does not implement post_affine gradients; "
                "detach the affine constants (inference-only feature)")
            asc, ash = post_affine[0].float(), post_affine[1].float()
        else:
            asc, ash = _const_vec(1.0, C, x.device), _const_vec(0.0, C, x.device)
        y = torch.empty((B, C, H, W), dtype=out_dtype or x.dtype, device=x.device)
        a = (torch.empty((B, C, H, W), dtype=torch.float32, device=x.device)
             if residual_mode == 2 else y)
        th, tw, nw = _fwd_tile(H, W)
        grid = (B * C, triton.cdiv(H, th) * triton.cdiv(W, tw))
        args = (x, wt, bs, asc, ash, y, a)
        _plan(('dw', torch.cuda.current_device(), B, C, H, W, K, x.dtype, stride_b, chan_off, residual_mode, pre_act,
               post_act, post_affine is not None, fp16_in), _dw_fwd, grid, args, nw,
              H=H, W=W, SB=stride_b, COFF=chan_off, C=C, K=K, TH=th, TW=tw,
              MODE=residual_mode, PREACT=pre_act, POSTACT=post_act,
              HAS_AFF=post_affine is not None, FP16_IN=fp16_in)(args)
        ctx.save_for_backward(x, wt, a if residual_mode == 2 else y, asc, bias)
        ctx.meta = (B, C, H, W, K, residual_mode, pre_act, post_act, fp16_in, stride_b,
                    chan_off, (th, tw, nw))
        return y

    @staticmethod
    def backward(ctx, dy):
        x, wt, a, asc, bias = ctx.saved_tensors
        B, C, H, W, K, mode, pre_act, post_act, fp16_in, stride_b, chan_off, (th, tw, nw) = ctx.meta
        dy = dy.contiguous()
        dense_in = chan_off == 0 and stride_b == C * H * W and x.shape[1] == C
        dx = torch.empty_like(x) if dense_in else torch.zeros_like(x)
        # dw comes from cuDNN: it is exactly what the reference conv produces and
        # 2-7x cheaper than a tap reduction.  The operands cuDNN needs
        # (dy * act'(a) * affine, and act(x) for MODE 1) are written by the dx kernel,
        # so the backward still costs two launches.
        dt = torch.float16 if fp16_in else x.dtype
        write_de = mode == 2 or dt != dy.dtype
        # a sliced conv input cannot be handed to cuDNN as-is (wrong channel count)
        write_xe = mode == 1 or dt != x.dtype or x.shape[1] != C
        de = torch.empty((B, C, H, W), dtype=dt, device=x.device) if write_de else dy
        xe = torch.empty((B, C, H, W), dtype=dt, device=x.device) if write_xe else x
        grid = (B * C, triton.cdiv(H, th) * triton.cdiv(W, tw))
        launch(_dw_bwd_dx, grid, (dy, x, a, wt, asc, dx, de, xe), num_warps=nw,
               H=H, W=W, SB=stride_b, COFF=chan_off,
               DXSB=dx.stride(0), DXCOFF=chan_off,
               C=C, K=K, TH=th, TW=tw,
               MODE=mode, PREACT=pre_act, POSTACT=post_act,
               WRITE_DE=write_de, WRITE_XE=write_xe, FP16_IN=fp16_in)
        w4 = wt.reshape(C, 1, K, K)
        if w4.dtype != de.dtype:
            w4 = w4.to(de.dtype)
        # bias=None + output_mask=(False, True, False) on purpose: passing a bias
        # tensor makes PyTorch run a per-channel loop (384 x .item()) that costs
        # ~9 ms per call for these shapes; the bias gradient is a plain fp32 sum.
        _, dw, _ = torch.ops.aten.convolution_backward(
            de, xe, w4, None, (1, 1), (K // 2, K // 2), (1, 1), False, [0, 0], C,
            (False, True, False))
        if bias is None:
            dbias = None
        else:
            dbias = (de if de.dtype == torch.float32 else de.float()).sum(dim=(0, 2, 3)).to(bias.dtype)
        return (dx, dw.reshape(C, 1, K, K).to(wt.dtype), dbias, None, None, None, None,
                None, None, None, None)


def _dw_forward_nograd(x, weight, bias, residual_mode, pre_act, post_affine, post_act,
                       fp16_in, stride_b, chan_off, out_dtype=None):
    B, Cx, H, W = x.shape
    C, K = weight.shape[0], weight.shape[-1]
    wt = weight.reshape(C, K * K)
    bs = bias if bias is not None else _const_vec(0.0, C, x.device)
    if post_affine is not None:
        asc, ash = post_affine[0], post_affine[1]
    else:
        asc, ash = _const_vec(1.0, C, x.device), _const_vec(0.0, C, x.device)
    y = torch.empty((B, C, H, W), dtype=out_dtype or x.dtype, device=x.device)
    a = _buf('a', (B, C, H, W), torch.float32, x.device) if residual_mode == 2 else y
    th, tw, nw = _fwd_tile(H, W)
    grid = (B * C, triton.cdiv(H, th) * triton.cdiv(W, tw))
    args = (x, wt, bs, asc, ash, y, a)
    _plan(('dw', torch.cuda.current_device(), B, C, H, W, K, x.dtype, stride_b, chan_off, residual_mode, pre_act,
           post_act, post_affine is not None, fp16_in), _dw_fwd, grid, args, nw,
          H=H, W=W, SB=stride_b, COFF=chan_off, C=C, K=K, TH=th, TW=tw,
          MODE=residual_mode, PREACT=pre_act, POSTACT=post_act,
          HAS_AFF=post_affine is not None, FP16_IN=fp16_in)(args)
    return y


def fused_dwconv(x, weight, bias=None, residual_mode=0, pre_act=0, post_affine=None,
                 post_act=0, fp16_in=False, stride_b=None, chan_off=0, out_dtype=None):
    """Depthwise KxK conv (padding K//2, dilation 1) with fused residual / activation.

    residual_mode: 0 -> x + conv(x); 1 -> act(x) + conv(act(x)); 2 -> act(conv(x)).
    pre_act / post_act: 0 none, 1 SiLU, 2 GELU.  post_affine: (scale[C], shift[C]).
    """
    if stride_b is None:
        assert x.shape[1] == weight.shape[0], (
            f'fused_dwconv got {x.shape[1]} input channels for a '
            f'{weight.shape[0]}-channel depthwise weight')
        stride_b = x.shape[1] * x.shape[2] * x.shape[3]
        if not x.is_contiguous():
            x = x.contiguous()
    else:                       # a channel slice: the addressing below assumes dense NCHW
        assert x.is_contiguous() and stride_b == x.stride(0), "slice input must be dense NCHW"
        assert x.shape[1] >= chan_off + weight.shape[0]
    x = aligned(x)               # a channel slice can be contiguous but misaligned
    if not torch.is_grad_enabled():          # inference: skip the autograd machinery
        return _dw_forward_nograd(x, weight, bias, residual_mode, pre_act, post_affine,
                                  post_act, fp16_in, stride_b, chan_off, out_dtype)
    return FusedDWConv.apply(x, weight, bias, residual_mode, pre_act, post_affine,
                             post_act, fp16_in, stride_b, chan_off, out_dtype)
