"""OverLoCK (CVPR'25) with the Triton-accelerated inference path and a trainable
autograd path.

The module tree, constructor arguments and state_dict keys are the reference
ones (`overlock.py`).  Each block dispatches on `self.training or
torch.is_grad_enabled()`: the training path is the reference composition with the
ops that have a tested Triton backward (LayerNorm, GRN, neighbourhood attention)
swapped in; the eval path runs the fused inference composition below, with the
multi-branch depthwise blocks and the BatchNorm layers folded into caches built by
`prepare()` (the module tree itself is never mutated).
"""
import os
from operator import attrgetter as _attrgetter

import torch
import timm
import torch.distributed
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from einops import rearrange
from timm.models.layers import DropPath, to_2tuple
from timm.models.registry import register_model

from .ops.dwconv import fused_dwconv
from .ops.elementwise import residual as triton_residual
from .ops.elementwise import mul_scale_gate, scale_add as triton_scale_add
from .ops.gemm1x1 import fused_conv1x1
from .ops.grn import grn as triton_grn
from .ops.grn import grn_train
from .ops.layernorm import fused_layernorm
from .ops.multibranch_dw import multibranch_dw
from .ops.na_av import na_av, na_av_packed_chw
from .ops.softmax import softmax_bias
from .ops.se import se_gate
from .ops.upsample import bilinear

_get_version = _attrgetter("_version")

_IGEMM = False
try:
    import depthwise_conv2d_implicit_gemm  # noqa: F401
    _IGEMM = True
except Exception:
    pass

# per (format, precision): [deploy fp32, deploy AMP, base fp32, base AMP]
_TAP_NOW = [False, False, False, False]


def tap_for(shape, multi=False, amp=False):
    """Triton tap for large maps and small batches, iGEMM for the rest.

    Measured on g17 with alternating tap / merged windows on the same weights
    and input (overlock_s/b, both checkpoint formats, fp32 and fp16 autocast,
    224-512, batch 1-128).  Two effects set the crossover: iGEMM has a fixed
    per-call cost that the tap avoids (so the tap wins at small batch), and
    iGEMM's fp16 kernel is much faster than its fp32 one (so under autocast
    iGEMM wins earlier).  A base-format tap list also carries the 6-7 dilated
    branches (471 taps for the 17x17 stem vs 289 dense), which shifts its
    crossover further down.  Without iGEMM every shape uses the tap kernel (the
    merged kernel would be one cuDNN conv, which the tap beats at these sizes).
    """
    if not _IGEMM:
        return True
    batch, _, height, width = shape
    size = max(height, width)
    if multi:
        # base format: tap to batch 24 at 224, 4 at 256/320 (fp32) or 8 (AMP);
        # at 384+ it holds to 16 in fp32 and to 9-12 under autocast
        if not amp:
            if size <= 224:
                return batch <= 22
            if size <= 320:
                return batch <= 4
            if size <= 384:
                return batch <= 16
            return batch <= (20 if size <= 448 else 18)
        if size <= 224:
            return batch <= 22
        if size <= 256:
            return batch <= 8
        if size <= 320:
            return batch <= 7
        if size <= 384:
            return batch <= 11
        if size <= 448:
            return batch <= 12
        return batch <= 9
    # deploy: one dense tap list, taps further than the base format
    if size >= 448:
        return True
    if batch == 1 and size < 384:   # the padded-buffer copy makes bs1 a wash
        return False
    if amp:
        cap = 29 if size <= 224 else (16 if size <= 256 else
              (14 if size <= 320 else 16))
    else:
        cap = 28 if size <= 224 else (16 if size <= 256 else
              (22 if size <= 320 else 26))
    return batch <= cap


def use_tap(multi=False):
    return _TAP_NOW[(2 if multi else 0) + (1 if _fp16(None) else 0)]


def _fp16(x):
    return (torch.is_autocast_enabled()
            and torch.get_autocast_gpu_dtype() == torch.float16)


def _amp_out():
    return torch.float16 if _fp16(None) else None


def _conv1x1(x, weight, bias=None, add=None, act=0, scale=None):
    # fp16 autocast: the Triton GEMM (fp16 x fp16 -> fp32 accumulation, like
    # cuDNN) also folds the epilogue into the same launch; measured faster than
    # cuDNN from batch 1 to 128.  fp32 keeps cuDNN, which matches the reference
    # numerics (the Triton fp32 GEMM runs on TF32 and drifts by ~0.01 pp top-1).
    if not _fp16(x):
        y = F.conv2d(x * scale if scale is not None else x, weight, bias)
        if act == 1:
            y = F.silu(y)
        elif act == 2:
            y = F.gelu(y)
        elif act == 3:
            y = torch.sigmoid(y)
        return y if add is None else y + add
    return fused_conv1x1(x, weight, bias, add=add, act=act, scale=scale)


def _se_gate(x, cache):
    return se_gate(x, cache["w1"], cache["b1"], cache["w2"], cache["b2"])


def _grn(x, cache):
    return triton_grn(x, cache["gamma"], cache["beta"])


def _residual(out, identity, ls, res_scale):
    weight = ls[0] if ls is not None else None
    bias = ls[1] if ls is not None else None
    return triton_residual(out, identity, weight, bias, res_scale)


def _scale_add(h_x, h_r, x_scale, h_scale):
    return triton_scale_add(h_x, h_r, x_scale[0], x_scale[1],
                            h_scale[0], h_scale[1])


def tensor_version(t):
    """Version counter of a tensor; inference tensors do not track one."""
    return -1 if t.is_inference() else t._version


def _bn_affine(bn):
    scale = bn.weight.detach().float() / torch.sqrt(
        bn.running_var.detach().float() + bn.eps
    )
    shift = bn.bias.detach().float() - bn.running_mean.detach().float() * scale
    return scale, shift


def fold_conv_bn(conv, bn):
    """conv -> BN: W' = s W, b' = s b_conv + t."""
    weight = conv.weight.detach().float()
    if conv.bias is None:
        bias = torch.zeros(weight.shape[0], dtype=torch.float32, device=weight.device)
    else:
        bias = conv.bias.detach().float()
    scale, shift = _bn_affine(bn)
    weight = weight * scale.reshape(-1, 1, 1, 1)
    bias = bias * scale + shift
    return weight.contiguous(), bias.contiguous()


def fold_bn_conv1x1(bn, conv):
    """BN -> 1x1 conv: W' = W s, b' = b_conv + W t."""
    weight = conv.weight.detach().float()
    out_ch, in_ch = weight.shape[0], weight.shape[1]
    if conv.bias is None:
        bias = torch.zeros(out_ch, dtype=torch.float32, device=weight.device)
    else:
        bias = conv.bias.detach().float()
    scale, shift = _bn_affine(bn)
    weight = weight * scale.reshape(1, -1, 1, 1)
    bias = bias + (conv.weight.detach().float().reshape(out_ch, in_ch) @ shift)
    return weight.contiguous(), bias.contiguous()


def _tap_offsets(k, dilation):
    assert k % 2 == 1, "dilated reparameterization requires odd kernels"
    center = k // 2
    dh = []
    dw = []
    for kh in range(k):
        for kw in range(k):
            dh.append((kh - center) * dilation)
            dw.append((kw - center) * dilation)
    return dh, dw


def pack_dilated(module, post_bn=None):
    """Pack a DilatedReparamBlock (deploy or training format) into one tap list.

    Returns weights (T, C), offsets (T, 2) int32, bias (C,), all on the module's
    device in fp32.  `post_bn` is the BatchNorm2d that the parent applies right
    after the block.
    """
    origin = module.lk_origin
    channels = origin.weight.shape[0]
    device = origin.weight.device
    weights = []
    dh_all = []
    dw_all = []
    bias = torch.zeros(channels, dtype=torch.float32, device=device)

    if hasattr(module, "origin_bn"):
        w, b = fold_conv_bn(origin, module.origin_bn)
        k = origin.kernel_size[0]
        dh, dw = _tap_offsets(k, 1)
        weights.append(w.reshape(channels, -1))
        dh_all += dh
        dw_all += dw
        bias += b
        for k, r in zip(module.kernel_sizes, module.dilates):
            conv = getattr(module, f"dil_conv_k{k}_{r}")
            bn = getattr(module, f"dil_bn_k{k}_{r}")
            w, b = fold_conv_bn(conv, bn)
            dh, dw = _tap_offsets(k, r)
            weights.append(w.reshape(channels, -1))
            dh_all += dh
            dw_all += dw
            bias += b
    else:
        w = origin.weight.detach().float()
        k = origin.kernel_size[0]
        if origin.bias is not None:
            bias += origin.bias.detach().float()
        dh, dw = _tap_offsets(k, 1)
        weights.append(w.reshape(channels, -1))
        dh_all += dh
        dw_all += dw

    weight = torch.cat(weights, dim=1)
    if post_bn is not None:
        scale, shift = _bn_affine(post_bn)
        weight = weight * scale.reshape(-1, 1)
        bias = bias * scale + shift

    offsets = torch.tensor(
        list(zip(dh_all, dw_all)), dtype=torch.int32, device=device
    )
    return weight.t().contiguous(), offsets, bias.contiguous()


def _merged_large_kernel(weights, offsets, bias):
    """Dense (C, 1, K, K) depthwise kernel from a folded tap list.

    The tap list is the sparse form of the merged large kernel (each dilated
    branch's taps sit on its own sublattice), so the dense kernel is the same
    convolution the reference's `reparam()` builds.
    """
    C = weights.shape[1]
    off = offsets.detach().cpu()
    kh = int(off[:, 0].abs().max())
    kw = int(off[:, 1].abs().max())
    K = 2 * max(kh, kw) + 1
    w = torch.zeros(C, 1, K, K, dtype=weights.dtype, device=weights.device)
    for t in range(off.shape[0]):
        w[:, 0, K // 2 + int(off[t, 0]), K // 2 + int(off[t, 1])] += weights[t]
    return w.contiguous(), bias


def _large_conv(weights, offsets, bias):
    """One depthwise conv with the merged large kernel: iGEMM when installed
    (the module the reference's `reparam()` builds), else a single cuDNN conv."""
    w, b = _merged_large_kernel(weights, offsets, bias)
    C, K = w.shape[0], w.shape[2]
    if _IGEMM and K > 5 and K == w.shape[3]:
        from depthwise_conv2d_implicit_gemm import DepthWiseConv2dImplicitGEMM
        conv = DepthWiseConv2dImplicitGEMM(C, (K, K), bias=True)
    else:                                  # dependency-free: one cuDNN depthwise conv
        conv = nn.Conv2d(C, C, K, padding=K // 2, groups=C, bias=True)
    conv.weight.data = w.clone()
    conv.bias.data = b.clone()
    return conv.eval()


def rpb_full(block, height, width):
    """Cached (heads, H, W, K^2) RPB tensors for both windows of a block."""
    version = (tensor_version(block.rpb1), tensor_version(block.rpb2),
               block.rpb1.data_ptr(), block.rpb2.data_ptr())
    cache = getattr(block, "_rpb_cache", None)
    if cache is None or getattr(block, "_rpb_version", None) != version:
        cache = {}
        block._rpb_cache = cache
        block._rpb_version = version
    key = (height, width)
    if key in cache:
        return cache[key]

    device = block.rpb1.device
    result = []
    for rpb, size in ((block.rpb1, block.smk_size), (block.rpb2, block.kernel_size)):
        idx = block.generate_idx(size)
        zeros = torch.zeros(
            1, block.num_heads, height, width, size * size,
            dtype=torch.float32, device=device,
        )
        full = block.apply_rpb(zeros, rpb, height, width, size, *idx)
        result.append(full[0].contiguous())
    cache[key] = tuple(result)
    return cache[key]


def _rpb_bias_idx(block, size, height, width):
    """apply_rpb's gather index, computed once per (size, H, W)."""
    key = (size, height, width)
    cache = block.__dict__.setdefault("_rpb_idx_cache", {})
    idx = cache.get(key)
    if idx is None:
        idx_h, idx_w, idx_k = block.generate_idx(size)
        num_repeat_h = torch.ones(size, dtype=torch.long)
        num_repeat_w = torch.ones(size, dtype=torch.long)
        num_repeat_h[size // 2] = height - (size - 1)
        num_repeat_w[size // 2] = width - (size - 1)
        bias_hw = (idx_h.repeat_interleave(num_repeat_h).unsqueeze(-1)
                   * (2 * size - 1)) + idx_w.repeat_interleave(num_repeat_w)
        bias_idx = bias_hw.unsqueeze(-1) + idx_k
        # the reference flips the pixel order (attn was rearranged h,w -> w,h
        # in apply_rpb's caller); keep it identical
        idx = cache[key] = torch.flip(bias_idx.reshape(-1, size * size), [0])
    return idx


def rpb_gather(block, rpb, height, width, size):
    """apply_rpb's additive bias via one cached-index gather (differentiable)."""
    idx = _rpb_bias_idx(block, size, height, width).to(rpb.device)
    flat = rpb.flatten(1, 2)[:, idx.reshape(-1)]
    return flat.reshape(1, block.num_heads, height, width, size * size)


def _ls(module):
    if isinstance(module, nn.Identity):
        return None
    return module.weight.detach().float(), module.bias.detach().float()


def _se_params(se_module):
    seq = se_module.proj
    return {
        "w1": seq[1].weight.detach().float().contiguous(),
        "b1": seq[1].bias.detach().float().contiguous(),
        "w2": seq[3].weight.detach().float().contiguous(),
        "b2": seq[3].bias.detach().float().contiguous(),
    }


def _grn_params(grn_module):
    return {
        "gamma": grn_module.gamma.detach().float().contiguous(),
        "beta": (
            grn_module.beta.detach().float().contiguous()
            if getattr(grn_module, "beta", None) is not None else None
        ),
    }


def prepare_rep_block(block):
    proj = block.proj
    dw = block.dwconv
    large_w, large_off, large_b = pack_dilated(proj[1], post_bn=proj[2])
    multi = hasattr(proj[1], "origin_bn")
    block._fast = {
        # base-format blocks stay multi-branch in the tree: fold them to the tap
        # list and (for large batches) to the equivalent single merged kernel
        "multi": multi,
        "large_conv": _large_conv(large_w, large_off, large_b) if multi else None,
        "dw": (dw.weight.detach().float().contiguous(),
               dw.bias.detach().float().contiguous()),
        "ln": (proj[0].weight.detach().float().contiguous(),
               proj[0].bias.detach().float().contiguous()),
        "large": (large_w, large_off, large_b),
        "se": _se_params(proj[3]),
        "expand": (proj[4].weight.detach().float().contiguous(),
                   proj[4].bias.detach().float().contiguous()),
        "dw_mlp": (proj[6].weight.detach().float().contiguous(),
                   proj[6].bias.detach().float().contiguous()),
        "grn": _grn_params(proj[7]),
        "proj": (proj[8].weight.detach().float().contiguous(),
                 proj[8].bias.detach().float().contiguous()),
        "ls": _ls(block.ls),
    }


def prepare_dyn_block(block):
    fusion = block.fusion
    dyproj = fold_conv_bn(block.dyconv_proj[0], block.dyconv_proj[1])
    gate = fold_conv_bn(block.gate[0], block.gate[1])
    proj = fold_bn_conv1x1(block.proj[0], block.proj[1])
    lepe_w, lepe_off, lepe_b = pack_dilated(block.lepe[0], post_bn=block.lepe[1])

    lepe_multi = hasattr(block.lepe[0], "origin_bn")
    block._fast = {
        "lepe_multi": lepe_multi,
        "lepe_conv": _large_conv(lepe_w, lepe_off, lepe_b) if lepe_multi else None,
        "dw1": (block.dwconv1.weight.detach().float().contiguous(),
                block.dwconv1.bias.detach().float().contiguous()),
        "ln1": (block.norm1.weight.detach().float().contiguous(),
                block.norm1.bias.detach().float().contiguous()),
        "fusion_dw": fold_conv_bn(fusion[0], fusion[1]),
        "fusion_1x1": (fusion[3].weight.detach().float().contiguous(),
                       fusion[3].bias.detach().float().contiguous()),
        "fusion_grn": _grn_params(fusion[4]),
        "weight_proj": (
            block.weight_proj.weight.detach().float().reshape(
                block.weight_proj.weight.shape[0], -1
            ).contiguous(),
            block.weight_proj.bias.detach().float().contiguous(),
        ),
        "dyproj": dyproj,
        "lepe": (lepe_w, lepe_off, lepe_b),
        "se": _se_params(block.se_layer),
        "gate": gate,
        "proj": proj,
        "dw2": (block.dwconv2.weight.detach().float().contiguous(),
                block.dwconv2.bias.detach().float().contiguous()),
        "ln2": (block.norm2.weight.detach().float().contiguous(),
                block.norm2.bias.detach().float().contiguous()),
        "mlp1": (block.mlp[0].weight.detach().float().contiguous(),
                 block.mlp[0].bias.detach().float().contiguous()),
        "mlp_dw": (block.mlp[2].weight.detach().float().contiguous(),
                   block.mlp[2].bias.detach().float().contiguous()),
        "mlp_grn": _grn_params(block.mlp[3]),
        "mlp2": (block.mlp[4].weight.detach().float().contiguous(),
                 block.mlp[4].bias.detach().float().contiguous()),
        "ls1": _ls(block.ls1),
        "ls2": _ls(block.ls2),
        "x_scale": _ls(block.x_scale) if not block.is_first else None,
        "h_scale": _ls(block.h_scale) if not block.is_first else None,
    }


def _prepare_stem(model):
    stem = model.patch_embed1
    items = []
    for i in (0, 3, 6, 9):
        conv, bn = stem[i], stem[i + 1]
        w, b = fold_conv_bn(conv, bn)
        items.append((w, b, conv.stride, conv.padding, i < 9))
    model._fast["stem"] = items


def _prepare_downsample(module):
    conv, bn = module[0], module[1]
    return fold_conv_bn(conv, bn) + (conv.stride, conv.padding)


def prepare_model(model):
    """Build all folded/tap/RPB caches (eval semantics: BN running statistics).

    Does not change the model's train/eval mode and does not reparameterize:
    the multi-branch training form is folded into the tap list directly, so the
    module tree (and therefore the training graph / checkpoint keys) is
    untouched.
    """
    model._prepared = False
    model._fast = {}
    _prepare_stem(model)
    model._fast["patch_embed2"] = _prepare_downsample(model.patch_embed2)
    model._fast["patch_embed3"] = _prepare_downsample(model.patch_embed3)
    model._fast["patch_embed4"] = _prepare_downsample(model.patch_embed4)
    model._fast["patch_embedx"] = (
        _prepare_downsample(model.patch_embedx.x_proj),
        _prepare_downsample(model.patch_embedx.h_proj),
    )
    model._fast["high_level_proj"] = (
        model.high_level_proj.weight.detach().float().contiguous(),
        model.high_level_proj.bias.detach().float().contiguous(),
    )
    head = model.head
    hw, hb = fold_conv_bn(head[0], head[1])
    # num_classes=0 builds head[4] as nn.Identity (feature extraction)
    if isinstance(head[4], nn.Identity):
        model._fast["head"] = ((hw, hb), None)
    else:
        model._fast["head"] = (
            (hw, hb),
            (head[4].weight.detach().float().contiguous(),
             head[4].bias.detach().float().contiguous()),
        )
    for group in (
        model.blocks1, model.blocks2, model.blocks3, model.blocks4,
        model.sub_blocks3, model.sub_blocks4,
    ):
        for block in group:
            name = block.__class__.__name__
            if name == "RepConvBlock":
                prepare_rep_block(block)
            elif name == "DynamicConvBlock":
                prepare_dyn_block(block)
            else:
                raise TypeError(f"unexpected block type: {name}")
    # the folds above read parameters AND BatchNorm running statistics, so both
    # are fingerprinted; versions never decrease, so the sum changes on any edit
    model._prep_tensors = tuple(
        t for t in (*model.parameters(), *model.buffers()) if not t.is_inference())
    model._prep_versions = sum(map(tensor_version, model._prep_tensors))
    model._prep_bn = tuple(m for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    model._prepared = True


def clear_caches(model):
    for module in model.modules():
        for attr in ("_fast", "_rpb_cache", "_rpb_version"):
            if hasattr(module, attr):
                delattr(module, attr)
    model.__dict__.pop("_prep_tensors", None)
    model.__dict__.pop("_prep_versions", None)
    model.__dict__.pop("_prep_bn", None)
    model._prepared = False


def _ln(norm, x):
    # autocast policy: torch keeps LayerNorm in fp32 (and the reference relies on
    # it - an fp16/bf16 LN output would break the iGEMM large-kernel conv)
    return fused_layernorm(
        x, norm.weight, norm.bias,
        out_dtype=torch.float32 if torch.is_autocast_enabled() else None)


def _attention(block, x_f, value, C, C_h, H, W):
    query, key = torch.split(x_f, [C, C_h], dim=1)
    query = block.weight_query(query) * block.scale
    key = block.weight_key(key)
    query = rearrange(query, 'b (g c) h w -> b g c (h w)', g=block.num_heads)
    key = rearrange(key, 'b (g c) h w -> b g c (h w)', g=block.num_heads)
    heads = block.num_heads
    weight2d = block.weight_proj.weight.reshape(block.weight_proj.weight.shape[0], -1)
    bias = block.weight_proj.bias.reshape(1, 1, 1, -1)
    kk = torch.einsum('Ll,bgcl->bgcL', weight2d, key)
    weight = torch.einsum('bgcn,bgcL->bgnL', query, kk)
    weight = weight.reshape(x_f.shape[0], heads, H, W, -1) + bias
    attn1, attn2 = torch.split(
        weight, [block.smk_size ** 2, block.kernel_size ** 2], dim=-1
    )
    attn1 = attn1 + rpb_gather(block, block.rpb1, H, W, block.smk_size)
    attn2 = attn2 + rpb_gather(block, block.rpb2, H, W, block.kernel_size)
    attn1 = torch.softmax(attn1, dim=-1)
    attn2 = torch.softmax(attn2, dim=-1)
    v = rearrange(value, 'b (m g c) h w -> m b g h w c', m=2, g=block.num_heads)
    x1 = na_av(attn1, v[0], (block.smk_size,) * 2, (1, 1))
    x2 = na_av(attn2, v[1], (block.kernel_size,) * 2, (1, 1))
    y = torch.cat([x1, x2], dim=1)
    return rearrange(y, 'b g h w c -> b (g c) h w', h=H, w=W)


def rep_block_train(block, x):
    """RepConvBlock.forward_features with the fused DW / LayerNorm."""
    x = block.dwconv(x)
    identity = x
    p = block.proj
    y = _ln(p[0], x)
    y = p[1](y)                      # DilatedReparamBlock (multi-branch, train)
    y = p[2](y)                      # BatchNorm2d (train)
    y = p[3](y)                      # SEModule
    y = p[4](y)                      # 1x1
    y = p[5](y)                      # GELU
    y = p[6](y)
    y = grn_train(y, p[7].gamma, p[7].beta)   # GRN
    y = p[8](y)                      # 1x1
    if block.res_scale:
        return block.ls(x) + p[9](y)
    return identity + p[9](block.ls(y))


def dyn_block_train(block, x, h_x, h_r):
    """DynamicConvBlock._forward_inner with the fused DW / LayerNorm / NA-AV."""
    B, C, H, W = x.shape
    C_h = h_x.shape[1]
    input_resolution = x.shape[2:]
    if not block.is_first:
        h_x = block.x_scale(h_x) + block.h_scale(h_r)
    x_f = torch.cat([x, h_x], dim=1)
    x_f = block.dwconv1(x_f)
    identity = x_f
    x_f = _ln(block.norm1, x_f)
    f = block.fusion[:4](x_f)
    f = grn_train(f, block.fusion[4].gamma, block.fusion[4].beta)
    gate = block.gate(f)
    lepe = block.lepe(f)
    is_pad = min(H, W) < block.kernel_size
    if is_pad:
        if H < W:
            size = (block.kernel_size, int(block.kernel_size / H * W))
        else:
            size = (int(block.kernel_size / W * H), block.kernel_size)
        f = F.interpolate(f, size=size, mode='bilinear', align_corners=False)
        x_f = F.interpolate(x_f, size=size, mode='bilinear', align_corners=False)
        H, W = size
    y = _attention(block, x_f, f, C, C_h, H, W)
    if is_pad:
        y = F.adaptive_avg_pool2d(y, input_resolution)
    y = block.dyconv_proj(y) + lepe
    y = block.se_layer(y)
    y = gate * y
    y = block.proj(y)
    if block.res_scale:
        x = block.ls1(identity) + block.drop_path(y)
    else:
        x = identity + block.drop_path(block.ls1(y))
    x = block.dwconv2(x)
    z = block.mlp[:3](_ln(block.norm2, x))
    z = grn_train(z, block.mlp[3].gamma, block.mlp[3].beta)
    z = block.mlp[4](z)
    if block.res_scale:
        x = block.ls2(x) + block.drop_path(z)
    else:
        x = x + block.drop_path(block.ls2(z))
    if block.is_last:
        return (x, None)
    return torch.split(x, [C, x.shape[1] - C], dim=1)


def overlock_train_forward(model, x):
    x = model.patch_embed1(x)
    for blk in model.blocks1:
        x = blk(x)
    x = model.patch_embed2(x)
    for blk in model.blocks2:
        x = blk(x)
    x = model.patch_embed3(x)
    for blk in model.blocks3:
        x = blk(x)
    ctx = model.patch_embed4(x)
    for blk in model.blocks4:
        ctx = blk(ctx)
    ctx_cls = ctx
    ctx_ori = model.high_level_proj(ctx)
    ctx_up = F.interpolate(ctx_ori, size=x.shape[2:], mode='bilinear',
                           align_corners=False)
    for idx, blk in enumerate(model.sub_blocks3):
        if idx == 0:
            ctx = ctx_up
        x, ctx = blk(x, ctx, ctx_up)
    x, ctx = model.patch_embedx(x, ctx)
    for blk in model.sub_blocks4:
        x, ctx = blk(x, ctx, ctx_ori)
    return x, ctx_cls


def dynamic_attention(block, x_f, value, height, width):
    B, Cx, H, W = x_f.shape
    _, dim, _, _ = value.shape
    assert (H, W) == (height, width)
    heads = block.num_heads
    qk_head_dim = (dim // 2) // heads
    v_head_dim = (dim // 2) // heads
    cache = block._fast

    query = x_f[:, :dim]
    key = x_f[:, dim:]
    q = block.weight_query(query) * block.scale
    k = block.weight_key(key)

    q = q.reshape(B, heads, qk_head_dim, H * W)
    k = k.reshape(B, heads, qk_head_dim, 49)
    k_prime = torch.matmul(k, cache["weight_proj"][0].t())
    attn = torch.matmul(q.transpose(-1, -2), k_prime)
    attn = attn.reshape(B, heads, H, W, -1)

    split = block.smk_size * block.smk_size
    rpb1, rpb2 = rpb_full(block, H, W)
    # the `q @ (Wproj @ k)` rewrite applies weight_proj's weights inside the
    # contraction, so its bias is added here (the reference adds it in weight_proj)
    vb = cache["weight_proj"][1].reshape(-1)
    attn1 = softmax_bias(attn[..., :split], rpb1, vb[:split], k=split)
    attn2 = softmax_bias(attn[..., split:], rpb2, vb[split:],
                         k=attn.shape[-1] - split)

    half = dim // 2
    v0 = value[:, :half].reshape(B, heads, v_head_dim, H, W).permute(0, 1, 3, 4, 2)
    v1 = value[:, half:].reshape(B, heads, v_head_dim, H, W).permute(0, 1, 3, 4, 2)
    out = torch.empty((B, dim, H, W), dtype=value.dtype, device=value.device)
    window1 = (block.smk_size, block.smk_size)
    window2 = (block.kernel_size, block.kernel_size)
    na_av_packed_chw(attn1, v0, out, 0, window1, (1, 1))
    na_av_packed_chw(attn2, v1, out, 1, window2, (1, 1))
    return out


def rep_block_forward(block, x):
    cache = block._fast
    x = fused_dwconv(x, cache["dw"][0], cache["dw"][1], residual_mode=0,
                     fp16_in=_fp16(x), out_dtype=_amp_out())
    identity = x
    x = fused_layernorm(x, cache["ln"][0], cache["ln"][1], out_dtype=torch.float32 if _fp16(x) else None)
    if use_tap(cache["multi"]):
        x = multibranch_dw(x, cache["large"][0], cache["large"][1], cache["large"][2],
                           fp16_in=_fp16(x), out_dtype=_amp_out())
    elif cache["multi"]:
        x = cache["large_conv"](x)
    else:
        x = block.proj[2](block.proj[1](x))
    scale = _se_gate(x, cache["se"])
    x = _conv1x1(x, cache["expand"][0], cache["expand"][1], act=2, scale=scale)
    x = fused_dwconv(x, cache["dw_mlp"][0], cache["dw_mlp"][1], residual_mode=0,
                     fp16_in=_fp16(x), out_dtype=_amp_out())
    x = _grn(x, cache["grn"])
    out = _conv1x1(x, cache["proj"][0], cache["proj"][1])
    return _residual(out, identity, cache["ls"], block.res_scale)


def dyn_block_forward(block, x, h_x, h_r):
    cache = block._fast
    B, C, H, W = x.shape
    if not block.is_first:
        h_x = _scale_add(h_x, h_r, cache["x_scale"], cache["h_scale"])

    x_f = torch.cat([x, h_x], dim=1)
    x_f = fused_dwconv(x_f, cache["dw1"][0], cache["dw1"][1], residual_mode=0,
                       fp16_in=_fp16(x_f), out_dtype=_amp_out())
    identity = x_f
    x_f = fused_layernorm(x_f, cache["ln1"][0], cache["ln1"][1], out_dtype=torch.float32 if _fp16(x) else None)

    f = fused_dwconv(x_f, cache["fusion_dw"][0], cache["fusion_dw"][1],
                     residual_mode=2, post_act=2, fp16_in=_fp16(x_f), out_dtype=_amp_out())
    f = _conv1x1(f, cache["fusion_1x1"][0], cache["fusion_1x1"][1])
    f = _grn(f, cache["fusion_grn"])
    gate = F.silu(_conv1x1(f, cache["gate"][0], cache["gate"][1]))
    if use_tap(cache["lepe_multi"]):
        lepe = multibranch_dw(f, cache["lepe"][0], cache["lepe"][1], cache["lepe"][2],
                              fp16_in=_fp16(f), out_dtype=_amp_out())
    elif cache["lepe_multi"]:
        lepe = cache["lepe_conv"](f)
    else:
        lepe = block.lepe(f)

    input_res = (H, W)
    is_pad = min(H, W) < block.kernel_size
    if is_pad:
        if H < W:
            size = (block.kernel_size, int(block.kernel_size / H * W))
        else:
            size = (int(block.kernel_size / W * H), block.kernel_size)
        f = F.interpolate(f, size=size, mode='bilinear', align_corners=False)
        x_f = F.interpolate(x_f, size=size, mode='bilinear', align_corners=False)
        H, W = size
    attn = dynamic_attention(block, x_f, f, H, W)
    if is_pad:
        attn = F.adaptive_avg_pool2d(attn, input_res)
    y = _conv1x1(attn, cache["dyproj"][0], cache["dyproj"][1], add=lepe)
    scale = _se_gate(y, cache["se"])
    y = mul_scale_gate(y, scale, gate)
    y = _conv1x1(y, cache["proj"][0], cache["proj"][1])
    x = _residual(y, identity, cache["ls1"], block.res_scale)

    x = fused_dwconv(x, cache["dw2"][0], cache["dw2"][1], residual_mode=0,
                     fp16_in=_fp16(x), out_dtype=_amp_out())
    identity2 = x
    z = fused_layernorm(x, cache["ln2"][0], cache["ln2"][1], out_dtype=torch.float32 if _fp16(x) else None)
    z = _conv1x1(z, cache["mlp1"][0], cache["mlp1"][1], act=2)
    z = fused_dwconv(z, cache["mlp_dw"][0], cache["mlp_dw"][1], residual_mode=0,
                     fp16_in=_fp16(z), out_dtype=_amp_out())
    z = _grn(z, cache["mlp_grn"])
    z = _conv1x1(z, cache["mlp2"][0], cache["mlp2"][1])
    x = _residual(z, identity2, cache["ls2"], block.res_scale)

    if block.is_last:
        return (x, None)
    return torch.split(x, [C, x.shape[1] - C], dim=1)


def stem_forward(model, x):
    for w, b, stride, padding, act in model._fast["stem"]:
        x = F.conv2d(x, w, b, stride=stride, padding=padding)
        if act:
            x = F.gelu(x)
    return x


def downsample_forward(model, name, x):
    w, b, stride, padding = model._fast[name]
    return F.conv2d(x, w, b, stride=stride, padding=padding)


def overlock_forward_pre(model, x):
    x = stem_forward(model, x)
    for block in model.blocks1:
        x = block(x)
    x = downsample_forward(model, "patch_embed2", x)
    for block in model.blocks2:
        x = block(x)
    return x


def overlock_forward_base(model, x):
    x = downsample_forward(model, "patch_embed3", x)
    for block in model.blocks3:
        x = block(x)
    ctx = downsample_forward(model, "patch_embed4", x)
    for block in model.blocks4:
        ctx = block(ctx)
    return x, ctx


def overlock_forward_sub(model, x, ctx):
    ctx_cls = ctx
    ctx_ori = _conv1x1(ctx, model._fast["high_level_proj"][0],
                            model._fast["high_level_proj"][1])
    ctx_up = bilinear(ctx_ori, x.shape[2], x.shape[3])
    for idx, block in enumerate(model.sub_blocks3):
        if idx == 0:
            ctx = ctx_up
        x, ctx = block(x, ctx, ctx_up)
    (wx, bx, sx, px), (wh, bh, sh, ph) = model._fast["patch_embedx"]
    x = F.conv2d(x, wx, bx, stride=sx, padding=px)
    ctx = F.conv2d(ctx, wh, bh, stride=sh, padding=ph)
    for block in model.sub_blocks4:
        x, ctx = block(x, ctx, ctx_ori)
    return x, ctx_cls


def overlock_head(model, x):
    (w1, b1), cls = model._fast["head"]
    x = _conv1x1(x, w1, b1)
    x = F.silu(x)
    x = F.adaptive_avg_pool2d(x, 1)
    if cls is not None:                 # num_classes=0: feature extraction
        x = _conv1x1(x, cls[0], cls[1])
    return x.flatten(1)


def _load_pretrained(model, url):
    if os.path.isfile(url):
        state = torch.load(url, map_location="cpu")
    else:
        from torch.hub import load_state_dict_from_url
        state = load_state_dict_from_url(url, map_location="cpu")
    if isinstance(state, dict):
        for key in ("state_dict", "model"):
            if key in state:
                state = state[key]
                break
        state = {k[7:] if k.startswith("module.") else k: v
                 for k, v in state.items()}
    # strict, like upstream's mmengine load_checkpoint: a format mismatch
    # (train vs reparam) must fail instead of silently dropping branch weights
    model.load_state_dict(state, strict=True)


def get_conv2d(in_channels, 
               out_channels, 
               kernel_size, 
               stride, 
               padding, 
               dilation, 
               groups, 
               bias,
               attempt_use_lk_impl=True):
    
    kernel_size = to_2tuple(kernel_size)
    if padding is None:
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
    else:
        padding = to_2tuple(padding)
    need_large_impl = kernel_size[0] == kernel_size[1] and kernel_size[0] > 5 and padding == (kernel_size[0] // 2, kernel_size[1] // 2)

    if attempt_use_lk_impl and need_large_impl:
        print('---------------- trying to import iGEMM implementation for large-kernel conv')
        try:
            from depthwise_conv2d_implicit_gemm import DepthWiseConv2dImplicitGEMM
            print('---------------- found iGEMM implementation ')
        except:
            DepthWiseConv2dImplicitGEMM = None
            print('---------------- found no iGEMM. use original conv. follow https://github.com/AILab-CVC/UniRepLKNet to install it.')
        if DepthWiseConv2dImplicitGEMM is not None and need_large_impl and in_channels == out_channels \
                and out_channels == groups and stride == 1 and dilation == 1:
            print(f'===== iGEMM Efficient Conv Impl, channels {in_channels}, kernel size {kernel_size} =====')
            return DepthWiseConv2dImplicitGEMM(in_channels, kernel_size, bias=bias)
    
    return nn.Conv2d(in_channels, out_channels, 
                     kernel_size=kernel_size, 
                     stride=stride,
                     padding=padding, 
                     dilation=dilation, 
                     groups=groups, 
                     bias=bias)


def get_bn(dim, use_sync_bn=False):
    if use_sync_bn:
        return nn.SyncBatchNorm(dim)
    else:
        return nn.BatchNorm2d(dim)


def fuse_bn(conv, bn):
    conv_bias = 0 if conv.bias is None else conv.bias
    std = (bn.running_var + bn.eps).sqrt()
    return conv.weight * (bn.weight / std).reshape(-1, 1, 1, 1), bn.bias + (conv_bias - bn.running_mean) * bn.weight / std

def convert_dilated_to_nondilated(kernel, dilate_rate):
    identity_kernel = torch.ones((1, 1, 1, 1), dtype=kernel.dtype,
                                     device=kernel.device)
    if kernel.size(1) == 1:
        #   This is a DW kernel
        dilated = F.conv_transpose2d(kernel, identity_kernel, stride=dilate_rate)
        return dilated
    else:
        #   This is a dense or group-wise (but not DW) kernel
        slices = []
        for i in range(kernel.size(1)):
            dilated = F.conv_transpose2d(kernel[:,i:i+1,:,:], identity_kernel, stride=dilate_rate)
            slices.append(dilated)
        return torch.cat(slices, dim=1)

def merge_dilated_into_large_kernel(large_kernel, dilated_kernel, dilated_r):
    large_k = large_kernel.size(2)
    dilated_k = dilated_kernel.size(2)
    equivalent_kernel_size = dilated_r * (dilated_k - 1) + 1
    equivalent_kernel = convert_dilated_to_nondilated(dilated_kernel, dilated_r)
    rows_to_pad = large_k // 2 - equivalent_kernel_size // 2
    merged_kernel = large_kernel + F.pad(equivalent_kernel, [rows_to_pad] * 4)
    return merged_kernel


def stem(in_chans=3, embed_dim=96):
    return nn.Sequential(
        nn.Conv2d(in_chans, embed_dim//2, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(embed_dim//2),
        nn.GELU(),
        nn.Conv2d(embed_dim//2, embed_dim//2, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(embed_dim//2),
        nn.GELU(),
        nn.Conv2d(embed_dim//2, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(embed_dim),
        nn.GELU(),
        nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(embed_dim)
    )


def downsample(in_dim, out_dim):
    return nn.Sequential(
        nn.Conv2d(in_dim, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_dim),
    )        


class SEModule(nn.Module):
    def __init__(self, dim, red=8, inner_act=nn.GELU, out_act=nn.Sigmoid):
        super().__init__()
        inner_dim = max(16, dim // red)
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, inner_dim, kernel_size=1),
            inner_act(),
            nn.Conv2d(inner_dim, dim, kernel_size=1),
            out_act(),
        )
        
    def forward(self, x):
        x = x * self.proj(x)
        return x



class LayerScale(nn.Module):
    def __init__(self, dim, init_value=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, 1, 1, 1)*init_value, 
                                   requires_grad=True)
        self.bias = nn.Parameter(torch.zeros(dim), requires_grad=True)

    def forward(self, x):
        x = F.conv2d(x, weight=self.weight, bias=self.bias, groups=x.shape[1])
        return x

        
class LayerNorm2d(nn.LayerNorm):
    def __init__(self, dim):
        super().__init__(normalized_shape=dim, eps=1e-6)
    
    def forward(self, x):
        x = rearrange(x, 'b c h w -> b h w c')
        x = super().forward(x)
        x = rearrange(x, 'b h w c -> b c h w')
        return x.contiguous()


class GRN(nn.Module):
    """ GRN (Global Response Normalization) layer
    Originally proposed in ConvNeXt V2 (https://arxiv.org/abs/2301.00808)
    This implementation is more efficient than the original (https://github.com/facebookresearch/ConvNeXt-V2)
    We assume the inputs to this layer are (N, C, H, W)
    """
    def __init__(self, dim, use_bias=True):
        super().__init__()
        self.use_bias = use_bias
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
        if self.use_bias:
            self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        Gx = torch.norm(x, p=2, dim=(-1, -2), keepdim=True)
        Nx = Gx / (Gx.mean(dim=1, keepdim=True) + 1e-6)
        if self.use_bias:
            return (self.gamma * Nx + 1) * x + self.beta
        else:
            return (self.gamma * Nx + 1) * x
    


class DilatedReparamBlock(nn.Module):
    """
    Dilated Reparam Block proposed in UniRepLKNet (https://github.com/AILab-CVC/UniRepLKNet)
    We assume the inputs to this block are (N, C, H, W)
    """
    def __init__(self, channels, kernel_size, deploy, use_sync_bn=False, attempt_use_lk_impl=True):
        super().__init__()
        self.lk_origin = get_conv2d(channels, channels, kernel_size, stride=1,
                                    padding=kernel_size//2, dilation=1, groups=channels, bias=deploy,
                                    attempt_use_lk_impl=attempt_use_lk_impl)
        self.attempt_use_lk_impl = attempt_use_lk_impl

        #   Default settings. We did not tune them carefully. Different settings may work better.
        if kernel_size == 19:
            self.kernel_sizes = [5, 7, 9, 9, 3, 3, 3]
            self.dilates = [1, 1, 1, 2, 4, 5, 7]
        elif kernel_size == 17:
            self.kernel_sizes = [5, 7, 9, 3, 3, 3]
            self.dilates = [1, 1, 2, 4, 5, 7]
        elif kernel_size == 15:
            self.kernel_sizes = [5, 7, 7, 3, 3, 3]
            self.dilates = [1, 1, 2, 3, 5, 7]
        elif kernel_size == 13:
            self.kernel_sizes = [5, 7, 7, 3, 3, 3]
            self.dilates = [1, 1, 2, 3, 4, 5]
        elif kernel_size == 11:
            self.kernel_sizes = [5, 7, 5, 3, 3, 3]
            self.dilates = [1, 1, 2, 3, 4, 5]
        elif kernel_size == 9:
            self.kernel_sizes = [5, 7, 5, 3, 3]
            self.dilates = [1, 1, 2, 3, 4]
        elif kernel_size == 7:
            self.kernel_sizes = [5, 3, 3, 3]
            self.dilates = [1, 1, 2, 3]
        elif kernel_size == 5:
            self.kernel_sizes = [3, 3]
            self.dilates = [1, 2]
        else:
            raise ValueError('Dilated Reparam Block requires kernel_size >= 5')

        if not deploy:
            self.origin_bn = get_bn(channels, use_sync_bn)
            for k, r in zip(self.kernel_sizes, self.dilates):
                self.__setattr__('dil_conv_k{}_{}'.format(k, r),
                                 nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=k, stride=1,
                                           padding=(r * (k - 1) + 1) // 2, dilation=r, groups=channels,
                                           bias=False))
                self.__setattr__('dil_bn_k{}_{}'.format(k, r), get_bn(channels, use_sync_bn=use_sync_bn))

    def forward(self, x):
        if not hasattr(self, 'origin_bn'): # deploy mode
            return self.lk_origin(x)
        out = self.origin_bn(self.lk_origin(x))
        for k, r in zip(self.kernel_sizes, self.dilates):
            conv = self.__getattr__('dil_conv_k{}_{}'.format(k, r))
            bn = self.__getattr__('dil_bn_k{}_{}'.format(k, r))
            out = out + bn(conv(x))
        return out

    def merge_dilated_branches(self):
        if hasattr(self, 'origin_bn'):
            origin_k, origin_b = fuse_bn(self.lk_origin, self.origin_bn)
            for k, r in zip(self.kernel_sizes, self.dilates):
                conv = self.__getattr__('dil_conv_k{}_{}'.format(k, r))
                bn = self.__getattr__('dil_bn_k{}_{}'.format(k, r))
                branch_k, branch_b = fuse_bn(conv, bn)
                origin_k = merge_dilated_into_large_kernel(origin_k, branch_k, r)
                origin_b += branch_b
            merged_conv = get_conv2d(origin_k.size(0), origin_k.size(0), origin_k.size(2), stride=1,
                                    padding=origin_k.size(2)//2, dilation=1, groups=origin_k.size(0), bias=True,
                                    attempt_use_lk_impl=self.attempt_use_lk_impl)
            merged_conv.weight.data = origin_k
            merged_conv.bias.data = origin_b
            self.lk_origin = merged_conv
            self.__delattr__('origin_bn')
            for k, r in zip(self.kernel_sizes, self.dilates):
                self.__delattr__('dil_conv_k{}_{}'.format(k, r))
                self.__delattr__('dil_bn_k{}_{}'.format(k, r))
       

class CTXDownsample(nn.Module):
    def __init__(self, dim, h_dim):
        super().__init__()
        
        self.x_proj = nn.Sequential(
            nn.Conv2d(dim, h_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(h_dim)
        )
        self.h_proj = nn.Sequential(
            nn.Conv2d(h_dim//4, h_dim//4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(h_dim//4)
        )

    def forward(self, x, ctx):
        x = self.x_proj(x)
        ctx = self.h_proj(ctx)
        return (x, ctx)


class ResDWConv(nn.Conv2d):
    '''
    Depthwise convolution with residual connection
    '''
    def __init__(self, dim, kernel_size=3):
        super().__init__(dim, dim, kernel_size=kernel_size, padding=kernel_size//2, groups=dim)
    
    def forward(self, x):
        x = x + super().forward(x)
        return x


class RepConvBlock(nn.Module):

    def __init__(self, 
                 dim=64,
                 kernel_size=7,
                 mlp_ratio=4,
                 ls_init_value=None,
                 res_scale=False,
                 drop_path=0,
                 norm_layer=LayerNorm2d,
                 use_gemm=False,
                 deploy=False,
                 use_checkpoint=False):
        super().__init__()
        
        self.res_scale = res_scale
        self.use_checkpoint = use_checkpoint
        
        mlp_dim = int(dim*mlp_ratio)
        
        self.dwconv = ResDWConv(dim, kernel_size=3)
    
        self.proj = nn.Sequential(
            norm_layer(dim),
            DilatedReparamBlock(dim, kernel_size=kernel_size, deploy=deploy, use_sync_bn=False, attempt_use_lk_impl=use_gemm),
            nn.BatchNorm2d(dim),
            SEModule(dim),
            nn.Conv2d(dim, mlp_dim, kernel_size=1),
            nn.GELU(),
            ResDWConv(mlp_dim, kernel_size=3),
            GRN(mlp_dim),
            nn.Conv2d(mlp_dim, dim, kernel_size=1),
            DropPath(drop_path) if drop_path > 0 else nn.Identity(),
        )

        self.ls = LayerScale(dim, init_value=ls_init_value) if ls_init_value is not None else nn.Identity()
        
    def forward_features(self, x):
        if self.training or torch.is_grad_enabled():
            return rep_block_train(self, x)
        return rep_block_forward(self, x)

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            if self.training and self.use_checkpoint and x.requires_grad:
                return checkpoint(rep_block_train, self, x, use_reentrant=False)
            return rep_block_train(self, x)
        return rep_block_forward(self, x)

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        for attr in ("_fast", "_rpb_cache", "_rpb_version"):
            self.__dict__.pop(attr, None)

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse)
        for attr in ("_fast", "_rpb_cache", "_rpb_version"):
            self.__dict__.pop(attr, None)
        return result


class DynamicConvBlock(nn.Module):
    def __init__(self,
                 dim=64,
                 ctx_dim=32,
                 kernel_size=7,
                 smk_size=5,
                 num_heads=2,
                 mlp_ratio=4,
                 ls_init_value=None,
                 res_scale=False,
                 drop_path=0,
                 norm_layer=LayerNorm2d,
                 is_first=False,
                 is_last=False,
                 use_gemm=False,
                 deploy=False,
                 use_checkpoint=False,
                 **kwargs):
        
        super().__init__()
        
        ctx_dim = ctx_dim // 4
        out_dim = dim + ctx_dim
        mlp_dim = int(dim*mlp_ratio)
        self.kernel_size = kernel_size
        self.res_scale = res_scale
        self.use_gemm = use_gemm
        self.smk_size = smk_size
        self.num_heads = num_heads * 2
        head_dim = dim // self.num_heads
        self.scale = head_dim ** -0.5
        self.is_first = is_first
        self.is_last = is_last
        self.use_checkpoint = use_checkpoint

        if not is_first:
            self.x_scale = LayerScale(ctx_dim, init_value=1)
            self.h_scale = LayerScale(ctx_dim, init_value=1)
        
        self.dwconv1 = ResDWConv(out_dim, kernel_size=3)
        self.norm1 = norm_layer(out_dim)
        
        self.fusion = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            nn.Conv2d(out_dim, dim, kernel_size=1),
            GRN(dim),
        )
        
        self.weight_query = nn.Sequential(
            nn.Conv2d(dim, dim//2, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim//2),
        )
         
        self.weight_key = nn.Sequential(
            nn.AdaptiveAvgPool2d(7),
            nn.Conv2d(ctx_dim, dim//2, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim//2),
        )
        
        self.weight_proj = nn.Conv2d(49, kernel_size**2 + smk_size**2, kernel_size=1)
        
        self.dyconv_proj = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )
        
        self.lepe = nn.Sequential(
            DilatedReparamBlock(dim, kernel_size=kernel_size, deploy=deploy, use_sync_bn=False, attempt_use_lk_impl=use_gemm),
            nn.BatchNorm2d(dim),
        )
        
        self.se_layer = SEModule(dim)
        
        self.gate = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(),
        )

        self.proj = nn.Sequential(
            nn.BatchNorm2d(dim),
            nn.Conv2d(dim, out_dim, kernel_size=1),
        )
        
        self.dwconv2 = ResDWConv(out_dim, kernel_size=3)
        self.norm2 = norm_layer(out_dim)
        
        self.mlp = nn.Sequential(
            nn.Conv2d(out_dim, mlp_dim, kernel_size=1),
            nn.GELU(),
            ResDWConv(mlp_dim, kernel_size=3),
            GRN(mlp_dim),
            nn.Conv2d(mlp_dim, out_dim, kernel_size=1),
        )
        
        self.ls1 = LayerScale(out_dim, init_value=ls_init_value) if ls_init_value is not None else nn.Identity()
        self.ls2 = LayerScale(out_dim, init_value=ls_init_value) if ls_init_value is not None else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        
        self.get_rpb()


    def get_rpb(self):
        self.rpb_size1 = 2 * self.smk_size - 1
        self.rpb1 = nn.Parameter(torch.empty(self.num_heads, self.rpb_size1, self.rpb_size1))
        self.rpb_size2 = 2 * self.kernel_size - 1
        self.rpb2 = nn.Parameter(torch.empty(self.num_heads, self.rpb_size2, self.rpb_size2))
        nn.init.zeros_(self.rpb1)
        nn.init.zeros_(self.rpb2)
    
        
    @torch.no_grad()
    def generate_idx(self, kernel_size):
        rpb_size = 2 * kernel_size - 1
        idx_h = torch.arange(0, kernel_size)
        idx_w = torch.arange(0, kernel_size)
        idx_k = ((idx_h.unsqueeze(-1) * rpb_size) + idx_w).view(-1)
        return (idx_h, idx_w, idx_k)
    

    def apply_rpb(self, attn, rpb, height, width, kernel_size, idx_h, idx_w, idx_k):
        """
        RPB implementation directly borrowed from https://tinyurl.com/mrbub4t3
        """
        num_repeat_h = torch.ones(kernel_size, dtype=torch.long)
        num_repeat_w = torch.ones(kernel_size, dtype=torch.long)
        num_repeat_h[kernel_size//2] = height - (kernel_size-1)
        num_repeat_w[kernel_size//2] = width - (kernel_size-1)
        bias_hw = (idx_h.repeat_interleave(num_repeat_h).unsqueeze(-1) * (2*kernel_size-1)) + idx_w.repeat_interleave(num_repeat_w)
        bias_idx = bias_hw.unsqueeze(-1) + idx_k
        bias_idx = bias_idx.reshape(-1, int(kernel_size**2))
        bias_idx = torch.flip(bias_idx, [0])
        rpb = torch.flatten(rpb, 1, 2)[:, bias_idx]
        rpb = rpb.reshape(1, int(self.num_heads), int(height), int(width), int(kernel_size**2))
        return attn + rpb
    

    def _forward_inner(self, x, h_x, h_r):
        if self.training or torch.is_grad_enabled():
            return dyn_block_train(self, x, h_x, h_r)
        return dyn_block_forward(self, x, h_x, h_r)

    def forward(self, x, h_x, h_r):
        if self.training or torch.is_grad_enabled():
            if self.training and self.use_checkpoint and x.requires_grad:
                return checkpoint(self._forward_inner, x, h_x, h_r,
                                  use_reentrant=False)
            return self._forward_inner(x, h_x, h_r)
        return dyn_block_forward(self, x, h_x, h_r)

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        for attr in ("_fast", "_rpb_cache", "_rpb_version"):
            self.__dict__.pop(attr, None)

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse)
        for attr in ("_fast", "_rpb_cache", "_rpb_version"):
            self.__dict__.pop(attr, None)
        return result


class OverLoCK(nn.Module):
    '''
    An Overview-first-Look-Closely-next ConvNet with Context-Mixing Dynamic Kernels
    https://arxiv.org/abs/2502.20087
    '''
    def __init__(self, 
                 depth=[2, 2, 2, 2],
                 sub_depth=[4, 2],
                 in_chans=3, 
                 embed_dim=[96, 192, 384, 768],
                 kernel_size=[7, 7, 7, 7],
                 mlp_ratio=[4, 4, 4, 4],
                 sub_mlp_ratio=[4, 4],
                 sub_num_heads=[4, 8],
                 ls_init_value=[None, None, 1, 1],
                 res_scale=True,
                 smk_size=5,
                 deploy=False,
                 use_gemm=True,
                 use_ds=True,
                 drop_rate=0,
                 drop_path_rate=0,
                 norm_layer=LayerNorm2d,
                 projection=1024,
                 num_classes=1000,
                 use_checkpoint=[0, 0, 0, 0],
            ):
 
        super().__init__()
        
        fusion_dim = embed_dim[-1] + embed_dim[-1]//4
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim

        self.patch_embed1 = stem(in_chans, embed_dim[0])
        self.patch_embed2 = downsample(embed_dim[0], embed_dim[1])
        self.patch_embed3 = downsample(embed_dim[1], embed_dim[2])
        self.patch_embed4 = downsample(embed_dim[2], embed_dim[3])
        self.high_level_proj = nn.Conv2d(embed_dim[-1], embed_dim[-1]//4, kernel_size=1)
        self.patch_embedx = CTXDownsample(embed_dim[2], embed_dim[3])
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depth) + sum(sub_depth))]

        self.blocks1 = nn.ModuleList()
        self.blocks2 = nn.ModuleList()
        self.blocks3 = nn.ModuleList()
        self.blocks4 = nn.ModuleList()
        self.sub_blocks3 = nn.ModuleList()
        self.sub_blocks4 = nn.ModuleList()
        
        for i in range(depth[0]):
            self.blocks1.append(
                RepConvBlock(
                    dim=embed_dim[0],
                    kernel_size=kernel_size[0],
                    mlp_ratio=mlp_ratio[0],
                    ls_init_value=ls_init_value[0],
                    res_scale=res_scale,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                    use_gemm=use_gemm,
                    deploy=deploy,
                    use_checkpoint=(i<use_checkpoint[0]),
                )
            )
        
        for i in range(depth[1]):
            self.blocks2.append(
                RepConvBlock(
                    dim=embed_dim[1],
                    kernel_size=kernel_size[1],
                    mlp_ratio=mlp_ratio[1],
                    ls_init_value=ls_init_value[1],
                    res_scale=res_scale,
                    drop_path=dpr[i+depth[0]],
                    norm_layer=norm_layer,
                    use_gemm=use_gemm,
                    deploy=deploy,
                    use_checkpoint=(i<use_checkpoint[1]),
                )
            )
            
        for i in range(depth[2]):
            self.blocks3.append(
                RepConvBlock(
                    dim=embed_dim[2],
                    kernel_size=kernel_size[2],
                    mlp_ratio=mlp_ratio[2],
                    ls_init_value=ls_init_value[2],
                    res_scale=res_scale,
                    drop_path=dpr[i+sum(depth[:2])],
                    norm_layer=norm_layer,
                    use_gemm=use_gemm,
                    deploy=deploy,
                    use_checkpoint=(i<use_checkpoint[2]),
                )
            )

        for i in range(depth[3]):
            self.blocks4.append(
                RepConvBlock(
                    dim=embed_dim[3],
                    kernel_size=kernel_size[3],
                    mlp_ratio=mlp_ratio[3],
                    ls_init_value=ls_init_value[3],
                    res_scale=res_scale,
                    drop_path=dpr[i+sum(depth[:3])],
                    norm_layer=norm_layer,
                    use_gemm=use_gemm,
                    deploy=deploy,
                    use_checkpoint=(i<use_checkpoint[3]),
                )
            )
            
        for i in range(sub_depth[0]):
            self.sub_blocks3.append(
                DynamicConvBlock(
                    dim=embed_dim[2],
                    ctx_dim=embed_dim[-1],
                    kernel_size=kernel_size[2],
                    num_heads=sub_num_heads[0],
                    pool_size=7,
                    mlp_ratio=sub_mlp_ratio[0],
                    ls_init_value=ls_init_value[2],
                    res_scale=res_scale,
                    drop_path=dpr[i+sum(depth)],
                    norm_layer=norm_layer,
                    smk_size=smk_size,
                    use_gemm=use_gemm,
                    deploy=deploy,
                    is_first=(i==0),
                    use_checkpoint=(i<use_checkpoint[2]),
                )
            )
        
        for i in range(sub_depth[1]):
            self.sub_blocks4.append(
                DynamicConvBlock(
                    dim=embed_dim[3],
                    ctx_dim=embed_dim[-1],
                    kernel_size=kernel_size[-1],
                    num_heads=sub_num_heads[1],
                    pool_size=7,
                    mlp_ratio=sub_mlp_ratio[1],
                    ls_init_value=ls_init_value[3],
                    res_scale=res_scale,
                    drop_path=dpr[i+sum(depth)+sub_depth[0]],
                    norm_layer=norm_layer,
                    smk_size=smk_size,
                    is_first=False,
                    is_last=(i==sub_depth[1]-1),
                    use_gemm=use_gemm,
                    deploy=deploy,
                    use_checkpoint=(i<use_checkpoint[3]),
                )
            )

        # Aux Cls Head
        if use_ds:
            self.aux_head = nn.Sequential(
                nn.BatchNorm2d(embed_dim[-1]),
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(embed_dim[-1], num_classes, kernel_size=1) if num_classes > 0 else nn.Identity()
            )
        
        # Main Cls Head
        self.head = nn.Sequential(
            nn.Conv2d(fusion_dim, projection, kernel_size=1, bias=False),
            nn.BatchNorm2d(projection),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(projection, num_classes, kernel_size=1) if num_classes > 0 else nn.Identity()
        )
        
        self.apply(self._init_weights)
        self._prepared = False

        if torch.distributed.is_initialized():
            self = nn.SyncBatchNorm.convert_sync_batchnorm(self)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv1d)):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d, nn.BatchNorm1d)):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0)
    
    def reparam(self):
        for m in self.modules():
            if isinstance(m, DilatedReparamBlock):
                m.merge_dilated_branches()
        clear_caches(self)
            
    def forward_pre_features(self, x):
        self._require_inference_path('forward_pre_features', x)
        return overlock_forward_pre(self, x)

    def forward_base_features(self, x):
        self._require_inference_path('forward_base_features', x)
        return overlock_forward_base(self, x)

    def forward_sub_features(self, x, ctx):
        self._require_inference_path('forward_sub_features', x)
        return overlock_forward_sub(self, x, ctx)

    def _require_inference_path(self, name, x):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError(
                f"overlock_fast: {name} is the fused inference path; call it under "
                f"model.eval() and torch.no_grad() (forward_features dispatches "
                f"training / grad-enabled calls to the autograd path)")
        self._prepare_for_inference()
        _TAP_NOW[0] = tap_for(x.shape)
        _TAP_NOW[1] = tap_for(x.shape, amp=True)
        _TAP_NOW[2] = tap_for(x.shape, multi=True)
        _TAP_NOW[3] = tap_for(x.shape, multi=True, amp=True)

    def forward_features(self, x):
        if self.training or torch.is_grad_enabled():
            return overlock_train_forward(self, x)
        # Eval is the folded inference path: detached constants, no autograd.
        # (train() uses the module tree and the Triton training ops instead.)
        with torch.no_grad():
            self._prepare_for_inference()
            _TAP_NOW[0] = tap_for(x.shape)
            _TAP_NOW[1] = tap_for(x.shape, amp=True)
            _TAP_NOW[2] = tap_for(x.shape, multi=True)
            _TAP_NOW[3] = tap_for(x.shape, multi=True, amp=True)
            x = overlock_forward_pre(self, x)
            x, ctx = overlock_forward_base(self, x)
            x, ctx_cls = overlock_forward_sub(self, x, ctx)
            return (x, ctx_cls)

    def _prepare_for_inference(self):
        # `_prep_tensors` holds only version-tracked tensors (prepare drops
        # inference tensors), so the C-speed attrgetter is exact here
        versions = (sum(map(_get_version, self._prep_tensors))
                    if hasattr(self, "_prep_tensors") else None)
        if (not getattr(self, "_prepared", False)
                or versions != getattr(self, "_prep_versions", -1)):
            self.prepare()
        if any(m.training for m in self._prep_bn):
            raise RuntimeError(
                "overlock_fast: a BatchNorm module is in training mode inside the "
                "folded inference path, where it would not update its running "
                "statistics; call model.eval() (or model.train() to recalibrate "
                "through the training path)")

    def prepare(self):
        # The multi-branch (training) and single-kernel (deploy) forms of a
        # DilatedReparamBlock are mathematically identical; the single kernel is
        # strictly faster, so the inference model always folds internally.  The
        # fold is a cache, not a module mutation: the training graph and the
        # state_dict keys are preserved, so train/eval can alternate freely.
        # `reparam()` remains available as the explicit deploy-only API.
        if next(self.parameters()).dtype != torch.float32:
            raise RuntimeError(
                "overlock_fast requires fp32 parameters (the folded weight "
                "caches are fp32); use torch.autocast('cuda', torch.float16) "
                "for fp16 compute instead of model.half()")
        prepare_model(self)

    def train(self, mode: bool = True):
        if mode:
            # folded / tap caches hold copies of the old parameters
            clear_caches(self)
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        result = super().load_state_dict(*args, **kwargs)
        clear_caches(self)
        return result

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        clear_caches(self)

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse)
        clear_caches(self)
        return result

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            x, ctx = overlock_train_forward(self, x)
            x = self.head(x).flatten(1)
            if hasattr(self, 'aux_head') and self.training:
                return dict(main=x, aux=self.aux_head(ctx).flatten(1))
            return x
        with torch.no_grad():
            if (torch.is_autocast_enabled()
                    and torch.get_autocast_gpu_dtype() != torch.float16):
                raise RuntimeError("overlock_fast supports fp16 autocast only")
            x, _ = self.forward_features(x)
            return overlock_head(self, x)


def _cfg(url=None, **kwargs):
    return {
        'url': url,
        'num_classes': 1000,
        'input_size': (3, 224, 224),
        'crop_pct': 0.9,
        'interpolation': 'bicubic',  # 'bilinear' or 'bicubic'
        'mean': timm.data.IMAGENET_DEFAULT_MEAN,
        'std': timm.data.IMAGENET_DEFAULT_STD,
        'classifier': 'classifier',
        **kwargs,
    }


@register_model
def overlock_xt(pretrained=False, pretrained_cfg=None, **kwargs):
    
    model = OverLoCK(
        depth=[2, 2, 3, 2],
        sub_depth=[6, 2],
        embed_dim=[56, 112, 256, 336],
        kernel_size=[17, 15, 13, 7],
        mlp_ratio=[4, 4, 4, 4],
        sub_num_heads=[4, 6],
        sub_mlp_ratio=[3, 3],
        **kwargs
    )

    model.default_cfg = _cfg(crop_pct=0.925)

    if pretrained:
        pretrained = 'https://github.com/LMMMEng/OverLoCK/releases/download/v1/overlock_xt_in1k_224.pth'
        _load_pretrained(model, pretrained)

    return model


@register_model
def overlock_t(pretrained=False, pretrained_cfg=None, **kwargs):
    
    model = OverLoCK(
        depth=[4, 4, 6, 2],
        sub_depth=[12, 2],
        embed_dim=[64, 128, 256, 512],
        kernel_size=[17, 15, 13, 7],
        mlp_ratio=[4, 4, 4, 4],
        sub_num_heads=[4, 8],
        sub_mlp_ratio=[3, 3],
        **kwargs
    )
    
    model.default_cfg = _cfg(crop_pct=0.95)

    if pretrained:
        pretrained = 'https://github.com/LMMMEng/OverLoCK/releases/download/v1/overlock_t_in1k_224.pth'
        _load_pretrained(model, pretrained)

    return model


@register_model
def overlock_s(pretrained=False, pretrained_cfg=None, **kwargs):
    
    model = OverLoCK(
        depth=[6, 6, 8, 3],
        sub_depth=[16, 3],
        embed_dim=[64, 128, 320, 512],
        kernel_size=[17, 15, 13, 7],
        mlp_ratio=[4, 4, 4, 4],
        sub_num_heads=[8, 16],
        sub_mlp_ratio=[3, 3],
        **kwargs
    )

    model.default_cfg = _cfg(crop_pct=0.95)

    if pretrained:
        pretrained = 'https://github.com/LMMMEng/OverLoCK/releases/download/v1/overlock_s_in1k_224.pth'
        _load_pretrained(model, pretrained)

    return model


@register_model
def overlock_b(pretrained=None, pretrained_cfg=None, **kwargs):
    
    model = OverLoCK(
        depth=[8, 8, 10, 4],
        sub_depth=[20, 4],
        embed_dim=[80, 160, 384, 576],
        kernel_size=[17, 15, 13, 7],
        mlp_ratio=[4, 4, 4, 4],
        sub_num_heads=[6, 9],
        sub_mlp_ratio=[3, 3],
        **kwargs
    )
    
    model.default_cfg = _cfg(crop_pct=0.975)

    if pretrained:
        pretrained = 'https://github.com/LMMMEng/OverLoCK/releases/download/v1/overlock_b_in1k_224.pth'
        _load_pretrained(model, pretrained)

    return model


'''
Reparameterized versions of OverLoCK models are given, 
which offer improved efficiency in terms of inference speed and memory consumption.

Note: these variants may come at the cost of lower accuracy *during fine-tuning*, 
when compared to their original counterparts.

More details about model reparameterization can be found at:
https://arxiv.org/abs/2311.15599
'''
@register_model
def overlock_xt_reparam(pretrained=False, pretrained_cfg=None, **kwargs):
    
    model = overlock_xt(deploy=True)
    model.default_cfg = _cfg(crop_pct=0.925)

    if pretrained:
        pretrained = 'https://github.com/LMMMEng/OverLoCK/releases/download/v1/overlock_xt_in1k_224_reparam.pth'
        _load_pretrained(model, pretrained)

    return model


@register_model
def overlock_t_reparam(pretrained=False, pretrained_cfg=None, **kwargs):
    
    model = overlock_t(deploy=True)
    model.default_cfg = _cfg(crop_pct=0.95)

    if pretrained:
        pretrained = 'https://github.com/LMMMEng/OverLoCK/releases/download/v1/overlock_t_in1k_224_reparam.pth'
        _load_pretrained(model, pretrained)

    return model


@register_model
def overlock_s_reparam(pretrained=False, pretrained_cfg=None, **kwargs):
    
    model = overlock_s(deploy=True)
    model.default_cfg = _cfg(crop_pct=0.95)

    if pretrained:
        pretrained = 'https://github.com/LMMMEng/OverLoCK/releases/download/v1/overlock_s_in1k_224_reparam.pth'
    
    return model


@register_model
def overlock_b_reparam(pretrained=False, pretrained_cfg=None, **kwargs):
    
    model = overlock_b(deploy=True)
    model.default_cfg = _cfg(crop_pct=0.975)

    if pretrained:
        pretrained = 'https://github.com/LMMMEng/OverLoCK/releases/download/v1/overlock_b_in1k_224_reparam.pth'
    
    return model


if __name__ == '__main__':

    device = torch.device('cuda')
    model = overlock_xt(pretrained=True).to(device) # load pretrained weights
    model.eval()

    x = torch.randn(1, 3, 224, 224).to(device)
    y = model(x)
    print(y.shape)

    # Reparametrized model, more details can be found at: 
    # https://github.com/AILab-CVC/UniRepLKNet/tree/main
    model = overlock_xt_reparam(pretrained=True).to(device) # load pretrained weights
    model.eval()
    z = model(x)
    print(z.shape)

    # Showing difference between original and reparametrized model
    print((y-z).mean())
