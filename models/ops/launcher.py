"""Low-overhead launcher for the fused Triton kernels (triton 2.3.1).

`kernel[grid](...)` costs 55-190 us of host time per launch in this Triton
version (argument binding, specialization key, options parsing).  Here a kernel
is compiled once (`warmup=True`, no launch) and afterwards launched through the
compiled C launcher, with the whole argument signature cached:

    run = runner(_ln_fwd, grid, args, num_warps=4, **constexprs)   # once per shape
    run(args)                                                      # every call

so a call costs one dict lookup plus the C launch.  The cache key spells out
everything Triton specializes on -- constexpr values, tensor dtypes, the
divisibility / ==1 flags of the integer arguments and the 16-byte alignment of
every pointer -- and the stream is read with `_cuda_getCurrentRawStream`
(0.2 us) instead of `torch.cuda.current_stream()` (7 us).
"""
import torch
import triton

_CACHE = {}
_I32 = 2 ** 31
_RAW_STREAM = getattr(torch._C, '_cuda_getCurrentRawStream', None)
LAUNCHES = [0]          # kernels launched through this funnel (diagnostics only)
_WARNED = [False]


def _arg_key(a):
    if a is None:
        return ("none",)
    if torch.is_tensor(a):
        return (a.dtype, a.data_ptr() & 15 == 0)
    if isinstance(a, bool):
        return ("i1",)
    if isinstance(a, int):
        return ("i32" if -_I32 <= a < _I32 else "i64", a % 16 == 0, a % 8 == 0, a == 1)
    return ("fp32",)


def _entry(jit_fn, grid, args, num_warps, constexprs):
    """Compile once and return the direct-launch entry (or None for the plain path)."""
    cur = torch.cuda.current_device()
    dev = cur
    for a in args:
        if torch.is_tensor(a) and a.is_cuda:
            dev = a.get_device()
            break
    if dev != cur:
        # triton 2.3.1 loads and launches kernels in the *current* device context
        raise RuntimeError(
            f'overlock: the tensors live on cuda:{dev} but the current device is '
            f'cuda:{cur}; call torch.cuda.set_device({dev}) or run under '
            f'torch.cuda.device({dev})')
    key = (jit_fn, tuple(constexprs.items()), grid, num_warps, dev,
           tuple(map(_arg_key, args)))
    ent = _CACHE.get(key)
    if ent is not None:
        return ent
    compiled = jit_fn.run(*args, grid=grid, warmup=True, num_warps=num_warps, **constexprs)
    try:
        compiled._init_handles()
        cd = compiled.cluster_dims
        ent = (compiled.run,
               (grid[0], grid[1], grid[2], compiled.num_warps, compiled.num_ctas,
                cd[0], cd[1], cd[2], compiled.shared),
               compiled.function, compiled, key[4])
    except Exception:                                    # API drift: plain path
        ent = None
        if not _WARNED[0]:
            _WARNED[0] = True
            import warnings
            warnings.warn(
                "overlock: the direct Triton launcher is unavailable on triton "
                f"{triton.__version__} (pin: 2.3.1); using the standard JIT path "
                "(correct, but slower)", RuntimeWarning, stacklevel=3)
    _CACHE[key] = ent
    return ent


def _run(ent, args):
    run, prefix, function, compiled, dev = ent
    LAUNCHES[0] += 1
    stream = _RAW_STREAM(dev) if _RAW_STREAM is not None else torch.cuda.current_stream().cuda_stream
    run(*prefix, stream, function, None, None, compiled, *args)


_PLANS = {}
_FAST = {}


def aligned(t):
    """A 16-byte-aligned version of `t` (clones only misaligned slices).

    Triton specialises on `data_ptr() % 16`; a *contiguous* slice such as
    `torch.split`'s output can still sit at an odd byte offset, and the compiled
    vectorised load would then fault.  The wrappers normalise here instead of
    putting a per-call pointer into the cache key.
    """
    if isinstance(t, torch.Tensor) and (t.data_ptr() & 15):
        return t.clone()
    return t


_I32_MAX = 2 ** 31 - 1


def _sig(args):
    """Plan-key tail: element types of the tensors and the values of the int args.

    Both are stable across calls (pointer values are not - every intermediate is
    freshly allocated), so the cache hits, and both are what Triton specialises on.
    Kept to two attribute reads per tensor: this runs on every launch.
    """
    out = []
    for a in args:
        if a is None:
            out.append(("none",))
        elif isinstance(a, torch.Tensor):
            out.append((a.dtype, a.data_ptr() & 15))
        elif type(a) is int:
            out.append(a)
        else:
            out.append(type(a).__name__)
    return tuple(out)


def plan_for(jit_fn, grid, args, num_warps=4, **constexprs):
    """Cached `runner` keyed on everything Triton specialises on, built cheaply.

    `runner` rebuilds the full launcher key (types, divisibility flags, alignment)
    on every call, which measured ~12 us; this key keeps the parts that actually
    vary -- tensor dtype/alignment, grid, warps and the constexpr values -- at
    ~2 us.
    """
    key = (jit_fn, grid, num_warps, torch.cuda.current_device(),
           tuple(sorted(constexprs.items())), _sig(args))
    p = _PLANS.get(key)
    if p is None:
        for a in args:                  # the int32 element-offset bound, once
            if isinstance(a, torch.Tensor) and a.numel() > _I32_MAX:
                raise RuntimeError(
                    f'overlock: tensor with {a.numel()} elements exceeds the int32 '
                    f'element-offset range of the kernels (2**31-1); split the batch')
        p = _PLANS[key] = runner(jit_fn, grid, args, num_warps=num_warps, **constexprs)
    return p


def _arg_sig(args):
    """Per-argument specialisation signature (dtype, 16B alignment, int flags).

    `_entry` keys on exactly this; `plan_fast` folds it into the plan key so a
    caller that forgets a dtype cannot reuse an fp32 plan with fp16 arguments.
    """
    out = []
    for a in args:
        if a is None:
            out.append(("none",))
        elif isinstance(a, torch.Tensor):
            out.append((a.dtype, a.data_ptr() & 15 == 0))
        elif isinstance(a, bool):
            out.append(("i1",))
        elif isinstance(a, int):
            out.append((a == 1, a % 16 == 0, a % 8 == 0))
        else:
            out.append(type(a).__name__)
    return tuple(out)


def plan_fast(jit_fn, key, grid, args, num_warps=4, **constexprs):
    """Cached direct launcher keyed on a tuple the caller builds itself.

    `plan_for` rebuilds the signature from the tensors on every call (~10 us of
    isinstance/dtype/data_ptr reads and tuple building); the inference path is
    host-bound, so its hot wrappers keep a key that pins the shapes, flags and
    device, and only the argument signature is still checked on every call.
    """
    k = (jit_fn, key, _arg_sig(args))
    p = _FAST.get(k)
    if p is None:
        for a in args:
            if type(a) is torch.Tensor and a.numel() > _I32_MAX:
                raise RuntimeError(
                    f"overlock: tensor with {a.numel()} elements exceeds the int32 "
                    f"element-offset range of the kernels (2**31-1); split the batch")
        grid = tuple(grid) + (1,) * (3 - len(grid))
        ent = _entry(jit_fn, grid, args, num_warps, constexprs)
        if ent is None:
            def p(a, _g=grid, _n=num_warps, _c=constexprs):
                jit_fn[_g](*a, num_warps=_n, **_c)
        else:
            p = lambda a, _e=ent: _run(_e, a)
        _FAST[k] = p
    return p


def runner(jit_fn, grid, args, num_warps=4, **constexprs):
    """A cached callable `run(args)` for this kernel/grid/argument signature."""
    grid = tuple(grid) + (1,) * (3 - len(grid))
    ent = _entry(jit_fn, grid, args, num_warps, constexprs)
    if ent is None:
        def plain(a):
            jit_fn[grid](*a, num_warps=num_warps, **constexprs)
        return plain
    return lambda a: _run(ent, a)


def launch(jit_fn, grid, args, num_warps=4, **constexprs):
    """One-shot launch (compiles on the first call for this signature)."""
    grid = tuple(grid) + (1,) * (3 - len(grid))
    ent = _entry(jit_fn, grid, args, num_warps, constexprs)
    if ent is None:
        jit_fn[grid](*args, num_warps=num_warps, **constexprs)
        return
    try:
        _run(ent, args)
    except Exception:                                    # never launched: fall back
        jit_fn[grid](*args, num_warps=num_warps, **constexprs)
