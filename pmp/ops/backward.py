"""Training: backward kernels, train-mode batch_norm and losses.

Until 2.16 nightlies most of these ran as MPSGraph; between 2.15.0 and
2.16.0.dev they were rewritten as Metal kernels, one PR at a time:

  #203392  layer_norm_backward          #202663  softmax_backward
  #202662  log_softmax_backward         #201361  batch_norm forward (train)
  #201411  batch_norm backward          #202746  weight_norm backward
  #202745  weight_norm forward          #202302  mse_loss_backward
  #201351  mse_loss forward             #201437  binary_cross_entropy forward
  #202630  bce backward                 #202541/#202311  smooth_l1 fwd/bwd
  #202542/#202312  huber fwd/bwd        #200791  hardtanh_backward

That is the shape of every regression in README.md: a migration with a big
geomean that loses on some regime. It already happened once inside this
window: #203984 had to fix layer_norm/weight_norm backward running up to 11x
slower than MPSGraph on narrow rows (4-16 wide) and on a few very long rows.
Both regimes are swept below next to the shapes real training runs.

The aten backward ops are called directly with forward results precomputed,
so only the backward kernel is in the timed region -- not autograd, and not
the forward that would otherwise be re-run every call.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn.functional as F

from ..case import Case, SweepConfig

_FLOAT = ("float32", "float16", "bfloat16")
aten = torch.ops.aten
_OLD_TORCH = tuple(int(p) for p in torch.__version__.split(".")[:2]) < (2, 11)

#: (label, rows, width) for layer_norm backward.
LN_SHAPES = (
    ("bert", 4096, 768),               # bert-base / ViT-B hidden
    ("sdxl-1280", 2048, 1280),         # SDXL UNet transformer blocks
    ("llm-4096", 4096, 4096),
    ("narrow-16", 262144, 16),         # #203984: 1-4 thread threadgroups
    ("few-long", 4, 262144),           # #203984: most of the GPU idle
)
QUICK_LN = ("bert", "narrow-16")

#: (label, rows, width) for softmax / log_softmax backward.
SOFTMAX_SHAPES = (
    ("t5-scores", 4096, 512),          # t5-small [1,8,512,512]
    ("llama-scores", 8192, 256),       # Llama-3.2-1B train attention probs
    ("lmhead-ce", 256, 128256),        # cross-entropy over the Llama-3 vocab
)
QUICK_SOFTMAX = ("t5-scores", "lmhead-ce")

#: (label, N, C, H, W) for train-mode batch_norm, from ResNet-50 train.
BN_SHAPES = (
    ("resnet50-256@56", 8, 256, 56, 56),
    ("resnet50-1024@14", 8, 1024, 14, 14),
)

#: (label, shape) for activation backward and losses.
ELEMWISE_SHAPES = (
    ("resnet50-relu", (8, 256, 56, 56)),     # threshold_backward, resnet50 train
    ("llama1b-mlp", (256, 8192)),            # silu/gelu backward, Llama-1B train
    ("big", (4096, 4096)),
)
QUICK_ELEMWISE = ("llama1b-mlp",)

#: (label, shape) for loss forward/backward.
LOSS_SHAPES = (
    ("sd-latents-b8", (8, 4, 64, 64)),       # diffusion training MSE on latents
    ("big", (4096, 4096)),
)

#: (label, out_ch, in_ch, k, dim) for weight_norm, as HiFi-GAN / EnCodec use it.
WN_SHAPES = (
    ("hifigan-512x512x3", 512, 512, 3, 0),
    ("narrow-rows", 65536, 4, 1, 0),         # #203984 narrow regime
)

#: (label, tokens, K, N) for nn.Linear backward, Llama-3.2-1B train (seq 256).
LINEAR_BWD_SHAPES = (
    ("llama1b-up", 256, 2048, 8192),
    ("llama1b-lmhead", 256, 2048, 128256),
)


def _rand(shape, dtype, lo=-1.0, hi=1.0):
    return torch.empty(shape, dtype=dtype, device="mps").uniform_(lo, hi)


def _ok(fn) -> bool:
    try:
        fn()
        torch.mps.synchronize()
        return True
    except (RuntimeError, NotImplementedError, TypeError):
        return False


def _case(op, variant, dtype_name, shape, fn, nbytes, out_bytes, cfg, prs, flops=0,
          bound="memory", pattern="A/E"):
    return Case(
        group="backward",
        op=op,
        variant=variant,
        dtype=dtype_name,
        bound=bound,
        shape=tuple(shape),
        fn=fn,
        bytes_moved=nbytes,
        flops=flops,
        out_bytes=out_bytes,
        modes=cfg.modes,
        tags={"pattern": pattern, "prs": prs},
    )


def _layer_norm(cfg: SweepConfig, dtype_name: str, dtype) -> Iterator[Case]:
    for label, rows, width in LN_SHAPES:
        if cfg.quick and label not in QUICK_LN:
            continue
        x = _rand((rows, width), dtype)
        w = _rand((width,), dtype, 0.5, 1.5)
        b = torch.zeros(width, dtype=dtype, device="mps")
        g = _rand((rows, width), dtype)
        _, mean, rstd = aten.native_layer_norm(x, [width], w, b, 1e-5)
        fn = (lambda g=g, x=x, m=mean, r=rstd, w=w, b=b, n=width:  # noqa: E731
              aten.native_layer_norm_backward(g, x, [n], m, r, w, b, [True, True, True]))
        if not _ok(fn):
            continue
        es = x.element_size()
        # reads grad + input, writes grad_input; weight/bias grads are tiny.
        yield _case("layer_norm_bwd", label, dtype_name, (rows, width), fn,
                    3 * x.numel() * es, x.numel() * es, cfg, [203392, 203984])


def _softmax(cfg: SweepConfig, dtype_name: str, dtype) -> Iterator[Case]:
    for label, rows, width in SOFTMAX_SHAPES:
        if cfg.quick and label not in QUICK_SOFTMAX:
            continue
        x = _rand((rows, width), dtype, -4, 4)
        g = _rand((rows, width), dtype)
        y = F.softmax(x, -1)
        ly = F.log_softmax(x, -1)
        es = x.element_size()
        for op, out, f, pr in (
            ("softmax_bwd", y, aten._softmax_backward_data, 202663),
            ("log_softmax_bwd", ly, aten._log_softmax_backward_data, 202662),
        ):
            fn = lambda g=g, o=out, f=f, d=dtype: f(g, o, -1, d)  # noqa: E731
            if not _ok(fn):
                continue
            yield _case(op, label, dtype_name, (rows, width), fn,
                        3 * x.numel() * es, x.numel() * es, cfg, [pr])


def _batch_norm(cfg: SweepConfig, dtype_name: str, dtype) -> Iterator[Case]:
    for label, n, c, h, w_ in BN_SHAPES:
        if cfg.quick and label != "resnet50-256@56":
            continue
        for variant in ("dense", "channels_last"):
            mf = torch.channels_last if variant == "channels_last" else torch.contiguous_format
            x = _rand((n, c, h, w_), dtype).to(memory_format=mf)
            g = _rand((n, c, h, w_), dtype).to(memory_format=mf)
            # Running stats and affine params stay fp32 under autocast-style
            # mixed precision; match the input dtype here as plain .half() does.
            wt = _rand((c,), dtype, 0.5, 1.5)
            bias = torch.zeros(c, dtype=dtype, device="mps")
            rm = torch.zeros(c, dtype=dtype, device="mps")
            rv = torch.ones(c, dtype=dtype, device="mps")
            es = x.element_size()
            fwd = (lambda x=x, wt=wt, b=bias, rm=rm, rv=rv:  # noqa: E731
                   F.batch_norm(x, rm, rv, wt, b, training=True, momentum=0.1))
            if _ok(fwd):
                yield _case("batch_norm_train", f"{label}/{variant}", dtype_name,
                            (n, c, h, w_), fwd, 2 * x.numel() * es, x.numel() * es, cfg,
                            [201361], pattern="A/F")
            try:
                _, sm, si = aten.native_batch_norm(x, wt, bias, rm, rv, True, 0.1, 1e-5)[:3]
            except (RuntimeError, NotImplementedError):
                continue
            bwd = (lambda g=g, x=x, wt=wt, rm=rm, rv=rv, sm=sm, si=si:  # noqa: E731
                   aten.native_batch_norm_backward(g, x, wt, rm, rv, sm, si, True, 1e-5,
                                                   [True, True, True]))
            if _ok(bwd):
                yield _case("batch_norm_bwd", f"{label}/{variant}", dtype_name,
                            (n, c, h, w_), bwd, 3 * x.numel() * es, x.numel() * es, cfg,
                            [201411], pattern="A/F")


def _activations(cfg: SweepConfig, dtype_name: str, dtype) -> Iterator[Case]:
    for label, shape in ELEMWISE_SHAPES:
        if cfg.quick and label not in QUICK_ELEMWISE:
            continue
        x = _rand(shape, dtype, -3, 3)
        g = _rand(shape, dtype)
        es = x.element_size()
        ops = {
            "relu_bwd": lambda g=g, x=x: aten.threshold_backward(g, x, 0),
            "silu_bwd": lambda g=g, x=x: aten.silu_backward(g, x),
            "gelu_bwd": lambda g=g, x=x: aten.gelu_backward(g, x),
            "hardtanh_bwd": lambda g=g, x=x: aten.hardtanh_backward(g, x, -1.0, 1.0),
        }
        for op, fn in ops.items():
            if not _ok(fn):
                continue
            yield _case(op, label, dtype_name, shape, fn, 3 * x.numel() * es,
                        x.numel() * es, cfg, [200791, 202381], pattern="A/B")


def _losses(cfg: SweepConfig, dtype_name: str, dtype) -> Iterator[Case]:
    for label, shape in LOSS_SHAPES:
        if cfg.quick and label != "sd-latents-b8":
            continue
        x = _rand(shape, dtype)
        t = _rand(shape, dtype)
        p = _rand(shape, dtype, 0.05, 0.95)        # probabilities for BCE
        tb = (torch.rand(shape, device="mps") > 0.5).to(dtype)
        go = torch.ones((), dtype=dtype, device="mps")   # d(mean loss)
        es = x.element_size()
        mean = 1   # at::Reduction::Mean
        # Default-bound args: these closures outlive this loop iteration.
        ops = {
            "mse_loss": (lambda x=x, t=t: F.mse_loss(x, t), [201351]),
            "mse_loss_bwd": (lambda go=go, x=x, t=t: aten.mse_loss_backward(go, x, t, mean),
                             [202302]),
            "smooth_l1_loss": (lambda x=x, t=t: F.smooth_l1_loss(x, t), [202541]),
            "smooth_l1_loss_bwd": (lambda go=go, x=x, t=t:
                                   aten.smooth_l1_loss_backward(go, x, t, mean, 1.0), [202311]),
            "huber_loss": (lambda x=x, t=t: F.huber_loss(x, t), [202542]),
            "huber_loss_bwd": (lambda go=go, x=x, t=t:
                               aten.huber_loss_backward(go, x, t, mean, 1.0), [202312]),
            "bce": (lambda p=p, tb=tb: F.binary_cross_entropy(p, tb), [201437]),
            "bce_bwd": (lambda go=go, p=p, tb=tb:
                        aten.binary_cross_entropy_backward(go, p, tb, None, mean), [202630]),
        }
        for op, (fn, prs) in ops.items():
            if op == "smooth_l1_loss_bwd" and dtype != torch.float32 and _OLD_TORCH:
                # 2.9.0 aborts the process (MPSGraph LLVM assert, uncatchable)
                # comparing a half tensor against an fp32 beta. Fixed by 2.11.0.
                continue
            if not _ok(fn):
                continue
            is_bwd = op.endswith("_bwd")
            out_bytes = x.numel() * es if is_bwd else es
            yield _case(op, label, dtype_name, shape, fn,
                        2 * x.numel() * es + (out_bytes if is_bwd else 0), out_bytes, cfg, prs)


def _weight_norm(cfg: SweepConfig, dtype_name: str, dtype) -> Iterator[Case]:
    if cfg.quick:
        return
    for label, o, i, k, dim in WN_SHAPES:
        v = _rand((o, i, k), dtype)
        gn = _rand((o, 1, 1), dtype, 0.5, 1.5)
        es = v.element_size()
        fwd = lambda v=v, gn=gn, d=dim: torch._weight_norm_interface(v, gn, d)  # noqa: E731
        if not _ok(fwd):
            continue
        yield _case("weight_norm", label, dtype_name, (o, i, k), fwd, 2 * v.numel() * es,
                    v.numel() * es, cfg, [202745])
        _, norms = fwd()
        gw = _rand((o, i, k), dtype)
        bwd = (lambda gw=gw, v=v, gn=gn, n=norms, d=dim:  # noqa: E731
               aten._weight_norm_interface_backward(gw, v, gn, n, d))
        if _ok(bwd):
            yield _case("weight_norm_bwd", label, dtype_name, (o, i, k), bwd,
                        3 * v.numel() * es, v.numel() * es, cfg, [202746, 203984])


def _linear_bwd(cfg: SweepConfig, dtype_name: str, dtype) -> Iterator[Case]:
    """nn.Linear backward = two GEMMs with a transposed operand each:
    grad_input = g @ W and grad_weight = g^T @ x. The forward lane never sees
    a transposed-A matmul, so this is the only place it is measured."""
    for label, tokens, k, n in LINEAR_BWD_SHAPES:
        if cfg.quick and label != "llama1b-up":
            continue
        x = _rand((tokens, k), dtype)
        w = _rand((n, k), dtype)
        g = _rand((tokens, n), dtype)
        es = x.element_size()
        flops = 2 * tokens * k * n
        yield _case("linear_bwd_input", label, dtype_name, (tokens, k, n),
                    lambda g=g, w=w: torch.mm(g, w), (tokens * n + n * k + tokens * k) * es,
                    tokens * k * es, cfg, [203201], flops=flops, bound="compute", pattern="E")
        yield _case("linear_bwd_weight", label, dtype_name, (tokens, k, n),
                    lambda g=g, x=x: torch.mm(g.t(), x), (tokens * n + n * k + tokens * k) * es,
                    n * k * es, cfg, [203201], flops=flops, bound="compute", pattern="E")


def cases(cfg: SweepConfig) -> Iterator[Case]:
    for dtype_name in cfg.dtypes:
        if dtype_name not in _FLOAT:
            continue
        dtype = getattr(torch, dtype_name)
        yield from _layer_norm(cfg, dtype_name, dtype)
        yield from _softmax(cfg, dtype_name, dtype)
        yield from _batch_norm(cfg, dtype_name, dtype)
        yield from _activations(cfg, dtype_name, dtype)
        yield from _losses(cfg, dtype_name, dtype)
        yield from _weight_norm(cfg, dtype_name, dtype)
        yield from _linear_bwd(cfg, dtype_name, dtype)
