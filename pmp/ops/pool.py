"""Pooling, resampling and pixel shuffle -- the vision glue between convs.

Each of these moved, or was added, between 2.15.0 and the 2.16 nightlies:

  #201756  max_pool2d forward: MPSGraph -> Metal. Stride-1 pooling had been
           left on MPSGraph because the generic Metal kernel was ~8x off
           bandwidth; the PR adds dedicated kernels. YOLO's SPPF block is the
           stride-1 shape users actually run.
  #201724  pixel_shuffle / pixel_unshuffle -> Metal (ESRGAN-class upscalers).
  #201751  adaptive_avg_pool2d for non-divisible sizes; #201754 adds 3D.
  #202012  interpolation kernels' upper-neighbour index fix.

Upsampling is in WORKLOADS.md as `upsample_nearest2d` (every SD/Flux VAE
decoder) and `upsample_bilinear2d` (depth/segmentation preprocessors), both
seen channels_last, so every shape runs dense and channels_last.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn.functional as F

from ..case import Case, SweepConfig

_FLOAT = ("float32", "float16", "bfloat16")

#: (op, label, (N, C, H, W), kwargs, output (H, W) or None to infer)
SPECS = (
    ("max_pool2d", "resnet-stem-k3s2", (8, 64, 112, 112), dict(kernel_size=3, stride=2, padding=1)),
    ("max_pool2d", "yolo-sppf-k5s1", (8, 256, 20, 20), dict(kernel_size=5, stride=1, padding=2)),
    ("max_pool2d", "yolo-sppf-k5s1@80", (1, 256, 80, 80), dict(kernel_size=5, stride=1, padding=2)),
    ("avg_pool2d", "densenet-k2s2", (8, 256, 56, 56), dict(kernel_size=2, stride=2)),
    ("adaptive_avg_pool2d", "resnet-head", (8, 2048, 7, 7), dict(output_size=1)),
    ("adaptive_avg_pool2d", "nondiv-7", (8, 512, 30, 30), dict(output_size=7)),
    ("upsample_nearest", "sd-unet-1280@16", (2, 1280, 16, 16), dict(scale_factor=2)),
    ("upsample_nearest", "flux-vae-256@512", (1, 256, 512, 512), dict(scale_factor=2)),
    ("upsample_bilinear", "zoedepth-128@192x256", (1, 128, 192, 256), dict(scale_factor=2)),
    ("pixel_shuffle", "esrgan-r2", (1, 256, 128, 128), dict(r=2)),
    ("pixel_unshuffle", "esrgan-r2", (1, 64, 256, 256), dict(r=2)),
)
QUICK = {"resnet-stem-k3s2", "yolo-sppf-k5s1", "resnet-head", "sd-unet-1280@16", "esrgan-r2"}


def _fn(op: str, x: torch.Tensor, kw: dict):
    if op == "max_pool2d":
        return lambda x=x: F.max_pool2d(x, **kw)
    if op == "avg_pool2d":
        return lambda x=x: F.avg_pool2d(x, **kw)
    if op == "adaptive_avg_pool2d":
        return lambda x=x: F.adaptive_avg_pool2d(x, kw["output_size"])
    if op == "upsample_nearest":
        return lambda x=x: F.interpolate(x, scale_factor=kw["scale_factor"], mode="nearest")
    if op == "upsample_bilinear":
        return lambda x=x: F.interpolate(x, scale_factor=kw["scale_factor"], mode="bilinear",
                                         align_corners=False)
    if op == "pixel_shuffle":
        return lambda x=x: F.pixel_shuffle(x, kw["r"])
    if op == "pixel_unshuffle":
        return lambda x=x: F.pixel_unshuffle(x, kw["r"])
    raise ValueError(op)


def cases(cfg: SweepConfig) -> Iterator[Case]:
    for op, label, shape, kw in SPECS:
        if cfg.quick and label not in QUICK:
            continue
        for dtype_name in cfg.dtypes:
            if dtype_name not in _FLOAT:
                continue
            dtype = getattr(torch, dtype_name)
            for variant in ("dense", "channels_last"):
                mf = torch.channels_last if variant == "channels_last" else torch.contiguous_format
                x = torch.empty(shape, dtype=dtype, device="mps").uniform_(-1, 1)
                x = x.to(memory_format=mf)
                fn = _fn(op, x, kw)
                try:
                    out = fn()
                    torch.mps.synchronize()
                except (RuntimeError, NotImplementedError):
                    continue
                es = x.element_size()
                out_bytes = out.numel() * es
                yield Case(
                    group="pool",
                    op=op,
                    variant=f"{label}/{variant}",
                    dtype=dtype_name,
                    bound="memory",
                    shape=shape,
                    fn=fn,
                    bytes_moved=x.numel() * es + out_bytes,
                    out_bytes=out_bytes,
                    modes=cfg.modes,
                    tags={"pattern": "A/F", "prs": [201756, 201724, 201751, 202012]},
                )
