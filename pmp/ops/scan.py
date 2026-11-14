"""Scans, sort and top-k -- the LLM sampling tail plus prefix sums.

Every generate() step that does top-k / top-p sampling runs softmax, sort,
cumsum and topk over one vocab-sized row (128256 for Llama 3). They are tiny
in FLOPs, single-row and therefore launch- and occupancy-bound, and they run
once per token, so their cost adds directly to decode latency.

Also covered:
  #202879  cumulative ops over a size-1 dim now skip the scan kernel entirely
           (a copy); `size1` is that shape.
  cumsum over the outer dim of a 2D tensor is a strided scan, a different
  kernel from the contiguous inner scan.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch

from ..case import Case, SweepConfig

_FLOAT = ("float32", "float16", "bfloat16")
VOCAB = 128256

#: (op, label, shape, callable(x))
SPECS = (
    ("cumsum", "vocab-row", (1, VOCAB), lambda x: torch.cumsum(x, -1)),
    ("cumsum", "4096x4096-inner", (4096, 4096), lambda x: torch.cumsum(x, -1)),
    ("cumsum", "4096x4096-outer", (4096, 4096), lambda x: torch.cumsum(x, 0)),
    ("cumsum", "size1", (65536, 1), lambda x: torch.cumsum(x, -1)),
    ("sort", "vocab-row", (1, VOCAB), lambda x: torch.sort(x, -1, descending=True)),
    ("sort", "batch8-vocab", (8, VOCAB), lambda x: torch.sort(x, -1, descending=True)),
    ("topk", "vocab-k50", (1, VOCAB), lambda x: torch.topk(x, 50, -1)),
    ("topk", "batch8-vocab-k50", (8, VOCAB), lambda x: torch.topk(x, 50, -1)),
)
QUICK = {("cumsum", "vocab-row"), ("cumsum", "size1"), ("sort", "vocab-row"),
         ("topk", "vocab-k50")}


def cases(cfg: SweepConfig) -> Iterator[Case]:
    for op, label, shape, f in SPECS:
        if cfg.quick and (op, label) not in QUICK:
            continue
        for dtype_name in cfg.dtypes:
            if dtype_name not in _FLOAT:
                continue
            dtype = getattr(torch, dtype_name)
            x = torch.empty(shape, dtype=dtype, device="mps").uniform_(-4, 4)
            fn = lambda f=f, x=x: f(x)  # noqa: E731
            try:
                fn()
                torch.mps.synchronize()
            except (RuntimeError, NotImplementedError):
                continue
            es = x.element_size()
            # sort/topk also emit int64 indices.
            idx = 8 * (x.numel() if op == "sort" else (50 * shape[0] if op == "topk" else 0))
            vals = x.numel() * es if op != "topk" else 50 * shape[0] * es
            yield Case(
                group="scan",
                op=op,
                variant=label,
                dtype=dtype_name,
                bound="memory" if x.numel() > 1 << 20 else "launch",
                shape=shape,
                fn=fn,
                bytes_moved=x.numel() * es + vals + idx,
                out_bytes=vals + idx,
                modes=cfg.modes,
                tags={"pr": 202879} if label == "size1" else {},
            )
