"""nn.LSTM, inference and one training step.

LSTM on MPS has a long `module: mps` issue history (wrong results, slow
backward, missing dtypes), and it is still what streaming speech and many
time-series users run. #203032 / #203033 moved the forward and backward from
MPSGraph to Metal for the 2.16 nightlies.

Three regimes, because they stress different things:

  stream-1step  seq 1, batch 1: per-step launch cost -- pattern A territory,
                where one cached MPSGraph can beat N small Metal encoders.
  seq2seq       seq 128, batch 32, 2 layers: the textbook training shape.
  speech-bidir  seq 500, batch 8, 80 mel in, 3 bidirectional layers of 512.

`train` runs forward + autograd.grad of a sum over all parameters, i.e. one
real training step minus the optimizer.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch

from ..case import Case, SweepConfig

_FLOAT = ("float32", "float16", "bfloat16")

#: (label, seq, batch, input, hidden, layers, bidirectional)
SHAPES = (
    ("stream-1step", 1, 1, 256, 512, 1, False),
    ("seq2seq", 128, 32, 256, 512, 2, False),
    ("speech-bidir", 500, 8, 80, 512, 3, True),
)
QUICK = ("stream-1step", "seq2seq")


def _flops(seq, batch, inp, hidden, layers, bidir) -> int:
    dirs = 2 if bidir else 1
    total = 0
    for layer in range(layers):
        lin = inp if layer == 0 else hidden * dirs
        total += dirs * seq * batch * 2 * 4 * hidden * (lin + hidden)
    return total


def cases(cfg: SweepConfig) -> Iterator[Case]:
    for label, seq, batch, inp, hidden, layers, bidir in SHAPES:
        if cfg.quick and label not in QUICK:
            continue
        flops = _flops(seq, batch, inp, hidden, layers, bidir)
        for dtype_name in cfg.dtypes:
            if dtype_name not in _FLOAT:
                continue
            dtype = getattr(torch, dtype_name)
            lstm = torch.nn.LSTM(inp, hidden, layers, bidirectional=bidir).to("mps", dtype)
            x = torch.empty(seq, batch, inp, dtype=dtype, device="mps").uniform_(-1, 1)
            params = tuple(lstm.parameters())
            xg = x.clone().requires_grad_(True)
            es = x.element_size()
            out_bytes = seq * batch * hidden * (2 if bidir else 1) * es
            weight_bytes = sum(p.numel() for p in params) * es

            def infer(m=lstm, x=x):
                with torch.no_grad():
                    return m(x)[0]

            def train(m=lstm, x=xg, ps=params):
                out = m(x)[0]
                return torch.autograd.grad(out.sum(), (x, *ps))

            for op, fn, f in (("lstm", infer, flops), ("lstm_train", train, 3 * flops)):
                try:
                    fn()
                    torch.mps.synchronize()
                except (RuntimeError, NotImplementedError, TypeError):
                    continue
                yield Case(
                    group="rnn",
                    op=op,
                    variant=label,
                    dtype=dtype_name,
                    bound="launch" if label == "stream-1step" else "compute",
                    shape=(seq, batch, inp, hidden, layers),
                    fn=fn,
                    bytes_moved=x.numel() * es + weight_bytes + out_bytes,
                    flops=f,
                    out_bytes=out_bytes + (weight_bytes if op == "lstm_train" else 0),
                    modes=cfg.modes,
                    tags={"pattern": "A", "prs": [203032, 203033]},
                )
