# pytorch_metal_perf

MPS operator benchmarks across torch versions, shapes, layouts and dtypes.

The goal is to show whether PyTorch's Metal backend is actually getting faster
release over release, up to the current release candidate — and, just as importantly, to catch the cases where it got
faster on average while getting much slower for somebody.

## Why aggregates lie here

Most of the notable MPS performance work in this window was a migration: an op
moved off MPSGraph onto a hand-written Metal kernel, or onto
MetalPerformancePrimitives. These land with a benchmark table showing a large
win, and a good fraction of them also shipped a regression that a user found
later. A few from the record:

- **#152515** moved `mul` to TensorIterator for 2.8.0. A user bisected a 15–20%
  whole-application slowdown to it (**#168964**) and fixed it locally by
  un-registering `mul_stub` so it fell back to MPSGraph. Their diagnosis: the
  new kernel widens half inputs to fp32 for accuracy they did not need.
- **#189847**: `F.linear` on `[B, 1, K]` — the seq=1 LLM decode shape — ran up
  to **8.5x** slower than the mathematically identical 2D op on bf16/fp16. Cost
  ramped with `B`, then snapped back once `B` crossed ~16. fp32 was unaffected.
- **#185858**: Im2Col lost 12–41% on ordinary conv shapes because 64-bit index
  math, added to fix an overflow, sat in the hot path for every shape that
  never needed it.

None of these would have been caught by benchmarking one shape, one layout and
one dtype, and none of them would have shown up in a mean. So this suite sweeps
the axes those bugs actually lived on, and reports the tail next to the average.

## What the latest sweep found

Sweep of 2.12.1 → 2.13.0 → 2.14.0 → 2.15.0 → **2.16.0 rc2** on an M4 Pro, macOS 27.2.1. [FINDINGS.md](FINDINGS.md) has the
detail and the earlier sweeps; [REPORT.md](REPORT.md) is the generated output.
Each item below was re-confirmed with a standalone script independent of the
harness.

Throughput-mode geomean vs 2.12.1 (selected groups; all 14 in FINDINGS.md):

| group | 2.13.0 | 2.14.0 | 2.15.0 | 2.16.0 rc2 | worst on rc2 |
|---|---:|---:|---:|---:|---:|
| attention | 3.51x | 3.30x | 3.38x | 4.57x | 2.58x |
| reduction | 1.24x | 2.23x | 3.48x | 3.89x | 0.49x |
| binary | 1.06x | 1.24x | 1.28x | 1.78x | 0.58x |
| backward (training) | 1.01x | 0.98x | 1.02x | 1.63x | **0.45x** |
| rnn (LSTM) | 0.99x | 0.98x | 0.99x | 1.69x | 0.88x |
| pool / resample | 0.74x | 0.60x | 0.94x | **2.39x** | 0.70x |
| matmul | 1.00x | 1.05x | 1.09x | 1.04x | 0.77x |
| conv | 1.01x | 0.92x | 0.96x | 0.95x | 0.81x |

1. **`mse_loss` / `smooth_l1_loss` / `huber_loss` forward are 1.7–1.9x slower than
   2.15.0 at 4096², and the 2.16.0 RC still has it.** At the small latent shape
   the PRs were benchmarked on, they are ~4x faster. The Metal port runs an
   elementwise kernel plus a separate reduction, so it moves twice the bytes
   (#201351, #202541, #202542). Main has no fix yet.
2. **`upsample_nearest` 2x was 5.6x slower in 2.14.0 and 2.15.0** (SD UNet
   `[2,1280,16,16]`: 0.30 → 1.66 ms; Flux VAE 1.6x; bilinear 2.0x). It came from
   #186989 and is **fixed in the 2.16.0 RC by #205038**, which is now 9x faster
   than 2.12.1 on that shape.
3. **fp16 `smooth_l1_loss` / `huber_loss` backward return an all-zero gradient**
   for inputs over ~16K elements in every release through 2.15.0. This is a
   correctness bug: `1/numel` is subnormal in fp16 and gets flushed. Fixed in
   the 2.16.0 RC.
4. **`adaptive_avg_pool2d` to 1x1 (every ResNet head) was 14x slower in 2.13.0 and
   2.14.0.** Fixed in 2.15.0 by #198635.

The first sweep's findings re-check cleanly. The strided `max` regression was
fixed in 2.15.0, and the strided `pow` regression that was "unreleased on trunk"
shipped in 2.15.0 at 2.2x and is only partly recovered in the 2.16.0 RC (1.3x). On the cells
both sweeps share, the October 2.14.0 numbers reproduce to a 1.006x geomean,
with 99% of cells within ±15%.

### Failure patterns

Each is a sweep axis, and `regressions/` pins each to the PRs involved.

| | pattern | representative |
|---|---|---|
| **A** | launch overhead traded for kernel throughput — one cached MPSGraph becomes N Metal encoders | #152515 |
| **B** | precision widening: half inputs computed in fp32 | #152515, #189617 |
| **C** | index-width inflation: 64-bit math added for >2³² correctness | #185858, #185664, #188816 |
| **D** | lost specialization on non-dense inputs | #185291, #188483, #187313 |
| **E** | shape-regime cliff at a heuristic threshold | #189847, #186927, #189496 |
| **F** | memory-format assumption (channels_last) | #174241, #192551 |
| **G** | silent extra copy, usually `.contiguous()` on a grad path | #182714, #181951 |
| **H** | hidden CPU↔GPU sync inside the kernel | #195714, #191274 |
| **I** | misaligned storage offset | #195081, #186821 |
| **J** | scalar / broadcast fast-path divergence | #187229, #188560 |

## Method

**Two timing modes, and the gap between them is a signal.**

- `latency` — sync, call, sync. One op at a time, queue drained. What a user
  feels for a single eager op, including per-dispatch cost.
- `throughput` — submit N calls, sync once. The pipelined kernel cost with
  dispatch amortized away. This is the number quoted in "3x faster" PRs.

A large `latency / throughput` ratio means the wall-clock is host-side work or a
hidden sync, not kernel time. That distinction is not cosmetic. The seq=1 decode
bug shows 7.1x in throughput mode and 4.3x in latency mode on 2.9.0 — the
throughput view is the one that matches the 8.5x in the bug report, because the
cost really was in the kernel and latency mode dilutes it with a sync round trip
both paths pay. Elsewhere the ordering inverts: small matmuls on trunk are 10.9x
worse in latency than in throughput, which is pure dispatch overhead and not a
kernel problem at all. Either mode alone misreads one of these.
See [MEASUREMENTS.md](MEASUREMENTS.md).

**Two extremes per op.** `launch`-bound uses a 256×256 tensor, small enough that
per-encoder cost dominates. `memory`-bound uses 4096×4096, far past any cache, so
DRAM bandwidth dominates. Matmul adds a `compute` lane.

**Normalized against measured device peak.** Each environment probes achievable
bandwidth and FLOP/s with plain torch ops, and results carry `pct_peak_bw` /
`pct_peak_flops`. Raw milliseconds do not compare across an M1 and an M4 Pro;
"63% of achievable bandwidth" does. The probe is also a canary — it should not
vary with the torch version, and if it does, the machine changed state mid-sweep.

**Interleaved passes.** Versions run round-robin (v1,v2,v3, v1,v2,v3, …) rather
than one to completion. A laptop under sustained GPU load throttles, so a
version-at-a-time schedule systematically penalises whichever version ran last.
The reported number is a median across passes of each pass's own median.

**The OS build is part of the result identity.** macOS gates which kernel MPS
selects — MetalPerformancePrimitives availability is OS-dependent, MPSGraph
rewrites its own plans between releases, and PyTorch carries `is_macos_or_newer`
branches. A torch 2.9 run captured on macOS 15 against a torch 2.14 run on
macOS 26 measures the OS upgrade at least as much as it measures PyTorch. So
every run records the build (`25G83`, not just `26.6.2`) plus the versions of
Metal, MPS, MPSGraph and MetalPerformancePrimitives, results are filed under a
machine+OS slug, and `analyze.py` refuses to put two OS builds on one axis
unless you pass `--allow-mixed-env`.

> **If you upgrade macOS, re-run the whole matrix.** A partially re-baselined
> series is worse than no series, because the discontinuity looks like a torch
> regression.

## Version window

The default matrix is **2.12.1, 2.13.0, 2.14.0, 2.15.0 and the 2.16.0 release
candidate**.
Releases older than 2.12 are deliberately left out:

- Nobody should be on them for MPS. The 2.9–2.11 history is already recorded in
  the macOS 26.6.2 series under `results/` and in [FINDINGS.md](FINDINGS.md);
  re-measuring it on every OS update buys nothing.
- They cost a third of the sweep time and contribute only crash workarounds
  (2.9.0 aborts the process on fp16 `smooth_l1_loss_backward`, for example).
- The interesting comparisons are the last few releases against the upcoming
  one, which is where the MPSGraph -> Metal migrations land.

Release candidates come from `download.pytorch.org/whl/test/`, which keeps only
the latest RC of each version, so an earlier RC cannot be re-measured later. RC wheels
report the final version number (`2.16.0`), so their results are filed and
labelled `2.16.0rc`, and each run record keeps `torch.version.git_version`. That
hash identifies the RC (rc2 is `cc109da7f09`). Rebuild `.envs/torch-2.16.0rc` to
pick up a newer RC. Pass `--versions ... nightly` for a nightly lane: it is
whatever `download.pytorch.org/whl/nightly/` serves when `.envs/torch-nightly` is
built, filed under the exact dev version. In REPORT.md, nightlies of X sort
before X's RCs, which sort before X itself. Use `--versions 2.9.0 ...` to reach
back further when bisecting an old regression.

## Usage

```bash
# one venv per torch version (~2.5 GB each), built on demand
python tools/sweep.py --setup-only

# full matrix, 3 interleaved passes
python tools/sweep.py

# faster: a representative subset
python tools/sweep.py --quick --passes 2

# one group, one dtype, against the local build only
python tools/sweep.py --versions local --groups matmul --dtypes bfloat16

# analysis (stdlib only — runs in any interpreter, no torch needed)
python tools/analyze.py                                   # text
python tools/analyze.py --format markdown --out REPORT.md
python tools/analyze.py --format json --out reports/data.json
python tools/report.py reports/data.json --out reports/index.html
```

A single environment can also be run directly:

```bash
PYTHONPATH=. python -m pmp.runner --out /tmp/run.jsonl --groups unary binary --quick
```

## Layout

```
pmp/
  harness.py     timing modes, adaptive iteration counts, in-flight budget
  device.py      machine + OS + framework fingerprint, measured device peaks
  layouts.py     tensor layout variants (the lost-fast-path detector)
  case.py        the unit of measurement
  runner.py      one sweep in one torch env -> JSONL
  ops/           one module per group
tools/
  sweep.py       multi-version orchestration, interleaved
  analyze.py     JSONL -> trends + regressions (stdlib only)
  report.py      JSON -> self-contained HTML
  trace_models.py  run real networks, log every aten op -> reports/workloads/*.json
  workloads_md.py  reports/workloads/*.json -> WORKLOADS.md (stdlib only)
regressions/     one file per historical regression, PRs verified against tags
results/<machine+os>/<torch-version>/<timestamp>-p<pass>.jsonl
```

Results are JSONL with two record types: one `run` record per sweep carrying
machine, OS, peaks and torch build, then one `result` per (case, mode). Machine
metadata is written once and joined on `run_id` rather than stamped onto every
row.

## Coverage

Implemented: `overhead`, `unary`, `binary`, `reduction`, `normalization`,
`matmul`, `conv`, `attention`, `copy`, `optimizer`, `backward`, `pool`, `rnn`,
`scan`.

The last four were added for the MPSGraph → Metal migrations that landed between
2.15.0 and the 2.16 nightlies, at shapes from [WORKLOADS.md](WORKLOADS.md) or from
the regimes the PRs themselves called out:

- `backward`: layer_norm, softmax/log_softmax, train-mode batch_norm (dense and
  channels_last), relu/silu/gelu/hardtanh backward, mse/smooth_l1/huber/BCE
  forward and backward, weight_norm, and nn.Linear's two backward GEMMs. This
  includes the narrow-row and few-long-row shapes #203984 fixed.
- `pool`: max_pool2d (including YOLO's stride-1 SPPF), avg/adaptive_avg_pool2d,
  nearest/bilinear upsampling, pixel_(un)shuffle, dense and channels_last.
- `rnn`: nn.LSTM inference and a training step, from streaming (seq 1) to
  bidirectional speech.
- `scan`: cumsum (including the size-1 dim #202879 short-circuits), and sort and
  top-k over a 128K-vocab row (the LLM sampling tail).

`matmul` also gained `addmv` (#202539), and `binary` gained a column-broadcast
`[N,D] * [N,1]` lane next to the existing suffix broadcast (#202744).

`overhead` is the calibration group — ops that do essentially no work, so the
other groups' `launch`-bound numbers can be read against a known floor. On an
M4 Pro that floor is ~170 µs for a sync round trip and ~12 µs per pipelined
encoder, while pure Python dispatch is 0.6 µs. Anything cheaper than the floor
is measuring the floor. See [MEASUREMENTS.md](MEASUREMENTS.md).

Not yet: indexing and gather/scatter, embedding, distributions, conv backward.
Three entries in `regressions/`
(`im2col-64bit-index`, `d2h-nondense-gather`, `inductor-layout-channels-last`)
name cells in groups that do not exist yet and are therefore not detectable
today.

[WORKLOADS.md](WORKLOADS.md) lists the ops, shapes, dtypes and layouts that
popular LLMs, encoders, vision, audio and diffusion models actually execute,
and which of them the suite measures. Regenerate it with
`python tools/trace_models.py && python tools/workloads_md.py`, in an env with
torch, transformers, torchvision and diffusers.

v1 is **eager-only**. The `torch.compile` / MPSInductor lane is not implemented,
so pattern F — of which #192551 is a 4.5–9x example — is currently out of reach.

Backward kernels are measured directly (aten backward ops with saved forward
results), not through autograd, so pattern G (`.contiguous()` inserted on a grad
path) is still only partly covered.
