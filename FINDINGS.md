# Findings

## Sweep 4 — 2.16.0 release candidate, macOS 27.2.1 (2026-12-04)

torch 2.16.0 rc2 from the `test` index (`cc109da7f09`, tag `v2.16.0-rc2`; the
`release/2.16` branch was cut from main on 2026-11-30), interleaved with 2.15.0
as an anchor: 3 passes each, full matrix, same machine and OS build as Sweep 3.
The RC wheel reports itself as `2.16.0`, so its results are filed as
`2.16.0rc`. rc3 has since been tagged; the test index serves only the latest
RC, so rc1 and rc2 can no longer be installed from it. Sweep 3's nightly results
(2.16.0.dev20261114) were removed from `results/` with this sweep. The RC
supersedes them, and they remain in git history (commit `d8f8467`).

**Session drift.** The 2.15.0 anchor passes read 4% faster (throughput
geomean) than the 2.15.0 passes of 2026-11-14, with 92% of cells within ±15%.
REPORT.md takes the median over all six 2.15.0 passes.

Throughput-mode geomean vs 2.12.1, with the worst cell:

| group | 2.15.0 | **2.16.0 rc2** | worst on rc2 |
|---|---:|---:|---:|
| attention | 3.38x | **4.57x** | 2.58x |
| reduction | 3.48x | **3.89x** | 0.49x |
| scan | 2.36x | **2.69x** | 0.94x |
| copy | 2.30x | **2.44x** | 0.87x |
| pool / resample | 0.94x | **2.39x** | 0.70x |
| overhead | 1.75x | **2.35x** | 0.83x |
| unary | 1.54x | **1.92x** | 0.84x |
| binary | 1.28x | **1.78x** | 0.58x |
| rnn | 0.99x | **1.69x** | 0.88x |
| backward | 1.02x | **1.63x** | 0.45x |
| normalization | 1.44x | **1.40x** | 0.67x |
| optimizer | 1.17x | **1.40x** | 0.93x |
| matmul | 1.09x | **1.04x** | 0.77x |
| conv | 0.96x | **0.95x** | 0.81x |

Against 2.15.0 in the same session, the RC is faster in every group but conv,
matmul and normalization, which are flat (within 3–8%). The big steps (attention,
backward, rnn, binary) are the MPSGraph → Metal migrations Sweep 3 saw on the
November nightly. An interleaved re-run of reduction, matmul and normalization
against that nightly put the RC within 3% of it. Pool is the exception, and the
reason is below.

Standalone re-check of every numbered finding (best of 5 × 100 calls, ms):

| finding | 2.12.1 | 2.15.0 | **2.16.0 rc2** |
|---|---:|---:|---:|
| 1. `upsample_nearest` 2x `[2,1280,16,16]` f16 | 0.295 | 1.666 | **0.033** |
| 1. `upsample_nearest` 2x `[1,256,512,512]` bf16 | 4.81 | 7.70 | **3.60** |
| 1. `upsample_bilinear` 2x `[1,128,192,256]` f16 | 0.599 | 1.194 | **0.373** |
| 2. `mse_loss` 4096² f32 | — | 0.587 | **1.141** |
| 2. `mse_loss` 4096² f16 | — | 0.311 | **0.533** |
| 2. `smooth_l1_loss` 4096² f32 | — | 0.583 | **1.126** |
| 3. fp16 `smooth_l1` bwd, nonzero grads / 131072 | — | 0 | **130735** |
| 4. `adaptive_avg_pool2d` `[8,2048,7,7]` → 1 f32 | — | 0.008 | **0.007** |
| `mv` 4096² f16 | 0.527 | 0.166 | **0.137** |
| `pow(x, y.T)` f16 4096² | 0.732 | 1.653 | **0.953** |

- **Finding 1 is fixed in the RC, and the RC is faster than 2.12.1 on every
  upsample shape:** 9x on the SD UNet shape, 1.3x on the Flux VAE, 1.6x on
  bilinear. The fix is **#205038** (*Move upsample nearest/bilinear forward onto
  the plane grid*, 2026-11-17), with #205477 extending it to bicubic, aa and
  linear1d. Its description confirms the cause: #186989's kernel launched one
  thread per output pixel and looped serially over all N×C planes (1024
  threads × 2560 iterations on the SD UNet shape). The bilinear forward had the
  same loop, which is why it regressed in the same release with no commit of
  its own. This is the whole of the `pool` jump in the table above.
- **Finding 2 ships in 2.16.0 unless it is fixed before the final release.**
  `mse_loss`, `smooth_l1_loss` and `huber_loss` forward at 4096² are 1.7–1.9x
  slower than 2.15.0 in every dtype. #201351's own description explains why:
  the Metal forward is "an elementwise kernel followed by a separate
  reduction". That writes a full-size intermediate and reads it back, so it
  moves 2x the bytes of the fused MPSGraph version (128 MB → 256 MB for f32
  4096²), which is exactly the slowdown measured. The PR's benchmarks topped
  out at 4×32×32×32, where launch cost dominates and the port wins 4–9x. Main
  has no fix as of 2026-12-03.
- **Finding 3 (fp16 zero gradients) is fixed in 2.16.0**, so its first fixed
  release will be 2.16.0.
- **Finding 4** stays fixed, and so does `mv`. `pow(x, y.T)` stays at 1.3x
  slower than 2.12.1 (2.2x in 2.15.0).

## Sweep 3 — 2.12.1 → 2.15.0 → nightly, macOS 27.2.1 (2026-11-14)

(The nightly results this section cites were removed from `results/` in Sweep 4
and are no longer in REPORT.md; they are in git history at `d8f8467`.)

(Sweep 2, 2.14.0 vs trunk on macOS 27.0.1 in October, produced data in
`results/` but no separate write-up; it is the baseline for the
reproducibility check below.)

Apple M4 Pro (20 GPU cores), macOS 27.2.1 build 26B131, torch 2.12.1 / 2.13.0 /
2.14.0 / 2.15.0 / 2.16.0.dev20261114 (nightly), full matrix, 3 interleaved
passes, 14 groups, ~4,100 cases × 2 timing modes per version-pass. Peak-probe
drift was 13% on bandwidth (2.15.0 runs read low) and 4% on FLOP/s, so treat
anything under ~1.15x as noise. Every numbered finding was re-confirmed with a
standalone script (median of 9 × 100 calls), independent of the harness.

### Reproducibility

2.14.0 was re-measured against the October sweep on macOS 27.0.1. Over the
1,393 cells both sweeps share: **throughput geomean 1.006x, 99% of cells within
±15%.** Latency mode is noisier across the OS update (76% within ±15%, 91%
within ±25%); the outliers are cells dominated by one sync round trip, which
moves with the OS, not with torch. Standalone re-checks of the three findings
from the first sweep:

| first-sweep finding | 2.12.1 | 2.13.0 | 2.14.0 | 2.15.0 | nightly |
|---|---:|---:|---:|---:|---:|
| 1. `mv` 4096² fp16, ms | 0.527 | 0.720 | 0.162 | 0.161 | 0.134 |
| 2. `max(x[:, ::2])` fp16, ms | 0.294 | 0.293 | **0.504** | 0.279 | 0.278 |
| 3. `pow(x, y.T)` fp16, ms | 0.732 | 0.736 | 0.737 | **1.637** | 0.946 |

Finding 1 still reproduces (2.13.0 slow, fixed in 2.14.0). Finding 2 reproduces
and **was fixed in 2.15.0**. Finding 3 was "unreleased on trunk" in October; it
**shipped in 2.15.0** at 2.2x and is only partly recovered on nightly (1.3x).

### The trend

Throughput-mode geomean vs 2.12.1, with the worst cell, from [REPORT.md](REPORT.md):

| group | 2.13.0 | 2.14.0 | 2.15.0 | nightly | worst on nightly |
|---|---:|---:|---:|---:|---:|
| attention | 3.51x | 3.30x | 3.28x | **4.66x** | 2.62x |
| reduction | 1.24x | 2.23x | 3.37x | **4.27x** | 0.53x |
| scan (cumsum/sort/topk) | 2.37x | 2.33x | 2.37x | 2.81x | 1.08x |
| copy | 0.99x | 2.27x | 2.28x | 2.51x | 0.92x |
| overhead (dispatch floor) | 1.29x | 1.81x | 1.72x | 2.31x | 0.85x |
| unary | 1.40x | 1.57x | 1.53x | 1.97x | 0.87x |
| binary | 1.06x | 1.24x | 1.28x | 1.85x | 0.62x |
| backward (training) | 1.01x | 0.98x | 1.00x | **1.80x** | **0.52x** |
| rnn (LSTM) | 0.99x | 0.98x | 0.98x | **1.71x** | 0.89x |
| normalization | 1.26x | 1.15x | 1.39x | 1.59x | 0.74x |
| optimizer | 0.93x | 0.92x | 1.15x | 1.36x | 0.68x |
| pool / resample | 0.74x | 0.60x | 0.92x | 1.35x | **0.13x** |
| matmul | 1.00x | 1.05x | 1.06x | 1.18x | 0.87x |
| conv | 1.01x | 0.92x | 0.94x | 1.00x | 0.81x |

Nightly is the largest single step in the series, almost entirely from the
MPSGraph → Metal migrations between 2.15.0 and 2.16 (training backward kernels,
LSTM, SDPA, broadcast binary). Conv is the one group that has not moved since
2.12.1. And the pattern from the first sweep holds: the two groups with the
biggest new wins, backward and pool, also carry the worst cells.

### 1. `upsample_nearest` 2x regressed 5.6x in 2.14.0 — still on nightly

| torch | nearest 2x `[2,1280,16,16]` f16 (SD UNet) | nearest 2x `[1,256,512,512]` bf16 (Flux VAE) | bilinear 2x `[1,128,192,256]` f16 (ZoeDepth) |
|---|---:|---:|---:|
| 2.12.1 | 0.295 ms | 4.81 ms | 0.598 ms |
| 2.13.0 | 0.384 ms | 4.75 ms | 0.599 ms |
| 2.14.0 | **1.660 ms** | **7.62 ms** | **1.192 ms** |
| 2.15.0 | 1.660 ms | 7.62 ms | 1.192 ms |
| nightly | 1.659 ms | 7.62 ms | 1.199 ms |

Every SD/SDXL UNet up-block and every SD/Flux/Wan VAE decoder runs this op
(`upsample_nearest2d` in [WORKLOADS.md](WORKLOADS.md)). Dense and channels_last
both regressed. The only nearest-upsample commit in `v2.13.0..v2.14.0` is
**#186989** (*Migrate upsample nearest forward to Metal kernels*), which makes it
the candidate; it has not been bisected. The bilinear regression lands in the
same release with no matching commit, so it is pinned to the release interval
only. **The most user-visible open regression in this sweep.**

### 2. `mse_loss` / `smooth_l1_loss` / `huber_loss` forward 1.7–1.9x slower on nightly — unreleased

| torch | `mse_loss` 4096² f32 | f16 |
|---|---:|---:|
| 2.15.0 | 0.556 ms | 0.293 ms |
| nightly | **1.081 ms** | **0.498 ms** |

All three losses regress by the same ratio in every dtype at the large shape
(`backward/*_loss/big` in REPORT.md: 1.6x half, 1.85x fp32). At the small
`[8,4,64,64]` diffusion-latent shape the same PRs made them **~4x faster**: a
shape-regime crossover (pattern E), where the PR's benchmark sat on the winning
side. Candidates are the forward migrations #201351 (mse), #202541 (smooth_l1)
and #202542 (huber), which all land after 2.15.0. Their backward ports (#202302,
#202311, #202312) are faster at both shapes. The likely cause is the fused
reduction in the new forward kernels scaling worse than the generic `mean`
kernel. Unshipped, so it is the most actionable item here.

### 3. fp16 `smooth_l1_loss` / `huber_loss` backward returns all-zero gradients through 2.15.0

Found while making the new `backward` group run on every version. This is a
correctness bug, not a performance one. With `reduction="mean"`, the
per-element gradient is `1/numel`, which drops below fp16's smallest normal
(6.1e-5) once there are more than ~16K elements. MPS flushes it to zero:

| torch | fp16, 131072 elements: nonzero grad entries |
|---|---:|
| 2.11.0 – 2.15.0 | **0 / 131072** (CPU: 130752) |
| nightly | 130752 / 131072 |

bf16 and `mse_loss` are unaffected. fp16 training with either loss on MPS
silently does not learn. Fixed on nightly by the Metal ports #202311 / #202312,
but no shipped release has the fix. On 2.9.0 the same op in fp16/bf16 aborts the
process instead (an uncatchable MPSGraph LLVM assert), which is why the
`backward` group skips that case there.

### 4. `adaptive_avg_pool2d` to 1x1 was 14x slower in 2.13.0 – 2.14.0, fixed in 2.15.0

| torch | `[8,2048,7,7]` → 1 f32 (ResNet-50 head) |
|---|---:|
| 2.12.1 | 0.034 ms |
| 2.13.0 | **0.478 ms** |
| 2.14.0 | **0.478 ms** |
| 2.15.0 | 0.009 ms |
| nightly | 0.007 ms |

Global average pooling to 1x1 is `input.mean({-1, -2}, keepdim=True)`
(`AdaptiveAveragePooling.cpp`), so the regression belongs to `mean`, not to pooling.
#180709 moved sum/nansum/mean to Metal kernels in 2.13.0. Their fast paths cover
only a single inner dim, a single outer dim, or a full reduction. A reduction
over two dims, even adjacent contiguous ones, took the general kernel, which
computes an offset for every input element. Standalone check, fp32
`[8,2048,7,7]`, ms per call:

| | 2.12.1 | 2.13.0 | 2.14.0 | 2.15.0 | nightly |
|---|---:|---:|---:|---:|---:|
| `adaptive_avg_pool2d(x, 1)` | 0.213 | 0.703 | 0.594 | 0.026 | 0.057 |
| `x.mean((-1, -2))` | 0.184 | 0.689 | 0.591 | 0.026 | 0.056 |
| `x.sum((-1, -2))` | 0.198 | 0.683 | 0.598 | 0.025 | 0.066 |
| same data as `[16384, 49]`, `.mean(-1)` | 0.143 | 0.271 | 0.062 | 0.025 | 0.052 |
| `x.amax((-1, -2))` | 0.071 | 1.964 | 1.031 | 0.024 | 0.048 |

On 2.14.0 the same data reduced over one flattened dim is 10x faster than
over two dims. `amax`, which moved to Metal in the same series (#180752), has the
same problem and is worse. The fix is #198635 ("Improve adjacent dim
reduction", in 2.15.0). It merges adjacent reduced dims so they take the
single-dim fast paths, and was prompted by kornia/kornia#4522. #197397, from
the same report, routes reductions over size-1 dims to the inner kernel.
Shipped in two releases, now fixed. Nightly is ~2x slower than 2.15.0 on this
shape (0.026 → 0.057 ms); at these sizes that may be dispatch overhead and is
not confirmed. Recorded because the `reduction` group's geomean in those
releases (1.24x, 2.23x) gave no hint of it: the group has no two-dim reductions.

### Also visible, not separately confirmed

- `lt` on a transposed operand regressed 2x in 2.13.0 (fp32 0.64 → 1.25 ms),
  partly recovered on nightly (1.04 ms).
- `amin` over strided views regressed 1.6–1.9x in 2.13.0 and has not recovered.
- The new column-broadcast lane (`[N,D] * [N,1]`) shows `pow` 2.4x slower in
  2.15.0, the same release and cause as first-sweep finding 3, and recovered on
  nightly (#202744).

### Caveats

- One machine, one OS build. Bisection to a PR was not done for any finding
  above; the PRs named are the only commits in the release interval that touch
  the op, which makes them candidates, not causes.
- 2.15.0's runs read 13% low on the bandwidth probe. The confirmations above
  were re-run standalone, and show the same ratios.

---

## Sweep 1 — 2.9.0 → trunk, macOS 26.6.2 (2026-09-18)

Apple M4 Pro (20 GPU cores), macOS 26.6.2 build 25G83, torch 2.9.0 / 2.11.0 /
2.13.0 / 2.14.0 / 2.15.0a0+git9a7fba2, 3 interleaved passes, `--quick` subset
(372 cases × 2 timing modes per version-pass).

Peak-probe drift across the sweep was 10% on bandwidth and 3–4% on FLOP/s, so
treat anything under ~1.15x as noise. Every finding below is well outside that
and was re-confirmed with a standalone script, independent of the harness.

### The trend

Throughput-mode geomean vs 2.9.0:

| group | 2.11.0 | 2.13.0 | 2.14.0 | trunk |
|---|---:|---:|---:|---:|
| reduction | 1.01x | 1.39x | **1.99x** | 2.07x |
| unary | 1.06x | 1.26x | 1.21x | 1.19x |
| overhead (dispatch floor) | 0.96x | 1.15x | 1.52x | 1.46x |
| normalization | 1.00x | 1.10x | 1.10x | 1.15x |
| binary | 1.21x | 1.14x | 1.10x | 1.14x |
| matmul | 1.01x | 0.90x | 1.09x | 1.09x |

Reductions doubled at 2.14.0, exactly where the #191097–#191104 series landed
(verified against the `v2.14.0` tag). The dispatch floor itself improved 1.5x,
which lifts every small-tensor op regardless of kernel quality.

Now the `worst` column for that same doubled reduction group: **0.49x**. That
gap is the entire reason this repo exists.

### 1. `torch.mv` on fp16 was 4.3x slower in 2.13.0 — and only in 2.13.0

Independent confirmation, median of 9 × 100 calls:

| torch | mv 4096×4096 fp16 | mv 11008×4096 fp16 | fp32 control |
|---|---:|---:|---:|
| 2.11.0 | 0.170 ms | 0.403 ms | 0.311 / 0.771 ms |
| 2.13.0 | **0.733 ms** | **1.813 ms** | 0.315 / 0.778 ms |
| 2.14.0 | 0.166 ms | 0.382 ms | 0.311 / 0.755 ms |

fp32 is flat across all three, so this is half-precision only.

2.13.0 explains itself — it emits:

> `UserWarning: MPS mm implementation has a known issue with this shape, dtype
> and slice. Dispatching to metal implementation instead. This may impact
> performance.` — `LinearAlgebra.mm`

The guard is the LORADOWN GEMV padding-overflow workaround for #178056: fp16,
`self.size(0) <= 16 || other.size(1) <= 16`, unit strides. A matrix-vector
product has `other.size(1) == 1`, so **every fp16 GEMV takes it**. In 2.13.0 the
metal fallback was ~4.3x slower than the MPSGraph path it replaced; by 2.14.0
the dedicated GEMV kernels (#186927) made the fallback fast, so the same guard
now costs nothing.

The correctness fix was right. The cost of the fallback it selected was not
measured at the time, and one release shipped with fp16 decode GEMV 4.3x slow.

### 2. `max` over a strided view regressed 2.0x at 2.14.0 — still present on trunk

| torch | `max` on `x[:, ::2]` fp16 | `max` on dense fp16 |
|---|---:|---:|
| 2.11.0 | 0.288 ms | 0.157 ms |
| 2.13.0 | 0.289 ms | 0.164 ms |
| 2.14.0 | **0.582 ms** | 0.145 ms |
| trunk | **0.576 ms** | 0.147 ms |

The dense path is untouched — slightly better, in fact. Only the non-dense path
regressed, and it landed in the same release that doubled the reduction group's
geomean. Strided `max` is now **3.9x** the cost of dense over the same number of
elements.

This is pattern D exactly: a rewrite optimises the dense case and the general
case falls back to something worse. It is the single clearest live example of
why the geomean cannot be the only number reported, and unlike finding 1 it has
not been fixed.

### 3. `pow` on strided views regressed 1.6x on trunk, unreleased

| torch | `pow` on `x[:, ::2]` fp16 | bf16 |
|---|---:|---:|
| 2.14.0 | 0.740 ms | 0.742 ms |
| trunk | **1.173 ms** | **1.162 ms** |

Also visible at the launch-bound shape (`pow` with a scalar, fp32: 0.006 →
0.009 ms). Between 2.14.0 and `2.15.0a0+git9a7fba2` only.

This one has not shipped yet, which makes it the most actionable of the three.

### Caveats

- One machine, one OS build, one `--quick` sweep of three passes. Findings 1–3
  were re-confirmed with a standalone script but not on a second machine.
- `--quick` samples a subset of ops and layouts; the full sweep is ~3.8x larger
  and may surface more.
- Bisection to a specific PR was only done for finding 1, and there only because
  torch named its own guard in a warning. Findings 2 and 3 are pinned to a
  release interval, not to a commit.
