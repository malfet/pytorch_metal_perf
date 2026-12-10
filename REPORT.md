# pytorch_metal_perf

**Machine:** Apple M4 Pro / Apple M4 Pro (20 GPU cores)
**OS:** macOS 27.2.1 build 26B131
**MetalPerformancePrimitives:** 130.1.4
**Baseline:** torch 2.12.1

## Measured device peaks (sanity check -- should not vary with torch)

| torch | bandwidth GB/s | fp32 GFLOP/s | fp16 GFLOP/s |
|---|---:|---:|---:|
| 2.12.1 | 225 | 6747 | 7467 |
| 2.13.0 | 223 | 6761 | 7473 |
| 2.14.0 | 213 | 6526 | 7465 |
| 2.15.0 | 195 | 6497 | 7161 |
| 2.16.0rc | 215 | 6592 | 7449 |

> **Note.** Peak probe varied by 13% (bandwidth_gbps), 4% (gflops_fp16), 4% (gflops_fp32) across versions. That exceeds 5%: the GPU was throttling, so differences below roughly this magnitude are drift, not torch. Raise --cooldown or --passes and re-run.

## Speedup vs torch 2.12.1 (higher is better)

### latency

| group | stat | 2.12.1 | 2.13.0 | 2.14.0 | 2.15.0 | 2.16.0rc |
|---|---|---:|---:|---:|---:|---:|
| attention (n=48) | geomean | 1.00x | 2.50x | 2.36x | 2.43x | 3.25x |
|  | p10 | 1.00x | 1.01x | 0.98x | 0.98x | 2.39x |
|  | worst | 1.00x | 0.98x | 0.95x | 0.96x | 2.28x |
| backward (n=159) | geomean | 1.00x | 1.07x | 1.13x | 1.14x | 1.49x |
|  | p10 | 1.00x | 0.94x | 0.95x | 0.97x | 0.95x |
|  | worst | 1.00x | 0.32x | 0.30x | 0.52x | 0.54x |
| binary (n=408) | geomean | 1.00x | 0.99x | 1.21x | 1.16x | 1.36x |
|  | p10 | 1.00x | 0.94x | 1.00x | 0.98x | 0.97x |
|  | worst | 1.00x | 0.25x | 0.29x | 0.29x | 0.77x |
| conv (n=69) | geomean | 1.00x | 1.08x | 1.05x | 1.05x | 1.08x |
|  | p10 | 1.00x | 0.97x | 0.92x | 0.92x | 0.96x |
|  | worst | 1.00x | 0.94x | 0.73x | 0.62x | 0.91x |
| copy (n=39) | geomean | 1.00x | 0.97x | 1.27x | 1.28x | 1.33x |
|  | p10 | 1.00x | 0.78x | 1.00x | 1.06x | 1.02x |
|  | worst | 1.00x | 0.69x | 0.86x | 0.86x | 0.92x |
| matmul (n=114) | geomean | 1.00x | 1.12x | 1.21x | 1.15x | 1.18x |
|  | p10 | 1.00x | 0.99x | 0.94x | 0.92x | 0.90x |
|  | worst | 1.00x | 0.74x | 0.30x | 0.31x | 0.29x |
| normalization (n=114) | geomean | 1.00x | 1.28x | 1.41x | 1.53x | 1.61x |
|  | p10 | 1.00x | 0.98x | 0.99x | 0.97x | 0.97x |
|  | worst | 1.00x | 0.35x | 0.95x | 0.90x | 0.90x |
| optimizer (n=18) | geomean | 1.00x | 0.94x | 0.91x | 1.17x | 1.36x |
|  | p10 | 1.00x | 0.75x | 0.70x | 0.76x | 0.95x |
|  | worst | 1.00x | 0.68x | 0.67x | 0.68x | 0.95x |
| overhead (n=7) | geomean | 1.00x | 1.04x | 1.22x | 1.15x | 1.20x |
|  | p10 | 1.00x | 0.94x | 1.01x | 0.93x | 0.94x |
|  | worst | 1.00x | 0.89x | 0.92x | 0.86x | 0.86x |
| pool (n=60) | geomean | 1.00x | 0.90x | 0.83x | 0.99x | 1.96x |
|  | p10 | 1.00x | 0.88x | 0.23x | 0.33x | 1.04x |
|  | worst | 1.00x | 0.21x | 0.18x | 0.18x | 0.96x |
| reduction (n=528) | geomean | 1.00x | 1.09x | 1.84x | 2.34x | 2.61x |
|  | p10 | 1.00x | 0.41x | 1.07x | 1.08x | 1.07x |
|  | worst | 1.00x | 0.04x | 0.40x | 0.70x | 0.73x |
| rnn (n=18) | geomean | 1.00x | 0.98x | 1.00x | 1.02x | 1.70x |
|  | p10 | 1.00x | 0.97x | 0.95x | 0.96x | 1.03x |
|  | worst | 1.00x | 0.41x | 0.43x | 0.43x | 0.88x |
| scan (n=24) | geomean | 1.00x | 1.69x | 1.68x | 1.67x | 1.74x |
|  | p10 | 1.00x | 1.09x | 1.10x | 1.07x | 1.12x |
|  | worst | 1.00x | 1.02x | 1.04x | 1.05x | 1.06x |
| unary (n=420) | geomean | 1.00x | 1.18x | 1.38x | 1.34x | 1.43x |
|  | p10 | 1.00x | 0.98x | 1.03x | 1.01x | 1.04x |
|  | worst | 1.00x | 0.28x | 0.66x | 0.67x | 0.93x |

### throughput

| group | stat | 2.12.1 | 2.13.0 | 2.14.0 | 2.15.0 | 2.16.0rc |
|---|---|---:|---:|---:|---:|---:|
| attention (n=48) | geomean | 1.00x | 3.51x | 3.30x | 3.38x | 4.57x |
|  | p10 | 1.00x | 1.02x | 0.97x | 0.99x | 2.82x |
|  | worst | 1.00x | 0.99x | 0.94x | 0.97x | 2.58x |
| backward (n=159) | geomean | 1.00x | 1.01x | 0.98x | 1.02x | 1.63x |
|  | p10 | 1.00x | 0.95x | 0.94x | 0.96x | 0.86x |
|  | worst | 1.00x | 0.92x | 0.88x | 0.85x | 0.45x |
| binary (n=408) | geomean | 1.00x | 1.06x | 1.24x | 1.28x | 1.78x |
|  | p10 | 1.00x | 0.96x | 0.94x | 0.93x | 0.90x |
|  | worst | 1.00x | 0.19x | 0.20x | 0.20x | 0.58x |
| conv (n=69) | geomean | 1.00x | 1.01x | 0.92x | 0.96x | 0.95x |
|  | p10 | 1.00x | 0.99x | 0.88x | 0.89x | 0.91x |
|  | worst | 1.00x | 0.98x | 0.68x | 0.71x | 0.81x |
| copy (n=39) | geomean | 1.00x | 0.99x | 2.27x | 2.30x | 2.44x |
|  | p10 | 1.00x | 0.57x | 1.01x | 1.03x | 0.96x |
|  | worst | 1.00x | 0.55x | 0.80x | 0.81x | 0.87x |
| matmul (n=114) | geomean | 1.00x | 1.00x | 1.05x | 1.09x | 1.04x |
|  | p10 | 1.00x | 0.98x | 0.89x | 0.92x | 0.85x |
|  | worst | 1.00x | 0.71x | 0.77x | 0.86x | 0.77x |
| normalization (n=114) | geomean | 1.00x | 1.26x | 1.15x | 1.44x | 1.40x |
|  | p10 | 1.00x | 0.94x | 0.80x | 0.85x | 0.76x |
|  | worst | 1.00x | 0.87x | 0.72x | 0.70x | 0.67x |
| optimizer (n=18) | geomean | 1.00x | 0.93x | 0.92x | 1.17x | 1.40x |
|  | p10 | 1.00x | 0.73x | 0.73x | 0.73x | 0.95x |
|  | worst | 1.00x | 0.68x | 0.67x | 0.68x | 0.93x |
| overhead (n=7) | geomean | 1.00x | 1.29x | 1.81x | 1.75x | 2.35x |
|  | p10 | 1.00x | 0.98x | 0.97x | 0.88x | 1.01x |
|  | worst | 1.00x | 0.96x | 0.86x | 0.84x | 0.83x |
| pool (n=60) | geomean | 1.00x | 0.74x | 0.60x | 0.94x | 2.39x |
|  | p10 | 1.00x | 0.77x | 0.12x | 0.24x | 0.89x |
|  | worst | 1.00x | 0.05x | 0.05x | 0.13x | 0.70x |
| reduction (n=528) | geomean | 1.00x | 1.24x | 2.23x | 3.48x | 3.89x |
|  | p10 | 1.00x | 0.33x | 0.97x | 1.05x | 0.98x |
|  | worst | 1.00x | 0.02x | 0.30x | 0.53x | 0.49x |
| rnn (n=18) | geomean | 1.00x | 0.99x | 0.98x | 0.99x | 1.69x |
|  | p10 | 1.00x | 0.97x | 0.95x | 0.96x | 1.01x |
|  | worst | 1.00x | 0.96x | 0.93x | 0.96x | 0.88x |
| scan (n=24) | geomean | 1.00x | 2.37x | 2.33x | 2.36x | 2.69x |
|  | p10 | 1.00x | 1.12x | 1.10x | 1.13x | 1.06x |
|  | worst | 1.00x | 1.02x | 1.02x | 1.04x | 0.94x |
| unary (n=420) | geomean | 1.00x | 1.40x | 1.57x | 1.54x | 1.92x |
|  | p10 | 1.00x | 0.97x | 0.94x | 0.93x | 0.92x |
|  | worst | 1.00x | 0.21x | 0.61x | 0.60x | 0.84x |

## Regressions vs previous version

| slowdown | from | to | group | op | variant | dtype | bound | mode | before ms | after ms |
|---:|---|---|---|---|---|---|---|---|---:|---:|
| **56.61x** | 2.12.1 | 2.13.0 | reduction | argmax | wide/inner | float16 | memory | throughput | 0.124 | 7.044 |
| **47.77x** | 2.12.1 | 2.13.0 | reduction | argmax | wide/inner | float32 | memory | throughput | 0.196 | 9.378 |
| **31.75x** | 2.12.1 | 2.13.0 | reduction | amin | narrow/outer | bfloat16 | memory | throughput | 0.078 | 2.479 |
| **27.94x** | 2.12.1 | 2.13.0 | reduction | argmax | wide/inner | float32 | memory | latency | 0.340 | 9.514 |
| **25.92x** | 2.12.1 | 2.13.0 | reduction | argmax | wide/inner | float16 | memory | latency | 0.276 | 7.161 |
| **21.88x** | 2.12.1 | 2.13.0 | reduction | argmax | wide/inner | bfloat16 | memory | throughput | 0.389 | 8.509 |
| **21.59x** | 2.12.1 | 2.13.0 | reduction | amin | narrow/outer | float16 | memory | throughput | 0.079 | 1.705 |
| **20.19x** | 2.12.1 | 2.13.0 | reduction | sum | narrow/outer | bfloat16 | memory | throughput | 0.077 | 1.553 |
| **19.82x** | 2.12.1 | 2.13.0 | reduction | mean | narrow/outer | float16 | memory | throughput | 0.077 | 1.520 |
| **19.56x** | 2.12.1 | 2.13.0 | reduction | mean | narrow/outer | bfloat16 | memory | throughput | 0.076 | 1.482 |
| **19.43x** | 2.12.1 | 2.13.0 | reduction | sum | narrow/outer | float16 | memory | throughput | 0.076 | 1.477 |
| **18.26x** | 2.12.1 | 2.13.0 | pool | adaptive_avg_pool2d | resnet-head/dense | float32 | memory | throughput | 0.027 | 0.486 |
| **17.33x** | 2.12.1 | 2.13.0 | pool | adaptive_avg_pool2d | resnet-head/channels_last | float32 | memory | throughput | 0.029 | 0.495 |
| **17.10x** | 2.12.1 | 2.13.0 | pool | adaptive_avg_pool2d | resnet-head/channels_last | float16 | memory | throughput | 0.028 | 0.487 |
| **17.05x** | 2.12.1 | 2.13.0 | reduction | amin | wide/inner | bfloat16 | memory | throughput | 0.070 | 1.199 |
| **16.66x** | 2.12.1 | 2.13.0 | pool | adaptive_avg_pool2d | resnet-head/dense | bfloat16 | memory | throughput | 0.031 | 0.508 |
| **16.10x** | 2.12.1 | 2.13.0 | pool | adaptive_avg_pool2d | resnet-head/channels_last | bfloat16 | memory | throughput | 0.030 | 0.480 |
| **15.85x** | 2.12.1 | 2.13.0 | reduction | argmax | wide/inner | bfloat16 | memory | latency | 0.544 | 8.619 |
| **15.59x** | 2.12.1 | 2.13.0 | pool | adaptive_avg_pool2d | resnet-head/dense | float16 | memory | throughput | 0.031 | 0.480 |
| **15.33x** | 2.12.1 | 2.13.0 | reduction | amin | narrow/outer | float32 | memory | throughput | 0.143 | 2.185 |
| **15.18x** | 2.12.1 | 2.13.0 | reduction | amin | wide/inner | float16 | memory | throughput | 0.067 | 1.023 |
| **15.15x** | 2.12.1 | 2.13.0 | reduction | sum | wide/inner | bfloat16 | memory | throughput | 0.063 | 0.957 |
| **14.87x** | 2.12.1 | 2.13.0 | reduction | sum | narrow/outer | float32 | memory | throughput | 0.142 | 2.108 |
| **14.36x** | 2.12.1 | 2.13.0 | reduction | sum | wide/inner | float16 | memory | throughput | 0.066 | 0.951 |
| **14.00x** | 2.12.1 | 2.13.0 | reduction | mean | narrow/outer | float32 | memory | throughput | 0.151 | 2.120 |
| **13.95x** | 2.12.1 | 2.13.0 | reduction | mean | wide/inner | float16 | memory | throughput | 0.076 | 1.057 |
| **13.11x** | 2.12.1 | 2.13.0 | reduction | mean | wide/inner | bfloat16 | memory | throughput | 0.071 | 0.937 |
| **11.91x** | 2.12.1 | 2.13.0 | reduction | amin | narrow/outer | bfloat16 | memory | latency | 0.223 | 2.654 |
| **8.92x** | 2.12.1 | 2.13.0 | reduction | amin | wide/inner | float32 | memory | throughput | 0.156 | 1.396 |
| **8.11x** | 2.12.1 | 2.13.0 | reduction | mean | narrow/outer | float32 | memory | latency | 0.282 | 2.286 |
| **8.08x** | 2.12.1 | 2.13.0 | reduction | mean | wide/inner | float32 | memory | throughput | 0.158 | 1.276 |
| **8.06x** | 2.12.1 | 2.13.0 | reduction | sum | wide/inner | float32 | memory | throughput | 0.159 | 1.278 |
| **8.03x** | 2.12.1 | 2.13.0 | reduction | amin | narrow/outer | float16 | memory | latency | 0.235 | 1.890 |
| **7.98x** | 2.12.1 | 2.13.0 | reduction | amin | narrow/outer | float32 | memory | latency | 0.290 | 2.311 |
| **7.96x** | 2.13.0 | 2.14.0 | pool | upsample_nearest | sd-unet-1280@16/dense | float32 | memory | throughput | 0.218 | 1.733 |
| **7.88x** | 2.13.0 | 2.14.0 | pool | upsample_nearest | sd-unet-1280@16/dense | float16 | memory | throughput | 0.214 | 1.683 |
| **7.70x** | 2.12.1 | 2.13.0 | reduction | amin | narrow/inner | bfloat16 | memory | throughput | 0.115 | 0.883 |
| **7.69x** | 2.12.1 | 2.13.0 | reduction | mean | narrow/outer | bfloat16 | memory | latency | 0.216 | 1.657 |
| **7.65x** | 2.12.1 | 2.13.0 | reduction | mean | narrow/outer | float16 | memory | latency | 0.215 | 1.645 |
| **7.62x** | 2.12.1 | 2.13.0 | reduction | sum | narrow/outer | bfloat16 | memory | latency | 0.226 | 1.724 |

## Dispatch-bound cells (latency >= 3x pipelined cost, torch 2.16.0rc)

Host-side overhead or a hidden sync, not kernel time. Invisible to a throughput-only benchmark.

| ratio | group | op | variant | dtype | bound | latency ms | pipelined ms |
|---:|---|---|---|---|---|---:|---:|
| 79.8x | overhead | neg_32x32 | floor | float32 | launch | 0.111 | 0.001 |
| 76.3x | overhead | add_1elem | floor | float32 | launch | 0.111 | 0.001 |
| 74.1x | unary | abs | dense | bfloat16 | launch | 0.132 | 0.002 |
| 68.3x | unary | sqrt | transposed | float16 | launch | 0.120 | 0.002 |
| 67.0x | overhead | neg_1elem | floor | float32 | launch | 0.123 | 0.002 |
| 66.9x | unary | isnan | transposed | float16 | launch | 0.116 | 0.002 |
| 66.8x | unary | abs | dense | float16 | launch | 0.114 | 0.002 |
| 66.4x | unary | sqrt | dense | float16 | launch | 0.115 | 0.002 |
| 65.8x | unary | sqrt | dense | bfloat16 | launch | 0.115 | 0.002 |
| 65.5x | unary | sqrt | transposed | bfloat16 | launch | 0.114 | 0.002 |
| 65.2x | unary | isnan | dense | float16 | launch | 0.113 | 0.002 |
| 65.1x | unary | rsqrt | dense | float16 | launch | 0.118 | 0.002 |
| 64.7x | unary | neg | transposed | bfloat16 | launch | 0.114 | 0.002 |
| 64.6x | unary | isnan | dense | bfloat16 | launch | 0.112 | 0.002 |
| 64.3x | unary | rsqrt | transposed | float16 | launch | 0.117 | 0.002 |
| 64.3x | unary | isnan | dense | float32 | launch | 0.113 | 0.002 |
| 64.2x | binary | add | transp-transp | float16 | launch | 0.118 | 0.002 |
| 63.8x | binary | add | dense-dense | float16 | launch | 0.116 | 0.002 |
| 63.4x | unary | hardswish | dense | float16 | launch | 0.124 | 0.002 |
| 63.3x | binary | lt | dense-dense | bfloat16 | launch | 0.111 | 0.002 |
| 63.3x | unary | abs | transposed | bfloat16 | launch | 0.112 | 0.002 |
| 63.2x | binary | lt | transp-transp | bfloat16 | launch | 0.111 | 0.002 |
| 62.7x | unary | isnan | transposed | float32 | launch | 0.111 | 0.002 |
| 62.5x | unary | abs | transposed | float16 | launch | 0.110 | 0.002 |
| 62.3x | unary | isnan | transposed | bfloat16 | launch | 0.108 | 0.002 |
