<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
    <img alt="tiler" src="assets/logo.svg" width="520" />
  </picture>
</p>

<p align="center">
  <strong>Zero-dependency Flash-style online loop tiler, operator fusion engine, and exact set-associative L1/L2/DRAM cache + Roofline simulator written 100% in <a href="https://github.com/anomalyco/blood">Blood</a>.</strong>
</p>

<p align="center">
  <a href="https://github.com/Uhudsavasindankacanokcu2/tiler/actions/workflows/ci.yml"><img src="https://github.com/Uhudsavasindankacanokcu2/tiler/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/language-Blood%20v0.0.26-e11d48.svg" alt="Blood v0.0.26" />
  <img src="https://img.shields.io/badge/binary-360%20KB-10b981.svg" alt="360 KB native binary" />
</p>

---

Naive compute loops spend 90% of their time stalled on DRAM and L1/L2 cache misses rather than executing FLOPs. `tiler` simulates an exact set-associative LRU cache hierarchy (L1d + L2 + 64B cache lines + DRAM traffic) in pure Blood, sweeps tile sizes (`8`, `16`, `32`) across 6 memory-bound ML/HPC/PDE kernels (including online tiled **FlashAttention**, cache-blocked **GEMM**, register-fused **MLP**, blocked **Transpose**, Welford single-pass **LayerNorm**, and 2D **Jacobi Stencil**), verifies exact numerical equivalence (`max_rel_err < 1e-6`), benchmarks live CPU execution with `std.perf.now_ns()`, and emits **Blood**, **Rust**, **C99**, **WGSL**, **JSON**, or **SVG** Roofline scorecards.

<p align="center">
  <img src="assets/roofline-scorecard.svg" alt="tiler roofline and DRAM traffic scorecard" width="760" />
</p>

## Why Blood

- **Pure simulation and kernel core (`needs {}`)**: `cache.blood`, `kernels.blood`, `autotune.blood`, and `emit.blood` declare zero side effects. Only `main.blood` provides `std.sys.Host`.
- **Zero-allocation cache probe**: `tiler_tests.blood` enforces `@budget(max_heap_allocs: 0)` on the set-associative LRU lookup loop (`3.65 ns/iter` in `-O3` benchmarks).
- **Seeded property testing and virtual FS**: `blood test --seeds 16` verifies numerical equivalence across randomized seeds via `(seed: u64, mut t: std.Tape)`, and SVG export is tested offline under `provide { std.sys.MemFs }`.
- **360 KB standalone native binary**: Zero external dependencies and ~1.9 MiB peak RSS.

## Live Demo Output

Measured on Apple Silicon (`blood build tiler.main -o tiler && ./tiler demo`):

```text
tiler v1.0.0 | Flash Tiling, Operator Fusion & L1/L2/DRAM Cache Engine (pure Blood)
================================================================================
[flash-attn] (ml, N=64, tile=16) FlashAttention Online Tiled Softmax + MatMul
  DRAM   : 127 KiB -> 32 KiB (4.00x reduction) | L1 hit: 95.47% -> 99.55%
  roof   : AI 2.00 -> 8.00 FLOP/B | live CPU=0.63x | verify=PASS (err=1.1102230246251565e-16)

[tiled-gemm] (hpc, N=64, tile=32) Cache-Blocked Tiled Dense GEMM
  DRAM   : 2848 KiB -> 187 KiB (15.18x reduction) | L1 hit: 48.69% -> 93.46%
  roof   : AI 0.18 -> 2.73 FLOP/B | live CPU=2.30x | verify=PASS (err=0.0)

[fused-mlp] (ml, N=96, tile=8) Single-Pass Register-Fused MatVec + Bias + ReLU
  DRAM   : 76 KiB -> 74 KiB (1.03x reduction) | L1 hit: 93.57% -> 93.62%
  roof   : AI 0.24 -> 0.24 FLOP/B | live CPU=0.78x | verify=PASS (err=1.0783000931505156e-15)

[tiled-transpose] (memory, N=96, tile=8) Cache-Blocked Matrix Transpose
  DRAM   : 144 KiB -> 144 KiB (1.00x reduction) | L1 hit: 43.75% -> 87.50%
  roof   : AI 0.06 -> 0.06 FLOP/B | live CPU=0.65x | verify=PASS (err=0.0)

[fused-layernorm] (ml, N=256, tile=8) Welford Online Single-Pass Fused LayerNorm
  DRAM   : 6 KiB -> 4 KiB (1.50x reduction) | L1 hit: 92.50% -> 91.67%
  roof   : AI 0.25 -> 0.38 FLOP/B | live CPU=0.66x | verify=PASS (err=3.13553713935226e-16)

[stencil-2d] (pde, N=64, tile=16) Cache-Blocked 5-Point 2D Jacobi Stencil
  DRAM   : 538 KiB -> 63 KiB (8.54x reduction) | L1 hit: 54.84% -> 92.70%
  roof   : AI 0.03 -> 0.30 FLOP/B | live CPU=1.01x | verify=PASS (err=0.0)

================================================================================
Total DRAM traffic: 3740 KiB -> 504 KiB (7.41x) | All 6 verified: true
```

## Benchmarks (`blood bench`)

```text
name                          median ns/iter  p95 ns/iter  peak RSS
-------------------------------------------------------------------
tiler.bench_cache_sim_lookup            3.65         6.15   1.8 MiB
tiler.bench_flash_attn_tiled           15948        16029   1.8 MiB
tiler.bench_tiled_gemm                 12013        12479   1.9 MiB
bench: 3 benchmarks (-O3)
```

## Quickstart

```sh
git clone https://github.com/Uhudsavasindankacanokcu2/tiler.git
cd tiler
blood check
blood lint
blood test
blood test --seeds 16
blood build tiler.main -o tiler
./tiler demo
./tiler tune tiled-gemm --n 64 --emit wgsl
./tiler tune flash-attn --n 64 --svg roofline.svg
```

## Architecture

| File | Role | Effects |
|---|---|---|
| `cache.blood` | Exact set-associative LRU L1d + L2 + DRAM traffic simulator | Pure (`needs {}`) |
| `kernels.blood` | Naive vs tiled/fused implementations of 6 ML/HPC/PDE kernels with memory tracing | Pure (`needs {}`) |
| `autotune.blood` | Tile sweep (`8`, `16`, `32`), Roofline AI analysis, numerical verifier, live `std.perf.now_ns()` bench | Pure (`needs {}`) |
| `emit.blood` | Codegen for Blood, Rust, C99, WGSL, JSON, and dark-theme SVG Roofline scorecards | Pure (`needs {}`) |
| `main.blood` | CLI (`demo`, `tune`, `kernels`, `version`) | `provide { std.sys.Host }` |
| `tiler_tests.blood` | 7 unit/property/`@budget`/`MemFs` tests + 3 `std.perf.Bencher` benchmarks | Test / Bench |

## License

MIT. See [LICENSE](LICENSE).
