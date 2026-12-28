# Changelog

## v1.0.0 (2026-12-29)

- Initial release written 100% in Anomaly's Blood (`v0.0.26`) with zero external dependencies.
- Exact set-associative LRU L1d (32 KiB 8-way) + L2 (256 KiB 8-way) + DRAM traffic simulator with `@budget(max_heap_allocs: 0)` verified lookup path.
- 6 real memory-bound pipelines with naive vs tiled/fused implementations and numerical equivalence verification (`flash-attn`, `tiled-gemm`, `fused-mlp`, `tiled-transpose`, `fused-layernorm`, `stencil-2d`).
- Tile-size auto-tuner with Roofline arithmetic-intensity reporting and live CPU timing via `std.perf.now_ns()`.
- Codegen for Blood, Rust, C99, WGSL, JSON, and dark-theme SVG Roofline scorecards.
