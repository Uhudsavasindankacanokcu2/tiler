# Contributing to tiler

```sh
blood check
blood lint
blood test
blood test --seeds 16
blood bench
blood build tiler.main -o tiler
./tiler demo
```

Keep all cache-simulator, kernel, autotuner, and codegen modules pure (`needs {}`). Every new tiled or fused kernel must prove numerical equivalence (`max_rel_err < 1e-6`) in `tiler_tests.blood`.
