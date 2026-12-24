# `trex-llvm` Agent Guide

`trex-llvm` owns the common TReX LLVM/MLIR patch stack (`VERSION = 0.2.0`) and
the relocatable `-fPIC` static archive bundle (`build/codegen-dev/`) consumed by
Architecture B (`trexbc` + hermetic DSO 2) backends and `trex-core`'s Track B demo.

## Rules & Workflows

- **Scope Boundary**: Keep `trex-llvm` strictly vendor-neutral. Never merge
  Tenstorrent (`tt-llvm`) or OpenDayan (`dayan-llvm`) private instruction sets
  into `trex-llvm`; vendor-private LLVM forks live under each backend repo's
  `third_party/`.
- **Persistent Build & Zero-`/tmp`**: Build strictly inside `build/` with
  `export TMPDIR=$PWD/build/.tmp` and maximum parallelism (`--parallel $(nproc)`).
  Never use `/tmp`.
- **Relocatable Output**: Keep `build/codegen-dev/` free of hardcoded host paths
  and compiled with `-fPIC`, `-fno-rtti`, matching `trex-core`'s ABI.
- **Patch Hygiene**: Document upstream LLVM base commits and common TReX patches
  in `TREX_LLVM_README.md`, `TREX_LLVM_VERSION`, and `patches/`.
