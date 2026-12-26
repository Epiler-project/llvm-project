# `trex-llvm` Agent Guide

`trex-llvm` owns the unified TReX LLVM 24 / MLIR / LLD three-tier patch stack
(`VERSION = 0.2.0`, `patches/{core,tenstorrent,dayan}/`) consumed by all five
Architecture A (`DirectCoreLLVM`) compiler plugins via `trex-core`'s
`TReX::CompilerLLVM` and `TReX::LLD`, as well as the relocatable `-fPIC` static
archive bundle (`build/codegen-dev/`) consumed by Architecture B (`ExternalTrexBc`)
external toolchains and `trex-core`'s Track B demo.

## Rules & Workflows

- **Three-Tier Namespace & Subtarget Partition Boundary**: Maintain strict
  three-tier patch separation (`patches/core/`, `patches/tenstorrent/`,
  `patches/dayan/`) with zero cross-tier vendor symbol or vendor-exclusive file
  leakage. Every vendor instruction set extension must remain strictly
  Subtarget-feature-gated (`+xtttensix*`, `+tx*`/`+ztx*`, upstream `+xsmtvdot*`,
  upstream `sm_90a`) and pass all four gates in `patches/maintenance.md`,
  including `python3 llvm/utils/trex/check-backend-partition.py --bosc absent
  --tensix-stage l2-clean --unified-vendor-series` and detached `git am`
  zero-diff replay.
- **Persistent Build & Zero-`/tmp`**: Build strictly inside `build/` with
  `export TMPDIR=$PWD/build/.tmp` and maximum parallelism (`--parallel $(nproc)`).
  Never use `/tmp` or `/dev/shm`.
- **Relocatable Output**: Keep `build/codegen-dev/` free of hardcoded host paths
  and compiled with `-fPIC`, `-fno-rtti`, matching `trex-core`'s ABI, and keep
  runtime `LLVMObjectSupport` linked strictly against `Support` only.
- **Patch Hygiene**: Document upstream LLVM base commits and all three-tier
  patches in `TREX_LLVM_README.md`, `TREX_LLVM_VERSION`, and `patches/maintenance.md`.
