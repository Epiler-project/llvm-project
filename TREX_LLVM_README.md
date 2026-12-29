# trex-llvm (0.2.0)

Unified LLVM 24 / MLIR / Clang / LLD compiler foundation for the TReX multi-repository ecosystem.

- **Version**: `0.2.0`
- **Frozen Monorepo Baseline**: `b749d560146d1c98cd4efa07b38ddcc5218319cf`
- **Upstream LLVM Base**: `e2aaada9f5611e3a92b26145127afa7e32e1b1c9`
- **Core Patch Stack Base**: `c671f2d90ca9a3d70a9f00d66074ef65050380ee`
- **Unified Patch Series**: `patches/core/` (`0001..0004`), `patches/tenstorrent/` (`0101..0106`), `patches/dayan/` (`0201..0202`), `patches/spacemit/` (`0401`), `patches/bdl/` (`0301..0302`) — verified zero-diff via detached `git am` replay

## Architecture & Isolation Invariants

- Single LLVM 24 tree powering `trex-core` (`third_party/llvm-project`) and `TReX::CompilerLLVM` + `TReX::LLD` for all LLVM 24 `DirectCoreLLVM` backends (`trex-nvgpu`, `trex-tenstorrent`, `trex-dayan`, `trex-spacemit`, `trex-bdl`).
- Vendor RISC-V extensions are strictly isolated by patch tier, namespace, and `SubtargetFeature` predicates (`FeatureVendorXTTTensix{WH,BH}` vs `HasTX*OrZTX*` vs `XSMTVDot*` vs `FeatureVendorXBDL{DMA,Evt,Ztt,RVV}`), with zero legacy BOSC/RISCVBOSCAME symbols (`--bdl l2-clean --tensix-stage l2-clean --unified-vendor-series`).
- `LLVMObjectSupport` links strictly `Support`, keeping `trex-runtime` and all `trex-*-runtime` packages 100% free of `LLVMCodeGen`/`LLVMMC`/`MLIR` dependencies.
- `trex-core` independently preserves zero-LLVM `trexbc` (`ExternalTrexBc`) for C++20/CUDA/OpenCL/Metal source emitters and non-LLVM external toolchains.
