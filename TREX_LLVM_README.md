# trex-llvm (0.2.0)

Cleanroom LLVM/MLIR/LLD core fork for the TReX six-repository architecture.

- **Version**: `0.2.0`
- **Frozen Monorepo Baseline**: `b749d560146d1c98cd4efa07b38ddcc5218319cf`
- **Upstream LLVM Base**: `e2aaada9f5611e3a92b26145127afa7e32e1b1c9`
- **Core LLVM Base Commit**: `c671f2d90ca9a3d70a9f00d66074ef65050380ee`
- **Core Patch Series**: `patches/core/` (3 patches verified zero-diff via `git am` in P0-03)

## Cleanroom Invariants

- Contains ONLY upstream LLVM/MLIR/LLD plus the 3 TReX Core patches (`patches/core/`).
- Contains ZERO vendor backend intrinsics or targets (`IntrinsicsTT.td`, `IntrinsicsRISCVTX.td`, Tensix MC/codegen, OpenDayan RVTNG MC/codegen).
- Consumed by `trex-core` via `third_party/llvm-project`.
