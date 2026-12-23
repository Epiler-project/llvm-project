# `trex-llvm` Patch Maintenance Policy

`trex-llvm` is the cleanroom LLVM 24 / MLIR / LLD core baseline for the TReX six-repository architecture. It carries only minimal, general-purpose core patches on top of upstream LLVM and strictly excludes all vendor backend intrinsics and target extensions.

## 1. Upstream Base and Baseline Provenance

- **Repository Version**: `0.2.0` (`VERSION`, `TREX_LLVM_VERSION`)
- **Upstream LLVM Base**: `e2aaada9f5611e3a92b26145127afa7e32e1b1c9` (`e2aaada9f561`, LLVM 24 development tree)
- **Frozen Monorepo Baseline**: `b749d560146d1c98cd4efa07b38ddcc5218319cf`
- **Core Patch Stack Tip**: `c671f2d90ca9a3d70a9f00d66074ef65050380ee` (`c671f2d90ca9`)

All TReX-specific compiler delta above `e2aaada9f561` is captured verbatim as an ordered `git format-patch` series under `patches/core/`.

## 2. Core Patch Series (`patches/core/0001..0003`)

| # | Patch File | Commit | Scope & Purpose |
|---|------------|--------|-----------------|
| 0001 | `patches/core/0001-build-cmake-TableGen-depfile-stamp-recovery-AddMLIR-.patch` | `a44017981920` | CMake/TableGen build robustness: TableGen depfile & stamp recovery (`RecoverTableGenOutput.cmake`, `RewriteTableGenDepfile.cmake`, `TableGen.cmake`), Clang resource header TableGen targets, `AddMLIR.cmake` explicit headers, `mlir-src-sharder` depfile support + test, and `third-party/unittest` EH flags. |
| 0002 | `patches/core/0002-llvm-object-support-Split-lightweight-LLVMObjectSupp.patch` | `1efef10567e8` | Splits lightweight `LLVMObjectSupport` (`BBAddrMap`, `Decompressor`, `ELF`, `Error`, linking only `Support`) from `LLVMObject` for runtime-only ELF consumers, and adds the structural backend partition checker (`llvm/utils/trex/check-backend-partition.py`). |
| 0003 | `patches/core/0003-core-codegen-and-mlir-hooks-RegAllocFast-BUNDLE-fix-.patch` | `c671f2d90ca9` | General codegen & MLIR correctness hooks: `TargetTransformInfo::UnrollingPreferences::PreserveIterations` (no-unroll contract in `LoopUnrollPass`, `LoopUnrollAndJamPass`, `LoopFuse`, `LowerMatrixIntrinsics`), `RegAllocFast` `BUNDLE` / tied undef subreg fix, RISC-V `copyImplicitOps` and `Zaamo`-only legalization/native AMO patterns + MIR/IR tests, `X86WinEHUnwindV2` C++20 fix, and minimal `AffineToStandard` / `LLVMToLLVMIRTranslation` hooks + test. |

The patch series is strictly ordered and verified to apply cleanly with zero diff against `e2aaada9f561` via `git am patches/core/*.patch`.

## 3. Zero-Vendor-Intrinsic Invariant

`trex-llvm` enforces a strict **zero vendor backend delta** boundary:

- **0 Tenstorrent / Tensix / SFPI intrinsics or target passes**: No `IntrinsicsTT.td`, `IntrinsicsRISCVTensix*.td`, `TensixMOPSequence`, `RISCVTensix*`, or SFPU/replay passes.
- **0 OpenDayan / RVTNG / TX intrinsics or target passes**: No `IntrinsicsRISCVTX.td`, Dayan-specific RISCV MC/codegen, or custom RVTNG machine passes.
- **0 BOSC accelerator symbols or target extensions**: No `BOSC` / `XBOSC` intrinsics or passes.
- Only upstream LLVM/MLIR/LLD targets (plus standard upstream RISC-V ISA extensions such as `Zaamo` and upstream processor definitions) and the 3 generic core patches above may live in `trex-llvm`.

All vendor-specific LLVM intrinsics, target extensions, MC emitters, and machine passes belong exclusively in their respective vendor backend repositories or patch overlays, never in `trex-llvm`.

### Verification Check

Before merging any update or completing an upstream rebase, verify the invariant:

1. Diff `e2aaada9f561..HEAD` (excluding `patches/`, `TREX_LLVM_*`, `VERSION`) matches `patches/core/0001..0003` with zero unrecorded compiler changes.
2. Confirm zero vendor intrinsic files exist (`llvm/include/llvm/IR/IntrinsicsTT*.td`, `llvm/include/llvm/IR/IntrinsicsRISCVTensix*.td`, `llvm/include/llvm/IR/IntrinsicsRISCVTX*.td`, `llvm/lib/Target/RISCV/RISCVTensix*`).
3. Confirm no vendor intrinsic definitions (`@llvm.tt.*`, `@llvm.riscv.tt.*`, `@llvm.riscv.tx.*`, `int_tt_*`, `int_riscv_tx_*`) exist anywhere under `llvm/include/llvm/IR/` or `llvm/lib/Target/RISCV/`.

## 4. Upstream Rebase Policy

When advancing `trex-llvm` to a newer upstream LLVM commit `<NEW_UPSTREAM_SHA>`:

1. **Fetch & Branch**: Create a rebase branch from `<NEW_UPSTREAM_SHA>`.
2. **Replay Core Series**: Apply `patches/core/0001..0003` in order using `git am --3way`.
   - Drop any hunk or patch that has been upstreamed identically into LLVM (update patch numbering accordingly).
   - Never fold vendor backend code, workarounds, or kernel-specific heuristics into the core series.
   - Keep each patch narrowly scoped to its owner (`build/cmake`, `llvm/object-support`, `core/codegen-and-mlir-hooks`) with regression tests retained.
3. **Regenerate Patches & Metadata**:
   - Export the updated series with `git format-patch -o patches/core <NEW_UPSTREAM_SHA>..HEAD` (before committing metadata).
   - Verify clean replay on a detached checkout at `<NEW_UPSTREAM_SHA>` via `git am patches/core/*.patch` and confirm `git diff` against the rebased tip is empty.
   - Update `TREX_LLVM_README.md`, `patches/maintenance.md`, `TREX_LLVM_VERSION`, and `VERSION` in a dedicated chore commit on top of the core patch stack.
4. **Build & Package Validation**:
   - Rebuild the `-fPIC` static archive developer package (`trex-llvm-codegen-dev`, targeting `host;RISCV` and `lld`, `Release` + `LLVM_ENABLE_ASSERTIONS=ON`, `CMAKE_POSITION_INDEPENDENT_CODE=ON`) and verify `LLVMConfig.cmake`, `libLLVMCore.a`, `libLLVMRISCVCodeGen.a`, and `liblldELF.a` link cleanly into a shared library (`-shared`).
   - Run the regression tests introduced by `patches/core/0001..0003` (`zaamo-only-*.ll`, `fast-ra-tied-undef-subreg.mir`, `verify-vl-physical-register.mir`, `call-intrin.mlir`, `src-sharder-depfile.py`).
5. **Downstream Coordination**:
   - Bump the `trex-llvm` pin in `trex-core` (`third_party/llvm-project`) and downstream backend repositories only after the cleanroom baseline and `trex-llvm-codegen-dev` verification pass.
