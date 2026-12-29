# `trex-llvm` Patch Maintenance Policy

`trex-llvm` (`Epiler-project/llvm-project`, branch `trex/core`) is the unified LLVM 24 / MLIR / LLD compiler baseline for the TReX multi-repository ecosystem. Every TReX LLVM 24 backend (`trex-nvgpu`, `trex-tenstorrent`, `trex-dayan`, `trex-spacemit`, `trex-bdl`) consumes this single tree through `trex-core`'s `TReX::CompilerLLVM` and `TReX::LLD` (`DirectCoreLLVM`, Architecture A), while `trex-core` permanently retains zero-LLVM `trexbc` (`ExternalTrexBc`, Architecture B) strictly for C++20/CUDA/OpenCL/Metal source emitters and non-LLVM external toolchains.

## 1. Upstream Base and Baseline Provenance

- **Repository Version**: `0.2.0` (`VERSION`, `TREX_LLVM_VERSION`)
- **Upstream LLVM Base**: `e2aaada9f5611e3a92b26145127afa7e32e1b1c9` (`e2aaada9f561`, LLVM 24 development tree)
- **Frozen Monorepo Baseline**: `b749d560146d1c98cd4efa07b38ddcc5218319cf`
- **Core Patch Stack Base**: `c671f2d90ca9a3d70a9f00d66074ef65050380ee` (`patches/core/0001..0003`)

All TReX-specific compiler delta above `e2aaada9f561` is captured verbatim as a strictly ordered, namespace-isolated five-tier `git format-patch` series under `patches/{core,tenstorrent,dayan,spacemit,bdl}/`.

## 2. Five-Tier Patch Series (`patches/{core,tenstorrent,dayan,spacemit,bdl}/`)

| Tier | Patch Files | Scope & Subtarget Isolation Boundary |
|------|-------------|--------------------------------------|
| **`patches/core/`** | `0001`..`0004` | Generic build/TableGen robustness (`0001`), runtime-only `LLVMObjectSupport` split + `check-backend-partition.py` (`0002`), `PreserveIterations` / `RegAllocFast` `BUNDLE` / RISC-V `Zaamo` / minimal MLIR hooks (`0003`), and unified five-tier `check-backend-partition.py` (`0004`, `--bdl {absent,l2-clean}`). **Zero vendor intrinsics or target passes.** |
| **`patches/tenstorrent/`** | `0101`..`0106` | Tenstorrent Wormhole B0 (`+xtttensixwh`) and Blackhole (`+xtttensixbh`) RISC-V MC/disassembler, dual-gen `@llvm.tt.{wh,bh}.*` (`IntrinsicsTT.td`), bound lowering, structured replay, and hazard verifier. Strictly gated by `FeatureVendorXTTTensix{WH,BH}`; zero Dayan/SpacemiT/BDL/BOSC symbols. |
| **`patches/dayan/`** | `0201`..`0202` | OpenDayan `RVTNG v2` (`+tx*` / `+ztx*`) 64-bit RISC-V MC/disassembler/Clang builtins, `IntrinsicsRISCVTX.td`, `RISCVInstrRVT.td`, and 8-byte alignment `TSFlags` (`Requires64BitAlignmentShift` guarded by `static_assert(< 64)`). Strictly gated by `HasTX*OrZTX*`; zero Tensix/SpacemiT/BDL/BOSC symbols. |
| **`patches/spacemit/`** | `0401` | SpacemiT K3 `spacemit-a100` scheduling model and typed `XSMT` (`@llvm.riscv.smt.*`) intrinsics + ISel. Strictly gated by `XSMT*`; zero Tensix/Dayan/BDL/BOSC symbols. |
| **`patches/bdl/`** | `0301`..`0304` | BDLv1-mini (`-mcpu=bdl-v1-mini`, `+xbdldma/+xbdlevt/+xbdlztt/+xbdlrvv`) D1–D6 MC/disassembler/intrinsics (`IntrinsicsRISCVXBDL.td`, `RISCVInstrFormatsBDL.td`, `RISCVInstrInfoXBDL.td`), PreEmit atomic launch/sync-poll pseudos (`RISCVExpandPseudoPreEmit.cpp`), native `VLEN=256` `bf16` SelectionDAG legalization, and 4-bit bitwise-lattice `RISCVInsertWriteVFPCFGPass`. Strictly gated by `FeatureVendorXBDL*`; zero Tensix/Dayan/SpacemiT/BOSC symbols. |

> **Zero-patch upstream targets**: NVIDIA Hopper `sm_90a` (`NVPTX`) requires **0 patches** above `e2aaada9f561`.

## 3. Four Mandatory Isolation Gates (`check-backend-partition.py`)

Before merging any update or completing an upstream rebase, ALL four gates MUST pass:

1. **Zero-Diff Detached Replay Gate**: Applying `git am patches/core/*.patch patches/tenstorrent/*.patch patches/dayan/*.patch patches/spacemit/*.patch patches/bdl/*.patch` onto detached `e2aaada9f561` MUST produce **zero diff** against `HEAD` across all compiler source trees (`llvm/`, `mlir/`, `clang/`, `lld/`, `cmake/`, `third-party/`).
2. **Namespace & Subtarget Partition Gate**:
   ```bash
   python3 llvm/utils/trex/check-backend-partition.py \
     --bdl l2-clean --tensix-stage l2-clean --unified-vendor-series
   ```
   Enforces:
   - Legacy `BOSC` / `RISCVBOSCAME` middle-end files and symbols are permanently forbidden everywhere;
   - `patches/core/`: zero vendor files or vendor intrinsic symbols;
   - `patches/tenstorrent/`: zero Dayan, SpacemiT, BDL, or BOSC references, `l2-clean` dual-gen `@llvm.tt.{wh,bh}.*` contract;
   - `patches/dayan/`: zero Tensix, SpacemiT, BDL, or BOSC references, `static_assert(Requires64BitAlignmentShift < 64)` present;
   - `patches/spacemit/`: zero Tensix, Dayan, BDL, or BOSC references;
   - `patches/bdl/`: zero Tensix, Dayan, SpacemiT, or BOSC references, `l2-clean` XBDL thin physical reception contract;
   - `LLVMObjectSupport` (`llvm/lib/Object/CMakeLists.txt`) links **ONLY** `Support` (preserving runtime zero-LLVM isolation).
3. **Non-Interference Gate**:
   - Without `+xtttensix*`, Tensix compressed-space words decode as standard RVC or fail; `-mcpu=spacemit-a100` (`XSMTVDotII`), `-mcpu=bdl-v1-mini` (`XBDL`), and `nvptx64` (`sm_90a`) codegen outputs remain strictly isolated by Subtarget feature predicates.
   - Without `+tx* / +ztx*`, Dayan 64-bit RVT instructions fail disassembly; without `+xbdl*`, XBDL custom encodings fail disassembly/assembly; `+xbdlrvv` with `+zvfbfmin` or `+v` or `+c` fails closed.
4. **Targeted LLVM `lit` Regression Gate**: Run Core (`atomic-rmw`, `rv64zba`), Tensix (`xtttensix*.s`, `tt-*.ll`), Dayan (`rvt-*.ll`, `rvt-*.s`), SpacemiT (`trex-spacemit-a100-isel.ll`), and BDL (`xbdl-*.s`, `xbdl-*.ll`) checks.

## 4. Upstream Rebase Policy

When advancing `trex-llvm` to a newer upstream LLVM commit `<NEW_UPSTREAM_SHA>`:

1. **Fetch & Branch**: Create a rebase branch from `<NEW_UPSTREAM_SHA>`.
2. **Replay Ordered Five-Tier Series**: Apply `patches/core/*.patch`, `patches/tenstorrent/*.patch`, `patches/dayan/*.patch`, `patches/spacemit/*.patch`, and `patches/bdl/*.patch` with `git am --3way`.
   - Drop any hunk upstreamed identically into LLVM and keep each tier strictly within its namespace.
   - Verify `static_assert(Requires64BitAlignmentShift < 64)` holds on the new `RISCVBaseInfo.h`.
3. **Regenerate Patches & Verify Zero-Diff Replay**:
   - Export updated `patches/core/`, `patches/tenstorrent/`, `patches/dayan/`, `patches/spacemit/`, and `patches/bdl/` series.
   - Verify detached `git am` replay inside `build/.tmp/` (never `/tmp`) has zero diff against `HEAD` compiler sources (`llvm/`, `mlir/`, `clang/`, `lld/`, `cmake/`, `third-party/`).
   - Expose the original `patches/` directory inside the detached worktree (e.g., `ln -s "$PWD/patches" "$WORKTREE/patches"`) and run `python3 "$WORKTREE/llvm/utils/trex/check-backend-partition.py" --bdl l2-clean --tensix-stage l2-clean --unified-vendor-series --repo-root "$WORKTREE"`.
4. **Downstream Coordination**:
   - Bump `third_party/llvm-project` and `third_party/source-lock.json` in `trex-core`, rebuild `TReX::CompilerLLVM` + `TReX::LLD` once, republish `compiler_sdk_identity_sha256`, and revalidate downstream `DirectCoreLLVM` plugins (`trex-nvgpu`, `trex-tenstorrent`, `trex-dayan`, `trex-spacemit`, `trex-bdl`) and `ExternalTrexBc` (`demo_backend_plugin`).
