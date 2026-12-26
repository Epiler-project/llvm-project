# `trex-llvm` Patch Maintenance Policy

`trex-llvm` (`Epiler-project/llvm-project`, branch `trex/core`) is the unified LLVM 24 / MLIR / LLD compiler baseline for the TReX multi-repository ecosystem. Every TReX LLVM 24 backend (`trex-nvgpu`, `trex-tenstorrent`, `trex-dayan`, `trex-spacemit`, `trex-bdl`) consumes this single tree through `trex-core`'s `TReX::CompilerLLVM` and `TReX::LLD` (`DirectCoreLLVM`, Architecture A), while `trex-core` permanently retains zero-LLVM `trexbc` (`ExternalTrexBc`, Architecture B) strictly for C++20/CUDA/OpenCL/Metal source emitters and non-LLVM external toolchains.

## 1. Upstream Base and Baseline Provenance

- **Repository Version**: `0.2.0` (`VERSION`, `TREX_LLVM_VERSION`)
- **Upstream LLVM Base**: `e2aaada9f5611e3a92b26145127afa7e32e1b1c9` (`e2aaada9f561`, LLVM 24 development tree)
- **Frozen Monorepo Baseline**: `b749d560146d1c98cd4efa07b38ddcc5218319cf`
- **Core Patch Stack Base**: `c671f2d90ca9a3d70a9f00d66074ef65050380ee` (`patches/core/0001..0003`)

All TReX-specific compiler delta above `e2aaada9f561` is captured verbatim as a strictly ordered, namespace-isolated three-tier `git format-patch` series under `patches/{core,tenstorrent,dayan}/`.

## 2. Three-Tier Patch Series (`patches/{core,tenstorrent,dayan}/`)

| Tier | Patch Files | Scope & Subtarget Isolation Boundary |
|------|-------------|--------------------------------------|
| **`patches/core/`** | `0001`..`0004` | Generic build/TableGen robustness (`0001`), runtime-only `LLVMObjectSupport` split + `check-backend-partition.py` (`0002`), `PreserveIterations` / `RegAllocFast` `BUNDLE` / RISC-V `Zaamo` / minimal MLIR hooks (`0003`), and unified `check-backend-partition.py` v2 (`0004`). **Zero vendor intrinsics or target passes.** |
| **`patches/tenstorrent/`** | `0101`..`0106` | Tenstorrent Wormhole B0 (`+xtttensixwh`) and Blackhole (`+xtttensixbh`) RISC-V MC/disassembler, dual-gen `@llvm.tt.{wh,bh}.*` (`IntrinsicsTT.td`), bound lowering, structured replay, and hazard verifier. Strictly gated by `FeatureVendorXTTTensix{WH,BH}`; zero Dayan/BOSC symbols. |
| **`patches/dayan/`** | `0201`..`0202` | OpenDayan `RVTNG v2` (`+tx*` / `+ztx*`) 64-bit RISC-V MC/disassembler/Clang builtins, `IntrinsicsRISCVTX.td`, `RISCVInstrRVT.td`, and 8-byte alignment `TSFlags` (`Requires64BitAlignmentShift` guarded by `static_assert(< 64)`). Strictly gated by `HasTX*OrZTX*`; zero Tensix/BOSC symbols. |

> **Zero-patch upstream targets**: NVIDIA Hopper `sm_90a` (`NVPTX`), SpacemiT K3 `spacemit-a100` (`RISCV` + upstream `XSMTVDotII`), and BDLv1-mini (`RISCV` inline `.insn`) require **0 patches** above `e2aaada9f561`.

## 3. Four Mandatory Isolation Gates (`check-backend-partition.py` v2)

Before merging any update or completing an upstream rebase, ALL four gates MUST pass:

1. **Zero-Diff Detached Replay Gate**: Applying `git am patches/core/*.patch patches/tenstorrent/*.patch patches/dayan/*.patch` onto detached `e2aaada9f561` MUST produce **zero diff** against `HEAD` across all compiler source trees (`llvm/`, `mlir/`, `clang/`, `lld/`, `cmake/`, `third-party/`).
2. **Namespace & Subtarget Partition Gate**:
   ```bash
   python3 llvm/utils/trex/check-backend-partition.py \
     --bosc absent --tensix-stage l2-clean --unified-vendor-series
   ```
   Enforces:
   - `patches/core/`: zero vendor files or vendor intrinsic symbols;
   - `patches/tenstorrent/`: zero Dayan (`TX`/`RVT`) or BOSC references, `l2-clean` dual-gen `@llvm.tt.{wh,bh}.*` contract;
   - `patches/dayan/`: zero Tensix/TT or BOSC references, `static_assert(Requires64BitAlignmentShift < 64)` present;
   - `LLVMObjectSupport` (`llvm/lib/Object/CMakeLists.txt`) links **ONLY** `Support` (preserving runtime zero-LLVM isolation).
3. **Non-Interference Gate**:
   - Without `+xtttensix*`, Tensix compressed-space words decode as standard RVC or fail; `-mcpu=spacemit-a100` (`XSMTVDotII`) and `nvptx64` (`sm_90a`) codegen outputs remain byte-identical.
   - Without `+tx* / +ztx*`, Dayan 64-bit RVT instructions fail disassembly.
4. **Targeted LLVM `lit` Regression Gate**: Run Core (`zaamo`, `fast-ra`, `preserve-iterations`, `call-intrin`), Tensix (`tt-*.ll`, `tensix-*.s`), Dayan (`rvt-*.ll`, `rvt-*.s`), and SpacemiT `XSMT` checks.

## 4. Upstream Rebase Policy

When advancing `trex-llvm` to a newer upstream LLVM commit `<NEW_UPSTREAM_SHA>`:

1. **Fetch & Branch**: Create a rebase branch from `<NEW_UPSTREAM_SHA>`.
2. **Replay Ordered Three-Tier Series**: Apply `patches/core/*.patch`, then `patches/tenstorrent/*.patch`, then `patches/dayan/*.patch` with `git am --3way`.
   - Drop any hunk upstreamed identically into LLVM and keep each tier strictly within its namespace.
   - Verify `static_assert(Requires64BitAlignmentShift < 64)` holds on the new `RISCVBaseInfo.h`.
3. **Regenerate Patches & Verify Zero-Diff Replay**:
   - Export updated `patches/core/`, `patches/tenstorrent/`, and `patches/dayan/` series.
   - Verify detached `git am` replay inside `build/.tmp/` (never `/tmp`) has zero diff against `HEAD` compiler sources (`llvm/`, `mlir/`, `clang/`, `lld/`, `cmake/`, `third-party/`).
   - Because the detached replay worktree only contains replayed upstream + compiler commits (not the tracked `patches/` archive itself), expose the original `patches/{core,tenstorrent,dayan}/` directory inside the detached worktree (e.g., `ln -s "$PWD/patches" "$WORKTREE/patches"` or copy before running) and then run `python3 "$WORKTREE/llvm/utils/trex/check-backend-partition.py" --bosc absent --tensix-stage l2-clean --unified-vendor-series --repo-root "$WORKTREE"`.
4. **Downstream Coordination**:
   - Bump `third_party/llvm-project` and `third_party/source-lock.json` in `trex-core`, rebuild `TReX::CompilerLLVM` + `TReX::LLD` once, republish `compiler_sdk_identity_sha256`, and revalidate downstream `DirectCoreLLVM` plugins (`trex-nvgpu`, `trex-tenstorrent`, `trex-dayan`, `trex-spacemit`) and `ExternalTrexBc` (`demo_backend_plugin`).
