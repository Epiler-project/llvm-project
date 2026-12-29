# TReX LLVM (`trex-llvm`)

**English** | [简体中文](README.zh-CN.md)

**Version**: `0.2.0` · **License**: [Apache-2.0 WITH LLVM-exception](LICENSE.TXT) · **Agent Guide**: [AGENTS.md](AGENTS.md)

`trex-llvm` (`Epiler-project/llvm-project`, branch `trex/core`) is the unified LLVM 24 / MLIR / Clang / LLD compiler foundation for the [TReX](https://github.com/Epiler-project/trex-core) multi-repository ecosystem. It supplies:

1. The single pinned LLVM/MLIR/Clang/LLD submodule consumed by `trex-core` (`third_party/llvm-project`), built once and exported via `TReX::CompilerLLVM` and `TReX::LLD` to all LLVM 24 `DirectCoreLLVM` backend plugins (`trex-nvgpu`, `trex-tenstorrent`, `trex-dayan`, `trex-spacemit`, `trex-bdl`); and
2. Optional relocatable `-fPIC -fno-rtti` static archives (`build/codegen-dev/`) for Architecture B (`ExternalTrexBc`) out-of-tree demo/external toolchains (`trex-core/examples/demo_backend_plugin` Track B).

> **Codegen Boundary**: All LLVM 24 backends share this single unified `trex-llvm` tree via `DirectCoreLLVM` (Architecture A, eliminating duplicate per-backend `vendor-llvm` builds and `DSO 2` wheels). `trex-core` permanently preserves zero-LLVM `trexbc` (Architecture B) for C++20 / CUDA / OpenCL / Metal source backends and non-LLVM or incompatible-version external toolchains.

## Provenance & Unified Five-Tier Patch Stack

All compiler changes above the pinned upstream LLVM 24 base (`e2aaada9f5611e3a92b26145127afa7e32e1b1c9`) are recorded as a strictly ordered, namespace-isolated `git format-patch` stack under [`patches/`](patches/maintenance.md):

| Patch Tier | Files | Scope & Isolation Boundary |
| :--- | :--- | :--- |
| **`patches/core/`** | `0001..0004` | CMake/TableGen depfile recovery (`0001`), runtime-only `LLVMObjectSupport` split + `check-backend-partition.py` (`0002`), `PreserveIterations` / `RegAllocFast` `BUNDLE` / RISC-V `Zaamo` / minimal MLIR hooks (`0003`), and unified five-tier partition gate (`0004`, `--bdl {absent,l2-clean}`). **Zero vendor intrinsics.** |
| **`patches/tenstorrent/`** | `0101..0106` | Tenstorrent Wormhole B0 (`+xtttensixwh`) & Blackhole (`+xtttensixbh`) RISC-V MC/disassembler, dual-gen `@llvm.tt.{wh,bh}.*` (`IntrinsicsTT.td`), bound lowering, structured replay, and hazard verifier. |
| **`patches/dayan/`** | `0201..0202` | OpenDayan `RVTNG v2` (`+tx*`/`+ztx*`) 64-bit RISC-V MC/disassembler/Clang builtins, `IntrinsicsRISCVTX.td`, `RISCVInstrRVT.td`, and 8-byte alignment `TSFlags` (`static_assert(Requires64BitAlignmentShift < 64)`). |
| **`patches/spacemit/`** | `0401` | SpacemiT K3 `spacemit-a100` scheduling model and typed `XSMT` (`@llvm.riscv.smt.*`) intrinsics + ISel. |
| **`patches/bdl/`** | `0301..0302` | BDLv1-mini (`-mcpu=bdl-v1-mini`, `+xbdldma/+xbdlevt/+xbdlztt/+xbdlrvv`) D1–D6 MC/disassembler/intrinsics (`IntrinsicsRISCVXBDL.td`, `RISCVInstrInfoXBDL.td`), PreEmit atomic bundle expansion, native `VLEN=256` `bf16` SelectionDAG legalization, and 4-bit bitwise-lattice `RISCVInsertWriteVFPCFGPass`. |
| **Upstream Zero-Patch Targets** | `0` patches | NVIDIA Hopper `sm_90a` (`NVPTX`) uses upstream LLVM 24 directly. |

## Isolation & Verification Gates

Every update to `trex-llvm` must pass the automated partition and replay checks (keep all temporary directories inside `build/.tmp/`, never `/tmp`):

```bash
# 1. Verify five-tier namespace isolation, l2-clean BDL & Tensix invariants, legacy BOSC absence,
#    TSFlags 64-bit static_assert, and runtime-only LLVMObjectSupport linkage
python3 llvm/utils/trex/check-backend-partition.py \
  --bdl l2-clean --tensix-stage l2-clean --unified-vendor-series
```

Full zero-diff detached `git am` replay instructions and upstream rebase policies are documented in [`patches/maintenance.md`](patches/maintenance.md).

## Optional Relocatable `build/codegen-dev/` Archive Bundle (Track B Demo / External Toolchains)

For external Architecture B (`ExternalTrexBc`) codegen libraries or `trex-core/examples/demo_backend_plugin` (Track B):

```bash
mkdir -p build/.tmp build/codegen-dev-build
export TMPDIR="$PWD/build/.tmp"

cmake -G Ninja -S llvm -B build/codegen-dev-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/codegen-dev" \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_ENABLE_RTTI=OFF \
  -DLLVM_BUILD_LLVM_DYLIB=OFF \
  -DLLVM_ENABLE_PROJECTS="lld" \
  -DLLVM_TARGETS_TO_BUILD="host;RISCV"

cmake --build build/codegen-dev-build --target install --parallel "$(nproc)"
```

## Ecosystem Links

- Zero-backend Core compiler, runtime & SDK: [`Epiler-project/trex-core`](https://github.com/Epiler-project/trex-core)
- NVIDIA Hopper backend: [`Epiler-project/trex-nvgpu`](https://github.com/Epiler-project/trex-nvgpu)
- Tenstorrent backend: [`Epiler-project/trex-tenstorrent`](https://github.com/Epiler-project/trex-tenstorrent)
- OpenDayan backend: [`Epiler-project/trex-dayan`](https://github.com/Epiler-project/trex-dayan)
- SpacemiT K3 backend: [`Epiler-project/trex-spacemit`](https://github.com/Epiler-project/trex-spacemit)
- BDLv1-mini backend: [`Epiler-project/trex-bdl`](https://github.com/Epiler-project/trex-bdl)
- Benchmarks, `trex-kernels` & `trex-models`: [`Epiler-project/trex-gym`](https://github.com/Epiler-project/trex-gym)
- Patch maintenance & upstream rebase policy: [`patches/maintenance.md`](patches/maintenance.md)

## License

Licensed under the [Apache License v2.0 with LLVM Exceptions](LICENSE.TXT).
