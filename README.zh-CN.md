# TReX LLVM 统一编译器基座（`trex-llvm`）

[English](README.md) | **简体中文**

**版本**：`0.2.0` · **许可证**：[Apache-2.0 WITH LLVM-exception](LICENSE.TXT) · **协作规范**：[AGENTS.md](AGENTS.md)

`trex-llvm`（`Epiler-project/llvm-project`，分支 `trex/core`）是 [TReX](https://github.com/Epiler-project/trex-core) 多仓库生态统一的 LLVM 24 / MLIR / Clang / LLD 编译器基座，承担两项职责：

1. 作为 `trex-core` 的唯一锁定子模块（`third_party/llvm-project`），经由 `trex-core` 单次构建并导出 `TReX::CompilerLLVM` 与 `TReX::LLD`，向全部 LLVM 24 `DirectCoreLLVM` 后端插件（`trex-nvgpu`、`trex-tenstorrent`、`trex-dayan`、`trex-spacemit`、`trex-bdl`）提供直通代码生成与进程内链接能力；
2. 可选构建 `-fPIC -fno-rtti` 可重定位静态归档包（`build/codegen-dev/`），用于 Architecture B（`ExternalTrexBc`）外部工具链与 `trex-core/examples/demo_backend_plugin`（Track B）参考演示。

> **代码生成两分边界**：全部 LLVM 24 后端统一走 `DirectCoreLLVM`（Architecture A），彻底消除重复 `vendor-llvm` 构建与巨型 `DSO 2` Wheel；`trex-core` 永久保留零 LLVM 依赖的 `trexbc`（Architecture B），专门服务于 C++20 / CUDA / OpenCL / Metal 源码生成后端以及非 LLVM / 异构版本外部工具链。

## 溯源信息与五段式隔离补丁栈

上游锁定基线 `e2aaada9f5611e3a92b26145127afa7e32e1b1c9` 之上的全部增量均以严格有序、命名空间与 `SubtargetFeature` 双重隔离的 `git format-patch` 序列存档于 [`patches/`](patches/maintenance.md)：

| 补丁层级 | 文件编号 | 范围与隔离边界 |
| :--- | :--- | :--- |
| **`patches/core/`** | `0001..0004` | CMake/TableGen depfile 恢复（`0001`）、纯运行时 `LLVMObjectSupport` 拆分与 `check-backend-partition.py`（`0002`）、`PreserveIterations` / `RegAllocFast` `BUNDLE` / RISC-V `Zaamo` / 最小 MLIR 钩子（`0003`）以及五段式分区检查脚本（`0004`，`--bdl {absent,l2-clean}`）。**零厂商 Intrinsic。** |
| **`patches/tenstorrent/`** | `0101..0106` | Tenstorrent Wormhole B0（`+xtttensixwh`）与 Blackhole（`+xtttensixbh`）RISC-V MC/反汇编、双代 `@llvm.tt.{wh,bh}.*`（`IntrinsicsTT.td`）、Bound Lowering、结构化 Replay 与 Hazard 校验器。 |
| **`patches/dayan/`** | `0201..0202` | OpenDayan `RVTNG v2`（`+tx*`/`+ztx*`）64-bit RISC-V MC/反汇编/Clang 内建、`IntrinsicsRISCVTX.td`、`RISCVInstrRVT.td` 与 8 字节对齐 `TSFlags`（含 `static_assert(Requires64BitAlignmentShift < 64)` 守卫）。 |
| **`patches/spacemit/`** | `0401` | SpacemiT K3 `spacemit-a100` 调度模型与类型化 `XSMT`（`@llvm.riscv.smt.*`）Intrinsic 及 ISel。 |
| **`patches/bdl/`** | `0301..0302` | BDLv1-mini（`-mcpu=bdl-v1-mini`、`+xbdldma/+xbdlevt/+xbdlztt/+xbdlrvv`）D1–D6 MC/反汇编/Intrinsic（`IntrinsicsRISCVXBDL.td`、`RISCVInstrInfoXBDL.td`）、PreEmit 原子束展开、原生 `VLEN=256` `bf16` SelectionDAG 合法化与 4-bit 逐位格 `RISCVInsertWriteVFPCFGPass`。 |
| **零补丁上游目标** | `0` 补丁 | NVIDIA Hopper `sm_90a`（`NVPTX`）直接复用上游 LLVM 24。 |

## 隔离与复放门禁

每次更新 `trex-llvm` 必须通过以下门禁（全部临时目录严格落在 `build/.tmp/`，严禁使用 `/tmp`）：

```bash
python3 llvm/utils/trex/check-backend-partition.py \
  --bdl l2-clean --tensix-stage l2-clean --unified-vendor-series
```

完整的 detached `git am` 零差异复放验证与上游 Rebase 规范见 [`patches/maintenance.md`](patches/maintenance.md)。

## 可选可重定位 `build/codegen-dev/` 归档包（Track B 演示 / 外部工具链）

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

## 生态链接

- 零后端 Core 编译器、运行时与 SDK：[`Epiler-project/trex-core`](https://github.com/Epiler-project/trex-core)
- NVIDIA Hopper 后端：[`Epiler-project/trex-nvgpu`](https://github.com/Epiler-project/trex-nvgpu)
- Tenstorrent 后端：[`Epiler-project/trex-tenstorrent`](https://github.com/Epiler-project/trex-tenstorrent)
- OpenDayan 后端：[`Epiler-project/trex-dayan`](https://github.com/Epiler-project/trex-dayan)
- SpacemiT K3 后端：[`Epiler-project/trex-spacemit`](https://github.com/Epiler-project/trex-spacemit)
- BDLv1-mini 后端：[`Epiler-project/trex-bdl`](https://github.com/Epiler-project/trex-bdl)
- 基准评测、`trex-kernels` 与 `trex-models`：[`Epiler-project/trex-gym`](https://github.com/Epiler-project/trex-gym)
- 补丁维护与上游 Rebase 策略：[`patches/maintenance.md`](patches/maintenance.md)

## 许可证

采用 [Apache License v2.0 with LLVM Exceptions](LICENSE.TXT) 许可证。
