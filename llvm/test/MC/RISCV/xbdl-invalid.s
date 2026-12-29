# RUN: not llvm-mc -triple=riscv64 -mcpu=bdl-v1-mini %s 2>&1 \
# RUN:   | FileCheck %s
# RUN: not llvm-mc -triple=riscv64 -mattr=+xbdlrvv,+zvfbfmin /dev/null 2>&1 \
# RUN:   | FileCheck -check-prefix=ERR-ZVFBFMIN %s
# RUN: not llvm-mc -triple=riscv64 -mattr=+xbdlrvv,+v /dev/null 2>&1 \
# RUN:   | FileCheck -check-prefix=ERR-V %s
# RUN: not llvm-mc -triple=riscv64 -mattr=+xbdldma,+c /dev/null 2>&1 \
# RUN:   | FileCheck -check-prefix=ERR-C %s
# RUN: not llvm-mc -triple=riscv32 -mattr=+xbdldma /dev/null 2>&1 \
# RUN:   | FileCheck -check-prefix=ERR-RV32 %s

# ERR-ZVFBFMIN: XBDLRVV is incompatible with Zvfbfmin/Zvfbfwma
# ERR-V: XBDLRVV is incompatible with V/Zve64*
# ERR-C: XBDL extensions are incompatible with C/Zc
# ERR-RV32: XBDL extensions require RV64 little-endian

# All 8 mandatory non-x0 GPR violations
bdl.dmac.csrw 0, x0 # CHECK: :[[@LINE]]:18: error: register must be a GPR excluding zero (x0)
bdl.dmac.csrr x0, 18 # CHECK: :[[@LINE]]:15: error: register must be a GPR excluding zero (x0)
bdl.dmac.csrc 18, x0 # CHECK: :[[@LINE]]:19: error: register must be a GPR excluding zero (x0)
bdl.dma.g.wait x0, 0 # CHECK: :[[@LINE]]:16: error: register must be a GPR excluding zero (x0)
bdl.dma.event.inquire x0, 1 # CHECK: :[[@LINE]]:23: error: register must be a GPR excluding zero (x0)
bdl.dma.event.wait 1, x0 # CHECK: :[[@LINE]]:23: error: register must be a GPR excluding zero (x0)
bdl.event.ctrl0.w 1, x0 # CHECK: :[[@LINE]]:22: error: register must be a GPR excluding zero (x0)
bdl.event.count.r x0, 1 # CHECK: :[[@LINE]]:19: error: register must be a GPR excluding zero (x0)

# Immediate range violations
bdl.dmac.csrw 19, t0 # CHECK: :[[@LINE]]:15: error: BDL DMA CSR id must be in range [0, 18]
bdl.msetgroupmodei 1 # CHECK: :[[@LINE]]:20: error: BDL Ztt group mode immediate must be 0 or 2

# Ztt mr5 role violations (mlfactor rejects Acc 8..15, mss.tst requires Acc 8..15, mlsparse requires B 16..23)
bdl.mlfactor.mx 8, (a0), a1 # CHECK: :[[@LINE]]:17: error: BDL Ztt mlfactor mr5 slot must be A (0..7) or B (16..23), never Acc (8..15)
bdl.mlfactor.nv 15, (a0), a1 # CHECK: :[[@LINE]]:17: error: BDL Ztt mlfactor mr5 slot must be A (0..7) or B (16..23), never Acc (8..15)
bdl.mss.tst 0, (a0), a1 # CHECK: :[[@LINE]]:13: error: BDL Ztt Acc mr5 slot must be in [8, 15]
bdl.mss.tst 16, (a0), a1 # CHECK: :[[@LINE]]:13: error: BDL Ztt Acc mr5 slot must be in [8, 15]
bdl.mlsparse 0, (a0), a1 # CHECK: :[[@LINE]]:14: error: BDL Ztt B-role mr5 slot must be in [16, 23]
bdl.mlsparse 8, (a0), a1 # CHECK: :[[@LINE]]:14: error: BDL Ztt B-role mr5 slot must be in [16, 23]

# vtredmv vd == vs2 violation
bdl.vtredmv.v v4, v4 # CHECK: :[[@LINE]]:15: error: bdl.vtredmv.v destination and source registers cannot overlap
