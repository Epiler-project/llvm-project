# RUN: not llvm-mc %s -triple=riscv64 -mattr=+txmacro 2>&1 | FileCheck %s --check-prefix=VEC
# RUN: not llvm-mc %s -triple=riscv64 -mattr=+txvec 2>&1 | FileCheck %s --check-prefix=MACRO

# VEC: error: instruction requires the following: 'txvec' or 'ztxvec'
tx.vec.v.float32.sfu 0, 0, 0
# MACRO: error: instruction requires the following: 'txmacro' or 'ztxmacro'
tx.macro.sfu.log2 a0, a1, 0
