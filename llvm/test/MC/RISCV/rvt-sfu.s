# RUN: llvm-mc %s -triple=riscv64 -mattr=+txvec,+txmacro -show-encoding | FileCheck %s --check-prefixes=COMMON,ENC
# RUN: llvm-mc %s -triple=riscv64 -mattr=+ztxvec,+ztxmacro -show-encoding | FileCheck %s --check-prefixes=COMMON,ENC
# RUN: llvm-mc %s -triple=riscv64 -mattr=+txvec,+txmacro -filetype=obj | llvm-objdump --mattr=+txvec,+txmacro --no-print-imm-hex -d - | FileCheck %s --check-prefix=COMMON
# RUN: llvm-mc %s -triple=riscv64 -mattr=+ztxvec,+ztxmacro -filetype=obj | llvm-objdump --mattr=+ztxvec,+ztxmacro --no-print-imm-hex -d - | FileCheck %s --check-prefix=COMMON

# Standard precision: log2, exp2, sin, cos, rsqrt, recip.
# COMMON: tx.vec.v.float32.sfu 1, 31, 0
# ENC-SAME: encoding: [0x8b,0x0f,0x20,0x82]
tx.vec.v.float32.sfu 1, 31, 0
# COMMON: tx.vec.v.float32.sfu 1, 31, 1
# ENC-SAME: encoding: [0x8b,0x1f,0x20,0x82]
tx.vec.v.float32.sfu 1, 31, 1
# COMMON: tx.vec.v.float32.sfu 1, 31, 2
# ENC-SAME: encoding: [0x8b,0x2f,0x20,0x82]
tx.vec.v.float32.sfu 1, 31, 2
# COMMON: tx.vec.v.float32.sfu 1, 31, 3
# ENC-SAME: encoding: [0x8b,0x3f,0x20,0x82]
tx.vec.v.float32.sfu 1, 31, 3
# COMMON: tx.vec.v.float32.sfu 1, 31, 4
# ENC-SAME: encoding: [0x8b,0x4f,0x20,0x82]
tx.vec.v.float32.sfu 1, 31, 4
# COMMON: tx.vec.v.float32.sfu 1, 31, 5
# ENC-SAME: encoding: [0x8b,0x5f,0x20,0x82]
tx.vec.v.float32.sfu 1, 31, 5
# Fast precision: exp2 and recip.
# COMMON: tx.vec.v.float32.sfu 1, 31, 32
# ENC-SAME: encoding: [0x8b,0x0f,0x22,0x82]
tx.vec.v.float32.sfu 1, 31, 32
# COMMON: tx.vec.v.float32.sfu 1, 31, 33
# ENC-SAME: encoding: [0x8b,0x1f,0x22,0x82]
tx.vec.v.float32.sfu 1, 31, 33
# COMMON: tx.vec.v.float32.sfu 0, 0, 0
# ENC-SAME: encoding: [0x0b,0x00,0x20,0x80]
tx.vec.v.float32.sfu 0, 0, 0

# MACRO uses GPR address operands and an independent 64-bit encoding.
# COMMON: tx.macro.sfu.log2 zero, ra, 0
# ENC-SAME: encoding: [0x3f,0x80,0x00,0x04,0x00,0x00,0x00,0x00]
tx.macro.sfu.log2 zero, ra, 0
# COMMON: tx.macro.sfu.exp2 t6, zero, 7
# ENC-SAME: encoding: [0xbf,0x7f,0x00,0x04,0x01,0x00,0x00,0x00]
tx.macro.sfu.exp2 t6, zero, 7
# COMMON: tx.macro.sfu.sin a0, a1, 7
# ENC-SAME: encoding: [0x3f,0xf5,0x05,0x04,0x02,0x00,0x00,0x00]
tx.macro.sfu.sin a0, a1, 7
# COMMON: tx.macro.sfu.cos a0, a1, 7
# ENC-SAME: encoding: [0x3f,0xf5,0x05,0x04,0x03,0x00,0x00,0x00]
tx.macro.sfu.cos a0, a1, 7
# COMMON: tx.macro.sfu.rsqrt a0, a1, 7
# ENC-SAME: encoding: [0x3f,0xf5,0x05,0x04,0x04,0x00,0x00,0x00]
tx.macro.sfu.rsqrt a0, a1, 7
# COMMON: tx.macro.sfu.recip a0, a1, 7
# ENC-SAME: encoding: [0x3f,0xf5,0x05,0x04,0x05,0x00,0x00,0x00]
tx.macro.sfu.recip a0, a1, 7
