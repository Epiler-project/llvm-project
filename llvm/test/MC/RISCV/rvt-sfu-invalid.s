# RUN: not llvm-mc %s -triple=riscv64 -mattr=+txvec,+txmacro 2>&1 | FileCheck %s

# CHECK: error: SFU operation must be 0-5 or 32-33
tx.vec.v.float32.sfu 0, 0, -1
# CHECK: error: SFU operation must be 0-5 or 32-33
tx.vec.v.float32.sfu 0, 0, 6
# CHECK: error: SFU operation must be 0-5 or 32-33
tx.vec.v.float32.sfu 0, 0, 31
# CHECK: error: SFU operation must be 0-5 or 32-33
tx.vec.v.float32.sfu 0, 0, 34
# CHECK: error: SFU operation must be 0-5 or 32-33
tx.vec.v.float32.sfu 0, 0, 63
# CHECK: error: SFU operation must be 0-5 or 32-33
tx.vec.v.float32.sfu 0, 0, 64
# CHECK: error: immediate must be an integer in the range [0, 1]
tx.vec.v.float32.sfu 2, 0, 0
# CHECK: error: immediate must be an integer in the range [0, 31]
tx.vec.v.float32.sfu 0, 32, 0
# CHECK: error: immediate must be an integer in the range [0, 7]
tx.macro.sfu.log2 a0, a1, 8
# CHECK: error: invalid operand for instruction
tx.macro.sfu.exp2 3, a1, 0
