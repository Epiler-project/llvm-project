# RUN: llvm-mc %s -triple=riscv64 -filetype=obj | llvm-objdump -d --mattr=+txvec --no-show-raw-insn - | FileCheck %s --check-prefix=RESERVED
# RUN: llvm-mc %s -triple=riscv64 -filetype=obj | llvm-objdump -d --mattr=-txvec,-ztxvec --no-show-raw-insn - | FileCheck %s --check-prefix=DISABLED

# Undefined SFU operations: 6, 31, 34, 63.
# RESERVED-COUNT-4: <unknown>
# DISABLED-COUNT-5: <unknown>
.insn 4, 0x8020600b
.insn 4, 0x8021f00b
.insn 4, 0x8022200b
.insn 4, 0x8023f00b
# The defined op must also be unknown without the feature.
.insn 4, 0x8020000b
# RESERVED: tx.vec.v.float32.sfu
# DISABLED-NOT: tx.vec.v.float32.sfu
