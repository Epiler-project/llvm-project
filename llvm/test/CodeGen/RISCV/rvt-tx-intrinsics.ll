; RUN: llc -mtriple=riscv64 \
; RUN:   -mattr=+m,+f,+zaamo,+zacas,+zicsr,+zifencei,+zicbom,-zalrsc,+txbase,+txlsu,+txmat,+txvec,+txmacro,+reserve-x3,+reserve-x4 \
; RUN:   -verify-machineinstrs < %s | FileCheck %s --implicit-check-not="#APP"
; RUN: llc -mtriple=riscv64 \
; RUN:   -mattr=+m,+f,+zaamo,+zacas,+zicsr,+zifencei,+zicbom,-zalrsc,+ztxbase,+ztxlsu,+ztxmat,+ztxvec,+ztxmacro,+reserve-x3,+reserve-x4 \
; RUN:   -verify-machineinstrs < %s | FileCheck %s --implicit-check-not="#APP"

; Base TCSR & global scoreboard
declare i64 @llvm.riscv.tx.tcsr.read(i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.tcsr.write(i64, i32 immarg, i32 immarg)
declare i64 @llvm.riscv.tx.sb.get.any()

; LSU DMA, TCSR & scoreboard
declare void @llvm.riscv.tx.lsu.dma.u2u(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.u2u.g(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.u2u.s(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.u2u.sg(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.u2d(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.u2d.g(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.u2d.s(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.u2d.sg(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.d2u(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.d2u.g(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.d2u.s(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.d2u.sg(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.d2d(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.d2d.g(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.d2d.s(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.dma.d2d.sg(i64, i64, i32 immarg)
declare i64 @llvm.riscv.tx.lsu.tcsr.read(i32 immarg)
declare void @llvm.riscv.tx.lsu.tcsr.write(i64, i32 immarg)
declare void @llvm.riscv.tx.lsu.sb.produce(i64)
declare i64 @llvm.riscv.tx.lsu.sb.bar()

; MAT engine, TCSR & scoreboard
declare void @llvm.riscv.tx.mat.mm(i64, i64, i64, i32 immarg)
declare void @llvm.riscv.tx.mat.mma(i64, i64, i64, i32 immarg)
declare void @llvm.riscv.tx.mat.conv2d(i64, i64, i64, i32 immarg)
declare void @llvm.riscv.tx.mat.conv2da(i64, i64, i64, i32 immarg)
declare void @llvm.riscv.tx.mat.setptr(i64, i64, i32 immarg)
declare i64 @llvm.riscv.tx.mat.tcsr.read(i32 immarg)
declare void @llvm.riscv.tx.mat.tcsr.write(i64, i32 immarg)
declare void @llvm.riscv.tx.mat.sb.produce(i64)
declare i64 @llvm.riscv.tx.mat.sb.bar()

; MACRO 64-bit engine, TCSR & scoreboard
declare void @llvm.riscv.tx.macro.elemwise.vv.add.fp32(i64, i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.elemwise.sv.mul.s32(i64, i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.elemwise.iv.max.u32(i64, i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.shuffle.compress(i64, i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.convert.bf16.fp32(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.convert.fp32.bf16(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.convert.mxfp8.bf16(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.convert.fp8.s4(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.reduce.add.fp32(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.reduce.add.s32(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.reduce.max.fp32(i64, i64, i64, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.macro.reduce.min.s32(i64, i64, i64, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.macro.sfu.log2(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.sfu.exp2(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.sfu.sin(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.sfu.cos(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.sfu.rsqrt(i64, i64, i32 immarg)
declare void @llvm.riscv.tx.macro.sfu.recip(i64, i64, i32 immarg)
declare i64 @llvm.riscv.tx.macro.tcsr.read(i32 immarg)
declare void @llvm.riscv.tx.macro.tcsr.write(i64, i32 immarg)
declare void @llvm.riscv.tx.macro.sb.produce(i64)
declare i64 @llvm.riscv.tx.macro.sb.bar()

; VEC 32-bit FlexVec micro-instructions, TCSR & scoreboard
declare i64 @llvm.riscv.tx.vec.tcsr.read(i32 immarg)
declare void @llvm.riscv.tx.vec.tcsr.write(i64, i32 immarg)
declare void @llvm.riscv.tx.vec.sb.produce(i64)
declare i64 @llvm.riscv.tx.vec.sb.bar()
declare void @llvm.riscv.tx.vec.lsu.u2v(i64, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.lsu.s2v.broadcast32(i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.lsu.g2s(i64, i32 immarg)
declare void @llvm.riscv.tx.vec.lsu.u2v.mask(i64, i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.lsu.v2u(i64, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.lsu.v2sm.mask(i64, i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.vv.int32.bitwise(i32 immarg, i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.vv.int32.add(i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.vv.fp32.mul(i32 immarg, i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.vv.mux2(i32 immarg, i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.vv.fp32.cmp(i32 immarg, i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.v.int32.sll(i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.v.float32.sfu(i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.cvt.bf16.fp32(i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.cvt.mxfp8.bf16(i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.s.int32.add(i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.s.iter.getdim(i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.s.iter.gets(i32 immarg, i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.s.bitwise(i32 immarg, i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.s.bitwise.beq(i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.s.int32.blt(i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.sm2v.sparse(i64, i32 immarg, i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.v2sm.sparse(i64, i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.sm2v.dyn(i32 immarg, i32 immarg, i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.v2sm.dyn.int32.xor(i32 immarg, i32 immarg, i32 immarg, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.shuffle.xor(i64, i32 immarg, i32 immarg)
declare void @llvm.riscv.tx.vec.shuffle.compress.dyn(i32 immarg, i32 immarg, i32 immarg)

; CHECK-LABEL: test_base_tcsr:
; CHECK-NOT:   #APP
; CHECK:       tx.base.tcsr.write a0, 1, 14
; CHECK-NEXT:  tx.base.tcsr.read [[R0:a[0-9]+|t[0-9]+|s[0-9]+]], 2, 512
; CHECK-NEXT:  tx.sb.get.any [[R1:a[0-9]+|t[0-9]+|s[0-9]+]]
; CHECK:       ret
define i64 @test_base_tcsr(i64 %val) nounwind {
  call void @llvm.riscv.tx.tcsr.write(i64 %val, i32 1, i32 14)
  %r0 = call i64 @llvm.riscv.tx.tcsr.read(i32 2, i32 512)
  %r1 = call i64 @llvm.riscv.tx.sb.get.any()
  %sum = add i64 %r0, %r1
  ret i64 %sum
}

; CHECK-LABEL: test_lsu_dma:
; CHECK-NOT:   #APP
; CHECK:       tx.lsu.tcsr.write a0, 14
; CHECK-NEXT:  tx.lsu.tcsr.read [[LSU_R:a[0-9]+|t[0-9]+|s[0-9]+]], 18
; CHECK-NEXT:  tx.lsu.dma.u2u a0, a1, 0
; CHECK-NEXT:  tx.lsu.dma.u2u.g a0, a1, 1
; CHECK-NEXT:  tx.lsu.dma.u2u.s a0, a1, 2
; CHECK-NEXT:  tx.lsu.dma.u2u.sg a0, a1, 3
; CHECK-NEXT:  tx.lsu.dma.u2d a0, a1, 4
; CHECK-NEXT:  tx.lsu.dma.u2d.g a0, a1, 5
; CHECK-NEXT:  tx.lsu.dma.u2d.s a0, a1, 6
; CHECK-NEXT:  tx.lsu.dma.u2d.sg a0, a1, 7
; CHECK-NEXT:  tx.lsu.dma.d2u a0, a1, 0
; CHECK-NEXT:  tx.lsu.dma.d2u.g a0, a1, 1
; CHECK-NEXT:  tx.lsu.dma.d2u.s a0, a1, 2
; CHECK-NEXT:  tx.lsu.dma.d2u.sg a0, a1, 3
; CHECK-NEXT:  tx.lsu.dma.d2d a0, a1, 4
; CHECK-NEXT:  tx.lsu.dma.d2d.g a0, a1, 5
; CHECK-NEXT:  tx.lsu.dma.d2d.s a0, a1, 6
; CHECK-NEXT:  tx.lsu.dma.d2d.sg a0, a1, 7
; CHECK-NEXT:  tx.lsu.sb.produce a0
; CHECK-NEXT:  tx.lsu.sb.bar
; CHECK:       ret
define i64 @test_lsu_dma(i64 %dst, i64 %src) nounwind {
  call void @llvm.riscv.tx.lsu.tcsr.write(i64 %dst, i32 14)
  %t = call i64 @llvm.riscv.tx.lsu.tcsr.read(i32 18)
  call void @llvm.riscv.tx.lsu.dma.u2u(i64 %dst, i64 %src, i32 0)
  call void @llvm.riscv.tx.lsu.dma.u2u.g(i64 %dst, i64 %src, i32 1)
  call void @llvm.riscv.tx.lsu.dma.u2u.s(i64 %dst, i64 %src, i32 2)
  call void @llvm.riscv.tx.lsu.dma.u2u.sg(i64 %dst, i64 %src, i32 3)
  call void @llvm.riscv.tx.lsu.dma.u2d(i64 %dst, i64 %src, i32 4)
  call void @llvm.riscv.tx.lsu.dma.u2d.g(i64 %dst, i64 %src, i32 5)
  call void @llvm.riscv.tx.lsu.dma.u2d.s(i64 %dst, i64 %src, i32 6)
  call void @llvm.riscv.tx.lsu.dma.u2d.sg(i64 %dst, i64 %src, i32 7)
  call void @llvm.riscv.tx.lsu.dma.d2u(i64 %dst, i64 %src, i32 0)
  call void @llvm.riscv.tx.lsu.dma.d2u.g(i64 %dst, i64 %src, i32 1)
  call void @llvm.riscv.tx.lsu.dma.d2u.s(i64 %dst, i64 %src, i32 2)
  call void @llvm.riscv.tx.lsu.dma.d2u.sg(i64 %dst, i64 %src, i32 3)
  call void @llvm.riscv.tx.lsu.dma.d2d(i64 %dst, i64 %src, i32 4)
  call void @llvm.riscv.tx.lsu.dma.d2d.g(i64 %dst, i64 %src, i32 5)
  call void @llvm.riscv.tx.lsu.dma.d2d.s(i64 %dst, i64 %src, i32 6)
  call void @llvm.riscv.tx.lsu.dma.d2d.sg(i64 %dst, i64 %src, i32 7)
  call void @llvm.riscv.tx.lsu.sb.produce(i64 %dst)
  %b = call i64 @llvm.riscv.tx.lsu.sb.bar()
  %res = add i64 %t, %b
  ret i64 %res
}

; CHECK-LABEL: test_mat:
; CHECK-NOT:   #APP
; CHECK:       tx.mat.tcsr.write a0, 12
; CHECK-NEXT:  tx.mat.tcsr.read [[MAT_R:a[0-9]+|t[0-9]+|s[0-9]+]], 12
; CHECK-NEXT:  tx.mat.setptr a1, a2, 1
; CHECK-NEXT:  tx.mat.mm a0, a1, a2, 0
; CHECK-NEXT:  tx.mat.mma a0, a1, a2, 1
; CHECK-NEXT:  tx.mat.conv2d a0, a1, a2, 2
; CHECK-NEXT:  tx.mat.conv2da a0, a1, a2, 3
; CHECK-NEXT:  tx.mat.sb.produce a0
; CHECK-NEXT:  tx.mat.sb.bar
; CHECK:       ret
define i64 @test_mat(i64 %dst, i64 %lhs, i64 %rhs) nounwind {
  call void @llvm.riscv.tx.mat.tcsr.write(i64 %dst, i32 12)
  %t = call i64 @llvm.riscv.tx.mat.tcsr.read(i32 12)
  call void @llvm.riscv.tx.mat.setptr(i64 %lhs, i64 %rhs, i32 1)
  call void @llvm.riscv.tx.mat.mm(i64 %dst, i64 %lhs, i64 %rhs, i32 0)
  call void @llvm.riscv.tx.mat.mma(i64 %dst, i64 %lhs, i64 %rhs, i32 1)
  call void @llvm.riscv.tx.mat.conv2d(i64 %dst, i64 %lhs, i64 %rhs, i32 2)
  call void @llvm.riscv.tx.mat.conv2da(i64 %dst, i64 %lhs, i64 %rhs, i32 3)
  call void @llvm.riscv.tx.mat.sb.produce(i64 %dst)
  %b = call i64 @llvm.riscv.tx.mat.sb.bar()
  %res = add i64 %t, %b
  ret i64 %res
}

; CHECK-LABEL: test_macro:
; CHECK-NOT:   #APP
; CHECK:       tx.macro.tcsr.write a0, 4
; CHECK-NEXT:  tx.macro.tcsr.read [[MAC_R:a[0-9]+|t[0-9]+|s[0-9]+]], 4
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.elemwise.vv.add.fp32 a0, a1, a2, 0
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.elemwise.sv.mul.s32 a0, a1, a2, 1
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.elemwise.iv.max.u32 a0, a1, a2, 2
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.shuffle.compress a0, a1, a2, 3
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.convert.bf16.fp32 a0, a1, 4
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.convert.fp32.bf16 a0, a1, 5
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.convert.mxfp8.bf16 a0, a1, 6
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.convert.fp8.s4 a0, a1, 7
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.reduce.add.fp32 a0, a1, 0
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.reduce.add.s32 a0, a1, 1
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.reduce.max.fp32 a0, a1, a2, 2, 1
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.reduce.min.s32 a0, a1, a2, 3, 0
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.sfu.log2 a0, a1, 0
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.sfu.exp2 a0, a1, 1
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.sfu.sin a0, a1, 2
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.sfu.cos a0, a1, 3
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.sfu.rsqrt a0, a1, 4
; CHECK-NEXT:  .p2align{{.*}}3
; CHECK-NEXT:  tx.macro.sfu.recip a0, a1, 5
; CHECK-NEXT:  tx.macro.sb.produce a0
; CHECK-NEXT:  tx.macro.sb.bar
; CHECK:       ret
define i64 @test_macro(i64 %dst, i64 %src0, i64 %src1) nounwind {
  call void @llvm.riscv.tx.macro.tcsr.write(i64 %dst, i32 4)
  %t = call i64 @llvm.riscv.tx.macro.tcsr.read(i32 4)
  call void @llvm.riscv.tx.macro.elemwise.vv.add.fp32(i64 %dst, i64 %src0, i64 %src1, i32 0)
  call void @llvm.riscv.tx.macro.elemwise.sv.mul.s32(i64 %dst, i64 %src0, i64 %src1, i32 1)
  call void @llvm.riscv.tx.macro.elemwise.iv.max.u32(i64 %dst, i64 %src0, i64 %src1, i32 2)
  call void @llvm.riscv.tx.macro.shuffle.compress(i64 %dst, i64 %src0, i64 %src1, i32 3)
  call void @llvm.riscv.tx.macro.convert.bf16.fp32(i64 %dst, i64 %src0, i32 4)
  call void @llvm.riscv.tx.macro.convert.fp32.bf16(i64 %dst, i64 %src0, i32 5)
  call void @llvm.riscv.tx.macro.convert.mxfp8.bf16(i64 %dst, i64 %src0, i32 6)
  call void @llvm.riscv.tx.macro.convert.fp8.s4(i64 %dst, i64 %src0, i32 7)
  call void @llvm.riscv.tx.macro.reduce.add.fp32(i64 %dst, i64 %src0, i32 0)
  call void @llvm.riscv.tx.macro.reduce.add.s32(i64 %dst, i64 %src0, i32 1)
  call void @llvm.riscv.tx.macro.reduce.max.fp32(i64 %dst, i64 %src0, i64 %src1, i32 2, i32 1)
  call void @llvm.riscv.tx.macro.reduce.min.s32(i64 %dst, i64 %src0, i64 %src1, i32 3, i32 0)
  call void @llvm.riscv.tx.macro.sfu.log2(i64 %dst, i64 %src0, i32 0)
  call void @llvm.riscv.tx.macro.sfu.exp2(i64 %dst, i64 %src0, i32 1)
  call void @llvm.riscv.tx.macro.sfu.sin(i64 %dst, i64 %src0, i32 2)
  call void @llvm.riscv.tx.macro.sfu.cos(i64 %dst, i64 %src0, i32 3)
  call void @llvm.riscv.tx.macro.sfu.rsqrt(i64 %dst, i64 %src0, i32 4)
  call void @llvm.riscv.tx.macro.sfu.recip(i64 %dst, i64 %src0, i32 5)
  call void @llvm.riscv.tx.macro.sb.produce(i64 %dst)
  %b = call i64 @llvm.riscv.tx.macro.sb.bar()
  %res = add i64 %t, %b
  ret i64 %res
}

; CHECK-LABEL: test_vec:
; CHECK-NOT:   #APP
; CHECK:       tx.vec.tcsr.write a0, 8
; CHECK-NEXT:  tx.vec.tcsr.read [[VEC_R:a[0-9]+|t[0-9]+|s[0-9]+]], 8
; CHECK-NEXT:  tx.vec.lsu.u2v a0, 1, 2
; CHECK-NEXT:  tx.vec.lsu.s2v.broadcast32 0, 1, 3
; CHECK-NEXT:  tx.vec.lsu.g2s a0, 5
; CHECK-NEXT:  tx.vec.lsu.u2v.mask a0, 1, 4, 2
; CHECK-NEXT:  tx.vec.lsu.v2u a0, 7, 1
; CHECK-NEXT:  tx.vec.lsu.v2sm.mask a0, 8, 2, 3
; CHECK-NEXT:  tx.vec.vv.int32.bitwise 1, 3, 7, 10
; CHECK-NEXT:  tx.vec.vv.int32.add 0, 1, 2
; CHECK-NEXT:  tx.vec.vv.fp32.mul 1, 4, 5, 0
; CHECK-NEXT:  tx.vec.vv.mux2 0, 6, 7, 2
; CHECK-NEXT:  tx.vec.vv.fp32.cmp 8, 9, 1, 3
; CHECK-NEXT:  tx.vec.v.int32.sll 1, 10, 4
; CHECK-NEXT:  tx.vec.v.float32.sfu 0, 11, 0
; CHECK-NEXT:  tx.vec.v.float32.sfu 1, 12, 33
; CHECK-NEXT:  tx.vec.cvt.bf16.fp32 0, 13, 0
; CHECK-NEXT:  tx.vec.cvt.mxfp8.bf16 1, 14, 1
; CHECK-NEXT:  tx.vec.s.int32.add 1, 2, 3
; CHECK-NEXT:  tx.vec.s.iter.getdim 4, 2
; CHECK-NEXT:  tx.vec.s.iter.gets 5, 1, 2, 3
; CHECK-NEXT:  tx.vec.s.bitwise 6, 1, 2, 15
; CHECK-NEXT:  tx.vec.s.bitwise.beq -4, 1, 2
; CHECK-NEXT:  tx.vec.s.int32.blt 12, 3, 4
; CHECK-NEXT:  tx.vec.sm2v.sparse a0, 1, 2, 3, 4
; CHECK-NEXT:  tx.vec.v2sm.sparse a0, 2, 3, 4
; CHECK-NEXT:  tx.vec.sm2v.dyn 1, 2, 3, 4, 5
; CHECK-NEXT:  tx.vec.v2sm.dyn.int32.xor 0, 2, 3, 4, 5
; CHECK-NEXT:  tx.vec.shuffle.xor a0, 1, 6
; CHECK-NEXT:  tx.vec.shuffle.compress.dyn 0, 7, 2
; CHECK-NEXT:  tx.vec.sb.produce a0
; CHECK-NEXT:  tx.vec.sb.bar
; CHECK:       ret
define i64 @test_vec(i64 %base) nounwind {
  call void @llvm.riscv.tx.vec.tcsr.write(i64 %base, i32 8)
  %t = call i64 @llvm.riscv.tx.vec.tcsr.read(i32 8)
  call void @llvm.riscv.tx.vec.lsu.u2v(i64 %base, i32 1, i32 2)
  call void @llvm.riscv.tx.vec.lsu.s2v.broadcast32(i32 0, i32 1, i32 3)
  call void @llvm.riscv.tx.vec.lsu.g2s(i64 %base, i32 5)
  call void @llvm.riscv.tx.vec.lsu.u2v.mask(i64 %base, i32 1, i32 4, i32 2)
  call void @llvm.riscv.tx.vec.lsu.v2u(i64 %base, i32 7, i32 1)
  call void @llvm.riscv.tx.vec.lsu.v2sm.mask(i64 %base, i32 8, i32 2, i32 3)
  call void @llvm.riscv.tx.vec.vv.int32.bitwise(i32 1, i32 3, i32 7, i32 10)
  call void @llvm.riscv.tx.vec.vv.int32.add(i32 0, i32 1, i32 2)
  call void @llvm.riscv.tx.vec.vv.fp32.mul(i32 1, i32 4, i32 5, i32 0)
  call void @llvm.riscv.tx.vec.vv.mux2(i32 0, i32 6, i32 7, i32 2)
  call void @llvm.riscv.tx.vec.vv.fp32.cmp(i32 8, i32 9, i32 1, i32 3)
  call void @llvm.riscv.tx.vec.v.int32.sll(i32 1, i32 10, i32 4)
  call void @llvm.riscv.tx.vec.v.float32.sfu(i32 0, i32 11, i32 0)
  call void @llvm.riscv.tx.vec.v.float32.sfu(i32 1, i32 12, i32 33)
  call void @llvm.riscv.tx.vec.cvt.bf16.fp32(i32 0, i32 13, i32 0)
  call void @llvm.riscv.tx.vec.cvt.mxfp8.bf16(i32 1, i32 14, i32 1)
  call void @llvm.riscv.tx.vec.s.int32.add(i32 1, i32 2, i32 3)
  call void @llvm.riscv.tx.vec.s.iter.getdim(i32 4, i32 2)
  call void @llvm.riscv.tx.vec.s.iter.gets(i32 5, i32 1, i32 2, i32 3)
  call void @llvm.riscv.tx.vec.s.bitwise(i32 6, i32 1, i32 2, i32 15)
  call void @llvm.riscv.tx.vec.s.bitwise.beq(i32 -4, i32 1, i32 2)
  call void @llvm.riscv.tx.vec.s.int32.blt(i32 12, i32 3, i32 4)
  call void @llvm.riscv.tx.vec.sm2v.sparse(i64 %base, i32 1, i32 2, i32 3, i32 4)
  call void @llvm.riscv.tx.vec.v2sm.sparse(i64 %base, i32 2, i32 3, i32 4)
  call void @llvm.riscv.tx.vec.sm2v.dyn(i32 1, i32 2, i32 3, i32 4, i32 5)
  call void @llvm.riscv.tx.vec.v2sm.dyn.int32.xor(i32 0, i32 2, i32 3, i32 4, i32 5)
  call void @llvm.riscv.tx.vec.shuffle.xor(i64 %base, i32 1, i32 6)
  call void @llvm.riscv.tx.vec.shuffle.compress.dyn(i32 0, i32 7, i32 2)
  call void @llvm.riscv.tx.vec.sb.produce(i64 %base)
  %b = call i64 @llvm.riscv.tx.vec.sb.bar()
  %res = add i64 %t, %b
  ret i64 %res
}

; Verify Zacas cmpxchg lowering without Zalrsc (no lr./sc.) and with gp/tp reserved.
; CHECK-LABEL: test_cmpxchg_i32_zacas:
; CHECK-NOT:   lr.
; CHECK-NOT:   sc.
; CHECK-NOT:   {{[^a-zA-Z0-9_](gp|tp|x3|x4)([^a-zA-Z0-9_]|$)}}
; CHECK:       amocas.w.aqrl
; CHECK-NOT:   lr.
; CHECK-NOT:   sc.
; CHECK-NOT:   {{[^a-zA-Z0-9_](gp|tp|x3|x4)([^a-zA-Z0-9_]|$)}}
; CHECK:       ret
define i32 @test_cmpxchg_i32_zacas(ptr %p, i32 %cmp, i32 %new) nounwind {
  %pair = cmpxchg ptr %p, i32 %cmp, i32 %new acq_rel acquire
  %old = extractvalue { i32, i1 } %pair, 0
  ret i32 %old
}

; CHECK-LABEL: test_cmpxchg_i64_zacas:
; CHECK-NOT:   lr.
; CHECK-NOT:   sc.
; CHECK-NOT:   {{[^a-zA-Z0-9_](gp|tp|x3|x4)([^a-zA-Z0-9_]|$)}}
; CHECK:       amocas.d.aqrl
; CHECK-NOT:   lr.
; CHECK-NOT:   sc.
; CHECK-NOT:   {{[^a-zA-Z0-9_](gp|tp|x3|x4)([^a-zA-Z0-9_]|$)}}
; CHECK:       ret
define i64 @test_cmpxchg_i64_zacas(ptr %p, i64 %cmp, i64 %new) nounwind {
  %pair = cmpxchg ptr %p, i64 %cmp, i64 %new acq_rel acquire
  %old = extractvalue { i64, i1 } %pair, 0
  ret i64 %old
}

; High register pressure across TX intrinsics + Zacas cmpxchg must never touch gp/tp.
; CHECK-LABEL: test_reserve_gp_tp_pressure:
; CHECK-NOT:   {{[^a-zA-Z0-9_](gp|tp|x3|x4)([^a-zA-Z0-9_]|$)}}
; CHECK:       tx.mat.mm
; CHECK-NOT:   {{[^a-zA-Z0-9_](gp|tp|x3|x4)([^a-zA-Z0-9_]|$)}}
; CHECK:       amocas.d.aqrl
; CHECK-NOT:   {{[^a-zA-Z0-9_](gp|tp|x3|x4)([^a-zA-Z0-9_]|$)}}
; CHECK:       ret
define i64 @test_reserve_gp_tp_pressure(ptr %p, i64 %a, i64 %b, i64 %c) nounwind {
  %v0  = call i64 @llvm.riscv.tx.tcsr.read(i32 1, i32 0)
  %v1  = call i64 @llvm.riscv.tx.tcsr.read(i32 1, i32 1)
  %v2  = call i64 @llvm.riscv.tx.tcsr.read(i32 1, i32 2)
  %v3  = call i64 @llvm.riscv.tx.tcsr.read(i32 1, i32 3)
  %v4  = call i64 @llvm.riscv.tx.tcsr.read(i32 1, i32 4)
  %v5  = call i64 @llvm.riscv.tx.tcsr.read(i32 1, i32 5)
  %v6  = call i64 @llvm.riscv.tx.tcsr.read(i32 1, i32 6)
  %v7  = call i64 @llvm.riscv.tx.tcsr.read(i32 1, i32 7)
  %v8  = call i64 @llvm.riscv.tx.tcsr.read(i32 1, i32 8)
  %v9  = call i64 @llvm.riscv.tx.tcsr.read(i32 1, i32 9)
  %v10 = call i64 @llvm.riscv.tx.tcsr.read(i32 1, i32 10)
  %v11 = call i64 @llvm.riscv.tx.tcsr.read(i32 1, i32 11)
  call void @llvm.riscv.tx.mat.mm(i64 %a, i64 %b, i64 %c, i32 0)
  %pair = cmpxchg ptr %p, i64 %a, i64 %b acq_rel acquire
  %old = extractvalue { i64, i1 } %pair, 0
  %s0  = add i64 %v0, %v1
  %s1  = add i64 %s0, %v2
  %s2  = add i64 %s1, %v3
  %s3  = add i64 %s2, %v4
  %s4  = add i64 %s3, %v5
  %s5  = add i64 %s4, %v6
  %s6  = add i64 %s5, %v7
  %s7  = add i64 %s6, %v8
  %s8  = add i64 %s7, %v9
  %s9  = add i64 %s8, %v10
  %s10 = add i64 %s9, %v11
  %res = add i64 %s10, %old
  ret i64 %res
}
