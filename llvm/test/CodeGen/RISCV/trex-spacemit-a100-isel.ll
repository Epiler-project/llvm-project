; RUN: llc -mtriple=riscv64 -mcpu=spacemit-a100 -verify-machineinstrs < %s | FileCheck %s
; RUN: opt -passes='default<O3>' -S < %s | llc -mtriple=riscv64 -mcpu=spacemit-a100 -verify-machineinstrs | FileCheck %s --check-prefix=OPT

declare i64 @llvm.riscv.vsetvlimax.i64(i64 immarg, i64 immarg)
declare <vscale x 4 x half> @llvm.riscv.vle.nxv4f16.i64(<vscale x 4 x half>, ptr, i64)
declare <vscale x 8 x i8> @llvm.riscv.vle.nxv8i8.i64(<vscale x 8 x i8>, ptr, i64)
declare void @llvm.riscv.vse.nxv4f32.i64(<vscale x 4 x float>, ptr, i64)
declare void @llvm.riscv.vse.nxv4i32.i64(<vscale x 4 x i32>, ptr, i64)
declare void @llvm.riscv.vse.nxv16i8.i64(<vscale x 16 x i8>, ptr, i64)
declare void @llvm.riscv.vse.nxv8i16.i64(<vscale x 8 x i16>, ptr, i64)
declare <vscale x 4 x float> @llvm.riscv.smt.vfwmadot(<vscale x 4 x float>, <vscale x 4 x half>, <vscale x 4 x half>)
declare <vscale x 4 x float> @llvm.riscv.smt.vfwmadot1(<vscale x 4 x float>, <vscale x 8 x half>, <vscale x 4 x half>)
declare <vscale x 4 x i32> @llvm.riscv.smt.vmadot(<vscale x 4 x i32>, <vscale x 8 x i8>, <vscale x 8 x i8>, i32 immarg)
declare <vscale x 4 x i32> @llvm.riscv.smt.vmadot2(<vscale x 4 x i32>, <vscale x 16 x i8>, <vscale x 8 x i8>)
declare <vscale x 4 x i32> @llvm.riscv.smt.vmadot.sp(<vscale x 4 x i32>, <vscale x 16 x i8>, <vscale x 8 x i8>, <vscale x 8 x i8>, i32 immarg, i32 immarg)
declare <vscale x 4 x half> @llvm.riscv.smt.vmadot.hp(<vscale x 4 x half>, <vscale x 8 x i8>, <vscale x 8 x i8>, <vscale x 8 x i8>, i32 immarg, i32 immarg)
declare <vscale x 16 x i8> @llvm.riscv.smt.vpack.nxv16i8(<vscale x 8 x i8>, <vscale x 8 x i8>, i32 immarg)
declare <vscale x 8 x i16> @llvm.riscv.smt.vpack.nxv8i16(<vscale x 4 x i16>, <vscale x 4 x i16>, i32 immarg)
declare <vscale x 4 x i32> @llvm.riscv.smt.vupack.nxv4i32(<vscale x 2 x i32>, <vscale x 2 x i32>, i32 immarg)
declare <vscale x 8 x i8> @llvm.riscv.smt.vnpack.nxv4i16(<vscale x 4 x i16>, <vscale x 4 x i16>, i32 immarg)
declare <vscale x 8 x i8> @llvm.riscv.smt.vnpack4(<vscale x 8 x i8>, <vscale x 8 x i8>, i32 immarg)
declare void @llvm.riscv.zicbom.clean(ptr)
declare void @llvm.riscv.zicbom.flush(ptr)
declare void @llvm.riscv.zicbom.inval(ptr)
declare i64 @llvm.riscv.lr.d(ptr)
declare void @llvm.riscv.wrs.sto()
declare void @llvm.riscv.wrs.nto()
declare void @llvm.riscv.fence(i32 immarg, i32 immarg)

; 1. FP16 inner hot loop: single preheader `vsetvli *, zero, e16, m1, ta, ma`,
;    ZERO vsetvli/vsetivli and ZERO whole-register vl*r/vs*r anywhere inside the loop!
; CHECK-LABEL: f16_hot_loop:
; CHECK: vsetvli {{[a-z0-9]+}}, zero, e16, m1, ta, ma
; CHECK: .LBB0_1:
; CHECK-NOT: {{vseti?vli|vl[1248]r|vs[1248]r}}
; CHECK: vle16.v
; CHECK-NOT: {{vseti?vli|vl[1248]r|vs[1248]r}}
; CHECK: vle16.v
; CHECK-NOT: {{vseti?vli|vl[1248]r|vs[1248]r}}
; CHECK: smt.vfwmadot {{v([02468]|[12][02468]|30)}}, {{v[0-9]+}}, {{v[0-9]+}}
; CHECK-NOT: {{vseti?vli|vl[1248]r|vs[1248]r}}
; CHECK: bnez
define <vscale x 4 x float> @f16_hot_loop(<vscale x 4 x float> %acc0, ptr %ap, ptr %bp, i64 %n) nounwind {
entry:
  %vl = call i64 @llvm.riscv.vsetvlimax.i64(i64 1, i64 0)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi <vscale x 4 x float> [ %acc0, %entry ], [ %acc1, %loop ]
  %off = shl i64 %i, 7
  %pa = getelementptr i8, ptr %ap, i64 %off
  %pb = getelementptr i8, ptr %bp, i64 %off
  %a = call <vscale x 4 x half> @llvm.riscv.vle.nxv4f16.i64(<vscale x 4 x half> poison, ptr %pa, i64 %vl)
  %b = call <vscale x 4 x half> @llvm.riscv.vle.nxv4f16.i64(<vscale x 4 x half> poison, ptr %pb, i64 %vl)
  %acc1 = call <vscale x 4 x float> @llvm.riscv.smt.vfwmadot(<vscale x 4 x float> %acc, <vscale x 4 x half> %a, <vscale x 4 x half> %b)
  %next = add nuw i64 %i, 1
  %rem = sub i64 %n, %next
  %cond = icmp ne i64 %rem, 0
  br i1 %cond, label %loop, label %exit, !llvm.loop !0
exit:
  ret <vscale x 4 x float> %acc1
}

; 2. INT8/INT4 inner hot loop: single preheader `vsetvli *, zero, e8, m1, ta, ma`,
;    ZERO vsetvli/vsetivli and ZERO whole-register vl*r/vs*r anywhere inside the loop!
; CHECK-LABEL: i8_i4_hot_loop:
; CHECK: vsetvli {{[a-z0-9]+}}, zero, e8, m1, ta, ma
; CHECK: .LBB1_1:
; CHECK-NOT: {{vseti?vli|vl[1248]r|vs[1248]r}}
; CHECK: vle8.v
; CHECK-NOT: {{vseti?vli|vl[1248]r|vs[1248]r}}
; CHECK: vle8.v
; CHECK-NOT: {{vseti?vli|vl[1248]r|vs[1248]r}}
; CHECK: smt.vmadot {{v([02468]|[12][02468]|30)}}, {{v[0-9]+}}, {{v[0-9]+}}, i8
; CHECK-NOT: {{vseti?vli|vl[1248]r|vs[1248]r}}
; CHECK: smt.vmadot {{v([02468]|[12][02468]|30)}}, {{v[0-9]+}}, {{v[0-9]+}}, i4
; CHECK-NOT: {{vseti?vli|vl[1248]r|vs[1248]r}}
; CHECK: bnez
define <vscale x 4 x i32> @i8_i4_hot_loop(<vscale x 4 x i32> %acc0, ptr %ap, ptr %bp, i64 %n) nounwind {
entry:
  %vl = call i64 @llvm.riscv.vsetvlimax.i64(i64 0, i64 0)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi <vscale x 4 x i32> [ %acc0, %entry ], [ %acc2, %loop ]
  %off = shl i64 %i, 7
  %pa = getelementptr i8, ptr %ap, i64 %off
  %pb = getelementptr i8, ptr %bp, i64 %off
  %a = call <vscale x 8 x i8> @llvm.riscv.vle.nxv8i8.i64(<vscale x 8 x i8> poison, ptr %pa, i64 %vl)
  %b = call <vscale x 8 x i8> @llvm.riscv.vle.nxv8i8.i64(<vscale x 8 x i8> poison, ptr %pb, i64 %vl)
  %acc1 = call <vscale x 4 x i32> @llvm.riscv.smt.vmadot(<vscale x 4 x i32> %acc, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b, i32 3)
  %acc2 = call <vscale x 4 x i32> @llvm.riscv.smt.vmadot(<vscale x 4 x i32> %acc1, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b, i32 2)
  %next = add nuw i64 %i, 1
  %rem = sub i64 %n, %next
  %cond = icmp ne i64 %rem, 0
  br i1 %cond, label %loop, label %exit, !llvm.loop !0
exit:
  ret <vscale x 4 x i32> %acc2
}

; 3. Slide, SP (i8 & i4), HP (e8, m1, vmask in v0/v1, vd/vs1/vs2 != v0/v1), even VRM2 pairs,
;    and explicit vse32.v (ZERO vs*r.v whole-register stores).
; CHECK-LABEL: test_slide_sp_hp_pack:
; CHECK-NOT: {{vl[1248]r|vs[1248]r}}
; CHECK-DAG: smt.vmadot.hp {{v([2-9]|[123][0-9])}}, {{v([2-9]|[123][0-9])}}, {{v([2-9]|[123][0-9])}}, v{{[01]}}, 7, i8
; CHECK-DAG: smt.vmadot2 {{v([02468]|[12][02468]|30)}}, {{v([02468]|[12][02468]|30)}}, {{v[0-9]+}}, i8
; CHECK-DAG: smt.vmadot.sp {{v([2468]|[12][02468]|30)}}, {{v([2468]|[12][02468]|30)}}, {{v([2-9]|[123][0-9])}}, v{{[01]}}, 3, i8
; CHECK-DAG: smt.vmadot.sp {{v([2468]|[12][02468]|30)}}, {{v([2468]|[12][02468]|30)}}, {{v([2-9]|[123][0-9])}}, v{{[01]}}, 1, i4
; CHECK-DAG: smt.vfwmadot1 {{v([02468]|[12][02468]|30)}}, {{v([02468]|[12][02468]|30)}}, {{v[0-9]+}}
; CHECK: vse32.v
; CHECK: vse32.v
; CHECK-NOT: {{vl[1248]r|vs[1248]r}}
; CHECK: ret
define <vscale x 4 x half> @test_slide_sp_hp_pack(
    <vscale x 4 x float> %facc, <vscale x 8 x half> %fa2, <vscale x 4 x half> %fb,
    <vscale x 4 x i32> %iacc, <vscale x 16 x i8> %ia2, <vscale x 8 x i8> %ib,
    <vscale x 8 x i8> %msk, <vscale x 4 x half> %hpacc, ptr %outf, ptr %outi) nounwind {
  %vl32m2 = call i64 @llvm.riscv.vsetvlimax.i64(i64 2, i64 1)
  %f1 = call <vscale x 4 x float> @llvm.riscv.smt.vfwmadot1(<vscale x 4 x float> %facc, <vscale x 8 x half> %fa2, <vscale x 4 x half> %fb)
  call void @llvm.riscv.vse.nxv4f32.i64(<vscale x 4 x float> %f1, ptr %outf, i64 %vl32m2)
  %i1 = call <vscale x 4 x i32> @llvm.riscv.smt.vmadot2(<vscale x 4 x i32> %iacc, <vscale x 16 x i8> %ia2, <vscale x 8 x i8> %ib)
  %i2 = call <vscale x 4 x i32> @llvm.riscv.smt.vmadot.sp(<vscale x 4 x i32> %i1, <vscale x 16 x i8> %ia2, <vscale x 8 x i8> %ib, <vscale x 8 x i8> %msk, i32 3, i32 3)
  %i3 = call <vscale x 4 x i32> @llvm.riscv.smt.vmadot.sp(<vscale x 4 x i32> %i2, <vscale x 16 x i8> %ia2, <vscale x 8 x i8> %ib, <vscale x 8 x i8> %msk, i32 1, i32 2)
  call void @llvm.riscv.vse.nxv4i32.i64(<vscale x 4 x i32> %i3, ptr %outi, i64 %vl32m2)
  %hp = call <vscale x 4 x half> @llvm.riscv.smt.vmadot.hp(<vscale x 4 x half> %hpacc, <vscale x 8 x i8> %ib, <vscale x 8 x i8> %ib, <vscale x 8 x i8> %msk, i32 7, i32 3)
  ret <vscale x 4 x half> %hp
}

; 4. VPACK/VUPACK/VNPACK multi-SEW (B37 compliance) with exact per-op SEW vsetvli and even VRM2 vd.
; CHECK-LABEL: test_vpack_sews:
; CHECK: vsetvli {{[a-z0-9]+}}, zero, e16, m1, ta, ma
; CHECK-NEXT: smt.vpack.vv {{v([02468]|[12][02468]|30)}}, {{v[0-9]+}}, {{v[0-9]+}}, 1
; CHECK: vsetvli {{[a-z0-9]+}}, zero, e8, m1, ta, ma
; CHECK-NEXT: smt.vpack.vv {{v([02468]|[12][02468]|30)}}, {{v[0-9]+}}, {{v[0-9]+}}, 0
; CHECK: smt.vnpack.vv {{v[0-9]+}}, {{v[0-9]+}}, {{v[0-9]+}}, 0
; CHECK: smt.vnpack4.vv {{v[0-9]+}}, {{v[0-9]+}}, {{v[0-9]+}}, 1
; CHECK: vsetvli {{[a-z0-9]+}}, zero, e32, m1, ta, ma
; CHECK-NEXT: smt.vupack.vv {{v([02468]|[12][02468]|30)}}, {{v[0-9]+}}, {{v[0-9]+}}, 2
; CHECK: ret
define <vscale x 8 x i8> @test_vpack_sews(
    <vscale x 8 x i8> %a8, <vscale x 8 x i8> %b8,
    <vscale x 4 x i16> %a16, <vscale x 4 x i16> %b16,
    <vscale x 2 x i32> %a32, <vscale x 2 x i32> %b32,
    ptr %o8, ptr %o16, ptr %o32) nounwind {
  %vl8m2 = call i64 @llvm.riscv.vsetvlimax.i64(i64 0, i64 1)
  %vl16m2 = call i64 @llvm.riscv.vsetvlimax.i64(i64 1, i64 1)
  %vl32m2 = call i64 @llvm.riscv.vsetvlimax.i64(i64 2, i64 1)
  %p8 = call <vscale x 16 x i8> @llvm.riscv.smt.vpack.nxv16i8(<vscale x 8 x i8> %a8, <vscale x 8 x i8> %b8, i32 0)
  call void @llvm.riscv.vse.nxv16i8.i64(<vscale x 16 x i8> %p8, ptr %o8, i64 %vl8m2)
  %p16 = call <vscale x 8 x i16> @llvm.riscv.smt.vpack.nxv8i16(<vscale x 4 x i16> %a16, <vscale x 4 x i16> %b16, i32 1)
  call void @llvm.riscv.vse.nxv8i16.i64(<vscale x 8 x i16> %p16, ptr %o16, i64 %vl16m2)
  %u32 = call <vscale x 4 x i32> @llvm.riscv.smt.vupack.nxv4i32(<vscale x 2 x i32> %a32, <vscale x 2 x i32> %b32, i32 2)
  call void @llvm.riscv.vse.nxv4i32.i64(<vscale x 4 x i32> %u32, ptr %o32, i64 %vl32m2)
  %np = call <vscale x 8 x i8> @llvm.riscv.smt.vnpack.nxv4i16(<vscale x 4 x i16> %a16, <vscale x 4 x i16> %b16, i32 0)
  %np4 = call <vscale x 8 x i8> @llvm.riscv.smt.vnpack4(<vscale x 8 x i8> %np, <vscale x 8 x i8> %b8, i32 1)
  ret <vscale x 8 x i8> %np4
}

; 5. Standard RVA23 system/cache/sync intrinsics: Zicbom, Zalrsc lr.d, Zawrs wrs.*, I/O + 0-mask fence.
; CHECK-LABEL: test_rva23_system_intrinsics:
; CHECK: cbo.clean (a0)
; CHECK: cbo.flush (a0)
; CHECK: fence rw, io
; CHECK: fence w, o
; CHECK: fence o, w
; CHECK: fence io, rw
; CHECK: fence 0, 0
; CHECK: cbo.inval (a0)
; CHECK: lr.d a0, (a0)
; CHECK: wrs.sto
; CHECK: wrs.nto
define i64 @test_rva23_system_intrinsics(ptr %p) nounwind {
  call void @llvm.riscv.zicbom.clean(ptr %p)
  call void @llvm.riscv.zicbom.flush(ptr %p)
  call void @llvm.riscv.fence(i32 3, i32 12)
  call void @llvm.riscv.fence(i32 1, i32 4)
  call void @llvm.riscv.fence(i32 4, i32 1)
  call void @llvm.riscv.fence(i32 12, i32 3)
  call void @llvm.riscv.fence(i32 0, i32 0)
  call void @llvm.riscv.zicbom.inval(ptr %p)
  %v = call i64 @llvm.riscv.lr.d(ptr %p)
  call void @llvm.riscv.wrs.sto()
  call void @llvm.riscv.wrs.nto()
  ret i64 %v
}

; 6. `-O3` optimization barrier regression:
;    - Store preceding `cbo.flush` MUST survive DSE (even before overwriting store!).
;    - Unused-result `lr.d` MUST survive DCE/CSE to arm the reservation for `wrs.sto`!
; OPT-LABEL: test_o3_preserves_store_before_flush_and_unused_lr:
; OPT: sd a1, 0(a0)
; OPT: cbo.flush (a0)
; OPT: sd a2, 0(a0)
; OPT: lr.d {{[a-z0-9]+}}, (a0)
; OPT: wrs.sto
; OPT: ret
define void @test_o3_preserves_store_before_flush_and_unused_lr(ptr %p, i64 %v1, i64 %v2) nounwind {
  store i64 %v1, ptr %p, align 8
  call void @llvm.riscv.zicbom.flush(ptr %p)
  store i64 %v2, ptr %p, align 8
  %unused_res = call i64 @llvm.riscv.lr.d(ptr %p)
  call void @llvm.riscv.wrs.sto()
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.unroll.disable"}
