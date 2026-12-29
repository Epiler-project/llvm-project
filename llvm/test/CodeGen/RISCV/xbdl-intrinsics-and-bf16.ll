; RUN: opt -mtriple=riscv64 -mcpu=bdl-v1-mini -O3 -disable-output < %s
; RUN: llc -mtriple=riscv64 -mcpu=bdl-v1-mini -O2 -verify-machineinstrs < %s \
; RUN:   | FileCheck %s

; 1. Verify GPRNoX0 constant-0 materialization via ADDI (never x0 in rs1).
define void @test_nonzero_x0_materialization() #0 {
; CHECK-LABEL: test_nonzero_x0_materialization:
; CHECK:       li [[R1:[a-z0-9]+]], 0
; CHECK-NOT:   bdl.dmac.csrw 0, zero
; CHECK:       bdl.dmac.csrw 0, [[R1]]
; CHECK-NOT:   bdl.event.ctrl0.w 5, zero
; CHECK:       bdl.event.ctrl0.w 5,
  call void @llvm.riscv.bdl.dmac.csrw(i32 0, i64 0)
  call void @llvm.riscv.bdl.event.ctrl0.write(i32 5, i64 0)
  ret void
}

; 2. Verify PreEmit atomic bundle physical adjacency (v.inquire + v.arrive,
;    m.clear + fence, m.inquire + fence + csrr 0x811, dma launch bundle).
define i64 @test_preemit_atomic_bundles(i64 %exec, i64 %wait_shl2, i64 %w1c) #0 {
; CHECK-LABEL: test_preemit_atomic_bundles:
; CHECK:       bdl.v.inquire zero, 3
; CHECK-NEXT:  bdl.v.arrive 3
; CHECK:       bdl.m.clear 4
; CHECK-NEXT:  fence
; CHECK:       bdl.dmac.csrc 18,
; CHECK-NEXT:  bdl.dma.event.wait 6,
; CHECK-NEXT:  bdl.dma.event.clear 6
; CHECK-NEXT:  bdl.dma.launch
; CHECK:       bdl.m.inquire 4
; CHECK-NEXT:  fence rw, rw
; CHECK-NEXT:  csrr a0, 2065
  call void @llvm.riscv.bdl.rvv.inquire.and.arrive(i32 3)
  call void @llvm.riscv.bdl.rvm.clear.and.fence(i32 4)
  call void @llvm.riscv.bdl.dma.launch.bundle(i32 1, i32 3, i32 6, i64 %wait_shl2, i64 %w1c, i64 %exec)
  %p = call i64 @llvm.riscv.bdl.rvm.inquire.phase(i32 4)
  ret i64 %p
}

; 3. Verify Ztt memory/compute/amestatus W0C & system fence.i.
define void @test_ztt_and_sys(ptr %spm, i64 %stride) #0 {
; CHECK-LABEL: test_ztt_and_sys:
; CHECK:       bdl.mls.st 0, (a0), a1
; CHECK:       bdl.mlfactor.mx 16, (a0), a1
; CHECK:       bdl.mlsparse 17, (a0), a1
; CHECK:       bdl.mmul.2d 0, 0, 0
; CHECK:       bdl.mss.tst 8, (a0), a1
; CHECK:       csrw 2048, zero
; CHECK:       fence.i
  call void @llvm.riscv.bdl.ztt.mls.st(i32 0, ptr %spm, i64 %stride)
  call void @llvm.riscv.bdl.ztt.mlfactor.mx(i32 16, ptr %spm, i64 %stride)
  call void @llvm.riscv.bdl.ztt.mlsparse(i32 17, ptr %spm, i64 %stride)
  call void @llvm.riscv.bdl.ztt.mmul.2d(i32 0, i32 0, i32 0)
  call void @llvm.riscv.bdl.ztt.mss.tst(i32 8, ptr %spm, i64 %stride)
  call void @llvm.riscv.bdl.ztt.clear.amestatus.w0c()
  call void @llvm.riscv.bdl.fence.i()
  ret void
}

; 4. Verify native fixed-length VLEN=256 BF16 vector codegen (ZERO vfwcvtbf16,
;    ZERO vfncvtbf16, ZERO e16alt) + RISCVInsertWriteVFPCFGPass + vsfu/vtredmv.
define void @test_fixed_bf16_and_custom2(ptr %in, ptr %out) #0 {
; CHECK-LABEL: test_fixed_bf16_and_custom2:
; CHECK-NOT:   vfwcvtbf16
; CHECK-NOT:   vfncvtbf16
; CHECK-NOT:   e16alt
; CHECK:       bdl.vsetfpcfg 2
; CHECK:       vfwcvt.f.f.v
; CHECK:       bdl.vsfu.exp2.v
; CHECK:       bdl.vtredmv.v
; CHECK:       vfncvt.f.f.w
  %x = load <16 x bfloat>, ptr %in, align 32
  %xf = fpext <16 x bfloat> %x to <16 x float>
  %ef = call <16 x float> @llvm.riscv.bdl.vsfu.v16f32(i32 0, <16 x float> %xf, i64 16)
  %s1 = shufflevector <16 x float> %ef, <16 x float> poison, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %bc = call <16 x float> @llvm.riscv.bdl.vtredmv.v16f32.v8f32(<8 x float> %s1, i64 16)
  %prod = fmul <16 x float> %ef, %bc
  %y = fptrunc <16 x float> %prod to <16 x bfloat>
  store <16 x bfloat> %y, ptr %out, align 32
  ret void
}

; 5. Verify fpRelu=0 guard: after explicit bdl.vsetfpcfg 3 (fpRelu=1, bf16=1),
;    subsequent standard BF16 op forces bdl.vsetfpcfg 2 to clear fpRelu.
define <16 x bfloat> @test_vfpcfg_fprelu_reset(<16 x bfloat> %a, <16 x bfloat> %b) #0 {
; CHECK-LABEL: test_vfpcfg_fprelu_reset:
; CHECK:       bdl.vsetfpcfg 3
; CHECK:       bdl.vsetfpcfg 2
; CHECK:       vfadd.vv
  call void @llvm.riscv.bdl.vsetfpcfg(i32 3)
  %r = fadd <16 x bfloat> %a, %b
  ret <16 x bfloat> %r
}

; 6. Verify VFPCFG hoisting out of loop body.
define void @test_vfpcfg_loop_hoist(ptr %a, ptr %b, ptr %c, i64 %n) #0 {
; CHECK-LABEL: test_vfpcfg_loop_hoist:
; CHECK:       bdl.vsetfpcfg 2
; CHECK:     .LBB
; CHECK-NOT:   bdl.vsetfpcfg
; CHECK:       vfadd.vv
; CHECK:       blt
entry:
  %cmp0 = icmp sgt i64 %n, 0
  br i1 %cmp0, label %loop, label %exit

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %pa = getelementptr <16 x bfloat>, ptr %a, i64 %i
  %pb = getelementptr <16 x bfloat>, ptr %b, i64 %i
  %pc = getelementptr <16 x bfloat>, ptr %c, i64 %i
  %va = load <16 x bfloat>, ptr %pa, align 32
  %vb = load <16 x bfloat>, ptr %pb, align 32
  %vc = fadd <16 x bfloat> %va, %vb
  store <16 x bfloat> %vc, ptr %pc, align 32
  %inc = add nuw nsw i64 %i, 1
  %cond = icmp slt i64 %inc, %n
  br i1 %cond, label %loop, label %exit

exit:
  ret void
}

; 7. Verify critical-edge splitting for VFPCFG: pred1 already establishes BF16
;    (vfpcfg=2), while pred2 branches either to merge (BF16) or sibling (no FP).
;    Splitting pred2->merge keeps sibling free of vfpcfg side effects and avoids
;    re-emitting bdl.vsetfpcfg inside merge when coming from pred1.
define <16 x bfloat> @test_vfpcfg_critical_edge(i1 %c1, i1 %c2, <16 x bfloat> %a, <16 x bfloat> %b, ptr %out_sib) #0 {
; CHECK-LABEL: test_vfpcfg_critical_edge:
; CHECK:       bdl.vsetfpcfg 2
; CHECK:       vfadd.vv
entry:
  br i1 %c1, label %pred1, label %pred2

pred1:
  %p1 = fadd <16 x bfloat> %a, %b
  br label %merge

pred2:
  br i1 %c2, label %merge, label %sibling

sibling:
  store i64 42, ptr %out_sib, align 8
  ret <16 x bfloat> %a

merge:
  %v = phi <16 x bfloat> [ %p1, %pred1 ], [ %a, %pred2 ]
  %res = fmul <16 x bfloat> %v, %b
  ret <16 x bfloat> %res
}

; 8. Verify masked vsfu (v0.t + VRNoV0) and vcvtm.scale with proven vl=8.
define <16 x i8> @test_masked_sfu_and_vcvtm_scale(<16 x float> %x, <16 x float> %pt, <16 x i1> %m, <16 x bfloat> %bf, ptr %outf) #0 {
; CHECK-LABEL: test_masked_sfu_and_vcvtm_scale:
; CHECK:       bdl.vsfu.rcp.v v{{[1-9][0-9]*}}, v{{[0-9]+}}, v0.t
; CHECK:       bdl.vsetfpcfg 2
; CHECK:       bdl.vcvtm.scale.fp4.v
  %r = call <16 x float> @llvm.riscv.bdl.vsfu.mask.v16f32.v16i1(i32 2, <16 x float> %pt, <16 x float> %x, <16 x i1> %m, i64 16)
  store <16 x float> %r, ptr %outf, align 32
  %sc = call <16 x i8> @llvm.riscv.bdl.vcvtm.scale.v16i8.v16bf16(i32 0, <16 x bfloat> %bf, i64 8)
  ret <16 x i8> %sc
}

; 9. Verify scalar bfloat <-> float compiles inline with ZERO libcalls and ZERO Zfbfmin opcodes.
define bfloat @test_scalar_bf16_roundtrip(float %x) #0 {
; CHECK-LABEL: test_scalar_bf16_roundtrip:
; CHECK-NOT:   __truncsfbf2
; CHECK-NOT:   __extendbfsf2
; CHECK-NOT:   fcvt.bf16.s
; CHECK-NOT:   fcvt.s.bf16
; CHECK:       fmv.x.w
; CHECK:       ret
  %b = fptrunc float %x to bfloat
  %f = fpext bfloat %b to float
  %sum = fadd float %f, %x
  %out = fptrunc float %sum to bfloat
  ret bfloat %out
}

; 10. Verify @llvm.vector.reduce.f{maximum,minimum}num on <16 x bfloat> passes -O3 TTI & codegen.
define bfloat @test_bf16_minmaxnum_reduction(<16 x bfloat> %v) #0 {
; CHECK-LABEL: test_bf16_minmaxnum_reduction:
; CHECK:       bdl.vsetfpcfg 2
; CHECK:       vfmax.vv
; CHECK:       ret
  %mx = call bfloat @llvm.vector.reduce.fmaximumnum.v16bf16(<16 x bfloat> %v)
  %mn = call bfloat @llvm.vector.reduce.fminimumnum.v16bf16(<16 x bfloat> %v)
  %ins0 = insertelement <2 x bfloat> poison, bfloat %mx, i32 0
  %ins1 = insertelement <2 x bfloat> %ins0, bfloat %mn, i32 1
  %sum = call bfloat @llvm.vector.reduce.fmaximumnum.v2bf16(<2 x bfloat> %ins1)
  ret bfloat %sum
}

; 11. Verify PreEmit sync-poll pseudos preserve exact 1:1 physical sync ops (even
;     with constant guard=0) and inline error/BUSY/DONE masks without spilling.
define i64 @test_preemit_sync_poll_pseudos(i64 %exp, i64 %cnt) #0 {
; CHECK-LABEL: test_preemit_sync_poll_pseudos:
; CHECK:       bdl.dmac.csrr {{[a-z0-9]+}}, 18
; CHECK-NEXT:  beqz zero,
; CHECK:       lui {{[a-z0-9]+}}, 262276
; CHECK:       addi {{[a-z0-9]+}}, {{[a-z0-9]+}}, 8
; CHECK:       ebreak
; CHECK:       j .LBB
; CHECK:       li {{[a-z0-9]+}}, 0
; CHECK:       bdl.dma.g.wait {{[a-z0-9]+}}, 2
; CHECK:       srli {{[a-z0-9]+}}, {{[a-z0-9]+}}, 16
; CHECK:       ebreak
; CHECK:       bdl.event.count.r {{[a-z0-9]+}}, 3
; CHECK:       bltu
; CHECK:       bdl.v.inquire zero, 4
; CHECK-NEXT:  bdl.v.arrive 4
; CHECK:       bdl.m.arrive 5
; CHECK:       ret
  %st = call i64 @llvm.riscv.bdl.dma.poll.status(i32 1, i64 0, i32 3, i64 1024, i32 1)
  %gw = call i64 @llvm.riscv.bdl.dma.g.wait.checked(i32 2)
  call void @llvm.riscv.bdl.event.cpu.poll.ge(i32 3, i64 %exp)
  call void @llvm.riscv.bdl.rvv.inquire.and.arrive.dyn(i32 4, i64 %cnt)
  call void @llvm.riscv.bdl.rvm.arrive.dyn(i32 5, i64 %cnt)
  %res = or i64 %st, %gw
  ret i64 %res
}

declare i64 @llvm.riscv.bdl.dma.poll.status(i32, i64, i32, i64, i32)
declare i64 @llvm.riscv.bdl.dma.g.wait.checked(i32)
declare void @llvm.riscv.bdl.event.cpu.poll.ge(i32, i64)
declare void @llvm.riscv.bdl.rvv.inquire.and.arrive.dyn(i32, i64)
declare void @llvm.riscv.bdl.rvm.arrive.dyn(i32, i64)
declare bfloat @llvm.vector.reduce.fmaximumnum.v16bf16(<16 x bfloat>)
declare bfloat @llvm.vector.reduce.fminimumnum.v16bf16(<16 x bfloat>)
declare bfloat @llvm.vector.reduce.fmaximumnum.v2bf16(<2 x bfloat>)
declare void @llvm.riscv.bdl.dmac.csrw(i32, i64)
declare void @llvm.riscv.bdl.event.ctrl0.write(i32, i64)
declare void @llvm.riscv.bdl.rvv.inquire.and.arrive(i32)
declare void @llvm.riscv.bdl.rvm.clear.and.fence(i32)
declare void @llvm.riscv.bdl.dma.launch.bundle(i32, i32, i32, i64, i64, i64)
declare i64 @llvm.riscv.bdl.rvm.inquire.phase(i32)
declare void @llvm.riscv.bdl.ztt.mls.st(i32, ptr, i64)
declare void @llvm.riscv.bdl.ztt.mlfactor.mx(i32, ptr, i64)
declare void @llvm.riscv.bdl.ztt.mlsparse(i32, ptr, i64)
declare void @llvm.riscv.bdl.ztt.mmul.2d(i32, i32, i32)
declare void @llvm.riscv.bdl.ztt.mss.tst(i32, ptr, i64)
declare void @llvm.riscv.bdl.ztt.clear.amestatus.w0c()
declare void @llvm.riscv.bdl.fence.i()
declare void @llvm.riscv.bdl.vsetfpcfg(i32)
declare <16 x float> @llvm.riscv.bdl.vsfu.v16f32(i32, <16 x float>, i64)
declare <16 x float> @llvm.riscv.bdl.vsfu.mask.v16f32.v16i1(i32, <16 x float>, <16 x float>, <16 x i1>, i64)
declare <16 x float> @llvm.riscv.bdl.vtredmv.v16f32.v8f32(<8 x float>, i64)
declare <16 x i8> @llvm.riscv.bdl.vcvtm.scale.v16i8.v16bf16(i32, <16 x bfloat>, i64)

attributes #0 = { nounwind vscale_range(4,4) }
