; RUN: split-file %s %t
; RUN: not --crash llc -mtriple=riscv64 -mcpu=bdl-v1-mini -O2 < %t/scale-vl9.ll 2>&1 \
; RUN:   | FileCheck -check-prefix=ERR-SCALE-VL %s
; RUN: not --crash llc -mtriple=riscv64 -mcpu=bdl-v1-mini -O2 < %t/scale-dyn.ll 2>&1 \
; RUN:   | FileCheck -check-prefix=ERR-SCALE-VL %s
; RUN: not --crash llc -mtriple=riscv64 -mcpu=bdl-v1-mini -O2 < %t/mlfactor-acc.ll 2>&1 \
; RUN:   | FileCheck -check-prefix=ERR-ZTT-MR5 %s

; ERR-SCALE-VL: bdl.vcvtm.scale requires compile-time proven 1 <= vl <= 8
; ERR-ZTT-MR5: Invalid mr5 register slot for BDL Ztt memory intrinsic

;--- scale-vl9.ll
define <16 x i8> @bad_scale_vl9(<16 x bfloat> %bf) #0 {
  %sc = call <16 x i8> @llvm.riscv.bdl.vcvtm.scale.v16i8.v16bf16(i32 0, <16 x bfloat> %bf, i64 9)
  ret <16 x i8> %sc
}
declare <16 x i8> @llvm.riscv.bdl.vcvtm.scale.v16i8.v16bf16(i32, <16 x bfloat>, i64)
attributes #0 = { nounwind vscale_range(4,4) }

;--- scale-dyn.ll
define <16 x i8> @bad_scale_dyn(<16 x bfloat> %bf, i64 %vl) #0 {
  %sc = call <16 x i8> @llvm.riscv.bdl.vcvtm.scale.v16i8.v16bf16(i32 0, <16 x bfloat> %bf, i64 %vl)
  ret <16 x i8> %sc
}
declare <16 x i8> @llvm.riscv.bdl.vcvtm.scale.v16i8.v16bf16(i32, <16 x bfloat>, i64)
attributes #0 = { nounwind vscale_range(4,4) }

;--- mlfactor-acc.ll
define void @bad_mlfactor_acc(ptr %spm, i64 %stride) #0 {
  call void @llvm.riscv.bdl.ztt.mlfactor.mx(i32 8, ptr %spm, i64 %stride)
  ret void
}
declare void @llvm.riscv.bdl.ztt.mlfactor.mx(i32, ptr, i64)
attributes #0 = { nounwind vscale_range(4,4) }
