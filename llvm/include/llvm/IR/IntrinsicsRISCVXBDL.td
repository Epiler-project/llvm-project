//===- IntrinsicsRISCVXBDL.td - BDLv1-mini XBDL Intrinsics -*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the BDLv1-mini (`-mcpu=bdl-v1-mini`) thin physical receiver
// target intrinsics (`@llvm.riscv.bdl.*`) covering domains D1-D6:
//   - D1 (`+xbdldma`): 5D DMA CSR/launch/group/event & atomic launch bundle
//   - D2-D4 (`+xbdlevt`): CPU/RVV/RVM hardware event synchronization
//   - D5 (`+xbdlztt`): Ztt V0.7 matrix tile/type/memory/MMA/status ISA
//   - D6 (`+xbdlrvv`): RVV Custom-2 SFU/Quant/vtredmv/vfpcfg/vbcfg & system ops
//
//===----------------------------------------------------------------------===//

let TargetPrefix = "riscv" in {

  //===--------------------------------------------------------------------===//
  // D1: 5D DMA Intrinsics (`0x0B, f3=000`, `+xbdldma`)
  //===--------------------------------------------------------------------===//

  def int_riscv_bdl_dmac_csrw :
      Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_dmac_csrr :
      Intrinsic<[llvm_i64_ty], [llvm_i32_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_dmac_csrc :
      Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_dmalaunch :
      Intrinsic<[], [llvm_i64_ty], [IntrHasSideEffects]>;

  def int_riscv_bdl_dma_g_commit :
      Intrinsic<[], [llvm_i32_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_dma_g_wait :
      Intrinsic<[llvm_i64_ty], [llvm_i32_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_dma_event_arrive :
      Intrinsic<[], [llvm_i32_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_dma_event_clear :
      Intrinsic<[], [llvm_i32_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_dma_event_inquire :
      Intrinsic<[llvm_i64_ty], [llvm_i32_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_dma_event_wait :
      Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  // Atomic DMA launch bundle:
  //   (clear_sticky: i32 {0,1}, evt_mode: i32 {0=none,1=arrive,2=wait,3=wait_clear},
  //    eid: i32 0..63, wait_shl2: i64, w1c_mask: i64, exec_pack: i64)
  // Expanded in RISCVExpandPseudoPreEmit (addPreEmitPass2) so post-RA scheduling
  // and MachineOutliner never split sticky-clear / event binding / dmalaunch.
  def int_riscv_bdl_dma_launch_bundle :
      Intrinsic<[],
                [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty,
                 llvm_i64_ty, llvm_i64_ty, llvm_i64_ty],
                [IntrHasSideEffects, IntrNoDuplicate, IntrConvergent,
                 ImmArg<ArgIndex<0>>, ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>]>;

  // Atomic PreEmit checked DMA status poll loop:
  //   (has_guard: i32 {0,1}, guard: i64, ch_mask: i32 {1,2,3},
  //    max_iters: i64, trap_on_err: i32 {0,1}) -> final DMA_STATUS (i64)
  // Expanded in RISCVExpandPseudoPreEmit so -O3 CFG passes and RegAlloc never
  // delete, duplicate, tail-merge, or stack-spill DMA_STATUS error/BUSY/DONE masks.
  def int_riscv_bdl_dma_poll_status :
      Intrinsic<[llvm_i64_ty],
                [llvm_i32_ty, llvm_i64_ty, llvm_i32_ty, llvm_i64_ty, llvm_i32_ty],
                [IntrHasSideEffects, IntrNoDuplicate, IntrConvergent,
                 ImmArg<ArgIndex<0>>, ImmArg<ArgIndex<2>>, ImmArg<ArgIndex<4>>]>;

  // Atomic PreEmit checked DMA group wait (`bdl.dma.g.wait` + `srli 16` + trap).
  def int_riscv_bdl_dma_g_wait_checked :
      Intrinsic<[llvm_i64_ty], [llvm_i32_ty],
                [IntrHasSideEffects, IntrNoDuplicate, IntrConvergent,
                 ImmArg<ArgIndex<0>>]>;

  //===--------------------------------------------------------------------===//
  // D2-D4: Hardware Event Intrinsics (`0x0B, f3=001/010/011`, `+xbdlevt`)
  //===--------------------------------------------------------------------===//

  // D2: Scalar CPU Event
  def int_riscv_bdl_event_ctrl0_write :
      Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_event_count_read :
      Intrinsic<[llvm_i64_ty], [llvm_i32_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  // Atomic PreEmit CPU monotonic event count poll (`bdl.event.count.r` + `bltu`).
  def int_riscv_bdl_event_cpu_poll_ge :
      Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
                [IntrHasSideEffects, IntrNoDuplicate, IntrConvergent,
                 ImmArg<ArgIndex<0>>]>;

  // D3: RVV Event
  def int_riscv_bdl_rvv_inquire_master_id :
      Intrinsic<[llvm_i64_ty], [llvm_i32_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_rvv_inquire_and_arrive :
      Intrinsic<[], [llvm_i32_ty],
                [IntrHasSideEffects, IntrNoDuplicate, IntrConvergent,
                 ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_rvv_inquire_and_arrive_dyn :
      Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
                [IntrHasSideEffects, IntrNoDuplicate, IntrConvergent,
                 ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_rvv_wfe :
      Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_rvv_clear :
      Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  // D4: RVM Event
  def int_riscv_bdl_rvm_arrive :
      Intrinsic<[], [llvm_i32_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_rvm_arrive_dyn :
      Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
                [IntrHasSideEffects, IntrNoDuplicate, IntrConvergent,
                 ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_rvm_wfe :
      Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
                [IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_rvm_inquire_phase :
      Intrinsic<[llvm_i64_ty], [llvm_i32_ty],
                [IntrHasSideEffects, IntrNoDuplicate, IntrConvergent,
                 ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_rvm_clear_and_fence :
      Intrinsic<[], [llvm_i32_ty],
                [IntrHasSideEffects, IntrNoDuplicate, IntrConvergent,
                 ImmArg<ArgIndex<0>>]>;

  //===--------------------------------------------------------------------===//
  // D5: Ztt V0.7 Matrix ISA Intrinsics (`0x2B, f3=000`, `+xbdlztt`)
  //===--------------------------------------------------------------------===//

  def int_riscv_bdl_ztt_msettilem :
      Intrinsic<[llvm_i64_ty], [llvm_i64_ty], [IntrNoMem, IntrHasSideEffects]>;

  def int_riscv_bdl_ztt_msettilek :
      Intrinsic<[llvm_i64_ty], [llvm_i64_ty], [IntrNoMem, IntrHasSideEffects]>;

  def int_riscv_bdl_ztt_msettilen :
      Intrinsic<[llvm_i64_ty], [llvm_i64_ty], [IntrNoMem, IntrHasSideEffects]>;

  def int_riscv_bdl_ztt_msetgroupmodei :
      Intrinsic<[], [llvm_i32_ty],
                [IntrNoMem, IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_ztt_msettyp :
      Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
                [IntrNoMem, IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_ztt_asettyp :
      Intrinsic<[], [llvm_i32_ty, llvm_i64_ty],
                [IntrNoMem, IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_ztt_mconv_ew :
      Intrinsic<[], [llvm_i32_ty, llvm_i32_ty],
                [IntrNoMem, IntrHasSideEffects, ImmArg<ArgIndex<0>>, ImmArg<ArgIndex<1>>]>;

  // Ztt memory intrinsics: IntrArgMemOnly constrains aliasing strictly to spm_ptr.
  def int_riscv_bdl_ztt_mls_st :
      Intrinsic<[], [llvm_i32_ty, llvm_ptr_ty, llvm_i64_ty],
                [IntrReadMem, IntrArgMemOnly, IntrHasSideEffects,
                 ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_ztt_mlfactor_mx :
      Intrinsic<[], [llvm_i32_ty, llvm_ptr_ty, llvm_i64_ty],
                [IntrReadMem, IntrArgMemOnly, IntrHasSideEffects,
                 ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_ztt_mlfactor_nv :
      Intrinsic<[], [llvm_i32_ty, llvm_ptr_ty, llvm_i64_ty],
                [IntrReadMem, IntrArgMemOnly, IntrHasSideEffects,
                 ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_ztt_mlsparse :
      Intrinsic<[], [llvm_i32_ty, llvm_ptr_ty, llvm_i64_ty],
                [IntrReadMem, IntrArgMemOnly, IntrHasSideEffects,
                 ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_ztt_mss_st :
      Intrinsic<[], [llvm_i32_ty, llvm_ptr_ty, llvm_i64_ty],
                [IntrWriteMem, IntrArgMemOnly, IntrHasSideEffects,
                 ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_ztt_mss_tst :
      Intrinsic<[], [llvm_i32_ty, llvm_ptr_ty, llvm_i64_ty],
                [IntrWriteMem, IntrArgMemOnly, IntrHasSideEffects,
                 ImmArg<ArgIndex<0>>]>;

  // Ztt 2D MMA compute
  def int_riscv_bdl_ztt_mmul_2d :
      Intrinsic<[], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                [IntrNoMem, IntrHasSideEffects,
                 ImmArg<ArgIndex<0>>, ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>]>;

  def int_riscv_bdl_ztt_mmulacc_2d :
      Intrinsic<[], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                [IntrNoMem, IntrHasSideEffects,
                 ImmArg<ArgIndex<0>>, ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>]>;

  def int_riscv_bdl_ztt_mmulsp_2d :
      Intrinsic<[], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                [IntrNoMem, IntrHasSideEffects,
                 ImmArg<ArgIndex<0>>, ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>]>;

  def int_riscv_bdl_ztt_mmulspacc_2d :
      Intrinsic<[], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                [IntrNoMem, IntrHasSideEffects,
                 ImmArg<ArgIndex<0>>, ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>]>;

  // Ztt amestatus CSR 0x800 (W0C)
  def int_riscv_bdl_ztt_csrr_amestatus :
      Intrinsic<[llvm_i64_ty], [], [IntrNoMem, IntrHasSideEffects]>;

  def int_riscv_bdl_ztt_clear_amestatus_w0c :
      Intrinsic<[], [], [IntrNoMem, IntrHasSideEffects]>;

  //===--------------------------------------------------------------------===//
  // D6: RVV Custom-2 (`0x5B`) & System Intrinsics (`+xbdlrvv`)
  //===--------------------------------------------------------------------===//

  // Control & private CSRs
  def int_riscv_bdl_vsetfpcfg :
      Intrinsic<[], [llvm_i32_ty],
                [IntrNoMem, IntrHasSideEffects, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_vbcfg :
      Intrinsic<[], [llvm_i64_ty], [IntrNoMem, IntrHasSideEffects]>;

  def int_riscv_bdl_csrw_vswizzle :
      Intrinsic<[], [llvm_i64_ty], [IntrHasSideEffects]>;

  def int_riscv_bdl_csrw_vread_transpose :
      Intrinsic<[], [llvm_i64_ty], [IntrHasSideEffects]>;

  def int_riscv_bdl_csrw_vmem_completion :
      Intrinsic<[], [llvm_i64_ty], [IntrHasSideEffects]>;

  def int_riscv_bdl_csrw_pma :
      Intrinsic<[], [llvm_i64_ty], [IntrHasSideEffects]>;

  def int_riscv_bdl_csrs_icache_prefetch :
      Intrinsic<[], [], [IntrNoMem, IntrHasSideEffects]>;

  def int_riscv_bdl_fence_i :
      Intrinsic<[], [], [IntrHasSideEffects]>;

  def int_riscv_bdl_ebreak32 :
      Intrinsic<[], [], [IntrNoReturn, IntrHasSideEffects]>;

  // RVV Custom-2 Vector Ops (polymorphic over fixed-length VLEN=256 and
  // scalable RVV container vectors; selected to RISCVVPseudo in ISel).

  // vsfu: (fn_0_7, src, vl) -> dst; masked: (fn_0_7, passthru, src, mask, vl) -> dst
  def int_riscv_bdl_vsfu :
      Intrinsic<[llvm_anyvector_ty],
                [llvm_i32_ty, LLVMMatchType<0>, llvm_i64_ty],
                [IntrNoMem, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_vsfu_mask :
      Intrinsic<[llvm_anyvector_ty],
                [llvm_i32_ty, LLVMMatchType<0>, LLVMMatchType<0>,
                 llvm_anyvector_ty, llvm_i64_ty],
                [IntrNoMem, ImmArg<ArgIndex<0>>]>;

  // vcvt_fp8: (fmt_0_1, src_16, vl) -> dst_i8
  def int_riscv_bdl_vcvt_fp8 :
      Intrinsic<[llvm_anyvector_ty],
                [llvm_i32_ty, llvm_anyvector_ty, llvm_i64_ty],
                [IntrNoMem, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_vcvt_fp8_mask :
      Intrinsic<[llvm_anyvector_ty],
                [llvm_i32_ty, LLVMMatchType<0>, llvm_anyvector_ty,
                 llvm_anyvector_ty, llvm_i64_ty],
                [IntrNoMem, ImmArg<ArgIndex<0>>]>;

  // vcvtm_scale: (mx_fmt_0_2, src_16, vl<=8) -> dst_i8
  // Compile-time proven 1 <= vl <= 8 is strictly enforced fail-closed in ISel.
  def int_riscv_bdl_vcvtm_scale :
      Intrinsic<[llvm_anyvector_ty],
                [llvm_i32_ty, llvm_anyvector_ty, llvm_i64_ty],
                [IntrNoMem, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_vcvtm_scale_mask :
      Intrinsic<[llvm_anyvector_ty],
                [llvm_i32_ty, LLVMMatchType<0>, llvm_anyvector_ty,
                 llvm_anyvector_ty, llvm_i64_ty],
                [IntrNoMem, ImmArg<ArgIndex<0>>]>;

  // vcvtm_quant: (fmt_0_2, src_16, scale_i8, vl) -> dst_i8
  def int_riscv_bdl_vcvtm_quant :
      Intrinsic<[llvm_anyvector_ty],
                [llvm_i32_ty, llvm_anyvector_ty, llvm_anyvector_ty, llvm_i64_ty],
                [IntrNoMem, ImmArg<ArgIndex<0>>]>;

  def int_riscv_bdl_vcvtm_quant_mask :
      Intrinsic<[llvm_anyvector_ty],
                [llvm_i32_ty, LLVMMatchType<0>, llvm_anyvector_ty,
                 llvm_anyvector_ty, llvm_anyvector_ty, llvm_i64_ty],
                [IntrNoMem, ImmArg<ArgIndex<0>>]>;

  // vcvtn_fp4: (src_16, scale_i8, vl) -> dst_i8
  def int_riscv_bdl_vcvtn_fp4 :
      Intrinsic<[llvm_anyvector_ty],
                [llvm_anyvector_ty, llvm_anyvector_ty, llvm_i64_ty],
                [IntrNoMem]>;

  def int_riscv_bdl_vcvtn_fp4_mask :
      Intrinsic<[llvm_anyvector_ty],
                [LLVMMatchType<0>, llvm_anyvector_ty, llvm_anyvector_ty,
                 llvm_anyvector_ty, llvm_i64_ty],
                [IntrNoMem]>;

  // vtredmv: (src_lmul1, vl) -> dst_lmul1_2_4_8 (strictly unmasked, @earlyclobber)
  def int_riscv_bdl_vtredmv :
      Intrinsic<[llvm_anyvector_ty],
                [llvm_anyvector_ty, llvm_i64_ty],
                [IntrNoMem]>;

} // TargetPrefix = "riscv"
