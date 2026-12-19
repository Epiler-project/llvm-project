//===- IntrinsicsRISCVTX.td - Dayan RVTNG v2 TX intrinsics -*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the typed OpenDayan (RVTNG v2) TX accelerator intrinsics
// for RISC-V. All immediate operands carry ImmArg and all intrinsics carry
// IntrHasSideEffects (with memory properties matching each instruction's
// mayLoad/mayStore flags) so LLVM preserves exact hardware command ordering
// and lowers directly to MC instructions without InlineAsm.
//
//===----------------------------------------------------------------------===//

let TargetPrefix = "riscv" in {

  // Helper classes for common TX intrinsic operand shapes.
  // MemProps selects memory effect matching the lowered MC instruction:
  //   [IntrNoMem]    -> mayLoad = 0, mayStore = 0
  //   [IntrReadMem]  -> mayLoad = 1, mayStore = 0
  //   [IntrWriteMem] -> mayLoad = 0, mayStore = 1
  //   []             -> mayLoad = 1, mayStore = 1
  class RISCVTXReadNoArg<list<IntrinsicProperty> MemProps = [IntrNoMem]>
      : Intrinsic<[llvm_i64_ty], [],
                  !listconcat([IntrHasSideEffects], MemProps)>;

  class RISCVTXRead1Imm<list<IntrinsicProperty> MemProps = [IntrNoMem]>
      : Intrinsic<[llvm_i64_ty], [llvm_i32_ty],
                  !listconcat([IntrHasSideEffects, ImmArg<ArgIndex<0>>],
                              MemProps)>;

  class RISCVTXRead2Imm<list<IntrinsicProperty> MemProps = [IntrNoMem]>
      : Intrinsic<[llvm_i64_ty], [llvm_i32_ty, llvm_i32_ty],
                  !listconcat([IntrHasSideEffects, ImmArg<ArgIndex<0>>,
                               ImmArg<ArgIndex<1>>], MemProps)>;

  class RISCVTXVoid1Reg<list<IntrinsicProperty> MemProps = [IntrNoMem]>
      : Intrinsic<[], [llvm_i64_ty],
                  !listconcat([IntrHasSideEffects], MemProps)>;

  class RISCVTXVoid1Reg1Imm<list<IntrinsicProperty> MemProps = [IntrNoMem]>
      : Intrinsic<[], [llvm_i64_ty, llvm_i32_ty],
                  !listconcat([IntrHasSideEffects, ImmArg<ArgIndex<1>>],
                              MemProps)>;

  class RISCVTXVoid1Reg2Imm<list<IntrinsicProperty> MemProps = [IntrNoMem]>
      : Intrinsic<[], [llvm_i64_ty, llvm_i32_ty, llvm_i32_ty],
                  !listconcat([IntrHasSideEffects, ImmArg<ArgIndex<1>>,
                               ImmArg<ArgIndex<2>>], MemProps)>;

  class RISCVTXVoid1Reg3Imm<list<IntrinsicProperty> MemProps = [IntrNoMem]>
      : Intrinsic<[], [llvm_i64_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                  !listconcat([IntrHasSideEffects, ImmArg<ArgIndex<1>>,
                               ImmArg<ArgIndex<2>>, ImmArg<ArgIndex<3>>],
                              MemProps)>;

  class RISCVTXVoid1Reg4Imm<list<IntrinsicProperty> MemProps = [IntrNoMem]>
      : Intrinsic<[],
                  [llvm_i64_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty,
                   llvm_i32_ty],
                  !listconcat([IntrHasSideEffects, ImmArg<ArgIndex<1>>,
                               ImmArg<ArgIndex<2>>, ImmArg<ArgIndex<3>>,
                               ImmArg<ArgIndex<4>>], MemProps)>;

  class RISCVTXVoid2Reg1Imm<list<IntrinsicProperty> MemProps = []>
      : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i32_ty],
                  !listconcat([IntrHasSideEffects, ImmArg<ArgIndex<2>>],
                              MemProps)>;

  class RISCVTXVoid3Reg1Imm<list<IntrinsicProperty> MemProps = []>
      : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty, llvm_i32_ty],
                  !listconcat([IntrHasSideEffects, ImmArg<ArgIndex<3>>],
                              MemProps)>;

  class RISCVTXVoid3Reg2Imm<list<IntrinsicProperty> MemProps = []>
      : Intrinsic<[],
                  [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty, llvm_i32_ty,
                   llvm_i32_ty],
                  !listconcat([IntrHasSideEffects, ImmArg<ArgIndex<3>>,
                               ImmArg<ArgIndex<4>>], MemProps)>;

  class RISCVTXVoid2Imm<list<IntrinsicProperty> MemProps = [IntrNoMem]>
      : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty],
                  !listconcat([IntrHasSideEffects, ImmArg<ArgIndex<0>>,
                               ImmArg<ArgIndex<1>>], MemProps)>;

  class RISCVTXVoid3Imm<list<IntrinsicProperty> MemProps = [IntrNoMem]>
      : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                  !listconcat([IntrHasSideEffects, ImmArg<ArgIndex<0>>,
                               ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>],
                              MemProps)>;

  class RISCVTXVoid4Imm<list<IntrinsicProperty> MemProps = [IntrNoMem]>
      : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                  !listconcat([IntrHasSideEffects, ImmArg<ArgIndex<0>>,
                               ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>,
                               ImmArg<ArgIndex<3>>], MemProps)>;

  class RISCVTXVoid5Imm<list<IntrinsicProperty> MemProps = [IntrNoMem]>
      : Intrinsic<[],
                  [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty,
                   llvm_i32_ty],
                  !listconcat([IntrHasSideEffects, ImmArg<ArgIndex<0>>,
                               ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>,
                               ImmArg<ArgIndex<3>>, ImmArg<ArgIndex<4>>],
                              MemProps)>;

  //===--------------------------------------------------------------------===//
  // 1. Base TCSR & Global Scoreboard (txbase / ztxbase)
  //===--------------------------------------------------------------------===//

  // (imm_unit: uimm4, imm_addr: uimm10) -> i64
  def int_riscv_tx_tcsr_read  : RISCVTXRead2Imm;
  // (val: i64, imm_unit: uimm4, imm_addr: uimm10) -> void
  def int_riscv_tx_tcsr_write : RISCVTXVoid1Reg2Imm;
  // () -> i64
  def int_riscv_tx_sb_get_any : RISCVTXReadNoArg;

  //===--------------------------------------------------------------------===//
  // 2. LSU DMA, TCSR & Scoreboard (txlsu / ztxlsu)
  //===--------------------------------------------------------------------===//

  // (dst: i64, src: i64, imm_group: uimm3) -> void (mayLoad=1, mayStore=1)
  def int_riscv_tx_lsu_dma_u2u    : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_u2u_g  : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_u2u_s  : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_u2u_sg : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_u2d    : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_u2d_g  : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_u2d_s  : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_u2d_sg : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_d2u    : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_d2u_g  : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_d2u_s  : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_d2u_sg : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_d2d    : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_d2d_g  : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_d2d_s  : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_lsu_dma_d2d_sg : RISCVTXVoid2Reg1Imm;

  // (imm_addr: uimm8) -> i64 / (val: i64, imm_addr: uimm8) -> void
  def int_riscv_tx_lsu_tcsr_read  : RISCVTXRead1Imm;
  def int_riscv_tx_lsu_tcsr_write : RISCVTXVoid1Reg1Imm;
  def int_riscv_tx_lsu_sb_produce : RISCVTXVoid1Reg;
  def int_riscv_tx_lsu_sb_bar     : RISCVTXReadNoArg;

  //===--------------------------------------------------------------------===//
  // 3. MAT Engine, TCSR & Scoreboard (txmat / ztxmat)
  //===--------------------------------------------------------------------===//

  // (dst_u: i64, lhs_u: i64, rhs_u: i64, imm_group: uimm3) -> void
  def int_riscv_tx_mat_mm      : RISCVTXVoid3Reg1Imm;
  def int_riscv_tx_mat_mma     : RISCVTXVoid3Reg1Imm;
  def int_riscv_tx_mat_conv2d  : RISCVTXVoid3Reg1Imm;
  def int_riscv_tx_mat_conv2da : RISCVTXVoid3Reg1Imm;
  // (rs1: i64, rs2: i64, imm_group: uimm3) -> void (mayLoad=0, mayStore=0)
  def int_riscv_tx_mat_setptr  : RISCVTXVoid2Reg1Imm<[IntrNoMem]>;

  // (imm_addr: uimm10) -> i64 / (val: i64, imm_addr: uimm10) -> void
  def int_riscv_tx_mat_tcsr_read  : RISCVTXRead1Imm;
  def int_riscv_tx_mat_tcsr_write : RISCVTXVoid1Reg1Imm;
  def int_riscv_tx_mat_sb_produce : RISCVTXVoid1Reg;
  def int_riscv_tx_mat_sb_bar     : RISCVTXReadNoArg;

  //===--------------------------------------------------------------------===//
  // 4. MACRO 64-bit Engine, TCSR & Scoreboard (txmacro / ztxmacro)
  //===--------------------------------------------------------------------===//

  // Elementwise: (dst: i64, src0: i64, src1: i64, imm_group: uimm3) -> void
  foreach mode = ["vv", "sv", "iv"] in {
    foreach op = ["add", "sub", "mul", "max", "min"] in {
      foreach dt = ["fp32", "s32", "u32"] in {
        def "int_riscv_tx_macro_elemwise_" # mode # "_" # op # "_" # dt
            : RISCVTXVoid3Reg1Imm;
      }
    }
  }

  // Shuffle compress: (dst: i64, src0: i64, src1: i64, imm_group: uimm3) -> void
  def int_riscv_tx_macro_shuffle_compress : RISCVTXVoid3Reg1Imm;

  // Convert (<dst>_<src>): (dst: i64, src: i64, imm_group: uimm3) -> void
  def int_riscv_tx_macro_convert_fp32_s32   : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_s32_fp32   : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_s16_s32    : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_bf16_fp32  : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_fp32_bf16  : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_s32_s16    : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_mxfp8_bf16 : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_s8_s16     : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_s16_s8     : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_bf16_s8    : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_bf16_u8    : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_fp8_s4     : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_fp8_u4     : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_fp32_fp8   : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_convert_fp32_fp16  : RISCVTXVoid2Reg1Imm;

  // Reduce 2-pointer: (dst: i64, src: i64, imm_group: uimm3) -> void
  def int_riscv_tx_macro_reduce_add_s32  : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_reduce_add_fp32 : RISCVTXVoid2Reg1Imm;

  // Reduce 3-pointer:
  // (dst: i64, src0: i64, src1: i64, imm_group: uimm3, imm_index: uimm1) -> void
  def int_riscv_tx_macro_reduce_max_fp32 : RISCVTXVoid3Reg2Imm;
  def int_riscv_tx_macro_reduce_min_fp32 : RISCVTXVoid3Reg2Imm;
  def int_riscv_tx_macro_reduce_max_s32  : RISCVTXVoid3Reg2Imm;
  def int_riscv_tx_macro_reduce_min_s32  : RISCVTXVoid3Reg2Imm;

  // SFU (FP32): (dst: i64, src: i64, imm_group: uimm3) -> void
  def int_riscv_tx_macro_sfu_log2  : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_sfu_exp2  : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_sfu_sin   : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_sfu_cos   : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_sfu_rsqrt : RISCVTXVoid2Reg1Imm;
  def int_riscv_tx_macro_sfu_recip : RISCVTXVoid2Reg1Imm;

  // (imm_addr: uimm10) -> i64 / (val: i64, imm_addr: uimm10) -> void
  def int_riscv_tx_macro_tcsr_read  : RISCVTXRead1Imm;
  def int_riscv_tx_macro_tcsr_write : RISCVTXVoid1Reg1Imm;
  def int_riscv_tx_macro_sb_produce : RISCVTXVoid1Reg;
  def int_riscv_tx_macro_sb_bar     : RISCVTXReadNoArg;

  //===--------------------------------------------------------------------===//
  // 5. VEC 32-bit FlexVec Micro-Instructions, TCSR & Scoreboard (txvec / ztxvec)
  //===--------------------------------------------------------------------===//

  // TCSR & Scoreboard
  def int_riscv_tx_vec_tcsr_read  : RISCVTXRead1Imm;
  def int_riscv_tx_vec_tcsr_write : RISCVTXVoid1Reg1Imm;
  def int_riscv_tx_vec_sb_produce : RISCVTXVoid1Reg;
  def int_riscv_tx_vec_sb_bar     : RISCVTXReadNoArg;

  // Vector-Vector Int32 ALU
  // (vb: uimm1, vrs1: uimm5, vrs2: uimm5, lut: uimm4) -> void
  def int_riscv_tx_vec_vv_int32_bitwise : RISCVTXVoid4Imm;
  // (vb: uimm1, vrs1: uimm5, vrs2: uimm5) -> void
  def int_riscv_tx_vec_vv_int32_rol    : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_vv_int32_sll    : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_vv_int32_sra    : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_vv_int32_srl    : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_vv_int32_add    : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_vv_int32_sub    : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_vv_int32_mulu24 : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_vv_int32_mul24  : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_vv_int32_maxu   : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_vv_int32_minu   : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_vv_int32_max    : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_vv_int32_min    : RISCVTXVoid3Imm;

  // Vector-Vector FP32 ALU: (vb: uimm1, vrs1: uimm5, vrs2: uimm5, rm: uimm3)
  def int_riscv_tx_vec_vv_fp32_add : RISCVTXVoid4Imm;
  def int_riscv_tx_vec_vv_fp32_sub : RISCVTXVoid4Imm;
  def int_riscv_tx_vec_vv_fp32_mul : RISCVTXVoid4Imm;
  def int_riscv_tx_vec_vv_fp32_max : RISCVTXVoid4Imm;
  def int_riscv_tx_vec_vv_fp32_min : RISCVTXVoid4Imm;

  // Vector-Vector Mux & Compare
  // (vb: uimm1, vrs1: uimm5, vrs2: uimm5, s2: uimm3)
  def int_riscv_tx_vec_vv_mux2      : RISCVTXVoid4Imm;
  // (vrs1: uimm5, vrs2: uimm5, sd: uimm3, cmp: uimm3)
  def int_riscv_tx_vec_vv_int32_cmp : RISCVTXVoid4Imm;
  def int_riscv_tx_vec_vv_fp32_cmp  : RISCVTXVoid4Imm;

  // Vector Unary Shift & SFU
  // (vb: uimm1, vrs1: uimm5, sft: uimm5)
  def int_riscv_tx_vec_v_int32_sll   : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_v_int32_sra   : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_v_int32_srl   : RISCVTXVoid3Imm;
  // (vb: uimm1, vrs1: uimm5, op: rvt_sfu_op in {0..5, 32..33})
  def int_riscv_tx_vec_v_float32_sfu : RISCVTXVoid3Imm;

  // Vector Convert: (vb: uimm1, vrs1: uimm5, rm: uimm3)
  def int_riscv_tx_vec_cvt_fp32_int32 : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_cvt_s32_fp32   : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_cvt_fp32_fp16  : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_cvt_fp32_bf16  : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_cvt_fp16_fp32  : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_cvt_bf16_fp32  : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_cvt_mxfp8_bf16 : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_cvt_mxfp4_bf16 : RISCVTXVoid3Imm;

  // FlexVec Scalar Unit
  // (sd: uimm3, s1: uimm3, s2: uimm3)
  def int_riscv_tx_vec_s_int32_rol : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_s_int32_sll : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_s_int32_sra : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_s_int32_srl : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_s_int32_add : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_s_int32_sub : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_s_int32_mul : RISCVTXVoid3Imm;
  // (sd: uimm3, dim: uimm2)
  def int_riscv_tx_vec_s_iter_getdim : RISCVTXVoid2Imm;
  // (sd: uimm3, s1: uimm3, s2: uimm3, sel: uimm2)
  def int_riscv_tx_vec_s_iter_gets   : RISCVTXVoid4Imm;
  def int_riscv_tx_vec_s_iter_getv   : RISCVTXVoid4Imm;
  // (sd: uimm3, s1: uimm3, s2: uimm3, lut: uimm4)
  def int_riscv_tx_vec_s_bitwise     : RISCVTXVoid4Imm;
  // (target: simm8, s1: uimm3, s2: uimm3)
  def int_riscv_tx_vec_s_bitwise_beq : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_s_bitwise_bne : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_s_int32_blt   : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_s_int32_bge   : RISCVTXVoid3Imm;

  // FlexVec LSU Loads (mayLoad=1, mayStore=0)
  // (rd: i64, vb: uimm1, sel: uimm2)
  def int_riscv_tx_vec_lsu_u2v             : RISCVTXVoid1Reg2Imm<[IntrReadMem]>;
  def int_riscv_tx_vec_lsu_sm2v            : RISCVTXVoid1Reg2Imm<[IntrReadMem]>;
  def int_riscv_tx_vec_lsu_u2v_broadcast32 : RISCVTXVoid1Reg2Imm<[IntrReadMem]>;
  def int_riscv_tx_vec_lsu_sm2v_broadcast32 : RISCVTXVoid1Reg2Imm<[IntrReadMem]>;
  def int_riscv_tx_vec_lsu_g2v_broadcast32 : RISCVTXVoid1Reg2Imm<[IntrReadMem]>;
  // (vb: uimm1, sel: uimm2, s1: uimm3)
  def int_riscv_tx_vec_lsu_s2v_broadcast32 : RISCVTXVoid3Imm<[IntrReadMem]>;
  // (rd: i64, sd: uimm3, sel: uimm2)
  def int_riscv_tx_vec_lsu_u2s             : RISCVTXVoid1Reg2Imm<[IntrReadMem]>;
  def int_riscv_tx_vec_lsu_sm2s            : RISCVTXVoid1Reg2Imm<[IntrReadMem]>;
  // (rd: i64, sd: uimm3)
  def int_riscv_tx_vec_lsu_g2s             : RISCVTXVoid1Reg1Imm<[IntrReadMem]>;

  // FlexVec LSU Masked Loads (mayLoad=1, mayStore=0)
  // (rd: i64, vb: uimm1, vrs1: uimm5, s2: uimm3)
  def int_riscv_tx_vec_lsu_u2v_mask             : RISCVTXVoid1Reg3Imm<[IntrReadMem]>;
  def int_riscv_tx_vec_lsu_sm2v_mask            : RISCVTXVoid1Reg3Imm<[IntrReadMem]>;
  def int_riscv_tx_vec_lsu_u2v_mask_broadcast32 : RISCVTXVoid1Reg3Imm<[IntrReadMem]>;
  def int_riscv_tx_vec_lsu_sm2v_mask_broadcast32 : RISCVTXVoid1Reg3Imm<[IntrReadMem]>;
  def int_riscv_tx_vec_lsu_g2v_mask_broadcast32 : RISCVTXVoid1Reg3Imm<[IntrReadMem]>;
  // (vb: uimm1, vrs1: uimm5, s2: uimm3, s1: uimm3)
  def int_riscv_tx_vec_lsu_s2v_mask_broadcast32 : RISCVTXVoid4Imm<[IntrReadMem]>;

  // FlexVec LSU Stores (mayLoad=0, mayStore=1)
  // (rd: i64, vrs1: uimm5, sel: uimm2)
  def int_riscv_tx_vec_lsu_v2u      : RISCVTXVoid1Reg2Imm<[IntrWriteMem]>;
  def int_riscv_tx_vec_lsu_v2sm     : RISCVTXVoid1Reg2Imm<[IntrWriteMem]>;
  def int_riscv_tx_vec_lsu_s2u      : RISCVTXVoid1Reg2Imm<[IntrWriteMem]>;
  def int_riscv_tx_vec_lsu_s2sm     : RISCVTXVoid1Reg2Imm<[IntrWriteMem]>;
  // (rd: i64, vrs1: uimm5, sel: uimm2, s2: uimm3)
  def int_riscv_tx_vec_lsu_v2u_mask : RISCVTXVoid1Reg3Imm<[IntrWriteMem]>;
  def int_riscv_tx_vec_lsu_v2sm_mask : RISCVTXVoid1Reg3Imm<[IntrWriteMem]>;

  // FlexVec Sparse & Dynamic Sparse Memory / Atomics (mayLoad=1, mayStore=1)
  // (rd: i64, vb: uimm1, vrs1: uimm5, vrs2: uimm5, s2: uimm3)
  def int_riscv_tx_vec_sm2v_sparse           : RISCVTXVoid1Reg4Imm<[]>;
  def int_riscv_tx_vec_v2sm_sparse_int32_add : RISCVTXVoid1Reg4Imm<[]>;
  def int_riscv_tx_vec_v2sm_sparse_int32_and : RISCVTXVoid1Reg4Imm<[]>;
  def int_riscv_tx_vec_v2sm_sparse_int32_or  : RISCVTXVoid1Reg4Imm<[]>;
  def int_riscv_tx_vec_v2sm_sparse_int32_xor : RISCVTXVoid1Reg4Imm<[]>;
  // (rd: i64, vrs1: uimm5, vrs2: uimm5, s2: uimm3)
  def int_riscv_tx_vec_v2sm_sparse           : RISCVTXVoid1Reg3Imm<[]>;
  // (vb: uimm1, vrs1: uimm5, vrs2: uimm5, s2: uimm3, s1: uimm3)
  def int_riscv_tx_vec_sm2v_dyn              : RISCVTXVoid5Imm<[]>;
  def int_riscv_tx_vec_v2sm_dyn_int32_add    : RISCVTXVoid5Imm<[]>;
  def int_riscv_tx_vec_v2sm_dyn_int32_and    : RISCVTXVoid5Imm<[]>;
  def int_riscv_tx_vec_v2sm_dyn_int32_or     : RISCVTXVoid5Imm<[]>;
  def int_riscv_tx_vec_v2sm_dyn_int32_xor    : RISCVTXVoid5Imm<[]>;
  // (vrs1: uimm5, vrs2: uimm5, s2: uimm3, s1: uimm3)
  def int_riscv_tx_vec_v2sm_dyn              : RISCVTXVoid4Imm<[]>;

  // FlexVec Shuffle (mayLoad=0, mayStore=0)
  // (rd: i64, vb: uimm1, vrs1: uimm5)
  def int_riscv_tx_vec_shuffle_xor           : RISCVTXVoid1Reg2Imm;
  def int_riscv_tx_vec_shuffle_ror           : RISCVTXVoid1Reg2Imm;
  def int_riscv_tx_vec_shuffle_broadcast     : RISCVTXVoid1Reg2Imm;
  def int_riscv_tx_vec_shuffle_compress      : RISCVTXVoid1Reg2Imm;
  // (vb: uimm1, vrs1: uimm5, s1: uimm3)
  def int_riscv_tx_vec_shuffle_xor_dyn       : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_shuffle_ror_dyn       : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_shuffle_broadcast_dyn : RISCVTXVoid3Imm;
  def int_riscv_tx_vec_shuffle_compress_dyn  : RISCVTXVoid3Imm;

} // TargetPrefix = "riscv"
