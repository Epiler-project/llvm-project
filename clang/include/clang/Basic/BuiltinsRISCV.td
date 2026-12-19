//==- BuiltinsRISCV.td - RISC-V Builtin function database ---*- tablegen -*-==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the RISC-V-specific builtin function database.
//
//===----------------------------------------------------------------------===//

include "clang/Basic/BuiltinsBase.td"

class RISCVBuiltin<string prototype, string features = ""> : TargetBuiltin {
  let Spellings = ["__builtin_riscv_" # NAME];
  let Prototype = prototype;
  let Features = features;
}

let Attributes = [NoThrow, Const] in {
//===----------------------------------------------------------------------===//
// Zbb extension.
//===----------------------------------------------------------------------===//
def orc_b_32 : RISCVBuiltin<"unsigned int(unsigned int)", "zbb">;
def orc_b_64 : RISCVBuiltin<"uint64_t(uint64_t)", "zbb,64bit">;
def clz_32 : RISCVBuiltin<"unsigned int(unsigned int)", "zbb|xtheadbb">;
def clz_64 : RISCVBuiltin<"unsigned int(uint64_t)", "zbb|xtheadbb,64bit">;
def ctz_32 : RISCVBuiltin<"unsigned int(unsigned int)", "zbb">;
def ctz_64 : RISCVBuiltin<"unsigned int(uint64_t)", "zbb,64bit">;

//===----------------------------------------------------------------------===//
// Zbc or Zbkc extension.
//===----------------------------------------------------------------------===//
def clmul_32 : RISCVBuiltin<"unsigned int(unsigned int, unsigned int)", "zbc|zbkc">;
def clmul_64 : RISCVBuiltin<"uint64_t(uint64_t, uint64_t)", "zbc|zbkc,64bit">;
def clmulh_32 : RISCVBuiltin<"unsigned int(unsigned int, unsigned int)", "zbc|zbkc,32bit">;
def clmulh_64 : RISCVBuiltin<"uint64_t(uint64_t, uint64_t)", "zbc|zbkc,64bit">;
def clmulr_32 : RISCVBuiltin<"unsigned int(unsigned int, unsigned int)", "zbc,32bit">;
def clmulr_64 : RISCVBuiltin<"uint64_t(uint64_t, uint64_t)", "zbc,64bit">;

//===----------------------------------------------------------------------===//
// Zbkx extension.
//===----------------------------------------------------------------------===//
let Features = "zbkx,32bit" in {
def xperm4_32 : RISCVBuiltin<"unsigned int(unsigned int, unsigned int)">;
def xperm8_32 : RISCVBuiltin<"unsigned int(unsigned int, unsigned int)">;
} // Features = "zbkx,32bit"

let Features = "zbkx,64bit" in {
def xperm4_64 : RISCVBuiltin<"uint64_t(uint64_t, uint64_t)">;
def xperm8_64 : RISCVBuiltin<"uint64_t(uint64_t, uint64_t)">;
} // Features = "zbkx,64bit"

//===----------------------------------------------------------------------===//
// Zbkb extension.
//===----------------------------------------------------------------------===//
def brev8_32 : RISCVBuiltin<"unsigned int(unsigned int)", "zbkb">;
def brev8_64 : RISCVBuiltin<"uint64_t(uint64_t)", "zbkb,64bit">;
def zip_32 : RISCVBuiltin<"unsigned int(unsigned int)", "zbkb,32bit">;
def unzip_32 : RISCVBuiltin<"unsigned int(unsigned int)", "zbkb,32bit">;

//===----------------------------------------------------------------------===//
// Zknd extension.
//===----------------------------------------------------------------------===//
let Features = "zknd,32bit" in {
def aes32dsi : RISCVBuiltin<"unsigned int(unsigned int, unsigned int, _Constant unsigned int)">;
def aes32dsmi : RISCVBuiltin<"unsigned int(unsigned int, unsigned int, _Constant unsigned int)">;
} // Features = "zknd,32bit"

let Features = "zknd,64bit" in {
def aes64ds : RISCVBuiltin<"uint64_t(uint64_t, uint64_t)">;
def aes64dsm : RISCVBuiltin<"uint64_t(uint64_t, uint64_t)">;
def aes64im : RISCVBuiltin<"uint64_t(uint64_t)">;
} // Features = "zknd,64bit"

//===----------------------------------------------------------------------===//
// Zknd & Zkne extension.
//===----------------------------------------------------------------------===//
let Features = "zknd|zkne,64bit" in {
def aes64ks1i : RISCVBuiltin<"uint64_t(uint64_t, _Constant unsigned int)">;
def aes64ks2 : RISCVBuiltin<"uint64_t(uint64_t, uint64_t)">;
} // Features = "zknd|zkne,64bit"

//===----------------------------------------------------------------------===//
// Zkne extension.
//===----------------------------------------------------------------------===//
let Features = "zkne,32bit" in {
def aes32esi : RISCVBuiltin<"unsigned int(unsigned int, unsigned int, _Constant unsigned int)">;
def aes32esmi : RISCVBuiltin<"unsigned int(unsigned int, unsigned int, _Constant unsigned int)">;
} // Features = "zkne,32bit"

let Features = "zkne,64bit" in {
def aes64es : RISCVBuiltin<"uint64_t(uint64_t, uint64_t)">;
def aes64esm : RISCVBuiltin<"uint64_t(uint64_t, uint64_t)">;
} // Features = "zkne,64bit"

//===----------------------------------------------------------------------===//
// Zknh extension.
//===----------------------------------------------------------------------===//
let Features = "zknh" in {
def sha256sig0 : RISCVBuiltin<"unsigned int(unsigned int)">;
def sha256sig1 : RISCVBuiltin<"unsigned int(unsigned int)">;
def sha256sum0 : RISCVBuiltin<"unsigned int(unsigned int)">;
def sha256sum1 : RISCVBuiltin<"unsigned int(unsigned int)">;
} // Features = "zknh"

let Features = "zknh,32bit" in {
def sha512sig0h : RISCVBuiltin<"unsigned int(unsigned int, unsigned int)">;
def sha512sig0l : RISCVBuiltin<"unsigned int(unsigned int, unsigned int)">;
def sha512sig1h : RISCVBuiltin<"unsigned int(unsigned int, unsigned int)">;
def sha512sig1l : RISCVBuiltin<"unsigned int(unsigned int, unsigned int)">;
def sha512sum0r : RISCVBuiltin<"unsigned int(unsigned int, unsigned int)">;
def sha512sum1r : RISCVBuiltin<"unsigned int(unsigned int, unsigned int)">;
} // Features = "zknh,32bit"

let Features = "zknh,64bit" in {
def sha512sig0 : RISCVBuiltin<"uint64_t(uint64_t)">;
def sha512sig1 : RISCVBuiltin<"uint64_t(uint64_t)">;
def sha512sum0 : RISCVBuiltin<"uint64_t(uint64_t)">;
def sha512sum1 : RISCVBuiltin<"uint64_t(uint64_t)">;
} // Features = "zknh,64bit"

//===----------------------------------------------------------------------===//
// Zksed extension.
//===----------------------------------------------------------------------===//
let Features = "zksed" in {
def sm4ed : RISCVBuiltin<"unsigned int(unsigned int, unsigned int, _Constant unsigned int )">;
def sm4ks : RISCVBuiltin<"unsigned int(unsigned int, unsigned int, _Constant unsigned int)">;
} // Features = "zksed"

//===----------------------------------------------------------------------===//
// Zksh extension.
//===----------------------------------------------------------------------===//
let Features = "zksh" in {
def sm3p0 : RISCVBuiltin<"unsigned int(unsigned int)">;
def sm3p1 : RISCVBuiltin<"unsigned int(unsigned int)">;
} // Features = "zksh"

} // Attributes = [Const, NoThrow]

//===----------------------------------------------------------------------===//
// Zihintntl extension.
//===----------------------------------------------------------------------===//
let Features = "zihintntl", Attributes = [CustomTypeChecking] in {
def ntl_load : RISCVBuiltin<"void(...)">;
def ntl_store : RISCVBuiltin<"void(...)">;
} // Features = "zihintntl", Attributes = [CustomTypeChecking]

//===----------------------------------------------------------------------===//
// Zihintpause extension.
//===----------------------------------------------------------------------===//
let Features = "zihintpause", Attributes = [NoThrow] in
def pause : RISCVBuiltin<"void()">;

//===----------------------------------------------------------------------===//
// Dayan LSU extension.
//===----------------------------------------------------------------------===//
let Features = "txlsu|ztxlsu", Attributes = [NoThrow] in {
def tx_lsu_tcsr_read : RISCVBuiltin<"long int(_Constant unsigned int)">;
def tx_lsu_tcsr_write : RISCVBuiltin<"void(long int, _Constant unsigned int)">;
def tx_lsu_dma_u2u : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_u2u_g : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_u2u_s : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_u2u_sg : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_u2d : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_u2d_g : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_u2d_s : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_u2d_sg : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_d2u : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_d2u_g : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_d2u_s : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_d2u_sg : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_d2d : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_d2d_g : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_d2d_s : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_lsu_dma_d2d_sg : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
} // Features = "txlsu|ztxlsu", Attributes = [NoThrow]

//===----------------------------------------------------------------------===//
// Dayan MAT extension.
//===----------------------------------------------------------------------===//
let Features = "txmat|ztxmat", Attributes = [NoThrow] in {
def tx_mat_tcsr_read : RISCVBuiltin<"long int(_Constant unsigned int)">;
def tx_mat_tcsr_write : RISCVBuiltin<"void(long int, _Constant unsigned int)">;
// setptr takes two extension pointers and a group; its rd field is reserved.
def tx_mat_setptr : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_mat_mm : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_mat_mma : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_mat_conv2d : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_mat_conv2da : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
} // Features = "txmat|ztxmat", Attributes = [NoThrow]

//===----------------------------------------------------------------------===//
// NPUURAM extension.
//===----------------------------------------------------------------------===//
let Features = "txbase|ztxbase", Attributes = [NoThrow, Const] in {
  def is_uram : RISCVBuiltin<"int(long int)">;
}

//===----------------------------------------------------------------------===//
// Dayan BASE extension.
//===----------------------------------------------------------------------===//
let Features = "txbase|ztxbase", Attributes = [NoThrow] in {
def tx_base_tcsr_read : RISCVBuiltin<"long int(_Constant unsigned int, _Constant unsigned int)">;
def tx_base_tcsr_write : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_mat_sb_produce : RISCVBuiltin<"void(long int)">;
def tx_mat_sb_bar : RISCVBuiltin<"long int()">;
def tx_vec_sb_produce : RISCVBuiltin<"void(long int)">;
def tx_vec_sb_bar : RISCVBuiltin<"long int()">;
def tx_lsu_sb_produce : RISCVBuiltin<"void(long int)">;
def tx_lsu_sb_bar : RISCVBuiltin<"long int()">;
def tx_macro_sb_produce : RISCVBuiltin<"void(long int)">;
def tx_macro_sb_bar : RISCVBuiltin<"long int()">;
def tx_sb_get_any : RISCVBuiltin<"long int()">;
} // Features = "txbase|ztxbase", Attributes = [NoThrow]

//===----------------------------------------------------------------------===//
// Dayan VEC extension.
//===----------------------------------------------------------------------===//
let Features = "txvec|ztxvec", Attributes = [NoThrow] in {
def tx_vec_tcsr_read : RISCVBuiltin<"long int(_Constant unsigned int)">;
def tx_vec_tcsr_write : RISCVBuiltin<"void(long int, _Constant unsigned int)">;
def tx_vec_lsu_u2v : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_sm2v : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_u2v_broadcast32 : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_sm2v_broadcast32 : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_s2v_broadcast32 : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_g2v_broadcast32 : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_u2s : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_sm2s : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_g2s : RISCVBuiltin<"void(long int, _Constant unsigned int)">;
def tx_vec_lsu_u2v_mask : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_sm2v_mask : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_u2v_mask_broadcast32 : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_sm2v_mask_broadcast32 : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_s2v_mask_broadcast32 : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_g2v_mask_broadcast32 : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_v2u : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_v2sm : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_s2u : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_s2sm : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_v2u_mask : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_lsu_v2sm_mask : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_sm2v_sparse : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v2sm_sparse : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v2sm_sparse_int32_add : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v2sm_sparse_int32_and : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v2sm_sparse_int32_or : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v2sm_sparse_int32_xor : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_sm2v_dyn : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v2sm_dyn : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v2sm_dyn_int32_add : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v2sm_dyn_int32_and : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v2sm_dyn_int32_or : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v2sm_dyn_int32_xor : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_shuffle_xor : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_shuffle_xor_dyn : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_shuffle_ror : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_shuffle_ror_dyn : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_shuffle_broadcast : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_shuffle_broadcast_dyn : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_shuffle_compress : RISCVBuiltin<"void(long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_shuffle_compress_dyn : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_bitwise : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_rol : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_sll : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_sra : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_srl : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_add : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_sub : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_mulu24 : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_mul24 : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_maxu : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_minu : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_max : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_min : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_fp32_add : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_fp32_sub : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_fp32_mul : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_fp32_max : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_fp32_min : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_mux2 : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_int32_cmp : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_vv_fp32_cmp : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v_int32_sll : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v_int32_sra : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v_int32_srl : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_v_fp32_sfu : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_cvt_fp32_int32 : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_cvt_s32_fp32 : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_cvt_fp32_fp16 : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_cvt_fp32_bf16 : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_cvt_fp16_fp32 : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_cvt_bf16_fp32 : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_cvt_mxfp8_bf16 : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_cvt_mxfp4_bf16 : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_int32_rol : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_int32_sll : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_int32_sra : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_int32_srl : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_int32_add : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_int32_sub : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_int32_mul : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_iter_getdim : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_iter_gets : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_iter_getv : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_bitwise : RISCVBuiltin<"void(_Constant unsigned int, _Constant unsigned int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_bitwise_beq : RISCVBuiltin<"void(_Constant int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_bitwise_bne : RISCVBuiltin<"void(_Constant int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_int32_blt : RISCVBuiltin<"void(_Constant int, _Constant unsigned int, _Constant unsigned int)">;
def tx_vec_s_int32_bge : RISCVBuiltin<"void(_Constant int, _Constant unsigned int, _Constant unsigned int)">;
} // Features = "txvec|ztxvec", Attributes = [NoThrow]

//===----------------------------------------------------------------------===//
// Dayan MACRO extension.
//===----------------------------------------------------------------------===//
let Features = "txmacro|ztxmacro", Attributes = [NoThrow] in {
def tx_macro_shuffle_compress : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_sfu_log2 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_sfu_exp2 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_sfu_sin : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_sfu_cos : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_sfu_rsqrt : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_sfu_recip : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_tcsr_read : RISCVBuiltin<"long int(_Constant unsigned int)">;
def tx_macro_tcsr_write : RISCVBuiltin<"void(long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_add_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_add_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_add_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_sub_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_sub_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_sub_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_mul_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_mul_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_mul_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_max_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_max_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_max_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_min_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_min_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_min_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_add_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_add_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_add_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_sub_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_sub_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_sub_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_mul_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_mul_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_mul_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_max_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_max_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_max_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_min_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_min_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_min_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_add_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_add_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_add_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_sub_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_sub_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_sub_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_mul_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_mul_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_mul_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_max_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_max_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_max_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_vv_min_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_sv_min_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;
def tx_macro_elemwise_iv_min_u32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int)">;

def tx_macro_convert_s32_fp32 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_s16_s32 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_bf16_fp32 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_s32_s16 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_mxfp8_bf16 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_s8_s16 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_s16_s8 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_bf16_s8 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_bf16_u8 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_fp8_s4 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_fp8_u4 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_s32_f32 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_fp32_s32_round : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_fp32_s32 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_fp32_fp8 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_fp32_fp16 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_convert_fp32_bf16 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;

def tx_macro_sfu_exp : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_sfu_log2_fp32 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_sfu_exp2_fp32 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_sfu_sin_fp32 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_sfu_cos_fp32 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_sfu_rsqrt_fp32 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_sfu_recip_fp32 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;

def tx_macro_reduce_add_s32 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_reduce_max_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_macro_reduce_min_fp32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_macro_reduce_add_fp32 : RISCVBuiltin<"void(long int, long int, _Constant unsigned int)">;
def tx_macro_reduce_max_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int, _Constant unsigned int)">;
def tx_macro_reduce_min_s32 : RISCVBuiltin<"void(long int, long int, long int, _Constant unsigned int, _Constant unsigned int)">;
} // Features = "txmacro|ztxmacro", Attributes = [NoThrow]

//===----------------------------------------------------------------------===//
// P extension.
//===----------------------------------------------------------------------===//
let Features = "experimental-p", Attributes = [NoThrow, Const] in {
// Packed Averaging Addition and Subtraction (32-bit)
def paadd_i8x4 : RISCVBuiltin<"_Vector<4, signed char>(_Vector<4, signed char>, _Vector<4, signed char>)">;
def paadd_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>)">;
def paaddu_u8x4 : RISCVBuiltin<"_Vector<4, unsigned char>(_Vector<4, unsigned char>, _Vector<4, unsigned char>)">;
def paaddu_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def pasub_i8x4 : RISCVBuiltin<"_Vector<4, signed char>(_Vector<4, signed char>, _Vector<4, signed char>)">;
def pasub_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>)">;
def pasubu_u8x4 : RISCVBuiltin<"_Vector<4, unsigned char>(_Vector<4, unsigned char>, _Vector<4, unsigned char>)">;
def pasubu_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned short>, _Vector<2, unsigned short>)">;

// Packed Averaging Addition and Subtraction (64-bit)
def paadd_i8x8 : RISCVBuiltin<"_Vector<8, signed char>(_Vector<8, signed char>, _Vector<8, signed char>)">;
def paadd_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>)">;
def paadd_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>)">;
def paaddu_u8x8 : RISCVBuiltin<"_Vector<8, unsigned char>(_Vector<8, unsigned char>, _Vector<8, unsigned char>)">;
def paaddu_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def paaddu_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def pasub_i8x8 : RISCVBuiltin<"_Vector<8, signed char>(_Vector<8, signed char>, _Vector<8, signed char>)">;
def pasub_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>)">;
def pasub_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>)">;
def pasubu_u8x8 : RISCVBuiltin<"_Vector<8, unsigned char>(_Vector<8, unsigned char>, _Vector<8, unsigned char>)">;
def pasubu_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pasubu_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, _Vector<2, unsigned int>)">;

// Packed Exchanged Addition and Subtraction (32-bit)
def pas_x_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>)">;
def psa_x_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>)">;
def psas_x_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>)">;
def pssa_x_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>)">;
def paas_x_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>)">;
def pasa_x_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>)">;

// Packed Exchanged Addition and Subtraction (64-bit)
def pas_x_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>)">;
def pas_x_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>)">;
def psa_x_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>)">;
def psa_x_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>)">;
def psas_x_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>)">;
def psas_x_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>)">;
def pssa_x_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>)">;
def pssa_x_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>)">;
def paas_x_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>)">;
def paas_x_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>)">;
def pasa_x_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>)">;
def pasa_x_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>)">;

// Packed Shift (32-bit)
def psll_s_u8x4 : RISCVBuiltin<"_Vector<4, unsigned char>(_Vector<4, unsigned char>, unsigned int)">;
def psll_s_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned short>, unsigned int)">;
def psrl_s_u8x4 : RISCVBuiltin<"_Vector<4, unsigned char>(_Vector<4, unsigned char>, unsigned int)">;
def psrl_s_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned short>, unsigned int)">;
def psra_s_i8x4 : RISCVBuiltin<"_Vector<4, signed char>(_Vector<4, signed char>, unsigned int)">;
def psra_s_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, unsigned int)">;

// Packed Shift (64-bit)
def psll_s_u8x8 : RISCVBuiltin<"_Vector<8, unsigned char>(_Vector<8, unsigned char>, unsigned int)">;
def psll_s_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned short>, unsigned int)">;
def psll_s_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, unsigned int)">;
def psrl_s_u8x8 : RISCVBuiltin<"_Vector<8, unsigned char>(_Vector<8, unsigned char>, unsigned int)">;
def psrl_s_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned short>, unsigned int)">;
def psrl_s_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, unsigned int)">;
def psra_s_i8x8 : RISCVBuiltin<"_Vector<8, signed char>(_Vector<8, signed char>, unsigned int)">;
def psra_s_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, unsigned int)">;
def psra_s_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, unsigned int)">;

// Packed Absolute Value and Absolute Difference (32-bit)
def pabd_u8x4 : RISCVBuiltin<"_Vector<4, unsigned char>(_Vector<4, signed char>, _Vector<4, signed char>)">;
def pabd_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, short>, _Vector<2, short>)">;
def pabdu_u8x4 : RISCVBuiltin<"_Vector<4, unsigned char>(_Vector<4, unsigned char>, _Vector<4, unsigned char>)">;
def pabdu_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned short>, _Vector<2, unsigned short>)">;

// Packed Absolute Value and Absolute Difference (64-bit)
def pabd_u8x8 : RISCVBuiltin<"_Vector<8, unsigned char>(_Vector<8, signed char>, _Vector<8, signed char>)">;
def pabd_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, short>, _Vector<4, short>)">;
def pabdu_u8x8 : RISCVBuiltin<"_Vector<8, unsigned char>(_Vector<8, unsigned char>, _Vector<8, unsigned char>)">;
def pabdu_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned short>, _Vector<4, unsigned short>)">;

// Packed Reduction Sum (32-bit)
def predsum_i8x4_i32 : RISCVBuiltin<"int(_Vector<4, signed char>, int)">;
def predsumu_u8x4_u32 : RISCVBuiltin<"unsigned int(_Vector<4, unsigned char>, unsigned int)">;
def predsum_i16x2_i32 : RISCVBuiltin<"int(_Vector<2, short>, int)">;
def predsumu_u16x2_u32 : RISCVBuiltin<"unsigned int(_Vector<2, unsigned short>, unsigned int)">;

// Packed Reduction Sum (64-bit)
def predsum_i8x8_i32 : RISCVBuiltin<"int(_Vector<8, signed char>, int)">;
def predsumu_u8x8_u32 : RISCVBuiltin<"unsigned int(_Vector<8, unsigned char>, unsigned int)">;
def predsum_i16x4_i32 : RISCVBuiltin<"int(_Vector<4, short>, int)">;
def predsumu_u16x4_u32 : RISCVBuiltin<"unsigned int(_Vector<4, unsigned short>, unsigned int)">;
def predsum_i8x8_i64 : RISCVBuiltin<"int64_t(_Vector<8, signed char>, int64_t)">;
def predsumu_u8x8_u64 : RISCVBuiltin<"uint64_t(_Vector<8, unsigned char>, uint64_t)">;
def predsum_i16x4_i64 : RISCVBuiltin<"int64_t(_Vector<4, short>, int64_t)">;
def predsumu_u16x4_u64 : RISCVBuiltin<"uint64_t(_Vector<4, unsigned short>, uint64_t)">;
def predsum_i32x2_i64 : RISCVBuiltin<"int64_t(_Vector<2, int>, int64_t)">;
def predsumu_u32x2_u64 : RISCVBuiltin<"uint64_t(_Vector<2, unsigned int>, uint64_t)">;

// Packed Merge (32-bit)
def pmerge_u8x4 : RISCVBuiltin<"_Vector<4, unsigned char>(_Vector<4, unsigned char>, _Vector<4, unsigned char>, _Vector<4, unsigned char>)">;
def pmerge_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned short>, _Vector<2, unsigned short>, _Vector<2, unsigned short>)">;

// Packed Merge (64-bit)
def pmerge_u8x8 : RISCVBuiltin<"_Vector<8, unsigned char>(_Vector<8, unsigned char>, _Vector<8, unsigned char>, _Vector<8, unsigned char>)">;
def pmerge_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned short>, _Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pmerge_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, _Vector<2, unsigned int>, _Vector<2, unsigned int>)">;

// Scalar Bitmanip
let Features = "experimental-p,64bit" in
def rev16_64 : RISCVBuiltin<"uint64_t(uint64_t)">;

// Scalar Averaging Addition and Subtraction
def aadd_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t)">;
def aaddu_u32 : RISCVBuiltin<"uint32_t(uint32_t, uint32_t)">;
def asub_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t)">;
def asubu_u32 : RISCVBuiltin<"uint32_t(uint32_t, uint32_t)">;

// Scalar Shift-Add
def ssh1sadd_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t)">;

// Scalar Comparison
def mseq_u32 : RISCVBuiltin<"uint32_t(uint32_t, uint32_t)">;
def mslt_i32 : RISCVBuiltin<"uint32_t(int32_t, int32_t)">;
def msltu_u32 : RISCVBuiltin<"uint32_t(uint32_t, uint32_t)">;

// Scalar Saturation
def sati_i32 : RISCVBuiltin<"int32_t(int32_t, _Constant unsigned int)">;
def usati_u32 : RISCVBuiltin<"uint32_t(int32_t, _Constant unsigned int)">;
let Features = "experimental-p,64bit" in {
def sati_i64 : RISCVBuiltin<"int64_t(int64_t, _Constant unsigned int)">;
def usati_u64 : RISCVBuiltin<"uint64_t(int64_t, _Constant unsigned int)">;
} // Features = "experimental-p,64bit"

// Scalar Saturating and Rounding Shift
def ssha_i32 : RISCVBuiltin<"int32_t(int32_t, int)">;
def sshar_i32 : RISCVBuiltin<"int32_t(int32_t, int)">;
def sshl_u32 : RISCVBuiltin<"uint32_t(uint32_t, int)">;
def sshlr_u32 : RISCVBuiltin<"uint32_t(uint32_t, int)">;
let Features = "experimental-p,64bit" in {
def sha_i64 : RISCVBuiltin<"int64_t(int64_t, int)">;
def shar_i64 : RISCVBuiltin<"int64_t(int64_t, int)">;
def shl_u64 : RISCVBuiltin<"uint64_t(uint64_t, int)">;
def shlr_u64 : RISCVBuiltin<"uint64_t(uint64_t, int)">;
} // Features = "experimental-p,64bit"

// Scalar Narrowing Clip
def nclipu_u32  : RISCVBuiltin<"uint32_t(uint64_t, unsigned int)">;
def nclipru_u32 : RISCVBuiltin<"uint32_t(uint64_t, unsigned int)">;
def nsrar_i32   : RISCVBuiltin<"int32_t(int64_t, unsigned int)">;
def nclip_i32   : RISCVBuiltin<"int32_t(int64_t, unsigned int)">;
def nclipr_i32  : RISCVBuiltin<"int32_t(int64_t, unsigned int)">;

// Scalar Multiply High
def mulh_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t)">;
def mulhr_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t)">;
def mulhu_u32 : RISCVBuiltin<"uint32_t(uint32_t, uint32_t)">;
def mulhru_u32 : RISCVBuiltin<"uint32_t(uint32_t, uint32_t)">;
def mulhsu_i32 : RISCVBuiltin<"int32_t(int32_t, uint32_t)">;
def mulhrsu_i32 : RISCVBuiltin<"int32_t(int32_t, uint32_t)">;

// Scalar Multiply High Accumulate
def mhacc_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t, int32_t)">;
def mhracc_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t, int32_t)">;
def mhaccu_u32 : RISCVBuiltin<"uint32_t(uint32_t, uint32_t, uint32_t)">;
def mhraccu_u32 : RISCVBuiltin<"uint32_t(uint32_t, uint32_t, uint32_t)">;
def mhaccsu_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t, uint32_t)">;
def mhraccsu_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t, uint32_t)">;

def mhacc_h0_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t, _Vector<2, short>)">;
def mhacc_h1_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t, _Vector<2, short>)">;
def mhaccsu_h0_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t, _Vector<2, unsigned short>)">;
def mhaccsu_h1_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t, _Vector<2, unsigned short>)">;

// Scalar "Q-format" Multiplication
def mulq_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t)">;
def mulqr_i32 : RISCVBuiltin<"int32_t(int32_t, int32_t)">;

// Scalar "Q-format" Multiply with Widening Accumulate
def mqwacc_i64 : RISCVBuiltin<"int64_t(int64_t, int32_t, int32_t)">;
def mqrwacc_i64 : RISCVBuiltin<"int64_t(int64_t, int32_t, int32_t)">;

// Packed Multiply High (32-bit)
def pmulh_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>)">;
def pmulhr_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>)">;
def pmulhu_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def pmulhru_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def pmulhsu_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, unsigned short>)">;
def pmulhrsu_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, unsigned short>)">;

// Packed Multiply High Accumulate (32-bit)
def pmhacc_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>, _Vector<2, short>)">;
def pmhracc_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>, _Vector<2, short>)">;
def pmhaccu_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned short>, _Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def pmhraccu_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned short>, _Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def pmhaccsu_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>, _Vector<2, unsigned short>)">;
def pmhraccsu_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>, _Vector<2, unsigned short>)">;

// Packed Multiply High (64-bit)
def pmulh_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>)">;
def pmulh_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>)">;
def pmulhr_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>)">;
def pmulhr_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>)">;
def pmulhu_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pmulhu_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def pmulhru_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pmulhru_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def pmulhsu_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, unsigned short>)">;
def pmulhsu_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, unsigned int>)">;
def pmulhrsu_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, unsigned short>)">;
def pmulhrsu_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, unsigned int>)">;

// Packed Multiply High Accumulate (64-bit)
def pmhacc_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>, _Vector<4, short>)">;
def pmhacc_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>, _Vector<2, int>)">;
def pmhracc_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>, _Vector<4, short>)">;
def pmhracc_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>, _Vector<2, int>)">;
def pmhaccu_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned short>, _Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pmhaccu_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, _Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def pmhraccu_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned short>, _Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pmhraccu_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, _Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def pmhaccsu_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>, _Vector<4, unsigned short>)">;
def pmhaccsu_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>, _Vector<2, unsigned int>)">;
def pmhraccsu_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>, _Vector<4, unsigned short>)">;
def pmhraccsu_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>, _Vector<2, unsigned int>)">;

// Packed Multiply High Accumulate (32-bit)
def pmhacc_b0_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>, _Vector<4, signed char>)">;
def pmhacc_b1_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>, _Vector<4, signed char>)">;
def pmhaccsu_b0_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>, _Vector<4, unsigned char>)">;
def pmhaccsu_b1_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>, _Vector<4, unsigned char>)">;

// Packed Multiply High Accumulate (64-bit)
def pmhacc_b0_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>, _Vector<8, signed char>)">;
def pmhacc_b1_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>, _Vector<8, signed char>)">;
def pmhaccsu_b0_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>, _Vector<8, unsigned char>)">;
def pmhaccsu_b1_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>, _Vector<8, unsigned char>)">;
def pmhacc_h0_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>, _Vector<4, short>)">;
def pmhacc_h1_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>, _Vector<4, short>)">;
def pmhaccsu_h0_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>, _Vector<4, unsigned short>)">;
def pmhaccsu_h1_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>, _Vector<4, unsigned short>)">;

// Packed "Q-format" Multiply with Widening Accumulate
def pmqwacc_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, short>, _Vector<2, short>)">;
def pmqrwacc_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, short>, _Vector<2, short>)">;

// Packed Multiplication with Horizontal Addition (32-bit)
def pm4add_i32 : RISCVBuiltin<"int(_Vector<4, signed char>, _Vector<4, signed char>)">;
def pm2add_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, short>)">;
def pm2add_x_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, short>)">;
def pm4addu_u32 : RISCVBuiltin<"unsigned int(_Vector<4, unsigned char>, _Vector<4, unsigned char>)">;
def pm2addu_u32 : RISCVBuiltin<"unsigned int(_Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def pmq2add_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, short>)">;
def pmqr2add_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, short>)">;
def pm2sadd_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, short>)">;
def pm2sadd_x_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, short>)">;
def pm2sub_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, short>)">;
def pm2sub_x_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, short>)">;
def pm4addsu_i32 : RISCVBuiltin<"int(_Vector<4, signed char>, _Vector<4, unsigned char>)">;
def pm2addsu_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, unsigned short>)">;

// Packed Multiplication with Horizontal Addition (64-bit)
def pm4add_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<8, signed char>, _Vector<8, signed char>)">;
def pm2add_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, short>)">;
def pm2add_x_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, short>)">;
def pm4addu_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<8, unsigned char>, _Vector<8, unsigned char>)">;
def pm2addu_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pmq2add_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, short>)">;
def pmqr2add_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, short>)">;
def pm2sadd_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, short>)">;
def pm2sadd_x_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, short>)">;
def pm2sub_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, short>)">;
def pm2sub_x_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, short>)">;
def pm4addsu_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<8, signed char>, _Vector<8, unsigned char>)">;
def pm2addsu_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, unsigned short>)">;
def pm2add_i64 : RISCVBuiltin<"int64_t(_Vector<2, int>, _Vector<2, int>)">;
def pm2add_x_i64 : RISCVBuiltin<"int64_t(_Vector<2, int>, _Vector<2, int>)">;
def pm2addu_u64 : RISCVBuiltin<"uint64_t(_Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def pmq2add_i64 : RISCVBuiltin<"int64_t(_Vector<2, int>, _Vector<2, int>)">;
def pm2sub_i64 : RISCVBuiltin<"int64_t(_Vector<2, int>, _Vector<2, int>)">;
def pm2sub_x_i64 : RISCVBuiltin<"int64_t(_Vector<2, int>, _Vector<2, int>)">;
def pm2addsu_i64 : RISCVBuiltin<"int64_t(_Vector<2, int>, _Vector<2, unsigned int>)">;
def pmqr2add_i64 : RISCVBuiltin<"int64_t(_Vector<2, int>, _Vector<2, int>)">;
def pm4add_i64 : RISCVBuiltin<"int64_t(_Vector<4, short>, _Vector<4, short>)">;
def pm4addu_u64 : RISCVBuiltin<"uint64_t(_Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pm4addsu_i64 : RISCVBuiltin<"int64_t(_Vector<4, short>, _Vector<4, unsigned short>)">;

// Packed Multiplication with Horizontal Addition and Accumulate (32-bit)
def pm4adda_i32 : RISCVBuiltin<"int(int, _Vector<4, signed char>, _Vector<4, signed char>)">;
def pm4addau_u32 : RISCVBuiltin<"unsigned int(unsigned int, _Vector<4, unsigned char>, _Vector<4, unsigned char>)">;
def pm4addasu_i32 : RISCVBuiltin<"int(int, _Vector<4, signed char>, _Vector<4, unsigned char>)">;
def pm2adda_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def pm2adda_x_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def pm2addau_u32 : RISCVBuiltin<"unsigned int(unsigned int, _Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def pmq2adda_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def pmqr2adda_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def pm2suba_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def pm2suba_x_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def pm2addasu_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, unsigned short>)">;

// Packed Multiplication with Horizontal Addition and Accumulate (64-bit)
def pm4adda_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<8, signed char>, _Vector<8, signed char>)">;
def pm4addau_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, _Vector<8, unsigned char>, _Vector<8, unsigned char>)">;
def pm4addasu_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<8, signed char>, _Vector<8, unsigned char>)">;
def pm2adda_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pm2adda_x_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pm2addau_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, _Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pmq2adda_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pmqr2adda_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pm2suba_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pm2suba_x_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pm2addasu_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, unsigned short>)">;
def pm2adda_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def pm2adda_x_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def pm2addau_u64 : RISCVBuiltin<"uint64_t(uint64_t, _Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def pmq2adda_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def pmqr2adda_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def pm2suba_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def pm2suba_x_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def pm2addasu_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, unsigned int>)">;
def pm4adda_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<4, short>, _Vector<4, short>)">;
def pm4addau_u64 : RISCVBuiltin<"uint64_t(uint64_t, _Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pm4addasu_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<4, short>, _Vector<4, unsigned short>)">;

// Packed Widening Multiply Accumulate
def pwmacc_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, short>, _Vector<2, short>)">;
def pwmaccu_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, _Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def pwmaccsu_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, short>, _Vector<2, unsigned short>)">;

// Packed Multiplication with Widening Horizontal Addition (32-bit)
def pm2wadd_i64 : RISCVBuiltin<"int64_t(_Vector<2, short>, _Vector<2, short>)">;
def pm2wadd_x_i64 : RISCVBuiltin<"int64_t(_Vector<2, short>, _Vector<2, short>)">;
def pm2waddu_u64 : RISCVBuiltin<"uint64_t(_Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def pm2wsub_i64 : RISCVBuiltin<"int64_t(_Vector<2, short>, _Vector<2, short>)">;
def pm2wsub_x_i64 : RISCVBuiltin<"int64_t(_Vector<2, short>, _Vector<2, short>)">;
def pm2waddsu_i64 : RISCVBuiltin<"int64_t(_Vector<2, short>, _Vector<2, unsigned short>)">;

// Packed Multiplication with Widening Horizontal Addition and Accumulate (32-bit)
def pm2wadda_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, short>, _Vector<2, short>)">;
def pm2wadda_x_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, short>, _Vector<2, short>)">;
def pm2waddau_u64 : RISCVBuiltin<"uint64_t(uint64_t, _Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def pm2wsuba_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, short>, _Vector<2, short>)">;
def pm2wsuba_x_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, short>, _Vector<2, short>)">;
def pm2waddasu_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, short>, _Vector<2, unsigned short>)">;

// Packed Absolute Difference Sum (32-bit)
def pabdsumu_u8x4_u32 : RISCVBuiltin<"unsigned int(_Vector<4, unsigned char>, _Vector<4, unsigned char>)">;
def pabdsumau_u8x4_u32 : RISCVBuiltin<"unsigned int(unsigned int, _Vector<4, unsigned char>, _Vector<4, unsigned char>)">;

// Packed Absolute Difference Sum (64-bit)
def pabdsumu_u8x8_u32 : RISCVBuiltin<"unsigned int(_Vector<8, unsigned char>, _Vector<8, unsigned char>)">;
def pabdsumu_u8x8_u64 : RISCVBuiltin<"uint64_t(_Vector<8, unsigned char>, _Vector<8, unsigned char>)">;
def pabdsumau_u8x8_u32 : RISCVBuiltin<"unsigned int(unsigned int, _Vector<8, unsigned char>, _Vector<8, unsigned char>)">;
def pabdsumau_u8x8_u64 : RISCVBuiltin<"uint64_t(uint64_t, _Vector<8, unsigned char>, _Vector<8, unsigned char>)">;

// Packed Saturating Absolute Value (32-bit)
def psabs_i8x4 : RISCVBuiltin<"_Vector<4, signed char>(_Vector<4, signed char>)">;
def psabs_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>)">;

// Packed Saturating Absolute Value (64-bit)
def psabs_i8x8 : RISCVBuiltin<"_Vector<8, signed char>(_Vector<8, signed char>)">;
def psabs_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>)">;

// Packed "Q-format" Multiplication (32-bit)
def pmulq_i16x2  : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>)">;
def pmulqr_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<2, short>)">;

// Packed "Q-format" Multiplication (64-bit)
def pmulq_i16x4  : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>)">;
def pmulqr_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<4, short>)">;
def pmulq_i32x2  : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>)">;
def pmulqr_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<2, int>)">;

// Packed Multiply Parts (32-bit)
def pmul_b00_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<4, signed char>, _Vector<4, signed char>)">;
def pmul_b01_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<4, signed char>, _Vector<4, signed char>)">;
def pmul_b11_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<4, signed char>, _Vector<4, signed char>)">;
def pmulu_b00_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<4, unsigned char>, _Vector<4, unsigned char>)">;
def pmulu_b01_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<4, unsigned char>, _Vector<4, unsigned char>)">;
def pmulu_b11_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<4, unsigned char>, _Vector<4, unsigned char>)">;
def pmulsu_b00_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<4, signed char>, _Vector<4, unsigned char>)">;
def pmulsu_b11_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<4, signed char>, _Vector<4, unsigned char>)">;
def mul_h00_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, short>)">;
def mul_h01_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, short>)">;
def mul_h11_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, short>)">;
def mulu_h00_u32 : RISCVBuiltin<"unsigned int(_Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def mulu_h01_u32 : RISCVBuiltin<"unsigned int(_Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def mulu_h11_u32 : RISCVBuiltin<"unsigned int(_Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def mulsu_h00_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, unsigned short>)">;
def mulsu_h11_i32 : RISCVBuiltin<"int(_Vector<2, short>, _Vector<2, unsigned short>)">;

// Packed Multiply Parts (64-bit)
def pmul_b00_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<8, signed char>, _Vector<8, signed char>)">;
def pmul_b01_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<8, signed char>, _Vector<8, signed char>)">;
def pmul_b11_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<8, signed char>, _Vector<8, signed char>)">;
def pmulu_b00_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<8, unsigned char>, _Vector<8, unsigned char>)">;
def pmulu_b01_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<8, unsigned char>, _Vector<8, unsigned char>)">;
def pmulu_b11_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<8, unsigned char>, _Vector<8, unsigned char>)">;
def pmulsu_b00_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<8, signed char>, _Vector<8, unsigned char>)">;
def pmulsu_b11_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<8, signed char>, _Vector<8, unsigned char>)">;
def pmul_h00_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, short>)">;
def pmul_h01_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, short>)">;
def pmul_h11_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, short>)">;
def pmulu_h00_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pmulu_h01_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pmulu_h11_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pmulsu_h00_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, unsigned short>)">;
def pmulsu_h11_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<4, short>, _Vector<4, unsigned short>)">;
def mul_w00_i64 : RISCVBuiltin<"int64_t(_Vector<2, int>, _Vector<2, int>)">;
def mul_w01_i64 : RISCVBuiltin<"int64_t(_Vector<2, int>, _Vector<2, int>)">;
def mul_w11_i64 : RISCVBuiltin<"int64_t(_Vector<2, int>, _Vector<2, int>)">;
def mulu_w00_u64 : RISCVBuiltin<"uint64_t(_Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def mulu_w01_u64 : RISCVBuiltin<"uint64_t(_Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def mulu_w11_u64 : RISCVBuiltin<"uint64_t(_Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def mulsu_w00_i64 : RISCVBuiltin<"int64_t(_Vector<2, int>, _Vector<2, unsigned int>)">;
def mulsu_w11_i64 : RISCVBuiltin<"int64_t(_Vector<2, int>, _Vector<2, unsigned int>)">;

// Packed Multiply High Parts (32-bit)
def pmulh_b0_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<4, signed char>)">;
def pmulh_b1_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<4, signed char>)">;
def pmulhsu_b0_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<4, unsigned char>)">;
def pmulhsu_b1_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Vector<4, unsigned char>)">;
def mulh_h0_i32 : RISCVBuiltin<"int(int, _Vector<2, short>)">;
def mulh_h1_i32 : RISCVBuiltin<"int(int, _Vector<2, short>)">;
def mulhsu_h0_i32 : RISCVBuiltin<"int(int, _Vector<2, unsigned short>)">;
def mulhsu_h1_i32 : RISCVBuiltin<"int(int, _Vector<2, unsigned short>)">;

// Packed Multiply High Parts (64-bit)
def pmulh_b0_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<8, signed char>)">;
def pmulh_b1_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<8, signed char>)">;
def pmulhsu_b0_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<8, unsigned char>)">;
def pmulhsu_b1_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Vector<8, unsigned char>)">;
def pmulh_h0_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>)">;
def pmulh_h1_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>)">;
def pmulhsu_h0_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, unsigned short>)">;
def pmulhsu_h1_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, unsigned short>)">;

// Packed "Q-format" Multiply Parts Accumulate (32-bit)
def mqacc_h00_i32  : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def mqacc_h01_i32  : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def mqacc_h11_i32  : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def mqracc_h00_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def mqracc_h01_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def mqracc_h11_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;

// Packed "Q-format" Multiply Parts Accumulate (64-bit)
def pmqacc_h00_i32x2  : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pmqacc_h01_i32x2  : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pmqacc_h11_i32x2  : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pmqracc_h00_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pmqracc_h01_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pmqracc_h11_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def mqacc_w00_i64  : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def mqacc_w01_i64  : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def mqacc_w11_i64  : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def mqracc_w00_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def mqracc_w01_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def mqracc_w11_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;

// Packed Multiply Parts Accumulate (32-bit)
def macc_h00_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def macc_h01_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def macc_h11_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, short>)">;
def maccu_h00_u32 : RISCVBuiltin<"unsigned int(unsigned int, _Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def maccu_h01_u32 : RISCVBuiltin<"unsigned int(unsigned int, _Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def maccu_h11_u32 : RISCVBuiltin<"unsigned int(unsigned int, _Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def maccsu_h00_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, unsigned short>)">;
def maccsu_h11_i32 : RISCVBuiltin<"int(int, _Vector<2, short>, _Vector<2, unsigned short>)">;

// Packed Multiply Parts Accumulate (64-bit)
def pmacc_h00_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pmacc_h01_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pmacc_h11_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, short>)">;
def pmaccu_h00_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, _Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pmaccu_h01_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, _Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pmaccu_h11_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, _Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pmaccsu_h00_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, unsigned short>)">;
def pmaccsu_h11_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Vector<4, short>, _Vector<4, unsigned short>)">;
def macc_w00_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def macc_w01_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def macc_w11_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, int>)">;
def maccu_w00_u64 : RISCVBuiltin<"uint64_t(uint64_t, _Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def maccu_w01_u64 : RISCVBuiltin<"uint64_t(uint64_t, _Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def maccu_w11_u64 : RISCVBuiltin<"uint64_t(uint64_t, _Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def maccsu_w00_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, unsigned int>)">;
def maccsu_w11_i64 : RISCVBuiltin<"int64_t(int64_t, _Vector<2, int>, _Vector<2, unsigned int>)">;

// Packed Sign and Zero Extend (32-bit)
def psext_b_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>)">;
def pzext_b_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned short>)">;

// Packed Sign and Zero Extend (64-bit)
def psext_b_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>)">;
def psext_b_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>)">;
def psext_h_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>)">;
def pzext_b_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned short>)">;
def pzext_h_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>)">;

// Packed Widening Shifts
def pwsll_s_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned char>, unsigned int)">;
def pwsll_s_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned short>, unsigned int)">;
def pwsla_s_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, signed char>, unsigned int)">;
def pwsla_s_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, short>, unsigned int)">;

// Packed Narrowing Shifts
def pnsrl_s_u8x4 : RISCVBuiltin<"_Vector<4, unsigned char>(_Vector<4, unsigned short>, unsigned int)">;
def pnsrl_s_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned int>, unsigned int)">;
def pnsra_s_i8x4 : RISCVBuiltin<"_Vector<4, signed char>(_Vector<4, short>, unsigned int)">;
def pnsra_s_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, int>, unsigned int)">;
def pnsrar_s_i8x4 : RISCVBuiltin<"_Vector<4, signed char>(_Vector<4, short>, unsigned int)">;
def pnsrar_s_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, int>, unsigned int)">;

// Packed Narrowing Clip
def pnclipu_s_u8x4 : RISCVBuiltin<"_Vector<4, unsigned char>(_Vector<4, unsigned short>, unsigned int)">;
def pnclipu_s_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned int>, unsigned int)">;
def pnclipru_s_u8x4 : RISCVBuiltin<"_Vector<4, unsigned char>(_Vector<4, unsigned short>, unsigned int)">;
def pnclipru_s_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned int>, unsigned int)">;
def pnclip_s_i8x4 : RISCVBuiltin<"_Vector<4, signed char>(_Vector<4, short>, unsigned int)">;
def pnclip_s_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, int>, unsigned int)">;
def pnclipr_s_i8x4 : RISCVBuiltin<"_Vector<4, signed char>(_Vector<4, short>, unsigned int)">;
def pnclipr_s_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, int>, unsigned int)">;

// Packed Narrowing Clip Pair (32-bit)
def pnclipp_i8x4   : RISCVBuiltin<"_Vector<4, signed char>(_Vector<2, short>, _Vector<2, short>)">;
def pnclipup_u8x4  : RISCVBuiltin<"_Vector<4, unsigned char>(_Vector<2, unsigned short>, _Vector<2, unsigned short>)">;
def pnclipp_i16x2  : RISCVBuiltin<"_Vector<2, short>(int, int)">;
def pnclipup_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(unsigned int, unsigned int)">;

// Packed Narrowing Clip Pair (64-bit)
def pnclipp_i8x8   : RISCVBuiltin<"_Vector<8, signed char>(_Vector<4, short>, _Vector<4, short>)">;
def pnclipup_u8x8  : RISCVBuiltin<"_Vector<8, unsigned char>(_Vector<4, unsigned short>, _Vector<4, unsigned short>)">;
def pnclipp_i16x4  : RISCVBuiltin<"_Vector<4, short>(_Vector<2, int>, _Vector<2, int>)">;
def pnclipup_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<2, unsigned int>, _Vector<2, unsigned int>)">;
def pnclipp_i32x2  : RISCVBuiltin<"_Vector<2, int>(int64_t, int64_t)">;
def pnclipup_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(uint64_t, uint64_t)">;

// Packed Saturating and Rounding Shifts (32-bit)
def pssha_s_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, int)">;
def psshar_s_i16x2 : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, int)">;
def psshl_s_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned short>, int)">;
def psshlr_s_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, unsigned short>, int)">;

// Packed Saturating and Rounding Shifts (64-bit)
def pssha_s_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, int)">;
def pssha_s_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, int)">;
def psshar_s_i16x4 : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, int)">;
def psshar_s_i32x2 : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, int)">;
def psshl_s_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned short>, int)">;
def psshl_s_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, int)">;
def psshlr_s_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, unsigned short>, int)">;
def psshlr_s_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, unsigned int>, int)">;

// Packed Saturation (32-bit)
def pusati_u16x2 : RISCVBuiltin<"_Vector<2, unsigned short>(_Vector<2, short>, _Constant unsigned int)">;
def psati_i16x2  : RISCVBuiltin<"_Vector<2, short>(_Vector<2, short>, _Constant unsigned int)">;

// Packed Saturation (64-bit)
def pusati_u16x4 : RISCVBuiltin<"_Vector<4, unsigned short>(_Vector<4, short>, _Constant unsigned int)">;
def pusati_u32x2 : RISCVBuiltin<"_Vector<2, unsigned int>(_Vector<2, int>, _Constant unsigned int)">;
def psati_i16x4  : RISCVBuiltin<"_Vector<4, short>(_Vector<4, short>, _Constant unsigned int)">;
def psati_i32x2  : RISCVBuiltin<"_Vector<2, int>(_Vector<2, int>, _Constant unsigned int)">;

} // Features = "experimental-p"

//===----------------------------------------------------------------------===//
// XCV extensions.
//===----------------------------------------------------------------------===//
include "clang/Basic/BuiltinsRISCVXCV.td"

//===----------------------------------------------------------------------===//
// XAndes extensions.
//===----------------------------------------------------------------------===//
include "clang/Basic/BuiltinsRISCVXAndes.td"

//===----------------------------------------------------------------------===//
// MIPS extensions.
//===----------------------------------------------------------------------===//
include "clang/Basic/BuiltinsRISCVXMIPS.td"
