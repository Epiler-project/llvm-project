//===- IntrinsicsRISCVXSpacemiT.td - SpacemiT XSMTVDotII ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the SpacemiT K3 A100 XSMTVDotII (IME 2.0) target intrinsics
// (`@llvm.riscv.smt.*`) operating on VLEN=1024 scalable vectors.
//
//===----------------------------------------------------------------------===//

let TargetPrefix = "riscv" in {
  // FP16/BF16 widening outer-product dot accumulate (`smt.vfwmadot`, `smt.vfwmadot1..3`).
  // Operates under e16, m1 (VLMAX) with VRM2 FP32 accumulator (`nxv4f32`).
  def int_riscv_smt_vfwmadot :
      Intrinsic<[LLVMType<nxv4f32>],
                [LLVMType<nxv4f32>, LLVMType<nxv4f16>, LLVMType<nxv4f16>],
                [IntrNoMem]>;
  foreach Slide = ["1", "2", "3"] in
    def int_riscv_smt_vfwmadot # Slide :
        Intrinsic<[LLVMType<nxv4f32>],
                  [LLVMType<nxv4f32>, LLVMType<nxv8f16>, LLVMType<nxv4f16>],
                  [IntrNoMem]>;

  // Integer widening dot accumulate (`smt.vmadot[u|su|us]`, i8=3 or i4=2) under e8, m1.
  foreach Suffix = ["", "u", "su", "us"] in {
    def int_riscv_smt_vmadot # Suffix :
        Intrinsic<[LLVMType<nxv4i32>],
                  [LLVMType<nxv4i32>, LLVMType<nxv8i8>, LLVMType<nxv8i8>, llvm_i32_ty],
                  [IntrNoMem, ImmArg<ArgIndex<3>>]>;

    // Sliding-window integer dot accumulate (`smt.vmadot{1,2,3}[u|su|us]`, strictly i8-only).
    foreach Slide = ["1", "2", "3"] in
      def int_riscv_smt_vmadot # Slide # Suffix :
          Intrinsic<[LLVMType<nxv4i32>],
                    [LLVMType<nxv4i32>, LLVMType<nxv16i8>, LLVMType<nxv8i8>],
                    [IntrNoMem]>;

    // Sparse 4:2 integer dot accumulate (`smt.vmadot[u|su|us].sp`, arg4=imm2, arg5=dtype).
    // Hardware constrains i4 to imm2 in {0, 1}, i8 to imm2 in {0..3}.
    def int_riscv_smt_vmadot # Suffix # _sp :
        Intrinsic<[LLVMType<nxv4i32>],
                  [LLVMType<nxv4i32>, LLVMType<nxv16i8>, LLVMType<nxv8i8>,
                   LLVMType<nxv8i8>, llvm_i32_ty, llvm_i32_ty],
                  [IntrNoMem, ImmArg<ArgIndex<4>>, ImmArg<ArgIndex<5>>]>;

    // Half-precision quantized integer dot accumulate (`smt.vmadot[u|su|us].hp`, arg4=imm3, arg5=dtype).
    // Operates under e8, m1 with single-VR destination and v0/v1 scale register.
    def int_riscv_smt_vmadot # Suffix # _hp :
        Intrinsic<[LLVMType<nxv4f16>],
                  [LLVMType<nxv4f16>, LLVMType<nxv8i8>, LLVMType<nxv8i8>,
                   LLVMType<nxv8i8>, llvm_i32_ty, llvm_i32_ty],
                  [IntrNoMem, ImmArg<ArgIndex<4>>, ImmArg<ArgIndex<5>>]>;
  }

  // IME 2.0 layout pack/unpack instructions (`smt.vpack.vv`, `smt.vupack.vv`) under e8/e16/e32/e64, m1.
  // Overload type is the VRM2 result (`nxv16i8` / `nxv8i16` / `nxv4i32` / `nxv2i64`).
  foreach Op = ["vpack", "vupack"] in
    def int_riscv_smt_ # Op :
        Intrinsic<[llvm_anyvector_ty],
                  [LLVMOneNthElementsVectorType<0, 2>,
                   LLVMOneNthElementsVectorType<0, 2>, llvm_i32_ty],
                  [IntrNoMem, ImmArg<ArgIndex<2>>]>;

  // Narrowing pack instructions (`smt.vnpack.vv`, `smt.vnspack.vv`).
  // Overload type is the input (`nxv4i16` / `nxv2i32` / `nxv1i64`).
  foreach Op = ["vnpack", "vnspack"] in
    def int_riscv_smt_ # Op :
        Intrinsic<[LLVMSubdivide2VectorType<0>],
                  [llvm_anyvector_ty, LLVMMatchType<0>, llvm_i32_ty],
                  [IntrNoMem, ImmArg<ArgIndex<2>>]>;

  // 4-bit narrowing pack instructions (`smt.vnpack4.vv`, `smt.vnspack4.vv`) under e8, m1.
  foreach Op = ["vnpack4", "vnspack4"] in
    def int_riscv_smt_ # Op :
        Intrinsic<[LLVMType<nxv8i8>],
                  [LLVMType<nxv8i8>, LLVMType<nxv8i8>, llvm_i32_ty],
                  [IntrNoMem, ImmArg<ArgIndex<2>>]>;
} // TargetPrefix = "riscv"
