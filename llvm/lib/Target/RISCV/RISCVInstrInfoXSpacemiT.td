//===-- RISCVInstrInfoXSpacemiT.td -------------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the vendor extensions defined by SpacemiT.
//
//===----------------------------------------------------------------------===//

include "RISCVInstrFormatsSpacemitV.td"

let DecoderNamespace = "XSMT" in {
  let Predicates = [HasVendorXSMTVDot, IsRV64], ElementsDependOn = EltDepsNone,
      VS1VS2Constraint = WidenV, DestEEW = EEWSEWx4 in {
    // Base vector dot product (no slide) instructions
    // NOTE: Destination registers (vd) MUST be even-numbered (v0, v2, ..., v30)
    //       due to the number of elements processed requires a pair of register operations.
    // Using odd registers may cause undefined behavior.

    foreach a = VTypeEncodes in
      def SMT_VMADOT#!toupper(a.Name) :
            SMTVMADot<a.Encoding, "smt.vmadot"#a.Name>, Sched<[]>;

    //===----------------------------------------------------------------------===//
    // Sliding-window Vector Dot Product Instructions
    //
    // The numeric suffix (1, 2, 3) specifies the stride of the sliding window:
    //   1: Window slides by 1 element per operation
    //   2: Window slides by 2 elements per operation
    //   3: Window slides by 3 elements per operation
    //
    // These instructions compute dot products with overlapping operand windows
    // where the window position increments by <N> elements between
    // computations.
    //===----------------------------------------------------------------------===//
    // NOTE: Destination registers (vd) and first source register (vs1) MUST be
    //       even-numbered (v0, v2, ..., v30) due to the number of elements processed
    //       requires a pair of register operations.
    //       Using odd registers may cause undefined behavior.

    foreach a = SlideEncodes in
      foreach b = VTypeEncodes in
        def SMT_VMADOT#!toupper(a.Name)#!toupper(b.Name) :
            SMTVMADotSlide<a.Encoding, b.Encoding, "smt.vmadot"#a.Name#b.Name>, Sched<[]>;
  }

  class VFWMADTSLIDE_INSN<bits<3> funct3, string opcodestr>
      : SMTVFWMADOT<funct3, (outs VRM2:$vd_wb),
                    (ins VRM2:$vd, VRM2:$vs1, VR:$vs2),
                    opcodestr, "$vd, $vs1, $vs2">, Sched<[]>;

  class VNPACK_INSN<bits<7> funct7, bit funct1, string opcodestr>
      : SMTVPACK<funct7, funct1, (outs VR:$vd),
                 (ins VR:$vs1, VR:$vs2, uimm2:$imm2), opcodestr,
                 "$vd, $vs1, $vs2, $imm2">, Sched<[]>;

  class VPACK_INSN<bits<7> funct7, bit funct1, string opcodestr>
      : SMTVPACK<funct7, funct1, (outs VRM2:$vd),
                 (ins VR:$vs1, VR:$vs2, uimm2:$imm2), opcodestr,
                 "$vd, $vs1, $vs2, $imm2">, Sched<[]>;

  let Predicates = [HasVendorXSMTVDotII, IsRV64], ElementsDependOn = EltDepsNone,
      ReadsPastVL = 1 in {
    let VS1VS2Constraint = WidenV in {
      let DestEEW = EEWSEWx4 in {
        // Base VMADOT II instructions
        // Support smt.vmadot/smt.vmadotu/smt.vmadotus/smt.vmadotsu
        foreach a = VTypeEncodes in
          def SMT_VMADOT#!toupper(a.Name)#"vtype" :
              SMTVMADotII<a.Encoding, "smt.vmadot"#a.Name>, Sched<[]>;

        // VMADOT Slide
        foreach a = SlideEncodes in
          foreach b = VTypeEncodes in
            def SMT_VMADOT#!toupper(a.Name)#!toupper(b.Name)#"vtype":
                SMTVMADotSlideII<a.Encoding, b.Encoding, "smt.vmadot"#a.Name#b.Name>, Sched<[]>;

        // Support smt.vmadot.sp/smt.vmadotu.sp/smt.vmadotus.sp/smt.vmadotsu.sp
        foreach a = VTypeEncodes in
          def SMT_VMADOT#!toupper(a.Name)#_SP :
              SMTVMADOTSP<a.Encoding, "smt.vmadot"#a.Name#".sp",
                          "$vd, $vs1, $vs2, $vmask, $imm2$vtype">, Sched<[]>;
      }

      // Support smt.vmadot.hp/smt.vmadotu.hp/smt.vmadotus.hp/smt.vmadotsu.hp
      let DestEEW = EEWSEWx2 in
      foreach c = HPEncodes in
        def SMT_VMADOT#!toupper(c.Name)#_HP :
            SMTVMADOTHP<c.Encoding, "smt.vmadot"#c.Name#".hp",
                        "$vd, $vs1, $vs2, $vmask, $imm3$vtype">, Sched<[]>;

      let DestEEW = EEWSEWx2, Constraints = "$vd = $vd_wb" in {
        // VFWMADOT
        def SMT_VFWMADOT :
            SMTVFWMADOT<0b100, (outs VRM2:$vd_wb),
                        (ins VRM2:$vd, VR:$vs1, VR:$vs2),
                        "smt.vfwmadot", "$vd, $vs1, $vs2">, Sched<[]>;
        // VFWMADOT Slide
        def SMT_VFWMADOT1 : VFWMADTSLIDE_INSN<0b101, "smt.vfwmadot1">;
        def SMT_VFWMADOT2 : VFWMADTSLIDE_INSN<0b110, "smt.vfwmadot2">;
        def SMT_VFWMADOT3 : VFWMADTSLIDE_INSN<0b111, "smt.vfwmadot3">;
      }

      def SMT_VNPACK_VV : VNPACK_INSN<0b0110001, 0b0, "smt.vnpack.vv">;
      def SMT_VNSPACK_VV : VNPACK_INSN<0b0110001, 0b1, "smt.vnspack.vv">;
      def SMT_VNPACK4_VV : VNPACK_INSN<0b0100001, 0b0, "smt.vnpack4.vv">;
      def SMT_VNSPACK4_VV : VNPACK_INSN<0b0100001, 0b1, "smt.vnspack4.vv">;
      def SMT_VPACK_VV : VPACK_INSN<0b0110011, 0b0, "smt.vpack.vv">;
      def SMT_VUPACK_VV : VPACK_INSN<0b0110011, 0b1, "smt.vupack.vv">;
    }
  }
} // DecoderNamespace = "XSMT"

//===----------------------------------------------------------------------===//
// XSMTVDotII (SpacemiT A100 IME 2.0) RISCVVPseudo & Native ISel Patterns
//
// All pseudos set VLMul = 0 (mandatory LMUL = 1), HasVLOp = 1, HasSEWOp = 1,
// ReadsPastVL = 1, and exact SEW matching both operand loads and hardware:
//   - SMT_VFWMADOT*: sew = 4 (e16, m1) -> coalesces with vle16.v (0 in-loop vsetvli)
//   - SMT_VMADOT* / _SP / _HP: sew = 3 (e8, m1) -> coalesces with vle8.v
//   - SMT_VPACK/VUPACK/VNPACK*: exact element SEW for B37 compliance
//===----------------------------------------------------------------------===//

def smt_uimm3 : RISCVOp<i32>, TImmLeaf<i32, [{ return isUInt<3>(Imm); }]> {
  let OperandType = "OPERAND_UIMM3";
}
def smt_uimm2 : RISCVOp<i32>, TImmLeaf<i32, [{ return isUInt<2>(Imm); }]> {
  let OperandType = "OPERAND_UIMM2";
}
def smt_uimm1 : RISCVOp<i32>, TImmLeaf<i32, [{ return isUInt<1>(Imm); }]> {
  let OperandType = "OPERAND_UIMM1";
}

class SMTDotPseudo<Instruction Base, bit IsInteger, bit IsSlide = 0>
    : RISCVVPseudo<(outs VRM2:$vd_wb),
                   !if(IsInteger,
                       !if(IsSlide,
                           (ins VRM2:$vd, VRM2:$vs1, VR:$vs2, SMT_I8:$vtype,
                                AVL:$vl, sew:$sew, vec_policy:$policy),
                           (ins VRM2:$vd, VR:$vs1, VR:$vs2, SMT_INT:$vtype,
                                AVL:$vl, sew:$sew, vec_policy:$policy)),
                       !if(IsSlide,
                           (ins VRM2:$vd, VRM2:$vs1, VR:$vs2,
                                AVL:$vl, sew:$sew, vec_policy:$policy),
                           (ins VRM2:$vd, VR:$vs1, VR:$vs2,
                                AVL:$vl, sew:$sew, vec_policy:$policy)))> {
  let BaseInstr = Base;
  let VLMul = 0; // LMUL=1 is mandatory even though vd occupies a VRM2 pair.
  let HasVLOp = 1;
  let HasSEWOp = 1;
  let HasVecPolicyOp = 1;
  let ReadsPastVL = 1;
  let Uses = [VL, VTYPE];
  let Constraints = "@earlyclobber $vd_wb, $vd = $vd_wb";
  let hasSideEffects = 0;
  let mayLoad = 0;
  let mayStore = 0;
}

// Keep $vd, $vs1, and $vs2 disjoint from {v0, v1} while $vmask is in {v0, v1}
// so DiffWithMaskConstraint ($vmask != $vd, $vs1, $vs2) holds by construction.
class SMTParamDotPseudo<Instruction Base, bit IsHP>
    : RISCVVPseudo<!if(IsHP, (outs ZZZ_VRSMTNoV0V1:$vd_wb), (outs VRM2NoV0:$vd_wb)),
                   !if(IsHP,
                       (ins ZZZ_VRSMTNoV0V1:$vd, ZZZ_VRSMTNoV0V1:$vs1,
                            ZZZ_VRSMTNoV0V1:$vs2, ZZZ_VRSMTV0V1:$vmask,
                            smt_uimm3:$imm, SMT_INT:$vtype,
                            AVL:$vl, sew:$sew, vec_policy:$policy),
                       (ins VRM2NoV0:$vd, VRM2NoV0:$vs1,
                            ZZZ_VRSMTNoV0V1:$vs2, ZZZ_VRSMTV0V1:$vmask,
                            smt_uimm2:$imm, SMT_INT:$vtype,
                            AVL:$vl, sew:$sew, vec_policy:$policy))> {
  let BaseInstr = Base;
  let VLMul = 0;
  let HasVLOp = 1;
  let HasSEWOp = 1;
  let HasVecPolicyOp = 1;
  let ReadsPastVL = 1;
  let Uses = [VL, VTYPE];
  let Constraints = "@earlyclobber $vd_wb, $vd = $vd_wb";
  let hasSideEffects = 0;
  let mayLoad = 0;
  let mayStore = 0;
}

class SMTPackPseudo<Instruction Base, bit Wide>
    : RISCVVPseudo<!if(Wide, (outs VRM2:$vd), (outs VR:$vd)),
                   (ins VR:$vs1, VR:$vs2, smt_uimm2:$imm2,
                        AVL:$vl, sew:$sew)> {
  let BaseInstr = Base;
  let VLMul = 0;
  let HasVLOp = 1;
  let HasSEWOp = 1;
  let ReadsPastVL = 1;
  let Uses = [VL, VTYPE];
  let Constraints = "@earlyclobber $vd";
  let hasSideEffects = 0;
  let mayLoad = 0;
  let mayStore = 0;
}

let Predicates = [HasVendorXSMTVDotII, IsRV64] in {
  foreach Op = ["VPACK", "VUPACK", "VNPACK", "VNSPACK", "VNPACK4", "VNSPACK4"] in
    def "PseudoSMT_" # Op # "_VV_M1" :
        SMTPackPseudo<!cast<Instruction>("SMT_" # Op # "_VV"),
                      !or(!eq(Op, "VPACK"), !eq(Op, "VUPACK"))>;

  foreach Op = ["vpack", "vupack"] in {
    foreach T = [nxv8i8, nxv4i16, nxv2i32, nxv1i64] in {
      defvar WideT = !cast<ValueType>("nxv" # !mul(T.nElem, 2) # "i" #
                                      T.ElementType.Size);
      def : Pat<(WideT (!cast<Intrinsic>("int_riscv_smt_" # Op)
                        T:$vs1, T:$vs2, smt_uimm2:$imm2)),
                (!cast<Instruction>("PseudoSMT_" # !toupper(Op) # "_VV_M1")
                    VR:$vs1, VR:$vs2, smt_uimm2:$imm2,
                    (XLenVT -1), (XLenVT !logtwo(T.ElementType.Size)))>;
    }
  }
  foreach Op = ["vnpack", "vnspack"] in {
    foreach T = [nxv8i8, nxv4i16, nxv2i32] in {
      defvar NarrowInT = !cast<ValueType>("nxv" # !srl(T.nElem, 1) # "i" #
                                          !mul(T.ElementType.Size, 2));
      def : Pat<(T (!cast<Intrinsic>("int_riscv_smt_" # Op)
                    NarrowInT:$vs1, NarrowInT:$vs2, smt_uimm2:$imm2)),
                (!cast<Instruction>("PseudoSMT_" # !toupper(Op) # "_VV_M1")
                    VR:$vs1, VR:$vs2, smt_uimm2:$imm2,
                    (XLenVT -1), (XLenVT !logtwo(T.ElementType.Size)))>;
    }
  }
  foreach Op = ["vnpack4", "vnspack4"] in
    def : Pat<(!cast<Intrinsic>("int_riscv_smt_" # Op)
                nxv8i8:$vs1, nxv8i8:$vs2, smt_uimm2:$imm2),
              (!cast<Instruction>("PseudoSMT_" # !toupper(Op) # "_VV_M1")
                  VR:$vs1, VR:$vs2, smt_uimm2:$imm2,
                  (XLenVT -1), (XLenVT 3))>;

  foreach Suffix = ["", "u", "su", "us"] in {
    defvar HPReal = !cast<Instruction>("SMT_VMADOT" # !toupper(Suffix) # "_HP");
    defvar SPReal = !cast<Instruction>("SMT_VMADOT" # !toupper(Suffix) # "_SP");
    defvar HPIntr = !cast<Intrinsic>("int_riscv_smt_vmadot" # Suffix # "_hp");
    defvar SPIntr = !cast<Intrinsic>("int_riscv_smt_vmadot" # Suffix # "_sp");

    def "PseudoSMT_VMADOT" # !toupper(Suffix) # "_HP_M1" :
        SMTParamDotPseudo<HPReal, 1>;
    def "PseudoSMT_VMADOT" # !toupper(Suffix) # "_SP_M1" :
        SMTParamDotPseudo<SPReal, 0>;

    // HP: e8 (sew=3), i8 (dtype=3) or i4 (dtype=2), imm3 in 0..7, policy=3 (ta,ma).
    def : Pat<(nxv4f16 (HPIntr nxv4f16:$vd, nxv8i8:$vs1, nxv8i8:$vs2,
                               nxv8i8:$vmask, smt_uimm3:$imm, (i32 3))),
              (!cast<Instruction>("PseudoSMT_VMADOT" # !toupper(Suffix) # "_HP_M1")
                  ZZZ_VRSMTNoV0V1:$vd, ZZZ_VRSMTNoV0V1:$vs1,
                  ZZZ_VRSMTNoV0V1:$vs2, ZZZ_VRSMTV0V1:$vmask,
                  smt_uimm3:$imm, (XLenVT 3), (XLenVT -1), (XLenVT 3), (XLenVT 3))>;
    def : Pat<(nxv4f16 (HPIntr nxv4f16:$vd, nxv8i8:$vs1, nxv8i8:$vs2,
                               nxv8i8:$vmask, smt_uimm3:$imm, (i32 2))),
              (!cast<Instruction>("PseudoSMT_VMADOT" # !toupper(Suffix) # "_HP_M1")
                  ZZZ_VRSMTNoV0V1:$vd, ZZZ_VRSMTNoV0V1:$vs1,
                  ZZZ_VRSMTNoV0V1:$vs2, ZZZ_VRSMTV0V1:$vmask,
                  smt_uimm3:$imm, (XLenVT 2), (XLenVT -1), (XLenVT 3), (XLenVT 3))>;

    // SP: e8 (sew=3); i8 allows imm2 in 0..3, i4 strictly constrains imm2 in 0..1.
    def : Pat<(nxv4i32 (SPIntr nxv4i32:$vd, nxv16i8:$vs1, nxv8i8:$vs2,
                               nxv8i8:$vmask, smt_uimm2:$imm, (i32 3))),
              (!cast<Instruction>("PseudoSMT_VMADOT" # !toupper(Suffix) # "_SP_M1")
                  VRM2NoV0:$vd, VRM2NoV0:$vs1, ZZZ_VRSMTNoV0V1:$vs2,
                  ZZZ_VRSMTV0V1:$vmask, smt_uimm2:$imm, (XLenVT 3),
                  (XLenVT -1), (XLenVT 3), (XLenVT 3))>;
    def : Pat<(nxv4i32 (SPIntr nxv4i32:$vd, nxv16i8:$vs1, nxv8i8:$vs2,
                               nxv8i8:$vmask, smt_uimm1:$imm, (i32 2))),
              (!cast<Instruction>("PseudoSMT_VMADOT" # !toupper(Suffix) # "_SP_M1")
                  VRM2NoV0:$vd, VRM2NoV0:$vs1, ZZZ_VRSMTNoV0V1:$vs2,
                  ZZZ_VRSMTV0V1:$vmask, smt_uimm1:$imm, (XLenVT 2),
                  (XLenVT -1), (XLenVT 3), (XLenVT 3))>;

    // Base integer VMADOT: e8 (sew=3), i8 (dtype=3) or i4 (dtype=2).
    defvar Real = !cast<Instruction>("SMT_VMADOT" # !toupper(Suffix) # "vtype");
    defvar Intr = !cast<Intrinsic>("int_riscv_smt_vmadot" # Suffix);
    def "PseudoSMT_VMADOT" # !toupper(Suffix) # "_M1" :
        SMTDotPseudo<Real, 1, 0>;
    def : Pat<(nxv4i32 (Intr nxv4i32:$vd, nxv8i8:$vs1, nxv8i8:$vs2, (i32 3))),
              (!cast<Instruction>("PseudoSMT_VMADOT" # !toupper(Suffix) # "_M1")
                  VRM2:$vd, VR:$vs1, VR:$vs2,
                  (XLenVT 3), (XLenVT -1), (XLenVT 3), (XLenVT 3))>;
    def : Pat<(nxv4i32 (Intr nxv4i32:$vd, nxv8i8:$vs1, nxv8i8:$vs2, (i32 2))),
              (!cast<Instruction>("PseudoSMT_VMADOT" # !toupper(Suffix) # "_M1")
                  VRM2:$vd, VR:$vs1, VR:$vs2,
                  (XLenVT 2), (XLenVT -1), (XLenVT 3), (XLenVT 3))>;

    // Slide 1..3 integer VMADOT: strictly i8 (dtype=3), e8 (sew=3), VRM2:$vs1.
    foreach Slide = ["1", "2", "3"] in {
      defvar SlideReal =
          !cast<Instruction>("SMT_VMADOT" # Slide # !toupper(Suffix) # "vtype");
      defvar SlideIntr =
          !cast<Intrinsic>("int_riscv_smt_vmadot" # Slide # Suffix);
      def "PseudoSMT_VMADOT" # Slide # !toupper(Suffix) # "_M1" :
          SMTDotPseudo<SlideReal, 1, 1>;
      def : Pat<(nxv4i32 (SlideIntr nxv4i32:$vd, nxv16i8:$vs1, nxv8i8:$vs2)),
                (!cast<Instruction>("PseudoSMT_VMADOT" # Slide # !toupper(Suffix) # "_M1")
                    VRM2:$vd, VRM2:$vs1, VR:$vs2,
                    (XLenVT 3), (XLenVT -1), (XLenVT 3), (XLenVT 3))>;
    }
  }

  // FP16/BF16 VFWMADOT & slide 1..3: e16 (sew=4), policy=3 (ta,ma) so vle16.v shares one vsetvli.
  def PseudoSMT_VFWMADOT_M1 : SMTDotPseudo<SMT_VFWMADOT, 0, 0>;
  def : Pat<(nxv4f32 (int_riscv_smt_vfwmadot
                      nxv4f32:$vd, nxv4f16:$vs1, nxv4f16:$vs2)),
            (PseudoSMT_VFWMADOT_M1 VRM2:$vd, VR:$vs1, VR:$vs2,
                                   (XLenVT -1), (XLenVT 4), (XLenVT 3))>;

  foreach Slide = ["1", "2", "3"] in {
    def "PseudoSMT_VFWMADOT" # Slide # "_M1" :
        SMTDotPseudo<!cast<Instruction>("SMT_VFWMADOT" # Slide), 0, 1>;
    def : Pat<(nxv4f32 (!cast<Intrinsic>("int_riscv_smt_vfwmadot" # Slide)
                        nxv4f32:$vd, nxv8f16:$vs1, nxv4f16:$vs2)),
              (!cast<Instruction>("PseudoSMT_VFWMADOT" # Slide # "_M1")
                  VRM2:$vd, VRM2:$vs1, VR:$vs2,
                  (XLenVT -1), (XLenVT 4), (XLenVT 3))>;
  }
} // Predicates = [HasVendorXSMTVDotII, IsRV64]
