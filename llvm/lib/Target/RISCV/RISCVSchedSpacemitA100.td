//===-- RISCVSchedSpacemitA100.td - A100 IME Scheduling ------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Calibrated SpacemiT K3 A100 scheduling model with pipelined IME 2.0 unit.
def SpacemitA100Model : SpacemitX60SchedModel;
defm SMTA100Base : SpacemitX60ModelResources<SpacemitA100Model, 3, 4, 1024>;
defm SMTA100Base : SpacemitX60CopyResources<SpacemitA100Model, "SMTA100Base">;

let SchedModel = SpacemitA100Model in {
  def SMTA100_IME : ProcResource<1>;
  let ReleaseAtCycles = [1] in {
    def SMTA100WriteIntDot : SchedWriteRes<[SMTA100_IME]> { let Latency = 8; }
    def SMTA100WriteSparseDot : SchedWriteRes<[SMTA100_IME]> { let Latency = 9; }
    def SMTA100WriteHPDot : SchedWriteRes<[SMTA100_IME]> { let Latency = 10; }
    def SMTA100WriteFPDot : SchedWriteRes<[SMTA100_IME]> { let Latency = 10; }
  }
  def : InstRW<[SMTA100WriteIntDot, ReadDefault, ReadDefault, ReadDefault],
               (instrs SMT_VMADOTvtype, SMT_VMADOTUvtype,
                       SMT_VMADOTSUvtype, SMT_VMADOTUSvtype,
                       SMT_VMADOT1vtype, SMT_VMADOT1Uvtype,
                       SMT_VMADOT1SUvtype, SMT_VMADOT1USvtype,
                       SMT_VMADOT2vtype, SMT_VMADOT2Uvtype,
                       SMT_VMADOT2SUvtype, SMT_VMADOT2USvtype,
                       SMT_VMADOT3vtype, SMT_VMADOT3Uvtype,
                       SMT_VMADOT3SUvtype, SMT_VMADOT3USvtype,
                       PseudoSMT_VMADOT_M1, PseudoSMT_VMADOTU_M1,
                       PseudoSMT_VMADOTSU_M1, PseudoSMT_VMADOTUS_M1,
                       PseudoSMT_VMADOT1_M1, PseudoSMT_VMADOT1U_M1,
                       PseudoSMT_VMADOT1SU_M1, PseudoSMT_VMADOT1US_M1,
                       PseudoSMT_VMADOT2_M1, PseudoSMT_VMADOT2U_M1,
                       PseudoSMT_VMADOT2SU_M1, PseudoSMT_VMADOT2US_M1,
                       PseudoSMT_VMADOT3_M1, PseudoSMT_VMADOT3U_M1,
                       PseudoSMT_VMADOT3SU_M1, PseudoSMT_VMADOT3US_M1)>;
  def : InstRW<[SMTA100WriteSparseDot, ReadDefault, ReadDefault, ReadDefault,
                ReadDefault],
               (instrs SMT_VMADOT_SP, SMT_VMADOTU_SP,
                       SMT_VMADOTSU_SP, SMT_VMADOTUS_SP,
                       PseudoSMT_VMADOT_SP_M1, PseudoSMT_VMADOTU_SP_M1,
                       PseudoSMT_VMADOTSU_SP_M1, PseudoSMT_VMADOTUS_SP_M1)>;
  def : InstRW<[SMTA100WriteHPDot, ReadDefault, ReadDefault, ReadDefault,
                ReadDefault],
               (instrs SMT_VMADOT_HP, SMT_VMADOTU_HP,
                       SMT_VMADOTSU_HP, SMT_VMADOTUS_HP,
                       PseudoSMT_VMADOT_HP_M1, PseudoSMT_VMADOTU_HP_M1,
                       PseudoSMT_VMADOTSU_HP_M1, PseudoSMT_VMADOTUS_HP_M1)>;
  def : InstRW<[SMTA100WriteFPDot, ReadDefault, ReadDefault, ReadDefault],
               (instrs SMT_VFWMADOT, SMT_VFWMADOT1, SMT_VFWMADOT2, SMT_VFWMADOT3,
                       PseudoSMT_VFWMADOT_M1, PseudoSMT_VFWMADOT1_M1,
                       PseudoSMT_VFWMADOT2_M1, PseudoSMT_VFWMADOT3_M1)>;

  def SMTA100WritePack : SchedWriteRes<[SMTA100Base_VIEU]> {
    let Latency = 5;
    let ReleaseAtCycles = [4];
  }
  def SMTA100WriteNarrowPack : SchedWriteRes<[SMTA100Base_VIEU]> {
    let Latency = 3;
    let ReleaseAtCycles = [2];
  }
  def SMTA100WriteSlowUnpack : SchedWriteRes<[SMTA100Base_VIEU]> {
    let Latency = 13;
    let ReleaseAtCycles = [13];
  }
  def SMTA100WriteUnpack256 : SchedWriteRes<[SMTA100Base_VIEU]> {
    let Latency = 6;
    let ReleaseAtCycles = [4];
  }
  def SMTA100WriteUnpack : SchedWriteVariant<[
    SchedVar<MCSchedPredicate<CheckImmOperandLT<3, 2>>,
             [SMTA100WriteSlowUnpack]>,
    SchedVar<MCSchedPredicate<CheckImmOperand<3, 2>>,
             [SMTA100WriteUnpack256]>,
    SchedVar<NoSchedPred, [SMTA100WritePack]>
  ]>;
  def : InstRW<[SMTA100WritePack, ReadDefault, ReadDefault],
               (instrs SMT_VPACK_VV, PseudoSMT_VPACK_VV_M1)>;
  def : InstRW<[SMTA100WriteUnpack, ReadDefault, ReadDefault],
               (instrs SMT_VUPACK_VV, PseudoSMT_VUPACK_VV_M1)>;
  def : InstRW<[SMTA100WriteNarrowPack, ReadDefault, ReadDefault],
               (instrs SMT_VNPACK_VV, SMT_VNSPACK_VV,
                       SMT_VNPACK4_VV, SMT_VNSPACK4_VV,
                       PseudoSMT_VNPACK_VV_M1, PseudoSMT_VNSPACK_VV_M1,
                       PseudoSMT_VNPACK4_VV_M1, PseudoSMT_VNSPACK4_VV_M1)>;
}
