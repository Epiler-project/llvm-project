//===-- RISCVInstrInfoXBDL.td - BDLv1-mini XBDL ISA --------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the BDLv1-mini (`-mcpu=bdl-v1-mini`) vendor extensions
// (`+xbdldma`, `+xbdlevt`, `+xbdlztt`, `+xbdlrvv`), their RISCVVPseudo wrappers,
// PreEmit atomic bundles, and native TableGen selection patterns.
//
//===----------------------------------------------------------------------===//

include "RISCVInstrFormatsBDL.td"

let DecoderNamespace = "XBDL" in {

//===----------------------------------------------------------------------===//
// D1: 5D DMA Instructions (`0x0B, f3=000`, `+xbdldma`)
//===----------------------------------------------------------------------===//

let Predicates = [HasVendorXBDLDMA, IsRV64] in {
  def BDL_DMAC_CSRW : RVInstBDLDma<0x0, (outs),
                                   (ins bdl_dma_csr_id:$id, GPRNoX0:$rs1),
                                   "bdl.dmac.csrw", "$id, $rs1"> {
    bits<6> id;
    bits<5> rs1;
    let Inst{25-20} = id;
    let Inst{19-15} = rs1;
    let Inst{11-7} = 0b00000;
  }

  def BDL_DMAC_CSRR : RVInstBDLDma<0x1, (outs GPRNoX0:$rd),
                                   (ins bdl_dma_csr_id:$id),
                                   "bdl.dmac.csrr", "$rd, $id"> {
    bits<6> id;
    bits<5> rd;
    let Inst{25-20} = id;
    let Inst{19-15} = 0b00000;
    let Inst{11-7} = rd;
  }

  def BDL_DMAC_CSRC : RVInstBDLDma<0x2, (outs),
                                   (ins bdl_dma_csr_id:$id, GPRNoX0:$rs1),
                                   "bdl.dmac.csrc", "$id, $rs1"> {
    bits<6> id;
    bits<5> rs1;
    let Inst{25-20} = id;
    let Inst{19-15} = rs1;
    let Inst{11-7} = 0b00000;
  }

  def BDL_DMALAUNCH : RVInstBDLDma<0x3, (outs), (ins GPR:$rs1),
                                   "bdl.dma.launch", "$rs1"> {
    bits<5> rs1;
    let Inst{25-20} = 0x0b;
    let Inst{19-15} = rs1;
    let Inst{11-7} = 0b00000;
    let mayLoad = 1;
    let mayStore = 1;
  }

  def BDL_DMA_G_COMMIT : RVInstBDLDma<0x4, (outs), (ins uimm4:$gid),
                                      "bdl.dma.g.commit", "$gid"> {
    bits<4> gid;
    let Inst{25-24} = 0b00;
    let Inst{23-20} = gid;
    let Inst{19-15} = 0b00000;
    let Inst{11-7} = 0b00000;
  }

  def BDL_DMA_G_WAIT : RVInstBDLDma<0x5, (outs GPRNoX0:$rd), (ins uimm4:$gid),
                                    "bdl.dma.g.wait", "$rd, $gid"> {
    bits<4> gid;
    bits<5> rd;
    let Inst{25-24} = 0b00;
    let Inst{23-20} = gid;
    let Inst{19-15} = 0b00000;
    let Inst{11-7} = rd;
  }

  def BDL_DMA_EVENT_ARRIVE : RVInstBDLDma<0x6, (outs), (ins uimm6:$eid),
                                          "bdl.dma.event.arrive", "$eid"> {
    bits<6> eid;
    let Inst{25-20} = eid;
    let Inst{19-15} = 0b00000;
    let Inst{11-7} = 0b00000;
  }

  def BDL_DMA_EVENT_INQUIRE : RVInstBDLDma<0x7, (outs GPRNoX0:$rd), (ins uimm6:$eid),
                                           "bdl.dma.event.inquire", "$rd, $eid"> {
    bits<6> eid;
    bits<5> rd;
    let Inst{25-20} = eid;
    let Inst{19-15} = 0b00000;
    let Inst{11-7} = rd;
  }

  def BDL_DMA_EVENT_WAIT : RVInstBDLDma<0x8, (outs),
                                        (ins uimm6:$eid, GPRNoX0:$rs1),
                                        "bdl.dma.event.wait", "$eid, $rs1"> {
    bits<6> eid;
    bits<5> rs1;
    let Inst{25-20} = eid;
    let Inst{19-15} = rs1;
    let Inst{11-7} = 0b00000;
  }

  def BDL_DMA_EVENT_CLEAR : RVInstBDLDma<0x9, (outs), (ins uimm6:$eid),
                                         "bdl.dma.event.clear", "$eid"> {
    bits<6> eid;
    let Inst{25-20} = eid;
    let Inst{19-15} = 0b00000;
    let Inst{11-7} = 0b00000;
  }
} // Predicates = [HasVendorXBDLDMA, IsRV64]

//===----------------------------------------------------------------------===//
// D2-D4: Hardware Event Instructions (`0x0B, f3=001/010/011`, `+xbdlevt`)
//===----------------------------------------------------------------------===//

let Predicates = [HasVendorXBDLEvt, IsRV64] in {
  // D2: Scalar CPU Event
  def BDL_EVENT_CTRL0_W : RVInstBDLCpuEvt<0x0, (outs),
                                          (ins uimm6:$eid, GPRNoX0:$rs1),
                                          "bdl.event.ctrl0.w", "$eid, $rs1"> {
    bits<5> rs1;
    let Inst{19-15} = rs1;
    let Inst{11-7} = 0b00000;
  }

  def BDL_EVENT_COUNT_R : RVInstBDLCpuEvt<0x8, (outs GPRNoX0:$rd),
                                          (ins uimm6:$eid),
                                          "bdl.event.count.r", "$rd, $eid"> {
    bits<5> rd;
    let Inst{19-15} = 0b00000;
    let Inst{11-7} = rd;
  }

  // D3: RVV Event
  def BDL_V_INQUIRE : RVInstBDLRvvEvt<0b00, (outs GPR:$rd), (ins uimm6:$eid),
                                      "bdl.v.inquire", "$rd, $eid"> {
    bits<5> rd;
    let Inst{19-15} = 0b00000;
    let Inst{11-7} = rd;
  }

  def BDL_V_ARRIVE : RVInstBDLRvvEvt<0b01, (outs), (ins uimm6:$eid),
                                     "bdl.v.arrive", "$eid"> {
    let Inst{19-15} = 0b00000;
    let Inst{11-7} = 0b00000;
  }

  def BDL_V_WFE : RVInstBDLRvvEvt<0b10, (outs), (ins uimm6:$eid, GPR:$rs1),
                                  "bdl.v.wfe", "$eid, $rs1"> {
    bits<5> rs1;
    let Inst{19-15} = rs1;
    let Inst{11-7} = 0b00000;
  }

  def BDL_V_CLEAR : RVInstBDLRvvEvt<0b11, (outs), (ins uimm6:$eid, GPR:$rs1),
                                    "bdl.v.clear", "$eid, $rs1"> {
    bits<5> rs1;
    let Inst{19-15} = rs1;
    let Inst{11-7} = 0b00000;
  }

  // D4: RVM Event (m.inquire / m.arrive / m.clear hardcode rs1=x0 and rd=x0)
  def BDL_M_INQUIRE : RVInstBDLRvmEvt<0b00, (outs), (ins uimm6:$eid),
                                      "bdl.m.inquire", "$eid"> {
    let Inst{19-15} = 0b00000;
  }

  def BDL_M_ARRIVE : RVInstBDLRvmEvt<0b01, (outs), (ins uimm6:$eid),
                                     "bdl.m.arrive", "$eid"> {
    let Inst{19-15} = 0b00000;
  }

  def BDL_M_WFE : RVInstBDLRvmEvt<0b10, (outs), (ins uimm6:$eid, GPR:$rs1),
                                  "bdl.m.wfe", "$eid, $rs1"> {
    bits<5> rs1;
    let Inst{19-15} = rs1;
  }

  def BDL_M_CLEAR : RVInstBDLRvmEvt<0b11, (outs), (ins uimm6:$eid),
                                    "bdl.m.clear", "$eid"> {
    let Inst{19-15} = 0b00000;
  }
} // Predicates = [HasVendorXBDLEvt, IsRV64]

//===----------------------------------------------------------------------===//
// D5: Ztt V0.7 Matrix Instructions (`0x2B, f3=000`, `+xbdlztt`)
//===----------------------------------------------------------------------===//

let Predicates = [HasVendorXBDLZtt, IsRV64] in {
  let mayLoad = 0, mayStore = 0 in {
    def BDL_ZTT_MSETTILEM : RVInstBDLZtt<0x6b, (outs GPR:$rd), (ins GPR:$rs1),
                                         "bdl.msettilem", "$rd, $rs1"> {
      bits<5> rd;
      bits<5> rs1;
      let Inst{24-20} = 0x00;
      let Inst{19-15} = rs1;
      let Inst{11-7} = rd;
    }

    def BDL_ZTT_MSETTILEK : RVInstBDLZtt<0x6b, (outs GPR:$rd), (ins GPR:$rs1),
                                         "bdl.msettilek", "$rd, $rs1"> {
      bits<5> rd;
      bits<5> rs1;
      let Inst{24-20} = 0x01;
      let Inst{19-15} = rs1;
      let Inst{11-7} = rd;
    }

    def BDL_ZTT_MSETTILEN : RVInstBDLZtt<0x6b, (outs GPR:$rd), (ins GPR:$rs1),
                                         "bdl.msettilen", "$rd, $rs1"> {
      bits<5> rd;
      bits<5> rs1;
      let Inst{24-20} = 0x02;
      let Inst{19-15} = rs1;
      let Inst{11-7} = rd;
    }

    def BDL_ZTT_MSETGROUPMODEI : RVInstBDLZtt<0x6b, (outs),
                                              (ins bdl_ztt_gmode:$mode),
                                              "bdl.msetgroupmodei", "$mode"> {
      bits<5> mode;
      let Inst{24-20} = 0x04;
      let Inst{19-15} = mode;
      let Inst{11-7} = 0b00000;
    }

    def BDL_ZTT_MSETTYP : RVInstBDLZtt<0x51, (outs),
                                       (ins uimm3:$md, GPR:$rs1),
                                       "bdl.msettyp", "$md, $rs1"> {
      bits<3> md;
      bits<5> rs1;
      let Inst{24-20} = 0x03;
      let Inst{19-15} = rs1;
      let Inst{11-10} = 0b00;
      let Inst{9-7} = md;
    }

    def BDL_ZTT_ASETTYP : RVInstBDLZtt<0x51, (outs),
                                       (ins uimm3:$ad, GPR:$rs1),
                                       "bdl.asettyp", "$ad, $rs1"> {
      bits<3> ad;
      bits<5> rs1;
      let Inst{24-20} = 0x01;
      let Inst{19-15} = rs1;
      let Inst{11-10} = 0b01;
      let Inst{9-7} = ad;
    }

    def BDL_ZTT_MCONV_EW : RVInstBDLZtt<0x51, (outs),
                                        (ins uimm3:$md, uimm3:$ms1),
                                        "bdl.mconv.ew", "$md, $ms1"> {
      bits<3> md;
      bits<3> ms1;
      let Inst{24-20} = 0x0d;
      let Inst{19-18} = 0b00;
      let Inst{17-15} = ms1;
      let Inst{11-10} = 0b00;
      let Inst{9-7} = md;
    }

    // 2D Matrix Multiply
    class BDLZttMma<bits<7> f7, string opstr>
        : RVInstBDLZtt<f7, (outs), (ins uimm3:$acc, uimm3:$mA, uimm3:$mB),
                       opstr, "$acc, $mA, $mB"> {
      bits<3> acc;
      bits<3> mA;
      bits<3> mB;
      let Inst{24-23} = 0b00;
      let Inst{22-20} = mB;
      let Inst{19-18} = 0b00;
      let Inst{17-15} = mA;
      let Inst{11-10} = 0b01;
      let Inst{9-7} = acc;
    }

    def BDL_ZTT_MMUL_2D      : BDLZttMma<0x6c, "bdl.mmul.2d">;
    def BDL_ZTT_MMULACC_2D   : BDLZttMma<0x4a, "bdl.mmulacc.2d">;
    def BDL_ZTT_MMULSP_2D    : BDLZttMma<0x6e, "bdl.mmulsp.2d">;
    def BDL_ZTT_MMULSPACC_2D : BDLZttMma<0x6f, "bdl.mmulspacc.2d">;
  } // mayLoad = 0, mayStore = 0

  // Ztt Memory Load / Store
  class BDLZttMem<bits<7> f7, Operand mr5Op, bit isLd, bit isSt, string opstr>
      : RVInstBDLZtt<f7, (outs), (ins mr5Op:$mr5, GPR:$rs1, GPR:$rs2),
                     opstr, "$mr5, (${rs1}), $rs2"> {
    bits<5> mr5;
    bits<5> rs1;
    bits<5> rs2;
    let Inst{24-20} = rs2;
    let Inst{19-15} = rs1;
    let Inst{11-7} = mr5;
    let mayLoad = isLd;
    let mayStore = isSt;
  }

  def BDL_ZTT_MLS_ST      : BDLZttMem<0x54, bdl_mr5_any, 1, 0, "bdl.mls.st">;
  def BDL_ZTT_MSS_ST      : BDLZttMem<0x56, bdl_mr5_any, 0, 1, "bdl.mss.st">;
  def BDL_ZTT_MSS_TST     : BDLZttMem<0x57, bdl_mr5_acc, 0, 1, "bdl.mss.tst">;
  def BDL_ZTT_MLFACTOR_MX : BDLZttMem<0x68, bdl_mr5_ab,  1, 0, "bdl.mlfactor.mx">;
  def BDL_ZTT_MLFACTOR_NV : BDLZttMem<0x6a, bdl_mr5_ab,  1, 0, "bdl.mlfactor.nv">;
  def BDL_ZTT_MLSPARSE    : BDLZttMem<0x6d, bdl_mr5_b,   1, 0, "bdl.mlsparse">;
} // Predicates = [HasVendorXBDLZtt, IsRV64]

//===----------------------------------------------------------------------===//
// D6: RVV Custom-2 Instructions (`0x5B`, `+xbdlrvv`)
//===----------------------------------------------------------------------===//

let Predicates = [HasVendorXBDLRVV, IsRV64] in {
  def BDL_VSETFPCFG : RVInst<(outs), (ins uimm4:$imm),
                             "bdl.vsetfpcfg", "$imm", [], InstFormatOther> {
    bits<4> imm;
    let Inst{31-26} = 0b010010;
    let Inst{25-19} = 0b0000000;
    let Inst{18-15} = imm;
    let Inst{14-7} = 0b00000000;
    let Inst{6-0} = OPC_CUSTOM_2.Value;
    let Defs = [VFPCFG];
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
  }

  def BDL_VBCFG : RVInst<(outs), (ins GPR:$rs1),
                         "bdl.vbcfg", "$rs1", [], InstFormatOther> {
    bits<5> rs1;
    let Inst{31-26} = 0b011100;
    let Inst{25-20} = 0b000000;
    let Inst{19-15} = rs1;
    let Inst{14-7} = 0b00000000;
    let Inst{6-0} = OPC_CUSTOM_2.Value;
    let hasSideEffects = 1;
    let mayLoad = 0;
    let mayStore = 0;
  }

  // SFU (funct6 = 0x13, rs1 = X7 = 0b00111, funct3 = 0..7)
  def BDL_VSFU_EXP2_V    : RVInstBDLCustom2VUnary<0x13, 0x7, 0, "bdl.vsfu.exp2.v">;
  def BDL_VSFU_LOG2_V    : RVInstBDLCustom2VUnary<0x13, 0x7, 1, "bdl.vsfu.log2.v">;
  def BDL_VSFU_RCP_V     : RVInstBDLCustom2VUnary<0x13, 0x7, 2, "bdl.vsfu.rcp.v">;
  def BDL_VSFU_SIGMOID_V : RVInstBDLCustom2VUnary<0x13, 0x7, 3, "bdl.vsfu.sigmoid.v">;
  def BDL_VSFU_RSQRT_V   : RVInstBDLCustom2VUnary<0x13, 0x7, 4, "bdl.vsfu.rsqrt.v">;
  def BDL_VSFU_SIN_V     : RVInstBDLCustom2VUnary<0x13, 0x7, 5, "bdl.vsfu.sin.v">;
  def BDL_VSFU_COS_V     : RVInstBDLCustom2VUnary<0x13, 0x7, 6, "bdl.vsfu.cos.v">;
  def BDL_VSFU_TANH_V    : RVInstBDLCustom2VUnary<0x13, 0x7, 7, "bdl.vsfu.tanh.v">;

  // FP8 direct conversion (funct6 = 0x18, rs1 = 0, funct3 = 0..1)
  def BDL_VCVT_FP8E4M3_V : RVInstBDLCustom2VUnary<0x18, 0x0, 0, "bdl.vcvt.fp8e4m3.v">;
  def BDL_VCVT_FP8E5M2_V : RVInstBDLCustom2VUnary<0x18, 0x0, 1, "bdl.vcvt.fp8e5m2.v">;

  // MX scale extraction (funct6 = 0x18|mx_fmt, rs1 = 0, funct3 = 2, vl <= 8)
  def BDL_VCVTM_SCALE_FP4_V  : RVInstBDLCustom2VUnary<0x18, 0x0, 2, "bdl.vcvtm.scale.fp4.v">;
  def BDL_VCVTM_SCALE_E4M3_V : RVInstBDLCustom2VUnary<0x19, 0x0, 2, "bdl.vcvtm.scale.e4m3.v">;
  def BDL_VCVTM_SCALE_E5M2_V : RVInstBDLCustom2VUnary<0x1a, 0x0, 2, "bdl.vcvtm.scale.e5m2.v">;

  // MX / NV block quantization (funct6 = 0x18, funct3 = 3..6)
  def BDL_VCVTM_QUANT_FP4_VV  : RVInstBDLCustom2VBinary<0x18, 3, "bdl.vcvtm.fp4.vv">;
  def BDL_VCVTM_QUANT_E4M3_VV : RVInstBDLCustom2VBinary<0x18, 4, "bdl.vcvtm.fp8e4m3.vv">;
  def BDL_VCVTM_QUANT_E5M2_VV : RVInstBDLCustom2VBinary<0x18, 5, "bdl.vcvtm.fp8e5m2.vv">;
  def BDL_VCVTN_FP4_VV        : RVInstBDLCustom2VBinary<0x18, 6, "bdl.vcvtn.fp4.vv">;

  // Single-row reduction broadcast (funct6 = 0x34, vm = 1, rs1 = 0, funct3 = 4)
  def BDL_VTREDMV_V : RVInst<(outs VR:$vd), (ins VR:$vs2),
                             "bdl.vtredmv.v", "$vd, $vs2", [], InstFormatOther> {
    bits<5> vd;
    bits<5> vs2;
    let Inst{31-26} = 0x34;
    let Inst{25} = 1;
    let Inst{24-20} = vs2;
    let Inst{19-15} = 0b00000;
    let Inst{14-12} = 0b100;
    let Inst{11-7} = vd;
    let Inst{6-0} = OPC_CUSTOM_2.Value;
    let Uses = [VL, VTYPE];
    let hasSideEffects = 0;
    let mayLoad = 0;
    let mayStore = 0;
  }
} // Predicates = [HasVendorXBDLRVV, IsRV64]

} // DecoderNamespace = "XBDL"

//===----------------------------------------------------------------------===//
// PreEmit Atomic Bundle Pseudos (Expanded in RISCVExpandPseudoPreEmit)
//
// Exact Size = 4 * N matches expanded instruction count so RISCVInstrInfo's
// getInstSizeInBytes invariant holds strictly after post-RA scheduling.
//===----------------------------------------------------------------------===//

let isPseudo = 1, isCodeGenOnly = 1, hasSideEffects = 1, isConvergent = 1,
    isNotDuplicable = 1 in {
  let Predicates = [HasVendorXBDLDMA, IsRV64], mayLoad = 1, mayStore = 1 in {
    def PseudoBDL_DMA_LAUNCH_RAW
        : Pseudo<(outs), (ins GPR:$exec), []> {
      let Size = 4;
    }
    def PseudoBDL_DMA_LAUNCH_CLR
        : Pseudo<(outs), (ins GPRNoX0:$w1c, GPR:$exec), []> {
      let Size = 8;
    }
    def PseudoBDL_DMA_LAUNCH_ARRIVE
        : Pseudo<(outs), (ins uimm6:$eid, GPR:$exec), []> {
      let Size = 8;
    }
    def PseudoBDL_DMA_LAUNCH_CLR_ARRIVE
        : Pseudo<(outs), (ins uimm6:$eid, GPRNoX0:$w1c, GPR:$exec), []> {
      let Size = 12;
    }
    def PseudoBDL_DMA_LAUNCH_WAIT
        : Pseudo<(outs), (ins uimm6:$eid, GPRNoX0:$wait_shl2, GPR:$exec), []> {
      let Size = 8;
    }
    def PseudoBDL_DMA_LAUNCH_CLR_WAIT
        : Pseudo<(outs), (ins uimm6:$eid, GPRNoX0:$wait_shl2, GPRNoX0:$w1c, GPR:$exec), []> {
      let Size = 12;
    }
    def PseudoBDL_DMA_LAUNCH_WAIT_CLEAR
        : Pseudo<(outs), (ins uimm6:$eid, GPRNoX0:$wait_shl2, GPR:$exec), []> {
      let Size = 12;
    }
    def PseudoBDL_DMA_LAUNCH_CLR_WAIT_CLEAR
        : Pseudo<(outs), (ins uimm6:$eid, GPRNoX0:$wait_shl2, GPRNoX0:$w1c, GPR:$exec), []> {
      let Size = 16;
    }
    // Checked DMA_STATUS poll loop (exact dynamic size via getInstSizeInBytes, max 88B).
    let Constraints = "@earlyclobber $rd,@earlyclobber $tmp1,@earlyclobber $tmp2" in
    def PseudoBDL_DMA_POLL_STATUS
        : Pseudo<(outs GPRNoX0:$rd, GPRNoX0:$tmp1, GPRNoX0:$tmp2),
                 (ins i64imm:$has_guard, GPR:$guard, i64imm:$ch_mask,
                      GPR:$max_iters, i64imm:$trap_on_err), []> {
      let Size = 88;
    }
    // Checked dma.g.wait (`bdl.dma.g.wait` + `srli 16` + `beq` + `ebreak`, 16B).
    let Constraints = "@earlyclobber $rd,@earlyclobber $tmp1" in
    def PseudoBDL_DMA_G_WAIT_CHECKED
        : Pseudo<(outs GPRNoX0:$rd, GPRNoX0:$tmp1), (ins uimm4:$gid), []> {
      let Size = 16;
    }
  }

  let Predicates = [HasVendorXBDLEvt, IsRV64], mayLoad = 1, mayStore = 1 in {
    // v.inquire.<eid> x0, x0 + v.arrive.<eid> x0 (single-slot masterId atomic pair)
    def PseudoBDL_RVV_INQUIRE_ARRIVE : Pseudo<(outs), (ins uimm6:$eid), []> {
      let Size = 8;
    }
    // m.clear.<eid> x0 + fence iorw, iorw
    def PseudoBDL_RVM_CLEAR_FENCE : Pseudo<(outs), (ins uimm6:$eid), []> {
      let Size = 8;
    }
    // m.inquire.<eid> x0 + fence rw, rw + csrr $rd, 0x811
    def PseudoBDL_RVM_INQUIRE_PHASE : Pseudo<(outs GPR:$rd), (ins uimm6:$eid), []> {
      let Size = 12;
    }
    // CPU monotonic event poll (`bdl.event.count.r` + `bltu`, 8B).
    let Constraints = "@earlyclobber $tmp1" in
    def PseudoBDL_EVENT_CPU_POLL_GE
        : Pseudo<(outs GPRNoX0:$tmp1), (ins uimm6:$eid, GPR:$exp_cnt), []> {
      let Size = 8;
    }
    // Dynamic-count RVV inquire+arrive loop (`beq` + `addi` + `v.inquire` + `v.arrive` + `addi` + `bne`, 24B).
    let Constraints = "@earlyclobber $tmp1" in
    def PseudoBDL_RVV_INQUIRE_ARRIVE_DYN
        : Pseudo<(outs GPRNoX0:$tmp1), (ins uimm6:$eid, GPR:$cnt), []> {
      let Size = 24;
    }
    // Dynamic-count RVM arrive loop (`beq` + `addi` + `m.arrive` + `addi` + `bne`, 20B).
    let Constraints = "@earlyclobber $tmp1" in
    def PseudoBDL_RVM_ARRIVE_DYN
        : Pseudo<(outs GPRNoX0:$tmp1), (ins uimm6:$eid, GPR:$cnt), []> {
      let Size = 20;
    }
  }
} // isPseudo = 1, hasSideEffects = 1, isConvergent = 1, isNotDuplicable = 1

//===----------------------------------------------------------------------===//
// D6 Custom-2 RISCVVPseudo Definitions (Full RISCVInsertVSETVLI Integration)
//===----------------------------------------------------------------------===//

class BDLVUnaryPseudo<Instruction Base, VReg dstRC, VReg srcRC, LMULInfo lm,
                      bit earlyClobber, AltFmtType altFmt = DONT_CARE_ALTFMT>
    : RISCVVPseudo<(outs dstRC:$vd),
                   (ins dstRC:$passthru, srcRC:$vs2,
                        AVL:$vl, sew:$sew, vec_policy:$policy)> {
  let BaseInstr = Base;
  let VLMul = lm.value;
  let HasVLOp = 1;
  let HasSEWOp = 1;
  let HasVecPolicyOp = 1;
  let AltFmtType = altFmt;
  let IncludeInInversePseudoTable = 0;
  let Uses = [VL, VTYPE];
  let Constraints = !if(earlyClobber, "@earlyclobber $vd, $vd = $passthru",
                                      "$vd = $passthru");
  let hasSideEffects = 0;
  let mayLoad = 0;
  let mayStore = 0;
}

class BDLVUnaryMaskPseudo<Instruction Base, VReg dstRC, VReg srcRC, LMULInfo lm,
                          bit earlyClobber, AltFmtType altFmt = DONT_CARE_ALTFMT>
    : RISCVVPseudo<(outs dstRC:$vd),
                   (ins dstRC:$passthru, srcRC:$vs2, VMV0:$vm,
                        AVL:$vl, sew:$sew, vec_policy:$policy)>,
      RISCVMaskedPseudo<MaskIdx = 2> {
  let BaseInstr = Base;
  let VLMul = lm.value;
  let HasVLOp = 1;
  let HasSEWOp = 1;
  let HasVecPolicyOp = 1;
  let UsesMaskPolicy = 1;
  let AltFmtType = altFmt;
  let IncludeInInversePseudoTable = 0;
  let Uses = [VL, VTYPE];
  let Constraints = !if(earlyClobber, "@earlyclobber $vd, $vd = $passthru",
                                      "$vd = $passthru");
  let hasSideEffects = 0;
  let mayLoad = 0;
  let mayStore = 0;
}

class BDLVBinaryPseudo<Instruction Base, VReg dstRC, VReg srcRC, VReg scaleRC,
                       LMULInfo lm, AltFmtType altFmt>
    : RISCVVPseudo<(outs dstRC:$vd),
                   (ins dstRC:$passthru, srcRC:$vs2, scaleRC:$vs1,
                        AVL:$vl, sew:$sew, vec_policy:$policy)> {
  let BaseInstr = Base;
  let VLMul = lm.value;
  let HasVLOp = 1;
  let HasSEWOp = 1;
  let HasVecPolicyOp = 1;
  let AltFmtType = altFmt;
  let IncludeInInversePseudoTable = 0;
  let Uses = [VL, VTYPE];
  let Constraints = "@earlyclobber $vd, $vd = $passthru";
  let hasSideEffects = 0;
  let mayLoad = 0;
  let mayStore = 0;
}

class BDLVBinaryMaskPseudo<Instruction Base, VReg dstRC, VReg srcRC, VReg scaleRC,
                           LMULInfo lm, AltFmtType altFmt>
    : RISCVVPseudo<(outs dstRC:$vd),
                   (ins dstRC:$passthru, srcRC:$vs2, scaleRC:$vs1, VMV0:$vm,
                        AVL:$vl, sew:$sew, vec_policy:$policy)>,
      RISCVMaskedPseudo<MaskIdx = 3> {
  let BaseInstr = Base;
  let VLMul = lm.value;
  let HasVLOp = 1;
  let HasSEWOp = 1;
  let HasVecPolicyOp = 1;
  let UsesMaskPolicy = 1;
  let AltFmtType = altFmt;
  let IncludeInInversePseudoTable = 0;
  let Uses = [VL, VTYPE];
  let Constraints = "@earlyclobber $vd, $vd = $passthru";
  let hasSideEffects = 0;
  let mayLoad = 0;
  let mayStore = 0;
}

class BDLVTredmvPseudo<VReg dstRC, LMULInfo lm>
    : RISCVVPseudo<(outs dstRC:$vd),
                   (ins dstRC:$passthru, VR:$vs2, AVL:$vl, sew:$sew, vec_policy:$policy)> {
  let BaseInstr = BDL_VTREDMV_V;
  let VLMul = lm.value;
  let HasVLOp = 1;
  let HasSEWOp = 1;
  let HasVecPolicyOp = 1;
  let ReadsPastVL = 1;
  let IncludeInInversePseudoTable = 0;
  let Uses = [VL, VTYPE];
  let Constraints = "@earlyclobber $vd, $vd = $passthru";
  let hasSideEffects = 0;
  let mayLoad = 0;
  let mayStore = 0;
}

let Predicates = [HasVendorXBDLRVV, IsRV64] in {
  // SFU pseudos across LMUL = 1, 2, 4, 8
  foreach Op = ["EXP2", "LOG2", "RCP", "SIGMOID", "RSQRT", "SIN", "COS", "TANH"] in {
    defvar Base = !cast<Instruction>("BDL_VSFU_" # Op # "_V");
    foreach lm = [V_M1, V_M2, V_M4, V_M8] in {
      def "PseudoBDL_VSFU_" # Op # "_" # lm.MX
          : BDLVUnaryPseudo<Base, lm.vrclass, lm.vrclass, lm, 0, IS_NOT_ALTFMT>;
      def "PseudoBDL_VSFU_" # Op # "_" # lm.MX # "_MASK"
          : BDLVUnaryMaskPseudo<Base, GetVRegNoV0<lm.vrclass>.R, lm.vrclass, lm, 0, IS_NOT_ALTFMT>;
    }
  }

  // FP8 conversion pseudos (FP16=NotAltFmt and BF16=AltFmt, narrowing dst EMUL = max(1, LMUL/2))
  foreach Fmt = ["FP8E4M3", "FP8E5M2"] in {
    defvar Base = !cast<Instruction>("BDL_VCVT_" # Fmt # "_V");
    foreach isAlt = [0, 1] in {
      defvar altSuf = !if(isAlt, "_ALT", "");
      defvar altTy = !if(isAlt, IS_ALTFMT, IS_NOT_ALTFMT);
      def "PseudoBDL_VCVT_" # Fmt # altSuf # "_M1"
          : BDLVUnaryPseudo<Base, VR, VR, V_M1, 1, altTy>;
      def "PseudoBDL_VCVT_" # Fmt # altSuf # "_M1_MASK"
          : BDLVUnaryMaskPseudo<Base, VRNoV0, VR, V_M1, 1, altTy>;
      def "PseudoBDL_VCVT_" # Fmt # altSuf # "_M2"
          : BDLVUnaryPseudo<Base, VR, VRM2, V_M2, 1, altTy>;
      def "PseudoBDL_VCVT_" # Fmt # altSuf # "_M2_MASK"
          : BDLVUnaryMaskPseudo<Base, VRNoV0, VRM2, V_M2, 1, altTy>;
      def "PseudoBDL_VCVT_" # Fmt # altSuf # "_M4"
          : BDLVUnaryPseudo<Base, VRM2, VRM4, V_M4, 1, altTy>;
      def "PseudoBDL_VCVT_" # Fmt # altSuf # "_M4_MASK"
          : BDLVUnaryMaskPseudo<Base, VRM2NoV0, VRM4, V_M4, 1, altTy>;
      def "PseudoBDL_VCVT_" # Fmt # altSuf # "_M8"
          : BDLVUnaryPseudo<Base, VRM4, VRM8, V_M8, 1, altTy>;
      def "PseudoBDL_VCVT_" # Fmt # altSuf # "_M8_MASK"
          : BDLVUnaryMaskPseudo<Base, VRM4NoV0, VRM8, V_M8, 1, altTy>;
    }
  }

  // MX scale extraction pseudos (LMUL=1, vl <= 8 enforced fail-closed in ISel)
  foreach Fmt = ["FP4", "E4M3", "E5M2"] in {
    defvar Base = !cast<Instruction>("BDL_VCVTM_SCALE_" # Fmt # "_V");
    foreach isAlt = [0, 1] in {
      defvar altSuf = !if(isAlt, "_ALT", "");
      defvar altTy = !if(isAlt, IS_ALTFMT, IS_NOT_ALTFMT);
      def "PseudoBDL_VCVTM_SCALE_" # Fmt # altSuf # "_M1"
          : BDLVUnaryPseudo<Base, VR, VR, V_M1, 1, altTy>;
      def "PseudoBDL_VCVTM_SCALE_" # Fmt # altSuf # "_M1_MASK"
          : BDLVUnaryMaskPseudo<Base, VRNoV0, VR, V_M1, 1, altTy>;
    }
  }

  // MX / NV block quantization pseudos across LMUL = 1, 2, 4, 8
  foreach QOp = ["VCVTM_QUANT_FP4", "VCVTM_QUANT_E4M3", "VCVTM_QUANT_E5M2", "VCVTN_FP4"] in {
    defvar Base = !cast<Instruction>("BDL_" # QOp # "_VV");
    foreach isAlt = [0, 1] in {
      defvar altSuf = !if(isAlt, "_ALT", "");
      defvar altTy = !if(isAlt, IS_ALTFMT, IS_NOT_ALTFMT);
      def "PseudoBDL_" # QOp # altSuf # "_M1"
          : BDLVBinaryPseudo<Base, VR, VR, VR, V_M1, altTy>;
      def "PseudoBDL_" # QOp # altSuf # "_M1_MASK"
          : BDLVBinaryMaskPseudo<Base, VRNoV0, VR, VR, V_M1, altTy>;
      def "PseudoBDL_" # QOp # altSuf # "_M2"
          : BDLVBinaryPseudo<Base, VR, VRM2, VR, V_M2, altTy>;
      def "PseudoBDL_" # QOp # altSuf # "_M2_MASK"
          : BDLVBinaryMaskPseudo<Base, VRNoV0, VRM2, VR, V_M2, altTy>;
      def "PseudoBDL_" # QOp # altSuf # "_M4"
          : BDLVBinaryPseudo<Base, VRM2, VRM4, VR, V_M4, altTy>;
      def "PseudoBDL_" # QOp # altSuf # "_M4_MASK"
          : BDLVBinaryMaskPseudo<Base, VRM2NoV0, VRM4, VR, V_M4, altTy>;
      def "PseudoBDL_" # QOp # altSuf # "_M8"
          : BDLVBinaryPseudo<Base, VRM4, VRM8, VR, V_M8, altTy>;
      def "PseudoBDL_" # QOp # altSuf # "_M8_MASK"
          : BDLVBinaryMaskPseudo<Base, VRM4NoV0, VRM8, VR, V_M8, altTy>;
    }
  }

  // vtredmv pseudos across dst LMUL = 1, 2, 4, 8 (src strictly VR LMUL=1, @earlyclobber)
  def PseudoBDL_VTREDMV_M1 : BDLVTredmvPseudo<VR,   V_M1>;
  def PseudoBDL_VTREDMV_M2 : BDLVTredmvPseudo<VRM2, V_M2>;
  def PseudoBDL_VTREDMV_M4 : BDLVTredmvPseudo<VRM4, V_M4>;
  def PseudoBDL_VTREDMV_M8 : BDLVTredmvPseudo<VRM8, V_M8>;
} // Predicates = [HasVendorXBDLRVV, IsRV64]

//===----------------------------------------------------------------------===//
// Void CSR Write Pseudos & Scalar BF16 FPR16 Glue (Zero Zfbfmin Opcodes)
//===----------------------------------------------------------------------===//

let isCodeGenOnly = 1, hasSideEffects = 1 in {
  let Predicates = [HasVendorXBDLZtt, IsRV64], mayLoad = 0, mayStore = 0 in {
    def PseudoBDL_ZTT_CLEAR_AMESTATUS_W0C
        : Pseudo<(outs), (ins), [(int_riscv_bdl_ztt_clear_amestatus_w0c)]>,
          PseudoInstExpansion<(CSRRW X0, 0x800, X0)>;
  }

  let Predicates = [HasVendorXBDLRVV, IsRV64], mayLoad = 1, mayStore = 1 in {
    def PseudoBDL_CSRW_VSWIZZLE
        : Pseudo<(outs), (ins GPR:$val), [(int_riscv_bdl_csrw_vswizzle GPR:$val)]>,
          PseudoInstExpansion<(CSRRW X0, 0x802, GPR:$val)>;
    def PseudoBDL_CSRW_VREAD_TRANSPOSE
        : Pseudo<(outs), (ins GPR:$val), [(int_riscv_bdl_csrw_vread_transpose GPR:$val)]>,
          PseudoInstExpansion<(CSRRW X0, 0x803, GPR:$val)>;
    def PseudoBDL_CSRW_VMEM_COMPLETION
        : Pseudo<(outs), (ins GPR:$val), [(int_riscv_bdl_csrw_vmem_completion GPR:$val)]>,
          PseudoInstExpansion<(CSRRW X0, 0x804, GPR:$val)>;
    def PseudoBDL_CSRW_PMA
        : Pseudo<(outs), (ins GPR:$val), [(int_riscv_bdl_csrw_pma GPR:$val)]>,
          PseudoInstExpansion<(CSRRW X0, 0xbc0, GPR:$val)>;
  }

  let Predicates = [HasVendorXBDLRVV, IsRV64], mayLoad = 0, mayStore = 0 in {
    def PseudoBDL_CSRS_ICACHE_PREFETCH
        : Pseudo<(outs), (ins GPR:$bit19), []>,
          PseudoInstExpansion<(CSRRS X0, 0x7c5, GPR:$bit19)>;
  }
}

def BDLNoStdExtZfbfmin : Predicate<"!Subtarget->hasStdExtZfbfmin()">;

def bdl_tuimm3 : TImmLeaf<i32, [{ return isUInt<3>(Imm); }]>;
def bdl_tuimm4 : TImmLeaf<i32, [{ return isUInt<4>(Imm); }]>;
def bdl_tuimm6 : TImmLeaf<i32, [{ return isUInt<6>(Imm); }]>;
def bdl_tgmode : TImmLeaf<i32, [{ return Imm == 0 || Imm == 2; }]>;

def BDLZExtTimToI64 : SDNodeXForm<timm, [{
  return CurDAG->getTargetConstant(N->getZExtValue(), SDLoc(N), MVT::i64);
}]>;

//===----------------------------------------------------------------------===//
// Scalar & Control Intrinsic Selection Patterns
//===----------------------------------------------------------------------===//

let Predicates = [HasVendorXBDLDMA, IsRV64] in {
  def : Pat<(int_riscv_bdl_dmalaunch GPR:$exec),
            (BDL_DMALAUNCH GPR:$exec)>;
  def : Pat<(int_riscv_bdl_dma_g_commit bdl_tuimm4:$gid),
            (BDL_DMA_G_COMMIT (BDLZExtTimToI64 $gid))>;
  def : Pat<(i64 (int_riscv_bdl_dma_g_wait bdl_tuimm4:$gid)),
            (BDL_DMA_G_WAIT (BDLZExtTimToI64 $gid))>;
  def : Pat<(int_riscv_bdl_dma_event_arrive bdl_tuimm6:$eid),
            (BDL_DMA_EVENT_ARRIVE (BDLZExtTimToI64 $eid))>;
  def : Pat<(int_riscv_bdl_dma_event_clear bdl_tuimm6:$eid),
            (BDL_DMA_EVENT_CLEAR (BDLZExtTimToI64 $eid))>;
  def : Pat<(i64 (int_riscv_bdl_dma_event_inquire bdl_tuimm6:$eid)),
            (BDL_DMA_EVENT_INQUIRE (BDLZExtTimToI64 $eid))>;
}

let Predicates = [HasVendorXBDLEvt, IsRV64] in {
  def : Pat<(i64 (int_riscv_bdl_event_count_read bdl_tuimm6:$eid)),
            (BDL_EVENT_COUNT_R (BDLZExtTimToI64 $eid))>;
  def : Pat<(i64 (int_riscv_bdl_rvv_inquire_master_id bdl_tuimm6:$eid)),
            (BDL_V_INQUIRE (BDLZExtTimToI64 $eid))>;
  def : Pat<(int_riscv_bdl_rvv_inquire_and_arrive bdl_tuimm6:$eid),
            (PseudoBDL_RVV_INQUIRE_ARRIVE (BDLZExtTimToI64 $eid))>;
  def : Pat<(int_riscv_bdl_rvv_wfe bdl_tuimm6:$eid, GPR:$exp),
            (BDL_V_WFE (BDLZExtTimToI64 $eid), GPR:$exp)>;
  def : Pat<(int_riscv_bdl_rvv_clear bdl_tuimm6:$eid, GPR:$cnt),
            (BDL_V_CLEAR (BDLZExtTimToI64 $eid), GPR:$cnt)>;
  def : Pat<(int_riscv_bdl_rvm_arrive bdl_tuimm6:$eid),
            (BDL_M_ARRIVE (BDLZExtTimToI64 $eid))>;
  def : Pat<(int_riscv_bdl_rvm_wfe bdl_tuimm6:$eid, GPR:$exp),
            (BDL_M_WFE (BDLZExtTimToI64 $eid), GPR:$exp)>;
  def : Pat<(i64 (int_riscv_bdl_rvm_inquire_phase bdl_tuimm6:$eid)),
            (PseudoBDL_RVM_INQUIRE_PHASE (BDLZExtTimToI64 $eid))>;
  def : Pat<(int_riscv_bdl_rvm_clear_and_fence bdl_tuimm6:$eid),
            (PseudoBDL_RVM_CLEAR_FENCE (BDLZExtTimToI64 $eid))>;
}

let Predicates = [HasVendorXBDLZtt, IsRV64] in {
  def : Pat<(i64 (int_riscv_bdl_ztt_msettilem GPR:$rs1)),
            (BDL_ZTT_MSETTILEM GPR:$rs1)>;
  def : Pat<(i64 (int_riscv_bdl_ztt_msettilek GPR:$rs1)),
            (BDL_ZTT_MSETTILEK GPR:$rs1)>;
  def : Pat<(i64 (int_riscv_bdl_ztt_msettilen GPR:$rs1)),
            (BDL_ZTT_MSETTILEN GPR:$rs1)>;
  def : Pat<(int_riscv_bdl_ztt_msetgroupmodei bdl_tgmode:$mode),
            (BDL_ZTT_MSETGROUPMODEI (BDLZExtTimToI64 $mode))>;
  def : Pat<(int_riscv_bdl_ztt_msettyp bdl_tuimm3:$slot, GPR:$md),
            (BDL_ZTT_MSETTYP (BDLZExtTimToI64 $slot), GPR:$md)>;
  def : Pat<(int_riscv_bdl_ztt_asettyp bdl_tuimm3:$acc, GPR:$ad),
            (BDL_ZTT_ASETTYP (BDLZExtTimToI64 $acc), GPR:$ad)>;
  def : Pat<(int_riscv_bdl_ztt_mconv_ew bdl_tuimm3:$dst, bdl_tuimm3:$src),
            (BDL_ZTT_MCONV_EW (BDLZExtTimToI64 $dst), (BDLZExtTimToI64 $src))>;
  def : Pat<(int_riscv_bdl_ztt_mmul_2d bdl_tuimm3:$acc, bdl_tuimm3:$mA, bdl_tuimm3:$mB),
            (BDL_ZTT_MMUL_2D (BDLZExtTimToI64 $acc), (BDLZExtTimToI64 $mA), (BDLZExtTimToI64 $mB))>;
  def : Pat<(int_riscv_bdl_ztt_mmulacc_2d bdl_tuimm3:$acc, bdl_tuimm3:$mA, bdl_tuimm3:$mB),
            (BDL_ZTT_MMULACC_2D (BDLZExtTimToI64 $acc), (BDLZExtTimToI64 $mA), (BDLZExtTimToI64 $mB))>;
  def : Pat<(int_riscv_bdl_ztt_mmulsp_2d bdl_tuimm3:$acc, bdl_tuimm3:$mA, bdl_tuimm3:$mB),
            (BDL_ZTT_MMULSP_2D (BDLZExtTimToI64 $acc), (BDLZExtTimToI64 $mA), (BDLZExtTimToI64 $mB))>;
  def : Pat<(int_riscv_bdl_ztt_mmulspacc_2d bdl_tuimm3:$acc, bdl_tuimm3:$mA, bdl_tuimm3:$mB),
            (BDL_ZTT_MMULSPACC_2D (BDLZExtTimToI64 $acc), (BDLZExtTimToI64 $mA), (BDLZExtTimToI64 $mB))>;
  def : Pat<(i64 (int_riscv_bdl_ztt_csrr_amestatus)),
            (CSRRS 0x800, (XLenVT X0))>;
}

let Predicates = [HasVendorXBDLRVV, IsRV64] in {
  def : Pat<(int_riscv_bdl_vsetfpcfg bdl_tuimm4:$uimm4),
            (BDL_VSETFPCFG (BDLZExtTimToI64 $uimm4))>;
  def : Pat<(int_riscv_bdl_vbcfg GPR:$rs1),
            (BDL_VBCFG GPR:$rs1)>;
  def : Pat<(int_riscv_bdl_csrs_icache_prefetch),
            (PseudoBDL_CSRS_ICACHE_PREFETCH (LUI 128))>;
}

let Predicates = [HasVendorXBDLRVV, BDLNoStdExtZfbfmin, IsRV64] in {
  def : Pat<(riscv_selectcc (XLenVT GPR:$lhs), GPR:$rhs, cond:$cc,
                            (bf16 FPR16:$truev), FPR16:$falsev),
            (Select_FPR16_Using_CC_GPR GPR:$lhs, GPR:$rhs,
             (CCtoRISCVCC $cc), FPR16:$truev, FPR16:$falsev)>;
  def : Pat<(riscv_selectcc (XLenVT GPR:$lhs), 0, cond:$cc,
                            (bf16 FPR16:$truev), FPR16:$falsev),
            (Select_FPR16_Using_CC_GPR GPR:$lhs, (XLenVT X0),
             (CCtoRISCVCC $cc), FPR16:$truev, FPR16:$falsev)>;
  def : LdPat<load, FLH, bf16>;
  def : StPat<store, FSH, FPR16, bf16>;
  def : Pat<(bf16 (riscv_fmv_h_x GPR:$src)), (FMV_H_X GPR:$src)>;
  def : Pat<(riscv_fmv_x_anyexth (bf16 FPR16:$src)), (FMV_X_H FPR16:$src)>;
  def : Pat<(riscv_fmv_x_signexth (bf16 FPR16:$src)), (FMV_X_H FPR16:$src)>;
  def : Pat<(f16 (bitconvert (bf16 FPR16:$src))), (f16 FPR16:$src)>;
  def : Pat<(bf16 (bitconvert (f16 FPR16:$src))), (bf16 FPR16:$src)>;
  // Exact scalar bf16 -> f32 without Zfbfmin: shift 16-bit payload to top half.
  def : Pat<(f32 (fpextend (bf16 FPR16:$rs1))),
            (FMV_W_X (SLLI (FMV_X_H FPR16:$rs1), 16))>;
}
