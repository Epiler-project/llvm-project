//===-- RISCVInstrFormatsBDL.td - BDLv1-mini Formats -------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Instruction formats and validated immediate operands for the BDLv1-mini
// XBDL vendor extensions (`+xbdldma`, `+xbdlevt`, `+xbdlztt`, `+xbdlrvv`).
//
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Validated Immediate Operands (Shared by AsmParser, Disassembler, and ISel)
//===----------------------------------------------------------------------===//

def BDLDmaCsrIdAsmOperand : AsmOperandClass {
  let Name = "BDLDmaCsrId";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = "InvalidBDLDmaCsrId";
  let DiagnosticString = "BDL DMA CSR id must be in range [0, 18]";
}
def bdl_dma_csr_id : RISCVUImmOp<6> {
  let ParserMatchClass = BDLDmaCsrIdAsmOperand;
  let DecoderMethod = "decodeBDLDmaCsrId";
  let MCOperandPredicate = [{
    int64_t Imm;
    return MCOp.evaluateAsConstantImm(Imm) && Imm >= 0 && Imm <= 0x12;
  }];
}

def BDLZttGModeAsmOperand : AsmOperandClass {
  let Name = "BDLZttGMode";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = "InvalidBDLZttGMode";
  let DiagnosticString = "BDL Ztt group mode immediate must be 0 or 2";
}
def bdl_ztt_gmode : RISCVUImmOp<5> {
  let ParserMatchClass = BDLZttGModeAsmOperand;
  let DecoderMethod = "decodeBDLZttGMode";
  let MCOperandPredicate = [{
    int64_t Imm;
    return MCOp.evaluateAsConstantImm(Imm) && (Imm == 0 || Imm == 2);
  }];
}

def BDLMr5AnyAsmOperand : AsmOperandClass {
  let Name = "BDLMr5Any";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = "InvalidBDLMr5Any";
  let DiagnosticString = "BDL Ztt mr5 slot must be in [0, 23] (A:0..7, Acc:8..15, B:16..23)";
}
def bdl_mr5_any : RISCVUImmOp<5> {
  let ParserMatchClass = BDLMr5AnyAsmOperand;
  let DecoderMethod = "decodeBDLMr5Any";
  let MCOperandPredicate = [{
    int64_t Imm;
    return MCOp.evaluateAsConstantImm(Imm) && Imm >= 0 && Imm <= 23;
  }];
}

def BDLMr5ABAsmOperand : AsmOperandClass {
  let Name = "BDLMr5AB";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = "InvalidBDLMr5AB";
  let DiagnosticString = "BDL Ztt mlfactor mr5 slot must be A (0..7) or B (16..23), never Acc (8..15)";
}
def bdl_mr5_ab : RISCVUImmOp<5> {
  let ParserMatchClass = BDLMr5ABAsmOperand;
  let DecoderMethod = "decodeBDLMr5AB";
  let MCOperandPredicate = [{
    int64_t Imm;
    return MCOp.evaluateAsConstantImm(Imm) &&
           ((Imm >= 0 && Imm <= 7) || (Imm >= 16 && Imm <= 23));
  }];
}

def BDLMr5AccAsmOperand : AsmOperandClass {
  let Name = "BDLMr5Acc";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = "InvalidBDLMr5Acc";
  let DiagnosticString = "BDL Ztt Acc mr5 slot must be in [8, 15]";
}
def bdl_mr5_acc : RISCVUImmOp<5> {
  let ParserMatchClass = BDLMr5AccAsmOperand;
  let DecoderMethod = "decodeBDLMr5Acc";
  let MCOperandPredicate = [{
    int64_t Imm;
    return MCOp.evaluateAsConstantImm(Imm) && Imm >= 8 && Imm <= 15;
  }];
}

def BDLMr5BAsmOperand : AsmOperandClass {
  let Name = "BDLMr5B";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = "InvalidBDLMr5B";
  let DiagnosticString = "BDL Ztt B-role mr5 slot must be in [16, 23]";
}
def bdl_mr5_b : RISCVUImmOp<5> {
  let ParserMatchClass = BDLMr5BAsmOperand;
  let DecoderMethod = "decodeBDLMr5B";
  let MCOperandPredicate = [{
    int64_t Imm;
    return MCOp.evaluateAsConstantImm(Imm) && Imm >= 16 && Imm <= 23;
  }];
}

//===----------------------------------------------------------------------===//
// Custom-0 (0x0B): D1 DMA, D2 CPU Event, D3 RVV Event, D4 RVM Event
//===----------------------------------------------------------------------===//

class RVInstBDLCustom0<bits<3> funct3, dag outs, dag ins,
                       string opcodestr, string argstr>
    : RVInst<outs, ins, opcodestr, argstr, [], InstFormatOther> {
  let Inst{14-12} = funct3;
  let Inst{6-0} = OPC_CUSTOM_0.Value;
  let hasSideEffects = 1;
  let mayLoad = 1;
  let mayStore = 1;
}

class RVInstBDLDma<bits<4> dmaOp, dag outs, dag ins,
                   string opcodestr, string argstr>
    : RVInstBDLCustom0<0b000, outs, ins, opcodestr, argstr> {
  let Inst{31-30} = 0b00;
  let Inst{29-26} = dmaOp;
}

class RVInstBDLCpuEvt<bits<4> regOff, dag outs, dag ins,
                      string opcodestr, string argstr>
    : RVInstBDLCustom0<0b001, outs, ins, opcodestr, argstr> {
  bits<6> eid;
  let Inst{31-30} = 0b00;
  let Inst{29-24} = eid;
  let Inst{23-20} = regOff;
}

class RVInstBDLRvvEvt<bits<2> func, dag outs, dag ins,
                      string opcodestr, string argstr>
    : RVInstBDLCustom0<0b010, outs, ins, opcodestr, argstr> {
  bits<6> eid;
  let Inst{31-28} = 0b0000;
  let Inst{27-26} = func;
  let Inst{25-20} = eid;
}

// D4 RVM Event has reversed bitfields vs D3: [27:22]=eid, [21:20]=func, rd=x0.
class RVInstBDLRvmEvt<bits<2> func, dag outs, dag ins,
                      string opcodestr, string argstr>
    : RVInstBDLCustom0<0b011, outs, ins, opcodestr, argstr> {
  bits<6> eid;
  let Inst{31-28} = 0b0000;
  let Inst{27-22} = eid;
  let Inst{21-20} = func;
  let Inst{11-7} = 0b00000;
}

//===----------------------------------------------------------------------===//
// Custom-1 (0x2B, f3=000): D5 Ztt V0.7 Matrix ISA
//===----------------------------------------------------------------------===//

class RVInstBDLZtt<bits<7> funct7, dag outs, dag ins,
                   string opcodestr, string argstr>
    : RVInst<outs, ins, opcodestr, argstr, [], InstFormatR> {
  let Inst{31-25} = funct7;
  let Inst{14-12} = 0b000;
  let Inst{6-0} = OPC_CUSTOM_1.Value;
  let hasSideEffects = 1;
}

//===----------------------------------------------------------------------===//
// Custom-2 (0x5B): D6 RVV Custom-2 SFU / Quant / Broadcast / Config
//===----------------------------------------------------------------------===//

class RVInstBDLCustom2VUnary<bits<6> funct6, bits<5> rs1Fixed, bits<3> funct3,
                             string opcodestr>
    : RVInst<(outs VR:$vd), (ins VR:$vs2, VMaskOp:$vm),
             opcodestr, "$vd, $vs2$vm", [], InstFormatOther> {
  bits<5> vd;
  bits<5> vs2;
  bit vm;
  let Inst{31-26} = funct6;
  let Inst{25} = vm;
  let Inst{24-20} = vs2;
  let Inst{19-15} = rs1Fixed;
  let Inst{14-12} = funct3;
  let Inst{11-7} = vd;
  let Inst{6-0} = OPC_CUSTOM_2.Value;
  let Uses = [VL, VTYPE];
  let hasSideEffects = 0;
  let mayLoad = 0;
  let mayStore = 0;
}

class RVInstBDLCustom2VBinary<bits<6> funct6, bits<3> funct3, string opcodestr>
    : RVInst<(outs VR:$vd), (ins VR:$vs2, VR:$vs1, VMaskOp:$vm),
             opcodestr, "$vd, $vs2, $vs1$vm", [], InstFormatOther> {
  bits<5> vd;
  bits<5> vs2;
  bits<5> vs1;
  bit vm;
  let Inst{31-26} = funct6;
  let Inst{25} = vm;
  let Inst{24-20} = vs2;
  let Inst{19-15} = vs1;
  let Inst{14-12} = funct3;
  let Inst{11-7} = vd;
  let Inst{6-0} = OPC_CUSTOM_2.Value;
  let Uses = [VL, VTYPE];
  let hasSideEffects = 0;
  let mayLoad = 0;
  let mayStore = 0;
}
