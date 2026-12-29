//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains one of the four passes that expand pseudo instructions
// into target instructions. This pass is run very late, but before atomic
// instructions are expanded.
//
//===----------------------------------------------------------------------===//

#include "RISCV.h"
#include "RISCVExpandPseudoBase.h"
#include "RISCVInstrInfo.h"
#include "RISCVSubtarget.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"

using namespace llvm;

#define RISCV_EXPAND_PSEUDO_PRE_EMIT_NAME                                      \
  "RISC-V Pseudo Instruction Expansion - Pre-Emit"

namespace {

class RISCVExpandPseudoPreEmitImpl final : public RISCVExpandPseudoImplBase {
  bool expandMI(MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI,
                MachineBasicBlock::iterator &NextMBBI) const override;

  bool expandCCOp(MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI,
                  MachineBasicBlock::iterator &NextMBBI) const;

  bool expandCCOpToCMov(MachineBasicBlock &MBB,
                        MachineBasicBlock::iterator MBBI) const;

  bool expandVMSET_VMCLR(MachineBasicBlock &MBB,
                         MachineBasicBlock::iterator MBBI,
                         unsigned Opcode) const;

  bool expandMV_FPR16INX(MachineBasicBlock &MBB,
                         MachineBasicBlock::iterator MBBI) const;

  bool expandMV_FPR32INX(MachineBasicBlock &MBB,
                         MachineBasicBlock::iterator MBBI) const;

  bool expandRV32ZdinxStore(MachineBasicBlock &MBB,
                            MachineBasicBlock::iterator MBBI) const;

  bool expandRV32ZdinxLoad(MachineBasicBlock &MBB,
                           MachineBasicBlock::iterator MBBI) const;

  bool
  expandPseudoReadVLENBViaVSETVLIX0(MachineBasicBlock &MBB,
                                    MachineBasicBlock::iterator MBBI) const;

  bool expandPseudoClearFPR64(MachineBasicBlock &MBB,
                              MachineBasicBlock::iterator MBBI) const;

  bool expandBDLAtomicBundle(MachineBasicBlock &MBB,
                             MachineBasicBlock::iterator MBBI) const;

  bool expandBDLSyncPollPseudo(MachineBasicBlock &MBB,
                               MachineBasicBlock::iterator MBBI,
                               MachineBasicBlock::iterator &NextMBBI) const;
};

class RISCVExpandPseudoPreEmitLegacy : public MachineFunctionPass {
public:
  static char ID;

  RISCVExpandPseudoPreEmitLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    return RISCVExpandPseudoPreEmitImpl().run(MF);
  }

  StringRef getPassName() const override {
    return RISCV_EXPAND_PSEUDO_PRE_EMIT_NAME;
  }
};

} // anonymous namespace

bool RISCVExpandPseudoPreEmitImpl::expandMI(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI,
    MachineBasicBlock::iterator &NextMBBI) const {
  // RISCVInstrInfo::getInstSizeInBytes expects that the total size of the
  // expanded instructions for each pseudo is correct in the Size field of the
  // tablegen definition for the pseudo.
  switch (MBBI->getOpcode()) {
  case RISCV::PseudoMV_FPR16INX:
    return expandMV_FPR16INX(MBB, MBBI);
  case RISCV::PseudoMV_FPR32INX:
    return expandMV_FPR32INX(MBB, MBBI);
  case RISCV::PseudoRV32ZdinxSD:
    return expandRV32ZdinxStore(MBB, MBBI);
  case RISCV::PseudoRV32ZdinxLD:
    return expandRV32ZdinxLoad(MBB, MBBI);
  case RISCV::PseudoCCMOVGPRNoX0:
  case RISCV::PseudoCCMOVGPR:
  case RISCV::PseudoCCADD:
  case RISCV::PseudoCCSUB:
  case RISCV::PseudoCCAND:
  case RISCV::PseudoCCOR:
  case RISCV::PseudoCCXOR:
  case RISCV::PseudoCCMAX:
  case RISCV::PseudoCCMAXU:
  case RISCV::PseudoCCMIN:
  case RISCV::PseudoCCMINU:
  case RISCV::PseudoCCMUL:
  case RISCV::PseudoCCLUI:
  case RISCV::PseudoCCQC_E_LB:
  case RISCV::PseudoCCQC_E_LH:
  case RISCV::PseudoCCQC_E_LW:
  case RISCV::PseudoCCQC_E_LHU:
  case RISCV::PseudoCCQC_E_LBU:
  case RISCV::PseudoCCLB:
  case RISCV::PseudoCCLH:
  case RISCV::PseudoCCLW:
  case RISCV::PseudoCCLHU:
  case RISCV::PseudoCCLBU:
  case RISCV::PseudoCCLWU:
  case RISCV::PseudoCCLD:
  case RISCV::PseudoCCQC_LI:
  case RISCV::PseudoCCQC_E_LI:
  case RISCV::PseudoCCADDW:
  case RISCV::PseudoCCSUBW:
  case RISCV::PseudoCCSLL:
  case RISCV::PseudoCCSRL:
  case RISCV::PseudoCCSRA:
  case RISCV::PseudoCCADDI:
  case RISCV::PseudoCCSLLI:
  case RISCV::PseudoCCSRLI:
  case RISCV::PseudoCCSRAI:
  case RISCV::PseudoCCANDI:
  case RISCV::PseudoCCORI:
  case RISCV::PseudoCCXORI:
  case RISCV::PseudoCCSLLW:
  case RISCV::PseudoCCSRLW:
  case RISCV::PseudoCCSRAW:
  case RISCV::PseudoCCADDIW:
  case RISCV::PseudoCCSLLIW:
  case RISCV::PseudoCCSRLIW:
  case RISCV::PseudoCCSRAIW:
  case RISCV::PseudoCCANDN:
  case RISCV::PseudoCCORN:
  case RISCV::PseudoCCXNOR:
  case RISCV::PseudoCCNDS_BFOS:
  case RISCV::PseudoCCNDS_BFOZ:
    return expandCCOp(MBB, MBBI, NextMBBI);
  case RISCV::PseudoVMCLR_M_B1:
  case RISCV::PseudoVMCLR_M_B2:
  case RISCV::PseudoVMCLR_M_B4:
  case RISCV::PseudoVMCLR_M_B8:
  case RISCV::PseudoVMCLR_M_B16:
  case RISCV::PseudoVMCLR_M_B32:
  case RISCV::PseudoVMCLR_M_B64:
    // vmclr.m vd => vmxor.mm vd, vd, vd
    return expandVMSET_VMCLR(MBB, MBBI, RISCV::VMXOR_MM);
  case RISCV::PseudoVMSET_M_B1:
  case RISCV::PseudoVMSET_M_B2:
  case RISCV::PseudoVMSET_M_B4:
  case RISCV::PseudoVMSET_M_B8:
  case RISCV::PseudoVMSET_M_B16:
  case RISCV::PseudoVMSET_M_B32:
  case RISCV::PseudoVMSET_M_B64:
    // vmset.m vd => vmxnor.mm vd, vd, vd
    return expandVMSET_VMCLR(MBB, MBBI, RISCV::VMXNOR_MM);
  case RISCV::PseudoReadVLENBViaVSETVLIX0:
    return expandPseudoReadVLENBViaVSETVLIX0(MBB, MBBI);
  case RISCV::PseudoClearFPR64:
    return expandPseudoClearFPR64(MBB, MBBI);
  case RISCV::PseudoBDL_DMA_LAUNCH_RAW:
  case RISCV::PseudoBDL_DMA_LAUNCH_CLR:
  case RISCV::PseudoBDL_DMA_LAUNCH_ARRIVE:
  case RISCV::PseudoBDL_DMA_LAUNCH_CLR_ARRIVE:
  case RISCV::PseudoBDL_DMA_LAUNCH_WAIT:
  case RISCV::PseudoBDL_DMA_LAUNCH_CLR_WAIT:
  case RISCV::PseudoBDL_DMA_LAUNCH_WAIT_CLEAR:
  case RISCV::PseudoBDL_DMA_LAUNCH_CLR_WAIT_CLEAR:
  case RISCV::PseudoBDL_RVV_INQUIRE_ARRIVE:
  case RISCV::PseudoBDL_RVM_CLEAR_FENCE:
  case RISCV::PseudoBDL_RVM_INQUIRE_PHASE:
    return expandBDLAtomicBundle(MBB, MBBI);
  case RISCV::PseudoBDL_DMA_POLL_STATUS:
  case RISCV::PseudoBDL_DMA_G_WAIT_CHECKED:
  case RISCV::PseudoBDL_EVENT_CPU_POLL_GE:
  case RISCV::PseudoBDL_RVV_INQUIRE_ARRIVE_DYN:
  case RISCV::PseudoBDL_RVM_ARRIVE_DYN:
    return expandBDLSyncPollPseudo(MBB, MBBI, NextMBBI);
  }

  return false;
}

bool RISCVExpandPseudoPreEmitImpl::expandCCOp(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI,
    MachineBasicBlock::iterator &NextMBBI) const {
  // First try expanding to a Conditional Move rather than a branch+mv
  if (expandCCOpToCMov(MBB, MBBI))
    return true;

  MachineFunction *MF = MBB.getParent();
  MachineInstr &MI = *MBBI;
  DebugLoc DL = MI.getDebugLoc();

  MachineBasicBlock *TrueBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());
  MachineBasicBlock *MergeBB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());

  MF->insert(++MBB.getIterator(), TrueBB);
  MF->insert(++TrueBB->getIterator(), MergeBB);

  // We want to copy the "true" value only when the branch is executed.
  // The SDNodeXform is responsible for the inversion.
  unsigned BranchOpCode =
      MI.getOperand(MI.getNumExplicitOperands() - 3).getImm();

  // Insert branch instruction.
  BuildMI(MBB, MBBI, DL, TII->get(BranchOpCode))
      .add(MI.getOperand(MI.getNumExplicitOperands() - 2))
      .add(MI.getOperand(MI.getNumExplicitOperands() - 1))
      .addMBB(MergeBB);

  Register DestReg = MI.getOperand(0).getReg();
  assert(MI.getOperand(1).getReg() == DestReg);

  if (MI.getOpcode() == RISCV::PseudoCCMOVGPR ||
      MI.getOpcode() == RISCV::PseudoCCMOVGPRNoX0) {
    // Add MV.
    BuildMI(TrueBB, DL, TII->get(RISCV::ADDI), DestReg)
        .add(MI.getOperand(2))
        .addImm(0);
  } else {
    unsigned NewOpc;
    // clang-format off
    switch (MI.getOpcode()) {
    default:
      llvm_unreachable("Unexpected opcode!");
    case RISCV::PseudoCCADD:   NewOpc = RISCV::ADD;   break;
    case RISCV::PseudoCCSUB:   NewOpc = RISCV::SUB;   break;
    case RISCV::PseudoCCSLL:   NewOpc = RISCV::SLL;   break;
    case RISCV::PseudoCCSRL:   NewOpc = RISCV::SRL;   break;
    case RISCV::PseudoCCSRA:   NewOpc = RISCV::SRA;   break;
    case RISCV::PseudoCCAND:   NewOpc = RISCV::AND;   break;
    case RISCV::PseudoCCOR:    NewOpc = RISCV::OR;    break;
    case RISCV::PseudoCCXOR:   NewOpc = RISCV::XOR;   break;
    case RISCV::PseudoCCMAX:   NewOpc = RISCV::MAX;   break;
    case RISCV::PseudoCCMIN:   NewOpc = RISCV::MIN;   break;
    case RISCV::PseudoCCMAXU:  NewOpc = RISCV::MAXU;  break;
    case RISCV::PseudoCCMINU:  NewOpc = RISCV::MINU;  break;
    case RISCV::PseudoCCMUL:   NewOpc = RISCV::MUL;   break;
    case RISCV::PseudoCCLUI:   NewOpc = RISCV::LUI;   break;
    case RISCV::PseudoCCQC_E_LB:  NewOpc = RISCV::QC_E_LB;    break;
    case RISCV::PseudoCCQC_E_LH:  NewOpc = RISCV::QC_E_LH;    break;
    case RISCV::PseudoCCQC_E_LW:  NewOpc = RISCV::QC_E_LW;    break;
    case RISCV::PseudoCCQC_E_LHU: NewOpc = RISCV::QC_E_LHU;   break;
    case RISCV::PseudoCCQC_E_LBU: NewOpc = RISCV::QC_E_LBU;   break;
    case RISCV::PseudoCCLB:    NewOpc = RISCV::LB;    break;
    case RISCV::PseudoCCLH:    NewOpc = RISCV::LH;    break;
    case RISCV::PseudoCCLW:    NewOpc = RISCV::LW;    break;
    case RISCV::PseudoCCLHU:   NewOpc = RISCV::LHU;   break;
    case RISCV::PseudoCCLBU:   NewOpc = RISCV::LBU;   break;
    case RISCV::PseudoCCLWU:   NewOpc = RISCV::LWU;   break;
    case RISCV::PseudoCCLD:    NewOpc = RISCV::LD;    break;
    case RISCV::PseudoCCQC_LI:  NewOpc = RISCV::QC_LI;   break;
    case RISCV::PseudoCCQC_E_LI: NewOpc = RISCV::QC_E_LI;   break;
    case RISCV::PseudoCCADDI:  NewOpc = RISCV::ADDI;  break;
    case RISCV::PseudoCCSLLI:  NewOpc = RISCV::SLLI;  break;
    case RISCV::PseudoCCSRLI:  NewOpc = RISCV::SRLI;  break;
    case RISCV::PseudoCCSRAI:  NewOpc = RISCV::SRAI;  break;
    case RISCV::PseudoCCANDI:  NewOpc = RISCV::ANDI;  break;
    case RISCV::PseudoCCORI:   NewOpc = RISCV::ORI;   break;
    case RISCV::PseudoCCXORI:  NewOpc = RISCV::XORI;  break;
    case RISCV::PseudoCCADDW:  NewOpc = RISCV::ADDW;  break;
    case RISCV::PseudoCCSUBW:  NewOpc = RISCV::SUBW;  break;
    case RISCV::PseudoCCSLLW:  NewOpc = RISCV::SLLW;  break;
    case RISCV::PseudoCCSRLW:  NewOpc = RISCV::SRLW;  break;
    case RISCV::PseudoCCSRAW:  NewOpc = RISCV::SRAW;  break;
    case RISCV::PseudoCCADDIW: NewOpc = RISCV::ADDIW; break;
    case RISCV::PseudoCCSLLIW: NewOpc = RISCV::SLLIW; break;
    case RISCV::PseudoCCSRLIW: NewOpc = RISCV::SRLIW; break;
    case RISCV::PseudoCCSRAIW: NewOpc = RISCV::SRAIW; break;
    case RISCV::PseudoCCANDN:  NewOpc = RISCV::ANDN;  break;
    case RISCV::PseudoCCORN:   NewOpc = RISCV::ORN;   break;
    case RISCV::PseudoCCXNOR:  NewOpc = RISCV::XNOR;  break;
    case RISCV::PseudoCCNDS_BFOS: NewOpc = RISCV::NDS_BFOS; break;
    case RISCV::PseudoCCNDS_BFOZ: NewOpc = RISCV::NDS_BFOZ; break;
    }
    // clang-format on

    if (NewOpc == RISCV::NDS_BFOZ || NewOpc == RISCV::NDS_BFOS) {
      BuildMI(TrueBB, DL, TII->get(NewOpc), DestReg)
          .add(MI.getOperand(2))
          .add(MI.getOperand(3))
          .add(MI.getOperand(4));
    } else if (NewOpc == RISCV::LUI || NewOpc == RISCV::QC_LI ||
               NewOpc == RISCV::QC_E_LI) {
      BuildMI(TrueBB, DL, TII->get(NewOpc), DestReg).add(MI.getOperand(2));
    } else {
      BuildMI(TrueBB, DL, TII->get(NewOpc), DestReg)
          .add(MI.getOperand(2))
          .add(MI.getOperand(3));
    }
  }

  TrueBB->addSuccessor(MergeBB);

  MergeBB->splice(MergeBB->end(), &MBB, MI, MBB.end());
  MergeBB->transferSuccessors(&MBB);

  MBB.addSuccessor(TrueBB);
  MBB.addSuccessor(MergeBB);

  NextMBBI = MBB.end();
  MI.eraseFromParent();

  // Make sure live-ins are correctly attached to this new basic block.
  LivePhysRegs LiveRegs;
  computeAndAddLiveIns(LiveRegs, *TrueBB);
  computeAndAddLiveIns(LiveRegs, *MergeBB);

  return true;
}

bool RISCVExpandPseudoPreEmitImpl::expandCCOpToCMov(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI) const {
  MachineInstr &MI = *MBBI;
  DebugLoc DL = MI.getDebugLoc();

  if (MI.getOpcode() != RISCV::PseudoCCMOVGPR &&
      MI.getOpcode() != RISCV::PseudoCCMOVGPRNoX0)
    return false;

  if (!STI->hasVendorXqcicm())
    return false;

  MachineOperand &LHS = MI.getOperand(MI.getNumExplicitOperands() - 2);
  MachineOperand &RHS = MI.getOperand(MI.getNumExplicitOperands() - 1);

  // FIXME: Would be wonderful to support LHS=X0, but not very easy.
  if (LHS.getReg() == RISCV::X0 || MI.getOperand(1).getReg() == RISCV::X0 ||
      MI.getOperand(2).getReg() == RISCV::X0)
    return false;

  // Use branch opcode to select appropriate Xqcicm instruction
  unsigned BCC = MI.getOperand(MI.getNumExplicitOperands() - 3).getImm();
  std::optional<unsigned> CMovRegOpcode;
  bool IsSigned = true;
  unsigned CMovImmOpcode;
  switch (BCC) {
  default:
    return false; // Unhandled branch opcodes
  case RISCV::BNE:
    CMovRegOpcode = RISCV::QC_MVEQ;
    CMovImmOpcode = RISCV::QC_MVEQI;
    break;
  case RISCV::BEQ:
    CMovRegOpcode = RISCV::QC_MVNE;
    CMovImmOpcode = RISCV::QC_MVNEI;
    break;
  case RISCV::BGE:
    CMovRegOpcode = RISCV::QC_MVLT;
    CMovImmOpcode = RISCV::QC_MVLTI;
    break;
  case RISCV::BLT:
    CMovRegOpcode = RISCV::QC_MVGE;
    CMovImmOpcode = RISCV::QC_MVGEI;
    break;
  case RISCV::BGEU:
    CMovRegOpcode = RISCV::QC_MVLTU;
    CMovImmOpcode = RISCV::QC_MVLTUI;
    break;
  case RISCV::BLTU:
    CMovRegOpcode = RISCV::QC_MVGEU;
    CMovImmOpcode = RISCV::QC_MVGEUI;
    break;
  case RISCV::QC_BEQI:
    CMovImmOpcode = RISCV::QC_MVNEI;
    break;
  case RISCV::QC_BNEI:
    CMovImmOpcode = RISCV::QC_MVEQI;
    break;
  case RISCV::QC_BLTI:
    CMovImmOpcode = RISCV::QC_MVGEI;
    break;
  case RISCV::QC_BGEI:
    CMovImmOpcode = RISCV::QC_MVLTI;
    break;
  case RISCV::QC_BLTUI:
    CMovImmOpcode = RISCV::QC_MVGEUI;
    IsSigned = false;
    break;
  case RISCV::QC_BGEUI:
    CMovImmOpcode = RISCV::QC_MVLTUI;
    IsSigned = false;
    break;
  }

  if (RHS.isImm()) {
    if ((!isInt<5>(RHS.getImm()) || !IsSigned) &&
        (!isUInt<5>(RHS.getImm()) || IsSigned))
      return false;

    // $dst = PseudoCCMOVGPR $falsev(=$dst), $truev, $opcode, $lhs, $rhs_imm
    // $dst = PseudoCCMOVGPRNoX0 $falsev(=$dst), $truev, $opcode, $lhs, $rhs_imm
    // =>
    // $dst = QC_MVccI $falsev (=$dst), $lhs, $rhs_imm, $truev
    BuildMI(MBB, MBBI, DL, TII->get(CMovImmOpcode))
        .addDef(MI.getOperand(0).getReg())
        .addReg(MI.getOperand(1).getReg())
        .addReg(LHS.getReg())
        .add(RHS)
        .addReg(MI.getOperand(2).getReg());

    MI.eraseFromParent();
    return true;
  }

  if (RHS.getReg() == RISCV::X0) {
    // $dst = PseudoCCMOVGPR $falsev (=$dst), $truev, $opcode, $lhs, X0
    // $dst = PseudoCCMOVGPRNoX0 $falsev (=$dst), $truev, $opcode, $lhs, X0
    // =>
    // $dst = QC_MVccI $falsev (=$dst), $lhs, 0, $truev
    BuildMI(MBB, MBBI, DL, TII->get(CMovImmOpcode))
        .addDef(MI.getOperand(0).getReg())
        .addReg(MI.getOperand(1).getReg())
        .addReg(LHS.getReg())
        .addImm(0)
        .addReg(MI.getOperand(2).getReg());

    MI.eraseFromParent();
    return true;
  }

  if (!CMovRegOpcode)
    return false;

  // $dst = PseudoCCMOVGPR $falsev (=$dst), $truev, $opcode, $lhs, $rhs
  // $dst = PseudoCCMOVGPRNoX0 $falsev (=$dst), $truev, $opcode, $lhs, $rhs
  // =>
  // $dst = QC_MVcc $falsev (=$dst), $lhs, $rhs, $truev
  BuildMI(MBB, MBBI, DL, TII->get(*CMovRegOpcode))
      .addDef(MI.getOperand(0).getReg())
      .addReg(MI.getOperand(1).getReg())
      .addReg(LHS.getReg())
      .addReg(RHS.getReg())
      .addReg(MI.getOperand(2).getReg());
  MI.eraseFromParent();
  return true;
}

bool RISCVExpandPseudoPreEmitImpl::expandVMSET_VMCLR(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI,
    unsigned Opcode) const {
  DebugLoc DL = MBBI->getDebugLoc();
  Register DstReg = MBBI->getOperand(0).getReg();
  const MCInstrDesc &Desc = TII->get(Opcode);
  BuildMI(MBB, MBBI, DL, Desc, DstReg)
      .addReg(DstReg, RegState::Undef)
      .addReg(DstReg, RegState::Undef);
  MBBI->eraseFromParent(); // The pseudo instruction is gone now.
  return true;
}

bool RISCVExpandPseudoPreEmitImpl::expandMV_FPR16INX(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI) const {
  DebugLoc DL = MBBI->getDebugLoc();
  const TargetRegisterInfo *TRI = STI->getRegisterInfo();
  Register DstReg = TRI->getMatchingSuperReg(
      MBBI->getOperand(0).getReg(), RISCV::sub_16, &RISCV::GPRRegClass);
  Register SrcReg = TRI->getMatchingSuperReg(
      MBBI->getOperand(1).getReg(), RISCV::sub_16, &RISCV::GPRRegClass);

  BuildMI(MBB, MBBI, DL, TII->get(RISCV::ADDI), DstReg)
      .addReg(SrcReg, getKillRegState(MBBI->getOperand(1).isKill()))
      .addImm(0);

  MBBI->eraseFromParent(); // The pseudo instruction is gone now.
  return true;
}

bool RISCVExpandPseudoPreEmitImpl::expandMV_FPR32INX(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI) const {
  DebugLoc DL = MBBI->getDebugLoc();
  const TargetRegisterInfo *TRI = STI->getRegisterInfo();
  Register DstReg = TRI->getMatchingSuperReg(
      MBBI->getOperand(0).getReg(), RISCV::sub_32, &RISCV::GPRRegClass);
  Register SrcReg = TRI->getMatchingSuperReg(
      MBBI->getOperand(1).getReg(), RISCV::sub_32, &RISCV::GPRRegClass);

  BuildMI(MBB, MBBI, DL, TII->get(RISCV::ADDI), DstReg)
      .addReg(SrcReg, getKillRegState(MBBI->getOperand(1).isKill()))
      .addImm(0);

  MBBI->eraseFromParent(); // The pseudo instruction is gone now.
  return true;
}

// This function expands the PseudoRV32ZdinxSD for storing a double-precision
// floating-point value into memory by generating an equivalent instruction
// sequence for RV32.
bool RISCVExpandPseudoPreEmitImpl::expandRV32ZdinxStore(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI) const {
  DebugLoc DL = MBBI->getDebugLoc();
  const RISCVRegisterInfo *TRI = STI->getRegisterInfo();
  auto [Lo, Hi] =
      TRI->getGPRPairSubRegs(MBBI->getOperand(0).getReg().asMCReg());

  auto MIBLo = BuildMI(MBB, MBBI, DL, TII->get(RISCV::SW))
                   .addReg(Lo, getKillRegState(MBBI->getOperand(0).isKill()))
                   .addReg(MBBI->getOperand(1).getReg())
                   .add(MBBI->getOperand(2));

  MachineInstrBuilder MIBHi;
  if (MBBI->getOperand(2).isGlobal() || MBBI->getOperand(2).isCPI()) {
    assert(MBBI->getOperand(2).getOffset() % 8 == 0);
    MBBI->getOperand(2).setOffset(MBBI->getOperand(2).getOffset() + 4);
    MIBHi = BuildMI(MBB, MBBI, DL, TII->get(RISCV::SW))
                .addReg(Hi, getKillRegState(MBBI->getOperand(0).isKill()))
                .add(MBBI->getOperand(1))
                .add(MBBI->getOperand(2));
  } else {
    assert(isInt<12>(MBBI->getOperand(2).getImm() + 4));
    MIBHi = BuildMI(MBB, MBBI, DL, TII->get(RISCV::SW))
                .addReg(Hi, getKillRegState(MBBI->getOperand(0).isKill()))
                .add(MBBI->getOperand(1))
                .addImm(MBBI->getOperand(2).getImm() + 4);
  }

  MachineFunction *MF = MBB.getParent();
  SmallVector<MachineMemOperand *> NewLoMMOs;
  SmallVector<MachineMemOperand *> NewHiMMOs;
  for (const MachineMemOperand *MMO : MBBI->memoperands()) {
    NewLoMMOs.push_back(MF->getMachineMemOperand(MMO, 0, 4));
    NewHiMMOs.push_back(MF->getMachineMemOperand(MMO, 4, 4));
  }
  MIBLo.setMemRefs(NewLoMMOs);
  MIBHi.setMemRefs(NewHiMMOs);

  MBBI->eraseFromParent();
  return true;
}

// This function expands PseudoRV32ZdinxLoad for loading a double-precision
// floating-point value from memory into an equivalent instruction sequence for
// RV32.
bool RISCVExpandPseudoPreEmitImpl::expandRV32ZdinxLoad(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI) const {
  DebugLoc DL = MBBI->getDebugLoc();
  const RISCVRegisterInfo *TRI = STI->getRegisterInfo();
  auto [Lo, Hi] =
      TRI->getGPRPairSubRegs(MBBI->getOperand(0).getReg().asMCReg());

  MachineInstrBuilder MIBLo, MIBHi;

  // If the register of operand 1 is equal to the Lo register, then swap the
  // order of loading the Lo and Hi statements.
  bool IsOp1EqualToLo = Lo == MBBI->getOperand(1).getReg();
  // Order: Lo, Hi
  if (!IsOp1EqualToLo) {
    MIBLo = BuildMI(MBB, MBBI, DL, TII->get(RISCV::LW), Lo)
                .addReg(MBBI->getOperand(1).getReg())
                .add(MBBI->getOperand(2));
  }

  if (MBBI->getOperand(2).isGlobal() || MBBI->getOperand(2).isCPI()) {
    auto Offset = MBBI->getOperand(2).getOffset();
    assert(Offset % 8 == 0);
    MBBI->getOperand(2).setOffset(Offset + 4);
    MIBHi = BuildMI(MBB, MBBI, DL, TII->get(RISCV::LW), Hi)
                .addReg(MBBI->getOperand(1).getReg())
                .add(MBBI->getOperand(2));
    MBBI->getOperand(2).setOffset(Offset);
  } else {
    assert(isInt<12>(MBBI->getOperand(2).getImm() + 4));
    MIBHi = BuildMI(MBB, MBBI, DL, TII->get(RISCV::LW), Hi)
                .addReg(MBBI->getOperand(1).getReg())
                .addImm(MBBI->getOperand(2).getImm() + 4);
  }

  // Order: Hi, Lo
  if (IsOp1EqualToLo) {
    MIBLo = BuildMI(MBB, MBBI, DL, TII->get(RISCV::LW), Lo)
                .addReg(MBBI->getOperand(1).getReg())
                .add(MBBI->getOperand(2));
  }

  MachineFunction *MF = MBB.getParent();
  SmallVector<MachineMemOperand *> NewLoMMOs;
  SmallVector<MachineMemOperand *> NewHiMMOs;
  for (const MachineMemOperand *MMO : MBBI->memoperands()) {
    NewLoMMOs.push_back(MF->getMachineMemOperand(MMO, 0, 4));
    NewHiMMOs.push_back(MF->getMachineMemOperand(MMO, 4, 4));
  }
  MIBLo.setMemRefs(NewLoMMOs);
  MIBHi.setMemRefs(NewHiMMOs);

  MBBI->eraseFromParent();
  return true;
}

bool RISCVExpandPseudoPreEmitImpl::expandPseudoReadVLENBViaVSETVLIX0(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI) const {
  DebugLoc DL = MBBI->getDebugLoc();
  Register Dst = MBBI->getOperand(0).getReg();
  unsigned Mul = MBBI->getOperand(1).getImm();
  RISCVVType::VLMUL VLMUL = RISCVVType::encodeLMUL(Mul, /*Fractional=*/false);
  unsigned VTypeImm = RISCVVType::encodeVTYPE(
      VLMUL, /*SEW=*/8, /*TailAgnostic=*/true, /*MaskAgnostic=*/true);

  BuildMI(MBB, MBBI, DL, TII->get(RISCV::PseudoVSETVLIX0), Dst)
      .addReg(RISCV::X0, RegState::Kill)
      .addImm(VTypeImm);

  MBBI->eraseFromParent();
  return true;
}

bool RISCVExpandPseudoPreEmitImpl::expandPseudoClearFPR64(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI) const {
  const DebugLoc &DL = MBBI->getDebugLoc();
  Register Dst = MBBI->getOperand(0).getReg();

  if (STI->is64Bit()) {
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::FMV_D_X), Dst).addReg(RISCV::X0);
  } else {
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::FCVT_D_W), Dst)
        .addReg(RISCV::X0)
        .addImm(RISCVFPRndMode::RNE);
  }

  MBBI->eraseFromParent();
  return true;
}

bool RISCVExpandPseudoPreEmitImpl::expandBDLAtomicBundle(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI) const {
  const DebugLoc &DL = MBBI->getDebugLoc();
  switch (MBBI->getOpcode()) {
  case RISCV::PseudoBDL_DMA_LAUNCH_RAW:
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMALAUNCH))
        .addReg(MBBI->getOperand(0).getReg());
    break;
  case RISCV::PseudoBDL_DMA_LAUNCH_CLR:
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMAC_CSRC))
        .addImm(0x12)
        .addReg(MBBI->getOperand(0).getReg());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMALAUNCH))
        .addReg(MBBI->getOperand(1).getReg());
    break;
  case RISCV::PseudoBDL_DMA_LAUNCH_ARRIVE:
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMA_EVENT_ARRIVE))
        .addImm(MBBI->getOperand(0).getImm());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMALAUNCH))
        .addReg(MBBI->getOperand(1).getReg());
    break;
  case RISCV::PseudoBDL_DMA_LAUNCH_CLR_ARRIVE:
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMAC_CSRC))
        .addImm(0x12)
        .addReg(MBBI->getOperand(1).getReg());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMA_EVENT_ARRIVE))
        .addImm(MBBI->getOperand(0).getImm());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMALAUNCH))
        .addReg(MBBI->getOperand(2).getReg());
    break;
  case RISCV::PseudoBDL_DMA_LAUNCH_WAIT:
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMA_EVENT_WAIT))
        .addImm(MBBI->getOperand(0).getImm())
        .addReg(MBBI->getOperand(1).getReg());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMALAUNCH))
        .addReg(MBBI->getOperand(2).getReg());
    break;
  case RISCV::PseudoBDL_DMA_LAUNCH_CLR_WAIT:
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMAC_CSRC))
        .addImm(0x12)
        .addReg(MBBI->getOperand(2).getReg());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMA_EVENT_WAIT))
        .addImm(MBBI->getOperand(0).getImm())
        .addReg(MBBI->getOperand(1).getReg());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMALAUNCH))
        .addReg(MBBI->getOperand(3).getReg());
    break;
  case RISCV::PseudoBDL_DMA_LAUNCH_WAIT_CLEAR:
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMA_EVENT_WAIT))
        .addImm(MBBI->getOperand(0).getImm())
        .addReg(MBBI->getOperand(1).getReg());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMA_EVENT_CLEAR))
        .addImm(MBBI->getOperand(0).getImm());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMALAUNCH))
        .addReg(MBBI->getOperand(2).getReg());
    break;
  case RISCV::PseudoBDL_DMA_LAUNCH_CLR_WAIT_CLEAR:
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMAC_CSRC))
        .addImm(0x12)
        .addReg(MBBI->getOperand(2).getReg());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMA_EVENT_WAIT))
        .addImm(MBBI->getOperand(0).getImm())
        .addReg(MBBI->getOperand(1).getReg());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMA_EVENT_CLEAR))
        .addImm(MBBI->getOperand(0).getImm());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMALAUNCH))
        .addReg(MBBI->getOperand(3).getReg());
    break;
  case RISCV::PseudoBDL_RVV_INQUIRE_ARRIVE:
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_V_INQUIRE), RISCV::X0)
        .addImm(MBBI->getOperand(0).getImm());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_V_ARRIVE))
        .addImm(MBBI->getOperand(0).getImm());
    break;
  case RISCV::PseudoBDL_RVM_CLEAR_FENCE:
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_M_CLEAR))
        .addImm(MBBI->getOperand(0).getImm());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::FENCE))
        .addImm(RISCVFenceField::I | RISCVFenceField::O |
                RISCVFenceField::R | RISCVFenceField::W)
        .addImm(RISCVFenceField::I | RISCVFenceField::O |
                RISCVFenceField::R | RISCVFenceField::W);
    break;
  case RISCV::PseudoBDL_RVM_INQUIRE_PHASE:
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_M_INQUIRE))
        .addImm(MBBI->getOperand(1).getImm());
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::FENCE))
        .addImm(RISCVFenceField::R | RISCVFenceField::W)
        .addImm(RISCVFenceField::R | RISCVFenceField::W);
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::CSRRS), MBBI->getOperand(0).getReg())
        .addImm(0x811)
        .addReg(RISCV::X0);
    break;
  default:
    llvm_unreachable("Unexpected BDL atomic bundle pseudo");
  }

  MBBI->eraseFromParent();
  return true;
}

bool RISCVExpandPseudoPreEmitImpl::expandBDLSyncPollPseudo(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MBBI,
    MachineBasicBlock::iterator &NextMBBI) const {
  MachineFunction *MF = MBB.getParent();
  MachineInstr &MI = *MBBI;
  const DebugLoc &DL = MI.getDebugLoc();
  const unsigned Opc = MI.getOpcode();

  SmallVector<MachineBasicBlock *, 8> NewBBs;
  auto makeBB = [&]() -> MachineBasicBlock * {
    auto *BB = MF->CreateMachineBasicBlock(MBB.getBasicBlock());
    NewBBs.push_back(BB);
    return BB;
  };
  auto insertNewBBsAndSpliceCont = [&](MachineBasicBlock *ContBB) {
    MachineFunction::iterator InsertPt = std::next(MBB.getIterator());
    for (MachineBasicBlock *BB : NewBBs)
      MF->insert(InsertPt, BB);
    ContBB->splice(ContBB->end(), &MBB, std::next(MBBI), MBB.end());
    ContBB->transferSuccessors(&MBB);
  };
  auto finalizeExpansion = [&]() {
    NextMBBI = MBB.end();
    MI.eraseFromParent();
    LivePhysRegs LiveRegs;
    for (int Pass = 0; Pass < 2; ++Pass) {
      for (MachineBasicBlock *BB : llvm::reverse(NewBBs)) {
        BB->clearLiveIns();
        computeAndAddLiveIns(LiveRegs, *BB);
      }
    }
  };

  if (Opc == RISCV::PseudoBDL_DMA_POLL_STATUS) {
    const Register Rd = MI.getOperand(0).getReg();
    const Register Tmp1 = MI.getOperand(1).getReg();
    const Register Tmp2 = MI.getOperand(2).getReg();
    const bool HasGuard = MI.getOperand(3).getImm() != 0;
    const Register Guard = MI.getOperand(4).getReg();
    const uint64_t ChMask = MI.getOperand(5).getImm();
    const Register MaxIters = MI.getOperand(6).getReg();
    const bool TrapOnErr = MI.getOperand(7).getImm() != 0;

    MachineBasicBlock *PollHeadBB = makeBB();
    MachineBasicBlock *CheckErrBB = HasGuard ? makeBB() : nullptr;
    MachineBasicBlock *CheckBusyBB = makeBB();
    MachineBasicBlock *CheckDone0BB = makeBB();
    MachineBasicBlock *CheckDone1BB = (ChMask == 3u) ? makeBB() : nullptr;
    MachineBasicBlock *RetryBB = makeBB();
    MachineBasicBlock *TrapBB = TrapOnErr ? makeBB() : nullptr;
    MachineBasicBlock *GuardZeroBB = HasGuard ? makeBB() : nullptr;
    MachineBasicBlock *ContBB = makeBB();
    MachineBasicBlock *ErrTarget = TrapOnErr ? TrapBB : ContBB;

    insertNewBBsAndSpliceCont(ContBB);

    // Initialize bounded countdown and fall unconditionally into PollHeadBB so
    // `bdl.dmac.csrr Rd, 0x12` (pure RO CSR read) strictly dominates ContBB even
    // when HasGuard == true (required by Step-8 1:N bundle CFG dominance).
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::ADDI), Tmp2)
        .addReg(MaxIters)
        .addImm(0);
    MBB.addSuccessor(PollHeadBB);

    // PollHeadBB: read DMA_STATUS; if HasGuard && Guard == 0, exit immediately
    // via GuardZeroBB (returning 0) without error/BUSY/DONE checks or spinning.
    BuildMI(PollHeadBB, DL, TII->get(RISCV::BDL_DMAC_CSRR), Rd).addImm(0x12);
    MachineBasicBlock *ErrBlk = PollHeadBB;
    if (HasGuard) {
      BuildMI(PollHeadBB, DL, TII->get(RISCV::BEQ))
          .addReg(Guard)
          .addReg(RISCV::X0)
          .addMBB(GuardZeroBB);
      PollHeadBB->addSuccessor(GuardZeroBB);
      PollHeadBB->addSuccessor(CheckErrBB);
      ErrBlk = CheckErrBB;
    }

    // Check mandatory error mask 0x40084008.
    BuildMI(ErrBlk, DL, TII->get(RISCV::LUI), Tmp1).addImm(0x40084);
    BuildMI(ErrBlk, DL, TII->get(RISCV::ADDI), Tmp1)
        .addReg(Tmp1)
        .addImm(0x8);
    BuildMI(ErrBlk, DL, TII->get(RISCV::AND), Tmp1).addReg(Rd).addReg(Tmp1);
    BuildMI(ErrBlk, DL, TII->get(RISCV::BNE))
        .addReg(Tmp1)
        .addReg(RISCV::X0)
        .addMBB(ErrTarget);
    ErrBlk->addSuccessor(ErrTarget);
    ErrBlk->addSuccessor(CheckBusyBB);

    // CheckBusyBB: verify channel BUSY == 0.
    if (ChMask == 1u) {
      BuildMI(CheckBusyBB, DL, TII->get(RISCV::ANDI), Tmp1)
          .addReg(Rd)
          .addImm(0x2);
    } else if (ChMask == 2u) {
      BuildMI(CheckBusyBB, DL, TII->get(RISCV::LUI), Tmp1).addImm(0x20);
      BuildMI(CheckBusyBB, DL, TII->get(RISCV::AND), Tmp1)
          .addReg(Rd)
          .addReg(Tmp1);
    } else {
      BuildMI(CheckBusyBB, DL, TII->get(RISCV::LUI), Tmp1).addImm(0x20);
      BuildMI(CheckBusyBB, DL, TII->get(RISCV::ADDI), Tmp1)
          .addReg(Tmp1)
          .addImm(0x2);
      BuildMI(CheckBusyBB, DL, TII->get(RISCV::AND), Tmp1)
          .addReg(Rd)
          .addReg(Tmp1);
    }
    BuildMI(CheckBusyBB, DL, TII->get(RISCV::BNE))
        .addReg(Tmp1)
        .addReg(RISCV::X0)
        .addMBB(RetryBB);
    CheckBusyBB->addSuccessor(RetryBB);
    CheckBusyBB->addSuccessor(CheckDone0BB);

    // CheckDone0BB (+ CheckDone1BB when ChMask == 3): verify DONE == 1.
    if (ChMask == 1u) {
      BuildMI(CheckDone0BB, DL, TII->get(RISCV::ANDI), Tmp1)
          .addReg(Rd)
          .addImm(0x4);
      BuildMI(CheckDone0BB, DL, TII->get(RISCV::BNE))
          .addReg(Tmp1)
          .addReg(RISCV::X0)
          .addMBB(ContBB);
      CheckDone0BB->addSuccessor(ContBB);
      CheckDone0BB->addSuccessor(RetryBB);
    } else if (ChMask == 2u) {
      BuildMI(CheckDone0BB, DL, TII->get(RISCV::LUI), Tmp1).addImm(0x40);
      BuildMI(CheckDone0BB, DL, TII->get(RISCV::AND), Tmp1)
          .addReg(Rd)
          .addReg(Tmp1);
      BuildMI(CheckDone0BB, DL, TII->get(RISCV::BNE))
          .addReg(Tmp1)
          .addReg(RISCV::X0)
          .addMBB(ContBB);
      CheckDone0BB->addSuccessor(ContBB);
      CheckDone0BB->addSuccessor(RetryBB);
    } else {
      BuildMI(CheckDone0BB, DL, TII->get(RISCV::ANDI), Tmp1)
          .addReg(Rd)
          .addImm(0x4);
      BuildMI(CheckDone0BB, DL, TII->get(RISCV::BEQ))
          .addReg(Tmp1)
          .addReg(RISCV::X0)
          .addMBB(RetryBB);
      CheckDone0BB->addSuccessor(RetryBB);
      CheckDone0BB->addSuccessor(CheckDone1BB);

      BuildMI(CheckDone1BB, DL, TII->get(RISCV::LUI), Tmp1).addImm(0x40);
      BuildMI(CheckDone1BB, DL, TII->get(RISCV::AND), Tmp1)
          .addReg(Rd)
          .addReg(Tmp1);
      BuildMI(CheckDone1BB, DL, TII->get(RISCV::BNE))
          .addReg(Tmp1)
          .addReg(RISCV::X0)
          .addMBB(ContBB);
      CheckDone1BB->addSuccessor(ContBB);
      CheckDone1BB->addSuccessor(RetryBB);
    }

    // RetryBB: bounded countdown.
    BuildMI(RetryBB, DL, TII->get(RISCV::ADDI), Tmp2).addReg(Tmp2).addImm(-1);
    BuildMI(RetryBB, DL, TII->get(RISCV::BNE))
        .addReg(Tmp2)
        .addReg(RISCV::X0)
        .addMBB(PollHeadBB);
    if (!TrapOnErr && HasGuard) {
      // Jump over GuardZeroBB so a timeout returns the real status instead of 0.
      BuildMI(RetryBB, DL, TII->get(RISCV::PseudoBR)).addMBB(ContBB);
    }
    RetryBB->addSuccessor(PollHeadBB);
    RetryBB->addSuccessor(ErrTarget);

    if (TrapOnErr) {
      BuildMI(TrapBB, DL, TII->get(RISCV::EBREAK));
      if (HasGuard) {
        // Jump over GuardZeroBB cleanly into ContBB so DecodedFunctionCFG sees
        // TrapBB strictly reaching ContBB without executing GuardZeroBB.
        BuildMI(TrapBB, DL, TII->get(RISCV::PseudoBR)).addMBB(ContBB);
      }
      TrapBB->addSuccessor(ContBB);
    }

    if (HasGuard) {
      BuildMI(GuardZeroBB, DL, TII->get(RISCV::ADDI), Rd)
          .addReg(RISCV::X0)
          .addImm(0);
      GuardZeroBB->addSuccessor(ContBB);
    }

    finalizeExpansion();
    return true;
  }

  if (Opc == RISCV::PseudoBDL_DMA_G_WAIT_CHECKED) {
    const Register Rd = MI.getOperand(0).getReg();
    const Register Tmp1 = MI.getOperand(1).getReg();
    const int64_t Gid = MI.getOperand(2).getImm();

    MachineBasicBlock *TrapBB = makeBB();
    MachineBasicBlock *ContBB = makeBB();
    insertNewBBsAndSpliceCont(ContBB);

    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BDL_DMA_G_WAIT), Rd).addImm(Gid);
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::SRLI), Tmp1).addReg(Rd).addImm(16);
    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BEQ))
        .addReg(Tmp1)
        .addReg(RISCV::X0)
        .addMBB(ContBB);
    MBB.addSuccessor(ContBB);
    MBB.addSuccessor(TrapBB);

    BuildMI(TrapBB, DL, TII->get(RISCV::EBREAK));
    TrapBB->addSuccessor(ContBB);

    finalizeExpansion();
    return true;
  }

  if (Opc == RISCV::PseudoBDL_EVENT_CPU_POLL_GE) {
    const Register Tmp1 = MI.getOperand(0).getReg();
    const int64_t Eid = MI.getOperand(1).getImm();
    const Register ExpCnt = MI.getOperand(2).getReg();

    MachineBasicBlock *PollBB = makeBB();
    MachineBasicBlock *ContBB = makeBB();
    insertNewBBsAndSpliceCont(ContBB);

    MBB.addSuccessor(PollBB);

    BuildMI(PollBB, DL, TII->get(RISCV::BDL_EVENT_COUNT_R), Tmp1).addImm(Eid);
    BuildMI(PollBB, DL, TII->get(RISCV::BLTU))
        .addReg(Tmp1)
        .addReg(ExpCnt)
        .addMBB(PollBB);
    PollBB->addSuccessor(PollBB);
    PollBB->addSuccessor(ContBB);

    finalizeExpansion();
    return true;
  }

  if (Opc == RISCV::PseudoBDL_RVV_INQUIRE_ARRIVE_DYN ||
      Opc == RISCV::PseudoBDL_RVM_ARRIVE_DYN) {
    const Register Tmp1 = MI.getOperand(0).getReg();
    const int64_t Eid = MI.getOperand(1).getImm();
    const Register Cnt = MI.getOperand(2).getReg();

    MachineBasicBlock *InitBB = makeBB();
    MachineBasicBlock *LoopBB = makeBB();
    MachineBasicBlock *ContBB = makeBB();
    insertNewBBsAndSpliceCont(ContBB);

    BuildMI(MBB, MBBI, DL, TII->get(RISCV::BEQ))
        .addReg(Cnt)
        .addReg(RISCV::X0)
        .addMBB(ContBB);
    MBB.addSuccessor(ContBB);
    MBB.addSuccessor(InitBB);

    BuildMI(InitBB, DL, TII->get(RISCV::ADDI), Tmp1).addReg(Cnt).addImm(0);
    InitBB->addSuccessor(LoopBB);

    if (Opc == RISCV::PseudoBDL_RVV_INQUIRE_ARRIVE_DYN) {
      BuildMI(LoopBB, DL, TII->get(RISCV::BDL_V_INQUIRE), RISCV::X0)
          .addImm(Eid);
      BuildMI(LoopBB, DL, TII->get(RISCV::BDL_V_ARRIVE)).addImm(Eid);
    } else {
      BuildMI(LoopBB, DL, TII->get(RISCV::BDL_M_ARRIVE)).addImm(Eid);
    }
    BuildMI(LoopBB, DL, TII->get(RISCV::ADDI), Tmp1).addReg(Tmp1).addImm(-1);
    BuildMI(LoopBB, DL, TII->get(RISCV::BNE))
        .addReg(Tmp1)
        .addReg(RISCV::X0)
        .addMBB(LoopBB);
    LoopBB->addSuccessor(LoopBB);
    LoopBB->addSuccessor(ContBB);

    finalizeExpansion();
    return true;
  }

  llvm_unreachable("Unexpected BDL sync-poll pseudo");
}

char RISCVExpandPseudoPreEmitLegacy::ID = 0;

INITIALIZE_PASS(RISCVExpandPseudoPreEmitLegacy, "riscv-expand-pseudo-pre-emit",
                RISCV_EXPAND_PSEUDO_PRE_EMIT_NAME, false, false)

FunctionPass *llvm::createRISCVExpandPseudoPreEmitLegacyPass() {
  return new RISCVExpandPseudoPreEmitLegacy();
}

PreservedAnalyses
RISCVExpandPseudoPreEmitPass::run(MachineFunction &MF,
                                  MachineFunctionAnalysisManager &MFAM) {
  bool Changed = RISCVExpandPseudoPreEmitImpl().run(MF);
  if (!Changed)
    return PreservedAnalyses::all();
  return getMachineFunctionPassPreservedAnalyses();
}
