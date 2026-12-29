//===-- RISCVInsertWriteVFPCFG.cpp - Insert BDL vsetfpcfg Writes ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Inserts minimal, loop-hoisted, critical-edge-aware writes to the BDLv1-mini
// CSR 0x801 (`vfpcfg`, encoded via `bdl.vsetfpcfg uimm4`) using a 4-bit
// bitwise lattice:
//   bit 0: fpRelu      (0 = standard FP, 1 = fused ReLU)
//   bit 1: sew16Bf16   (0 = FP16, 1 = BF16)
//   bit 2: fpFlush
//   bit 3: sat
//
// Every controlled instruction receives an implicit `Uses = [VFPCFG]` operand,
// and `BDL_VSETFPCFG` carries `Defs = [VFPCFG]` so post-RA scheduling cannot
// reorder controlled vector FP operations across a mode change.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/RISCVBaseInfo.h"
#include "RISCV.h"
#include "RISCVInstrInfo.h"
#include "RISCVSubtarget.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/Support/Debug.h"
#include <queue>

using namespace llvm;

#define DEBUG_TYPE "riscv-insert-write-vfpcfg"
#define RISCV_INSERT_WRITE_VFPCFG_NAME "RISC-V Insert Write BDL VFPCFG Pass"

namespace {

struct VFPCFGReq {
  uint8_t Mask = 0;
  uint8_t Val = 0;

  bool isNone() const { return Mask == 0; }
  bool isCompatibleWith(const VFPCFGReq &Other) const {
    uint8_t Overlap = Mask & Other.Mask;
    return ((Val ^ Other.Val) & Overlap) == 0;
  }
  void merge(const VFPCFGReq &Other) {
    assert(isCompatibleWith(Other));
    Mask |= Other.Mask;
    Val = (Val | (Other.Val & Other.Mask)) & Mask;
  }
};

struct VFPCFGState {
  bool Valid = false;
  uint8_t KnownMask = 0;
  uint8_t KnownVal = 0;

  static VFPCFGState getUnknown() {
    VFPCFGState S;
    S.Valid = true;
    S.KnownMask = 0;
    S.KnownVal = 0;
    return S;
  }

  static VFPCFGState getExact(uint8_t Imm4) {
    VFPCFGState S;
    S.Valid = true;
    S.KnownMask = 0xF;
    S.KnownVal = Imm4 & 0xF;
    return S;
  }

  bool satisfies(VFPCFGReq R) const {
    if (R.isNone())
      return true;
    return Valid && ((KnownMask & R.Mask) == R.Mask) &&
           (((KnownVal ^ R.Val) & R.Mask) == 0);
  }

  uint8_t chooseEmitImm(VFPCFGReq R) const {
    uint8_t Preserved = Valid ? (KnownVal & KnownMask & ~R.Mask) : 0;
    return static_cast<uint8_t>((Preserved | (R.Val & R.Mask)) & 0xF);
  }

  VFPCFGState join(const VFPCFGState &Other) const {
    if (!Other.Valid)
      return *this;
    if (!Valid)
      return Other;
    VFPCFGState Out;
    Out.Valid = true;
    Out.KnownMask =
        static_cast<uint8_t>(KnownMask & Other.KnownMask &
                             (~(KnownVal ^ Other.KnownVal) & 0xF));
    Out.KnownVal = static_cast<uint8_t>(KnownVal & Out.KnownMask);
    return Out;
  }

  bool operator==(const VFPCFGState &Other) const {
    return Valid == Other.Valid && KnownMask == Other.KnownMask &&
           KnownVal == Other.KnownVal;
  }
  bool operator!=(const VFPCFGState &Other) const { return !(*this == Other); }
};

static bool isExplicitCsr801Write(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case RISCV::CSRRW:
  case RISCV::CSRRWI:
    return MI.getNumOperands() >= 2 && MI.getOperand(1).isImm() &&
           MI.getOperand(1).getImm() == 0x801;
  case RISCV::CSRRS:
  case RISCV::CSRRC:
    return MI.getNumOperands() >= 3 && MI.getOperand(1).isImm() &&
           MI.getOperand(1).getImm() == 0x801 &&
           (!MI.getOperand(2).isReg() || MI.getOperand(2).getReg() != RISCV::X0);
  case RISCV::CSRRSI:
  case RISCV::CSRRCI:
    return MI.getNumOperands() >= 3 && MI.getOperand(1).isImm() &&
           MI.getOperand(1).getImm() == 0x801 &&
           (!MI.getOperand(2).isImm() || MI.getOperand(2).getImm() != 0);
  default:
    return false;
  }
}

static bool clobbersVFPCFG(const MachineInstr &MI) {
  return MI.isCall() || MI.isInlineAsm() || isExplicitCsr801Write(MI);
}

static VFPCFGReq getVFPCFGRequirement(const MachineInstr &MI) {
  const MCInstrDesc &Desc = MI.getDesc();
  const uint64_t TSFlags = Desc.TSFlags;
  const RISCVII::AltFmtType AltFmt = RISCVII::getAltFmtType(TSFlags);

  if (AltFmt == RISCVII::AltFmtType::AltFmt) {
    // BF16 SEW=16 vector FP op: sew16Bf16=1 (bit1), fpRelu=0 (bit0).
    return {0b0011, 0b0010};
  }
  if (AltFmt == RISCVII::AltFmtType::NotAltFmt) {
    unsigned Log2SEW = 0;
    if (RISCVII::hasSEWOp(TSFlags))
      Log2SEW = MI.getOperand(RISCVII::getSEWOpNum(Desc)).getImm();
    if (Log2SEW == 4) {
      // FP16 SEW=16 vector FP op: sew16Bf16=0 (bit1), fpRelu=0 (bit0).
      return {0b0011, 0b0000};
    }
    // FP32 vector FP & vsfu ops: require fpRelu=0 (bit0), bit1 don't-care.
    return {0b0001, 0b0000};
  }
  return {0, 0};
}

class RISCVInsertWriteVFPCFGImpl {
  const TargetInstrInfo *TII = nullptr;

  struct BlockFlow {
    VFPCFGState In;
    VFPCFGState Out;
    bool InQueue = false;
  };

  void computeForwardFlow(MachineFunction &MF,
                          std::vector<BlockFlow> &Flow) const {
    Flow.assign(MF.getNumBlockIDs(), BlockFlow{});
    std::queue<const MachineBasicBlock *> WorkList;
    for (const MachineBasicBlock &MBB : MF) {
      WorkList.push(&MBB);
      Flow[MBB.getNumber()].InQueue = true;
    }

    while (!WorkList.empty()) {
      const MachineBasicBlock *MBB = WorkList.front();
      WorkList.pop();
      BlockFlow &BF = Flow[MBB->getNumber()];
      BF.InQueue = false;

      VFPCFGState InState;
      if (MBB->isEntryBlock() || MBB->pred_empty()) {
        InState = VFPCFGState::getUnknown();
      } else {
        for (const MachineBasicBlock *P : MBB->predecessors())
          InState = InState.join(Flow[P->getNumber()].Out);
      }
      if (!InState.Valid)
        continue;

      BF.In = InState;
      VFPCFGState Cur = InState;
      for (const MachineInstr &MI : *MBB) {
        if (MI.getOpcode() == RISCV::BDL_VSETFPCFG) {
          Cur = VFPCFGState::getExact(
              static_cast<uint8_t>(MI.getOperand(0).getImm()));
          continue;
        }
        if (clobbersVFPCFG(MI)) {
          Cur = VFPCFGState::getUnknown();
          continue;
        }
        VFPCFGReq Req = getVFPCFGRequirement(MI);
        if (!Req.isNone() && !Cur.satisfies(Req))
          Cur = VFPCFGState::getExact(Cur.chooseEmitImm(Req));
      }

      if (Cur != BF.Out) {
        BF.Out = Cur;
        for (const MachineBasicBlock *S : MBB->successors()) {
          if (!Flow[S->getNumber()].InQueue) {
            Flow[S->getNumber()].InQueue = true;
            WorkList.push(S);
          }
        }
      }
    }
  }

  bool hoistLoopVFPCFG(MachineFunction &MF, const MachineLoopInfo *MLI,
                       const std::vector<BlockFlow> &Flow) const {
    if (!MLI)
      return false;

    bool Changed = false;
    SmallVector<MachineLoop *, 8> Loops;
    for (MachineLoop *Top : *MLI) {
      SmallVector<MachineLoop *, 4> Stack{Top};
      while (!Stack.empty()) {
        MachineLoop *L = Stack.pop_back_val();
        Loops.push_back(L);
        for (MachineLoop *Sub : L->getSubLoops())
          Stack.push_back(Sub);
      }
    }

    // Visit outermost loops first so invariant mode writes hoist as high as
    // possible.
    for (MachineLoop *L : Loops) {
      MachineBasicBlock *PH = L->getLoopPreheader();
      MachineBasicBlock *Header = L->getHeader();
      if (!PH || !Header)
        continue;

      bool HasClobberOrExplicit = false;
      bool Compatible = true;
      VFPCFGReq CombinedReq;
      for (const MachineBasicBlock *MBB : L->blocks()) {
        for (const MachineInstr &MI : *MBB) {
          if (MI.getOpcode() == RISCV::BDL_VSETFPCFG || clobbersVFPCFG(MI)) {
            HasClobberOrExplicit = true;
            break;
          }
          VFPCFGReq Req = getVFPCFGRequirement(MI);
          if (Req.isNone())
            continue;
          if (!CombinedReq.isCompatibleWith(Req)) {
            Compatible = false;
            break;
          }
          CombinedReq.merge(Req);
        }
        if (HasClobberOrExplicit || !Compatible)
          break;
      }

      if (HasClobberOrExplicit || !Compatible || CombinedReq.isNone())
        continue;

      const VFPCFGState &PHOut = Flow[PH->getNumber()].Out;
      if (PHOut.satisfies(CombinedReq))
        continue;

      uint8_t Imm4 = PHOut.chooseEmitImm(CombinedReq);
      BuildMI(*PH, PH->getFirstTerminator(), DebugLoc(),
              TII->get(RISCV::BDL_VSETFPCFG))
          .addImm(Imm4);
      Changed = true;
    }
    return Changed;
  }

  // Returns the first VFPCFG requirement encountered in MBB before any clobber
  // or explicit vsetfpcfg.
  static VFPCFGReq getBlockEntryRequirement(const MachineBasicBlock &MBB) {
    for (const MachineInstr &MI : MBB) {
      if (MI.getOpcode() == RISCV::BDL_VSETFPCFG || clobbersVFPCFG(MI))
        return {0, 0};
      VFPCFGReq Req = getVFPCFGRequirement(MI);
      if (!Req.isNone())
        return Req;
    }
    return {0, 0};
  }

  bool splitCriticalEdgesForVFPCFG(MachineFunction &MF,
                                   const std::vector<BlockFlow> &Flow,
                                   Pass *LegacyP,
                                   MachineFunctionAnalysisManager *MFAM) const {
    SmallVector<std::pair<MachineBasicBlock *, MachineBasicBlock *>, 4>
        EdgesToFix;
    SmallVector<uint8_t, 4> EdgeImms;

    for (MachineBasicBlock &MBB : MF) {
      if (MBB.pred_size() < 2)
        continue;
      VFPCFGReq EntryReq = getBlockEntryRequirement(MBB);
      if (EntryReq.isNone())
        continue;
      if (Flow[MBB.getNumber()].In.satisfies(EntryReq))
        continue;

      bool AnySatisfied = false;
      bool AnyUnsatisfied = false;
      for (MachineBasicBlock *P : MBB.predecessors()) {
        if (Flow[P->getNumber()].Out.satisfies(EntryReq))
          AnySatisfied = true;
        else
          AnyUnsatisfied = true;
      }
      if (!AnySatisfied || !AnyUnsatisfied)
        continue;

      for (MachineBasicBlock *P : MBB.predecessors()) {
        const VFPCFGState &POut = Flow[P->getNumber()].Out;
        if (POut.satisfies(EntryReq))
          continue;
        if (P->succ_size() == 1 || P->canSplitCriticalEdge(&MBB)) {
          EdgesToFix.push_back({P, &MBB});
          EdgeImms.push_back(POut.chooseEmitImm(EntryReq));
        }
      }
    }

    bool Changed = false;
    for (size_t I = 0; I < EdgesToFix.size(); ++I) {
      MachineBasicBlock *Pred = EdgesToFix[I].first;
      MachineBasicBlock *Succ = EdgesToFix[I].second;
      uint8_t Imm4 = EdgeImms[I];
      if (Pred->succ_size() == 1) {
        BuildMI(*Pred, Pred->getFirstTerminator(), DebugLoc(),
                TII->get(RISCV::BDL_VSETFPCFG))
            .addImm(Imm4);
        Changed = true;
      } else {
        MachineBasicBlock *SplitBB =
            LegacyP ? Pred->SplitCriticalEdge(Succ, *LegacyP)
                    : (MFAM ? Pred->SplitCriticalEdge(Succ, *MFAM) : nullptr);
        if (SplitBB) {
          BuildMI(*SplitBB, SplitBB->getFirstTerminator(), DebugLoc(),
                  TII->get(RISCV::BDL_VSETFPCFG))
              .addImm(Imm4);
          Changed = true;
        }
      }
    }
    return Changed;
  }

public:
  bool runOnMachineFunction(MachineFunction &MF, const MachineLoopInfo *MLI,
                            Pass *LegacyP,
                            MachineFunctionAnalysisManager *MFAM) {
    const RISCVSubtarget &ST = MF.getSubtarget<RISCVSubtarget>();
    if (!ST.hasVendorXBDLRVV())
      return false;

    TII = ST.getInstrInfo();

    bool HasControlledInstr = false;
    for (const MachineBasicBlock &MBB : MF) {
      for (const MachineInstr &MI : MBB) {
        if (!getVFPCFGRequirement(MI).isNone()) {
          HasControlledInstr = true;
          break;
        }
      }
      if (HasControlledInstr)
        break;
    }
    if (!HasControlledInstr)
      return false;

    std::vector<BlockFlow> Flow;
    computeForwardFlow(MF, Flow);

    bool Changed = false;
    if (hoistLoopVFPCFG(MF, MLI, Flow)) {
      Changed = true;
      computeForwardFlow(MF, Flow);
    }

    if (splitCriticalEdgesForVFPCFG(MF, Flow, LegacyP, MFAM)) {
      Changed = true;
      computeForwardFlow(MF, Flow);
    }

    for (MachineBasicBlock &MBB : MF) {
      VFPCFGState Cur = Flow[MBB.getNumber()].In;
      if (!Cur.Valid)
        Cur = VFPCFGState::getUnknown();

      for (MachineInstr &MI : MBB) {
        if (MI.getOpcode() == RISCV::BDL_VSETFPCFG) {
          Cur = VFPCFGState::getExact(
              static_cast<uint8_t>(MI.getOperand(0).getImm()));
          continue;
        }
        if (clobbersVFPCFG(MI)) {
          Cur = VFPCFGState::getUnknown();
          continue;
        }
        VFPCFGReq Req = getVFPCFGRequirement(MI);
        if (Req.isNone())
          continue;

        if (!Cur.satisfies(Req)) {
          uint8_t Imm4 = Cur.chooseEmitImm(Req);
          BuildMI(MBB, MI, MI.getDebugLoc(), TII->get(RISCV::BDL_VSETFPCFG))
              .addImm(Imm4);
          Cur = VFPCFGState::getExact(Imm4);
          Changed = true;
        }
        if (!MI.readsRegister(RISCV::VFPCFG, /*TRI=*/nullptr)) {
          MI.addOperand(MachineOperand::CreateReg(RISCV::VFPCFG,
                                                  /*IsDef=*/false,
                                                  /*IsImp=*/true));
          Changed = true;
        }
      }
    }

    return Changed;
  }
};

class RISCVInsertWriteVFPCFGLegacy : public MachineFunctionPass {
public:
  static char ID;

  RISCVInsertWriteVFPCFGLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    auto *MLIWrapper = getAnalysisIfAvailable<MachineLoopInfoWrapperPass>();
    const MachineLoopInfo *MLI = MLIWrapper ? &MLIWrapper->getLI() : nullptr;
    RISCVInsertWriteVFPCFGImpl Impl;
    return Impl.runOnMachineFunction(MF, MLI, this, nullptr);
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addUsedIfAvailable<MachineLoopInfoWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  StringRef getPassName() const override {
    return RISCV_INSERT_WRITE_VFPCFG_NAME;
  }
};

} // end anonymous namespace

char RISCVInsertWriteVFPCFGLegacy::ID = 0;

INITIALIZE_PASS(RISCVInsertWriteVFPCFGLegacy, DEBUG_TYPE,
                RISCV_INSERT_WRITE_VFPCFG_NAME, false, false)

FunctionPass *llvm::createRISCVInsertWriteVFPCFGLegacyPass() {
  return new RISCVInsertWriteVFPCFGLegacy();
}

PreservedAnalyses
RISCVInsertWriteVFPCFGPass::run(MachineFunction &MF,
                                MachineFunctionAnalysisManager &MFAM) {
  auto *MLI = MFAM.getCachedResult<MachineLoopAnalysis>(MF);
  RISCVInsertWriteVFPCFGImpl Impl;
  bool Changed = Impl.runOnMachineFunction(MF, MLI, nullptr, &MFAM);
  return Changed ? getMachineFunctionPassPreservedAnalyses()
                 : PreservedAnalyses::all();
}
