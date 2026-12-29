#!/usr/bin/env python3
"""Check the LLVM maintenance split, BDL/Tensix stages, and 5-tier patches without building LLVM.

This structural gate checks source ownership, middle-end freeze boundaries, and
physical intrinsic reception invariants without configuring or compiling LLVM:
  - BOSC/XBOSC paths and symbols are permanently forbidden across all tiers.
  - --bdl {absent,l2-clean}: verifies BDLv1-mini (`XBDL`) thin physical
    reception invariants (`IntrinsicsRISCVXBDL.td`, `RISCVInstrFormatsBDL.td`,
    `RISCVInstrInfoXBDL.td`, `RISCVInsertWriteVFPCFG.cpp`) with zero
    middle-end `RISCVBOSCAME` resurrection.
  - --tensix-stage l0-frozen: freezes legacy Tensix middle-end files
    (ContentsGroup, RegisterContents, TensixMOPSequence, auto TensixReplay*,
    Ordinary/SFPU shims, and mlir SymbolTable fork) at --freeze-ref.
    New middle-end files and code are forbidden.
  - --tensix-stage l-bind: enforces Slice 4 (W6) one-step cutover to
    llvm/include/llvm/IR/IntrinsicsTT.td (@llvm.tt.{wh,bh}.*) with zero legacy
    @llvm.riscv.tt.bound.* symbols remaining outside the sole rejection test.
  - --tensix-stage l1-slimmed: enforces W3-L1 post-W4 physical removal
    of all transitional middle-end files, clean mlir SymbolTable.{h,cpp} vs
    --merge-base, and zero legacy @llvm.riscv.tt.* or virtual v32i32
    SFPU carriers.
  - --tensix-stage l2-clean: enforces all l1-slimmed invariants plus 100%
    dual-gen @llvm.tt.{wh,bh}.* prefixing in IntrinsicsTT.td, removal of the
    legacy raw-replay bank scanner/pass symbols, and clean
    llvm/lib/Support/JSON.cpp vs --merge-base.
"""

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys


SHARED = {
    "llvm/include/llvm/CodeGen/ValueTypes.td",
    "llvm/include/llvm/IR/Intrinsics.h",
    "llvm/include/llvm/IR/Intrinsics.td",
    "llvm/include/llvm/IR/IntrinsicsRISCV.td",
    "llvm/lib/CodeGen/ValueTypes.cpp",
    "llvm/lib/IR/Intrinsics.cpp",
    "llvm/lib/IR/Type.cpp",
    "llvm/unittests/Target/RISCV/CMakeLists.txt",
}
SHARED.update(
    "llvm/lib/Target/RISCV/" + name
    for name in (
        "CMakeLists.txt",
        "RISCVAsmPrinter.cpp",
        "RISCVCodeGenPassBuilder.cpp",
        "RISCVFeatures.td",
        "RISCVISelLowering.cpp",
        "RISCVInsertVSETVLI.cpp",
        "RISCVInstrInfo.cpp",
        "RISCVInstrInfo.td",
        "RISCVRegisterContents.cpp",
        "RISCVRegisterInfo.cpp",
        "RISCVRegisterInfo.td",
        "RISCVTargetMachine.cpp",
        "RISCVVLOptimizer.cpp",
        "RISCVVMV0Elimination.cpp",
        "RISCVVectorPeephole.cpp",
    )
)
SELF = "llvm/utils/trex/check-backend-partition.py"
SYMBOL = re.compile(r"BOSC|bosc|XBOSC")

DEFAULT_FREEZE_REF = "37df17873d3396c9d9c46796f404f29c4056aff4"
DEFAULT_MERGE_BASE = "e2aaada9f5611e3a92b26145127afa7e32e1b1c9"

FROZEN_MIDDLE_END_LLVM_FILES = (
    "llvm/include/llvm/IR/IntrinsicsRISCVTensixContentsGroup.td",
    "llvm/lib/Target/RISCV/RISCVInstrInfoTensixContentsGroup.td",
    "llvm/lib/Target/RISCV/RISCVTensixContentsGroup.h",
    "llvm/lib/Target/RISCV/RISCVTensixContentsGroup.cpp",
    "llvm/lib/Target/RISCV/RISCVRegisterContents.h",
    "llvm/lib/Target/RISCV/RISCVRegisterContents.cpp",
    "llvm/include/llvm/Support/TensixMOPSequence.h",
    "llvm/lib/Support/TensixMOPSequence.cpp",
    "llvm/lib/Target/RISCV/RISCVTensixReplay.h",
    "llvm/lib/Target/RISCV/RISCVTensixReplay.cpp",
    "llvm/lib/Target/RISCV/RISCVTensixReplaySelection.h",
    "llvm/lib/Target/RISCV/RISCVTensixReplaySelection.cpp",
    "llvm/lib/Target/RISCV/RISCVTensixReplayTemplate.h",
    "llvm/lib/Target/RISCV/RISCVTensixReplayTemplate.cpp",
    "llvm/include/llvm/IR/IntrinsicsRISCVTensixOrdinary.td",
    "llvm/include/llvm/IR/IntrinsicsRISCVTensixSFPUExtra.td",
    "llvm/lib/Target/RISCV/RISCVInstrInfoTensixOrdinary.td",
    "llvm/lib/Target/RISCV/RISCVTensixLowering.h",
    "llvm/lib/Target/RISCV/RISCVTensixLowering.cpp",
    "llvm/lib/Target/RISCV/RISCVTensixCopyCCCleanup.cpp",
    "llvm/lib/Target/RISCV/RISCVTensixSFPUPhysicalIngress.cpp",
)

L1_DELETED_EXTRA_LLVM_FILES = (
    "llvm/include/llvm/IR/IntrinsicsRISCVTensix.td",
    "llvm/include/llvm/IR/IntrinsicsRISCVTensixBound.td",
)

FROZEN_MLIR_SYMBOL_TABLE_FILES = (
    "mlir/include/mlir/IR/SymbolTable.h",
    "mlir/lib/IR/SymbolTable.cpp",
)
FROZEN_LLVM_JSON_FILES = ("llvm/lib/Support/JSON.cpp",)

ALLOWED_EXPLICIT_TENSIX_FILES = {
    "llvm/lib/Target/RISCV/RISCVTensixExplicitReplay.cpp",
}

# W6 moves the existing physical word receiver out of the frozen automatic
# owner. Permit only its forwarding edge and its existing selected-immediate
# rejection dependency. No automatic algorithm gains an exemption; L1 removes
# the transitional dependency along with ContentsGroup.
L_BIND_EXTRACTION_LINES = dict(
    [
        (
            "llvm/lib/Target/RISCV/RISCVTensixReplay.h",
            '#include "RISCVTensixExplicitReplay.h"',
        ),
        (
            "llvm/lib/Target/RISCV/RISCVTensixExplicitReplay.cpp",
            '#include "RISCVTensixContentsGroup.h"',
        ),
    ]
)

# The physical bank/scanner extraction leaves only these reviewed adapter
# additions in the frozen automatic owner. Pin their complete ordered sequence
# against the original freeze ref, never a filename or an individual matching
# line. Any added, changed, duplicated or reordered line loses the allowance.
# Native BUNDLE adapters also refer to the frozen placement owner. These
# reviewed added sequences receive and preserve already authored windows;
# they do not allocate SFPRs, repair CC or extract automatic Replay/MOP.
# Pin ordered additions only; this is not an exemption for arbitrary removals.
L_BIND_EXTRACTION_PATCHES = {
    # Exact forwarding to native descriptor selection and actual-ABI semantic
    # projection. The frozen owner gains no transfer table, allocation, CC
    # repair or Dst interpretation; all reprojection stays in BoundContract.
    "llvm/lib/Target/RISCV/RISCVTensixLowering.cpp": (
        9,
        "33103d335916b8dc6fa24374de9d806e0af5fac2369df5215dceed55afe548bd",
    ),
    "llvm/lib/Target/RISCV/RISCVTargetMachine.cpp": (
        9,
        "a1327049553da10da684d14169233e10aa8a2d1afc78c9f9ac033d6ae3be76fb",
    ),
    "llvm/lib/Target/RISCV/RISCVTensixExplicitReplay.cpp": (
        1698,
        "c34d9b990ad2ed9364fb94f9e07b24dac412077f4d96a0156b188b9d438f9dac",
    ),
    "llvm/lib/Target/RISCV/RISCVTensixExplicitReplay.h": (
        268,
        "3c42a03165508ddca9e45392cded79192dcb9f5a9bf20c02bcdbec3e14e7e493",
    ),
    "llvm/lib/Target/RISCV/RISCVTensixHazards.cpp": (
        31,
        "8b8dd840232b41157a7e4f8984b7fad84a9573ebfe98700083ad3e65e783bd4a",
    ),
    # Decode the seven-bit Wormhole fields at native reception. The existing
    # sequence graph remains frozen until its transitional consumers leave.
    "llvm/include/llvm/Target/RISCV/RISCVTensixMOP.h": (
        41,
        "7ec4ade6f7c7fd9d05ac427727c189342e92b6a86d2484c43cb72f84ec96862d",
    ),
    "llvm/lib/Target/RISCV/RISCVTensixReplay.cpp": (
        181,
        "11ae53605bc92a575d81907355df989c0ecb9768674679bb6c9329f87fd2d246",
    ),
    "llvm/lib/Target/RISCV/RISCVTensixReplay.h": (
        2,
        "22442137897417e86078576ac8e21aa45a2163201fdc1245cea6a83d31e5f65b",
    ),
}

MIDDLE_END_OWNER_PATTERN = (
    r"(?:SFPU|Tensix|LReg)\w*(?:RegisterAlloc|RegAlloc|Allocator|"
    r"CCRepair|CCCleanup|AutoReplay|MOPSequence)"
)
FORBIDDEN_MIDDLE_END_PATH_RE = re.compile(
    r"(ContentsGroup|RegisterContents|TensixMOPSequence|TensixReplay|"
    r"TensixOrdinary|SFPUExtra|CopyCCCleanup|SFPUPhysicalIngress|"
    r"llvm/(?:include/llvm|lib)/Support/.*Tensix|"
    + MIDDLE_END_OWNER_PATTERN
    + r")"
)

LEGACY_BOUND_SYMBOL_RE = re.compile(
    r"(?:(?:int_)?riscv_tt_bound_|llvm\.riscv\.tt\.bound\.)"
)
LEGACY_ANY_TT_SYMBOL_RE = re.compile(
    r"(?:(?:int_)?riscv_tt_|llvm\.riscv\.tt\.)"
)
VIRTUAL_SFPU_CARRIER_RE = re.compile(r"(?:\bv32i32\b|<32\s*x\s*i32>)")
L2_CLEAN_UNPREFIXED_TT_DEF_RE = re.compile(
    r"\bdef(?:m)?\s+(int_tt_(?!wh_|bh_)\w+)"
)
L2_CLEAN_FORBIDDEN_REPLAY_RE = re.compile(
    r"\b(?:TensixReplayBankAnalysis|"
    r"createRISCVTensixExplicitReplayPass|"
    r"int_tt_replay_record_end)\b"
)
MIDDLE_END_CODE_RE = re.compile(
    r"ContentsGroup|RISCVRegisterContents|TensixMOPSequence|"
    r"RISCVTensixReplay(?:Selection|Template)?|"
    r"RISCVTensixCopyCCCleanup|RISCVTensixSFPUPhysicalIngress|"
    + MIDDLE_END_OWNER_PATTERN
)
LLVM_CODE_ROOTS = ("llvm/include/", "llvm/lib/")
MIDDLE_END_CODE_ROOTS = LLVM_CODE_ROOTS + ("mlir/include/", "mlir/lib/")
LLVM_INTRINSIC_ROOTS = LLVM_CODE_ROOTS + ("llvm/test/", "llvm/unittests/")


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True)


def git_commit_exists(root, rev):
    proc = subprocess.run(
        ["git", "-C", str(root), "cat-file", "-e", f"{rev}^{{commit}}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def owned(path):
    return "bosc" in path.lower()


def is_test_path(path):
    return (
        path.startswith("llvm/test/")
        or path.startswith("mlir/test/")
        or "/unittests/" in f"/{path}"
    )


def candidate_source_files(root):
    listed = git(
        root, "ls-files", "--cached", "--others", "--exclude-standard"
    ).splitlines()
    seen = set()
    result = []
    for path in listed:
        if path not in seen and (root / path).is_file():
            seen.add(path)
            result.append(path)
    return result


def files_at(root, ref):
    return set(git(root, "ls-tree", "-r", "--name-only", "-z", ref).split("\0"))


def added_source_lines(root, ref, all_files, baseline_files):
    diff = git(
        root,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--unified=0",
        ref,
        "--",
        *MIDDLE_END_CODE_ROOTS,
    )
    path = None
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            path = line[6:]
        elif path and line.startswith("+") and not line.startswith("+++"):
            yield path, line[1:]
    # Git diff omits untracked files; a familiar filename grants no exemption.
    for path in all_files:
        if path in baseline_files or not path.startswith(MIDDLE_END_CODE_ROOTS):
            continue
        for line in (
            (root / path)
            .read_text(encoding="utf-8", errors="replace")
            .splitlines()
        ):
            yield path, line


def is_extraction_line(root, path, line, allowed_lines):
    return (
        allowed_lines.get(path) == line
        and (root / path).read_text(encoding="utf-8").splitlines().count(line)
        == 1
    )


def reviewed_extraction_patches(root, ref, approved):
    if not approved:
        return set()
    diff = git(
        root,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--unified=0",
        ref,
        "--",
        *approved,
    )
    additions = {}
    path = None
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            path = line[6:]
        elif path and line.startswith("+") and not line.startswith("+++"):
            additions.setdefault(path, []).append(line[1:])
    # A newly introduced native header has no tracked diff yet. Its complete
    # source is the added sequence; the same count/digest and owner checks apply.
    for path in git(
        root, "ls-files", "--others", "--exclude-standard", "--", *approved
    ).splitlines():
        additions[path] = (root / path).read_text(encoding="utf-8").splitlines()
    accepted = set()
    for path, lines in additions.items():
        digest = hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
        if approved.get(path) == (len(lines), digest):
            accepted.add(path)
    return accepted


def check_new_middle_end_code(
    root, ref, all_files, baseline_files, allowed_lines, reviewed_patches=()
):
    violations = set()
    for path, line in added_source_lines(root, ref, all_files, baseline_files):
        if path in reviewed_patches:
            continue
        if is_extraction_line(root, path, line, allowed_lines):
            continue
        if MIDDLE_END_CODE_RE.search(line) or (
            VIRTUAL_SFPU_CARRIER_RE.search(line)
            and ("Tensix" in path or re.search(r"SFPU|Tensix", line))
        ):
            violations.add(path)
    return [
        f"Forbidden new LLVM middle-end code vs {ref[:12]}: {path}"
        for path in sorted(violations)
    ]


def diff_has_added_lines(root, ref, paths, allowed_lines, reviewed_patches=()):
    existing = [p for p in paths]
    if not existing:
        return []
    out = git(
        root,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--unified=0",
        ref,
        "--",
        *existing,
    )
    violating = []
    current = None
    for line in out.splitlines():
        if line.startswith("+++ b/"):
            current = line[6:]
        elif line.startswith("+") and not line.startswith("+++"):
            if current in reviewed_patches:
                continue
            if current and is_extraction_line(
                root, current, line[1:], allowed_lines
            ):
                continue
            if current and current not in violating:
                violating.append(current)
    return violating


def is_retired_bound_rejection_test(path, source):
    """Keep one executable ABI rejection witness, never a legacy caller."""
    if path != "llvm/test/CodeGen/RISCV/tt-sfpu-retired.ll":
        return False
    symbol = "llvm.riscv.tt.bound.sfpnop"
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    prefix = "; RUN: not llc -mtriple=riscv32"
    suffix = " %s -o /dev/null 2>&1 | FileCheck %s"
    architecture_runs = {
        prefix + f" -mattr=+xtttensix{arch}" + suffix for arch in ("wh", "bh")
    }
    allowed_runs = architecture_runs | {
        prefix + suffix,
        prefix + " -enable-new-pm" + suffix,
    }
    # lit finds directives anywhere in a line. No skip/XFAIL/alternate RUN may
    # disable the witness; exact commands also prevent overriding -mattr.
    directive = re.compile(
        r"\b(?:RUN:|XFAIL:|REQUIRES:|UNSUPPORTED:|ALLOW_RETRIES:|"
        r"END\.|DEFINE:|REDEFINE:)"
    )
    if any(
        directive.search(line) and line not in allowed_runs for line in lines
    ):
        return False
    runs = [line for line in lines if line.startswith("; RUN:")]
    if not architecture_runs.issubset(runs):
        return False
    check = f"; CHECK: unsupported Tensix intrinsic ABI: {symbol}"
    if [line for line in lines if line.startswith("; CHECK")] != [check]:
        return False
    if [line for line in lines if not line.startswith(";")] != [
        f"declare void @{symbol}()",
        'define void @retired() "tensix-executor"="trisc1" {',
        f"call void @{symbol}()",
        "ret void",
        "}",
    ]:
        return False
    allowed = {check, f"declare void @{symbol}()", f"call void @{symbol}()"}
    return all(
        line in allowed
        for line in lines
        if LEGACY_ANY_TT_SYMBOL_RE.search(line)
    )


def scan_files_for_regex(
    root,
    paths,
    pattern,
    label,
    *,
    include_tests=False,
    allow_retired_bound_rejection=False,
    byte_hints=(),
):
    hits = []
    for path in sorted(paths):
        if path == SELF or (not include_tests and is_test_path(path)):
            continue
        full = root / path
        if not full.is_file():
            continue
        raw = full.read_bytes()
        if byte_hints and not any(hint in raw for hint in byte_hints):
            continue
        source = raw.decode("utf-8", errors="replace")
        if not pattern.search(source):
            continue
        if allow_retired_bound_rejection and is_retired_bound_rejection_test(
            path, source
        ):
            continue
        for lineno, line in enumerate(source.splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{label} in {path}:{lineno}")
                break
    return hits


def source_text(root, path):
    full = root / path
    if not full.is_file():
        return ""
    text = full.read_text(encoding="utf-8", errors="replace")
    # Preserve quoted strings while discarding C++/TableGen comments.
    text = re.sub(
        r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/',
        lambda match: match[0] if match[0].startswith('"') else " ",
        text,
        flags=re.DOTALL,
    )
    if path.endswith("CMakeLists.txt"):
        text = re.sub(r"#[^\n]*", "", text)
    return text


def check_intrinsics_tt_contract(root):
    errors = []
    td_path = root / "llvm/include/llvm/IR/IntrinsicsTT.td"
    if not td_path.is_file():
        errors.append(
            "Missing physical TT intrinsic table: "
            "llvm/include/llvm/IR/IntrinsicsTT.td"
        )
        return errors
    text = source_text(root, "llvm/include/llvm/IR/IntrinsicsTT.td")
    if not re.search(r'TargetPrefix\s*=\s*"tt"', text):
        errors.append('IntrinsicsTT.td missing TargetPrefix = "tt" declaration')
    if not re.search(r"\bdef(?:m)?\s+int_tt_wh_\w+", text):
        errors.append(
            "IntrinsicsTT.td missing Wormhole B0 "
            "int_tt_wh_* intrinsic definitions"
        )
    if not re.search(r"\bdef(?:m)?\s+int_tt_bh_\w+", text):
        errors.append(
            "IntrinsicsTT.td missing Blackhole "
            "int_tt_bh_* intrinsic definitions"
        )
    if not re.search(
        r'\binclude\s+"llvm/IR/IntrinsicsTT\.td"',
        source_text(root, "llvm/include/llvm/IR/Intrinsics.td"),
    ):
        errors.append("Missing active IntrinsicsTT.td include in Intrinsics.td")
    if not re.search(
        r"\b(?:llvm_tablegen\s*\(\s*|tablegen\s*\(\s*LLVM\s+)IntrinsicsTT\.h\s+"
        r"-gen-intrinsic-enums\s+-intrinsic-prefix=tt\s*\)",
        source_text(root, "llvm/include/llvm/IR/CMakeLists.txt"),
    ):
        errors.append("Missing IntrinsicsTT.h TableGen enum producer")
    if not re.search(
        r'#\s*include\s+"llvm/IR/IntrinsicsTT\.h"',
        source_text(root, "llvm/lib/IR/Intrinsics.cpp"),
    ):
        errors.append(
            "Missing generated IntrinsicsTT.h include in Intrinsics.cpp"
        )
    return errors


def check_tensix_stage(root, stage, freeze_ref, merge_base):
    errors = []
    all_files = candidate_source_files(root)

    if stage in ("l0-frozen", "l-bind"):
        eff_freeze = freeze_ref or DEFAULT_FREEZE_REF
        if not git_commit_exists(root, eff_freeze):
            return [f"Freeze reference commit not found: {eff_freeze}"]
        baseline_files = files_at(root, eff_freeze)
        frozen_targets = list(FROZEN_MIDDLE_END_LLVM_FILES) + list(
            FROZEN_MLIR_SYMBOL_TABLE_FILES
        )
        if stage == "l0-frozen":
            frozen_targets.append(
                "llvm/include/llvm/IR/IntrinsicsRISCVTensixBound.td"
            )
        frozen_allowlist = set(frozen_targets) & baseline_files
        for path in all_files:
            if path == SELF or is_test_path(path):
                continue
            if (
                path in frozen_allowlist
                or path in ALLOWED_EXPLICIT_TENSIX_FILES
            ):
                continue
            if FORBIDDEN_MIDDLE_END_PATH_RE.search(path):
                errors.append(
                    "Forbidden new LLVM middle-end Tensix file "
                    f"({stage}): {path}"
                )
        for path in sorted(frozen_allowlist):
            if not (root / path).is_file():
                errors.append(
                    f"Frozen transitional file missing before L1: {path}"
                )
        extraction_lines = L_BIND_EXTRACTION_LINES if stage == "l-bind" else {}
        extraction_patches = reviewed_extraction_patches(
            root,
            eff_freeze,
            L_BIND_EXTRACTION_PATCHES if stage == "l-bind" else {},
        )
        grown_paths = diff_has_added_lines(
            root,
            eff_freeze,
            frozen_targets,
            extraction_lines,
            extraction_patches,
        )
        for path in grown_paths:
            errors.append(
                "Frozen transitional file gained new lines "
                f"vs {eff_freeze[:12]}: {path}"
            )
        if stage == "l0-frozen":
            changed_paths = git(
                root, "diff", "--name-only", eff_freeze, "--", *frozen_targets
            ).splitlines()
            for path in changed_paths:
                if path not in grown_paths and (root / path).is_file():
                    errors.append(
                        "Frozen transitional file changed "
                        f"vs {eff_freeze[:12]}: {path}"
                    )
        errors.extend(
            check_new_middle_end_code(
                root,
                eff_freeze,
                all_files,
                baseline_files,
                extraction_lines,
                extraction_patches,
            )
        )

    if stage in ("l-bind", "l1-slimmed", "l2-clean"):
        errors.extend(check_intrinsics_tt_contract(root))
        llvm_code_files = [
            p for p in all_files if p.startswith(LLVM_INTRINSIC_ROOTS)
        ]
        errors.extend(
            scan_files_for_regex(
                root,
                llvm_code_files,
                LEGACY_BOUND_SYMBOL_RE,
                "Legacy @llvm.riscv.tt.bound.* symbol remains",
                include_tests=True,
                allow_retired_bound_rejection=True,
                byte_hints=(b"riscv.tt", b"riscv_tt"),
            )
        )

    if stage in ("l1-slimmed", "l2-clean"):
        eff_mb = merge_base or DEFAULT_MERGE_BASE
        if not git_commit_exists(root, eff_mb):
            return errors + [f"Merge-base reference commit not found: {eff_mb}"]
        must_be_absent = list(FROZEN_MIDDLE_END_LLVM_FILES) + list(
            L1_DELETED_EXTRA_LLVM_FILES
        )
        for path in must_be_absent:
            if (root / path).exists():
                errors.append(
                    f"Transitional LLVM file must be deleted in L1: {path}"
                )
        for path in all_files:
            if path == SELF or is_test_path(path):
                continue
            if path in ALLOWED_EXPLICIT_TENSIX_FILES:
                continue
            if FORBIDDEN_MIDDLE_END_PATH_RE.search(path):
                errors.append(
                    "Forbidden LLVM middle-end Tensix path remains in L1: "
                    f"{path}"
                )
        llvm_code_files = [
            p for p in all_files if p.startswith(LLVM_INTRINSIC_ROOTS)
        ]
        errors.extend(
            scan_files_for_regex(
                root,
                llvm_code_files,
                LEGACY_ANY_TT_SYMBOL_RE,
                "Legacy @llvm.riscv.tt.* symbol remains in L1",
                include_tests=True,
                allow_retired_bound_rejection=True,
                byte_hints=(b"riscv.tt", b"riscv_tt"),
            )
        )
        tensix_code_files = [
            p
            for p in llvm_code_files
            if "Tensix" in p or p.endswith("IntrinsicsTT.td")
        ]
        errors.extend(
            scan_files_for_regex(
                root,
                tensix_code_files,
                VIRTUAL_SFPU_CARRIER_RE,
                "Virtual v32i32 SFPU carrier remains in Tensix backend",
            )
        )
        errors.extend(
            check_new_middle_end_code(
                root, eff_mb, all_files, files_at(root, eff_mb), {}
            )
        )
        sym_diff = git(
            root,
            "diff",
            "--name-only",
            eff_mb,
            "--",
            *FROZEN_MLIR_SYMBOL_TABLE_FILES,
        ).splitlines()
        for path in sym_diff:
            errors.append(
                "MLIR SymbolTable fork remains "
                f"vs merge-base {eff_mb[:12]}: {path}"
            )

        if stage == "l2-clean":
            td_text = source_text(root, "llvm/include/llvm/IR/IntrinsicsTT.td")
            for match in L2_CLEAN_UNPREFIXED_TT_DEF_RE.finditer(td_text):
                errors.append(
                    "Unprefixed TT intrinsic remains in l2-clean: "
                    f"{match.group(1)}"
                )
            llvm_prod_files = [
                p for p in all_files if p.startswith(LLVM_CODE_ROOTS)
            ]
            errors.extend(
                scan_files_for_regex(
                    root,
                    llvm_prod_files,
                    L2_CLEAN_FORBIDDEN_REPLAY_RE,
                    "Retired raw-replay bank scanner symbol remains in "
                    "l2-clean",
                    byte_hints=(
                        b"TensixReplayBankAnalysis",
                        b"createRISCVTensixExplicitReplayPass",
                        b"int_tt_replay_record_end",
                    ),
                )
            )
            json_diff = git(
                root,
                "diff",
                "--name-only",
                eff_mb,
                "--",
                *FROZEN_LLVM_JSON_FILES,
            ).splitlines()
            for path in json_diff:
                errors.append(
                    "Unnecessary LLVM JSON.cpp fork remains "
                    f"vs merge-base {eff_mb[:12]}: {path}"
                )

    return errors


def _unquote_git_path(raw):
    """Decode Git C-style quoted paths (e.g. octal escapes) and return plain str."""
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        inner = raw[1:-1]
        out = bytearray()
        i = 0
        n = len(inner)
        esc_map = {
            "a": 7, "b": 8, "f": 12, "n": 10, "r": 13, "t": 9, "v": 11,
            "\\": ord("\\"), '"': ord('"'),
        }
        while i < n:
            ch = inner[i]
            if ch != "\\":
                out.extend(ch.encode("utf-8"))
                i += 1
                continue
            i += 1
            if i >= n:
                return None
            nxt = inner[i]
            if nxt in esc_map:
                out.append(esc_map[nxt])
                i += 1
            elif "0" <= nxt <= "7":
                oct_digits = nxt
                i += 1
                for _ in range(2):
                    if i < n and "0" <= inner[i] <= "7":
                        oct_digits += inner[i]
                        i += 1
                    else:
                        break
                out.append(int(oct_digits, 8) & 0xFF)
            else:
                out.extend(nxt.encode("utf-8"))
                i += 1
        return out.decode("utf-8", errors="surrogateescape")
    return raw


def _normalize_git_diff_path(raw):
    """Strip standard or custom Git diff prefixes (a/, b/, old/, new/, i/, w/, c/, o/)."""
    raw = raw.strip()
    if raw == "/dev/null":
        return "/dev/null"
    path = _unquote_git_path(raw)
    if path is None or not path:
        return None
    for prefix in ("a/", "b/", "old/", "new/", "i/", "w/", "c/", "o/"):
        if path.startswith(prefix):
            return path[len(prefix):]
    return path


def _split_diff_git_tokens(rest):
    """Split the two path tokens after 'diff --git ' honoring Git quoting."""
    tokens = []
    i = 0
    n = len(rest)
    while i < n:
        while i < n and rest[i] == " ":
            i += 1
        if i >= n:
            break
        if rest[i] == '"':
            j = i + 1
            while j < n:
                if rest[j] == "\\":
                    j += 2
                elif rest[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            tokens.append(rest[i:j])
            i = j
        else:
            j = i
            while j < n and rest[j] != " ":
                j += 1
            tokens.append(rest[i:j])
            i = j
    if len(tokens) == 2:
        return tokens[0], tokens[1]
    # Fallback for unquoted paths containing spaces with known prefixes.
    m = re.match(r"^((?:a|old|i|c|o)/.+?) ((?:b|new|w|c|o)/.+)$", rest)
    if m:
        return m.group(1), m.group(2)
    return None, None


HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _parse_patch_changes(patch_path):
    """Parse a git format-patch file with strict hunk-boundary tracking.

    Returns (touched_files, changed_lines, parse_errors) where:
      - touched_files: list of (path, action) tuples covering diff --git,
        ---, +++, rename from/to, and deleted/new file headers (outside hunks).
      - changed_lines: list of (file_path, sign, text) tuples for '+' and '-'
        hunk payload lines strictly inside @@ ... @@ hunks.
      - parse_errors: list of unparsed header errors (fail closed).
    """
    touched = []
    seen_touched = set()
    changed_lines = []
    parse_errors = []
    current_old = None
    current_new = None
    current_file = None
    is_deleted = False
    in_hunk = False
    old_rem = 0
    new_rem = 0

    def record(path, action):
        if not path or path == "/dev/null":
            return
        key = (path, action)
        if key not in seen_touched:
            seen_touched.add(key)
            touched.append(key)

    for line_no, line in enumerate(
        patch_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
    ):
        if in_hunk:
            if line.startswith("\\ "):
                continue
            if line.startswith("+"):
                if current_file:
                    changed_lines.append((current_file, "+", line[1:]))
                new_rem -= 1
            elif line.startswith("-"):
                if current_file:
                    changed_lines.append((current_file, "-", line[1:]))
                old_rem -= 1
            elif line.startswith(" ") or line == "":
                old_rem -= 1
                new_rem -= 1
            else:
                parse_errors.append(
                    f"{patch_path.name}:{line_no}: malformed hunk payload line"
                )
                in_hunk = False
            if old_rem <= 0 and new_rem <= 0:
                in_hunk = False
            continue

        hm = HUNK_HEADER_RE.match(line)
        if hm:
            old_rem = int(hm.group(2)) if hm.group(2) is not None else 1
            new_rem = int(hm.group(4)) if hm.group(4) is not None else 1
            in_hunk = (old_rem > 0 or new_rem > 0)
            continue

        if line.startswith("diff --git "):
            tok_old, tok_new = _split_diff_git_tokens(line[len("diff --git "):])
            current_old = _normalize_git_diff_path(tok_old) if tok_old else None
            current_new = _normalize_git_diff_path(tok_new) if tok_new else None
            if not current_old or not current_new:
                parse_errors.append(
                    f"{patch_path.name}:{line_no}: unparsed diff --git header: {line[:80]}"
                )
            current_file = current_new or current_old
            is_deleted = False
            if current_old:
                record(current_old, "diff")
            if current_new and current_new != current_old:
                record(current_new, "diff")
            continue
        if line.startswith("deleted file mode "):
            is_deleted = True
            if current_old:
                record(current_old, "delete")
            continue
        if line.startswith("rename from "):
            old_p = _unquote_git_path(line[len("rename from "):].strip())
            if not old_p:
                parse_errors.append(f"{patch_path.name}:{line_no}: unparsed rename from")
            else:
                current_old = old_p
                record(old_p, "rename-from")
            continue
        if line.startswith("rename to "):
            new_p = _unquote_git_path(line[len("rename to "):].strip())
            if not new_p:
                parse_errors.append(f"{patch_path.name}:{line_no}: unparsed rename to")
            else:
                current_new = new_p
                current_file = new_p
                record(new_p, "rename-to")
            continue
        if line.startswith("--- "):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw == "/dev/null":
                continue
            norm = _normalize_git_diff_path(raw)
            if not norm:
                parse_errors.append(f"{patch_path.name}:{line_no}: unparsed --- header")
            else:
                current_old = norm
                record(current_old, "delete" if is_deleted else "modify")
                if not current_file or is_deleted:
                    current_file = current_old
            continue
        if line.startswith("+++ "):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw == "/dev/null":
                if current_old:
                    record(current_old, "delete")
                    current_file = current_old
                continue
            norm = _normalize_git_diff_path(raw)
            if not norm:
                parse_errors.append(f"{patch_path.name}:{line_no}: unparsed +++ header")
            else:
                current_new = norm
                current_file = current_new
                record(current_new, "modify")
            continue

    return touched, changed_lines, parse_errors


# Exclusive vendor-owned path patterns (must never be touched/deleted/renamed by
# another patch tier; legitimate shared upstream files such as RISCVFeatures.td,
# RISCVInstrInfo.td, RISCVAsmPrinter.cpp, RISCVDisassembler.cpp, RISCVBaseInfo.h,
# RISCVAsmParser.cpp, RISCVISelLowering.cpp, IntrinsicsRISCV.td, etc. do not match).
TENSIX_OWNED_PATH_RE = re.compile(
    r"(?:IntrinsicsTT\.td|RISCVTensix|RISCVInstrInfoXTTTensix|"
    r"RISCVInstrInfoTensix|RISCVRegisterInfoTensix|"
    r"/(?:tensix|xtttensix|tt-|trex-explicit-replay-)[^/]*$)",
    re.IGNORECASE,
)
DAYAN_OWNED_PATH_RE = re.compile(
    r"(?:IntrinsicsRISCVTX\.td|RISCVInstrRVT\.td|rvt_intrinsics\.h|/rvt-[^/]+$)"
)
SPACEMIT_OWNED_PATH_RE = re.compile(
    r"(?:IntrinsicsRISCVXSpacemiT\.td|RISCVInstrInfoXSpacemiT\.td|"
    r"RISCVInstrFormatsSpacemit\w*\.td|"
    r"RISCVSchedSpacemit\w*\.td|/(?:xsmt|spacemit|trex-spacemit-)[^/]*$)",
    re.IGNORECASE,
)
NVPTX_OWNED_PATH_RE = re.compile(
    r"(?:(?:^|/)llvm/lib/Target/NVPTX/|(?:^|/)llvm/test/(?:CodeGen|MC)/NVPTX/|"
    r"IntrinsicsNVVM\.td|NVVMDialect)"
)
BOSC_OWNED_PATH_RE = re.compile(r"(?:BOSC|XBOSC)", re.IGNORECASE)
BDL_OWNED_PATH_RE = re.compile(
    r"(?:IntrinsicsRISCVXBDL\.td|RISCVInstrFormatsBDL\.td|"
    r"RISCVInstrInfoXBDL\.td|RISCVInsertWriteVFPCFG\.cpp|"
    r"/(?:xbdl|bdl-)[^/]*$)",
    re.IGNORECASE,
)

# Full-coverage symbol regexes covering TableGen-generated uppercase/lowercase
# Feature/Has/has predicates, intrinsic prefixes, generated intrinsic/builtin IDs,
# dotted LLVM IR names, raw feature flags, vendor includes, and pass/helper IDs.
TENSIX_SYM_RE = re.compile(
    r"(?:"
    r"\bint_tt_\w*\b|"
    r"\bint_riscv_tt_\w*\b|"
    r"\bIntrinsic::tt_(?:wh|bh)_\w*\b|"
    r"\bllvm\.tt\.(?:wh|bh)\.\w*\b|"
    r"\bIntrinsicsTT\.td\b|"
    r"\bcreateRISCVTensix\w*\b|"
    r"\b(?:Feature|[Hh]as)VendorXTTTensix\w*\b|"
    r"\bRISCVTensix\w*\b|"
    r"(?<![A-Za-z0-9_])[+-](?i:xtttensix(?:wh|bh)?)\b"
    r")"
)
DAYAN_SYM_RE = re.compile(
    r"(?:"
    r"\bint_riscv_tx_\w*\b|"
    r"\bIntrinsic::riscv_tx_\w*\b|"
    r"\bllvm\.riscv\.tx\.\w*\b|"
    r"\bBI__builtin_riscv_tx_\w*\b|"
    r"\bdecodeRVT\w*\b|"
    r"\bRISCVInstrRVT\.td\b|"
    r"\bIntrinsicsRISCVTX\.td\b|"
    r"\b(?:Feature|[Hh]as)VendorZ?TX\w*\b|"
    r"\b[Hh]asZ?TX(?:Base|LSU|Mat|Vec|Macro)"
    r"(?:OrZTX(?:Base|LSU|Mat|Vec|Macro))?\b|"
    r"(?<![A-Za-z0-9_])[+-](?i:z?tx(?:base|lsu|mat|vec|macro))\b"
    r")"
)
SPACEMIT_SYM_RE = re.compile(
    r"(?:"
    r"\bint_riscv_smt_\w*\b|"
    r"\bIntrinsic::riscv_smt_\w*\b|"
    r"\bllvm\.riscv\.smt\.\w*\b|"
    r"\bIntrinsicsRISCVXSpacemiT\.td\b|"
    r"\bSpacemitA100Model\b|"
    r"\bPseudoSMT_\w*\b|"
    r"\bSMT_V\w*\b|"
    r"\bZZZ_VRSMT\w*\b|"
    r"\b(?:Feature|[Hh]as)VendorXSMT\w*\b|"
    r"\bDecoderTableXSMT\w*\b|"
    r"\bRISCVInstrInfoXSpacemiT\.td\b|"
    r"\bRISCVInstrFormatsSpacemit\w*\.td\b|"
    r"\bRISCVSchedSpacemit\w*\.td\b|"
    r"(?<![A-Za-z0-9_])[+-](?i:xsmtvdot(?:ii)?)\b"
    r")"
)
NVPTX_SYM_RE = re.compile(
    r"(?:"
    r"\bNVPTXTargetMachine\b|"
    r"\bNVPTXSubtarget\b|"
    r"\bIntrinsicsNVVM\.td\b|"
    r"\bllvm\.nvvm\.\w*\b"
    r")"
)
BOSC_SYM_RE = re.compile(r"(?:(?:Feature|[Hh]as)VendorX?BOSC\w*|\bX?BOSC\w*)", re.IGNORECASE)
BDL_SYM_RE = re.compile(
    r"(?:"
    r"\bint_riscv_bdl_\w*\b|"
    r"\bIntrinsic::riscv_bdl_\w*\b|"
    r"\bllvm\.riscv\.bdl\.\w*\b|"
    r"\bIntrinsicsRISCVXBDL\.td\b|"
    r"\bRISCVInstrFormatsBDL\.td\b|"
    r"\bRISCVInstrInfoXBDL\.td\b|"
    r"\bRISCVInsertWriteVFPCFG\w*\b|"
    r"\bcreateRISCVInsertWriteVFPCFG\w*\b|"
    r"\b(?:Feature|[Hh]as)VendorXBDL\w*\b|"
    r"\bDecoderTableXBDL\w*\b|"
    r"\bPseudoBDL_\w*\b|"
    r"\bBDL_(?:DMAC|DMA|EVENT|V|M|ZTT|VSETFPCFG|VBCFG|VSFU|VCVT|VTREDMV)\w*\b|"
    r"(?<![A-Za-z0-9_])[+-](?i:xbdl(?:dma|evt|ztt|rvv))\b"
    r")"
)


def check_unified_vendor_series(root, bdl_mode):
    """Verify five-tier unified trex-llvm patch series & Subtarget isolation."""
    errors = []

    # 1. Core + all unified LLVM 24 target families must be present.
    required_files = [
        "llvm/include/llvm/IR/IntrinsicsTT.td",
        "llvm/include/llvm/IR/IntrinsicsRISCVTX.td",
        "llvm/lib/Target/RISCV/RISCVInstrInfoXTTTensixBH.td",
        "llvm/lib/Target/RISCV/RISCVInstrRVT.td",
        "llvm/lib/Target/RISCV/RISCVInstrInfoXSpacemiT.td",
        "llvm/lib/Target/NVPTX/NVPTXTargetMachine.cpp",
        "llvm/lib/Object/CMakeLists.txt",
        "llvm/lib/Target/RISCV/MCTargetDesc/RISCVBaseInfo.h",
    ]
    if bdl_mode == "l2-clean":
        required_files.extend(
            [
                "llvm/include/llvm/IR/IntrinsicsRISCVXBDL.td",
                "llvm/lib/Target/RISCV/RISCVInstrFormatsBDL.td",
                "llvm/lib/Target/RISCV/RISCVInstrInfoXBDL.td",
                "llvm/lib/Target/RISCV/RISCVInsertWriteVFPCFG.cpp",
            ]
        )
    for rel in required_files:
        if not (root / rel).is_file():
            errors.append(f"Unified trex-llvm required file missing: {rel}")

    # 2. RISCVII::TSFlags 64-bit static_assert guard.
    base_info = root / "llvm/lib/Target/RISCV/MCTargetDesc/RISCVBaseInfo.h"
    if base_info.is_file():
        text = base_info.read_text(encoding="utf-8", errors="replace")
        if "static_assert(Requires64BitAlignmentShift < 64" not in text:
            errors.append(
                "RISCVBaseInfo.h missing static_assert(Requires64BitAlignmentShift < 64)"
            )

    # 3. Runtime-only LLVMObjectSupport must link ONLY Support.
    obj_cmake = root / "llvm/lib/Object/CMakeLists.txt"
    if obj_cmake.is_file():
        m = re.search(
            r"add_llvm_component_library\(\s*LLVMObjectSupport\b(.*?)\)",
            obj_cmake.read_text(encoding="utf-8", errors="replace"),
            flags=re.DOTALL,
        )
        if not m:
            errors.append(
                "LLVMObjectSupport target missing from llvm/lib/Object/CMakeLists.txt"
            )
        else:
            block = m.group(1)
            link_match = re.search(r"LINK_COMPONENTS\s+(.*)", block, flags=re.DOTALL)
            if not link_match:
                errors.append("LLVMObjectSupport missing LINK_COMPONENTS")
            else:
                comps = link_match.group(1).split()
                if comps != ["Support"]:
                    errors.append(
                        f"LLVMObjectSupport must link ONLY Support, got: {comps}"
                    )

    # 4. Validate five-tier patch directories and namespace isolation.
    patches_root = root / "patches"
    core_patches = sorted((patches_root / "core").glob("*.patch"))
    tt_patches = sorted((patches_root / "tenstorrent").glob("*.patch"))
    dayan_patches = sorted((patches_root / "dayan").glob("*.patch"))
    spacemit_patches = sorted((patches_root / "spacemit").glob("*.patch"))
    bdl_patches = sorted((patches_root / "bdl").glob("*.patch"))
    if not core_patches:
        errors.append("Missing patches/core/*.patch")
    if not tt_patches:
        errors.append("Missing patches/tenstorrent/*.patch")
    if not dayan_patches:
        errors.append("Missing patches/dayan/*.patch")
    if not spacemit_patches:
        errors.append("Missing patches/spacemit/*.patch")
    if bdl_mode == "l2-clean" and not bdl_patches:
        errors.append("Missing patches/bdl/*.patch")
    if bdl_mode == "absent" and bdl_patches:
        errors.append("Forbidden patches/bdl/*.patch present under --bdl absent")

    tier_rules = (
        (
            "core",
            core_patches,
            (
                TENSIX_OWNED_PATH_RE,
                DAYAN_OWNED_PATH_RE,
                SPACEMIT_OWNED_PATH_RE,
                BDL_OWNED_PATH_RE,
                NVPTX_OWNED_PATH_RE,
                BOSC_OWNED_PATH_RE,
            ),
            (
                TENSIX_SYM_RE,
                DAYAN_SYM_RE,
                SPACEMIT_SYM_RE,
                BDL_SYM_RE,
                NVPTX_SYM_RE,
                BOSC_SYM_RE,
            ),
            True,   # allow SELF symbol definitions in core partition-gate patch
        ),
        (
            "tenstorrent",
            tt_patches,
            (DAYAN_OWNED_PATH_RE, SPACEMIT_OWNED_PATH_RE, BDL_OWNED_PATH_RE, NVPTX_OWNED_PATH_RE, BOSC_OWNED_PATH_RE),
            (DAYAN_SYM_RE, SPACEMIT_SYM_RE, BDL_SYM_RE, NVPTX_SYM_RE, BOSC_SYM_RE),
            False,
        ),
        (
            "dayan",
            dayan_patches,
            (TENSIX_OWNED_PATH_RE, SPACEMIT_OWNED_PATH_RE, BDL_OWNED_PATH_RE, NVPTX_OWNED_PATH_RE, BOSC_OWNED_PATH_RE),
            (TENSIX_SYM_RE, SPACEMIT_SYM_RE, BDL_SYM_RE, NVPTX_SYM_RE, BOSC_SYM_RE),
            False,
        ),
        (
            "spacemit",
            spacemit_patches,
            (TENSIX_OWNED_PATH_RE, DAYAN_OWNED_PATH_RE, BDL_OWNED_PATH_RE, NVPTX_OWNED_PATH_RE, BOSC_OWNED_PATH_RE),
            (TENSIX_SYM_RE, DAYAN_SYM_RE, BDL_SYM_RE, NVPTX_SYM_RE, BOSC_SYM_RE),
            False,
        ),
        (
            "bdl",
            bdl_patches,
            (TENSIX_OWNED_PATH_RE, DAYAN_OWNED_PATH_RE, SPACEMIT_OWNED_PATH_RE, NVPTX_OWNED_PATH_RE, BOSC_OWNED_PATH_RE),
            (TENSIX_SYM_RE, DAYAN_SYM_RE, SPACEMIT_SYM_RE, NVPTX_SYM_RE, BOSC_SYM_RE),
            False,
        ),
    )

    for tier_name, patches, forbidden_paths, forbidden_syms, allow_self_syms in tier_rules:
        for p in patches:
            touched, changed_lines, parse_errors = _parse_patch_changes(p)
            for pe in parse_errors:
                errors.append(f"patches/{tier_name}/{pe}")
            for path, action in touched:
                if not allow_self_syms and path == SELF:
                    errors.append(
                        f"patches/{tier_name}/{p.name} modifies partition gate ({action}): {path}"
                    )
                    continue
                if allow_self_syms and path == SELF and action in ("delete", "rename-from", "rename-to"):
                    errors.append(
                        f"patches/{tier_name}/{p.name} deletes/renames partition gate ({action}): {path}"
                    )
                    continue
                if any(rx.search(path) for rx in forbidden_paths):
                    errors.append(
                        f"patches/{tier_name}/{p.name} touches forbidden vendor file ({action}): {path}"
                    )
            for target_file, sign, line in changed_lines:
                if allow_self_syms and target_file == SELF:
                    continue
                if any(rx.search(line) for rx in forbidden_syms):
                    errors.append(
                        f"patches/{tier_name}/{p.name} references forbidden vendor symbol "
                        f"({sign}) in {target_file}: {line.strip()[:80]}"
                    )
                    break

    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bdl",
        choices=("absent", "l2-clean"),
        required=True,
        help=(
            "Enforce BDLv1-mini (`XBDL`) thin physical reception invariants "
            "(BOSC/RISCVBOSCAME middle-end files are permanently forbidden)."
        ),
    )
    parser.add_argument("--baseline")
    parser.add_argument(
        "--tensix-stage",
        choices=("l0-frozen", "l-bind", "l1-slimmed", "l2-clean"),
        help="Enforce staged Tensix LLVM middle-end freeze/slimming rules.",
    )
    parser.add_argument(
        "--unified-vendor-series",
        action="store_true",
        help=(
            "Enforce unified trex-llvm five-tier patch isolation "
            "(patches/{core,tenstorrent,dayan,spacemit,bdl}), RISCV TSFlags "
            "guard, and LLVMObjectSupport runtime isolation."
        ),
    )
    parser.add_argument(
        "--freeze-ref",
        help=(
            "Git commit ref used by l0-frozen/l-bind to freeze "
            "transitional files."
        ),
    )
    parser.add_argument(
        "--merge-base",
        help=(
            "Upstream LLVM merge-base used by l1-slimmed/l2-clean "
            "to verify clean upstream files."
        ),
    )
    parser.add_argument(
        "--repo-root",
        help="Override the llvm-project repository root for testing.",
    )
    args = parser.parse_args()
    root = (
        Path(args.repo_root).resolve()
        if args.repo_root
        else Path(__file__).resolve().parents[3]
    )
    tracked = git(root, "ls-files").splitlines()
    errors = []
    active = [p for p in tracked if (root / p).is_file()]
    # Legacy BOSC/RISCVBOSCAME middle-end paths and symbols are permanently forbidden.
    bosc_dedicated = [p for p in active if owned(p)]
    errors += [f"Forbidden legacy BOSC-owned path remains: {p}" for p in bosc_dedicated]
    for path in sorted(SHARED):
        full = root / path
        if not full.is_file():
            if args.tensix_stage in ("l1-slimmed", "l2-clean") and (
                path.endswith("RISCVRegisterContents.cpp")
            ):
                continue
            errors.append(f"Expected shared file missing: {path}")
            continue
        for number, line in enumerate(
            full.read_text(encoding="utf-8", errors="replace").splitlines(),
            1,
        ):
            if SYMBOL.search(line):
                errors.append(f"Forbidden legacy BOSC shared seam remains: {path}:{number}")

    bdl_dedicated = [p for p in active if BDL_OWNED_PATH_RE.search(p)]
    if args.bdl == "absent":
        errors += [f"BDL-owned path remains under --bdl absent: {p}" for p in bdl_dedicated]
        for path in sorted(SHARED):
            full = root / path
            if not full.is_file():
                continue
            for number, line in enumerate(
                full.read_text(encoding="utf-8", errors="replace").splitlines(),
                1,
            ):
                if BDL_SYM_RE.search(line):
                    errors.append(f"BDL shared seam remains under --bdl absent: {path}:{number}")
    else:
        for path in (
            "llvm/include/llvm/IR/IntrinsicsRISCVXBDL.td",
            "llvm/lib/Target/RISCV/RISCVInstrFormatsBDL.td",
            "llvm/lib/Target/RISCV/RISCVInstrInfoXBDL.td",
            "llvm/lib/Target/RISCV/RISCVInsertWriteVFPCFG.cpp",
            "llvm/test/MC/RISCV/xbdl-valid.s",
            "llvm/test/MC/RISCV/xbdl-invalid.s",
            "llvm/test/CodeGen/RISCV/xbdl-intrinsics-and-bf16.ll",
            "llvm/test/CodeGen/RISCV/xbdl-invalid-isel.ll",
        ):
            if not (root / path).is_file():
                errors.append(f"BDL l2-clean required file missing: {path}")

    base_protected = [
        "llvm/lib/Target/NVPTX/NVPTXTargetMachine.cpp",
        "mlir/lib/Dialect/GPU/IR/GPUDialect.cpp",
        "mlir/lib/Dialect/LLVMIR/IR/NVVMDialect.cpp",
        "llvm/lib/Target/RISCV/RISCVInstrInfoV.td",
    ]
    if args.tensix_stage in ("l1-slimmed", "l2-clean"):
        base_protected.extend(
            [
                "llvm/include/llvm/IR/IntrinsicsTT.td",
                "llvm/lib/Target/RISCV/RISCVTensixBoundLowering.cpp",
                "llvm/lib/Target/RISCV/RISCVTensixExplicitReplay.cpp",
            ]
        )
    elif args.tensix_stage == "l-bind":
        base_protected.extend(
            [
                "llvm/include/llvm/IR/IntrinsicsTT.td",
                "llvm/lib/Target/RISCV/RISCVTensixBoundLowering.cpp",
            ]
        )
    else:
        base_protected.extend(
            [
                "llvm/lib/Target/RISCV/RISCVTensixLowering.cpp",
                "llvm/include/llvm/IR/IntrinsicsRISCVTensix.td",
            ]
        )
    for path in base_protected:
        if not (root / path).is_file():
            errors.append(f"Preserved implementation missing: {path}")

    if args.tensix_stage:
        errors.extend(
            check_tensix_stage(
                root, args.tensix_stage, args.freeze_ref, args.merge_base
            )
        )

    if args.unified_vendor_series:
        errors.extend(check_unified_vendor_series(root, args.bdl))

    if args.baseline:
        baseline = git(
            root, "ls-tree", "-r", "--name-only", args.baseline
        ).splitlines()
        changed = git(
            root, "diff", "--name-only", args.baseline, "--"
        ).splitlines()
        for path in changed:
            if path != SELF and path not in SHARED and not owned(path) and not BDL_OWNED_PATH_RE.search(path):
                errors.append(f"Unrelated baseline change: {path}")
        for path in baseline:
            if path == SELF or path in SHARED or owned(path) or BDL_OWNED_PATH_RE.search(path):
                continue
            if not (root / path).is_file() and not (root / path).is_symlink():
                errors.append(f"Unrelated baseline file missing: {path}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print(f"FAIL: {len(errors)} partition violations", file=sys.stderr)
        return 1
    stage_msg = (
        f"; tensix-stage={args.tensix_stage}" if args.tensix_stage else ""
    )
    print(
        f"PASS: BOSC absent; BDL {args.bdl}{stage_msg}; "
        "preserved Tensix, Dayan, SpacemiT, RVV, GPU and NVPTX sources"
    )
    if args.baseline:
        print(f"PASS: unrelated files unchanged from {args.baseline}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
