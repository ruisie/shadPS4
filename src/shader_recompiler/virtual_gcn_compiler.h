// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <limits>
#include <optional>
#include <vector>
#include "shader_recompiler/frontend/instruction.h"
#include "shader_recompiler/virtual_wave_executor.h"

namespace Shader::Virtual {

// The initial GCN-to-virtual adapter is deliberately lossless or rejects the
// whole program. It consumes decoded GCN before CFG divergence rewriting.
// It is a reference subset, not yet a full guest shader execution path.
enum class CompileStatus {
    Success,
    UnsupportedOpcode,
    UnsupportedOperand,
    InvalidProgram,
    InvalidBranch,
};

struct CompileResult {
    CompileStatus status = CompileStatus::Success;
    Word byte_pc{};
    std::vector<Instruction> code;
    std::optional<Word> raw_buffer_sgpr{};
    bool writes_buffer{};

    explicit operator bool() const {
        return status == CompileStatus::Success;
    }
};

namespace Detail {
inline bool Plain(const Gcn::InstOperand& op) {
    return !op.input_modifier.neg && !op.input_modifier.neg_hi && !op.input_modifier.abs &&
           !op.input_modifier.sext && !op.output_modifier.clamp &&
           op.output_modifier.multiplier == 0.f && !op.op_sel.op_sel && !op.op_sel.op_sel_hi &&
           op.sdwa_dst == Gcn::SdwaDstUnused::Invalid &&
           op.sdwa_sel == Gcn::SdwaSelector::Invalid && !op.dpp;
}

inline bool Scalar(const Gcn::InstOperand& op) {
    return Plain(op) && op.field == Gcn::OperandField::ScalarGPR && op.code <= Gcn::ScalarGPRMax;
}

inline bool Vector(const Gcn::InstOperand& op) {
    return Plain(op) && op.field == Gcn::OperandField::VectorGPR && op.code < VectorRegisters;
}

inline bool Pair(const Gcn::InstOperand& op) {
    return Scalar(op) && (op.code & 1u) == 0 && op.code < Gcn::ScalarGPRMax;
}

inline std::optional<Word> Immediate(const Gcn::InstOperand& op) {
    if (!Plain(op)) {
        return std::nullopt;
    }
    using F = Gcn::OperandField;
    switch (op.field) {
    case F::ConstZero:
        return 0;
    case F::LiteralConst:
        return op.code;
    case F::SignedConstIntPos:
        if (op.code >= Gcn::SignedConstIntPosMin && op.code <= Gcn::SignedConstIntPosMax) {
            return op.code - Gcn::SignedConstIntPosMin + 1u;
        }
        break;
    case F::SignedConstIntNeg:
        if (op.code >= Gcn::SignedConstIntNegMin && op.code <= Gcn::SignedConstIntNegMax) {
            return Word{0} - (op.code - Gcn::SignedConstIntNegMin + 1u);
        }
        break;
    default:
        break;
    }
    return std::nullopt;
}

inline std::optional<unsigned> MaskWord(const Gcn::InstOperand& op) {
    if (!Plain(op)) {
        return std::nullopt;
    }
    using F = Gcn::OperandField;
    switch (op.field) {
    case F::VccLo:
        return 0;
    case F::VccHi:
        return 1;
    case F::ExecLo:
        return 2;
    case F::ExecHi:
        return 3;
    default:
        return std::nullopt;
    }
}
} // namespace Detail

inline CompileResult CompileVirtualProgram(std::span<const Gcn::GcnInst> source) {
    using Gcn::Opcode;
    using F = Gcn::OperandField;
    using namespace Detail;
    if (source.empty()) {
        return {CompileStatus::InvalidProgram, 0, {}};
    }
    std::vector<Word> pcs;
    pcs.reserve(source.size());
    Mask byte_pc = 0;
    for (const auto& inst : source) {
        if ((inst.length != 4 && inst.length != 8) ||
            byte_pc + inst.length > std::numeric_limits<Word>::max()) {
            return {CompileStatus::InvalidProgram, static_cast<Word>(byte_pc), {}};
        }
        pcs.push_back(static_cast<Word>(byte_pc));
        byte_pc += inst.length;
    }
    CompileResult result;
    result.code.reserve(source.size());
    for (std::size_t index = 0; index < source.size(); ++index) {
        const auto& inst = source[index];
        const auto& dst = inst.dst[0];
        const auto& a = inst.src[0];
        const auto& b = inst.src[1];
        const auto bad = [&] {
            return CompileResult{CompileStatus::UnsupportedOperand, pcs[index], {}};
        };
        Instruction op{};
        switch (inst.opcode) {
        case Opcode::S_NOP:
        case Opcode::S_WAITCNT:
            // All operations admitted here complete synchronously.
            op.op = Op::Nop;
            break;
        case Opcode::S_ENDPGM:
            op.op = Op::Halt;
            break;
        case Opcode::S_BARRIER:
            op.op = Op::Barrier;
            break;
        case Opcode::S_MOV_B32: {
            const auto imm = Immediate(a);
            if (Scalar(dst)) {
                if (Scalar(a)) {
                    op = {Op::SMove, dst.code, a.code};
                } else if (imm) {
                    op = {Op::SImm, dst.code, 0, 0, *imm};
                } else {
                    return bad();
                }
            } else if (const auto part = MaskWord(dst); part && (Scalar(a) || imm)) {
                op = {Op::MoveMaskWord, *part, Scalar(a) ? a.code : 0u, imm ? 1u : 0u,
                      imm.value_or(0)};
            } else {
                return bad();
            }
            break;
        }
        case Opcode::S_MOV_B64:
            if (Pair(dst) && Pair(a)) {
                op = {Op::SMovePair, dst.code, a.code};
            } else if (Pair(dst) && Plain(a) && a.field == F::ExecLo) {
                op = {Op::SaveExec, dst.code};
            } else if (Plain(dst) && dst.field == F::ExecLo && Pair(a)) {
                op = {Op::RestoreExec, 0, a.code};
            } else if (Plain(dst) && dst.field == F::ExecLo && a.field != F::LiteralConst &&
                       Immediate(a)) {
                const auto imm = *Immediate(a);
                const Mask high = a.field == F::SignedConstIntNeg ? Mask{0xffffffffu} << 32 : 0;
                op = {Op::SetExec, 0, 0, 0, high | imm};
            } else {
                return bad();
            }
            break;
        case Opcode::S_ADD_U32:
            if (!Scalar(dst) || !Scalar(a) || !Scalar(b)) {
                return bad();
            }
            op = {Op::SAdd, dst.code, a.code, b.code};
            break;
        case Opcode::S_AND_SAVEEXEC_B64:
        case Opcode::S_ORN2_SAVEEXEC_B64:
            if (!Pair(dst) || !Pair(a)) {
                return bad();
            }
            op = {inst.opcode == Opcode::S_AND_SAVEEXEC_B64 ? Op::SaveExecAnd : Op::SaveExecOrNot,
                  dst.code, a.code};
            break;
        case Opcode::V_MOV_B32:
            if (!Vector(dst)) {
                return bad();
            }
            if (Vector(a) || Scalar(a)) {
                op = {Op::VMove, dst.code, a.code, Scalar(a) ? 1u : 0u};
            } else if (const auto imm = Immediate(a)) {
                op = {Op::VImm, dst.code, 0, 0, *imm};
            } else {
                return bad();
            }
            break;
        case Opcode::V_CMP_EQ_U32:
            if (inst.encoding != Gcn::InstEncoding::VOPC || !Vector(a) || !Vector(b) ||
                inst.dst[1].field != F::VccLo) {
                return bad();
            }
            op = {Op::VCmpEq, 0, a.code, b.code};
            break;
        case Opcode::V_READLANE_B32:
        case Opcode::V_READFIRSTLANE_B32:
            if (!Scalar(dst) || !Vector(a) ||
                (inst.opcode == Opcode::V_READLANE_B32 && !Scalar(b))) {
                return bad();
            }
            op = {inst.opcode == Opcode::V_READLANE_B32 ? Op::ReadLane : Op::ReadFirstLane,
                  dst.code, a.code, inst.opcode == Opcode::V_READLANE_B32 ? b.code : 0u};
            break;
        case Opcode::V_WRITELANE_B32:
            if (!Vector(dst) || !Scalar(a) || !Scalar(b)) {
                return bad();
            }
            op = {Op::WriteLane, dst.code, a.code, b.code};
            break;
        case Opcode::DS_READ_B32:
        case Opcode::DS_WRITE_B32:
        case Opcode::DS_ADD_RTN_U32: {
            const bool read = inst.opcode == Opcode::DS_READ_B32;
            const bool write = inst.opcode == Opcode::DS_WRITE_B32;
            if (inst.control.ds.gds || !Vector(a) || (!read && !Vector(b)) ||
                (!write && !Vector(dst))) {
                return bad();
            }
            const auto offset = (Word{inst.control.ds.offset1} << 8) | inst.control.ds.offset0;
            op = {read    ? Op::LdsRead32
                  : write ? Op::LdsWrite32
                          : Op::LdsAtomicAdd32,
                  write ? 0u : dst.code, a.code, read ? 0u : b.code, offset};
            break;
        }
        case Opcode::V_LSHLREV_B32:
        case Opcode::V_LSHL_B32: {
            const bool reverse = inst.opcode == Opcode::V_LSHLREV_B32;
            const auto& value = reverse ? b : a;
            const auto& shift = reverse ? a : b;
            if (!Vector(dst) || !Vector(value)) return bad();
            if (const auto imm = Immediate(shift)) {
                op = {Op::VShiftLeft, dst.code, value.code, 0, *imm};
            } else if (Scalar(shift) || Vector(shift)) {
                op = {Op::VShiftLeft, dst.code, value.code, Scalar(shift) ? 1u : 2u, shift.code};
            } else {
                return bad();
            }
            break;
        }
        case Opcode::V_ADD_I32:
            if (inst.encoding != Gcn::InstEncoding::VOP2 || !Vector(dst) || !Vector(a) ||
                !Vector(b) || inst.dst[1].field != F::VccLo) return bad();
            op = {Op::VAddCarry, dst.code, a.code, b.code};
            break;
        case Opcode::BUFFER_LOAD_DWORD:
        case Opcode::BUFFER_STORE_DWORD: {
            const auto& buf = inst.control.mubuf;
            const auto soffset = Immediate(inst.src[3]);
            const Word sharp = inst.src[2].code * 4;
            // Only one raw, linear resource; no swizzle, format conversion,
            // per-thread implicit indexing, trap/status, or nonzero scalar offset.
            if (inst.encoding != Gcn::InstEncoding::MUBUF || buf.idxen == buf.offen ||
                buf.addr64 || buf.lds || buf.tfe || buf.glc || buf.slc ||
                !Vector(a) || !Vector(b) || !Scalar(inst.src[2]) ||
                sharp > ScalarRegisters - 4 || !soffset || *soffset != 0 ||
                (result.raw_buffer_sgpr && *result.raw_buffer_sgpr != sharp)) return bad();
            result.raw_buffer_sgpr = sharp;
            const bool write = inst.opcode == Opcode::BUFFER_STORE_DWORD;
            result.writes_buffer |= write;
            op = {write ? Op::BufferWrite32 : Op::BufferRead32, b.code, a.code, sharp,
                  Mask{buf.offset} | (buf.idxen ? 4096u : 0u)};
            break;
        }
        case Opcode::EXP: {
            const auto& exp = inst.control.exp;
            // Compressed exports and VM require stage-specific interpretation;
            // don't silently lose that information in this reference adapter.
            const bool legal_target = exp.target <= 8 || (exp.target == 9 && exp.en == 0) ||
                                      (exp.target >= 12 && exp.target <= 15) || exp.target >= 32;
            if (exp.compr || exp.vm || !legal_target) {
                return bad();
            }
            Word registers = 0;
            for (unsigned c = 0; c < 4; ++c) {
                if (exp.en & (1u << c)) {
                    if (!Vector(inst.src[c])) {
                        return bad();
                    }
                    registers |= Word{inst.src[c].code} << (c * 8);
                }
            }
            op = {Op::Export, static_cast<unsigned>(exp.target), static_cast<unsigned>(exp.en),
                  static_cast<unsigned>(exp.done), registers};
            break;
        }
        case Opcode::S_BRANCH:
        case Opcode::S_CBRANCH_EXECZ:
        case Opcode::S_CBRANCH_EXECNZ:
        case Opcode::S_CBRANCH_SCC0:
        case Opcode::S_CBRANCH_SCC1:
        case Opcode::S_CBRANCH_VCCZ:
        case Opcode::S_CBRANCH_VCCNZ: {
            switch (inst.opcode) {
            case Opcode::S_BRANCH:
                op.op = Op::Branch;
                break;
            case Opcode::S_CBRANCH_EXECZ:
                op.op = Op::BranchExecZero;
                break;
            case Opcode::S_CBRANCH_EXECNZ:
                op.op = Op::BranchExecNonzero;
                break;
            case Opcode::S_CBRANCH_SCC0:
                op.op = Op::BranchSccZero;
                break;
            case Opcode::S_CBRANCH_SCC1:
                op.op = Op::BranchScc;
                break;
            case Opcode::S_CBRANCH_VCCZ:
                op.op = Op::BranchVccZero;
                break;
            case Opcode::S_CBRANCH_VCCNZ:
                op.op = Op::BranchVccNonzero;
                break;
            default:
                return {CompileStatus::InvalidProgram, pcs[index], {}};
            }
            const std::int64_t target =
                std::int64_t{pcs[index]} + 4 + std::int64_t{inst.control.sopp.simm} * 4;
            if (target < 0 || target > std::numeric_limits<Word>::max()) {
                return {CompileStatus::InvalidBranch, pcs[index], {}};
            }
            const auto found = std::ranges::lower_bound(pcs, static_cast<Word>(target));
            if (found == pcs.end() || *found != target) {
                return {CompileStatus::InvalidBranch, pcs[index], {}};
            }
            op.imm = static_cast<Mask>(found - pcs.begin());
            break;
        }
        default:
            return {CompileStatus::UnsupportedOpcode, pcs[index], {}};
        }
        result.code.push_back(op);
    }
    return result;
}

} // namespace Shader::Virtual
