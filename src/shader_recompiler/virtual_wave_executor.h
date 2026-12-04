// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <span>

namespace Shader::Virtual {

// Portable semantic reference for the explicitly enumerated micro-operations.
// This is not a GCN decoder or a Vulkan execution backend. Inputs are supplied
// by a caller; undefined inputs are diagnosed rather than initialized to zero.
using Word = std::uint32_t;
using Mask = std::uint64_t;
constexpr unsigned Width = 64;
constexpr unsigned VectorRegisters = 256;
constexpr unsigned ScalarRegisters = 128;
constexpr unsigned ExportTargets = 64;
constexpr unsigned ExportComponents = ExportTargets * 4;
constexpr Mask LaneBit(unsigned lane) {
    return Mask{1} << lane;
}
constexpr Mask ValidMask(unsigned count) {
    return count == Width ? ~Mask{0} : (count < Width ? (Mask{1} << count) - 1 : 0);
}

struct WaveState {
    explicit WaveState(unsigned lanes) : valid(ValidMask(lanes)), exec(valid) {}
    const Mask valid;
    Mask exec;
    Mask vcc{};
    // Bit 0 and bit 1 describe the low and high dwords separately.
    std::uint8_t vcc_defined{};
    bool scc{};
    bool scc_defined{};
    Word m0{};
    bool m0_defined{};
    std::size_t pc{};
    bool halted{};
    std::array<Word, ScalarRegisters> sgpr{};
    std::array<bool, ScalarRegisters> scalar_defined{};
    std::array<std::array<Word, Width>, VectorRegisters> vgpr{};
    std::array<Mask, VectorRegisters> vector_defined{};
    // Raw stage-export storage. Stage interpretation (position, parameter,
    // color, depth), helper effect policy and attachment conversion are external.
    std::array<std::array<Word, Width>, ExportComponents> exports{};
    std::array<Mask, ExportComponents> export_defined{};
    bool export_done{};

    void SetScalar(unsigned reg, Word value) {
        sgpr.at(reg) = value;
        scalar_defined.at(reg) = true;
    }
    void SetVector(unsigned reg, unsigned lane, Word value) {
        if (lane >= Width || !(valid & LaneBit(lane)))
            return;
        vgpr.at(reg).at(lane) = value;
        vector_defined.at(reg) |= LaneBit(lane);
    }
};

enum class Op : std::uint8_t {
    SImm,
    VImm,
    LaneId,
    SAdd,
    VAdd,
    VCmpEq,
    SetExec,
    AndExecVcc,
    SaveExec,
    RestoreExec,
    ReadLane,
    ReadFirstLane,
    WriteLane,
    Branch,
    BranchExecZero,
    BranchScc,
    LdsRead32,
    LdsWrite32,
    LdsAtomicAdd32,
    Barrier,
    Halt,
    Nop,
    SMove,
    SMovePair,
    VMove,
    MoveMaskWord,
    SaveExecAnd,
    SaveExecOrNot,
    BranchExecNonzero,
    BranchSccZero,
    BranchVccZero,
    BranchVccNonzero,
    Export,
    BufferRead32,
    BufferWrite32,
    VShiftLeft,
    VAddCarry,
};
struct Instruction {
    Op op;
    unsigned dst{};
    unsigned a{};
    unsigned b{};
    Mask imm{};
};
enum class Status : std::uint8_t {
    Advanced,
    Halted,
    InvalidProgram,
    UndefinedInput,
    BudgetExhausted,
    MemoryFault,
    ConflictingWrites,
    BarrierMismatch,
};

inline Status Step(WaveState& s, std::span<const Instruction> code) {
    if (s.halted)
        return Status::Halted;
    if (!s.valid || (s.exec & ~s.valid) || s.pc >= code.size())
        return Status::InvalidProgram;
    const auto i = code[s.pc];
    const auto sr = [](unsigned r) { return r < ScalarRegisters; };
    const auto vr = [](unsigned r) { return r < VectorRegisters; };
    const auto sp = [](unsigned r) { return r < ScalarRegisters - 1; };
    const auto sd = [&](unsigned r) { return s.scalar_defined[r]; };
    const auto vd = [&](unsigned r, Mask lanes) { return (s.vector_defined[r] & lanes) == lanes; };
    const auto next = [&] {
        ++s.pc;
        return Status::Advanced;
    };
    const auto target = [&] {
        s.pc = static_cast<std::size_t>(i.imm);
        return Status::Advanced;
    };
    const Mask active = s.exec;
    switch (i.op) {
    case Op::SImm:
        if (!sr(i.dst))
            return Status::InvalidProgram;
        s.SetScalar(i.dst, static_cast<Word>(i.imm));
        return next();
    case Op::VImm:
    case Op::LaneId:
        if (!vr(i.dst))
            return Status::InvalidProgram;
        for (unsigned l = 0; l < Width; ++l)
            if (active & LaneBit(l))
                s.SetVector(i.dst, l, i.op == Op::LaneId ? l : static_cast<Word>(i.imm));
        return next();
    case Op::SAdd: {
        if (!sr(i.dst) || !sr(i.a) || !sr(i.b))
            return Status::InvalidProgram;
        if (!sd(i.a) || !sd(i.b))
            return Status::UndefinedInput;
        const Mask sum = Mask{s.sgpr[i.a]} + s.sgpr[i.b];
        s.SetScalar(i.dst, static_cast<Word>(sum));
        s.scc = (sum >> 32) != 0;
        s.scc_defined = true;
        return next();
    }
    case Op::VShiftLeft: {
        // a = value VGPR, b = shift source kind (0 immediate, 1 scalar, 2 vector)
        if (!vr(i.dst) || !vr(i.a) || i.b > 2 ||
            (i.b == 1 && i.imm >= ScalarRegisters) ||
            (i.b == 2 && i.imm >= VectorRegisters) || (i.b == 0 && i.imm > 0xffffffffu))
            return Status::InvalidProgram;
        if (!vd(i.a, active) ||
            (active && i.b == 1 && !sd(static_cast<unsigned>(i.imm))) ||
            (i.b == 2 && !vd(static_cast<unsigned>(i.imm), active)))
            return Status::UndefinedInput;
        for (unsigned l = 0; l < Width; ++l) {
            if (!(active & LaneBit(l))) continue;
            const Word shift = i.b == 0 ? static_cast<Word>(i.imm) :
                               i.b == 1 ? s.sgpr[i.imm] : s.vgpr[i.imm][l];
            s.SetVector(i.dst, l, s.vgpr[i.a][l] << (shift & 31u));
        }
        return next();
    }
    case Op::VAddCarry:
    case Op::VAdd: {
        if (!vr(i.dst) || !vr(i.a) || !vr(i.b))
            return Status::InvalidProgram;
        if (!vd(i.a, active) || !vd(i.b, active))
            return Status::UndefinedInput;
        // Snapshot all active source lanes before any destination update.
        std::array<Word, Width> result{};
        Mask carry = 0;
        for (unsigned l = 0; l < Width; ++l) {
            if (active & LaneBit(l)) {
                result[l] = s.vgpr[i.a][l] + s.vgpr[i.b][l];
                if (result[l] < s.vgpr[i.a][l]) carry |= LaneBit(l);
            }
        }
        if (i.op == Op::VAddCarry) {
            s.vcc = carry;
            s.vcc_defined = 3;
        }
        for (unsigned l = 0; l < Width; ++l)
            if (active & LaneBit(l))
                s.SetVector(i.dst, l, result[l]);
        return next();
    }
    case Op::VCmpEq: {
        if (!vr(i.a) || !vr(i.b))
            return Status::InvalidProgram;
        if (!vd(i.a, active) || !vd(i.b, active))
            return Status::UndefinedInput;
        // Explicit predicate-mask operation: inactive lanes are excluded.
        Mask result{};
        for (unsigned l = 0; l < Width; ++l)
            if ((active & LaneBit(l)) && s.vgpr[i.a][l] == s.vgpr[i.b][l])
                result |= LaneBit(l);
        s.vcc = result;
        s.vcc_defined = 3;
        return next();
    }
    case Op::SetExec:
        s.exec = i.imm & s.valid;
        return next();
    case Op::AndExecVcc:
        if (s.vcc_defined != 3)
            return Status::UndefinedInput;
        s.exec &= s.vcc;
        return next();
    case Op::SaveExec:
        if (!sp(i.dst))
            return Status::InvalidProgram;
        s.SetScalar(i.dst, static_cast<Word>(s.exec));
        s.SetScalar(i.dst + 1, static_cast<Word>(s.exec >> 32));
        return next();
    case Op::RestoreExec:
        if (!sp(i.a))
            return Status::InvalidProgram;
        if (!sd(i.a) || !sd(i.a + 1))
            return Status::UndefinedInput;
        s.exec = (Mask{s.sgpr[i.a]} | (Mask{s.sgpr[i.a + 1]} << 32)) & s.valid;
        return next();
    case Op::ReadLane:
    case Op::ReadFirstLane: {
        if (!sr(i.dst) || !vr(i.a) || (i.op == Op::ReadLane && !sr(i.b)))
            return Status::InvalidProgram;
        if (i.op == Op::ReadLane && !sd(i.b))
            return Status::UndefinedInput;
        const unsigned first = active ? static_cast<unsigned>(std::countr_zero(active)) : 0u;
        const unsigned l = i.op == Op::ReadLane ? s.sgpr[i.b] & 63u : first;
        if (!(s.valid & LaneBit(l)) || !vd(i.a, LaneBit(l)))
            return Status::UndefinedInput;
        s.SetScalar(i.dst, s.vgpr[i.a][l]);
        return next();
    }
    case Op::WriteLane: {
        if (!vr(i.dst) || !sr(i.a) || !sr(i.b))
            return Status::InvalidProgram;
        if (!sd(i.a) || !sd(i.b))
            return Status::UndefinedInput;
        const unsigned l = s.sgpr[i.b] & 63u;
        if (!(s.valid & LaneBit(l)))
            return Status::UndefinedInput;
        // Scalar-sourced write bypasses EXEC; unrelated lanes are untouched.
        s.SetVector(i.dst, l, s.sgpr[i.a]);
        return next();
    }
    case Op::Nop:
        return next();
    case Op::SMove:
        if (!sr(i.dst) || !sr(i.a))
            return Status::InvalidProgram;
        if (!sd(i.a))
            return Status::UndefinedInput;
        s.SetScalar(i.dst, s.sgpr[i.a]);
        return next();
    case Op::SMovePair: {
        if (!sp(i.dst) || !sp(i.a))
            return Status::InvalidProgram;
        if (!sd(i.a) || !sd(i.a + 1))
            return Status::UndefinedInput;
        const Word lo = s.sgpr[i.a], hi = s.sgpr[i.a + 1];
        s.SetScalar(i.dst, lo);
        s.SetScalar(i.dst + 1, hi);
        return next();
    }
    case Op::VMove: {
        if (!vr(i.dst) || i.b > 1 || (i.b ? !sr(i.a) : !vr(i.a)))
            return Status::InvalidProgram;
        if (i.b ? (active != 0 && !sd(i.a)) : !vd(i.a, active))
            return Status::UndefinedInput;
        for (unsigned l = 0; l < Width; ++l) {
            if (active & LaneBit(l)) {
                s.SetVector(i.dst, l, i.b ? s.sgpr[i.a] : s.vgpr[i.a][l]);
            }
        }
        return next();
    }
    case Op::MoveMaskWord: {
        // dst 0/1 = VCC low/high; dst 2/3 = EXEC low/high.
        // b 0 = SGPR source, b 1 = immediate.
        if (i.dst > 3 || i.b > 1 || (!i.b && !sr(i.a)))
            return Status::InvalidProgram;
        if (!i.b && !sd(i.a))
            return Status::UndefinedInput;
        const Word word = i.b ? static_cast<Word>(i.imm) : s.sgpr[i.a];
        const unsigned shift = (i.dst & 1u) * 32u;
        const Mask keep = ~(Mask{0xffffffffu} << shift);
        if (i.dst < 2) {
            s.vcc = (s.vcc & keep) | (Mask{word} << shift);
            s.vcc_defined |= 1u << i.dst;
        } else {
            s.exec = ((s.exec & keep) | (Mask{word} << shift)) & s.valid;
        }
        return next();
    }
    case Op::SaveExecAnd:
    case Op::SaveExecOrNot: {
        if (!sp(i.dst) || !sp(i.a))
            return Status::InvalidProgram;
        if (!sd(i.a) || !sd(i.a + 1))
            return Status::UndefinedInput;
        const Mask source = Mask{s.sgpr[i.a]} | (Mask{s.sgpr[i.a + 1]} << 32);
        const Mask result = i.op == Op::SaveExecAnd ? source & active : source | ~active;
        s.SetScalar(i.dst, static_cast<Word>(active));
        s.SetScalar(i.dst + 1, static_cast<Word>(active >> 32));
        s.exec = result & s.valid;
        s.scc = s.exec != 0;
        s.scc_defined = true;
        return next();
    }
    case Op::Branch:
    case Op::BranchExecZero:
    case Op::BranchExecNonzero:
    case Op::BranchScc:
    case Op::BranchSccZero:
    case Op::BranchVccZero:
    case Op::BranchVccNonzero:
        if (i.imm >= code.size())
            return Status::InvalidProgram;
        if ((i.op == Op::BranchScc || i.op == Op::BranchSccZero) && !s.scc_defined)
            return Status::UndefinedInput;
        if ((i.op == Op::BranchVccZero || i.op == Op::BranchVccNonzero) && s.vcc_defined != 3)
            return Status::UndefinedInput;
        if (i.op == Op::Branch || (i.op == Op::BranchExecZero && !active) ||
            (i.op == Op::BranchExecNonzero && active) || (i.op == Op::BranchScc && s.scc) ||
            (i.op == Op::BranchSccZero && !s.scc) || (i.op == Op::BranchVccZero && !s.vcc) ||
            (i.op == Op::BranchVccNonzero && s.vcc))
            return target();
        return next();
    case Op::Export: {
        // dst = raw target, a = component enable bits, b = DONE,
        // low 32 bits of imm = four packed source VGPR numbers.
        if (i.dst >= ExportTargets || i.a > 15 || i.b > 1 || (i.imm >> 32) != 0)
            return Status::InvalidProgram;
        for (unsigned c = 0; c < 4; ++c) {
            const unsigned reg = static_cast<Word>(i.imm >> (c * 8)) & 255u;
            if ((i.a & (1u << c)) && !vd(reg, active))
                return Status::UndefinedInput;
        }
        for (unsigned c = 0; c < 4; ++c) {
            if (!(i.a & (1u << c)))
                continue;
            const unsigned reg = static_cast<Word>(i.imm >> (c * 8)) & 255u;
            const unsigned component = i.dst * 4 + c;
            for (unsigned lane = 0; lane < Width; ++lane) {
                if (active & LaneBit(lane))
                    s.exports[component][lane] = s.vgpr[reg][lane];
            }
            s.export_defined[component] |= active;
        }
        s.export_done |= i.b != 0;
        return next();
    }
    case Op::BufferRead32:
    case Op::BufferWrite32:
    case Op::LdsRead32:
    case Op::LdsWrite32:
    case Op::LdsAtomicAdd32:
    case Op::Barrier:
        // These operations require workgroup state.
        return Status::InvalidProgram;
    case Op::Halt:
        s.halted = true;
        return Status::Halted;
    }
    return Status::InvalidProgram;
}

inline Status Run(WaveState& state, std::span<const Instruction> code, std::size_t budget) {
    if (state.halted)
        return Status::Halted;
    while (budget--) {
        const auto status = Step(state, code);
        if (status != Status::Advanced)
            return status;
    }
    return Status::BudgetExhausted;
}
} // namespace Shader::Virtual
