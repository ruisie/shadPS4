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
    bool vcc_defined{};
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
    case Op::VAdd: {
        if (!vr(i.dst) || !vr(i.a) || !vr(i.b))
            return Status::InvalidProgram;
        if (!vd(i.a, active) || !vd(i.b, active))
            return Status::UndefinedInput;
        // Snapshot all active source lanes before any destination update.
        std::array<Word, Width> result{};
        for (unsigned l = 0; l < Width; ++l)
            if (active & LaneBit(l))
                result[l] = s.vgpr[i.a][l] + s.vgpr[i.b][l];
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
        s.vcc_defined = true;
        return next();
    }
    case Op::SetExec:
        s.exec = i.imm & s.valid;
        return next();
    case Op::AndExecVcc:
        if (!s.vcc_defined)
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
    case Op::Branch:
    case Op::BranchExecZero:
    case Op::BranchScc:
        if (i.imm >= code.size())
            return Status::InvalidProgram;
        if (i.op == Op::BranchScc && !s.scc_defined)
            return Status::UndefinedInput;
        if (i.op == Op::Branch || (i.op == Op::BranchExecZero && !active) ||
            (i.op == Op::BranchScc && s.scc))
            return target();
        return next();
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
