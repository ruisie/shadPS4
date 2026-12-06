// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <map>
#include "shader_recompiler/virtual_wave_gpu_abi.h"

namespace Shader::Virtual {

struct ScalarMemorySnapshot {
    Mask address;
    std::vector<Word> words;

    Gpu::RawBinding Binding(Word first) const {
        return {{static_cast<Word>(address), static_cast<Word>(address >> 32), 0, 0},
                first, static_cast<Word>(words.size()), 0, ResourceKind::ScalarMemory};
    }
};

struct ResourcePrologue {
    std::array<Word, ScalarRegisters> sgpr;
    std::array<bool, ScalarRegisters> defined;
    std::array<std::optional<std::array<Word, 4>>, ScalarRegisters / 4> scalar_buffers{};
    std::vector<ScalarMemorySnapshot> memory;

    template <std::size_t N>
    static std::optional<std::array<Word, N>> ReadRegisters(
        const std::array<Word, ScalarRegisters>& sgpr,
        const std::array<bool, ScalarRegisters>& defined, Word base) {
        if (base > ScalarRegisters || N > ScalarRegisters - base ||
            !std::all_of(defined.begin() + base, defined.begin() + base + N,
                         [](bool value) { return value; }))
            return std::nullopt;
        std::array<Word, N> result;
        std::copy_n(sgpr.begin() + base, N, result.begin());
        return result;
    }

    template <std::size_t N>
    std::optional<std::array<Word, N>> Descriptor(Word base) const {
        if constexpr (N == 4) {
            if (base < ScalarRegisters && base % 4 == 0 && scalar_buffers[base / 4])
                return scalar_buffers[base / 4];
        }
        return ReadRegisters<N>(sgpr, defined, base);
    }
};

inline bool ExecutesUniformPrologueInstruction(const Instruction& inst, std::size_t pc) {
    const auto scalar_kind = [](Word kind, Word value) {
        return kind <= static_cast<Word>(OperandKind::Scalar) ||
               (kind == static_cast<Word>(OperandKind::MaskWord) && (value == 4 || value == 5));
    };
    switch (inst.op) {
    case Op::SImm:
    case Op::SAdd:
    case Op::SMove:
    case Op::SMovePair:
    case Op::Nop:
        return true;
    case Op::Branch:
    case Op::BranchScc:
    case Op::BranchSccZero:
        return inst.imm > pc;
    case Op::ScalarAlu:
        if (inst.dst >= ScalarRegisters)
            return false;
        [[fallthrough]];
    case Op::ScalarCompare:
        return scalar_kind((inst.imm >> 8) & 3u, inst.a) &&
               scalar_kind((inst.imm >> 10) & 3u, inst.b);
    case Op::SpecialMove:
        return inst.dst == 132 && inst.b <= static_cast<Word>(OperandKind::Scalar);
    case Op::MaskAlu:
        return inst.imm <= static_cast<Mask>(MaskFunction::Select) && inst.dst < ScalarRegisters &&
               (inst.a < ScalarRegisters || inst.a == 130 || inst.a == 131) &&
               (inst.b < ScalarRegisters || inst.b == 130 || inst.b == 131);
    default:
        return false;
    }
}

inline bool ResolveScalarBufferPrologueRead(const WaveState& wave, const Instruction& inst,
                                            const std::array<Word, 4>& descriptor,
                                            ScalarRead& read) {
    const Word width = inst.imm & 31u;
    const bool reg_offset = inst.imm & 32u;
    if (inst.imm >= 64 || !std::has_single_bit(width) || width > 16 ||
        inst.dst > ScalarRegisters - width ||
        (reg_offset && (inst.a >= ScalarRegisters || !wave.scalar_defined[inst.a])) ||
        (descriptor[1] >> 16) || (descriptor[3] & ((1u << 23) | (3u << 30))))
        return false;
    const Mask base = descriptor[0] | (Mask{descriptor[1] & 255u} << 32);
    const Mask offset = reg_offset ? wave.sgpr[inst.a] : Mask{inst.a} * sizeof(Word);
    const Mask size = width * sizeof(Word);
    if (!base || (base & 3) || (offset & 3) || offset > descriptor[2] ||
        size > descriptor[2] - offset || offset + size > BufferAddressLimit - base)
        return false;
    read = {base + offset, width};
    return true;
}

// Evaluate only the invocation-independent portion of the shader.
// The GPU replays the original code against the captured guest addresses.
template <typename ReadMemory>
std::optional<ResourcePrologue> DiscoverResourcePrologue(std::span<const Instruction> code,
                                                        std::span<const Word> user_data,
                                                        ReadMemory read_memory) {
    if (user_data.size() > ScalarRegisters)
        return std::nullopt;
    WaveState wave{1};
    for (Word s = 0; s < user_data.size(); ++s)
        wave.SetScalar(s, user_data[s]);
    ResourcePrologue result{};
    std::map<Mask, Word> captured;
    Word reads = 0;
    while (wave.pc < code.size()) {
        const auto& inst = code[wave.pc];
        if (inst.op != Op::ScalarMemoryRead && inst.op != Op::ScalarBufferRead) {
            if (inst.op == Op::VImm || inst.op == Op::VMove || inst.op == Op::LaneId ||
                inst.op == Op::VectorAlu || inst.op == Op::VectorCompare ||
                inst.op == Op::GdsAccess32 || inst.op == Op::DppAlu || inst.op == Op::SdwaAlu ||
                (inst.op == Op::SpecialMove && inst.dst >= 256)) {
                ++wave.pc;
                continue;
            }
            if (!ExecutesUniformPrologueInstruction(inst, wave.pc) ||
                Step(wave, code) != Status::Advanced)
                break;
            continue;
        }
        ScalarRead read;
        if (inst.op == Op::ScalarMemoryRead) {
            if (ResolveScalarRead(wave, inst, read) != Status::Advanced)
                break;
        } else {
            const auto descriptor = ResourcePrologue::ReadRegisters<4>(
                wave.sgpr, wave.scalar_defined, inst.b);
            if (!descriptor || inst.b % 4 ||
                !ResolveScalarBufferPrologueRead(wave, inst, *descriptor, read))
                break;
            auto& bound = result.scalar_buffers[inst.b / 4];
            if (bound && *bound != *descriptor)
                return std::nullopt;
            bound = descriptor;
        }
        if (++reads > Gpu::MaxRawBuffers)
            return std::nullopt;
        std::array<Word, 16> words;
        const auto requested = std::span{words}.first(read.width);
        if (!read_memory(read.address, requested))
            return std::nullopt;
        for (Word i = 0; i < read.width; ++i) {
            const auto [it, inserted] = captured.try_emplace(read.address + i * sizeof(Word),
                                                            words[i]);
            if (!inserted && it->second != words[i])
                return std::nullopt;
            wave.SetScalar(inst.dst + i, words[i]);
        }
        ++wave.pc;
    }
    result.sgpr = wave.sgpr;
    result.defined = wave.scalar_defined;
    for (const auto& [address, value] : captured) {
        if (result.memory.empty() ||
            result.memory.back().address + result.memory.back().words.size() * sizeof(Word) !=
                address)
            result.memory.push_back({address, {}});
        result.memory.back().words.push_back(value);
    }
    return result;
}

} // namespace Shader::Virtual
