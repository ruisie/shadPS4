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
    std::vector<ScalarMemorySnapshot> memory;

    template <std::size_t N>
    std::optional<std::array<Word, N>> Descriptor(Word base) const {
        if (base > sgpr.size() || N > sgpr.size() - base ||
            !std::all_of(defined.begin() + base, defined.begin() + base + N,
                         [](bool value) { return value; }))
            return std::nullopt;
        std::array<Word, N> result;
        std::copy_n(sgpr.begin() + base, N, result.begin());
        return result;
    }
};

inline bool ExecutesUniformPrologueInstruction(const Instruction& inst) {
    switch (inst.op) {
    case Op::SImm:
    case Op::SAdd:
    case Op::SMove:
    case Op::SMovePair:
    case Op::Nop:
        return true;
    case Op::ScalarAlu:
        if (inst.dst >= ScalarRegisters)
            return false;
        [[fallthrough]];
    case Op::ScalarCompare:
        return ((inst.imm >> 8) & 3u) <= static_cast<Word>(OperandKind::Scalar) &&
               ((inst.imm >> 10) & 3u) <= static_cast<Word>(OperandKind::Scalar);
    case Op::SpecialMove:
        return inst.dst == 132 && inst.b <= static_cast<Word>(OperandKind::Scalar);
    case Op::MaskAlu:
        return inst.imm == static_cast<Mask>(MaskFunction::Move) && inst.dst < ScalarRegisters &&
               inst.a < ScalarRegisters && inst.b < ScalarRegisters;
    default:
        return false;
    }
}

// Evaluate only the straight-line, invocation-independent portion of the shader.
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
    std::map<Mask, Word> captured;
    Word reads = 0;
    while (wave.pc < code.size()) {
        const auto& inst = code[wave.pc];
        if (inst.op != Op::ScalarMemoryRead) {
            if (inst.op == Op::VImm || inst.op == Op::VMove || inst.op == Op::LaneId ||
                (inst.op == Op::SpecialMove && inst.dst >= 256)) {
                ++wave.pc;
                continue;
            }
            if (!ExecutesUniformPrologueInstruction(inst) || Step(wave, code) != Status::Advanced)
                break;
            continue;
        }
        ScalarRead read;
        if (ResolveScalarRead(wave, inst, read) != Status::Advanced)
            break;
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
    ResourcePrologue result{wave.sgpr, wave.scalar_defined, {}};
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
