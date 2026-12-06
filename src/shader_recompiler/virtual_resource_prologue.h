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
    struct BufferBinding {
        Word sgpr;
        std::array<Word, 4> descriptor;
        bool written;
    };

    std::array<Word, ScalarRegisters> sgpr;
    std::array<bool, ScalarRegisters> defined;
    std::vector<BufferBinding> buffers;
    std::vector<ScalarMemorySnapshot> memory;
    bool reached_end{};

    bool CaptureBuffer(const BufferBinding& binding) {
        const auto existing = std::ranges::find_if(buffers, [&](const BufferBinding& candidate) {
            return candidate.sgpr == binding.sgpr && candidate.descriptor == binding.descriptor;
        });
        if (existing != buffers.end()) {
            existing->written |= binding.written;
            return true;
        }
        if (buffers.size() == Gpu::MaxRawBuffers)
            return false;
        buffers.push_back(binding);
        return true;
    }

    bool CompleteBuffers(Word mask, Word write_mask) {
        if (reached_end)
            return true;
        for (auto& binding : buffers) {
            binding.written |= (write_mask & (1u << (binding.sgpr / 4))) != 0;
            mask &= ~(1u << (binding.sgpr / 4));
        }
        while (mask) {
            const Word slot = std::countr_zero(mask);
            const auto descriptor = ReadRegisters<4>(sgpr, defined, slot * 4);
            if (!descriptor ||
                !CaptureBuffer({slot * 4, *descriptor, (write_mask & (1u << slot)) != 0}))
                return false;
            mask &= mask - 1;
        }
        return true;
    }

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
        return ReadRegisters<N>(sgpr, defined, base);
    }
};

inline bool UsesRawBuffer(Op op) {
    return op == Op::ScalarBufferRead || op == Op::BufferTransfer || op == Op::BufferRead32 ||
           op == Op::BufferWrite32 || op == Op::BufferAtomic32 || op == Op::BufferAtomic64;
}

inline bool SkipsInvocationEffects(Op op) {
    switch (op) {
    case Op::VImm:
    case Op::VMove:
    case Op::LaneId:
    case Op::VectorAlu:
    case Op::VectorCompare:
    case Op::FloatAlu:
    case Op::FloatCompare:
    case Op::FloatFma:
    case Op::Float16Alu:
    case Op::Float64Alu:
    case Op::Float64Convert:
    case Op::Float64Fma:
    case Op::GdsAccess32:
    case Op::DppAlu:
    case Op::SdwaAlu:
        return true;
    default:
        return false;
    }
}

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
        if (inst.op == Op::Halt) {
            result.reached_end = true;
            break;
        }
        std::optional<std::array<Word, 4>> buffer;
        if (UsesRawBuffer(inst.op)) {
            buffer = ResourcePrologue::ReadRegisters<4>(wave.sgpr, wave.scalar_defined, inst.b);
            if (!buffer || inst.b % 4)
                break;
            const bool written = inst.op == Op::BufferWrite32 || inst.op == Op::BufferAtomic32 ||
                                 inst.op == Op::BufferAtomic64 ||
                                 (inst.op == Op::BufferTransfer && (inst.imm & 32768u));
            if (!result.CaptureBuffer({inst.b, *buffer, written}))
                return std::nullopt;
            if (inst.op != Op::ScalarBufferRead) {
                ++wave.pc;
                continue;
            }
        }
        if (inst.op != Op::ScalarMemoryRead && inst.op != Op::ScalarBufferRead) {
            if (SkipsInvocationEffects(inst.op) ||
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
            if (!ResolveScalarBufferPrologueRead(wave, inst, *buffer, read))
                break;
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
