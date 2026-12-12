// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <map>
#include <utility>
#include "shader_recompiler/virtual_compute_inputs.h"
#include "shader_recompiler/virtual_wave_gpu_abi.h"

namespace Shader::Virtual {

struct ScalarMemorySnapshot {
    Mask address;
    std::vector<Word> words;

    bool operator==(const ScalarMemorySnapshot&) const = default;

    Gpu::RawBinding Binding(Word first) const {
        return {{static_cast<Word>(address), static_cast<Word>(address >> 32), 0, 0},
                first, static_cast<Word>(words.size()), 0, ResourceKind::ScalarMemory};
    }
};

inline bool CaptureScalarWords(std::map<Mask, Word>& captured, Mask address,
                               std::span<const Word> words) {
    if (address % sizeof(Word) || address >= BufferAddressLimit ||
        words.size() > (BufferAddressLimit - address) / sizeof(Word))
        return false;
    // Preflight the whole interval: an overlapping inconsistent read must not
    // leave a partially inserted snapshot behind.
    auto current = address;
    for (const auto value : words) {
        const auto entry = captured.find(current);
        if (entry != captured.end() && entry->second != value)
            return false;
        current += sizeof(Word);
    }
    for (const auto value : words) {
        captured.try_emplace(address, value);
        address += sizeof(Word);
    }
    return true;
}

inline bool ReadCapturedScalarWords(const std::map<Mask, Word>& captured, Mask address,
                                    std::span<Word> words) {
    if (address % sizeof(Word) || address >= BufferAddressLimit ||
        words.size() > (BufferAddressLimit - address) / sizeof(Word))
        return false;
    // Preflight before writing caller memory. A miss must leave all output unchanged.
    auto it = captured.lower_bound(address);
    const auto first = it;
    auto cursor = address;
    for (std::size_t i = 0; i < words.size(); ++i) {
        if (it == captured.end() || it->first != cursor)
            return false;
        ++it;
        cursor += sizeof(Word);
    }
    it = first;
    for (auto& word : words) {
        if (it == captured.end() || it->first != address)
            return false;
        word = it->second;
        ++it;
        address += sizeof(Word);
    }
    return true;
}

inline std::vector<ScalarMemorySnapshot> PackScalarSnapshots(const std::map<Mask, Word>& captured) {
    std::vector<ScalarMemorySnapshot> memory;
    for (const auto& [address, value] : captured) {
        if (memory.empty() ||
            memory.back().address + memory.back().words.size() * sizeof(Word) != address)
            memory.push_back({address, {}});
        memory.back().words.push_back(value);
    }
    return memory;
}

struct ResourcePrologue {
    struct BufferBinding {
        Word sgpr;
        std::array<Word, 4> descriptor;
        bool written;
        bool operator==(const BufferBinding&) const = default;
    };

    struct ImageBinding {
        Word sgpr;
        std::array<Word, 8> descriptor;
        bool written{};
        bool atomic{};
        bool operator==(const ImageBinding&) const = default;
    };

    std::array<Word, ScalarRegisters> sgpr;
    std::array<bool, ScalarRegisters> defined;
    std::vector<ImageBinding> images;
    std::vector<BufferBinding> buffers;
    std::vector<ScalarMemorySnapshot> memory;
    bool reached_end{};

    // An independently prepared invocation may reuse a mutable backing
    // only when it describes exactly the same physical resources and
    // access permissions. User registers, PCs and completion flags are
    // deliberately not part of the identity: each record executes with
    // its own Wave64 state and resource-fault context.
    bool SameResourceSnapshot(const ResourcePrologue& other) const {
        return std::ranges::is_permutation(buffers, other.buffers) &&
               std::ranges::is_permutation(images, other.images) &&
               memory == other.memory;
    }

    std::size_t BindingCount() const {
        return buffers.size() + images.size() * 2 + memory.size();
    }

    bool HasCapacity(std::size_t count) const {
        return BindingCount() <= Gpu::MaxRawBuffers &&
               count <= Gpu::MaxRawBuffers - BindingCount();
    }

    static bool ValidSlot(Word sgpr, Word width) {
        return sgpr % 4 == 0 && sgpr <= ScalarRegisters - width;
    }

    bool CaptureBuffer(const BufferBinding& binding) {
        if (!ValidSlot(binding.sgpr, 4))
            return false;
        if (IsNullBufferDescriptor(binding.descriptor))
            return true;
        const auto existing = std::ranges::find_if(buffers, [&](const BufferBinding& candidate) {
            return candidate.sgpr == binding.sgpr && candidate.descriptor == binding.descriptor;
        });
        if (existing != buffers.end()) {
            existing->written |= binding.written;
            return true;
        }
        if (!HasCapacity(1))
            return false;
        buffers.push_back(binding);
        return true;
    }

    bool CaptureBindings(const ResourcePrologue& other, bool allow_image_variants) {
        // Never retain a partial union after an admission failure.
        auto next = *this;
        for (const auto& image : other.images)
            if (!next.CaptureImage(image, allow_image_variants))
                return false;
        for (const auto& buffer : other.buffers)
            if (!next.CaptureBuffer(buffer))
                return false;
        *this = std::move(next);
        return true;
    }

    bool SetMemory(std::vector<ScalarMemorySnapshot> snapshots) {
        if (buffers.size() + images.size() * 2 > Gpu::MaxRawBuffers ||
            snapshots.size() > Gpu::MaxRawBuffers - buffers.size() - images.size() * 2)
            return false;
        memory = std::move(snapshots);
        return true;
    }

    bool MergeMemory(const ResourcePrologue& other) {
        std::map<Mask, Word> words;
        for (const auto* list : {&std::as_const(memory), &other.memory})
            for (const auto& entry : *list)
                if (!CaptureScalarWords(words, entry.address, entry.words))
                    return false;
        return SetMemory(PackScalarSnapshots(words));
    }

    bool Merge(const ResourcePrologue& other, bool allow_image_variants) {
        auto next = *this;
        // The merged scalar intervals can shrink in number. Merge first
        // so that contiguous captures do not artificially consume slots.
        if (!next.MergeMemory(other) || !next.CaptureBindings(other, allow_image_variants))
            return false;
        *this = std::move(next);
        return true;
    }

    bool CompleteBuffers(Word mask, Word write_mask) {
        if (reached_end)
            return true;
        // Known variants retain their observed access mode. The same SGPR
        // slot can be loaded from one descriptor and stored to another.
        for (const auto& binding : buffers)
            mask &= ~(1u << (binding.sgpr / 4));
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

    bool CaptureImage(const ImageBinding& binding, bool allow_variants) {
        if (!ValidSlot(binding.sgpr, 8))
            return false;
        if (IsNullImageDescriptor(binding.descriptor))
            return !binding.written && !binding.atomic;
        for (auto& image : images) {
            if (image.sgpr != binding.sgpr)
                continue;
            if (image.descriptor == binding.descriptor) {
                image.written |= binding.written || binding.atomic;
                image.atomic |= binding.atomic;
                return true;
            }
            if (!allow_variants)
                return false;
        }
        if (!HasCapacity(2))
            return false;
        images.push_back(binding);
        images.back().written |= binding.atomic;
        return true;
    }

    bool CompleteImages(Word mask) {
        if (reached_end)
            return true;
        for (const auto& binding : images)
            mask &= ~(1u << (binding.sgpr / 4));
        while (mask) {
            const Word slot = std::countr_zero(mask);
            const auto descriptor = ReadRegisters<8>(sgpr, defined, slot * 4);
            if (!descriptor || !CaptureImage({slot * 4, *descriptor}, true))
                return false;
            mask &= mask - 1;
        }
        return true;
    }
};

inline bool UsesRawBuffer(Op op) {
    return op == Op::ScalarBufferRead || op == Op::BufferTransfer || op == Op::BufferRead32 ||
           op == Op::FormattedBufferRead ||
           op == Op::BufferWrite32 || op == Op::BufferAtomic32 || op == Op::BufferAtomic64;
}

inline bool WritesRawBuffer(const Instruction& inst) {
    return inst.op == Op::BufferWrite32 || inst.op == Op::BufferAtomic32 ||
           inst.op == Op::BufferAtomic64 ||
           ((inst.op == Op::BufferTransfer || inst.op == Op::FormattedBufferRead) &&
            (inst.imm & BufferTransferStore));
}

template <typename ReadMemory>
bool CaptureResourceFault(ResourcePrologue& capture, std::span<const Instruction> code,
                          std::span<const Word> fault, ReadMemory&& read_memory) {
    if (fault.size() != Gpu::WaveWords || fault[Gpu::Pc] >= code.size())
        return false;
    const auto& inst = code[fault[Gpu::Pc]];
    std::array<Word, ScalarRegisters> sgpr;
    std::array<bool, ScalarRegisters> defined;
    std::ranges::copy(fault.subspan(Gpu::Sgpr, ScalarRegisters), sgpr.begin());
    std::ranges::transform(fault.subspan(Gpu::SgprDefined, ScalarRegisters), defined.begin(),
                           [](Word value) { return value != 0; });
    if (UsesRawBuffer(inst.op)) {
        const auto descriptor = ResourcePrologue::ReadRegisters<4>(sgpr, defined, inst.b);
        if (!descriptor || inst.b % 4 || IsNullBufferDescriptor(*descriptor))
            return false;
        const bool written = WritesRawBuffer(inst);
        const auto existing = std::ranges::find_if(capture.buffers, [&](const auto& binding) {
            return binding.sgpr == inst.b && binding.descriptor == *descriptor;
        });
        if (existing != capture.buffers.end()) {
            if (!written || existing->written)
                return false;
            existing->written = true;
            return true;
        }
        return capture.CaptureBuffer({inst.b, *descriptor, written});
    }
    if (inst.op == Op::ImageLoad2D || inst.op == Op::ImageStore2D || inst.op == Op::ImageAtomic2D) {
        const auto descriptor = ResourcePrologue::ReadRegisters<8>(sgpr, defined, inst.b);
        if (!descriptor || inst.b % 4 || IsNullImageDescriptor(*descriptor))
            return false;
        const auto existing = std::ranges::find_if(capture.images, [&](const auto& binding) {
            return binding.sgpr == inst.b && binding.descriptor == *descriptor;
        });
        const bool written = inst.op != Op::ImageLoad2D;
        const bool atomic = inst.op == Op::ImageAtomic2D;
        if (existing != capture.images.end()) {
            if ((!written || existing->written) && (!atomic || existing->atomic))
                return false;
            existing->written |= written;
            existing->atomic |= atomic;
            return true;
        }
        return capture.CaptureImage({inst.b, *descriptor, written, atomic}, true);
    }
    if (inst.op != Op::ScalarMemoryRead)
        return false;
    ScalarRead read;
    if (ResolveScalarRead(sgpr, defined, inst, read) != Status::Advanced)
        return false;
    std::map<Mask, Word> words;
    for (const auto& memory : capture.memory)
        if (!CaptureScalarWords(words, memory.address, memory.words))
            return false;
    std::array<Word, 16> data;
    const auto requested = std::span{data}.first(read.width);
    if (ReadCapturedScalarWords(words, read.address, requested) ||
        !read_memory(read.address, requested) ||
        !CaptureScalarWords(words, read.address, requested))
        return false;
    return capture.SetMemory(PackScalarSnapshots(words));
}

inline bool SkipsInvocationEffects(Op op) {
    switch (op) {
    case Op::VImm:
    case Op::VMove:
    case Op::LaneId:
    case Op::VectorAlu:
    case Op::VectorMaskAlu:
    case Op::VectorQuadSad:
    case Op::Half16Alu:
    case Op::MixedFloatAlu:
    case Op::VectorCompare:
    case Op::FloatAlu:
    case Op::FloatCompare:
    case Op::FloatFma:
    case Op::Float32Divide:
    case Op::Float16Alu:
    case Op::PackedFloat16Alu:
    case Op::PackedInteger16Alu:
    case Op::Float64Alu:
    case Op::Float64Convert:
    case Op::Float64Fma:
    case Op::GdsAccess32:
    case Op::GdsAccess64:
    case Op::DppAlu:
    case Op::SdwaAlu:
        return true;
    default:
        return false;
    }
}

inline bool ExecutesUniformPrologueInstruction(const Instruction& inst) {
    const auto scalar_kind = [](Word kind, Word value) {
        return kind <= static_cast<Word>(OperandKind::Scalar) ||
               (kind == static_cast<Word>(OperandKind::MaskWord) && (value == 4 || value == 5));
    };
    switch (inst.op) {
    case Op::SImm:
    case Op::CheckSgprPair:
    case Op::ScalarPcImmediate:
    case Op::ScalarIndirectPc:
    case Op::SAdd:
    case Op::SMove:
    case Op::SMovePair:
    case Op::Nop:
        return true;
    case Op::Branch:
    case Op::BranchScc:
    case Op::BranchSccZero:
        return true;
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

// With prepared inputs, use the actual Wave64 masks and stop at effects that
// can change guest resources. The shader still runs on the normal replay path.
template <typename ReadMemory>
std::optional<ResourcePrologue> DiscoverResourcePrologue(std::span<const Instruction> code,
                                                        std::span<const Word> user_data,
                                                        ReadMemory read_memory,
                                                        bool allow_image_variants = false,
                                                        const WaveState* prepared = nullptr) {
    if (user_data.size() > ScalarRegisters)
        return std::nullopt;
    WaveState wave = prepared ? *prepared : WaveState{1};
    for (Word s = 0; s < user_data.size(); ++s)
        wave.SetScalar(s, user_data[s]);
    ResourcePrologue result{};
    std::map<Mask, Word> captured;
    Word reads = 0;
    constexpr Word instruction_budget = 65536;
    for (Word step = 0; step < instruction_budget && wave.pc < code.size(); ++step) {
        const auto& inst = code[wave.pc];
        if (inst.op == Op::Halt) {
            result.reached_end = true;
            break;
        }
        if (prepared && !wave.exec &&
            ((UsesRawBuffer(inst.op) && inst.op != Op::ScalarBufferRead) ||
             inst.op == Op::ImageLoad2D || inst.op == Op::ImageStore2D ||
             inst.op == Op::ImageAtomic2D)) {
            ++wave.pc;
            continue;
        }
        if (inst.op == Op::ImageLoad2D || inst.op == Op::ImageStore2D ||
            inst.op == Op::ImageAtomic2D) {
            const auto descriptor = ResourcePrologue::ReadRegisters<8>(
                wave.sgpr, wave.scalar_defined, inst.b);
            if (!descriptor || inst.b % 4)
                break;
            if (!result.CaptureImage({inst.b, *descriptor, inst.op != Op::ImageLoad2D,
                                      inst.op == Op::ImageAtomic2D}, allow_image_variants))
                return std::nullopt;
            if (prepared || inst.op != Op::ImageLoad2D)
                break;
            ++wave.pc;
            continue;
        }
        std::optional<std::array<Word, 4>> buffer;
        if (UsesRawBuffer(inst.op)) {
            buffer = ResourcePrologue::ReadRegisters<4>(wave.sgpr, wave.scalar_defined, inst.b);
            if (!buffer || inst.b % 4)
                break;
            const bool written = WritesRawBuffer(inst);
            if (!result.CaptureBuffer({inst.b, *buffer, written}))
                return std::nullopt;
            if (inst.op != Op::ScalarBufferRead) {
                // Discovery reads initial guest storage, not the results of
                // shader side effects. Let execution discover subsequent resources.
                if (written)
                    break;
                if (prepared) {
                    const bool single = inst.op == Op::BufferRead32 ||
                                        (inst.op == Op::BufferTransfer &&
                                         (inst.imm & BufferTransferSubword));
                    const Word width = single ? 1u : 1u + ((inst.imm >> 13) & 3u);
                    if (inst.dst > VectorRegisters - width)
                        return std::nullopt;
                    for (Word k = 0; k < width; ++k)
                        wave.vector_defined[inst.dst + k] &= ~wave.exec;
                }
                ++wave.pc;
                continue;
            }
        }
        if (inst.op != Op::ScalarMemoryRead && inst.op != Op::ScalarBufferRead) {
            if (inst.op == Op::Gws || (IsGdsAccess(inst.op) && (inst.imm & GdsWrite)))
                break;
            if (prepared) {
                if (Step(wave, code) != Status::Advanced)
                    break;
                continue;
            }
            if (SkipsInvocationEffects(inst.op) ||
                (inst.op == Op::SpecialMove && inst.dst >= 256)) {
                if ((inst.op == Op::VectorCompare || inst.op == Op::FloatCompare) && inst.dst) {
                    if (inst.dst >= OrdinaryScalarRegisters || !(inst.dst & 1u))
                        return std::nullopt;
                    wave.scalar_defined[inst.dst - 1] = false;
                    wave.scalar_defined[inst.dst] = false;
                }
                ++wave.pc;
                continue;
            }
            if (!ExecutesUniformPrologueInstruction(inst) ||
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
        std::array<Word, 16> words;
        const auto requested = std::span{words}.first(read.width);
        if (!ReadCapturedScalarWords(captured, read.address, requested)) {
            if (++reads > Gpu::MaxRawBuffers || !read_memory(read.address, requested) ||
                !CaptureScalarWords(captured, read.address, requested))
                return std::nullopt;
        }
        for (Word i = 0; i < read.width; ++i)
            wave.SetScalar(inst.dst + i, words[i]);
        ++wave.pc;
    }
    result.sgpr = wave.sgpr;
    result.defined = wave.scalar_defined;
    if (!result.SetMemory(PackScalarSnapshots(captured)))
        return std::nullopt;
    return result;
}

template <typename ReadMemory>
std::optional<ResourcePrologue> DiscoverComputeResources(
    std::span<const Instruction> code, std::span<const Word> user_data, Word enabled_group_ids,
    const std::array<Word, 3>& dimensions, Word buffer_mask, Word write_mask, Word image_mask,
    ReadMemory read_memory) {
    auto uniform = DiscoverResourcePrologue(code, user_data, read_memory, true);
    if (!uniform)
        return std::nullopt;
    std::array<Word, 3> groups{1, 1, 1};
    Word variants = 1;
    if (!uniform->reached_end && enabled_group_ids) {
        for (Word axis = 0; axis < 3; ++axis) {
            if (enabled_group_ids & (1u << axis)) {
                groups[axis] = dimensions[axis];
                if (!groups[axis] || groups[axis] > Gpu::MaxRawBuffers / variants) {
                    if (!uniform->CompleteBuffers(buffer_mask, write_mask) ||
                        !uniform->CompleteImages(image_mask))
                        return std::nullopt;
                    return uniform;
                }
                variants *= groups[axis];
            }
        }
    } else {
        if (!uniform->CompleteBuffers(buffer_mask, write_mask) ||
            !uniform->CompleteImages(image_mask))
            return std::nullopt;
        return uniform;
    }

    std::map<Mask, Word> captured;
    const auto read_once = [&](Mask address, std::span<Word> words) {
        return ReadCapturedScalarWords(captured, address, words) ||
               (read_memory(address, words) && CaptureScalarWords(captured, address, words));
    };
    for (const auto& memory : uniform->memory) {
        if (!CaptureScalarWords(captured, memory.address, memory.words))
            return std::nullopt;
    }
    std::optional<ResourcePrologue> combined;
    for (Word group = 0; group < variants; ++group) {
        const Word yz = group / groups[0];
        const auto inputs = PrepareComputeScalars(
            user_data, enabled_group_ids, {group % groups[0], yz % groups[1], yz / groups[1]});
        if (!inputs)
            return std::nullopt;
        auto discovered = DiscoverResourcePrologue(code, inputs->Values(), read_once, true);
        if (!discovered || !discovered->CompleteBuffers(buffer_mask, write_mask) ||
            !discovered->CompleteImages(image_mask))
            return std::nullopt;
        if (!combined) {
            combined = std::move(discovered);
            continue;
        }
        if (!combined->CaptureBindings(*discovered, true))
            return std::nullopt;
    }
    if (!combined->SetMemory(PackScalarSnapshots(captured)))
        return std::nullopt;
    return combined;
}

} // namespace Shader::Virtual
