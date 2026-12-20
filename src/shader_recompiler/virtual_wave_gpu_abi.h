// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <limits>
#include <optional>
#include <vector>
#include "shader_recompiler/virtual_workgroup_executor.h"

namespace Shader::Virtual::Gpu {

// Explicit word ABI for the serial GPU differential reference. No dependence
// on host C++ struct padding or native 64-bit shader arithmetic.
constexpr Word AbiVersion = 186;
constexpr Word GuestLdsM0Bound = 1u << 30;
constexpr Word LanePrivateLds = 1u << 31;
constexpr Word RawBufferHeader = 7;
// A descriptor slot may be reused with many different values across
// waves. Bound the snapshot table, not the number of physical SGPR slots.
constexpr Word MaxRawBuffers = 128;
static_assert(MaxRawBuffers == DrawTracePolicyWords * 32);
constexpr Word MaxGraphicsSnapshotWords = 8 * 1024 * 1024;
constexpr Word ParallelReadOnlyGroups = std::numeric_limits<Word>::max();
constexpr Word OrderedCounterHeader = 3;
constexpr Word HeaderWords = OrderedCounterHeader + GdsOrderedCounterSlots;
constexpr Word Pc = 0;
constexpr Word Halted = 1;
constexpr Word Waiting = 2;
constexpr Word Exec = 3;
constexpr Word Vcc = 5;
constexpr Word VccDefined = 7;
constexpr Word Scc = 8;
constexpr Word SccDefined = 9;
constexpr Word Sgpr = 10;
constexpr Word SgprDefined = Sgpr + ScalarRegisters;
constexpr Word VgprDefined = SgprDefined + ScalarRegisters;
constexpr Word Vgpr = VgprDefined + VectorRegisters * 2;
constexpr Word ExportDone = Vgpr + VectorRegisters * Width;
constexpr Word ExportDefined = ExportDone + 1;
constexpr Word ExportValues = ExportDefined + ExportComponents * 2;
constexpr Word M0 = ExportValues + ExportComponents * Width;
constexpr Word M0Defined = M0 + 1;
constexpr Word InterpM0 = M0Defined + 1;
constexpr Word InterpContextDefined = InterpM0 + 1;
constexpr Word InterpDefined = InterpContextDefined + 1;
constexpr Word InterpValues = InterpDefined + InterpComponents;
constexpr Word ExportLanes = InterpValues + InterpComponents * 3;
constexpr Word ExportValid = ExportLanes + 2;
constexpr Word Memtime = ExportValid + 2;
constexpr Word MemtimeDefined = Memtime + 2;
constexpr Word Vskip = MemtimeDefined + 1;
constexpr Word Killed = Vskip + 1;
constexpr Word Csp = Killed + 1;
constexpr Word FloatModeOverride = Csp + 1;
constexpr Word SleepTicks = FloatModeOverride + 1;
constexpr Word Priority = SleepTicks + 1;
constexpr Word GwsExportMask = Priority + 1;
constexpr Word ExceptionStatus = GwsExportMask + 1;
constexpr Word ExceptionStatusKnown = ExceptionStatus + 1;
constexpr Word LodClamped = ExceptionStatusKnown + 1;
constexpr Word WaveWords = LodClamped + 1;
constexpr Word InstructionWords = 6;
static_assert(WaveWords == 34592);
static_assert(static_cast<Word>(Op::SImm) == 0);
static_assert(static_cast<Word>(Op::Barrier) == 19);
static_assert(static_cast<Word>(Op::Halt) == 20);
static_assert(static_cast<Word>(Op::BranchVccNonzero) == 31);
static_assert(static_cast<Word>(Op::Export) == 32);
static_assert(static_cast<Word>(Op::VAddCarry) == 36);
static_assert(static_cast<Word>(Op::MaskAlu) == 41);
static_assert(static_cast<Word>(Op::BufferAtomic32) == 42);
static_assert(static_cast<Word>(Op::PairAlu) == 43);
static_assert(static_cast<Word>(Op::FloatAlu) == 44);
static_assert(static_cast<Word>(Op::LdsWideAccess) == 45);
static_assert(static_cast<Word>(Op::LdsTransfer) == 46);
static_assert(static_cast<Word>(Op::BufferTransfer) == 49);
static_assert(static_cast<Word>(Op::FloatCompare) == 51);
static_assert(static_cast<Word>(Op::Interpolate) == 53);
static_assert(static_cast<Word>(Op::VectorTernary) == 54);
static_assert(static_cast<Word>(Op::ImageLoad2D) == 55);
static_assert(static_cast<Word>(Op::TessFactorStore) == 56);
static_assert(static_cast<Word>(Op::GeometryRead) == 57);
static_assert(static_cast<Word>(Op::GeometryEmit) == 58);
static_assert(static_cast<Word>(Op::ImageStore2D) == 59);
static_assert(static_cast<Word>(Op::ImageAtomic2D) == 60);
static_assert(static_cast<Word>(Op::PatchMemoryTransfer) == 61);
static_assert(static_cast<Word>(Op::ScalarBitCompare) == 62);
static_assert(static_cast<Word>(Op::Float64Compare) == 63);
static_assert(static_cast<Word>(Op::Float64Alu) == 64);
static_assert(static_cast<Word>(Op::Float64Convert) == 65);
static_assert(static_cast<Word>(Op::Float64Fma) == 66);
static_assert(static_cast<Word>(Op::DppAlu) == 67);
static_assert(static_cast<Word>(Op::SdwaAlu) == 68);
static_assert(static_cast<Word>(Op::Float64Divide) == 69);
static_assert(static_cast<Word>(Op::Int64Compare) == 70);
static_assert(static_cast<Word>(Op::Vector64Shift) == 71);
static_assert(static_cast<Word>(Op::Vector64Mad) == 72);
static_assert(static_cast<Word>(Op::RelativeMove) == 73);
static_assert(static_cast<Word>(Op::FloatClass) == 74);
static_assert(static_cast<Word>(Op::BufferAtomic64) == 75);
static_assert(static_cast<Word>(Op::ScalarMemoryRead) == 76);
static_assert(static_cast<Word>(Op::Float16Alu) == 77);
static_assert(static_cast<Word>(Op::GdsAccess32) == 78);
static_assert(static_cast<Word>(Op::GdsAccess64) == 79);
static_assert(static_cast<Word>(Op::FormattedBufferRead) == 80);
static_assert(static_cast<Word>(Op::CheckSgprPair) == 81);
static_assert(static_cast<Word>(Op::PackedFloat16Alu) == 82);
static_assert(static_cast<Word>(Op::PackedInteger16Alu) == 83);
static_assert(static_cast<Word>(Op::Float32Divide) == 84);
static_assert(static_cast<Word>(Op::Half16Alu) == 85);
static_assert(static_cast<Word>(Op::MixedFloatAlu) == 86);
static_assert(static_cast<Word>(Op::ScalarPcImmediate) == 87);
static_assert(static_cast<Word>(Op::ScalarIndirectPc) == 88);
static_assert(static_cast<Word>(Op::GuestPcEntry) == 89);
static_assert(static_cast<Word>(Op::LdsSource2) == 90);
static_assert(static_cast<Word>(Op::VectorQuadSad) == 91);
static_assert(static_cast<Word>(Op::VectorMaskAlu) == 92);
static_assert(static_cast<Word>(Op::Gws) == 93);
static_assert(static_cast<Word>(Op::ScalarMemtime) == 94);
static_assert(static_cast<Word>(Op::DeviceMemoryBarrier) == 95);
static_assert(static_cast<Word>(Op::Float64TrigPreop) == 96);
static_assert(static_cast<Word>(Op::SetHalt) == 97);
static_assert(static_cast<Word>(Op::SetVskip) == 98);
static_assert(static_cast<Word>(Op::SetKill) == 99);
static_assert(static_cast<Word>(Op::Fork) == 100);
static_assert(static_cast<Word>(Op::Join) == 101);
static_assert(static_cast<Word>(Op::ForkGlobal) == 102);
static_assert(static_cast<Word>(Op::ScalarReadFloatMode) == 103);
static_assert(static_cast<Word>(Op::ScalarWriteFloatMode) == 104);
static_assert(static_cast<Word>(Op::ScalarReadStatus) == 105);
static_assert(static_cast<Word>(Op::Sleep) == 106);
static_assert(static_cast<Word>(Op::SetPriority) == 107);
static_assert(static_cast<Word>(Op::ScalarReadTrapStatus) == 108);
static_assert(static_cast<Word>(Op::ClearExceptions) == 109);
static_assert(static_cast<Word>(Op::ScalarReadModeStatus) == 110);
static_assert(static_cast<Word>(Op::ScalarWriteModeStatus) == 111);
static_assert(static_cast<Word>(Status::BarrierMismatch) == 7);
static_assert(static_cast<Word>(Status::ResourceUnavailable) == 8);

struct Dispatch {
    Word version = AbiVersion;
    Word groups{};
    Word invocations{};
    Word lds_words{};
    Word instructions{};
    Word budget{};
    Word buffer_words{};
    Word serial_group{};
    Word buffer_count{};
    Word gds_group{};
    Word discover_resources{};
};
static_assert(sizeof(Dispatch) == 11 * sizeof(Word));

struct LdsWord {
    Word value{};
    Word defined_bytes{};
};

constexpr Word WaveCount(Word invocations) {
    return (invocations + Width - 1) / Width;
}


constexpr Word GroupWords(Word invocations, Word lds_words) {
    if (invocations == 0 || invocations > WorkgroupState::MaxInvocations ||
        lds_words > WorkgroupState::MaxLdsBytes / sizeof(Word)) {
        return 0;
    }
    return HeaderWords + WaveCount(invocations) * WaveWords + lds_words * 2;
}

inline std::span<const Word> ResourceFaultWave(std::span<const Word> group, Word invocations) {
    const Word waves = WaveCount(invocations);
    if (!waves || group.size() < HeaderWords + Mask{waves} * WaveWords ||
        group[0] != static_cast<Word>(Status::ResourceUnavailable) || group[1] >= waves)
        return {};
    const Word failed_wave = group[1] ? group[1] - 1 : waves - 1;
    return group.subspan(HeaderWords + failed_wave * WaveWords, WaveWords);
}

inline std::array<Word, InstructionWords> PackInstruction(const Instruction& inst) {
    return {static_cast<Word>(inst.op),       inst.dst, inst.a, inst.b, static_cast<Word>(inst.imm),
            static_cast<Word>(inst.imm >> 32)};
}

inline void PutMask(std::span<Word> state, Word offset, Mask value) {
    state[offset] = static_cast<Word>(value);
    state[offset + 1] = static_cast<Word>(value >> 32);
}

inline std::vector<Word> PackInitialGroup(Word invocations, std::span<const WaveState> waves,
                                          std::span<const LdsWord> lds) {
    if (lds.size() > WorkgroupState::MaxLdsBytes / sizeof(Word)) {
        return {};
    }
    const auto size = GroupWords(invocations, static_cast<Word>(lds.size()));
    if (size == 0 || waves.size() != WaveCount(invocations)) {
        return {};
    }
    std::vector<Word> result(size);
    for (Word w = 0; w < waves.size(); ++w) {
        const auto& source = waves[w];
        const auto expected = ValidMask(std::min(Width, invocations - w * Width));
        if (source.valid != expected || ((source.exec | source.export_lanes) & ~expected) ||
            (source.export_valid & ~source.export_lanes) ||
            source.csp > ScalarRegisters / 4 ||
            source.priority > 3 ||
            (source.exception_status & ~Gcn::TrapExceptionMask) != 0 ||
            source.pc > std::numeric_limits<Word>::max()) {
            return {};
        }
        auto dest = std::span{result}.subspan(HeaderWords + w * WaveWords, WaveWords);
        dest[Pc] = static_cast<Word>(source.pc);
        dest[Halted] = source.halted;
        PutMask(dest, Exec, source.exec);
        PutMask(dest, Vcc, source.vcc);
        dest[VccDefined] = source.vcc_defined;
        dest[Scc] = source.scc;
        dest[SccDefined] = source.scc_defined;
        dest[M0] = source.m0;
        dest[M0Defined] = source.m0_defined;
        PutMask(dest, Memtime, source.memtime);
        dest[MemtimeDefined] = source.memtime_defined;
        dest[Vskip] = source.vskip;
        dest[Killed] = source.killed;
        dest[Csp] = source.csp;
        dest[FloatModeOverride] = source.float_mode_override;
        dest[SleepTicks] = source.sleep_ticks;
        dest[Priority] = source.priority;
        dest[GwsExportMask] = source.gws_export_mask;
        dest[ExceptionStatus] = source.exception_status;
        dest[ExceptionStatusKnown] = source.exception_status_known;
        dest[LodClamped] = source.lod_clamped;
        dest[InterpM0] = source.interp_m0;
        dest[InterpContextDefined] = source.interp_context_defined;
        for (Word c = 0; c < InterpComponents; ++c) {
            dest[InterpDefined + c] = source.interp_defined[c];
            for (Word v = 0; v < 3; ++v)
                dest[InterpValues + c * 3 + v] = source.interp_values[c][v];
        }
        for (Word r = 0; r < ScalarRegisters; ++r) {
            dest[Sgpr + r] = source.sgpr[r];
            dest[SgprDefined + r] = source.scalar_defined[r];
        }
        for (Word r = 0; r < VectorRegisters; ++r) {
            PutMask(dest, VgprDefined + r * 2, source.vector_defined[r]);
            for (Word lane = 0; lane < Width; ++lane) {
                dest[Vgpr + r * Width + lane] = source.vgpr[r][lane];
            }
        }
        dest[ExportDone] = (source.export_done ? ExportDoneBit : 0u) |
                           (source.export_has_valid_mask ? ExportValidMaskBit : 0u);
        PutMask(dest, ExportLanes, source.export_lanes);
        PutMask(dest, ExportValid, source.export_valid);
        for (Word c = 0; c < ExportComponents; ++c) {
            if (source.export_defined[c] & ~expected) {
                return {};
            }
            PutMask(dest, ExportDefined + c * 2, source.export_defined[c]);
            for (Word lane = 0; lane < Width; ++lane) {
                dest[ExportValues + c * Width + lane] = source.exports[c][lane];
            }
        }
    }
    const auto base = HeaderWords + WaveCount(invocations) * WaveWords;
    for (Word i = 0; i < lds.size(); ++i) {
        result[base + i] = lds[i].value;
        if (lds[i].defined_bytes > 15)
            return {};
        result[base + lds.size() + i] = lds[i].defined_bytes;
    }
    return result;
}

// Preserve the entire scheduler state, including partially completed barriers,
// so a differential test can compare at every dispatch budget boundary.
inline std::vector<Word> PackWorkgroup(Word invocations, const WorkgroupState& group,
                                       Status status) {
    std::vector<LdsWord> lds(group.LdsWords());
    for (std::size_t i = 0; i < lds.size(); ++i) {
        lds[i] = {group.LdsValue(i), group.LdsDefinedBytes(i)};
    }
    auto state = PackInitialGroup(invocations, group.Waves(), lds);
    if (state.empty() || group.BarrierGeneration() >= GuestLdsM0Bound ||
        group.Waves().empty() || group.Cursor() >= group.Waves().size()) {
        return {};
    }
    state[0] = static_cast<Word>(status);
    state[1] = static_cast<Word>(group.Cursor());
    state[2] = static_cast<Word>(group.BarrierGeneration());
    for (Word slot = 0; slot < GdsOrderedCounterSlots; ++slot) {
        const auto wave = group.OrderedWave(slot);
        if (wave >= group.Waves().size())
            return {};
        state[OrderedCounterHeader + slot] = static_cast<Word>(wave);
    }
    if (group.UsesGuestLdsBound())
        state[2] |= GuestLdsM0Bound;
    if (group.HasLanePrivateLds()) {
        state[2] |= LanePrivateLds;
        const auto metadata = state.size() - lds.size();
        for (std::size_t i = 0; i < lds.size(); ++i)
            state[metadata + i] = group.LdsState(i);
    }
    for (Word w = 0; w < group.Waves().size(); ++w) {
        state[HeaderWords + w * WaveWords + Waiting] = group.IsWaiting(w);
    }
    return state;
}

// Read only a completed group's defined raw exports. A missing component
// is not a zero-valued export and must remain missing in the stage ABI.
inline std::optional<Word> ReadExport(std::span<const Word> group, Word invocations, Word lds_words,
                                      Word invocation, Word target, Word component) {
    const auto size = GroupWords(invocations, lds_words);
    if (size == 0 || group.size() != size || group[0] != static_cast<Word>(Status::Halted) ||
        invocation >= invocations || target >= ExportTargets || component >= 4) {
        return std::nullopt;
    }
    const auto wave = group.subspan(HeaderWords + (invocation / Width) * WaveWords, WaveWords);
    const Word lane = invocation % Width;
    const Word c = target * 4 + component;
    if (!wave[Halted] || !(wave[ExportDefined + c * 2 + lane / 32] & (1u << (lane % 32)))) {
        return std::nullopt;
    }
    return wave[ExportValues + c * Width + lane];
}

struct RawBinding {
    std::array<Word, 4> descriptor;
    Word first{};
    Word count{};
    Word sgpr{};
    ResourceKind kind = ResourceKind::Buffer;
    bool scalar_readable{};
    bool draw_write{};
    bool read_only{};
    bool image_alias{};

    std::array<Word, RawBufferHeader> Pack() const {
        return {descriptor[0], descriptor[1], descriptor[2], descriptor[3], first, count,
                sgpr | (static_cast<Word>(kind) << 8) | (scalar_readable ? 1u << 16 : 0u) |
                    (read_only ? 1u << 17 : 0u) | (image_alias ? 1u << 18 : 0u)};
    }
};

static_assert(static_cast<Word>(ResourceKind::ScalarMemory) == 10);
static_assert(static_cast<Word>(ResourceKind::GdsSnapshot) == 11);
static_assert(static_cast<Word>(ResourceKind::GdsSnapshotWrite) == 12);
static_assert(static_cast<Word>(ResourceKind::GdsSynchronizedSnapshot) == 13);
static_assert(static_cast<Word>(ResourceKind::GdsDispatchSnapshot) == 14);
static_assert(static_cast<Word>(ResourceKind::GdsAtomicSnapshot) == 15);
static_assert(static_cast<Word>(ResourceKind::GwsSnapshot) == 16);
static_assert(static_cast<Word>(ResourceKind::GdsDrawSnapshot) == 17);
static_assert(static_cast<Word>(ResourceKind::DrawBufferTrace) == 18);
static_assert(static_cast<Word>(ResourceKind::SamplerBorderTable) == 19);

inline bool ParallelReadOnlyBinding(const RawBinding& binding) {
    if (binding.draw_write)
        return false;
    switch (binding.kind) {
    case ResourceKind::Buffer:
        return binding.read_only || binding.scalar_readable;
    case ResourceKind::ImageLow:
    case ResourceKind::ImageHigh:
    case ResourceKind::ScalarMemory:
    case ResourceKind::GdsSnapshot:
    case ResourceKind::GeometryInput:
    case ResourceKind::PatchMemoryRead:
    case ResourceKind::SamplerBorderTable:
        return true;
    default:
        return false;
    }
}

// Choose bounded equal-size groups. The private snapshot is shared once,
// regardless of the number of independent logical waves in the batch.
inline Word ReadOnlyBatchCapacity(Word group_words, Word binding_count, Word storage_words,
                                  std::uint64_t max_bytes, Word max_groups) {
    if (!group_words || !max_groups || binding_count > MaxRawBuffers ||
        bool(binding_count) != bool(storage_words))
        return 0;
    const std::uint64_t resource_bytes =
        (std::uint64_t{binding_count} * RawBufferHeader + storage_words) * sizeof(Word);
    const std::uint64_t group_bytes = std::uint64_t{group_words} * sizeof(Word);
    if (resource_bytes > max_bytes || group_bytes > max_bytes - resource_bytes)
        return 0;
    return static_cast<Word>(std::min<std::uint64_t>(
        max_groups, (max_bytes - resource_bytes) / group_bytes));
}

inline bool RawBindingsFit(std::span<const RawBinding> bindings, std::size_t storage_words) {
    if (bindings.size() > MaxRawBuffers)
        return false;
    bool seen_gds = false, seen_gws = false, seen_trace = false, seen_border_table = false;
    const RawBinding* sync_gds = nullptr;
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        const auto& b = bindings[i];
        if (b.kind > ResourceKind::SamplerBorderTable ||
            (b.scalar_readable && b.kind != ResourceKind::Buffer) ||
            (b.draw_write && b.kind != ResourceKind::Buffer &&
             b.kind != ResourceKind::GdsAtomicSnapshot && b.kind != ResourceKind::GdsDrawSnapshot &&
             b.kind != ResourceKind::DrawBufferTrace) ||
            ((b.scalar_readable || b.read_only) && b.draw_write) ||
            (b.read_only && b.kind != ResourceKind::Buffer) ||
            (b.image_alias && !IsImageSnapshot(b.kind)) ||
            b.first > storage_words || !b.count || b.count > storage_words - b.first)
            return false;
        if (b.kind == ResourceKind::SamplerBorderTable) {
            if (seen_border_table || b.sgpr || b.count % 4 || b.count > MaxSamplerBorderWords ||
                b.descriptor != std::array<Word, 4>{})
                return false;
            seen_border_table = true;
            continue;
        }
        if (b.kind == ResourceKind::DrawBufferTrace) {
            if (seen_trace || !b.draw_write || b.sgpr || b.count != DrawTraceWords ||
                b.descriptor != std::array<Word, 4>{})
                return false;
            for (const auto& other : bindings) {
                if (&other == &b)
                    continue;
                const Mask end = Mask{other.first} +
                                 Mask{other.count} * GdsStorageMultiplier(other.kind);
                if (Mask{b.first} < end && Mask{other.first} < Mask{b.first} + b.count)
                    return false;
            }
            seen_trace = true;
            continue;
        }
        if (b.kind == ResourceKind::GwsSnapshot) {
            if (seen_gws || b.sgpr || b.descriptor != std::array<Word, 4>{} ||
                b.count < GwsStorageWords(1, 1) ||
                b.count > GwsStorageWords(GwsMaxGroups, GwsMaxWaves))
                return false;
            // Synchronization bookkeeping is never a shader-visible
            // memory alias, including the extra GDS race-tracking planes.
            for (const auto& other : bindings) {
                if (&other == &b)
                    continue;
                const Mask end = Mask{other.first} +
                                 Mask{other.count} * GdsStorageMultiplier(other.kind);
                if (Mask{b.first} < end && Mask{other.first} < Mask{b.first} + b.count)
                    return false;
            }
            seen_gws = true;
            continue;
        }
        if (IsGdsSnapshot(b.kind)) {
            const Word gds_base_words = b.descriptor[0] / sizeof(Word);
            const Word gds_size_words = b.descriptor[1] / sizeof(Word);
            if (seen_gds || b.sgpr || b.count > MaxGdsWords ||
                b.count > (storage_words - b.first) / GdsStorageMultiplier(b.kind) ||
                b.descriptor[2] || b.descriptor[3] || b.descriptor[0] % sizeof(Word) ||
                b.descriptor[1] % sizeof(Word) ||
                (!b.descriptor[1] && b.descriptor[0]) ||
                (b.descriptor[1] &&
                 (!gds_size_words || gds_base_words > b.count ||
                  gds_size_words > b.count - gds_base_words)))
                return false;
            if (b.kind == ResourceKind::GdsDrawSnapshot) {
                if (!b.draw_write)
                    return false;
                for (const auto& other : bindings) {
                    if (&other == &b)
                        continue;
                    const Mask end = Mask{other.first} +
                                     Mask{other.count} * GdsStorageMultiplier(other.kind);
                    if (Mask{b.first} < end && Mask{other.first} < Mask{b.first} + Mask{b.count} * 4)
                        return false;
                }
            }
            seen_gds = true;
            sync_gds = &b;
            continue;
        }
        if (b.kind == ResourceKind::ScalarMemory) {
            const Mask address = b.descriptor[0] | (Mask{b.descriptor[1]} << 32);
            if (b.sgpr || (address & 3) || address >= BufferAddressLimit ||
                Mask{b.count} * sizeof(Word) > BufferAddressLimit - address || b.descriptor[2] ||
                b.descriptor[3])
                return false;
            continue;
        }
        if (b.sgpr > ScalarRegisters - 4 || b.sgpr % 4)
            return false;
        if (std::ranges::any_of(bindings.first(i), [&](const RawBinding& previous) {
                if (previous.sgpr != b.sgpr || previous.kind == ResourceKind::ScalarMemory ||
                    previous.kind == ResourceKind::SamplerBorderTable ||
                    IsGdsSnapshot(previous.kind) || previous.kind == ResourceKind::GwsSnapshot ||
                    previous.kind == ResourceKind::DrawBufferTrace)
                    return false;
                // Dynamic SGPR reuse may alternate an ordinary buffer
                // descriptor and an image descriptor at the same register.
                // Lookup discriminates by kind and compares all descriptor words.
                const bool ordinary = b.kind == ResourceKind::Buffer || IsImageSnapshot(b.kind);
                const bool prior_ordinary =
                    previous.kind == ResourceKind::Buffer || IsImageSnapshot(previous.kind);
                if (ordinary && prior_ordinary) {
                    return b.kind == ResourceKind::Buffer && previous.kind == ResourceKind::Buffer &&
                           b.descriptor == previous.descriptor;
                }
                return true;
            }))
            return false;
    }
    if (seen_gws && sync_gds) {
        const auto kind = sync_gds->kind;
        if (kind != ResourceKind::GdsSnapshot && kind != ResourceKind::GdsAtomicSnapshot &&
            kind != ResourceKind::GdsDispatchSnapshot)
            return false;
        if (kind == ResourceKind::GdsDispatchSnapshot) {
            const Mask end = Mask{sync_gds->first} + Mask{sync_gds->count} * 4;
            for (const auto& other : bindings) {
                if (&other == sync_gds)
                    continue;
                const Mask other_end = Mask{other.first} +
                    Mask{other.count} * GdsStorageMultiplier(other.kind);
                if (Mask{sync_gds->first} < other_end && Mask{other.first} < end)
                    return false;
            }
        }
    }
    // Pairs occupy consecutive table entries. Matching only a low and a
    // high half with the same backing would synthesize unobserved descriptors
    // when multiple views of that backing share an SGPR slot.
    struct ImageTuple {
        Word sgpr;
        std::array<Word, 8> descriptor;
        Word first;
        Word count;
        bool image_alias;
    };
    std::vector<ImageTuple> images;
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        const auto& lo = bindings[i];
        if (!IsImageSnapshot(lo.kind))
            continue;
        const bool writable = lo.kind == ResourceKind::ImageWriteLow;
        if ((!writable && lo.kind != ResourceKind::ImageLow) ||
            lo.sgpr > ScalarRegisters - 8 || lo.count < 2 || i + 1 == bindings.size())
            return false;
        const auto& hi = bindings[++i];
        if (hi.kind != (writable ? ResourceKind::ImageWriteHigh : ResourceKind::ImageHigh) ||
            hi.sgpr != lo.sgpr + 4 || hi.first != lo.first || hi.count != lo.count ||
            hi.image_alias != lo.image_alias)
            return false;
        ImageTuple image{lo.sgpr, {}, lo.first, lo.count, lo.image_alias};
        std::ranges::copy(lo.descriptor, image.descriptor.begin());
        std::ranges::copy(hi.descriptor, image.descriptor.begin() + 4);
        if (image.image_alias) {
            for (const auto& other : images) {
                if (!other.image_alias)
                    continue;
                const bool same_descriptor = other.descriptor == image.descriptor;
                const bool same_storage = other.first == image.first && other.count == image.count;
                const bool storage_overlap = std::uint64_t{image.first} <
                                                 std::uint64_t{other.first} + other.count &&
                                             std::uint64_t{other.first} <
                                                 std::uint64_t{image.first} + image.count;
                // Distinct views use private canonical snapshots. Only
                // repeated SGPR bindings for an identical view may share
                // their storage interval. Different numeric descriptors
                // are still distinct views even when their bits agree.
                if ((same_descriptor && !same_storage) ||
                    (storage_overlap && !(same_descriptor && same_storage)))
                    return false;
            }
        }
        const auto previous = std::ranges::find_if(images, [&](const ImageTuple& other) {
            return other.sgpr == image.sgpr && other.descriptor == image.descriptor;
        });
        if (previous != images.end()) {
            if (previous->first != image.first || previous->count != image.count ||
                previous->image_alias != image.image_alias)
                return false;
        } else {
            images.push_back(image);
        }
    }
    return true;
}

inline bool AppendRawBuffers(std::vector<Word>& state, std::span<const RawBinding> bindings,
                             std::span<const Word> storage) {
    if (state.empty() || storage.empty() || bindings.empty() ||
        !RawBindingsFit(bindings, storage.size()) ||
        std::uint64_t{state.size()} + bindings.size() * RawBufferHeader + storage.size() >
            std::numeric_limits<Word>::max()) {
        return false;
    }
    for (const auto& b : bindings) {
        const auto header = b.Pack();
        state.insert(state.end(), header.begin(), header.end());
    }
    state.insert(state.end(), storage.begin(), storage.end());
    return true;
}

inline bool AppendRawBuffer(std::vector<Word>& state, const RawBufferView& buffer) {
    const Word multiplier = GdsStorageMultiplier(buffer.kind);
    if (buffer.data.size() > std::numeric_limits<Word>::max() || buffer.data.size() % multiplier)
        return false;
    const RawBinding binding{buffer.descriptor, 0, static_cast<Word>(buffer.data.size() / multiplier),
                             buffer.sgpr, buffer.kind, buffer.scalar_readable,
                             buffer.kind == ResourceKind::GdsDrawSnapshot || buffer.kind == ResourceKind::DrawBufferTrace,
                             buffer.read_only, buffer.image_alias};
    return AppendRawBuffers(state, std::span{&binding, 1}, buffer.data);
}

inline std::vector<Word> PackProgram(std::span<const Instruction> instructions) {
    if (instructions.empty() ||
        instructions.size() > std::numeric_limits<Word>::max() / InstructionWords) {
        return {};
    }
    std::vector<Word> result;
    result.reserve(instructions.size() * InstructionWords);
    for (const auto& inst : instructions) {
        const auto words = PackInstruction(inst);
        result.insert(result.end(), words.begin(), words.end());
    }
    return result;
}

} // namespace Shader::Virtual::Gpu
