// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>
#include "shader_recompiler/graphics_output_layout.h"
#include "shader_recompiler/virtual_cube_edges.h"
#include "shader_recompiler/virtual_image_layout.h"
#include "shader_recompiler/virtual_gws.h"
#include "shader_recompiler/virtual_wave_executor.h"

namespace Shader::Virtual {

// The width word of a read-only, identity-swizzled RGBA snapshot can enable fixed borders.
inline constexpr Word ImageSnapshotFixedBorder = ImageSnapshotLayout::FixedBorder;
inline constexpr Word ImageSnapshotDepth = ImageSnapshotLayout::Depth;
inline constexpr Word ImageSnapshotInteger = ImageSnapshotLayout::Integer;

// Reference scheduler for a bounded workgroup. All waves share the same LDS
// allocation, but have independent PCs, SGPRs, EXEC, and VGPRs. A round-robin
// order supplies one legal serialization of competing atomics; it does not
// claim to reproduce hardware arbitration or to detect every guest data race.
// A single raw, non-swizzled resource snapshot. The owner copies it back
// only after successful execution of the entire admitted dispatch.
enum class AtomicFunction : Word {
    Swap,
    CmpSwap,
    Add,
    Sub,
    MinS,
    MinU,
    MaxS,
    MaxU,
    And,
    Or,
    Xor,
    Inc,
    Dec,
    RSub,
    MinF,
    MaxF,
    MaskedOr,
    CmpSwapF,
    Wrap,
    ConditionalExchange,
};

constexpr bool AtomicTwoOperand(AtomicFunction fn) {
    return fn == AtomicFunction::CmpSwap || fn == AtomicFunction::CmpSwapF ||
           fn == AtomicFunction::MaskedOr || fn == AtomicFunction::Wrap;
}
// Data-share uses the four-bit integer compare/store selector plus an
// extension in the high immediate word. Buffer/image atomics use their
// otherwise-invalid reverse-subtract selector for floating compare/store.
constexpr Word DataShareAtomicExtension(AtomicFunction fn) {
    return fn == AtomicFunction::MaskedOr ? 1u : fn == AtomicFunction::CmpSwapF ? 2u :
           fn == AtomicFunction::Wrap ? 3u : fn == AtomicFunction::ConditionalExchange ? 4u : 0u;
}
constexpr Word EncodeDataShareAtomic(AtomicFunction fn) {
    return DataShareAtomicExtension(fn) ? static_cast<Word>(AtomicFunction::CmpSwap)
                                       : static_cast<Word>(fn);
}
constexpr bool ValidDataShareAtomic(Word base, Mask extension) {
    return extension <= 4 && (!extension || base == static_cast<Word>(AtomicFunction::CmpSwap));
}
constexpr AtomicFunction DecodeDataShareAtomic(Word base, Mask extension) {
    return extension == 1 ? AtomicFunction::MaskedOr : extension == 2 ? AtomicFunction::CmpSwapF :
           extension == 3 ? AtomicFunction::Wrap : extension == 4 ? AtomicFunction::ConditionalExchange
                                                                    : static_cast<AtomicFunction>(base);
}
constexpr Word EncodeBufferImageAtomic(AtomicFunction fn) {
    return fn == AtomicFunction::CmpSwapF ? 13u : static_cast<Word>(fn);
}
constexpr AtomicFunction DecodeBufferImageAtomic(Word code) {
    return code == 13u ? AtomicFunction::CmpSwapF : static_cast<AtomicFunction>(code);
}
constexpr bool FloatAtomic(AtomicFunction fn) {
    return fn == AtomicFunction::MinF || fn == AtomicFunction::MaxF;
}
constexpr bool FloatAtomicOperand(Word bits) {
    const Word magnitude = bits & 0x7fffffffu;
    // Denormal handling and NaN selection differ across GCN modes.
    return magnitude == 0 || (magnitude >= 0x00800000u && magnitude <= 0x7f800000u);
}
constexpr bool FloatAtomicAdmissible(AtomicFunction fn, Word old, Word value) {
    return !FloatAtomic(fn) || (FloatAtomicOperand(old) && FloatAtomicOperand(value));
}

// Like the existing FP32 atomic profile, admit normal finite values, both
// zeros and infinities. NaNs and denormals require a verified guest policy.
constexpr bool Float64AtomicOperand(Mask bits) {
    const Mask magnitude = bits & 0x7fffffffffffffffull;
    return magnitude == 0 ||
           (magnitude >= 0x0010000000000000ull && magnitude <= 0x7ff0000000000000ull);
}
constexpr Mask Float64AtomicKey(Mask bits) {
    return (bits & 0x8000000000000000ull) ? ~bits : bits ^ 0x8000000000000000ull;
}
constexpr bool FloatAtomicWidthAdmissible(AtomicFunction fn, Mask old, Mask value, bool wide) {
    return wide ? !FloatAtomic(fn) || (Float64AtomicOperand(old) && Float64AtomicOperand(value))
                : FloatAtomicAdmissible(fn, static_cast<Word>(old), static_cast<Word>(value));
}

// The candidate profile admits normal values, infinities and signed zeros.
// Validate the replacement too, because a later lane may observe it.
constexpr bool AtomicInputsAdmissible(AtomicFunction fn, Mask old, Mask value, Mask compare,
                                      bool wide) {
    if (fn == AtomicFunction::CmpSwapF) {
        if (wide)
            return Float64AtomicOperand(old) && Float64AtomicOperand(value) &&
                   Float64AtomicOperand(compare);
        return FloatAtomicOperand(static_cast<Word>(old)) &&
               FloatAtomicOperand(static_cast<Word>(value)) &&
               FloatAtomicOperand(static_cast<Word>(compare));
    }
    return FloatAtomicWidthAdmissible(fn, old, value, wide);
}

inline Word AtomicValue(AtomicFunction fn, Word old, Word value, Word compare) {
    switch (fn) {
    case AtomicFunction::Swap:
        return value;
    case AtomicFunction::CmpSwap:
        return old == compare ? value : old;
    case AtomicFunction::MaskedOr:
        return (old & ~compare) | value;
    case AtomicFunction::Wrap:
        return old >= compare ? old - compare : old + value;
    case AtomicFunction::ConditionalExchange:
        return (value & 0x80000000u) != 0 ? value : old;
    case AtomicFunction::CmpSwapF:
        return old == compare || ((old | compare) & 0x7fffffffu) == 0 ? value : old;
    case AtomicFunction::Add:
        return old + value;
    case AtomicFunction::Sub:
        return old - value;
    case AtomicFunction::RSub:
        return value - old;
    case AtomicFunction::MinS:
        return std::bit_cast<std::int32_t>(old) < std::bit_cast<std::int32_t>(value) ? old : value;
    case AtomicFunction::MaxS:
        return std::bit_cast<std::int32_t>(old) > std::bit_cast<std::int32_t>(value) ? old : value;
    case AtomicFunction::MinU:
        return std::min(old, value);
    case AtomicFunction::MaxU:
        return std::max(old, value);
    case AtomicFunction::And:
        return old & value;
    case AtomicFunction::Or:
        return old | value;
    case AtomicFunction::Xor:
        return old ^ value;
    case AtomicFunction::Inc:
        return old >= value ? 0 : old + 1;
    case AtomicFunction::Dec:
        return old == 0 || old > value ? value : old - 1;
    case AtomicFunction::MinF:
    case AtomicFunction::MaxF: {
        const bool less = Float32::OrderedKey(old) < Float32::OrderedKey(value);
        return less == (fn == AtomicFunction::MinF) ? old : value;
    }
    }
    return old;
}

inline Mask AtomicValue64(AtomicFunction fn, Mask old, Mask value, Mask compare) {
    switch (fn) {
    case AtomicFunction::Swap:
        return value;
    case AtomicFunction::CmpSwap:
        return old == compare ? value : old;
    case AtomicFunction::MaskedOr:
        return (old & ~compare) | value;
    case AtomicFunction::Wrap:
        return old; // The width validator rejects this 32-bit-only operation.
    case AtomicFunction::ConditionalExchange:
        return Mask{(value & 0x80000000u) != 0 ? static_cast<Word>(value)
                                               : static_cast<Word>(old)} |
               (Mask{(value & (Mask{1} << 63)) != 0 ? static_cast<Word>(value >> 32)
                                                    : static_cast<Word>(old >> 32)}
                << 32);
    case AtomicFunction::CmpSwapF:
        return old == compare || ((old | compare) & 0x7fffffffffffffffull) == 0 ? value : old;
    case AtomicFunction::Add:
        return old + value;
    case AtomicFunction::Sub:
        return old - value;
    case AtomicFunction::RSub:
        return value - old;
    case AtomicFunction::MinS:
        return std::bit_cast<std::int64_t>(old) < std::bit_cast<std::int64_t>(value) ? old : value;
    case AtomicFunction::MaxS:
        return std::bit_cast<std::int64_t>(old) > std::bit_cast<std::int64_t>(value) ? old : value;
    case AtomicFunction::MinU:
        return std::min(old, value);
    case AtomicFunction::MaxU:
        return std::max(old, value);
    case AtomicFunction::And:
        return old & value;
    case AtomicFunction::Or:
        return old | value;
    case AtomicFunction::Xor:
        return old ^ value;
    case AtomicFunction::Inc:
        return old >= value ? 0 : old + 1;
    case AtomicFunction::Dec:
        return old == 0 || old > value ? value : old - 1;
    case AtomicFunction::MinF:
    case AtomicFunction::MaxF: {
        const bool less = Float64AtomicKey(old) < Float64AtomicKey(value);
        return less == (fn == AtomicFunction::MinF) ? old : value;
    }
    }
    return old;
}

// Image snapshots use two tagged entries for the exact eight-dword T#.
// Both reference the same canonical [width,height,RGBA32...] storage.
enum class ResourceKind : Word {
    Buffer,
    ImageLow,
    ImageHigh,
    TessFactors,
    GeometryInput,
    GeometryStream,
    ImageWriteLow,
    ImageWriteHigh,
    PatchMemory,
    PatchMemoryRead,
    ScalarMemory,
    GdsSnapshot,
    GdsSnapshotWrite,
    GdsSynchronizedSnapshot,
    GdsDispatchSnapshot,
    GdsAtomicSnapshot,
    GwsSnapshot,
    GdsDrawSnapshot,
    DrawBufferTrace,
    SamplerBorderTable,
};

inline constexpr Word MaxSamplerBorderWords = 4096 * 4;
inline constexpr Mask BufferAddressLimit = Mask{1} << 40;
inline constexpr Word MaxGdsWords = 65536 / sizeof(Word);
inline constexpr Word GdsWrite = 1u << 16;
inline constexpr Word GdsAtomic = 1u << 17;
inline constexpr Word GdsReturn = 1u << 18;
inline constexpr Word GdsFunctionShift = 19;
// Relative LDS source-two encodings carry a signed 15-bit dword
// displacement, one width bit, an AtomicFunction, and an optional
// per-lane packed-address selector.
inline constexpr Word LdsSource2Wide = 1u << 15;
inline constexpr Word LdsSource2FunctionShift = 16;
inline constexpr Word LdsSource2AddressOffset = 1u << 20;
// The B128 conditional-exchange form shares the normal LDS-wide virtual op,
// but needs four VGPR words instead of the two-word atomic payload. Keep the
// marker in the high extension word so the legacy low-word layout (offset,
// kind, return bit and function) remains ABI-compatible.
inline constexpr Mask LdsAtomicWide128 = Mask{1} << 3;
constexpr std::int32_t LdsSource2Displacement(Word flags) {
    return static_cast<std::int32_t>(flags & 0x3fffu) -
           static_cast<std::int32_t>(flags & 0x4000u);
}
// In the packed-address SRC2 encoding, ADDR[16:0] is the byte
// destination and ADDR[31:17] is a signed dword source displacement.
struct Source2Addresses {
    std::int64_t destination;
    std::int64_t source;
};
constexpr Source2Addresses DecodeSource2Addresses(Word address, Word flags, bool packed) {
    const auto destination = std::int64_t{packed ? address & 0x1ffffu : address};
    const auto displacement = std::int64_t{LdsSource2Displacement(packed ? address >> 17 : flags)};
    return {destination, destination + displacement * 4};
}
inline constexpr Word GdsWaveCounter = 1u << 23;
inline constexpr Word GdsCompareShift = 24;
// The GDS ordered-count marker and controls occupy the high virtual extension.
// M0 retains its guest byte-base/byte-size layout in this path.
// Ordered-count controls live in the high extension word. Keeping the
// admission bit out of the low word is important: bits 19..22 are the normal
// data-share atomic selector and bit 23 is the wave-counter marker.
inline constexpr Word GdsOrderedCount = 1u << 5;
inline constexpr Word GdsOrderedRelease = 1u << 0;
inline constexpr Word GdsOrderedDone = 1u << 1;
inline constexpr Word GdsOrderedSwap = 1u << 2;
inline constexpr Word GdsOrderedStageShift = 3;
inline constexpr Word GdsOrderedStageMask = 3u << GdsOrderedStageShift;
inline constexpr Word GdsOrderedCounterSlots = 64;
inline constexpr Word GdsOrderedStage(Word extension) {
    return (extension & GdsOrderedStageMask) >> GdsOrderedStageShift;
}
inline constexpr Word GdsOrderedAddressBase(Word m0) {
    return m0 >> 16;
}
inline constexpr Word GdsOrderedAddressSize(Word m0) {
    return m0 & 0xffffu;
}
constexpr bool IsOrderedGdsInstruction(const Instruction& inst) {
    return inst.op == Op::GdsAccess32 &&
           (static_cast<Word>(inst.imm >> 32) & GdsOrderedCount) != 0;
}
inline constexpr bool GdsOrderedStageMatches(const Instruction& inst, Word stage) {
    return IsOrderedGdsInstruction(inst) &&
           GdsOrderedStage(static_cast<Word>(inst.imm >> 32)) == stage;
}
constexpr Word GdsOrderedCounterSlot(const Instruction& inst) {
    return (static_cast<Word>(inst.imm) & 255u) >> 2;
}
inline constexpr Word GdsOrderedControlMask = GdsOrderedRelease | GdsOrderedDone |
                                               GdsOrderedSwap | GdsOrderedStageMask;
constexpr Word GdsOrderedControl(bool release, bool done, Word stage, bool swap = false) {
    return (release ? GdsOrderedRelease : 0u) | (done ? GdsOrderedDone : 0u) |
           (swap ? GdsOrderedSwap : 0u) | (stage << GdsOrderedStageShift);
}
// Non-atomic dual-address transfers reuse the GDS access opcode. Their high
// immediate word is disjoint from the existing atomic extensions (0..3).
inline constexpr Word GdsPair = 1u << 8;
inline constexpr Word GdsPairStride64 = 1u << 9;
inline constexpr Word GdsPairSecondShift = 16;
inline constexpr Word GdsPairControlMask = GdsPair | GdsPairStride64 | (255u << GdsPairSecondShift);
constexpr Word GdsPairControl(bool stride64, Word second = 0) {
    return GdsPair | (stride64 ? GdsPairStride64 : 0u) | (second << GdsPairSecondShift);
}
// Extended non-atomic GDS transfer forms share the M0/ownership checks.
inline constexpr Word GdsWideTransfer = 1u << 10;
inline constexpr Word GdsWide128 = 1u << 11;
inline constexpr Word GdsNarrowTransfer = 1u << 12;
inline constexpr Word GdsNarrow16 = 1u << 13;
inline constexpr Word GdsNarrowSigned = 1u << 14;
// A memory-source atomic is tracked as a mixed read/write transaction,
// not an atomic-only snapshot: its source must participate in race checks.
inline constexpr Word GdsSource2 = 1u << 15;
inline constexpr Word GdsSource2FunctionShift = 16;
inline constexpr Word GdsSource2AddressOffset = 1u << 20;
constexpr Word GdsSource2Control(AtomicFunction fn, bool packed = false) {
    return GdsSource2 | (Word(fn) << GdsSource2FunctionShift) |
           (packed ? GdsSource2AddressOffset : 0u);
}
constexpr Word GdsWideControl(Word regs) {
    return GdsWideTransfer | (regs == 4 ? GdsWide128 : 0u);
}
constexpr Word GdsNarrowControl(bool halfword, bool sign) {
    return GdsNarrowTransfer | (halfword ? GdsNarrow16 : 0u) | (sign ? GdsNarrowSigned : 0u);
}
inline constexpr Word GdsWaveBits = 16;
inline constexpr Word GdsWrittenInPhase = 1u << GdsWaveBits;
inline constexpr Word GdsAtomicOnlyInPhase = GdsWrittenInPhase << 1;
inline constexpr Word GdsPhaseShift = GdsWaveBits + 2;
inline constexpr Word GdsPhaseLimit = 1u << (32 - GdsPhaseShift);
inline constexpr Word GdsOwnerMask = (1u << 29) - 1;
inline constexpr Word GdsReadAccess = 1u << 29;
inline constexpr Word GdsAtomicAccess = 1u << 30;
inline constexpr Word GdsWriteAccess = 1u << 31;

constexpr bool IsGdsSnapshot(ResourceKind kind) {
    return kind == ResourceKind::GdsSnapshot || kind == ResourceKind::GdsSnapshotWrite ||
           kind == ResourceKind::GdsSynchronizedSnapshot ||
           kind == ResourceKind::GdsDispatchSnapshot || kind == ResourceKind::GdsAtomicSnapshot ||
           kind == ResourceKind::GdsDrawSnapshot;
}

constexpr bool IsImageSnapshot(ResourceKind kind) {
    return kind == ResourceKind::ImageLow || kind == ResourceKind::ImageHigh ||
           kind == ResourceKind::ImageWriteLow || kind == ResourceKind::ImageWriteHigh;
}

constexpr Word GdsStorageMultiplier(ResourceKind kind) {
    if (kind == ResourceKind::GdsDispatchSnapshot || kind == ResourceKind::GdsDrawSnapshot)
        return 4;
    return kind == ResourceKind::GdsSynchronizedSnapshot ? 2 : 1;
}

inline bool ValidGdsRangeDescriptor(const std::array<Word, 4>& descriptor, Word gds_words) {
    if (descriptor[2] || descriptor[3] || descriptor[0] % sizeof(Word) ||
        descriptor[1] % sizeof(Word) || (!descriptor[1] && descriptor[0]))
        return false;
    if (!descriptor[1])
        return true;
    const Word base = descriptor[0] / sizeof(Word);
    const Word size = descriptor[1] / sizeof(Word);
    return size && base <= gds_words && size <= gds_words - base;
}

constexpr Word TrackDispatchGds(Word previous, Word group, Word access,
                                bool exclusive_writes = false) {
    if (!previous || (previous & GdsOwnerMask) == group)
        return previous | group | access;
    if (access != GdsWriteAccess && (!exclusive_writes || access == GdsReadAccess) &&
        (previous & ~GdsOwnerMask) == access)
        return access;
    return 0;
}

// Draw snapshots reserve five high bits in the last-group plane for
// a width-qualified reduction family. Dispatch snapshots are unchanged.
inline constexpr Word GdsDrawGroupBits = 27;
inline constexpr Word GdsDrawGroupMask = (1u << GdsDrawGroupBits) - 1;
// Separate from the 1..16 width-qualified arithmetic reductions.
// A shared store must overwrite a complete dword with its current value.
inline constexpr Word GdsDrawStoreClass = 17;
inline constexpr Word GdsDrawOrderedAddClass = 18;
inline constexpr Word GdsDrawOrderedSwapClass = 19;

constexpr Word IntegerReductionClass(AtomicFunction fn, Word width) {
    Word family = 0;
    switch (fn) {
    // Both are translations modulo the operand width.
    case AtomicFunction::Add: case AtomicFunction::Sub: family = 1; break;
    case AtomicFunction::MinS: family = 2; break;
    case AtomicFunction::MinU: family = 3; break;
    case AtomicFunction::MaxS: family = 4; break;
    case AtomicFunction::MaxU: family = 5; break;
    case AtomicFunction::And: family = 6; break;
    case AtomicFunction::Or: family = 7; break;
    case AtomicFunction::Xor: family = 8; break;
    default: return 0;
    }
    return family + (width == 2 ? 8u : 0u);
}

constexpr Word GdsReductionClass(const Instruction& inst) {
    if (inst.op != Op::GdsAccess32 && inst.op != Op::GdsAccess64)
        return 0;
    const Word extension = static_cast<Word>(inst.imm >> 32);
    if (extension & GdsOrderedCount) {
        const Word controls = GdsOrderedCount | GdsOrderedControlMask;
        const Word operation = (inst.imm >> GdsFunctionShift) & 15u;
        if (inst.op == Op::GdsAccess32 && !(extension & ~controls) &&
            (inst.imm & (GdsWrite | GdsAtomic | GdsReturn)) ==
                (GdsWrite | GdsAtomic | GdsReturn) &&
            (operation == static_cast<Word>(AtomicFunction::Add) ||
             operation == static_cast<Word>(AtomicFunction::Swap)))
            return operation == static_cast<Word>(AtomicFunction::Swap)
                       ? GdsDrawOrderedSwapClass
                       : GdsDrawOrderedAddClass;
        return 0;
    }
    constexpr Mask allowed = 0xffffu | GdsWrite | GdsAtomic | (15u << GdsFunctionShift);
    if ((inst.imm & ~allowed) || (inst.imm & (GdsWrite | GdsAtomic)) !=
            (GdsWrite | GdsAtomic) || inst.dst)
        return 0;
    const Word width = inst.op == Op::GdsAccess64 ? 2u : 1u;
    if (inst.a >= VectorRegisters || inst.b > VectorRegisters - width)
        return 0;
    return IntegerReductionClass(static_cast<AtomicFunction>((inst.imm >> GdsFunctionShift) & 15u), width);
}


struct GdsDrawAccess {
    Word owner{};
    Word last{};
};

constexpr GdsDrawAccess TrackDrawGds(Word previous, Word last, Word group,
                                    Word access, Word reduction, bool equal_store = false) {
    const Word old_reduction = last >> GdsDrawGroupBits;
    if (!previous || (previous & GdsOwnerMask) == group) {
        // A mixed history within one group loses its reduction certificate.
        const Word next = !previous ? reduction :
                          old_reduction == reduction ? reduction : 0;
        return {previous | group | access, group | (next << GdsDrawGroupBits)};
    }
    if ((previous & ~GdsOwnerMask) == access &&
        (access == GdsReadAccess ||
         (access == GdsAtomicAccess && reduction && old_reduction == reduction) ||
         (access == GdsWriteAccess && reduction == GdsDrawStoreClass &&
          old_reduction == GdsDrawStoreClass && equal_store)))
        return {access, group | (reduction << GdsDrawGroupBits)};
    return {};
}

struct ScalarRead {
    Mask address{};
    Word width{};
};

inline Status ResolveScalarRead(std::span<const Word, ScalarRegisters> sgpr,
                                std::span<const bool, ScalarRegisters> defined,
                                const Instruction& inst, ScalarRead& read) {
    const Word width = inst.imm & 31u;
    const bool reg_offset = inst.imm & 32u;
    if (inst.imm >= 64 || !std::has_single_bit(width) || width > 16 ||
        inst.dst > ScalarRegisters - width || (inst.a & 1) || inst.a >= ScalarRegisters - 1 ||
        inst.b >= (reg_offset ? ScalarRegisters : 256u))
        return Status::InvalidProgram;
    if (!defined[inst.a] || !defined[inst.a + 1] || (reg_offset && !defined[inst.b]))
        return Status::UndefinedInput;
    const Mask base = sgpr[inst.a] | (Mask{sgpr[inst.a + 1]} << 32);
    const Word offset = reg_offset ? sgpr[inst.b] : inst.b * 4;
    if (base >= BufferAddressLimit || offset >= BufferAddressLimit - base)
        return Status::MemoryFault;
    const Mask address = (base + offset) & ~Mask{3};
    if (width * sizeof(Word) > BufferAddressLimit - address)
        return Status::MemoryFault;
    read = {address, width};
    return Status::Advanced;
}

inline Status ResolveScalarRead(const WaveState& wave, const Instruction& inst, ScalarRead& read) {
    return ResolveScalarRead(wave.sgpr, wave.scalar_defined, inst, read);
}

struct RawBufferView {
    std::array<Word, 4> descriptor{};
    std::span<Word> data;
    Word sgpr{};
    ResourceKind kind = ResourceKind::Buffer;
    // The submission adapter proved this backing has no shader write aliases.
    bool scalar_readable{};
    Word gds_group{};
    bool read_only{};
    // The renderer proved a flat, raw representation of a shared physical image.
    bool image_alias{};
};

// A zero image descriptor is a legal unbound image operand. It carries no
// backing storage and is handled by the compact zero-result path below rather
// than being treated as a missing captured resource.
constexpr bool IsNullImageDescriptor(std::span<const Word, 8> descriptor) {
    return std::ranges::all_of(descriptor, [](Word word) { return word == 0; });
}

constexpr bool IsNullBufferDescriptor(const std::array<Word, 4>& descriptor) {
    return descriptor == std::array<Word, 4>{};
}

// A trace is private to one replay invocation, not shader-visible memory.
// The host uses its physical byte ranges to validate draw-wide ordering.
inline constexpr Word DrawTraceCapacity = 4096;
inline constexpr Word DrawTraceRecordWords = 4;
inline constexpr Word DrawTracePayloadWords = 1 + DrawTraceCapacity * DrawTraceRecordWords;
// Immutable adapter policy: one skip-read bit for each raw binding.
// Zero preserves the original conservative tracking policy.
inline constexpr Word DrawTracePolicyWords = 4;
inline constexpr Word DrawTraceWords = DrawTracePayloadWords + DrawTracePolicyWords;
constexpr bool DrawTraceSkipRead(std::span<const Word> trace, Word binding) {
    return trace.size() == DrawTraceWords && binding < DrawTracePolicyWords * 32 &&
           (trace[DrawTracePayloadWords + binding / 32] & (1u << (binding % 32))) != 0;
}
inline bool SetDrawTraceSkipRead(std::span<Word> trace, Word binding) {
    if (trace.size() != DrawTraceWords || binding >= DrawTracePolicyWords * 32)
        return false;
    trace[DrawTracePayloadWords + binding / 32] |= 1u << (binding % 32);
    return true;
}
inline constexpr Word DrawTraceRead = 1;
inline constexpr Word DrawTraceExclusive = 2;
// Pure stores do not observe the overwritten value. The host
// may admit overlapping invocations only if their final bytes agree.
inline constexpr Word DrawTraceStore = 19;
inline constexpr Word DrawTraceMaxClass = DrawTraceStore;
inline constexpr Word DrawTraceImageTag = 0x80000000u;
inline constexpr Word DrawTraceImageRunMask = 0xffffu;
// Image access records may describe a pure store to selected canonical
// channels. The marker is image-only; raw buffer records keep their compact
// access classes and reject this encoding.
inline constexpr Word DrawTraceImageChannelStoreTag = 1u << 30;
inline constexpr Word DrawTraceImageChannelMaskShift = 8;
inline constexpr Word DrawTraceImageChannelMaskBits = 0xfu << DrawTraceImageChannelMaskShift;
constexpr Word DrawTraceImageChannelStoreAccess(Word channels) {
    return DrawTraceImageChannelStoreTag | (channels << DrawTraceImageChannelMaskShift) |
           DrawTraceStore;
}
constexpr bool IsDrawTraceImageChannelStore(Word access) {
    constexpr Word allowed = DrawTraceImageChannelStoreTag | DrawTraceImageChannelMaskBits | 0xffu;
    return (access & DrawTraceImageChannelStoreTag) && !(access & ~allowed) &&
           (access & 0xffu) == DrawTraceStore &&
           ((access & DrawTraceImageChannelMaskBits) >> DrawTraceImageChannelMaskShift) != 0;
}
constexpr Word DrawTraceImageChannelStoreMask(Word access) {
    return (access & DrawTraceImageChannelMaskBits) >> DrawTraceImageChannelMaskShift;
}
constexpr bool IsDrawTraceImage(Word tag) {
    return (tag & ~DrawTraceImageRunMask) == DrawTraceImageTag;
}
inline constexpr Word DrawTraceWholeImage = ~Word{0};

constexpr Word DrawTraceAtomicClass(AtomicFunction fn, Word width, bool returning) {
    // A non-returning exchange is a full overwrite; its old value
    // cannot affect shader execution. The host certifies equal final
    // bytes/texels just as for ordinary stores.
    if (!returning && fn == AtomicFunction::Swap)
        return DrawTraceStore;
    const Word reduction = returning ? 0u : IntegerReductionClass(fn, width);
    return reduction ? reduction + DrawTraceExclusive : DrawTraceExclusive;
}

inline std::optional<std::span<Word>> FindDrawTrace(std::span<RawBufferView> buffers) {
    RawBufferView* trace = nullptr;
    for (auto& binding : buffers) {
        if (binding.kind != ResourceKind::DrawBufferTrace)
            continue;
        if (trace || binding.data.size() != DrawTraceWords ||
            binding.data[0] > DrawTraceCapacity || binding.sgpr ||
            binding.descriptor != std::array<Word, 4>{} || binding.read_only ||
            binding.scalar_readable || binding.image_alias)
            return std::nullopt;
        trace = &binding;
    }
    if (!trace)
        return std::span<Word>{};
    const auto x = reinterpret_cast<std::uintptr_t>(trace->data.data());
    for (const auto& other : buffers) {
        if (&other == trace || other.data.empty())
            continue;
        const auto y = reinterpret_cast<std::uintptr_t>(other.data.data());
        if (x <= y ? y - x < trace->data.size_bytes() : x - y < other.data.size_bytes())
            return std::nullopt;
    }
    return trace->data;
}

template <typename Address>
Status RecordDrawBufferTrace(std::span<RawBufferView> buffers,
                             const std::array<Word, 4>& descriptor,
                             std::span<const Address> offsets, Mask active,
                             Word scale, Word bytes, Word access, Word binding_index) {
    const auto trace = FindDrawTrace(buffers);
    if (!trace)
        return Status::InvalidProgram;
    if (offsets.size() > Width || (active & ~ValidMask(static_cast<unsigned>(offsets.size()))))
        return Status::InvalidProgram;
    if (trace->empty())
        return Status::Advanced;
    if (binding_index >= buffers.size())
        return Status::InvalidProgram;
    if (access == DrawTraceRead && DrawTraceSkipRead(*trace, binding_index))
        return Status::Advanced;
    auto data = *trace;
    Word cursor = data[0];
    if (cursor > DrawTraceCapacity || std::popcount(active) > DrawTraceCapacity - cursor ||
        !bytes || bytes > 64 || !access || access > DrawTraceMaxClass)
        return Status::InvalidProgram;
    const Mask base = descriptor[0] | (Mask{descriptor[1] & 255u} << 32);
    for (Word lane = 0; lane < offsets.size(); ++lane) {
        if (!(active & LaneBit(lane)))
            continue;
        const Mask offset = Mask{offsets[lane]} * scale;
        if (offset >= BufferAddressLimit - base || bytes > BufferAddressLimit - base - offset)
            return Status::MemoryFault;
    }
    for (Word lane = 0; lane < offsets.size(); ++lane) {
        if (!(active & LaneBit(lane)))
            continue;
        const Mask address = base + Mask{offsets[lane]} * scale;
        const Word at = 1 + cursor++ * DrawTraceRecordWords;
        data[at] = static_cast<Word>(address);
        data[at + 1] = static_cast<Word>(address >> 32);
        data[at + 2] = bytes;
        data[at + 3] = access;
    }
    data[0] = cursor;
    return Status::Advanced;
}

// The interpreter's lane-number arbitration is not a guest hardware
// ordering guarantee. When a draw records memory effects, colliding
// atomic lanes need a reduction proof or an explicit architectural
// ordering contract. Keep non-draw reference behavior unchanged.
template <typename Address, typename Value>
bool DrawAtomicLanesAdmissible(std::span<const Address> addresses,
                               std::span<const Value> values, Mask active, Word access) {
    if (addresses.size() != values.size() || addresses.size() > Width)
        return false;
    if (access > DrawTraceExclusive && access != DrawTraceStore)
        return true;
    // A non-returning exchange can also commute when every colliding
    // lane overwrites the entire operand with the same value. Returning
    // operations still need an actual guest arbitration guarantee.
    for (Word lane = 0; lane < addresses.size(); ++lane) {
        if (!(active & LaneBit(lane)))
            continue;
        for (Word prior = 0; prior < lane; ++prior)
            if ((active & LaneBit(prior)) && addresses[prior] == addresses[lane] &&
                (access != DrawTraceStore || values[prior] != values[lane]))
                return false;
    }
    return true;
}

// Only identity-selected R32 integer texels have a certified, complete
// physical atomic field. Other image representations remain exclusive.
constexpr bool DrawImageAtomicField(Word word1, Word word3) {
    const Word data = (word1 >> 20) & 63u;
    const Word number = (word1 >> 26) & 15u;
    return data == 4u && (number == 4u || number == 5u) && (word3 & 7u) == 4u;
}

constexpr Word DrawImageAtomicAccess(AtomicFunction fn, bool returning, Word word1, Word word3) {
    return DrawImageAtomicField(word1, word3) ? DrawTraceAtomicClass(fn, 1, returning)
                                             : DrawTraceExclusive;
}

// Image records share the bounded invocation trace. They name the
// validated low descriptor table entry and a view-relative texel offset.
// Raw accesses use per-lane offsets. Sampled accesses use a staged tap list.
inline Status RecordDrawImageTrace(std::span<RawBufferView> resources, Word binding,
                                   std::span<const Word> offsets, Mask active,
                                   bool whole_view, Word access) {
    const auto trace = FindDrawTrace(resources);
    if (!trace)
        return Status::InvalidProgram;
    if (offsets.size() > Width || (active & ~ValidMask(static_cast<unsigned>(offsets.size()))))
        return Status::InvalidProgram;
    if (trace->empty())
        return Status::Advanced;
    const bool channel_store = IsDrawTraceImageChannelStore(access);
    if (binding >= resources.size() || !access ||
        (!channel_store && access > DrawTraceExclusive + 8 && access != DrawTraceStore) ||
        (whole_view && (access != DrawTraceRead || channel_store)))
        return Status::InvalidProgram;
    if (access == DrawTraceRead && DrawTraceSkipRead(*trace, binding))
        return Status::Advanced;
    auto data = *trace;
    Word cursor = data[0];
    const Word entries = whole_view ? 1u : static_cast<Word>(std::popcount(active));
    if (cursor > DrawTraceCapacity || entries > DrawTraceCapacity - cursor)
        return Status::InvalidProgram;
    const auto record = [&](Word offset) {
        const Word at = 1 + cursor++ * DrawTraceRecordWords;
        data[at] = binding;
        data[at + 1] = DrawTraceImageTag;
        data[at + 2] = offset;
        data[at + 3] = access;
    };
    if (whole_view)
        record(DrawTraceWholeImage);
    else
        for (Word lane = 0; lane < offsets.size(); ++lane)
            if (active & LaneBit(lane))
                record(offsets[lane]);
    data[0] = cursor;
    return Status::Advanced;
}

// A sampling instruction can access at most two mip levels and eight
// volume taps per lane (a seamless cube corner expands to three faces).
// Stage at most 24 distinct texels per lane, deduplicating component reads.
// Nothing is written to the trace until the entire instruction succeeds.
inline constexpr Word DrawSampleLaneTaps = 24;
inline constexpr Word DrawSampleTaps = Width * DrawSampleLaneTaps;

class DrawSampleTrace {
public:
    explicit DrawSampleTrace(bool enabled) : enabled{enabled} {}
    void BeginLane() { first = count; }
    void Tap(Word offset) {
        if (!enabled || overflow)
            return;
        for (Word i = first; i < count; ++i)
            if (offsets[i] == offset)
                return;
        if (count == offsets.size() || count - first == DrawSampleLaneTaps) {
            overflow = true;
            return;
        }
        offsets[count++] = offset;
    }
    Status Commit(std::span<RawBufferView> resources, Word binding) {
        if (!enabled)
            return Status::Advanced;
        const auto trace = FindDrawTrace(resources);
        if (!trace || trace->empty() || overflow || binding >= resources.size())
            return Status::InvalidProgram;
        auto data = *trace;
        Word cursor = data[0];
        // Canonicalize across lanes as well as components. Adjacent texels
        // occupy contiguous snapshot words, including across mip slices.
        auto taps = std::span{offsets}.first(count);
        std::ranges::sort(taps);
        const auto visit_runs = [&](auto&& visit) {
            for (Word i = 0; i < count;) {
                const Word start = offsets[i++];
                Word last = start;
                while (i < count && Mask{offsets[i]} <= Mask{last} + 4) {
                    last = offsets[i++];
                }
                visit(start, (last - start) / 4 + 1);
            }
        };
        Word records = 0;
        visit_runs([&](Word, Word) { ++records; });
        if (cursor > DrawTraceCapacity || records > DrawTraceCapacity - cursor)
            return Status::InvalidProgram;
        visit_runs([&](Word start, Word texels) {
            const Word at = 1 + cursor++ * DrawTraceRecordWords;
            data[at] = binding;
            data[at + 1] = DrawTraceImageTag | (texels - 1);
            data[at + 2] = start;
            data[at + 3] = DrawTraceRead;
        });
        data[0] = cursor;
        return Status::Advanced;
    }

private:
    bool enabled{}, overflow{};
    Word first{}, count{};
    std::array<Word, DrawSampleTaps> offsets{};
};

struct BufferAddress {
    static constexpr Word Indexed = 1u << 12;
    static constexpr Word VectorOffset = 1u << 18;
    static constexpr Word NoVector = 1u << 19;
    static constexpr Word ScalarRegister = 1u << 20;
    static constexpr Word OffsetM0 = 2u << 20;
    static constexpr Word ControlLimit = 4u << 20;

    explicit BufferAddress(Mask encoding)
        : control{static_cast<Word>(encoding) &
                  ~(BufferGloballyCoherent | BufferSystemCoherent | BufferTfe)},
          scalar{static_cast<Word>(encoding >> 32)} {}

    bool IsIndexed() const { return control & Indexed; }
    bool HasVectorOffset() const { return control & VectorOffset; }
    bool HasVector() const { return !(control & NoVector); }
    Word Offset() const { return control & 4095u; }

    bool Valid(Word reg) const {
        const Word kind = control & (ScalarRegister | OffsetM0);
        return control < ControlLimit && kind != (ScalarRegister | OffsetM0) &&
               (kind != ScalarRegister || scalar < ScalarRegisters) &&
               (kind != OffsetM0 || scalar == 0) &&
               (HasVector() ? reg < VectorRegisters - Word(HasVectorOffset()) : reg == 0) &&
               (!HasVectorOffset() || (HasVector() && IsIndexed())) &&
               (!IsIndexed() || HasVector());
    }

    bool ValidStride(Word stride, Word bytes, Word alignment = 4) const {
        return IsIndexed() ? stride && !(stride % alignment) && Offset() + bytes <= stride
                           : !stride;
    }

    bool Defined(const WaveState& wave, Word reg, Mask active) const {
        if ((control & ScalarRegister) && !wave.scalar_defined[scalar])
            return false;
        if ((control & OffsetM0) && !wave.m0_defined)
            return false;
        return (!HasVector() || (wave.vector_defined[reg] & active) == active) &&
               (!HasVectorOffset() || (wave.vector_defined[reg + 1] & active) == active);
    }

    std::optional<Word> ByteOffset(const WaveState& wave, Word reg, Word lane, Word stride,
                                   Word bytes, Word alignment = 4) const {
        const Word base = (control & ScalarRegister) ? wave.sgpr[scalar]
                          : (control & OffsetM0)     ? wave.m0
                                                     : scalar;
        Mask offset = Offset();
        if (HasVectorOffset()) {
            offset += wave.vgpr[reg + 1][lane];
        } else if (HasVector() && !IsIndexed()) {
            offset += wave.vgpr[reg][lane];
        }
        if (IsIndexed()) {
            if (offset + bytes > stride)
                return std::nullopt;
            offset += Mask{wave.vgpr[reg][lane]} * stride;
        }
        offset += base;
        if (offset > std::numeric_limits<Word>::max() || offset % alignment != 0)
            return std::nullopt;
        return static_cast<Word>(offset);
    }

    Word control;
    Word scalar;
};

inline constexpr Word BufferFormatShift = 22;
inline constexpr Word BufferFormatMask = 127u << BufferFormatShift;

struct FormattedBufferLayout {
    Word component_bytes, components, number, swizzle;
    bool typed;
    Word packed_format{};

    static std::optional<FormattedBufferLayout> DecodeImageFormat(Word data, Word number,
                                                                   Word swizzle) {
        if (data == 34) {
            if (number != 7)
                return std::nullopt;
            return FormattedBufferLayout{4, 3, number, swizzle, true, 20};
        }
        if (data >= 16 && data <= 19) {
            if (number != 0 && number != 1 && number != 4 && number != 5)
                return std::nullopt;
            // A one-bit SNORM alpha has no positive endpoint. Keep that
            // descriptor outside this codec instead of inventing a mapping.
            if ((data == 17 || data == 18) && number == 1)
                return std::nullopt;
            return FormattedBufferLayout{2, data == 16 ? 3u : 4u, number, swizzle, true, data};
        }
        return Decode(data | (number << 4), 0);
    }

    static std::optional<FormattedBufferLayout> Decode(Word encoding, Word descriptor) {
        const Word code = encoding & 15u;
        const bool typed = code != 0;
        const Word format = typed ? code : (descriptor >> 15) & 15u;
        const Word number = typed ? encoding >> 4 : (descriptor >> 12) & 7u;
        constexpr std::array<Word, 16> component_bytes{0, 1, 2, 1, 4, 2, 0, 0,
                                                      0, 0, 1, 4, 2, 4, 4, 0};
        constexpr std::array<Word, 16> component_count{0, 1, 1, 2, 1, 2, 0, 0,
                                                      0, 0, 4, 2, 4, 3, 4, 0};
        if (!typed && encoding)
            return std::nullopt;
        if (format >= 6 && format <= 9) {
            // Formats 6/7 are unsigned mini-floats. Formats 8/9 have
            // four unequal-width integer/normalized fields. Their
            // logical order follows the guest's low-to-high bit order.
            const bool floating = format <= 7;
            if (floating ? number != 7 : number != 0 && number != 1 &&
                                             number != 4 && number != 5)
                return std::nullopt;
            return FormattedBufferLayout{4, floating ? 3u : 4u, number,
                                         descriptor & 4095u, typed, format};
        }
        const Word bytes = component_bytes[format];
        if (!bytes ||
            (number != 4 && number != 5 && !(number == 7 && bytes >= 2) &&
             !(number <= 1 && bytes <= 2)))
            return std::nullopt;
        return FormattedBufferLayout{bytes, component_count[format], number, descriptor & 4095u,
                                     typed};
    }

    Word Bytes() const {
        if (packed_format >= 16 && packed_format <= 19)
            return 2;
        return packed_format ? 4u : components * component_bytes;
    }

    Word FieldBits(Word channel) const {
        switch (packed_format) {
        case 6: return channel == 2 ? 10u : 11u;
        case 7: return channel == 0 ? 10u : 11u;
        case 8: return channel == 0 ? 2u : 10u;
        case 9: return channel == 3 ? 2u : 10u;
        case 16: return channel == 1 ? 6u : 5u;
        case 17:
        case 18: return channel == 3 ? 1u : 5u;
        case 19: return 4u;
        case 20: return 9u;
        default: return component_bytes * 8;
        }
    }

    Word FieldShift(Word channel) const {
        switch (packed_format) {
        case 16: return std::array{11u, 5u, 0u}[channel];
        case 17: return std::array{10u, 5u, 0u, 15u}[channel];
        case 18: return std::array{11u, 6u, 1u, 0u}[channel];
        case 19: return std::array{4u, 8u, 12u, 0u}[channel];
        case 20: return channel * 9u;
        default: break;
        }
        Word shift = 0;
        for (Word k = 0; k < channel; ++k)
            shift += FieldBits(k);
        return shift;
    }

    Mask BitAddress(Word address, Word channel) const {
        return Mask{address} * 8 + FieldShift(channel);
    }

    static Word FieldMask(Word bits) {
        return bits == 32 ? ~Word{0} : (1u << bits) - 1u;
    }

    static Word DecodeSharedExponent(Word packed, Word channel) {
        const Word mantissa = (packed >> (channel * 9u)) & 0x1ffu;
        const int exponent = static_cast<int>(packed >> 27u) - 24;
        return std::bit_cast<Word>(std::ldexp(static_cast<float>(mantissa), exponent));
    }

    // 10- and 11-bit unsigned floating values have the binary16 exponent
    // layout with fewer fraction bits. Quantize directly from binary32
    // (not via binary16, which would introduce double rounding).
    static std::optional<Word> EncodeUnsignedFloat(Word value, Word bits) {
        const Word magnitude = value & 0x7fffffffu;
        if (magnitude == 0)
            return 0u;
        if ((value & 0x80000000u) || magnitude >= 0x7f800000u)
            return std::nullopt;
        const Word mantissa = bits - 5;
        const Word exponent = (magnitude >> 23) & 255u;
        if (!exponent)
            return 0u;
        if (exponent >= 143)
            return std::nullopt;
        const Word shift = 23u - mantissa + (exponent < 113 ? 113u - exponent : 0u);
        if (shift >= 32)
            return 0u;
        const Word sig = (magnitude & 0x7fffffu) | 0x800000u;
        const Word quotient = sig >> shift;
        const Word remainder = sig & ((1u << shift) - 1u);
        const Word midpoint = 1u << (shift - 1);
        const Word rounded = quotient + Word(remainder > midpoint ||
                                             (remainder == midpoint && (quotient & 1u)));
        const Word encoded = exponent >= 113 ? ((exponent - 113u) << mantissa) + rounded
                                             : rounded;
        if (encoded >= (31u << mantissa))
            return std::nullopt;
        return encoded;
    }

    static Word DecodeUnsignedFloat(Word raw, Word bits) {
        return Float16::ToQuietFloatBits(raw << (16u - 1u - bits));
    }

    static Word Normalize(Word magnitude, Word maximum) {
        if (!magnitude)
            return 0;
        Word exponent = 127;
        while (magnitude < maximum) {
            magnitude <<= 1;
            --exponent;
        }
        Word fraction = 1;
        Word remainder = magnitude - maximum;
        for (Word bit = 0; bit < 23; ++bit) {
            remainder <<= 1;
            fraction <<= 1;
            if (remainder >= maximum) {
                remainder -= maximum;
                fraction |= 1;
            }
        }
        const Word half = remainder << 1;
        fraction += half > maximum || (half == maximum && (fraction & 1u));
        return ((exponent - 1) << 23) + fraction;
    }

    // Only whole-format writes with identity component selection are admitted.
    // Partial writes and swizzled stores need a separate guest format contract.
    bool SupportsStore(Word count) const {
        if (count != components)
            return false;
        if (typed)
            return true;
        for (Word channel = 0; channel < components; ++channel)
            if (((swizzle >> (channel * 3)) & 7u) != 4u + channel)
                return false;
        return true;
    }

    // Round an exact binary32 significand times the integer normalization
    // maximum to nearest-even without host floating-point or denormal modes.
    std::optional<Word> Encode(Word value, Word channel = 0) const {
        if (channel >= components)
            return std::nullopt;
        if (packed_format == 20)
            return std::nullopt;
        const Word bits = FieldBits(channel);
        if (packed_format && number == 7)
            return EncodeUnsignedFloat(value, bits);
        if (bits == 32)
            return value;
        const Word mask = FieldMask(bits);
        if (number == 4) {
            // Keep out-of-range integer conversion outside the admitted profile.
            if (value > mask)
                return std::nullopt;
            return value;
        }
        if (number == 5) {
            const Word truncated = value & mask;
            const Word sign = 1u << (bits - 1);
            if (((truncated ^ sign) - sign) != value)
                return std::nullopt;
            return truncated;
        }
        const Word magnitude = value & 0x7fffffffu;
        if (magnitude >= 0x7f800000u)
            return std::nullopt;
        if (number == 7) {
            const Word half = Float16::FromFloatBits(value, Float16::Rounding::NearestEven);
            if ((half & 0x7c00u) == 0x7c00u)
                return std::nullopt;
            return half;
        }
        if (number == 0 && (value & 0x80000000u))
            return 0;
        const Word maximum = number == 0 ? mask : mask >> 1;
        const Word quantized = Float32::QuantizeUnitMagnitude(magnitude, maximum);
        return (number == 1 && (value & 0x80000000u) ? 0u - quantized : quantized) & mask;
    }

    void Store(std::span<Word> data, Word address, Word channel, Word value) const {
        if (packed_format) {
            const Word pixel_shift = packed_format >= 16 && packed_format <= 19
                                         ? (address & 2u) * 8u
                                         : 0u;
            const Word shift = FieldShift(channel) + pixel_shift;
            const Word mask = FieldMask(FieldBits(channel));
            auto& target = data[address / 4];
            target = (target & ~(mask << shift)) | ((value & mask) << shift);
            return;
        }
        const Word at = address + channel * component_bytes;
        if (component_bytes == 4) {
            data[at / 4] = value;
            return;
        }
        const Word shift = (at & 3u) * 8;
        const Word mask = (1u << (component_bytes * 8)) - 1;
        auto& word = data[at / 4];
        word = (word & ~(mask << shift)) | ((value & mask) << shift);
    }

    Word Read(std::span<const Word> data, Word address, Word channel) const {
        Word select = typed ? 4 + channel : (swizzle >> (channel * 3)) & 7u;
        if (select == 3)
            select = components == 1 ? 4u : 0u;
        if (select < 4) {
            if (select == 1)
                return number == 4 || number == 5 ? 1u : 0x3f800000u;
            return Word(select == 2);
        }
        const Word component = typed ? select - 4 : (select - 4) % components;
        if (component >= components)
            return 0;
        if (packed_format == 20)
            return DecodeSharedExponent(data[address / 4], component);
        const Word bits = FieldBits(component);
        const Word mask = FieldMask(bits);
        const Word at = packed_format ? address : address + component * component_bytes;
        if (bits == 32)
            return data[at / 4];
        const Word pixel_shift = packed_format >= 16 && packed_format <= 19
                                     ? (address & 2u) * 8u
                                     : 0u;
        const Word shift = packed_format ? FieldShift(component) + pixel_shift :
                                           (at & 3u) * 8;
        const Word value = (data[at / 4] >> shift) & mask;
        if (number == 7)
            return packed_format ? DecodeUnsignedFloat(value, bits) :
                                   Float16::ToQuietFloatBits(value);
        const bool negative = (number == 1 || number == 5) && (value & (1u << (bits - 1)));
        if (number == 4 || number == 5)
            return negative ? value | ~mask : value;
        const Word maximum = number == 0 ? mask : mask >> 1;
        const Word magnitude = negative ? std::min(maximum, (0u - value) & mask) : value;
        return Normalize(magnitude, maximum) | (negative ? 0x80000000u : 0u);
    }
};

// Storage image formats whose canonical four-dword representation can
// round-trip without losing physical bits. Reject SNORM's redundant -1
// encoding and nonfinite narrow float encodings during physical capture.
struct StorageImageFormat {
    FormattedBufferLayout format;

    static std::optional<StorageImageFormat> Decode(Word descriptor_word1) {
        const Word data = (descriptor_word1 >> 20u) & 63u;
        const Word number = (descriptor_word1 >> 26u) & 15u;
        const bool plain = data == 1u || data == 2u || data == 3u || data == 4u ||
                           data == 5u || data == 10u || data == 11u || data == 12u ||
                           data == 13u || data == 14u;
        const bool integer = number == 4u || number == 5u;
        const bool packed = ((data == 6u || data == 7u) && number == 7u) ||
                            (data == 8u && (number <= 1u || integer)) ||
                            (data == 9u && (number <= 1u || integer)) ||
                            (data >= 16u && data <= 19u) ||
                            (data == 34u && number == 7u);
        if (!(packed || (plain && (number <= 1u || number == 7u || integer))))
            return std::nullopt;
        const auto layout = FormattedBufferLayout::DecodeImageFormat(
            data, number, descriptor_word1 & 4095u);
        if (!layout || (!packed && number == 7u && layout->component_bytes != 2u))
            return std::nullopt;
        return StorageImageFormat{*layout};
    }

    bool Integer() const {
        return format.number == 4u || format.number == 5u;
    }

    Word MissingComponent(Word channel) const {
        return channel == 3 ? (Integer() ? 1u : 0x3f800000u) : 0u;
    }

    std::optional<Word> Canonical(Word value, Word channel) const {
        if (format.packed_format == 20)
            return std::nullopt;
        const auto encoded = format.Encode(value, channel);
        if (!encoded)
            return std::nullopt;
        // Decode the exact field rather than duplicating conversion rules.
        std::array<Word,4> raw{};
        format.Store(raw, 0, channel, *encoded);
        return format.Read(raw, 0, channel);
    }

    // Transfer bytes are explicitly little-endian, independent of the
    // host object representation. Only admit source texels for which the
    // canonical value uniquely reproduces every original physical bit.
    std::optional<std::array<Word, 4>> DecodeTexel(
        std::span<const std::uint8_t> bytes) const {
        if (bytes.size() != format.Bytes())
            return std::nullopt;
        if (format.packed_format == 20) {
            Word packed = 0;
            for (Word b = 0; b < 4; ++b)
                packed |= Word{bytes[b]} << (b * 8u);
            return std::array{FormattedBufferLayout::DecodeSharedExponent(packed, 0),
                              FormattedBufferLayout::DecodeSharedExponent(packed, 1),
                              FormattedBufferLayout::DecodeSharedExponent(packed, 2), packed};
        }
        std::array<Word, 4> raw{}, reencoded{};
        for (Word i = 0; i < bytes.size(); ++i)
            raw[i / 4] |= Word{bytes[i]} << ((i % 4) * 8);
        std::array<Word, 4> result{0, 0, 0, MissingComponent(3)};
        for (Word c = 0; c < format.components; ++c) {
            result[c] = format.Read(raw, 0, c);
            const auto encoded = format.Encode(result[c], c);
            if (!encoded)
                return std::nullopt;
            format.Store(reencoded, 0, c, *encoded);
        }
        if (raw != reencoded)
            return std::nullopt;
        return result;
    }

    std::optional<std::array<std::uint8_t, 16>> EncodeTexel(
        std::span<const Word> words) const {
        if (words.size() != 4)
            return std::nullopt;
        if (format.packed_format == 20) {
            for (Word c = 0; c < 3; ++c)
                if (FormattedBufferLayout::DecodeSharedExponent(words[3], c) != words[c])
                    return std::nullopt;
            std::array<std::uint8_t, 16> bytes{};
            for (Word b = 0; b < 4; ++b)
                bytes[b] = static_cast<std::uint8_t>(words[3] >> (b * 8u));
            return bytes;
        }
        std::array<Word, 4> raw{};
        for (Word c = 0; c < format.components; ++c) {
            const auto encoded = format.Encode(words[c], c);
            if (!encoded)
                return std::nullopt;
            format.Store(raw, 0, c, *encoded);
            // The executor must have already applied the storage format's
            // quantization. A noncanonical GPU result must not be rounded
            // again at guest writeback.
            if (format.Read(raw, 0, c) != words[c])
                return std::nullopt;
        }
        for (Word c = format.components; c < 4; ++c)
            if (words[c] != MissingComponent(c))
                return std::nullopt;
        std::array<std::uint8_t, 16> bytes{};
        for (Word i = 0; i < format.Bytes(); ++i)
            bytes[i] = static_cast<std::uint8_t>(raw[i / 4] >> ((i % 4) * 8));
        return bytes;
    }

    // These buffers are draw/dispatch-private staging spans. Callers discard
    // all staged output on failure; guest allocations are never passed in.
    bool DecodeTexels(std::span<const std::uint8_t> bytes, std::span<Word> words) const {
        if (words.size() % 4 || bytes.size() % format.Bytes() ||
            words.size() / 4 != bytes.size() / format.Bytes())
            return false;
        for (std::size_t p = 0; p < words.size() / 4; ++p) {
            const auto decoded = DecodeTexel(bytes.subspan(p * format.Bytes(), format.Bytes()));
            if (!decoded)
                return false;
            std::ranges::copy(*decoded, words.begin() + p * 4);
        }
        return true;
    }

    bool EncodeTexels(std::span<const Word> words, std::span<std::uint8_t> bytes) const {
        if (words.size() % 4 || bytes.size() % format.Bytes() ||
            words.size() / 4 != bytes.size() / format.Bytes())
            return false;
        for (std::size_t p = 0; p < words.size() / 4; ++p) {
            const auto encoded = EncodeTexel(words.subspan(p * 4, 4));
            if (!encoded)
                return false;
            std::ranges::copy(std::span{*encoded}.first(format.Bytes()),
                              bytes.begin() + p * format.Bytes());
        }
        return true;
    }

    bool Convert(std::array<Word, 4>& values, Word mask) const {
        // Store operands are compacted in VGPR order; dmask names the target
        // texel channel for each successive source operand.
        if (!mask || (mask >> format.components))
            return false;
        auto converted = std::array<Word, 4>{};
        Word source = 0;
        for (Word channel = 0; channel < format.components; ++channel) {
            if (!(mask & (1u << channel)))
                continue;
            const auto value = Canonical(values[source++], channel);
            if (!value)
                return false;
            converted[channel] = *value;
        }
        values = converted;
        return true;
    }
};

// Convert through the physical little-endian texel, never through a
// floating cast. A coherent snapshot may expose a different component
// partition (e.g. R32_UINT and RGBA8_UNORM). Every physical bit survives.
struct CoherentImageCodec {
    StorageImageFormat codec;
    bool raw32{};

    static std::optional<CoherentImageCodec> Decode(Word word1) {
        const Word bytes = FlatImageSnapshot::CoherentBytes(word1);
        if (!bytes)
            return std::nullopt;
        const Word data = (word1 >> 20u) & 63u;
        const Word number = (word1 >> 26u) & 15u;
        if (const auto narrow = StorageImageFormat::Decode(word1))
            return CoherentImageCodec{*narrow, false};
        const auto format = FormattedBufferLayout::Decode(data | (number << 4u), 0);
        if (!format || format->component_bytes != 4 || format->Bytes() != bytes)
            return std::nullopt;
        return CoherentImageCodec{StorageImageFormat{*format}, true};
    }

    Word Bytes() const { return codec.format.Bytes(); }

    // The raw 32-bit ABI historically supplies integer 1 in an absent
    // alpha channel, even for a float view. Retain that ABI here; only
    // actual components have physical bits.
    std::optional<std::array<std::uint8_t, 16>> Encode(std::span<const Word> words) const {
        if (words.size() != 4)
            return std::nullopt;
        if (!raw32)
            return codec.EncodeTexel(words);
        std::array<std::uint8_t, 16> result{};
        for (Word c = 0; c < codec.format.components; ++c)
            for (Word b = 0; b < 4; ++b)
                result[c * 4 + b] = static_cast<std::uint8_t>(words[c] >> (8 * b));
        for (Word c = codec.format.components; c < 4; ++c)
            if (words[c] != (c == 3 ? 1u : 0u))
                return std::nullopt;
        return result;
    }

    std::optional<std::array<Word, 4>> Decode(std::span<const std::uint8_t> bytes) const {
        if (bytes.size() != Bytes())
            return std::nullopt;
        if (!raw32)
            return codec.DecodeTexel(bytes);
        std::array<Word, 4> result{0, 0, 0, 1};
        for (Word c = 0; c < codec.format.components; ++c) {
            result[c] = 0;
            for (Word b = 0; b < 4; ++b)
                result[c] |= Word{bytes[c * 4 + b]} << (8 * b);
        }
        return result;
    }
};

// Packed image operations transfer physical little-endian texel words rather
// than the typed components used by IMAGE_LOAD and IMAGE_STORE. Restrict this
// candidate to lossless snapshot codecs and complete packed stores.
struct PackedImageTransfer {
    CoherentImageCodec codec;

    static std::optional<PackedImageTransfer> Describe(Word word1, Word word3) {
        const auto decoded = CoherentImageCodec::Decode(word1);
        if (!decoded || !decoded->Bytes() || decoded->Bytes() > 16)
            return std::nullopt;
        for (Word c = 0; c < decoded->codec.format.components; ++c)
            if (((word3 >> (c * 3)) & 7u) != c + 4u)
                return std::nullopt;
        return PackedImageTransfer{*decoded};
    }

    Word WordCount() const { return (codec.Bytes() + 3) / 4; }
    Word FullMask() const { return (1u << WordCount()) - 1u; }

    bool Accepts(Word mask, bool store) const {
        return mask && !(mask & ~FullMask()) && (!store || mask == FullMask());
    }

    std::optional<std::array<Word, 4>> Load(std::span<const Word> canonical,
                                           bool sign) const {
        const auto raw = codec.Encode(canonical);
        if (!raw)
            return std::nullopt;
        std::array<Word, 4> packed{};
        for (Word b = 0; b < codec.Bytes(); ++b)
            packed[b / 4] |= Word{(*raw)[b]} << ((b % 4) * 8);
        if (sign && codec.Bytes() < 4) {
            const Word bits = codec.Bytes() * 8;
            if (packed[0] & (1u << (bits - 1)))
                packed[0] |= ~0u << bits;
        }
        return packed;
    }

    std::optional<std::array<Word, 4>> Store(std::span<const Word> packed) const {
        if (packed.size() != WordCount())
            return std::nullopt;
        std::array<std::uint8_t, 16> raw{};
        for (Word b = 0; b < codec.Bytes(); ++b)
            raw[b] = static_cast<std::uint8_t>(packed[b / 4] >> ((b % 4) * 8));
        return codec.Decode(std::span{raw}.first(codec.Bytes()));
    }
};

struct CoherentImageTransfer {
    std::optional<CoherentImageCodec> source;
    std::optional<CoherentImageCodec> target;

    static std::optional<CoherentImageTransfer> Describe(Word a, Word b) {
        // Identical format fields use the existing canonical ABI, also
        // for formats outside the bit-preserving reinterpretation set.
        constexpr Word format_mask = 1023u << 20u;
        if ((a & format_mask) == (b & format_mask))
            return CoherentImageTransfer{};
        const auto from = CoherentImageCodec::Decode(a);
        const auto to = CoherentImageCodec::Decode(b);
        if (!from || !to || from->Bytes() != to->Bytes())
            return std::nullopt;
        return CoherentImageTransfer{from, to};
    }

    std::optional<std::array<Word, 4>> Texel(std::span<const Word> words) const {
        if (words.size() != 4)
            return std::nullopt;
        if (!source) {
            std::array<Word, 4> result{};
            std::ranges::copy(words, result.begin());
            return result;
        }
        const auto bytes = source->Encode(words);
        if (!bytes)
            return std::nullopt;
        return target->Decode(std::span{*bytes}.first(source->Bytes()));
    }

    bool Equal(std::span<const Word> a, std::span<const Word> b) const {
        if (a.size() != b.size() || a.size() % 4)
            return false;
        if (!source)
            return std::ranges::equal(a, b);
        for (std::size_t p = 0; p < a.size(); p += 4) {
            const auto converted = Texel(a.subspan(p, 4));
            if (!converted || !std::ranges::equal(*converted, b.subspan(p, 4)))
                return false;
        }
        return true;
    }

    bool Valid(std::span<const Word> words) const {
        if (words.size() % 4)
            return false;
        if (!source)
            return true;
        for (std::size_t p = 0; p < words.size(); p += 4)
            if (!Texel(words.subspan(p, 4)))
                return false;
        return true;
    }

    // Call only after Valid on the same immutable source. Publication
    // itself cannot fail after another destination has been modified.
    void CopyValidated(std::span<const Word> a, std::span<Word> b) const {
        if (!source) {
            if (a.data() != b.data())
                std::ranges::copy(a, b.begin());
            return;
        }
        for (std::size_t p = 0; p < a.size(); p += 4) {
            const auto converted = Texel(a.subspan(p, 4));
            std::ranges::copy(*converted, b.begin() + p);
        }
    }
};

enum class LdsMode {
    Reference,
    GuestWorkgroup,
    FragmentLanePrivate,
};

inline bool IsLanePrivateLdsAccess(const Instruction& inst) {
    return inst.op == Op::LdsRead32 || inst.op == Op::LdsWrite32 || inst.op == Op::LdsTransfer ||
           inst.op == Op::LdsAtomicAdd32 ||
           (inst.op == Op::LdsWideAccess && ((inst.imm >> 17) & 3u) <= 2);
}

class WorkgroupState {
public:
    static constexpr unsigned MaxInvocations = 1024;
    static constexpr unsigned MaxLdsBytes = 65536;

    WorkgroupState(unsigned invocations, unsigned lds_bytes, LdsMode lds_mode = LdsMode::Reference)
        : lds_mode{lds_mode} {
        if (invocations == 0 || invocations > MaxInvocations || lds_bytes > MaxLdsBytes ||
            lds_bytes % sizeof(Word) != 0 ||
            (HasLanePrivateLds() && (!lds_bytes || invocations > Width))) {
            return;
        }
        for (unsigned base = 0; base < invocations; base += Width) {
            waves.emplace_back(std::min(Width, invocations - base));
        }
        const bool multiple_waves = waves.size() > 1;
        for (auto& wave : waves)
            wave.in_thread_group = multiple_waves;
        waiting.resize(waves.size());
        lds.resize(lds_bytes / sizeof(Word));
        defined.resize(lds.size());
    }

    bool IsValid() const {
        return !waves.empty();
    }

    std::span<WaveState> Waves() {
        return waves;
    }

    std::span<const WaveState> Waves() const {
        return waves;
    }

    std::size_t BarrierGeneration() const {
        return generation;
    }

    std::size_t Cursor() const {
        return cursor;
    }

    std::size_t OrderedWave(Word slot) const {
        return ordered_waves.at(slot);
    }

    bool IsWaiting(std::size_t wave) const {
        return waiting.at(wave);
    }

    std::size_t LdsWords() const {
        return lds.size();
    }

    Word LdsValue(std::size_t index) const {
        return lds.at(index);
    }

    bool LdsDefined(std::size_t index) const {
        return LdsDefinedBytes(index) == 15;
    }

    Word LdsDefinedBytes(std::size_t index) const {
        return LdsState(index) & 15u;
    }

    Word LdsState(std::size_t index) const {
        return defined.at(index);
    }

    bool HasLanePrivateLds() const {
        return lds_mode == LdsMode::FragmentLanePrivate;
    }

    bool UsesGuestLdsBound() const {
        return lds_mode != LdsMode::Reference;
    }

    Word InvocationCount() const {
        Word count = 0;
        for (const auto& wave : waves)
            count += static_cast<Word>(std::popcount(wave.valid));
        return count;
    }

    void SetMemtime(Mask value) {
        for (auto& wave : waves)
            wave.SetMemtime(value);
    }

    bool InitializeLds(unsigned byte_address, Word value, Word defined_bytes = 15) {
        if (HasLanePrivateLds() || defined_bytes > 15 || byte_address % sizeof(Word) != 0 ||
            byte_address / sizeof(Word) >= lds.size()) {
            return false;
        }
        const auto index = byte_address / sizeof(Word);
        lds[index] = value;
        defined[index] = defined_bytes;
        return true;
    }

    Status StepOne(std::span<const Instruction> code, std::span<RawBufferView> buffers = {}) {
        if (!IsValid()) {
            return Status::InvalidProgram;
        }
        // Candidate virtual MEMTIME is a group-wide issue clock. Increment it
        // once per scheduler slot so every wave observes the same timebase,
        // including when another wave is selected or sleeping.
        for (auto& wave : waves)
            wave.AdvanceMemtime();
        for (auto& wave : waves) {
            if (wave.sleep_ticks != 0)
                --wave.sleep_ticks;
        }
        std::size_t index = waves.size();
        Word highest_priority = 0;
        for (std::size_t attempt = 0; attempt < waves.size(); ++attempt) {
            const std::size_t candidate = cursor;
            cursor = (cursor + 1) % waves.size();
            const auto& candidate_wave = waves[candidate];
            if (candidate_wave.halted || waiting[candidate] || candidate_wave.sleep_ticks != 0) {
                continue;
            }
            // DS_ORDERED_COUNT is ordered by guest wave creation order for
            // each OFFSET0 word. A later wave cannot consume this counter
            // before its slot reaches that wave, regardless of priority.
            if (candidate_wave.pc < code.size() &&
                IsOrderedGdsInstruction(code[candidate_wave.pc])) {
                const Word slot = GdsOrderedCounterSlot(code[candidate_wave.pc]);
                auto& next = ordered_waves[slot];
                for (std::size_t skipped = 0;
                     skipped < waves.size() && waves[next].halted; ++skipped)
                    next = (next + 1) % waves.size();
                if (candidate != next)
                    continue;
            }
            if (index == waves.size() || candidate_wave.priority > highest_priority) {
                index = candidate;
                highest_priority = candidate_wave.priority;
            }
        }
        if (index == waves.size()) {
            const auto prior_generation = generation;
            const auto status = ResolveBarrier(code, buffers);
            if (status != Status::Advanced || generation != prior_generation)
                return status;
            if (std::ranges::any_of(waves, [](const WaveState& wave) {
                    return !wave.halted && wave.sleep_ticks != 0;
                }))
                return Status::Advanced;
            return std::ranges::any_of(waiting, [](bool value) { return value; })
                       ? Status::BarrierMismatch
                       : Status::InvalidProgram;
        }
        auto& wave = waves[index];
        {
            if (wave.pc >= code.size() || (wave.exec & ~wave.valid)) {
                return Status::InvalidProgram;
            }
            const auto inst = code[wave.pc];
            if (wave.vskip && IsVectorInstruction(inst)) {
                ++wave.pc;
                return ResolveBarrier(code, buffers);
            }
            switch (inst.op) {
            case Op::Barrier:
                if (HasLanePrivateLds())
                    return Status::InvalidProgram;
                waiting[index] = true;
                break;
            case Op::PatchMemoryTransfer: {
                const auto status = StepPatchMemory(wave, inst, buffers);
                if (status != Status::Advanced)
                    return status;
                break;
            }
            case Op::ImageStore2D:
            case Op::ImageAtomic2D: {
                const auto status = StepImageWrite(wave, inst, buffers);
                if (status != Status::Advanced)
                    return status;
                break;
            }
            case Op::GeometryRead:
            case Op::GeometryEmit: {
                if (waves.size() != 1)
                    return Status::InvalidProgram;
                const auto status = StepGeometry(wave, inst, buffers);
                if (status != Status::Advanced)
                    return status;
                break;
            }
            case Op::TessFactorStore: {
                const auto status = StepTessFactorStore(wave, inst, buffers);
                if (status != Status::Advanced)
                    return status;
                break;
            }
            case Op::ImageLoad2D: {
                const auto status = StepImageLoad(wave, inst, buffers);
                if (status != Status::Advanced)
                    return status;
                break;
            }
            case Op::ScalarMemoryRead: {
                const auto status = StepScalarMemoryRead(wave, inst, buffers);
                if (status != Status::Advanced)
                    return status;
                break;
            }
            case Op::Gws: {
                RawBufferView* binding = nullptr;
                for (auto& resource : buffers) {
                    if (resource.kind != ResourceKind::GwsSnapshot)
                        continue;
                    if (binding || resource.descriptor != std::array<Word, 4>{} ||
                        resource.sgpr || resource.scalar_readable || resource.read_only ||
                        resource.image_alias || !resource.gds_group)
                        return Status::InvalidProgram;
                    binding = &resource;
                }
                if (!binding)
                    return Status::InvalidProgram;
                const auto metadata = GwsGdsMetadata(*binding, buffers);
                if (!metadata)
                    return Status::InvalidProgram;
                const auto step = ExecuteGws(binding->data, binding->gds_group - 1,
                                             static_cast<Word>(index), static_cast<Word>(waves.size()),
                                             wave, inst);
                if (step.status != Status::Advanced)
                    return step.status;
                if (step.drained_dispatch) {
                    std::ranges::fill(*metadata, 0u);
                    GwsResetScope(binding->data);
                } else if (step.drained_barrier) {
                    const Word self = (binding->gds_group - 1) *
                                      static_cast<Word>(waves.size()) + static_cast<Word>(index);
                    GwsClearDrainedGroupPhases(binding->data, *metadata, self,
                                              step.resource, step.epoch);
                    GwsReleaseScopedGds(binding->data, *metadata, self,
                                        step.resource, step.epoch, GdsOwnerMask);
                }
                if (step.semaphore_producer)
                    GwsReleaseSemaphoreGds(binding->data, *metadata, step.semaphore_producer,
                                           binding->gds_group, GdsOwnerMask);
                if (step.retired)
                    ++wave.pc;
                // A pending wave yields its turn without marking S_BARRIER
                // arrival. Other waves and workgroups remain runnable.
                break;
            }
            case Op::GdsAccess32:
            case Op::GdsAccess64: {
                const auto status = StepGdsAccess(wave, inst, buffers, index, waves.size());
                if (status != Status::Advanced)
                    return status;
                if (IsOrderedGdsInstruction(inst) &&
                    (static_cast<Word>(inst.imm >> 32) & GdsOrderedDone) &&
                    (wave.exec & wave.export_lanes))
                    AdvanceOrderedWave(GdsOrderedCounterSlot(inst));
                break;
            }
            case Op::ScalarBufferRead:
            case Op::BufferTransfer:
            case Op::FormattedBufferRead: {
                const auto status = StepBufferTransfer(wave, inst, buffers);
                if (status != Status::Advanced)
                    return status;
                break;
            }
            case Op::BufferRead32:
            case Op::BufferWrite32:
            case Op::BufferAtomic32:
            case Op::BufferAtomic64: {
                if (buffers.empty())
                    return Status::InvalidProgram;
                const auto status = StepBuffer(wave, inst, buffers);
                if (status != Status::Advanced)
                    return status;
                break;
            }
            case Op::LdsTransfer: {
                const auto status = StepLdsTransfer(wave, inst);
                if (status != Status::Advanced)
                    return status;
                break;
            }
            case Op::LdsSource2: {
                const auto status = StepLdsSource2(wave, inst);
                if (status != Status::Advanced)
                    return status;
                break;
            }
            case Op::LdsWideAccess: {
                if (HasLanePrivateLds() && !IsLanePrivateLdsAccess(inst))
                    return Status::InvalidProgram;
                const auto status = StepLdsWide(wave, inst);
                if (status != Status::Advanced)
                    return status;
                break;
            }
            case Op::LdsRead32:
            case Op::LdsWrite32:
            case Op::LdsAtomicAdd32: {
                const auto result = StepLds(wave, inst);
                if (result != Status::Advanced) {
                    return result;
                }
                break;
            }
            default: {
                const auto result = Step(wave, code, false);
                if (result != Status::Advanced && result != Status::Halted) {
                    return result;
                }
                break;
            }
            }
            return ResolveBarrier(code, buffers);
        }
    }

    Status Run(std::span<const Instruction> code, std::size_t budget,
               std::span<RawBufferView> buffers = {}) {
        if (!IsValid()) {
            return Status::InvalidProgram;
        }
        if (std::ranges::all_of(waves, [](const auto& wave) { return wave.halted; })) {
            return Status::Halted;
        }
        while (budget--) {
            const auto status = StepOne(code, buffers);
            if (status != Status::Advanced) {
                return status;
            }
        }
        return Status::BudgetExhausted;
    }

    Status Run(std::span<const Instruction> code, std::size_t budget, RawBufferView* buffer) {
        return Run(code, budget, buffer ? std::span{buffer, 1} : std::span<RawBufferView>{});
    }

private:
    Status ResolveBarrier(std::span<const Instruction> code,
                          std::span<const RawBufferView> buffers) {
        std::size_t arrivals = 0;
        std::size_t halted = 0;
        std::size_t barrier_pc = 0;
        for (std::size_t i = 0; i < waves.size(); ++i) {
            if (waves[i].halted) {
                ++halted;
            } else if (waiting[i]) {
                if (arrivals != 0 && waves[i].pc != barrier_pc) {
                    return Status::BarrierMismatch;
                }
                barrier_pc = waves[i].pc;
                ++arrivals;
            }
        }
        if (halted == waves.size()) {
            return Status::Halted;
        }
        // The CIK compute reference contract releases a barrier when all
        // remaining live waves arrive. S_ENDPGM waves leave the wait set.
        // This is not a certified PS4 graphics-stage barrier policy.
        if (arrivals == waves.size() - halted) {
            if ((halted || code[barrier_pc].imm != BarrierDrainsGds) &&
                std::ranges::any_of(buffers, [](const RawBufferView& buffer) {
                    return buffer.kind == ResourceKind::GdsSynchronizedSnapshot ||
                           buffer.kind == ResourceKind::GdsDispatchSnapshot ||
                           buffer.kind == ResourceKind::GdsDrawSnapshot;
                }))
                return Status::BarrierMismatch;
            for (std::size_t i = 0; i < waves.size(); ++i) {
                if (waiting[i]) {
                    ++waves[i].pc;
                    waiting[i] = false;
                }
            }
            ++generation;
        }
        return Status::Advanced;
    }

    // Descriptor-backed scalar and contiguous vector transfers. Scalar
    // loads execute once per wave regardless of EXEC. Resource admission
    // is limited to linear, checked ranges (no formatted or swizzled loads).
    // The stage adapter owns these resources. The input contains three
    // vertices per invocation and the output is a bounded per-lane stream.
    // Neither resource is an addressable guest buffer.
    static Status StepGeometry(WaveState& wave, const Instruction& inst,
                               std::span<RawBufferView> resources) {
        const bool emit = inst.op == Op::GeometryEmit;
        const bool halt = emit && (inst.imm & GeometryEmitHalt) != 0;
        const Word mode = static_cast<Word>(inst.imm & 3u);
        const Word output_stream = static_cast<Word>(
            (inst.imm & GeometryEmitStreamMask) >> GeometryEmitStreamShift);
        if (inst.b > ScalarRegisters - 4 || inst.b % 4 ||
            (emit ? ((inst.imm & ~Word{GeometryEmitHalt | GeometryEmitStreamMask | 3u}) != 0 ||
                      mode < 1 || mode > 3 || output_stream > 3 ||
                      inst.a || inst.dst)
                  : (inst.dst >= VectorRegisters || inst.a >= VectorRegisters)))
            return Status::InvalidProgram;
        const auto binding = std::ranges::find_if(resources, [&](const auto& r) {
            return r.sgpr == inst.b &&
                   r.kind == (emit ? ResourceKind::GeometryStream : ResourceKind::GeometryInput);
        });
        const Word header_words = emit ? 6u : 4u;
        if (binding == resources.end() || binding->data.size() < header_words)
            return Status::MemoryFault;
        auto data = binding->data;
        const Word capacity = data[0], targets = data[1];
        const Word special_targets = data[2];
        const Word special_components = data[3];
        const Word output_stream_mask = emit ? data[5] : 0u;
        const auto output_layout = emit ? GraphicsOutputLayout::Decode(data[4])
                                        : std::optional<GraphicsOutputLayout>{};
        if (emit && (!output_layout || !output_stream_mask ||
                     (output_stream_mask & ~15u) ||
                     !(output_stream_mask & (1u << output_stream))))
            return Status::InvalidProgram;
        if (special_targets & ~(GeometrySpecialMisc | GeometrySpecialClipCull0 |
                                GeometrySpecialClipCull1))
            return Status::InvalidProgram;
        if (special_components & ~0xfffu)
            return Status::InvalidProgram;
        const auto class_enabled = [&](GraphicsOutputVector vector) {
            switch (vector) {
            case GraphicsOutputVector::Misc:
                return bool(special_targets & GeometrySpecialMisc);
            case GraphicsOutputVector::ClipCull0:
                return bool(special_targets & GeometrySpecialClipCull0);
            case GraphicsOutputVector::ClipCull1:
                return bool(special_targets & GeometrySpecialClipCull1);
            }
            return false;
        };
        const auto class_components = [&](GraphicsOutputVector vector) {
            switch (vector) {
            case GraphicsOutputVector::Misc: return special_components & 0xfu;
            case GraphicsOutputVector::ClipCull0: return (special_components >> 4) & 0xfu;
            case GraphicsOutputVector::ClipCull1: return (special_components >> 8) & 0xfu;
            }
            return Word{};
        };
        for (const auto vector : {GraphicsOutputVector::Misc,
                                  GraphicsOutputVector::ClipCull0,
                                  GraphicsOutputVector::ClipCull1}) {
            if ((!emit && !class_enabled(vector) && class_components(vector)) ||
                (emit && class_enabled(vector) != bool(class_components(vector))))
                return Status::InvalidProgram;
        }
        if (emit) {
            for (const auto vector : {GraphicsOutputVector::Misc,
                                      GraphicsOutputVector::ClipCull0,
                                      GraphicsOutputVector::ClipCull1}) {
                const bool enabled = class_enabled(vector);
                if (enabled != bool(class_components(vector)) ||
                    (enabled && !output_layout->RawTarget(vector)))
                    return Status::InvalidProgram;
            }
        }
        const Word components = 4 * (1 + std::popcount(targets) +
                                     std::popcount(special_targets));
        const Mask active = wave.exec;
        const Word lanes = static_cast<Word>(std::popcount(wave.valid));
        if (!emit) {
            Word component = static_cast<Word>(inst.imm);
            if (inst.imm & 0x10000u) {
                const Word reg = component & 127u;
                if (inst.imm != (0x10000u | reg))
                    return Status::InvalidProgram;
                if (!wave.scalar_defined[reg])
                    return Status::UndefinedInput;
                if (wave.sgpr[reg] % 256)
                    return Status::MemoryFault;
                component = wave.sgpr[reg] / 256;
            } else if (inst.imm > std::numeric_limits<Word>::max()) {
                return Status::InvalidProgram;
            }
            if (!capacity || capacity > 6u ||
                capacity == 5 || component >= components ||
                data.size() != 4 + Mask{lanes} * capacity * components)
                return Status::MemoryFault;
            Word special_component_base = 4;
            for (const auto vector : {GraphicsOutputVector::Misc,
                                      GraphicsOutputVector::ClipCull0,
                                      GraphicsOutputVector::ClipCull1}) {
                if (!class_enabled(vector))
                    continue;
                if (component >= special_component_base && component < special_component_base + 4 &&
                    !(class_components(vector) & (1u << (component - special_component_base))))
                    return Status::UndefinedInput;
                special_component_base += 4;
            }
            if ((wave.vector_defined[inst.a] & active) != active)
                return Status::UndefinedInput;
            for (Word lane = 0; lane < lanes; ++lane) {
                if (!(active & LaneBit(lane)))
                    continue;
                const Word address = wave.vgpr[inst.a][lane];
                if (address % 4 || address / 4 >= capacity)
                    return Status::MemoryFault;
            }
            for (Word lane = 0; lane < lanes; ++lane) {
                if (active & LaneBit(lane)) {
                    const Word vertex = wave.vgpr[inst.a][lane] / 4;
                    wave.SetVector(inst.dst, lane,
                                   data[4 + (lane * capacity + vertex) * components + component]);
                }
            }
        } else {
            const bool vertex = (mode & 2u) != 0, cut = (mode & 1u) != 0;
            const Word stride = 1 + components;
            const Word stream_count = std::popcount(output_stream_mask);
            const Word stream_index = std::popcount(
                output_stream_mask & ((1u << output_stream) - 1u));
            if (!capacity || capacity > 256 ||
                data.size() != header_words + Mask{lanes} * stream_count +
                                   Mask{lanes} * stream_count * capacity * stride)
                return Status::MemoryFault;
            const auto special_bit = [](GraphicsOutputVector vector) {
                switch (vector) {
                case GraphicsOutputVector::Misc: return GeometrySpecialMisc;
                case GraphicsOutputVector::ClipCull0: return GeometrySpecialClipCull0;
                case GraphicsOutputVector::ClipCull1: return GeometrySpecialClipCull1;
                }
                return Word{};
            };
            const auto component_mask_for = [&](GraphicsOutputVector vector) {
                switch (vector) {
                case GraphicsOutputVector::Misc: return special_components & 0xfu;
                case GraphicsOutputVector::ClipCull0: return (special_components >> 4) & 0xfu;
                case GraphicsOutputVector::ClipCull1: return (special_components >> 8) & 0xfu;
                }
                return Word{};
            };
            const auto mapped_special = [&](Word target) -> std::optional<GraphicsOutputVector> {
                if (target < GraphicsOutputLayout::FirstSpecialTarget || target > 15)
                    return std::nullopt;
                const auto vector = output_layout->VectorForRawTarget(target);
                if (!vector || !(special_targets & special_bit(*vector)))
                    return std::nullopt;
                return vector;
            };
            // Validate every active lane before changing any stream.
            for (Word lane = 0; lane < lanes; ++lane) {
                if (!(active & LaneBit(lane)))
                    continue;
                const Word count = data[header_words + lane * stream_count + stream_index];
                if (count > capacity || (vertex && count == capacity))
                    return Status::MemoryFault;
                if (!vertex)
                    continue;
                for (Word target = 0; target < ExportTargets; ++target) {
                    const auto vector = mapped_special(target);
                    const bool special = vector.has_value();
                    if (target != 12 && !special &&
                        (target < 32 || !(targets & (1u << (target - 32)))))
                        continue;
                    const Word component_mask = vector ? component_mask_for(*vector) : 15u;
                    if (!component_mask)
                        return Status::InvalidProgram;
                    for (Word component = 0; component < 4; ++component)
                        if ((component_mask & (1u << component)) &&
                            !(wave.export_defined[target * 4 + component] & LaneBit(lane)))
                            return Status::UndefinedInput;
                }
            }
            for (Word lane = 0; lane < lanes; ++lane) {
                if (!(active & LaneBit(lane)))
                    continue;
                Word count = data[header_words + lane * stream_count + stream_index];
                const Word first = static_cast<Word>(
                    header_words + Mask{lanes} * stream_count +
                    (Mask{stream_index} * lanes + lane) * capacity * stride);
                if (vertex) {
                    Word dest = first + count * stride;
                    data[dest++] = 0;
                    for (Word target = 0; target < ExportTargets; ++target) {
                        const auto vector = mapped_special(target);
                        const bool special = vector.has_value();
                        if (target != 12 && !special &&
                            (target < 32 || !(targets & (1u << (target - 32)))))
                            continue;
                        const Word component_mask = vector ? component_mask_for(*vector) : 15u;
                        if (!component_mask)
                            return Status::InvalidProgram;
                        for (Word component = 0; component < 4; ++component) {
                            const Word index = target * 4 + component;
                            data[dest++] = (component_mask & (1u << component))
                                                ? wave.exports[index][lane]
                                                : 0;
                            // Output values after EmitVertex are not assumed to persist.
                            wave.export_defined[index] &= ~LaneBit(lane);
                        }
                    }
                    data[header_words + lane * stream_count + stream_index] = ++count;
                }
                if (cut && count)
                    data[first + (count - 1) * stride] = 1;
            }
        }
        ++wave.pc;
        if (halt) {
            wave.halted = true;
            return Status::Halted;
        }
        return Status::Advanced;
    }

    // Separate private factor export surface: [expected scalar offset,
    // count, value0, defined0, ...]. It cannot alias the guest LDS or raw
    // buffers. Validate all active lanes before changing any factor.
    // Off-chip patch storage is an explicit, separate address space.
    // Payload dwords carry independent definedness; no guest buffer is
    // overwritten during speculative graphics execution.
    static Status StepPatchMemory(WaveState& wave, const Instruction& inst,
                                  std::span<RawBufferView> resources) {
        const Word offset = inst.imm & 4095u;
        const Word count = 1 + ((inst.imm >> 12) & 3u);
        const bool store = (inst.imm & 16384u) != 0;
        const Word soffset = (inst.imm >> 15) & 255u;
        if (inst.imm >= (1u << 23) || soffset > ScalarRegisters || inst.b > ScalarRegisters - 4 ||
            inst.b % 4 || inst.a >= VectorRegisters || inst.dst > VectorRegisters - count)
            return Status::InvalidProgram;
        const Mask active = wave.exec;
        if (!active) {
            ++wave.pc;
            return Status::Advanced;
        }
        if ((wave.vector_defined[inst.a] & active) != active ||
            (soffset < ScalarRegisters && !wave.scalar_defined[soffset]))
            return Status::UndefinedInput;
        std::array<Word, 4> descriptor{};
        for (Word k = 0; k < 4; ++k) {
            if (!wave.scalar_defined[inst.b + k])
                return Status::UndefinedInput;
            descriptor[k] = wave.sgpr[inst.b + k];
        }
        if (store) {
            for (Word k = 0; k < count; ++k)
                if ((wave.vector_defined[inst.dst + k] & active) != active)
                    return Status::UndefinedInput;
        }
        const auto binding = std::ranges::find_if(resources, [&](const auto& r) {
            return r.sgpr == inst.b && r.descriptor == descriptor &&
                   (r.kind == ResourceKind::PatchMemory ||
                    (!store && r.kind == ResourceKind::PatchMemoryRead));
        });
        if (binding == resources.end())
            return Status::MemoryFault;
        auto data = binding->data;
        const Word base = soffset == ScalarRegisters ? 0 : wave.sgpr[soffset];
        if (data.size() < 2 || data[0] != base || !data[1] || data[1] > 262144u ||
            data.size() != 2 + 2 * Mask{data[1]})
            return Status::MemoryFault;
        std::array<Word, Width> addresses{};
        std::array<std::array<Word, 4>, Width> values{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Mask addr = Mask{wave.vgpr[inst.a][lane]} + offset;
            if (addr % 4 || addr / 4 > data[1] || count > data[1] - addr / 4)
                return Status::MemoryFault;
            addresses[lane] = static_cast<Word>(addr / 4);
            for (Word k = 0; k < count; ++k) {
                const Word slot = addresses[lane] + k;
                if (!store && data[3 + slot * 2] != 1)
                    return Status::UndefinedInput;
                values[lane][k] = store ? wave.vgpr[inst.dst + k][lane] : data[2 + slot * 2];
                if (store) {
                    for (Word prior = 0; prior < lane; ++prior) {
                        if (!(active & LaneBit(prior)) || slot < addresses[prior] ||
                            slot - addresses[prior] >= count)
                            continue;
                        if (values[prior][slot - addresses[prior]] != values[lane][k])
                            return Status::ConflictingWrites;
                    }
                }
            }
        }
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            for (Word k = 0; k < count; ++k) {
                if (store) {
                    const Word slot = addresses[lane] + k;
                    data[2 + slot * 2] = values[lane][k];
                    data[3 + slot * 2] = 1;
                } else {
                    wave.SetVector(inst.dst + k, lane, values[lane][k]);
                }
            }
        }
        ++wave.pc;
        return Status::Advanced;
    }

    static Status StepTessFactorStore(WaveState& wave, const Instruction& inst,
                                      std::span<RawBufferView> resources) {
        const Word count = 1 + ((inst.imm >> 12) & 3u);
        const Word soffset = (inst.imm >> 14) & 127u;
        const Word offset = inst.imm & 4095u;
        if (inst.imm >= (1u << 21) || inst.b > ScalarRegisters - 4 || inst.b % 4 ||
            inst.dst > VectorRegisters - count || inst.a >= VectorRegisters)
            return Status::InvalidProgram;
        const Mask active = wave.exec;
        if (!active) {
            ++wave.pc;
            return Status::Advanced;
        }
        if (!wave.scalar_defined[soffset] || (wave.vector_defined[inst.a] & active) != active)
            return Status::UndefinedInput;
        std::array<Word, 4> descriptor{};
        for (Word k = 0; k < 4; ++k) {
            if (!wave.scalar_defined[inst.b + k] ||
                (wave.vector_defined[inst.dst + std::min(k, count - 1)] & active) != active)
                return Status::UndefinedInput;
            descriptor[k] = wave.sgpr[inst.b + k];
        }
        const auto binding = std::ranges::find_if(resources, [&](const auto& r) {
            return r.kind == ResourceKind::TessFactors && r.sgpr == inst.b &&
                   r.descriptor == descriptor;
        });
        if (binding == resources.end())
            return Status::MemoryFault;
        auto data = binding->data;
        constexpr Word max_factors = 128 * 6;
        if (data.size() < 2 || data[0] != wave.sgpr[soffset] || !data[1] || data[1] > max_factors ||
            data.size() != 2 + 2 * data[1])
            return Status::MemoryFault;
        // Validate every active write before publishing any values. A surface
        // can contain multiple patches, and lane addresses are explicit.
        std::array<Word, max_factors> proposed{};
        std::array<bool, max_factors> written{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Mask address = Mask{wave.vgpr[inst.a][lane]} + offset;
            if (address % 4 || address / 4 > data[1] || count > data[1] - address / 4)
                return Status::MemoryFault;
            for (Word k = 0; k < count; ++k) {
                const Word index = static_cast<Word>(address / 4) + k;
                const Word value = wave.vgpr[inst.dst + k][lane];
                if (written[index] && proposed[index] != value)
                    return Status::ConflictingWrites;
                proposed[index] = value;
                written[index] = true;
            }
        }
        for (Word i = 0; i < data[1]; ++i) {
            if (written[i]) {
                data[2 + 2 * i] = proposed[i];
                data[3 + 2 * i] = 1;
            }
        }
        ++wave.pc;
        return Status::Advanced;
    }

    // Candidate texture coordinate profile: exact floor to signed Q8,
    // independent of the host's FP contraction and denormal behavior.
    static std::optional<std::int32_t> TextureCoordinate(Word bits, Word scale) {
        const Word exponent = (bits >> 23) & 255u;
        if (exponent == 255 || exponent > 142 || !scale)
            return std::nullopt;
        const Word sig = (bits & 0x7fffffu) | (exponent ? 0x800000u : 0u);
        const Mask product = Mask{sig} * scale;
        const Word shift = 142 - std::max(exponent, 1u);
        const Mask magnitude = shift >= 64 ? 0 : product >> shift;
        const bool lost =
            shift >= 64 ? product != 0 : shift != 0 && (product & ((Mask{1} << shift) - 1));
        if (magnitude > 0x3ffffffeu)
            return std::nullopt;
        const auto v = static_cast<std::int32_t>(magnitude);
        return bits >> 31 ? -v - static_cast<std::int32_t>(lost) : v;
    }

    static std::int32_t SaturatingLodAdd(std::int32_t lhs, std::int32_t rhs) {
        constexpr auto min = std::numeric_limits<std::int32_t>::min();
        constexpr auto max = std::numeric_limits<std::int32_t>::max();
        if (rhs > 0 && lhs > max - rhs)
            return max;
        if (rhs < 0 && lhs < min - rhs)
            return min;
        return lhs + rhs;
    }

    // Candidate deterministic isotropic LOD in Q8: log2 of the larger
    // horizontal/vertical gradient length, calculated without host FP log.
    static std::int32_t GradientLodQ8(Word x, Word y, Word z = 0) {
        const Word peak = std::max({x, y, z});
        if (!peak)
            return -8192;
        const Word shift = std::bit_width(peak) > 15 ? std::bit_width(peak) - 15 : 0;
        x >>= shift;
        y >>= shift;
        z >>= shift;
        const Word squared = x * x + y * y + z * z;
        const Word e = std::bit_width(squared) - 1;
        Word normalized = e > 15 ? squared >> (e - 15) : squared << (15 - e);
        Word fraction = 0;
        for (Word i = 0; i < 8; ++i) {
            normalized = (normalized * normalized) >> 15;
            if (normalized >= 65536u) {
                normalized >>= 1;
                fraction |= 1u << (7 - i);
            }
        }
        return static_cast<std::int32_t>((e * 256 + fraction) / 2 + shift * 256) - 2048;
    }

    static std::optional<std::int32_t> ExplicitLodQ8(const WaveState& wave, Word reg, Word lane,
                                                     Word width, Word height, Word depth) {
        // VADDR holds the horizontal derivatives followed by the vertical derivatives.
        const std::array scales{width, height, depth};
        const Word dimensions = depth ? 3 : height ? 2 : 1;
        std::array<std::int32_t, 2> lods{};
        for (auto& lod : lods) {
            std::array<Word, 3> gradient{};
            for (Word axis = 0; axis < dimensions; ++axis) {
                const auto scaled =
                    TextureCoordinate(wave.vgpr[reg++][lane] & 0x7fffffffu, scales[axis]);
                if (!scaled)
                    return std::nullopt;
                gradient[axis] = static_cast<Word>(*scaled);
            }
            lod = GradientLodQ8(gradient[0], gradient[1], gradient[2]);
        }
        return std::max(lods[0], lods[1]);
    }

    static std::optional<std::int32_t> QuadLodQ8(const WaveState& wave, Word reg, Word lane,
                                                 Word width, Word height, Word depth = 0) {
        const Word first = lane & ~3u;
        const Mask quad = Mask{15} << first;
        if ((wave.valid & quad) != quad || (wave.vector_defined[reg] & quad) != quad ||
            (height && (wave.vector_defined[reg + 1] & quad) != quad) ||
            (depth && (wave.vector_defined[reg + 2] & quad) != quad))
            return std::nullopt;
        std::array<std::int32_t, 4> x{}, y{}, z{};
        for (Word i = 0; i < 4; ++i) {
            const auto u = TextureCoordinate(wave.vgpr[reg][first + i], width);
            if (!u)
                return std::nullopt;
            x[i] = *u;
            if (height) {
                const auto v = TextureCoordinate(wave.vgpr[reg + 1][first + i], height);
                if (!v)
                    return std::nullopt;
                y[i] = *v;
            }
            if (depth) {
                const auto p = TextureCoordinate(wave.vgpr[reg + 2][first + i], depth);
                if (!p)
                    return std::nullopt;
                z[i] = *p;
            }
        }
        const auto delta = [](std::int32_t a, std::int32_t b) {
            return static_cast<Word>(a >= b ? a - b : b - a);
        };
        const Word row = lane & 2u, col = lane & 1u;
        const auto horizontal = GradientLodQ8(delta(x[row], x[row + 1]), delta(y[row], y[row + 1]),
                                              delta(z[row], z[row + 1]));
        const auto vertical = GradientLodQ8(delta(x[col], x[col + 2]), delta(y[col], y[col + 2]),
                                            delta(z[col], z[col + 2]));
        return std::max(horizontal, vertical);
    }

    static std::optional<std::int32_t> CubeQuadLodQ8(const WaveState& wave, Word reg,
                                                     Word lane, Word size, Word slices) {
        const Word first = lane & ~3u;
        const Mask quad = Mask{15} << first;
        if ((wave.valid & quad) != quad || (wave.vector_defined[reg] & quad) != quad ||
            (wave.vector_defined[reg + 1] & quad) != quad ||
            (wave.vector_defined[reg + 2] & quad) != quad)
            return std::nullopt;
        std::array<std::int32_t, 4> x{}, y{};
        Word source_face = 0;
        Word source_cube = 0;
        for (Word i = 0; i < 4; ++i) {
            Word u = wave.vgpr[reg][first + i];
            Word v = wave.vgpr[reg + 1][first + i];
            Word layer = wave.vgpr[reg + 2][first + i];
            if (!CubeTexture::FixCoordinates(u, v, layer, slices))
                return std::nullopt;
            const auto uq = TextureCoordinate(u, 1);
            const auto vq = TextureCoordinate(v, 1);
            if (!uq || !vq)
                return std::nullopt;
            const Word layer_index = static_cast<Word>(std::bit_cast<float>(layer));
            if (i == 0) {
                source_face = layer_index % 6u;
                source_cube = layer_index / 6u;
            } else if (layer_index / 6u != source_cube) {
                return std::nullopt;
            }
            const auto projected = CubeTexture::ProjectFaceQ8(*uq, *vq, layer_index % 6u,
                                                               source_face, size);
            if (!projected)
                return std::nullopt;
            x[i] = (*projected)[0];
            y[i] = (*projected)[1];
        }
        const auto delta = [](std::int32_t a, std::int32_t b) {
            return static_cast<Word>(a >= b ? a - b : b - a);
        };
        const Word row = lane & 2u, col = lane & 1u;
        return std::max(GradientLodQ8(delta(x[row], x[row + 1]), delta(y[row], y[row + 1])),
                        GradientLodQ8(delta(x[col], x[col + 2]), delta(y[col], y[col + 2])));
    }

    static std::int32_t FloorQ8(std::int32_t q) {
        return q >= 0 ? q / 256 : -((-q + 255) / 256);
    }

    static bool HalfBorder(Word mode) {
        return mode == 4 || mode == 5;
    }

    static bool MirroredBorder(Word mode) {
        return mode == 5 || mode == 7;
    }

    static std::int32_t ClampBorderCoordinate(std::int32_t q, Word width, Word mode) {
        const auto end = static_cast<std::int32_t>(width) * 256;
        if (mode == 4)
            return std::clamp(q, 0, end);
        if (mode == 5)
            return std::clamp(q, 128, end);
        if (mode == 7)
            return std::clamp(q, 128, end + 128);
        return q;
    }

    static Word AddressTexel(std::int32_t x, Word width, Word clamp) {
        const auto n = static_cast<std::int32_t>(width);
        if (clamp == 3) {
            if (x < 0)
                x = -1 - x;
            clamp = 2;
        }
        if (clamp == 2)
            return static_cast<Word>(std::clamp(x, 0, n - 1));
        if (clamp >= 4)
            return static_cast<Word>(x) < width ? static_cast<Word>(x) : width;
        const auto period = clamp == 1 ? n * 2 : n;
        auto m = x % period;
        if (m < 0)
            m += period;
        return static_cast<Word>(clamp == 1 && m >= n ? period - 1 - m : m);
    }

    static std::optional<Word> TextureLerp(Word a, Word b, Word fraction) {
        if (!Float32::Finite(a) || !Float32::Finite(b))
            return std::nullopt;
        if (fraction == 0)
            return a;
        const Word t = std::bit_cast<Word>(static_cast<float>(fraction) / 256.f);
        const Word r = std::bit_cast<Word>(static_cast<float>(256 - fraction) / 256.f);
        const Word left = Float32::Evaluate(Float32::Function::Mul, a, r, 12);
        const Word result = Float32::Fma(b, t, left, 12);
        if (!Float32::Finite(result))
            return std::nullopt;
        return result;
    }

    enum class TextureReduction : Word { Blend, Min, Max };

    static std::optional<Word> TextureFilter(Word a, Word b, Word fraction,
                                             TextureReduction reduction) {
        if (reduction == TextureReduction::Blend)
            return TextureLerp(a, b, fraction);
        if (!Float32::Finite(a) || (fraction && !Float32::Finite(b)))
            return std::nullopt;
        if (!fraction)
            return a;
        return Float32::SelectMinMax(a, b, reduction == TextureReduction::Max, 12);
    }

    static std::span<Word> FindImageStorage(std::span<RawBufferView> resources,
                                            const WaveState& wave, Word sgpr, bool writable,
                                            bool* image_alias = nullptr, Word* binding_index = nullptr) {
        std::span<Word> data;
        bool coherent = false;
        for (std::size_t i = 0; i + 1 < resources.size(); ++i) {
            const auto& lo = resources[i];
            const bool read_only = lo.kind == ResourceKind::ImageLow;
            if ((!read_only && lo.kind != ResourceKind::ImageWriteLow) ||
                (writable && read_only) || lo.sgpr != sgpr ||
                !std::equal(lo.descriptor.begin(), lo.descriptor.end(), wave.sgpr.begin() + sgpr))
                continue;
            const auto& hi = resources[i + 1];
            const auto high_kind =
                read_only ? ResourceKind::ImageHigh : ResourceKind::ImageWriteHigh;
            if (hi.kind != high_kind || hi.sgpr != sgpr + 4 || hi.image_alias != lo.image_alias ||
                hi.data.data() != lo.data.data() || hi.data.size() != lo.data.size() ||
                !std::equal(hi.descriptor.begin(), hi.descriptor.end(), wave.sgpr.begin() + sgpr + 4))
                continue;
            if (!data.empty() && (data.data() != lo.data.data() || data.size() != lo.data.size() ||
                                  coherent != lo.image_alias))
                return {};
            data = lo.data;
            coherent = lo.image_alias;
            if (binding_index)
                *binding_index = static_cast<Word>(i);
        }
        if (image_alias)
            *image_alias = coherent;
        return data;
    }

    struct ImageAliasTarget {
        std::span<Word> words;
        FlatImageSnapshot snapshot;
        FlatImageSnapshot::Descriptor descriptor;
    };

    static std::optional<std::vector<ImageAliasTarget>> ImageAliasTargets(
        std::span<RawBufferView> resources, std::span<Word> source,
        const FlatImageSnapshot::Descriptor& descriptor) {
        const auto backing = FlatImageSnapshot::CoherentBackingDescriptor(descriptor);
        const auto source_view = FlatImageSnapshot::FromDescriptor(descriptor, source);
        if (!source_view)
            return std::nullopt;
        std::vector<ImageAliasTarget> targets;
        for (std::size_t i = 0; i + 1 < resources.size(); ++i) {
            const auto& lo = resources[i];
            if (!lo.image_alias || (lo.kind != ResourceKind::ImageLow &&
                                    lo.kind != ResourceKind::ImageWriteLow))
                continue;
            const auto& hi = resources[i + 1];
            FlatImageSnapshot::Descriptor candidate{};
            std::ranges::copy(lo.descriptor, candidate.begin());
            std::ranges::copy(hi.descriptor, candidate.begin() + 4);
            if (FlatImageSnapshot::CoherentBackingDescriptor(candidate) != backing)
                continue;
            const auto high_kind = lo.kind == ResourceKind::ImageLow
                                      ? ResourceKind::ImageHigh : ResourceKind::ImageWriteHigh;
            if (hi.kind != high_kind || !hi.image_alias || hi.sgpr != lo.sgpr + 4 ||
                hi.data.data() != lo.data.data() || hi.data.size() != lo.data.size())
                return std::nullopt;
            const auto target = FlatImageSnapshot::FromDescriptor(candidate, lo.data);
            if (!target)
                return std::nullopt;
            if (lo.data.data() == source.data()) {
                if (lo.data.size() != source.size() || candidate != descriptor)
                    return std::nullopt;
                continue;
            }
            const auto overlaps_host = [](std::span<Word> a, std::span<Word> b) {
                const auto x = reinterpret_cast<std::uintptr_t>(a.data());
                const auto y = reinterpret_cast<std::uintptr_t>(b.data());
                return x <= y ? y - x < a.size_bytes() : x - y < b.size_bytes();
            };
            if (overlaps_host(source, lo.data))
                return std::nullopt;
            bool duplicate = false;
            for (const auto& peer : targets) {
                if (peer.words.data() == lo.data.data() && peer.words.size() == lo.data.size()) {
                    if (peer.descriptor != candidate ||
                        peer.snapshot.range.base_mip != target->range.base_mip ||
                        peer.snapshot.range.base_layer != target->range.base_layer ||
                        peer.snapshot.range.layer_count != target->range.layer_count)
                        return std::nullopt;
                    duplicate = true;
                } else if (overlaps_host(peer.words, lo.data)) {
                    return std::nullopt;
                }
            }
            if (duplicate)
                continue;
            if (!source_view->VisitOverlap(*target, [](auto, auto) { return true; }))
                return std::nullopt;
            if (source_view->range.Overlaps(target->range))
                targets.push_back({lo.data, *target, candidate});
        }
        return targets;
    }

    static Status StepImageWrite(WaveState& wave, const Instruction& inst,
                                 std::span<RawBufferView> resources) {
        const bool atomic = inst.op == Op::ImageAtomic2D;
        const bool array_view = inst.imm & ImageArrayView;
        const bool has_mip = inst.imm & ImageMipOperand;
        const bool packed = inst.imm & ImagePacked;
        const bool globally_coherent = (inst.imm & ImageGloballyCoherent) != 0;
        const bool system_coherent = (inst.imm & ImageSystemCoherent) != 0;
        const Mask payload = inst.imm &
                             ~Mask{ImageArrayView | ImageMipOperand | ImagePacked |
                                   ImageGloballyCoherent | ImageSystemCoherent};
        const auto fn = DecodeBufferImageAtomic(static_cast<Word>(payload & 15u));
        const bool cmp = atomic && AtomicTwoOperand(fn);
        const bool rtn = atomic && (payload & 16u);
        const Word minimum_coords = 1 + Word(array_view);
        const Word count = atomic ? (cmp ? 2u : 1u) : std::popcount(payload);
        if (inst.a > VectorRegisters - (minimum_coords + Word(has_mip)) ||
            inst.dst > VectorRegisters - count ||
            inst.b > ScalarRegisters - 8 || inst.b % 4 ||
            (atomic ? (has_mip || packed || globally_coherent || payload > 31)
                    : (!payload || payload > 15)))
            return Status::InvalidProgram;
        const Mask active = wave.exec & wave.export_lanes;
        if (!active) {
            ++wave.pc;
            return Status::Advanced;
        }
        for (Word k = 0; k < minimum_coords; ++k)
            if ((wave.vector_defined[inst.a + k] & active) != active)
                return Status::UndefinedInput;
        for (Word k = 0; k < count; ++k)
            if ((wave.vector_defined[inst.dst + k] & active) != active)
                return Status::UndefinedInput;
        for (Word k = 0; k < 8; ++k) {
            if (!wave.scalar_defined[inst.b + k])
                return Status::UndefinedInput;
        }
        bool image_alias = false;
        Word binding_index = 0;
        auto data = FindImageStorage(resources, wave, inst.b, true, &image_alias, &binding_index);
        const Word format_word = wave.sgpr[inst.b + 1];
        const auto format = StorageImageFormat::Decode(format_word);
        const auto channel_codec = CoherentImageCodec::Decode(format_word);
        const auto packed_transfer = packed ?
            PackedImageTransfer::Describe(format_word, wave.sgpr[inst.b + 3]) :
            std::nullopt;
        if ((format && format->format.packed_format == 20) ||
            (packed && (!packed_transfer || !packed_transfer->Accepts(Word(payload), true))) ||
            (format && atomic) ||
            (!atomic && !packed && (payload & (payload + 1u)) != 0u &&
             !(format || (channel_codec && channel_codec->raw32))) ||
            (!packed && !format && !channel_codec && !atomic && payload == 7u) ||
            (!packed && !format && channel_codec &&
             (payload >> channel_codec->codec.format.components)))
            return Status::InvalidProgram;
        if (!atomic && !packed &&
            !FlatImageSnapshot::IdentityPhysicalSelection(wave.sgpr[inst.b + 1],
                                                            wave.sgpr[inst.b + 3]))
            return Status::InvalidProgram;
        const auto layout = ImageSnapshotLayout::Decode(data);
        using Kind = ImageSnapshotLayout::Kind;
        if (!layout || (data[0] & (ImageSnapshotDepth | ImageSnapshotInteger)) ||
            layout->kind == Kind::Cube || layout->IsArray() != array_view)
            return Status::MemoryFault;
        const bool one_d = layout->Is1D();
        const bool volume = layout->kind == Kind::Volume;
        // Image coordinates are descriptor-dependent: x, [y], [layer/z],
        // followed by the optional view-relative mip level.
        const Word coords = one_d ? 1 + Word(array_view) : 2 + Word(array_view || volume);
        if (inst.a > VectorRegisters - (coords + Word(has_mip)))
            return Status::InvalidProgram;
        for (Word k = minimum_coords; k < coords + Word(has_mip); ++k)
            if ((wave.vector_defined[inst.a + k] & active) != active)
                return Status::UndefinedInput;
        std::array<Word, Width> offsets{};
        std::array<std::array<Word, 4>, Width> coordinates{};
        std::array<std::array<Word, 4>, Width> values{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Word x = wave.vgpr[inst.a][lane];
            const Word y = one_d ? 0u : wave.vgpr[inst.a + 1][lane];
            const Word layer = array_view || volume
                                   ? wave.vgpr[inst.a + (one_d ? 1u : 2u)][lane] : 0u;
            const Word mip = has_mip ? wave.vgpr[inst.a + coords][lane] : 0;
            const auto offset = layout->Texel(mip, x, y, layer);
            if (!offset)
                return Status::MemoryFault;
            offsets[lane] = *offset;
            coordinates[lane] = {mip, x, y, layer};
            for (Word k = 0; k < count; ++k)
                values[lane][k] = wave.vgpr[inst.dst + k][lane];
            if (packed) {
                const auto decoded = packed_transfer->Store(std::span{values[lane]}.first(count));
                if (!decoded)
                    return Status::UndefinedInput;
                values[lane] = *decoded;
            } else if (format && !format->Convert(values[lane], static_cast<Word>(payload))) {
                return Status::UndefinedInput;
            } else if (!format) {
                const auto compact = values[lane];
                values[lane] = {};
                Word source = 0;
                for (Word channel = 0; channel < 4; ++channel)
                    if (payload & (1u << channel))
                        values[lane][channel] = compact[source++];
            }
            if (!atomic) {
                for (Word other = 0; other < lane; ++other)
                    if ((active & LaneBit(other)) && offsets[other] == offsets[lane])
                        for (Word channel = 0; channel < 4; ++channel)
                            if ((packed || (payload & (1u << channel))) &&
                                values[other][channel] != values[lane][channel])
                                return Status::ConflictingWrites;
            }
        }
        const Word word1 = wave.sgpr[inst.b + 1], word3 = wave.sgpr[inst.b + 3];
        // Only a complete physical store earns the whole-texel certificate.
        // Identity-selected codec-backed partial stores can instead name
        // exact canonical channels, but only without physical aliases.
        const Word physical_components = FlatImageSnapshot::CoherentComponents(word1);
        const bool identity_selection = FlatImageSnapshot::IdentityPhysicalSelection(word1, word3);
        const bool full_store = packed || (identity_selection &&
            payload == ((1u << physical_components) - 1u));
        const bool channel_store = !atomic && !packed && !image_alias && channel_codec &&
            identity_selection &&
            physical_components == channel_codec->codec.format.components &&
            payload != ((1u << physical_components) - 1u);
        const Word access = atomic ? DrawImageAtomicAccess(fn, rtn, word1, word3)
                                   : full_store ? DrawTraceStore
                                   : channel_store ? DrawTraceImageChannelStoreAccess(
                                         static_cast<Word>(payload))
                                   : DrawTraceExclusive;
        if (atomic) {
            const auto trace = FindDrawTrace(resources);
            if (!trace)
                return Status::InvalidProgram;
            if (!trace->empty() &&
                !DrawAtomicLanesAdmissible(std::span<const Word>{offsets},
                    std::span<const std::array<Word, 4>>{values}, active, access))
                return Status::ConflictingWrites;
        }
        // Stage all results, including each atomic's observed old value.
        // An earlier logical lane may have changed the same physical texel.
        // Never derive a later atomic result from the unmodified snapshot.
        std::array<std::array<Word, 4>, Width> after{};
        std::array<Word, Width> atomic_old{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            std::ranges::copy(data.subspan(offsets[lane], 4), after[lane].begin());
            for (Word prior = lane; prior > 0;) {
                --prior;
                if ((active & LaneBit(prior)) && offsets[prior] == offsets[lane]) {
                    after[lane] = after[prior];
                    break;
                }
            }
            if (atomic) {
                atomic_old[lane] = after[lane][0];
                if (!AtomicInputsAdmissible(fn, atomic_old[lane], values[lane][0], values[lane][1], false))
                    return Status::UndefinedInput;
                after[lane][0] = AtomicValue(fn, atomic_old[lane], values[lane][0], values[lane][1]);
            } else if (packed) {
                std::copy_n(values[lane].begin(), 4u, after[lane].begin());
            } else {
                for (Word channel = 0; channel < 4; ++channel)
                    if (payload & (1u << channel))
                        after[lane][channel] = values[lane][channel];
            }
        }
        // Plan every target offset and verify the current shared texels
        // before mutating the source. A malformed alias cannot leave a
        // partially executed instruction or a partially updated VGPR.
        struct Publication {
            std::span<Word> words;
            CoherentImageTransfer transfer;
            std::array<std::optional<Word>, Width> offsets{};
        };
        std::vector<Publication> publications;
        if (image_alias) {
            FlatImageSnapshot::Descriptor descriptor{};
            std::copy_n(wave.sgpr.begin() + inst.b, 8, descriptor.begin());
            const auto source = FlatImageSnapshot::FromDescriptor(descriptor, data);
            const auto targets = ImageAliasTargets(resources, data, descriptor);
            if (!source || !targets)
                return Status::MemoryFault;
            for (const auto& target : *targets) {
                const auto transfer = CoherentImageTransfer::Describe(descriptor[1], target.descriptor[1]);
                if (!transfer)
                    return Status::MemoryFault;
                Publication pub{target.words, *transfer};
                for (Word lane = 0; lane < Width; ++lane) {
                    if (!(active & LaneBit(lane)))
                        continue;
                    const auto& c = coordinates[lane];
                    pub.offsets[lane] = source->MapTexel(target.snapshot, c[0], c[1], c[2], c[3]);
                    if (const auto at = pub.offsets[lane]; at) {
                        const auto before = data.subspan(offsets[lane], 4);
                        if (!pub.transfer.Equal(before, target.words.subspan(*at, 4)))
                            return Status::MemoryFault;
                        if (!pub.transfer.Valid(after[lane]))
                            return Status::MemoryFault;
                    }
                }
                publications.push_back(std::move(pub));
            }
        }
        const auto recorded = RecordDrawImageTrace(resources, binding_index, offsets, active, false, access);
        if (recorded != Status::Advanced)
            return recorded;
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            if (atomic || packed) {
                std::ranges::copy(after[lane], data.begin() + offsets[lane]);
            } else {
                for (Word channel = 0; channel < 4; ++channel)
                    if (payload & (1u << channel))
                        data[offsets[lane] + channel] = after[lane][channel];
            }
            if (rtn)
                wave.SetVector(inst.dst, lane, atomic_old[lane]);
        }
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            for (const auto& pub : publications) {
                if (const auto at = pub.offsets[lane])
                    pub.transfer.CopyValidated(data.subspan(offsets[lane], 4), pub.words.subspan(*at, 4));
            }
        }
        ++wave.pc;
        return Status::Advanced;
    }

    static void WriteZeroVectorResult(WaveState& wave, Word dst, Word width, Mask active) {
        for (Word k = 0; k < width; ++k)
            for (Word lane = 0; lane < Width; ++lane)
                if (active & LaneBit(lane))
                    wave.SetVector(dst + k, lane, 0);
    }

    // Comparison happens for every texel before filtering (PCF). Admit only
    // normalized finite depth/reference operands; exceptional values and
    // out-of-range reference clamping are guest-hardware evidence gates.
    static bool ValidDepthOperand(Word bits) {
        return bits <= 0x3f800000u || bits == 0x80000000u;
    }

    static std::optional<Word> CompareDepth(Word reference, Word depth, Word function) {
        if (!ValidDepthOperand(reference) || !ValidDepthOperand(depth) || function > 7)
            return std::nullopt;
        reference &= 0x7fffffffu;
        depth &= 0x7fffffffu;
        bool passed = false;
        switch (function) {
        case 0: break;
        case 1: passed = reference < depth; break;
        case 2: passed = reference == depth; break;
        case 3: passed = reference <= depth; break;
        case 4: passed = reference > depth; break;
        case 5: passed = reference != depth; break;
        case 6: passed = reference >= depth; break;
        case 7: passed = true; break;
        }
        return passed ? 0x3f800000u : 0u;
    }

    static Status StepImageLoad(WaveState& wave, const Instruction& inst,
                                std::span<RawBufferView> resources) {
        const Word dmask = inst.imm & 15u;
        const bool sampled = (inst.imm & 16u) != 0;
        const bool unnormalized = (inst.imm & 32u) != 0;
        const bool explicit_mip = (inst.imm & 64u) != 0;
        const bool level_zero = (inst.imm & 128u) != 0;
        const bool explicit_lod = (inst.imm & 32768u) != 0;
        const bool implicit_lod = (inst.imm & 65536u) != 0;
        const bool query = (inst.imm & ImageQueryDimensions) != 0;
        const bool array_view = (inst.imm & 262144u) != 0;
        const bool explicit_gradients = (inst.imm & ImageExplicitGradients) != 0;
        const bool coarse_gradients = (inst.imm & ImageCoarseGradients) != 0;
        const bool sample_bias = (inst.imm & ImageShaderLodBias) != 0;
        const bool has_offset = (inst.imm & ImageTexelOffset) != 0;
        const bool gather = (inst.imm & ImageGather) != 0;
        const bool comparison = (inst.imm & ImageDepthCompare) != 0;
        const bool lod_clamp = (inst.imm & ImageShaderLodClamp) != 0;
        const bool lod_query = (inst.imm & ImageQueryLod) != 0;
        const bool packed = (inst.imm & ImagePacked) != 0;
        const bool packed_signed = (inst.imm & ImagePackedSigned) != 0;
        const bool globally_coherent = (inst.imm & ImageGloballyCoherent) != 0;
        const bool system_coherent = (inst.imm & ImageSystemCoherent) != 0;
        const bool tfe = (inst.imm & ImageTfe) != 0;
        const Word output_mask = gather ? 15u : dmask;
        const bool select_lod = explicit_lod || implicit_lod || explicit_gradients;
        const Word sampler = (inst.imm >> 8) & 127u;
        if (!dmask || inst.imm >= Mask{ImageSystemCoherent} * 2u || (explicit_mip && sampled) ||
            (tfe && (sampled || packed || query)) ||
            (packed && (sampled || query)) || (packed_signed && !packed) ||
            ((globally_coherent || system_coherent) && sampled) ||
            (!sampled && inst.imm != (dmask | (explicit_mip ? 64u : 0u) |
                                      (query ? ImageQueryDimensions : 0u) |
                                      (array_view ? 262144u : 0u) | (packed ? ImagePacked : 0u) |
                                      (packed_signed ? ImagePackedSigned : 0u) |
                                      (tfe ? ImageTfe : 0u) |
                                      (globally_coherent ? ImageGloballyCoherent : 0u) |
                                      (system_coherent ? ImageSystemCoherent : 0u))) ||
            (query && (sampled || explicit_mip)) || (level_zero && !sampled) ||
            (select_lod && (!sampled || level_zero || unnormalized)) ||
            (sample_bias && !implicit_lod) ||
            (coarse_gradients && (!explicit_gradients || gather)) ||
            (lod_clamp && (!sampled || (!implicit_lod && !explicit_gradients))) ||
            (lod_query && (!sampled || !implicit_lod || (dmask & ~3u) || query || explicit_mip ||
                           unnormalized || level_zero || explicit_lod || explicit_gradients ||
                           sample_bias || has_offset || gather || comparison || lod_clamp)) ||
            (gather && (!sampled || unnormalized || std::popcount(dmask) != 1)) ||
            (comparison && (!sampled || unnormalized || (gather && dmask != 1))) ||
            Word(explicit_lod) + Word(implicit_lod) + Word(explicit_gradients) > 1 ||
            (sampled && (sampler > ScalarRegisters - 4 || sampler % 4)) ||
            inst.a >= VectorRegisters || inst.b > ScalarRegisters - 8 || inst.b % 4 ||
            inst.dst > VectorRegisters - std::popcount(output_mask) - Word(tfe))
            return Status::InvalidProgram;
        const Mask active = wave.exec;
        if (!active) {
            ++wave.pc;
            return Status::Advanced;
        }
        for (Word k = 0; k < 8; ++k) {
            if (!wave.scalar_defined[inst.b + k])
                return Status::UndefinedInput;
        }
        if (IsNullImageDescriptor(std::span{wave.sgpr}.subspan(inst.b).first<8>())) {
            if (sampled || packed || query ||
                inst.a > VectorRegisters - (1u + Word(array_view) + Word(explicit_mip)))
                return Status::InvalidProgram;
            WriteZeroVectorResult(wave, inst.dst, std::popcount(dmask), active);
            ++wave.pc;
            return Status::Advanced;
        }
        Word binding_index = 0;
        const auto data = FindImageStorage(resources, wave, inst.b, false, nullptr, &binding_index);
        const auto layout = ImageSnapshotLayout::Decode(data);
        if (!layout)
            return Status::MemoryFault;
        using Kind = ImageSnapshotLayout::Kind;
        const bool extended = layout->kind != Kind::Image2D;
        const bool one_d = layout->Is1D();
        const Word base_width = layout->width, base_height = layout->height, slices = layout->slices;
        const bool array = layout->IsArray(), volume = layout->kind == Kind::Volume;
        const bool cube = layout->kind == Kind::Cube;
        if ((!cube && array_view != array) ||
            (cube && !CubeTexture::ValidLayout(base_width, base_height, slices)))
            return Status::MemoryFault;
        // Cube VADDR S/T and explicit gradients are face-local values. Apply
        // the regular 2D gradient length to this face's square mip. Unnormalized
        // coordinates remain unsupported; normalized offsets are checked against
        // the selected face before seamless filtering.
        if (cube && unnormalized)
            return Status::InvalidProgram;
        if (gather && (volume || one_d))
            return Status::InvalidProgram;
        const bool depth_snapshot = (data[0] & ImageSnapshotDepth) != 0;
        const bool integer_snapshot = (data[0] & ImageSnapshotInteger) != 0;
        if (!query && comparison != depth_snapshot)
            return Status::MemoryFault;
        const Word format_word = wave.sgpr[inst.b + 1];
        const Word selection_word = wave.sgpr[inst.b + 3];
        const Word data_format = (format_word >> 20u) & 63u;
        const bool fmask = data_format >= 44u && data_format <= 56u;
        const Word number = (format_word >> 26u) & 15u;
        // Resource patching exposes FMASK queries as constants.  Keep the
        // same contract in the virtual path: raw reads use the packed map,
        // dimensions use the snapshot header, and the LOD query is the
        // required zero pair.  Sampling or packed/filtered accesses would
        // reinterpret metadata as color and are rejected before any lane is
        // changed.
        if (fmask && lod_query) {
            if (!sampled || !implicit_lod || explicit_mip || explicit_lod ||
                explicit_gradients || sample_bias || lod_clamp || gather || comparison ||
                has_offset || query || packed || tfe || (dmask & ~3u))
                return Status::InvalidProgram;
            WriteZeroVectorResult(wave, inst.dst, std::popcount(dmask), active);
            ++wave.pc;
            return Status::Advanced;
        }
        if (fmask && (sampled || packed || tfe || gather || comparison || has_offset ||
                      explicit_mip || explicit_lod || explicit_gradients || sample_bias ||
                      lod_clamp))
            return Status::InvalidProgram;
        const auto packed_transfer = packed ?
            PackedImageTransfer::Describe(format_word, selection_word) :
            std::nullopt;
        if (packed && (!packed_transfer || !packed_transfer->Accepts(dmask, false) ||
                       cube || depth_snapshot || integer_snapshot ||
                       (data[0] & ImageSnapshotFixedBorder)))
            return Status::InvalidProgram;
        const Word coords = query ? 1 : one_d ? (array ? 2u : 1u) : (extended ? 3u : 2u);
        const Word derivative_count = explicit_gradients ? (volume ? 6u : one_d ? 2u : 4u) : 0u;
        const Word modifiers = inst.a + Word(has_offset);
        const Word reference_reg = modifiers + Word(sample_bias);
        const Word derivative_reg = reference_reg + Word(comparison);
        const Word prefix = derivative_count + Word(sample_bias) + Word(has_offset) + Word(comparison);
        const Word coordinate_reg = inst.a + prefix;
        const Word operands = prefix + coords + Word(explicit_mip || explicit_lod || lod_clamp);
        if (inst.a > VectorRegisters - operands)
            return Status::InvalidProgram;
        for (Word k = 0; k < operands; ++k)
            if ((wave.vector_defined[inst.a + k] & active) != active)
                return Status::UndefinedInput;
        // CD takes its explicit gradient tuple from the upper-left quad lane
        // and shares the resulting gradient LOD. The shader LOD clamp is part
        // of that LOD selection and comes from the same lane. Coordinates,
        // array slices, comparison values, offsets and destinations stay
        // lane-local.
        if (coarse_gradients) {
            for (Word first = 0; first < Width; first += 4) {
                const Mask quad = Mask{15} << first;
                if (!(active & quad))
                    continue;
                if ((wave.valid & quad) != quad)
                    return Status::UndefinedInput;
                const Mask selected = LaneBit(first);
                for (Word k = 0; k < derivative_count; ++k)
                    if (!(wave.vector_defined[derivative_reg + k] & selected))
                        return Status::UndefinedInput;
                if (lod_clamp &&
                    !(wave.vector_defined[coordinate_reg + coords] & selected))
                    return Status::UndefinedInput;
            }
        }
        const auto depth_at = [&](Word level) { return layout->Slices(level); };
        const auto& mip_offsets = layout->offsets;
        const Word levels = layout->levels;
        if (sampled && !level_zero && !select_lod && levels != 1)
            return Status::MemoryFault;
        Word clamp_x = 0, clamp_y = 0, clamp_z = 0, min_lod = 0, max_lod = 0, mip_filter = 0;
        std::array<Word, 4> border_color{};
        Word compare_function = 0;
        auto reduction = TextureReduction::Blend;
        std::int32_t lod_bias = 0;
        bool linear_mag = false, linear_min = false, seamless_cube = false;
        bool half_border_xy = false, half_border_z = false;
        Word z_filter = 0;
        if (sampled) {
            for (Word k = 0; k < 4; ++k)
                if (!wave.scalar_defined[sampler + k])
                    return Status::UndefinedInput;
            const Word s0 = wave.sgpr[sampler], s1 = wave.sgpr[sampler + 1];
            const Word s2 = wave.sgpr[sampler + 2];
            z_filter = (s2 >> 24) & 3u;
            clamp_x = s0 & 7u;
            clamp_y = (s0 >> 3) & 7u;
            clamp_z = (s0 >> 6) & 7u;
            compare_function = (s0 >> 12) & 7u;
            reduction = static_cast<TextureReduction>((s0 >> 29) & 3u);
            const Word border = wave.sgpr[sampler + 3] >> 30;
            const bool descriptor_border =
                (integer_snapshot || (number != 4u && number != 5u)) &&
                FlatImageSnapshot::PreservesFixedBorder(format_word, selection_word);
            const bool border_addressing =
                clamp_x >= 4 || (!one_d && clamp_y >= 4) || (volume && clamp_z >= 4);
            const bool fixed_border = ((data[0] & ImageSnapshotFixedBorder) || descriptor_border) &&
                                      !cube && !unnormalized && (!volume || z_filter);
            const auto valid_clamp = [fixed_border](Word mode) {
                return mode <= 3 || fixed_border;
            };
            half_border_xy = HalfBorder(clamp_x) || (!one_d && HalfBorder(clamp_y));
            half_border_z = volume && HalfBorder(clamp_z);
            const bool prefilter_border = half_border_xy || half_border_z || clamp_x == 7 ||
                                          (!one_d && clamp_y == 7) || (volume && clamp_z == 7);
            const Word mag = (s2 >> 20) & 3u, min = (s2 >> 22) & 3u;
            min_lod = s1 & 4095u;
            max_lod = (s1 >> 12) & 4095u;
            mip_filter = (s2 >> 26) & 3u;
            lod_bias = static_cast<std::int32_t>((s2 & 0x3fffu) ^ 0x2000u) - 0x2000;
            if (!valid_clamp(clamp_x) || (!one_d && !valid_clamp(clamp_y)) ||
                (one_d && array && unnormalized) ||
                (prefilter_border && (gather || has_offset)) ||
                (volume && (!valid_clamp(clamp_z) || z_filter == 3 ||
                            (integer_snapshot && z_filter == 2))) ||
                (s0 & 0x0ff80e00u) ||
                reduction > TextureReduction::Max ||
                (reduction != TextureReduction::Blend &&
                 (gather || comparison || cube || integer_snapshot || unnormalized || volume)) ||
                ((s0 >> 15) & 1u) != Word(unnormalized) || (!select_lod && (min_lod || lod_bias)) ||
                min_lod > max_lod || (s2 & 0x300fc000u) || mag > 1 || min > 1 ||
                (unnormalized && mag != min) || mip_filter > 2 ||
                (integer_snapshot && (mag || min || mip_filter == 2)) ||
                (gather && !level_zero && levels > 1 && mip_filter == 2) ||
                ((border != 3) &&
                 ((clamp_x >= 4 && clamp_x != 6) || (!one_d && clamp_y >= 4 && clamp_y != 6))))
                return Status::InvalidProgram;
            if (border == 3 && border_addressing && !lod_query) {
                const auto border_format = StorageImageFormat::Decode(format_word);
                if (integer_snapshot || !border_format ||
                    !FlatImageSnapshot::IdentityPhysicalSelection(format_word, selection_word) ||
                    (dmask >> border_format->format.components))
                    return Status::InvalidProgram;
                const auto table = std::ranges::find(resources, ResourceKind::SamplerBorderTable,
                                                     &RawBufferView::kind);
                const Word first = (wave.sgpr[sampler + 3] & 4095u) * 4;
                if (table == resources.end() || first + 4 > table->data.size() ||
                    table->data.size() > MaxSamplerBorderWords || table->data.size() % 4)
                    return Status::MemoryFault;
                std::ranges::copy(table->data.subspan(first, 4), border_color.begin());
                if (!std::ranges::all_of(border_color, Float32::Finite))
                    return Status::UndefinedInput;
                if (comparison && !ValidDepthOperand(border_color[0]))
                    return Status::UndefinedInput;
            } else {
                const Word one = integer_snapshot ? 1u : 0x3f800000u;
                if (border == 2)
                    border_color.fill(one);
                else if (border == 1)
                    border_color[3] = one;
            }
            linear_mag = mag == 1;
            linear_min = min == 1;
            seamless_cube = cube && !(s0 & (1u << 28));
        }
        const bool select_texel_filter = linear_mag != linear_min && !min_lod && max_lod != 0;
        const bool needs_implicit_lod =
            implicit_lod && (lod_query || (levels > 1 && mip_filter) || select_texel_filter);
        const auto draw_trace = FindDrawTrace(resources);
        if (!draw_trace)
            return Status::InvalidProgram;
        DrawSampleTrace sample_trace(sampled && !lod_query && !draw_trace->empty() &&
                                     !DrawTraceSkipRead(*draw_trace, binding_index));
        std::array<Word, Width> trace_offsets{};
        std::array<std::array<Word, 4>, Width> values{};
        bool any_lod_clamped = false;
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Word lod_lane = coarse_gradients ? lane & ~3u : lane;
            sample_trace.BeginLane();
            Word x = wave.vgpr[coordinate_reg][lane];
            if (query) {
                if (x >= levels)
                    return Status::MemoryFault;
                const Word width = layout->Width(x);
                if (one_d)
                    values[lane] = {width, array ? slices : 0u, 0u, levels};
                else
                    values[lane] = {width, layout->Height(x),
                                    extended ? depth_at(x) : 0, levels};
                continue;
            }
            Word y = one_d ? 0u : wave.vgpr[coordinate_reg + 1][lane];
            Word z = one_d ? (array ? wave.vgpr[coordinate_reg + 1][lane] : 0u)
                           : extended ? wave.vgpr[coordinate_reg + 2][lane] : 0u;
            const Word mip = explicit_mip ? wave.vgpr[coordinate_reg + coords][lane] : 0;
            if (mip >= levels)
                return Status::MemoryFault;
            const Word width = std::max(1u, base_width >> mip);
            const Word height = std::max(1u, base_height >> mip);
            const Word start = mip_offsets[mip];
            if (!sampled) {
                if (x >= width || y >= height || z >= depth_at(mip))
                    return Status::MemoryFault;
                const auto at = start + ((Mask{z} * height + y) * width + x) * 4;
                trace_offsets[lane] = static_cast<Word>(at);
                if (packed) {
                    const auto result = packed_transfer->Load(data.subspan(at, 4), packed_signed);
                    if (!result)
                        return Status::UndefinedInput;
                    values[lane] = *result;
                } else {
                    for (Word component = 0; component < 4; ++component)
                        values[lane][component] = data[at + component];
                }
                continue;
            }
            if (cube && !CubeTexture::FixCoordinates(x, y, z, slices))
                return Status::UndefinedInput;
            if (lod_query) {
                const auto raw = cube
                                     ? CubeQuadLodQ8(wave, coordinate_reg, lane, base_width,
                                                     slices)
                                     : QuadLodQ8(wave, coordinate_reg, lane, base_width,
                                                 one_d ? 0u : base_height,
                                                 volume ? slices : 0);
                // -8192 is the zero-gradient sentinel of the sampling
                // profile, not a certified guest-visible log(0) result.
                if (!raw || *raw == -8192)
                    return Status::UndefinedInput;
                const auto biased = SaturatingLodAdd(*raw, lod_bias);
                const auto clamped = std::clamp(biased, static_cast<std::int32_t>(min_lod),
                                                static_cast<std::int32_t>(max_lod));
                Word level = std::min(static_cast<Word>(clamped), (levels - 1) * 256);
                if (mip_filter == 0)
                    level = 0;
                else if (mip_filter == 1)
                    level = std::min((level + 128) / 256, levels - 1) * 256;
                // Q8 values are exactly representable here as binary32.
                const auto to_bits = [](std::int32_t q) {
                    return std::bit_cast<Word>(static_cast<float>(q) / 256.f);
                };
                values[lane] = {to_bits(static_cast<std::int32_t>(level)), to_bits(biased), 0, 0};
                continue;
            }
            Word lo_mip = mip, hi_mip = mip, blend = 0;
            bool linear = gather || linear_mag;
            if (select_lod) {
                std::optional<std::int32_t> lod{0};
                if (explicit_lod)
                    lod = TextureCoordinate(wave.vgpr[coordinate_reg + coords][lane], 1);
                else if (explicit_gradients)
                    lod = ExplicitLodQ8(wave, derivative_reg,
                                        coarse_gradients ? lane & ~3u : lane, base_width,
                                        one_d ? 0u : base_height, volume ? slices : 0);
                else if (needs_implicit_lod)
                    lod = cube ? CubeQuadLodQ8(wave, coordinate_reg, lane, base_width, slices)
                               : QuadLodQ8(wave, coordinate_reg, lane, base_width,
                                           one_d ? 0u : base_height, volume ? slices : 0);
                if (!lod)
                    return Status::UndefinedInput;
                if (sample_bias) {
                    const auto bias = TextureCoordinate(wave.vgpr[modifiers][lane], 1);
                    if (!bias)
                        return Status::UndefinedInput;
                    *lod = SaturatingLodAdd(*lod, *bias);
                }
                // LLVM/Mesa model the shader clamp as a minimum LOD.
                // The older ISA prose is ambiguous; require a nonnegative
                // value within the sampler range for this candidate profile.
                std::int32_t lower = static_cast<std::int32_t>(min_lod);
                if (lod_clamp) {
                    const auto shader_min = TextureCoordinate(
                        wave.vgpr[coordinate_reg + coords][lod_lane], 1);
                    if (!shader_min || *shader_min < 0 || *shader_min > static_cast<std::int32_t>(max_lod))
                        return Status::UndefinedInput;
                    lower = std::max(lower, *shader_min);
                }
                const auto requested_lod = SaturatingLodAdd(*lod, lod_bias);
                const auto biased_lod = std::clamp(
                    requested_lod, lower, static_cast<std::int32_t>(max_lod));
                // Gather always addresses a 2x2 footprint. Mip selection is
                // independent of the sampler's point/linear texel filter.
                linear = gather || (biased_lod > 0 ? linear_min : linear_mag);
                const Word q = std::min(static_cast<Word>(biased_lod), (levels - 1) * 256);
                any_lod_clamped |= biased_lod != requested_lod ||
                                   q != static_cast<Word>(biased_lod);
                if (mip_filter == 1)
                    lo_mip = hi_mip = std::min((q + 128) / 256, levels - 1);
                else if (mip_filter == 2) {
                    lo_mip = q / 256;
                    hi_mip = std::min(lo_mip + 1, levels - 1);
                    blend = q % 256;
                }
            }
            const bool linear_z = z_filter ? z_filter == 2 : linear;
            const Word reference = comparison ? wave.vgpr[reference_reg][lane] : 0;
            if (comparison && !ValidDepthOperand(reference))
                return Status::UndefinedInput;
            const Word packed_offset = has_offset ? wave.vgpr[inst.a][lane] : 0;
            const auto offset_q8 = [&](Word axis) {
                const auto bits = static_cast<std::int32_t>((packed_offset >> (axis * 8)) & 63u);
                return ((bits ^ 32) - 32) * 256;
            };
            const auto sample_level = [&](Word level, Word output) -> std::optional<Word> {
                if (comparison && !gather && output == 3)
                    return 0x3f800000u;
                const Word component = comparison ? 0u :
                    gather ? static_cast<Word>(std::countr_zero(dmask)) : output;
                const Word w = std::max(1u, base_width >> level);
                const Word h = std::max(1u, base_height >> level);
                const Word sample_x = MirroredBorder(clamp_x) ? x & 0x7fffffffu : x;
                const Word sample_y = MirroredBorder(clamp_y) ? y & 0x7fffffffu : y;
                auto qx = TextureCoordinate(sample_x, unnormalized ? 1 : w);
                auto qy = one_d ? std::optional<std::int32_t>{128}
                                : TextureCoordinate(sample_y, unnormalized ? 1 : h);
                if (!qx || !qy)
                    return std::nullopt;
                const auto face_qx = *qx, face_qy = *qy;
                *qx = ClampBorderCoordinate(*qx + offset_q8(0), w, clamp_x);
                if (!one_d)
                    *qy = ClampBorderCoordinate(*qy + offset_q8(1), h, clamp_y);
                const auto ix = FloorQ8(*qx - (linear ? 128 : 0));
                const auto iy = FloorQ8(*qy - (linear ? 128 : 0));
                const Word depth = depth_at(level);
                Word layer0 = 0, layer1 = 0, fz = 0;
                if (array || cube) {
                    const auto qz = TextureCoordinate(z, 1);
                    if (!qz)
                        return std::nullopt;
                    layer0 = layer1 = static_cast<Word>(
                        std::clamp(FloorQ8(*qz + 128), 0, static_cast<std::int32_t>(depth - 1)));
                } else if (volume) {
                    const Word sample_z = MirroredBorder(clamp_z) ? z & 0x7fffffffu : z;
                    auto qz = TextureCoordinate(sample_z, unnormalized ? 1 : depth);
                    if (!qz)
                        return std::nullopt;
                    *qz = ClampBorderCoordinate(*qz + offset_q8(2), depth, clamp_z);
                    const auto iz = FloorQ8(*qz - (linear_z ? 128 : 0));
                    layer0 = AddressTexel(iz, depth, clamp_z);
                    layer1 = linear_z ? AddressTexel(iz + 1, depth, clamp_z) : layer0;
                    fz = linear_z ? static_cast<Word>(*qz - 128 - iz * 256) : 0;
                }
                if (seamless_cube) {
                    bool comparison_valid = true;
                    const auto fetch = [&](CubeTexture::TexelTap tap) {
                        const Word at = static_cast<Word>(mip_offsets[level] +
                                    ((Mask{tap.layer} * h + tap.y) * w + tap.x) * 4);
                        sample_trace.Tap(at);
                        const Word raw = data[at + component];
                        if (!comparison)
                            return raw;
                        const auto compared = CompareDepth(reference, raw, compare_function);
                        if (!compared) {
                            comparison_valid = false;
                            return Word{0};
                        }
                        return *compared;
                    };
                    const auto average = [](Word a, Word b, Word c) -> std::optional<Word> {
                        if (!Float32::Finite(a) || !Float32::Finite(b) || !Float32::Finite(c))
                            return std::nullopt;
                        if (a == b && b == c)
                            return a;
                        constexpr Word third = 0x3eaaaaabu;
                        const Word v = Float32::Fma(
                            c, third,
                            Float32::Fma(b, third,
                                         Float32::Evaluate(Float32::Function::Mul, a, third, 12),
                                         12),
                            12);
                        return Float32::Finite(v) ? std::optional<Word>{v} : std::nullopt;
                    };
                    const auto result = gather ? CubeTexture::GatherSeamlessOffset(
                            layer0, w, face_qx, face_qy, offset_q8(0), offset_q8(1), output,
                            fetch) : CubeTexture::SampleSeamlessOffset(
                        layer0, w, face_qx, face_qy, offset_q8(0), offset_q8(1), linear,
                        fetch, TextureLerp, average);
                    return comparison_valid ? result : std::nullopt;
                }
                const Word border = border_color[component];
                const auto sample_layer = [&](Word layer) -> std::optional<Word> {
                    if (layer == depth)
                        return comparison ? CompareDepth(reference, border, compare_function)
                                          : std::optional<Word>{border};
                    const auto fetch = [&](std::int32_t tx, std::int32_t ty) -> std::optional<Word> {
                        const Word sx = AddressTexel(tx, w, clamp_x);
                        const Word sy = AddressTexel(ty, h, clamp_y);
                        Word raw;
                        if (sx == w || sy == h) {
                            raw = border;
                        } else {
                            const Word at = static_cast<Word>(mip_offsets[level] +
                                ((Mask{layer} * h + sy) * w + sx) * 4);
                            sample_trace.Tap(at);
                            raw = data[at + component];
                        }
                        return comparison ? CompareDepth(reference, raw, compare_function)
                                          : std::optional<Word>{raw};
                    };
                    if (gather)
                        return fetch(ix + (output == 1 || output == 2), iy + (output < 2));
                    const auto p00 = fetch(ix, iy);
                    if (!p00)
                        return std::nullopt;
                    const bool reduce = reduction != TextureReduction::Blend;
                    if (!linear)
                        return !reduce || Float32::Finite(*p00) ? p00 : std::nullopt;
                    const Word fx = static_cast<Word>(*qx - 128 - ix * 256);
                    const Word fy = static_cast<Word>(*qy - 128 - iy * 256);
                    const auto p10 = reduce && !fx ? p00 : fetch(ix + 1, iy);
                    if (!p10)
                        return std::nullopt;
                    const auto top = TextureFilter(*p00, *p10, fx, reduction);
                    if (!top || one_d || (reduce && !fy))
                        return top;
                    const auto p01 = fetch(ix, iy + 1);
                    const auto p11 = reduce && !fx ? p01 : fetch(ix + 1, iy + 1);
                    if (!p01 || !p11)
                        return std::nullopt;
                    const auto bottom = TextureFilter(*p01, *p11, fx, reduction);
                    if (!top || !bottom)
                        return std::nullopt;
                    return TextureFilter(*top, *bottom, fy, reduction);
                };
                const auto first = sample_layer(layer0);
                if (!first || !fz || layer0 == layer1)
                    return first;
                const auto second = sample_layer(layer1);
                return second ? TextureFilter(*first, *second, fz, reduction) : std::nullopt;
            };
            for (Word component = 0; component < 4; ++component) {
                if (!(output_mask & (1u << component)))
                    continue;
                const auto first_value = sample_level(lo_mip, component);
                if (!first_value)
                    return Status::UndefinedInput;
                if (!blend || lo_mip == hi_mip) {
                    values[lane][component] = *first_value;
                    continue;
                }
                const auto second_value = sample_level(hi_mip, component);
                if (!second_value)
                    return Status::UndefinedInput;
                const auto result = TextureFilter(*first_value, *second_value, blend, reduction);
                if (!result)
                    return Status::UndefinedInput;
                values[lane][component] = *result;
            }
        }
        if (!query && !lod_query) {
            const auto recorded = sampled ? sample_trace.Commit(resources, binding_index) :
                RecordDrawImageTrace(resources, binding_index, trace_offsets, active, false, DrawTraceRead);
            if (recorded != Status::Advanced)
                return recorded;
        }
        wave.lod_clamped |= any_lod_clamped;
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            Word dest = inst.dst;
            for (Word component = 0; component < 4; ++component) {
                if (output_mask & (1u << component))
                    wave.SetVector(dest++, lane, values[lane][component]);
            }
        }
        ++wave.pc;
        return Status::Advanced;
    }

    static Status StepScalarMemoryRead(WaveState& wave, const Instruction& inst,
                                       std::span<const RawBufferView> buffers) {
        ScalarRead read;
        const auto status = ResolveScalarRead(wave, inst, read);
        if (status != Status::Advanced)
            return status;
        // Resolve each dword independently: a single guest scalar load can
        // cross adjacent captured intervals or differently sized aliases.
        // Compare overlapping immutable views rather than host pointers.
        // All words must resolve before the first destination is touched.
        std::array<Word, 16> values{};
        for (Word i = 0; i < read.width; ++i) {
            const Mask address = read.address + Mask{i} * sizeof(Word);
            std::optional<Word> value;
            for (const auto& buffer : buffers) {
                if (buffer.kind != ResourceKind::ScalarMemory &&
                    (buffer.kind != ResourceKind::Buffer || !buffer.scalar_readable))
                    continue;
                const Mask start = buffer.descriptor[0] | (Mask{buffer.descriptor[1] & 255u} << 32);
                if ((start & 3) || address < start)
                    continue;
                const Mask index = (address - start) / sizeof(Word);
                if (index >= buffer.data.size())
                    continue;
                const Word candidate = buffer.data[index];
                if (value && *value != candidate)
                    return Status::MemoryFault;
                value = candidate;
            }
            if (!value)
                return Status::MemoryFault;
            values[i] = *value;
        }
        for (Word i = 0; i < read.width; ++i)
            wave.SetScalar(inst.dst + i, values[i]);
        ++wave.pc;
        return Status::Advanced;
    }

    // Validate the complete resource pairing before a GWS instruction
    // can mutate counters or clear ownership. Keep GDS payload untouched.
    static std::optional<std::span<Word>> GwsGdsMetadata(
        const RawBufferView& sync, std::span<const RawBufferView> buffers) {
        if (!GwsStorageHeaderValid(sync.data) ||
            sync.data.size() != GwsStorageWords(sync.data[0], sync.data[1]) ||
            sync.sgpr || sync.scalar_readable || sync.read_only || sync.image_alias ||
            sync.descriptor != std::array<Word, 4>{} ||
            !sync.gds_group || sync.gds_group > sync.data[0])
            return std::nullopt;
        const auto overlaps = [](std::span<const Word> a, std::span<const Word> b) {
            if (a.empty() || b.empty())
                return false;
            const auto x = reinterpret_cast<std::uintptr_t>(a.data());
            const auto y = reinterpret_cast<std::uintptr_t>(b.data());
            return x <= y ? y - x < a.size_bytes() : x - y < b.size_bytes();
        };
        const RawBufferView* gds = nullptr;
        std::span<Word> metadata;
        for (const auto& buffer : buffers) {
            if (&buffer == &sync)
                continue;
            if (overlaps(sync.data, buffer.data) || buffer.kind == ResourceKind::GwsSnapshot)
                return std::nullopt;
            if (!IsGdsSnapshot(buffer.kind))
                continue;
            const Word multiplier = GdsStorageMultiplier(buffer.kind);
            const auto count = buffer.data.size() / multiplier;
            if (gds || !count || count > MaxGdsWords || buffer.data.size() % multiplier ||
                buffer.sgpr || buffer.scalar_readable || buffer.read_only || buffer.image_alias ||
                !ValidGdsRangeDescriptor(buffer.descriptor, static_cast<Word>(count)))
                return std::nullopt;
            gds = &buffer;
            // A full-dispatch fence applies only to the dispatch-private
            // four-plane ledger, never to an independent graphics draw.
            if (buffer.kind == ResourceKind::GdsDispatchSnapshot) {
                if (buffer.gds_group != sync.gds_group)
                    return std::nullopt;
                metadata = buffer.data.subspan(count);
            } else if (multiplier != 1 || buffer.kind == ResourceKind::GdsSnapshotWrite) {
                return std::nullopt;
            }
        }
        if (gds && !metadata.empty()) {
            for (const auto& buffer : buffers)
                if (&buffer != gds && overlaps(gds->data, buffer.data))
                    return std::nullopt;
        }
        return metadata;
    }

    Status StepGdsAccess(WaveState& wave, const Instruction& inst,
                         std::span<const RawBufferView> buffers, std::size_t wave_index,
                         std::size_t wave_count) {
        const bool wide = inst.op == Op::GdsAccess64;
        const Word extension = static_cast<Word>(inst.imm >> 32);
        const bool extended = (extension & GdsWideTransfer) != 0;
        const bool extended_conditional = extended && wide &&
                                          (extension & 7u) ==
                                              DataShareAtomicExtension(AtomicFunction::ConditionalExchange);
        const bool narrow = (extension & GdsNarrowTransfer) != 0;
        const bool source2 = (extension & GdsSource2) != 0;
        const bool packed_source2 = source2 && (extension & GdsSource2AddressOffset);
        const bool sign = narrow && (extension & GdsNarrowSigned);
        const Word width = extended ? ((extension & GdsWide128) ? 4u : 3u) : wide ? 2u : 1u;
        const Word bytes = narrow ? ((extension & GdsNarrow16) ? 2u : 1u) :
                                    width * sizeof(Word);
        const Word alignment = extended ? 16u : bytes;
        const bool store = (inst.imm & GdsWrite) != 0;
        const bool atomic = (inst.imm & GdsAtomic) != 0;
        const bool rtn = (inst.imm & GdsReturn) != 0;
        const Word encoded = (inst.imm >> GdsFunctionShift) & 15u;
        const bool pair = (extension & GdsPair) != 0;
        const bool stride64 = (extension & GdsPairStride64) != 0;
        const Word second = (extension >> GdsPairSecondShift) & 255u;
        const Word transfers = pair || source2 ? 2u : 1u;
        const Word words_per_lane = transfers * width;
        const bool ordered = (extension & GdsOrderedCount) != 0;
        const auto fn = ordered ? ((extension & GdsOrderedSwap) ? AtomicFunction::Swap
                                                                : AtomicFunction::Add)
                                : source2 ? static_cast<AtomicFunction>((extension >> GdsSource2FunctionShift) & 15u)
                                          : extended_conditional ? AtomicFunction::ConditionalExchange
                                                                  : DecodeDataShareAtomic(
                                                                        encoded, pair || extended || narrow ? 0u : extension);
        const Word compare = (inst.imm >> GdsCompareShift) & 255u;
        const bool counter = (inst.imm & GdsWaveCounter) != 0;
        const bool cmp = atomic && AtomicTwoOperand(fn);
        if (ordered) {
            // WorkgroupState serializes the operation in guest wave creation
            // order. The graphics compatibility profile serializes replay
            // participants in planner order; queue and packet lifetime remain
            // outside this stage-local profile.
            const Word offset0 = inst.imm & 255u;
            const Word controls = extension & GdsOrderedControlMask;
            if (wide || !store || !atomic || !rtn || pair || source2 || extended || narrow ||
                inst.b || offset0 > 252 || (offset0 & 3u) ||
                (extension & ~(GdsOrderedCount | GdsOrderedControlMask)) ||
                ((controls & GdsOrderedDone) && !(controls & GdsOrderedRelease)) ||
                encoded != static_cast<Word>(fn))
                return Status::InvalidProgram;
        }
        if (pair) {
            const Word flags = static_cast<Word>(inst.imm);
            // The single-address degeneration of a paired instruction
            // needs a separate guest return/ordering contract.
            constexpr Word exchange = GdsWrite | GdsAtomic | GdsReturn |
                                      (Word(AtomicFunction::Swap) << GdsFunctionShift);
            const Word mode = flags & ~0xffffu;
            if ((extension & ~GdsPairControlMask) ||
                (mode != 0 && mode != GdsWrite && mode != exchange) ||
                (flags & 255u) == ((flags >> 8) & 255u) ||
                (store ? second > VectorRegisters - width : second != 0))
                return Status::InvalidProgram;
        } else if (source2) {
            const Word flags = static_cast<Word>(inst.imm);
            if ((extension & ~(GdsSource2 | GdsSource2AddressOffset |
                               (15u << GdsSource2FunctionShift))) ||
                (flags & ~0x7fffu) != GdsWrite || (packed_source2 && (flags & 0x7fffu)) ||
                inst.b || inst.dst ||
                fn == AtomicFunction::CmpSwap)
                return Status::InvalidProgram;
        } else if (extended || narrow) {
            const Word allowed = extended ? GdsWideTransfer | GdsWide128 |
                                                  (extended_conditional ?
                                                       DataShareAtomicExtension(
                                                           AtomicFunction::ConditionalExchange) :
                                                       0u) :
                                            GdsNarrowTransfer | GdsNarrow16 | GdsNarrowSigned;
            const bool valid_conditional = extended_conditional && store && atomic && rtn &&
                                           fn == AtomicFunction::ConditionalExchange &&
                                           encoded == static_cast<Word>(AtomicFunction::CmpSwap) &&
                                           (static_cast<Word>(inst.imm) &
                                            (GdsWrite | GdsAtomic | GdsReturn)) ==
                                               (GdsWrite | GdsAtomic | GdsReturn);
            const Word allowed_low = extended_conditional
                                         ? 0xffffu | GdsWrite | GdsAtomic | GdsReturn |
                                               (static_cast<Word>(AtomicFunction::CmpSwap)
                                                << GdsFunctionShift)
                                         : 0xffffu | GdsWrite;
            if ((wide && !valid_conditional) || (extension & ~allowed) || (store && sign) ||
                (static_cast<Word>(inst.imm) & ~allowed_low))
                return Status::InvalidProgram;
        } else if (!ordered && (!ValidDataShareAtomic(encoded, extension) ||
                   (!atomic && extension) || (fn == AtomicFunction::Wrap && (wide || !rtn)) ||
                   (fn == AtomicFunction::ConditionalExchange && (!wide || !rtn)))) {
            return Status::InvalidProgram;
        }
        if (inst.a >= VectorRegisters || (store ? inst.b > VectorRegisters - width : inst.b != 0) ||
            (store && !rtn ? inst.dst != 0 : inst.dst > VectorRegisters - words_per_lane) ||
            (counter && (wide || !store || !atomic || !rtn || inst.b ||
                         (!ordered && (inst.a ||
                                       (fn != AtomicFunction::Add && fn != AtomicFunction::Sub))))) ||
            (!ordered && !pair && !extended && !narrow && !source2 && (atomic ? !store ||
                                    (cmp ? compare > VectorRegisters - width : compare != 0)
                              : inst.imm >= GdsAtomic)))
            return Status::InvalidProgram;
        const Mask active = store ? wave.exec & wave.export_lanes : wave.exec;
        if (!active) {
            ++wave.pc;
            return Status::Advanced;
        }
        const Word ordered_lane = static_cast<Word>(std::countr_zero(active));
        const auto defined = [&](Word reg) {
            for (Word k = 0; k < width; ++k) {
                if ((wave.vector_defined[reg + k] & active) != active)
                    return false;
            }
            return true;
        };
        if (counter && !ordered && active != wave.exec)
            return Status::UndefinedInput; // helper-lane counter allocation is not certified
        if (!wave.m0_defined ||
            (ordered ? !(wave.vector_defined[inst.a] & LaneBit(ordered_lane))
                     : !counter && (wave.vector_defined[inst.a] & active) != active) ||
            (store && !counter && !ordered && !source2 && !defined(inst.b)) ||
            (pair && store && !defined(second)) || (cmp && !defined(compare)))
            return Status::UndefinedInput;
        const Word ordered_value = ordered ? wave.vgpr[inst.a][ordered_lane] : 0u;

        std::span<Word> snapshot;
        std::span<Word> access_state;
        std::span<Word> owners;
        std::span<Word> last_group;
        Word owner{};
        ResourceKind kind = ResourceKind::GdsSnapshot;
        Word gds_vm_base_bytes{}, gds_vm_size_bytes{};
        for (const auto& buffer : buffers) {
            if (!IsGdsSnapshot(buffer.kind))
                continue;
            const Word multiplier = GdsStorageMultiplier(buffer.kind);
            const auto words = buffer.data.size() / multiplier;
            if (!snapshot.empty() || !words || words > MaxGdsWords ||
                buffer.data.size() % multiplier ||
                buffer.sgpr || buffer.scalar_readable ||
                !ValidGdsRangeDescriptor(buffer.descriptor, static_cast<Word>(words)))
                return Status::InvalidProgram;
            snapshot = buffer.data.first(words);
            gds_vm_base_bytes = buffer.descriptor[0];
            gds_vm_size_bytes = buffer.descriptor[1];
            if (multiplier > 1)
                access_state = buffer.data.subspan(words, words);
            if (buffer.kind == ResourceKind::GdsDispatchSnapshot ||
                buffer.kind == ResourceKind::GdsDrawSnapshot) {
                if (!buffer.gds_group || buffer.gds_group > GdsOwnerMask ||
                    (buffer.kind == ResourceKind::GdsDrawSnapshot && buffer.gds_group > GdsDrawGroupMask))
                    return Status::InvalidProgram;
                owners = buffer.data.subspan(words * 2, words);
                last_group = buffer.data.subspan(words * 3, words);
                owner = buffer.gds_group;
            }
            kind = buffer.kind;
            if (kind == ResourceKind::GdsDrawSnapshot) {
                // Even a direct reference invocation must keep the private
                // ownership planes outside every shader-visible span.
                const auto first = reinterpret_cast<std::uintptr_t>(buffer.data.data());
                for (const auto& other : buffers) {
                    if (&other == &buffer || other.data.empty())
                        continue;
                    const auto start = reinterpret_cast<std::uintptr_t>(other.data.data());
                    if (first < start + other.data.size_bytes() &&
                        start < first + buffer.data.size_bytes())
                        return Status::InvalidProgram;
                }
            }
        }
        std::span<Word> gws_scope;
        if (kind == ResourceKind::GdsDispatchSnapshot) {
            for (const auto& sync : buffers) {
                if (sync.kind != ResourceKind::GwsSnapshot)
                    continue;
                if (sync.gds_group != owner || sync.data.size() < GwsWaitBase ||
                    sync.data[1] != waves.size() || !GwsGdsMetadata(sync, buffers) ||
                    sync.data[3] > sync.data[0])
                    return Status::InvalidProgram;
                gws_scope = sync.data;
            }
        }
        const bool atomic_snapshot = kind == ResourceKind::GdsAtomicSnapshot;
        if ((store && kind == ResourceKind::GdsSnapshot) ||
            (atomic_snapshot && !atomic) ||
            (kind == ResourceKind::GdsSnapshotWrite && waves.size() != 1))
            return Status::InvalidProgram;
        if (!access_state.empty() && (waves.size() > GdsWaveBits || generation >= GdsPhaseLimit))
            return Status::InvalidProgram;
        const Word phase = static_cast<Word>(generation) << GdsPhaseShift;
        const Word wave_bit = access_state.empty() ? 0u : 1u << wave_index;
        Word base = GdsOrderedAddressBase(wave.m0);
        Word size = GdsOrderedAddressSize(wave.m0);
        if (gds_vm_size_bytes) {
            if (base > gds_vm_size_bytes || size > gds_vm_size_bytes - base)
                return Status::MemoryFault;
            base += gds_vm_base_bytes;
        }
        const Word offset = inst.imm & 0xffffu;
        if ((base & (alignment - 1)) || base + size > snapshot.size_bytes())
            return Status::MemoryFault;
        const auto read = [&](Word reg, Word lane) {
            return Mask{wave.vgpr[reg][lane]} | (wide ? Mask{wave.vgpr[reg + 1][lane]} << 32 : 0);
        };
        const auto read_memory = [&](Word index) {
            return Mask{snapshot[index]} | (wide ? Mask{snapshot[index + 1]} << 32 : 0);
        };
        using LaneWords = std::array<Word, 4>;
        std::array<LaneWords, Width> indices{}, values{}, next_access{}, next_owner{}, next_last{},
            write_masks{}, loaded{}, stored{};
        std::array<Mask, Width> comparisons{};
        const auto ToMask = [&](const LaneWords& words, Word count) {
            Mask result = 0;
            for (Word k = 0; k < count; ++k)
                result |= Mask{words[k]} << (k * 32);
            return result;
        };
        std::array<LaneWords, Width> exchange_old{};
        const Word scale = bytes * (stride64 ? 64u : 1u);
        const bool draw_gds = kind == ResourceKind::GdsDrawSnapshot;
        // Keep overwrite admission local to the tracked draw path. In
        // particular, an exchange must not enter the global reduction
        // shortcut used for commuting arithmetic atomics.
        const bool pure_store = draw_gds && store && !source2 && !narrow &&
            (!atomic || (!rtn && !pair && fn == AtomicFunction::Swap));
        const Word reduction = pure_store ? GdsDrawStoreClass :
                               draw_gds ? GdsReductionClass(inst) : 0;
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Word relative = counter || ordered ? 0 : wave.vgpr[inst.a][lane];
            const auto source_addresses = DecodeSource2Addresses(relative, offset, packed_source2);
            const bool same_source = source_addresses.destination == source_addresses.source;
            for (Word transfer = 0; transfer < transfers; ++transfer) {
                const auto address = source2 ? (transfer ? source_addresses.source : source_addresses.destination)
                    : std::int64_t{relative} + (pair ? ((offset >> (transfer * 8)) & 255u) * scale : offset);
                if (address < 0 || (address & (alignment - 1)) || address + bytes > size)
                    return Status::MemoryFault;
                // For a zero displacement the source is also the destination.
                // Keep its write ownership instead of overwriting it with a read.
                const bool writes = store && (!source2 || !transfer || same_source);
                // SRC2 arithmetic is atomic at A, but is an ordinary
                // read at B. Track the addresses independently; a
                // memory copy or A==B stays in the conservative write class.
                const bool address_atomic = (atomic && !pure_store) ||
                    (source2 && !transfer && !same_source && fn != AtomicFunction::Swap);
                const Word access = address_atomic ? GdsAtomicAccess :
                                    writes ? GdsWriteAccess : GdsReadAccess;
                const Word first = static_cast<Word>((base + address) / sizeof(Word));
                const Word shift = static_cast<Word>((base + address) & 3u) * 8u;
                const Word component_mask = narrow ? (1u << (bytes * 8)) - 1u : ~Word{0};
                for (Word k = 0; k < width; ++k) {
                    const Word slot = transfer * width + k;
                    const Word index = first + k;
                    indices[lane][slot] = index;
                    const Word source = ordered ? inst.a : transfer ? second : inst.b;
                    const bool equal_store = pure_store &&
                        wave.vgpr[source + k][lane] == snapshot[index];
                    if (!owners.empty()) {
                        if (!gws_scope.empty() && !GwsScopeAllows(gws_scope, owner - 1, index))
                            return Status::ConflictingWrites;
                        if (draw_gds) {
                            const auto tracked = TrackDrawGds(owners[index], last_group[index],
                                                              owner, access, reduction, equal_store);
                            next_owner[lane][slot] = tracked.owner;
                            next_last[lane][slot] = tracked.last;
                        } else {
                            next_owner[lane][slot] = TrackDispatchGds(owners[index], owner, access);
                            next_last[lane][slot] = owner;
                        }
                        if (!next_owner[lane][slot])
                            return Status::ConflictingWrites;
                    }
                    if (!access_state.empty()) {
                        const Word state = access_state[index];
                        const bool same_group = last_group.empty() ||
                            (last_group[index] & (draw_gds ? GdsDrawGroupMask : GdsOwnerMask)) == owner;
                        const Word previous = same_group && (state >> GdsPhaseShift) == generation
                                                  ? state
                                                  : phase;
                        const Word waves_in_phase = previous & (GdsWrittenInPhase - 1);
                        const Word other_waves = waves_in_phase & ~wave_bit;
                        const bool all_atomic = address_atomic &&
                                                (!waves_in_phase || (previous & GdsAtomicOnlyInPhase));
                        // Atomic serialization alone does not establish
                        // a guest order between graphics waves. Admit only
                        // a common arithmetic reduction, or an equal full
                        // overwrite which cannot expose an intermediate value.
                        const Word old_class = draw_gds ?
                            last_group[index] >> GdsDrawGroupBits : 0;
                        const bool compatible_atomic = all_atomic &&
                            (!draw_gds || (reduction && !pure_store && old_class == reduction));
                        const bool compatible_store = draw_gds && pure_store && equal_store &&
                            old_class == GdsDrawStoreClass &&
                            (owners[index] & ~GdsOwnerMask) == GdsWriteAccess;
                        if (other_waves && !compatible_atomic && !compatible_store &&
                            (writes || (previous & GdsWrittenInPhase)))
                            return Status::ConflictingWrites;
                        next_access[lane][slot] = (previous & ~GdsAtomicOnlyInPhase) | wave_bit |
                                                 (writes ? GdsWrittenInPhase : 0) |
                                                 (all_atomic ? GdsAtomicOnlyInPhase : 0);
                    }
                    if (narrow) {
                        if (store) {
                            values[lane][slot] = (wave.vgpr[source][lane] & component_mask) << shift;
                            write_masks[lane][slot] = component_mask << shift;
                        } else {
                            Word value = (snapshot[index] >> shift) & component_mask;
                            if (sign) {
                                const Word sign_bit = 1u << (bytes * 8 - 1);
                                value = (value ^ sign_bit) - sign_bit;
                            }
                            values[lane][slot] = value;
                        }
                    } else {
                        values[lane][slot] = store && !counter && !source2
                            ? ordered && lane != ordered_lane ? 0u
                                                            : wave.vgpr[source + k][lane]
                            : snapshot[index];
                        write_masks[lane][slot] = ~Word{0};
                    }
                }
            }
            if (cmp)
                comparisons[lane] = read(compare, lane);
            if (store && !atomic && !source2) {
                // Compare every dword, including a first transfer aliasing
                // another lane's second transfer. Nothing has been published.
                for (Word other = 0; other <= lane; ++other) {
                    if (!(active & LaneBit(other)))
                        continue;
                    for (Word slot = 0; slot < words_per_lane; ++slot) {
                        const Word prior_count = other == lane ? slot : words_per_lane;
                        for (Word prior = 0; prior < prior_count; ++prior) {
                            if (indices[other][prior] == indices[lane][slot] &&
                                ((values[other][prior] ^ values[lane][slot]) &
                                 write_masks[other][prior] & write_masks[lane][slot]))
                                return Status::ConflictingWrites;
                        }
                    }
                }
            }
        }
        // A uniform reduction is order independent across lanes. Paired
        // exchanges and returning operations have no such proof. SRC2
        // also reads another address, so its destinations are exclusive.
        if (draw_gds && (atomic || source2) && (!reduction || pure_store)) {
            for (Word lane = 0; lane < Width; ++lane) {
                if (!(active & LaneBit(lane)))
                    continue;
                for (Word prior = 0; prior < lane; ++prior) {
                    if (!(active & LaneBit(prior)))
                        continue;
                    for (Word slot = 0; slot < words_per_lane; ++slot)
                        for (Word other = 0; other < words_per_lane; ++other)
                            if (indices[lane][slot] == indices[prior][other] &&
                                (!pure_store || values[lane][slot] != values[prior][other]))
                                return Status::ConflictingWrites;
                }
            }
        }
        // Form all old/new atomic values before publishing registers,
        // ownership metadata or backing memory. A later lane observes the
        // last earlier operation at its address, not a fresh host load.
        if (source2) {
            // The second operand is read from GDS itself. Snapshot every
            // source before publication and reject inter-lane read/write
            // aliasing whose guest arbitration order is not established.
            for (Word lane = 0; lane < Width; ++lane) {
                if (!(active & LaneBit(lane)))
                    continue;
                const Mask operand = Mask{values[lane][width]} |
                    (wide ? Mask{values[lane][width + 1]} << 32 : 0);
                for (Word other = 0; other < Width; ++other) {
                    if (other == lane || !(active & LaneBit(other)))
                        continue;
                    if (indices[lane][0] == indices[other][width])
                        return Status::ConflictingWrites;
                    if (fn == AtomicFunction::Swap && indices[lane][0] == indices[other][0]) {
                        const Mask other_operand = Mask{values[other][width]} |
                            (wide ? Mask{values[other][width + 1]} << 32 : 0);
                        if (operand != other_operand)
                            return Status::ConflictingWrites;
                    }
                }
                Mask old = read_memory(indices[lane][0]);
                for (Word other = lane; other != 0;) {
                    --other;
                    if ((active & LaneBit(other)) && indices[other][0] == indices[lane][0]) {
                        old = ToMask(stored[other], width);
                        break;
                    }
                }
                if (!AtomicInputsAdmissible(fn, old, operand, 0, wide))
                    return Status::UndefinedInput;
                const Mask result = wide ? AtomicValue64(fn, old, operand, 0)
                                         : AtomicValue(fn, Word(old), Word(operand), 0);
                for (Word k = 0; k < width; ++k)
                    stored[lane][k] = static_cast<Word>(result >> (k * 32));
            }
        } else if (atomic && pair) {
            // Exchange each address in guest logical lane order. Each
            // returning dword sees the last preceding exchange to that
            // dword, including a first/second address alias.
            for (Word lane = 0; lane < Width; ++lane) {
                if (!(active & LaneBit(lane)))
                    continue;
                for (Word slot = 0; slot < words_per_lane; ++slot) {
                    const Word index = indices[lane][slot];
                    Word old = snapshot[index];
                    bool found = false;
                    for (Word other = lane; !found;) {
                        if (active & LaneBit(other)) {
                            Word limit = other == lane ? slot : words_per_lane;
                            while (limit != 0) {
                                --limit;
                                if (indices[other][limit] == index) {
                                    old = values[other][limit];
                                    found = true;
                                    break;
                                }
                            }
                        }
                        if (other == 0)
                            break;
                        --other;
                    }
                    exchange_old[lane][slot] = old;
                }
            }
        } else if (atomic) {
            for (Word lane = 0; lane < Width; ++lane) {
                if (!(active & LaneBit(lane)))
                    continue;
                const Word index = indices[lane][0];
                if (extended_conditional) {
                    LaneWords old{};
                    for (Word k = 0; k < width; ++k)
                        old[k] = snapshot[index + k];
                    for (Word other = lane; other != 0;) {
                        --other;
                        if ((active & LaneBit(other)) && indices[other][0] == index) {
                            old = stored[other];
                            break;
                        }
                    }
                    for (Word k = 0; k < width; ++k) {
                        loaded[lane][k] = old[k];
                        const Word value = values[lane][k];
                        stored[lane][k] = (value & 0x80000000u) != 0 ? value : old[k];
                    }
                    continue;
                }
                Mask old = read_memory(index);
                const Mask operand = ordered ? Mask{ordered_value} : Mask{values[lane][0]} |
                                     (wide ? Mask{values[lane][1]} << 32 : 0);
                if (!counter && !ordered) {
                    for (Word other = lane; other != 0;) {
                        --other;
                        if ((active & LaneBit(other)) && indices[other][0] == index) {
                            old = ToMask(stored[other], width);
                            break;
                        }
                    }
                }
                if (!AtomicInputsAdmissible(fn, old, operand, comparisons[lane], wide))
                    return Status::UndefinedInput;
                const Mask result = counter || ordered
                    ? AtomicValue(fn, Word(old), ordered ? ordered_value : std::popcount(active), 0)
                    : wide ? AtomicValue64(fn, old, operand, comparisons[lane])
                           : AtomicValue(fn, Word(old), Word(operand), Word(comparisons[lane]));
                for (Word k = 0; k < width; ++k) {
                    loaded[lane][k] = static_cast<Word>(old >> (k * 32));
                    stored[lane][k] = static_cast<Word>(result >> (k * 32));
                }
            }
        }
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            for (Word slot = 0; slot < words_per_lane; ++slot) {
                const Word index = indices[lane][slot];
                if (!owners.empty()) {
                    owners[index] = next_owner[lane][slot];
                    last_group[index] = next_last[lane][slot];
                }
                if (!access_state.empty())
                    access_state[index] = next_access[lane][slot];
                if (source2) {
                    if (slot < width)
                    snapshot[index] = stored[lane][slot];
                } else if (atomic && pair) {
                    snapshot[index] = values[lane][slot];
                    wave.SetVector(inst.dst + slot, lane, exchange_old[lane][slot]);
                } else if (atomic) {
                    if ((!counter && !ordered) ||
                        lane == static_cast<Word>(std::countr_zero(active)))
                        snapshot[index] = stored[lane][slot];
                    // DS_ORDERED_COUNT issues one operation for the wave and
                    // broadcasts its pre-operation counter value to EXEC.
                    if (rtn)
                        wave.SetVector(inst.dst + slot, lane,
                                       loaded[lane][slot]);
                } else if (store) {
                    const Word mask = write_masks[lane][slot];
                    snapshot[index] = (snapshot[index] & ~mask) | values[lane][slot];
                } else {
                    wave.SetVector(inst.dst + slot, lane, values[lane][slot]);
                }
            }
        }
        if (!gws_scope.empty())
            GwsInvalidateSemaphoreProducer(gws_scope, owner);
        if (ordered) {
            for (Word lane = 0; lane < Width; ++lane)
                if (wave.exec & LaneBit(lane))
                    wave.SetVector(inst.dst, lane, loaded[ordered_lane][0]);
        }
        ++wave.pc;
        return Status::Advanced;
    }

    static Status StepBufferTransfer(WaveState& wave, const Instruction& inst,
                                     std::span<RawBufferView> buffers) {
        const bool scalar = inst.op == Op::ScalarBufferRead;
        const bool formatted = inst.op == Op::FormattedBufferRead;
        const bool store = !scalar && (inst.imm & BufferTransferStore);
        const bool subword = !scalar && (inst.imm & BufferTransferSubword);
        const bool is_signed = !scalar && (inst.imm & BufferTransferSigned);
        const bool tfe = !scalar && (inst.imm & BufferTfe);
        const Word count = scalar ? inst.imm & 31u : 1u + ((inst.imm >> 13) & 3u);
        const Word width = subword ? 1 : count;
        const bool reg_offset = scalar && (inst.imm & 32u);
        const BufferAddress address{inst.imm & ~(formatted ? Mask{BufferFormatMask} : 0)};
        if (inst.b > ScalarRegisters - 4 || (scalar && buffers.empty()) ||
            (scalar ? inst.imm >= 64 || !width || width > 16 || (width & (width - 1)) ||
                          inst.dst > ScalarRegisters - width ||
                          (reg_offset && inst.a >= ScalarRegisters)
                    : (tfe && store) || (is_signed && (!subword || store)) || (subword && count > 2) ||
                          (formatted && subword) || !address.Valid(inst.a) ||
                          inst.dst > VectorRegisters - width - Word(tfe)))
            return Status::InvalidProgram;
        const Mask active = store ? wave.exec & wave.export_lanes : wave.exec;
        if (!scalar && !active) {
            ++wave.pc;
            return Status::Advanced;
        }
        std::array<Word, 4> descriptor{};
        for (Word k = 0; k < 4; ++k) {
            if (!wave.scalar_defined[inst.b + k])
                return Status::UndefinedInput;
            descriptor[k] = wave.sgpr[inst.b + k];
        }
        if (!scalar && IsNullBufferDescriptor(descriptor)) {
            if (!address.Defined(wave, inst.a, active))
                return Status::UndefinedInput;
            if (!store)
                WriteZeroVectorResult(wave, inst.dst, width, active);
            ++wave.pc;
            return Status::Advanced;
        }
        if (buffers.empty())
            return Status::InvalidProgram;
        const auto found = std::ranges::find_if(buffers, [&](const auto& binding) {
            return binding.kind == ResourceKind::Buffer && binding.sgpr == inst.b &&
                   binding.descriptor == descriptor;
        });
        if (found == buffers.end() || (store && (found->scalar_readable || found->read_only)))
            return Status::MemoryFault;
        auto& data = found->data;
        const Word stride = (descriptor[1] >> 16) & 0x3fffu;
        if (scalar) {
            if (stride)
                return Status::InvalidProgram;
            if (reg_offset && !wave.scalar_defined[inst.a])
                return Status::UndefinedInput;
            const Word byte_offset = reg_offset ? wave.sgpr[inst.a] : 0;
            if (reg_offset && (byte_offset & 3))
                return Status::MemoryFault;
            const Word offset = reg_offset ? byte_offset / 4 : inst.a;
            if (offset > data.size() || width > data.size() - offset)
                return Status::MemoryFault;
            const auto recorded = RecordDrawBufferTrace(buffers, descriptor,
                std::span<const Word>{&offset, 1}, LaneBit(0), 4, width * 4, DrawTraceRead,
                static_cast<Word>(found - buffers.begin()));
            if (recorded != Status::Advanced)
                return recorded;
            for (Word k = 0; k < width; ++k)
                wave.SetScalar(inst.dst + k, data[offset + k]);
            ++wave.pc;
            return Status::Advanced;
        }
        const auto layout = formatted ? FormattedBufferLayout::Decode(
                                            (inst.imm >> BufferFormatShift) & 127u, descriptor[3])
                                      : std::optional<FormattedBufferLayout>{};
        if (formatted && (!layout || (store && !layout->SupportsStore(width))))
            return Status::InvalidProgram;
        const Word alignment = layout ? layout->component_bytes : subword ? count : 4;
        const Word bytes = layout ? layout->Bytes() : subword ? count : width * 4;
        if (!address.ValidStride(stride, bytes, alignment))
            return Status::InvalidProgram;
        const bool packed = formatted || subword;
        const Mask available = packed ? std::min<Mask>(data.size_bytes(),
                                                       Mask{descriptor[2]} * (stride ? stride : 1))
                                      : data.size_bytes();
        if (packed && descriptor[0] % alignment)
            return Status::MemoryFault;
        if (!address.Defined(wave, inst.a, active))
            return Status::UndefinedInput;
        if (store)
            for (Word k = 0; k < width; ++k)
                if ((wave.vector_defined[inst.dst + k] & active) != active)
                    return Status::UndefinedInput;
        std::array<Word, Width> addresses{};
        std::array<std::array<Word, 4>, Width> values{};
        const Word value_mask = subword ? (1u << (bytes * 8)) - 1u : ~Word{0};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const auto byte = address.ByteOffset(wave, inst.a, lane, stride, bytes, alignment);
            if (!byte || Mask{*byte} + bytes > std::min(available, Mask{1} << 32))
                return Status::MemoryFault;
            addresses[lane] = *byte;
            if (subword && !store) {
                const Word value = (data[*byte / 4] >> ((*byte & 3u) * 8)) & value_mask;
                const Word sign = is_signed ? (value_mask + 1u) >> 1 : 0u;
                values[lane][0] = (value ^ sign) - sign;
                continue;
            }
            for (Word k = 0; k < width; ++k) {
                if (store && layout) {
                    const auto encoded = layout->Encode(wave.vgpr[inst.dst + k][lane], k);
                    if (!encoded)
                        return Status::InvalidProgram;
                    values[lane][k] = *encoded;
                } else {
                    values[lane][k] = store    ? wave.vgpr[inst.dst + k][lane] & value_mask
                                      : layout ? layout->Read(data, *byte, k)
                                               : data[*byte / 4 + k];
                }
            }
        }
        if (store) {
            for (Word lane = 0; lane < Width; ++lane) {
                if (!(active & LaneBit(lane)))
                    continue;
                for (Word other = 0; other < lane; ++other) {
                    if (!(active & LaneBit(other)))
                        continue;
                    for (Word k = 0; k < width; ++k)
                        for (Word j = 0; j < width; ++j)
                            if ((layout ? layout->BitAddress(addresses[lane], k)
                                        : Mask{addresses[lane] + k * alignment} * 8) ==
                                    (layout ? layout->BitAddress(addresses[other], j)
                                            : Mask{addresses[other] + j * alignment} * 8) &&
                                values[lane][k] != values[other][j])
                                return Status::ConflictingWrites;
                }
            }
        }
        const auto recorded = RecordDrawBufferTrace(buffers, descriptor,
            std::span<const Word>{addresses}, active, 1, bytes,
            store ? DrawTraceStore : DrawTraceRead, static_cast<Word>(found - buffers.begin()));
        if (recorded != Status::Advanced)
            return recorded;
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Word address = addresses[lane];
            if (store && subword) {
                auto& dest = data[address / 4];
                const Word shift = (address & 3u) * 8;
                dest = (dest & ~(value_mask << shift)) | (values[lane][0] << shift);
                continue;
            }
            for (Word k = 0; k < width; ++k) {
                if (store && layout)
                    layout->Store(data, address, k, values[lane][k]);
                else if (store)
                    data[address / 4 + k] = values[lane][k];
                else
                    wave.SetVector(inst.dst + k, lane, values[lane][k]);
            }
        }
        ++wave.pc;
        return Status::Advanced;
    }

    static Status StepBuffer(WaveState& wave, const Instruction& inst,
                             std::span<RawBufferView> buffers) {
        // Offset bits 0..11, idxen bit 12, atomic function bits 13..16,
        // GLC old-value return bit 17. All operands are snapshotted.
        const bool read = inst.op == Op::BufferRead32;
        const bool wide = inst.op == Op::BufferAtomic64;
        const bool atomic = inst.op == Op::BufferAtomic32 || wide;
        const bool tfe = (inst.imm & BufferTfe) != 0;
        const auto fn = DecodeBufferImageAtomic(static_cast<Word>((inst.imm >> 13) & 15));
        const bool cmp = atomic && AtomicTwoOperand(fn);
        const bool rtn = atomic && (inst.imm & (1u << 17));
        const Word width = wide ? 2 : 1;
        const Word operands = width * (cmp ? 2 : 1);
        const BufferAddress address{inst.imm};
        if (inst.dst > VectorRegisters - operands - Word(tfe) ||
            (tfe && (!read || atomic)) || !address.Valid(inst.a) ||
            inst.b > ScalarRegisters - 4 || (!atomic && (address.control & (31u << 13)))) {
            return Status::InvalidProgram;
        }
        const Mask active = read ? wave.exec : wave.exec & wave.export_lanes;
        if (!active) {
            ++wave.pc;
            return Status::Advanced;
        }
        std::array<Word, 4> descriptor{};
        for (unsigned k = 0; k < 4; ++k) {
            if (!wave.scalar_defined[inst.b + k])
                return Status::UndefinedInput;
            descriptor[k] = wave.sgpr[inst.b + k];
        }
        if (IsNullBufferDescriptor(descriptor)) {
            if (!address.Defined(wave, inst.a, active))
                return Status::UndefinedInput;
            if (read || rtn)
                WriteZeroVectorResult(wave, inst.dst, width, active);
            ++wave.pc;
            return Status::Advanced;
        }
        if (buffers.empty())
            return Status::InvalidProgram;
        const auto found = std::ranges::find_if(buffers, [&](const auto& binding) {
            return binding.kind == ResourceKind::Buffer && binding.sgpr == inst.b &&
                   binding.descriptor == descriptor;
        });
        if (found == buffers.end() || (!read && (found->scalar_readable || found->read_only)))
            return Status::MemoryFault;
        auto& buffer = *found;
        const Word stride = (descriptor[1] >> 16) & 0x3fffu;
        if (!address.ValidStride(stride, width * 4)) {
            return Status::InvalidProgram;
        }
        if (wide && descriptor[0] % 8)
            return Status::MemoryFault;
        if (!address.Defined(wave, inst.a, active)) {
            return Status::UndefinedInput;
        }
        if (!read)
            for (Word k = 0; k < operands; ++k)
                if ((wave.vector_defined[inst.dst + k] & active) != active)
                    return Status::UndefinedInput;
        const auto read_value = [&](Word reg, Word lane) -> Mask {
            return Mask{wave.vgpr[reg][lane]} | (wide ? Mask{wave.vgpr[reg + 1][lane]} << 32 : 0);
        };
        std::array<std::size_t, Width> addresses{};
        std::array<Mask, Width> values{}, comparisons{};
        for (unsigned lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const auto byte = address.ByteOffset(wave, inst.a, lane, stride, width * 4, width * 4);
            if (!byte || *byte / 4 > buffer.data.size() || width > buffer.data.size() - *byte / 4)
                return Status::MemoryFault;
            addresses[lane] = *byte / 4;
            if (!read)
                values[lane] = read_value(inst.dst, lane);
            if (cmp)
                comparisons[lane] = read_value(inst.dst + width, lane);
            if (atomic && (FloatAtomic(fn) || fn == AtomicFunction::CmpSwapF)) {
                const auto at = addresses[lane];
                const Mask old = Mask{buffer.data[at]} |
                                 (wide ? Mask{buffer.data[at + 1]} << 32 : 0);
                if (!AtomicInputsAdmissible(fn, old, values[lane], comparisons[lane], wide))
                    return Status::UndefinedInput;
            }
        }
        if (!read && !atomic) {
            for (unsigned lane = 0; lane < Width; ++lane) {
                if (!(active & LaneBit(lane)))
                    continue;
                for (unsigned other = 0; other < lane; ++other) {
                    if ((active & LaneBit(other)) && addresses[other] == addresses[lane] &&
                        values[other] != values[lane])
                        return Status::ConflictingWrites;
                }
            }
        }
        const Word access = read ? DrawTraceRead : atomic ? DrawTraceAtomicClass(fn, width, rtn)
                                                         : DrawTraceStore;
        if (atomic) {
            const auto trace = FindDrawTrace(buffers);
            if (!trace)
                return Status::InvalidProgram;
            if (!trace->empty() &&
                !DrawAtomicLanesAdmissible(std::span<const std::size_t>{addresses},
                    std::span<const Mask>{values}, active, access))
                return Status::ConflictingWrites;
        }
        const auto recorded = RecordDrawBufferTrace(buffers, descriptor,
            std::span<const std::size_t>{addresses}, active, 4, width * 4, access,
            static_cast<Word>(found - buffers.begin()));
        if (recorded != Status::Advanced)
            return recorded;
        for (unsigned lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            auto& word = buffer.data[addresses[lane]];
            if (read)
                wave.SetVector(inst.dst, lane, word);
            else if (wide) {
                auto& upper = buffer.data[addresses[lane] + 1];
                const Mask old = word | (Mask{upper} << 32);
                const Mask value = AtomicValue64(fn, old, values[lane], comparisons[lane]);
                word = static_cast<Word>(value);
                upper = static_cast<Word>(value >> 32);
                if (rtn) {
                    wave.SetVector(inst.dst, lane, static_cast<Word>(old));
                    wave.SetVector(inst.dst + 1, lane, static_cast<Word>(old >> 32));
                }
            } else if (atomic) {
                const Word old = word;
                word = AtomicValue(fn, old, static_cast<Word>(values[lane]),
                                   static_cast<Word>(comparisons[lane]));
                if (rtn)
                    wave.SetVector(inst.dst, lane, old);
            } else
                word = static_cast<Word>(values[lane]);
        }
        ++wave.pc;
        return Status::Advanced;
    }

    Word LdsMarkWritten(Word state, Word lane, Word byte_mask) const {
        if (HasLanePrivateLds()) {
            for (Word byte = 0; byte < 4; ++byte) {
                if (!(byte_mask & (1u << byte)))
                    continue;
                const Word shift = 4 + 7 * byte;
                state = (state & ~(127u << shift)) | ((lane + 1) << shift);
            }
        }
        return state | byte_mask;
    }

    bool LdsOwnedByAnotherLane(Word state, Word lane, Word byte_mask = 15) const {
        if (!HasLanePrivateLds())
            return false;
        for (Word byte = 0; byte < 4; ++byte) {
            if ((state & byte_mask & (1u << byte)) &&
                ((state >> (4 + 7 * byte)) & 127u) != lane + 1)
                return true;
        }
        return false;
    }

    std::optional<std::size_t> LdsByteLimit(const WaveState& wave) const {
        const auto allocation = lds.size() * sizeof(Word);
        if (!UsesGuestLdsBound() || !wave.exec)
            return allocation;
        if (!wave.m0_defined)
            return std::nullopt;
        if (wave.m0 == std::numeric_limits<Word>::max())
            return allocation;
        // Admit addresses within the documented low-half bound.
        return std::min(allocation, std::size_t{wave.m0 & 0xffffu});
    }

    // Two independent exchanges share an address VGPR and return consecutive
    // old-value tuples. Validate every lane before mutating LDS or VGPRs.
    // The reference scheduler uses logical lane order for overlapping atomics.
    Status StepLdsExchangePair(WaveState& wave, const Instruction& inst) {
        const Word flags = static_cast<Word>(inst.imm);
        const Word log_size = (flags >> 16) & 3u;
        const Word width = log_size == 3 ? 2u : 1u;
        const Word bytes = width * sizeof(Word);
        const Word stride = (flags & (1u << 21)) ? 64u : 1u;
        const Word second = flags >> 24;
        const std::array<Word, 2> offsets{flags & 255u, (flags >> 8) & 255u};
        if ((inst.imm >> 32) != 1 || log_size < 2 ||
            (flags & 0x00d80000u) != (1u << 20) ||
            !(flags & (1u << 18)) || offsets[0] == offsets[1] ||
            inst.a >= VectorRegisters || inst.b > VectorRegisters - width ||
            second > VectorRegisters - width || inst.dst > VectorRegisters - 2 * width)
            return Status::InvalidProgram;

        const Mask active = wave.exec;
        const auto has = [&](Word reg) { return (wave.vector_defined[reg] & active) == active; };
        if (!has(inst.a))
            return Status::UndefinedInput;
        for (Word k = 0; k < width; ++k) {
            if (!has(inst.b + k) || !has(second + k))
                return Status::UndefinedInput;
        }
        const auto byte_limit = LdsByteLimit(wave);
        if (!byte_limit)
            return Status::UndefinedInput;

        struct Transaction {
            std::array<std::size_t, 2> address{};
            std::array<Word, 4> value{};
        };
        std::array<Transaction, Width> transactions{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            auto& transaction = transactions[lane];
            for (Word part = 0; part < 2; ++part) {
                const Mask address = Mask{wave.vgpr[inst.a][lane]} +
                                     Mask{offsets[part]} * stride * bytes;
                if (address % bytes || address + bytes > *byte_limit)
                    return Status::MemoryFault;
                const auto first = static_cast<std::size_t>(address / sizeof(Word));
                transaction.address[part] = first;
                for (Word k = 0; k < width; ++k) {
                    const Word state = defined[first + k];
                    if (LdsOwnedByAnotherLane(state, lane))
                        return Status::MemoryFault;
                    if ((state & 15u) != 15u)
                        return Status::UndefinedInput;
                    transaction.value[part * width + k] =
                        wave.vgpr[(part ? second : inst.b) + k][lane];
                }
            }
        }
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const auto& transaction = transactions[lane];
            std::array<Word, 4> old{};
            for (Word part = 0; part < 2; ++part) {
                for (Word k = 0; k < width; ++k) {
                    const auto at = transaction.address[part] + k;
                    const auto slot = part * width + k;
                    old[slot] = lds[at];
                    lds[at] = transaction.value[slot];
                    defined[at] = LdsMarkWritten(0, lane, 15u);
                }
            }
            for (Word k = 0; k < 2 * width; ++k)
                wave.SetVector(inst.dst + k, lane, old[k]);
        }
        ++wave.pc;
        return Status::Advanced;
    }

    // Low 16 bits: byte offset or two encoded offsets; 16..17: log2(size).
    // Bits 18/19/20/21: store, signed load, dual, stride64. Bits 22..23
    // specify the extended single-address size (1 for 12 bytes, 2 for 16).
    // Second data VGPR in bits 24..31. Check the full transaction before writing.
    Status StepLdsTransfer(WaveState& wave, const Instruction& inst) {
        if ((inst.imm >> 32) == 1)
            return StepLdsExchangePair(wave, inst);
        const Word flags = static_cast<Word>(inst.imm);
        const Word log_size = (flags >> 16) & 3u;
        const Word extended = (flags >> 22) & 3u;
        const Word size = extended ? 4u * (2u + extended) : 1u << log_size;
        const Word alignment = extended ? 16u : size;
        const bool store = (flags & (1u << 18)) != 0;
        const bool sign = (flags & (1u << 19)) != 0;
        const bool dual = (flags & (1u << 20)) != 0;
        const bool stride64 = (flags & (1u << 21)) != 0;
        const Word second = flags >> 24;
        const bool two_addresses = dual && (!store || (flags & 255u) != ((flags >> 8) & 255u));
        const Word count = two_addresses ? 2 : 1, regs = std::max(1u, size / 4u);
        if (inst.imm > std::numeric_limits<Word>::max() ||
            (extended && (extended > 2 || log_size || dual)) ||
            (sign && (store || size > 2)) || (dual && size < 4) || (!dual && stride64) ||
            ((!store || !dual) && second) || inst.a >= VectorRegisters ||
            (store ? inst.b > VectorRegisters - regs ||
                         (two_addresses && second > VectorRegisters - regs)
                   : inst.dst > VectorRegisters - regs * count)) {
            return Status::InvalidProgram;
        }
        const Mask active = wave.exec;
        const auto has = [&](Word r) { return (wave.vector_defined[r] & active) == active; };
        if (!has(inst.a))
            return Status::UndefinedInput;
        if (store) {
            for (Word k = 0; k < regs; ++k) {
                if (!has(inst.b + k) || (two_addresses && !has(second + k)))
                    return Status::UndefinedInput;
            }
        }
        const auto byte_limit = LdsByteLimit(wave);
        if (!byte_limit)
            return Status::UndefinedInput;
        struct ByteAccess {
            Word address{};
            Word value{};
        };
        // Fixed size: at most 16 bytes per active lane. The full source
        // snapshot also preserves reads when destination overlaps address.
        std::array<std::array<ByteAccess, 16>, Width> access{};
        const Word total = size * count;
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            for (Word part = 0; part < count; ++part) {
                const Word offset =
                    dual ? ((flags >> (part * 8)) & 255u) * size * (stride64 ? 64u : 1u)
                         : flags & 65535u;
                const Mask address = Mask{wave.vgpr[inst.a][lane]} + offset;
                if (address % alignment || address + size > *byte_limit)
                    return Status::MemoryFault;
                for (Word k = 0; k < size; ++k) {
                    const Word at = static_cast<Word>(address) + k;
                    const Word shift = (at & 3) * 8;
                    const Word state = defined[at / 4];
                    if (LdsOwnedByAnotherLane(state, lane, 1u << (at & 3)))
                        return Status::MemoryFault;
                    Word value{};
                    if (store) {
                        const Word reg = (part ? second : inst.b) + k / 4;
                        value = (wave.vgpr[reg][lane] >> ((k & 3) * 8)) & 255u;
                    } else {
                        if (!(state & (1u << (at & 3))))
                            return Status::UndefinedInput;
                        value = (lds[at / 4] >> shift) & 255u;
                    }
                    access[lane][part * size + k] = {at, value};
                }
            }
        }
        if (store) {
            for (Word lane = 0; lane < Width; ++lane) {
                if (!(active & LaneBit(lane)))
                    continue;
                for (Word k = 0; k < total; ++k) {
                    const auto x = access[lane][k];
                    for (Word other = 0; other <= lane; ++other) {
                        if (!(active & LaneBit(other)))
                            continue;
                        const Word limit = other == lane ? k : total;
                        for (Word j = 0; j < limit; ++j) {
                            const auto y = access[other][j];
                            if (x.address == y.address &&
                                ((HasLanePrivateLds() && other != lane) || x.value != y.value))
                                return Status::ConflictingWrites;
                        }
                    }
                }
            }
        }
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            if (store) {
                for (Word k = 0; k < total; ++k) {
                    const auto x = access[lane][k];
                    const Word shift = (x.address & 3) * 8;
                    auto& word = lds[x.address / 4];
                    word = (word & ~(255u << shift)) | (x.value << shift);
                    auto& state = defined[x.address / 4];
                    state = LdsMarkWritten(state, lane, 1u << (x.address & 3));
                }
            } else {
                for (Word part = 0; part < count; ++part) {
                    for (Word reg = 0; reg < regs; ++reg) {
                        Word value{};
                        for (Word k = 0; k < std::min(size, 4u); ++k)
                            value |= access[lane][part * size + reg * 4 + k].value << (k * 8);
                        if (sign) {
                            const Word bit = 1u << (size * 8 - 1);
                            value = (value ^ bit) - bit;
                        }
                        wave.SetVector(inst.dst + part * regs + reg, lane, value);
                    }
                }
            }
        }
        ++wave.pc;
        return Status::Advanced;
    }

    // LDS source-two operations read a second LDS word, not a VGPR.
    // Validate the complete wave and snapshot the source values before
    // applying destination atomics in logical lane order. Reject an
    // inter-lane source/destination overlap whose result would depend on
    // undocumented GCN memory arbitration.
    Status StepLdsSource2(WaveState& wave, const Instruction& inst) {
        const Word flags = static_cast<Word>(inst.imm);
        const Word width = flags & LdsSource2Wide ? 2u : 1u;
        const auto fn = static_cast<AtomicFunction>((flags >> LdsSource2FunctionShift) & 15u);
        const bool packed = (flags & LdsSource2AddressOffset) != 0;
        if (inst.imm >> 21 || (packed && (flags & 0x7fffu)) ||
            inst.dst || inst.b || inst.a >= VectorRegisters ||
            HasLanePrivateLds() || fn == AtomicFunction::CmpSwap)
            return Status::InvalidProgram;
        const Mask active = wave.exec;
        if (!active) {
            ++wave.pc;
            return Status::Advanced;
        }
        if ((wave.vector_defined[inst.a] & active) != active)
            return Status::UndefinedInput;
        const auto limit = LdsByteLimit(wave);
        if (!limit)
            return Status::UndefinedInput;
        std::array<Word, Width> destination{}, source{};
        std::array<Mask, Width> operand{};
        const auto read = [&](Word address) {
            return Mask{lds[address]} | (width == 2 ? Mask{lds[address + 1]} << 32 : 0);
        };
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const auto [a, b] = DecodeSource2Addresses(wave.vgpr[inst.a][lane], flags, packed);
            if (a % (width * 4u) || b < 0 || b % (width * 4u) ||
                a + width * 4u > *limit || b + width * 4u > *limit)
                return Status::MemoryFault;
            destination[lane] = static_cast<Word>(a / 4);
            source[lane] = static_cast<Word>(b / 4);
            for (Word k = 0; k < width; ++k) {
                if ((defined[source[lane] + k] & 15u) != 15u ||
                    (fn != AtomicFunction::Swap && (defined[destination[lane] + k] & 15u) != 15u))
                    return Status::UndefinedInput;
            }
            operand[lane] = read(source[lane]);
            if (!FloatAtomicWidthAdmissible(fn, read(destination[lane]), operand[lane],
                                             width == 2))
                return Status::UndefinedInput;
        }
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            for (Word other = 0; other < Width; ++other) {
                if (!(active & LaneBit(other)) || lane == other)
                    continue;
                if (destination[lane] == source[other])
                    return Status::ConflictingWrites;
                if (fn == AtomicFunction::Swap && destination[lane] == destination[other] &&
                    operand[lane] != operand[other])
                    return Status::ConflictingWrites;
            }
        }
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Word at = destination[lane];
            const Mask old = read(at);
            const Mask result = width == 2 ? AtomicValue64(fn, old, operand[lane], 0) :
                AtomicValue(fn, Word(old), Word(operand[lane]), 0);
            for (Word k = 0; k < width; ++k) {
                lds[at+k] = static_cast<Word>(result >> (k*32));
                defined[at+k] = 15u;
            }
        }
        ++wave.pc;
        return Status::Advanced;
    }

    // The logical scheduler serializes atomic transactions in guest lane order.
    Status StepLdsWide(WaveState& wave, const Instruction& inst) {
        const Word flags = static_cast<Word>(inst.imm);
        const Mask extension = inst.imm >> 32;
        if (extension & LdsAtomicWide128) {
            return StepLdsConditionalExchange128(wave, inst, flags, extension);
        }
        const Word width = (flags & (1u << 16)) ? 2u : 1u;
        const Word kind = (flags >> 17) & 3u;
        const bool read = kind == 0, atom = kind == 2;
        const bool lane_private = HasLanePrivateLds();
        const bool rtn = (flags & (1u << 19)) != 0;
        const Word encoded = (flags >> 20) & 15u;
        const auto fn = DecodeDataShareAtomic(encoded, extension);
        const bool cmp = atom && AtomicTwoOperand(fn);
        const Word compare_reg = flags >> 24;
        if (!ValidDataShareAtomic(encoded, extension) || (!atom && extension) || kind > 2 ||
            (fn == AtomicFunction::Wrap && (width != 1 || !rtn)) ||
            (fn == AtomicFunction::ConditionalExchange && (width != 2 || !rtn)) ||
            (!atom && (flags >> 19) != 0) || (!cmp && compare_reg) ||
            inst.a >= VectorRegisters || ((!read) && inst.b > VectorRegisters - width) ||
            ((read || rtn) && inst.dst > VectorRegisters - width) ||
            (cmp && compare_reg > VectorRegisters - width))
            return Status::InvalidProgram;
        const Mask active = wave.exec;
        const auto has = [&](Word r, Word n) {
            for (Word k = 0; k < n; ++k)
                if ((wave.vector_defined[r + k] & active) != active)
                    return false;
            return true;
        };
        if (!has(inst.a, 1) || (!read && !has(inst.b, width)) || (cmp && !has(compare_reg, width)))
            return Status::UndefinedInput;
        const auto byte_limit = LdsByteLimit(wave);
        if (!byte_limit)
            return Status::UndefinedInput;
        const auto get = [&](Word r, Word lane) -> Mask {
            return Mask{wave.vgpr[r][lane]} | (width == 2 ? Mask{wave.vgpr[r + 1][lane]} << 32 : 0);
        };
        std::array<std::size_t, Width> addresses{};
        std::array<Mask, Width> values{}, comparisons{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Mask address = Mask{wave.vgpr[inst.a][lane]} + (flags & 65535u);
            if (address % (width * 4u) || address + width * 4u > *byte_limit)
                return Status::MemoryFault;
            addresses[lane] = static_cast<std::size_t>(address / 4u);
            for (Word k = 0; k < width; ++k) {
                const Word state = defined[addresses[lane] + k];
                if (LdsOwnedByAnotherLane(state, lane))
                    return Status::MemoryFault;
                if ((read || atom) && (state & 15u) != 15u)
                    return Status::UndefinedInput;
            }
            if (!read)
                values[lane] = get(inst.b, lane);
            if (cmp)
                comparisons[lane] = get(compare_reg, lane);
            if (atom && (FloatAtomic(fn) || fn == AtomicFunction::CmpSwapF)) {
                const auto at = addresses[lane];
                const Mask old = Mask{lds[at]} | (width == 2 ? Mask{lds[at + 1]} << 32 : 0);
                if (!AtomicInputsAdmissible(fn, old, values[lane], comparisons[lane], width == 2))
                    return Status::UndefinedInput;
            }
        }
        if (!read && !atom) {
            for (Word i = 0; i < Width; ++i)
                if (active & LaneBit(i)) {
                    for (Word j = 0; j < i; ++j)
                        if ((active & LaneBit(j)) && addresses[i] == addresses[j] &&
                            (lane_private || values[i] != values[j]))
                            return Status::ConflictingWrites;
                }
        }
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const auto at = addresses[lane];
            const Mask old = Mask{lds[at]} | (width == 2 ? Mask{lds[at + 1]} << 32 : 0);
            if (!read) {
                const Mask value =
                    atom ? (width == 2 ? AtomicValue64(fn, old, values[lane], comparisons[lane])
                                       : AtomicValue(fn, static_cast<Word>(old),
                                                     static_cast<Word>(values[lane]),
                                                     static_cast<Word>(comparisons[lane])))
                         : values[lane];
                for (Word k = 0; k < width; ++k) {
                    lds[at + k] = static_cast<Word>(value >> (k * 32));
                    defined[at + k] = LdsMarkWritten(0, lane, 15u);
                }
            }
            if (read || rtn)
                for (Word k = 0; k < width; ++k)
                    wave.SetVector(inst.dst + k, lane, static_cast<Word>(old >> (k * 32)));
        }
        ++wave.pc;
        return Status::Advanced;
    }

    Status StepLdsConditionalExchange128(WaveState& wave, const Instruction& inst,
                                         Word flags, Mask extension) {
        constexpr Word width = 4;
        const Word kind = (flags >> 17) & 3u;
        const bool rtn = (flags & (1u << 19)) != 0;
        const Word encoded = (flags >> 20) & 15u;
        const Word compare_reg = flags >> 24;
        if ((extension & ~Mask{LdsAtomicWide128 | DataShareAtomicExtension(
                                   AtomicFunction::ConditionalExchange)}) != 0 ||
            (extension & 7u) != DataShareAtomicExtension(AtomicFunction::ConditionalExchange) ||
            // B128 is still a wide DS operation. Reject a malformed internal
            // instruction that relies on the extension alone to select the
            // four-word path.
            !(flags & (1u << 16)) ||
            kind != 2 || !rtn || encoded != static_cast<Word>(AtomicFunction::CmpSwap) ||
            compare_reg || inst.a >= VectorRegisters || inst.b > VectorRegisters - width ||
            inst.dst > VectorRegisters - width)
            return Status::InvalidProgram;
        const Mask active = wave.exec;
        if (!active) {
            ++wave.pc;
            return Status::Advanced;
        }
        const auto has = [&](Word reg, Word count) {
            for (Word k = 0; k < count; ++k) {
                if ((wave.vector_defined[reg + k] & active) != active)
                    return false;
            }
            return true;
        };
        if (!has(inst.a, 1))
            return Status::UndefinedInput;
        if (!has(inst.b, width))
            return Status::UndefinedInput;
        const auto byte_limit = LdsByteLimit(wave);
        if (!byte_limit)
            return Status::UndefinedInput;
        std::array<std::size_t, Width> addresses{};
        std::array<std::array<Word, width>, Width> replacement{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Mask address = Mask{wave.vgpr[inst.a][lane]} + (flags & 65535u);
            if (address % (width * sizeof(Word)) ||
                address + width * sizeof(Word) > *byte_limit)
                return Status::MemoryFault;
            addresses[lane] = static_cast<std::size_t>(address / sizeof(Word));
            for (Word k = 0; k < width; ++k) {
                const Word at = static_cast<Word>(addresses[lane] + k);
                if (LdsOwnedByAnotherLane(defined[at], lane) || (defined[at] & 15u) != 15u)
                    return LdsOwnedByAnotherLane(defined[at], lane) ? Status::MemoryFault
                                                                     : Status::UndefinedInput;
                replacement[lane][k] = wave.vgpr[inst.b + k][lane];
            }
        }
        // Conditional exchange is an atomic transaction. Distinct lanes may
        // target one address and observe the preceding lane's publication,
        // but all source words must have been captured before any write.
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const auto at = addresses[lane];
            for (Word k = 0; k < width; ++k) {
                const Word old = lds[at + k];
                const Word value = replacement[lane][k];
                const Word next = (value & 0x80000000u) != 0 ? value : old;
                lds[at + k] = next;
                defined[at + k] = LdsMarkWritten(0, lane, 15u);
                wave.SetVector(inst.dst + k, lane, old);
            }
        }
        ++wave.pc;
        return Status::Advanced;
    }

    Status StepLds(WaveState& wave, const Instruction& inst) {
        const bool read = inst.op == Op::LdsRead32;
        const bool atomic = inst.op == Op::LdsAtomicAdd32;
        const bool lane_private_lds = HasLanePrivateLds();
        if (inst.a >= VectorRegisters || (!read && inst.b >= VectorRegisters) ||
            ((read || atomic) && inst.dst >= VectorRegisters) ||
            inst.imm > std::numeric_limits<Word>::max()) {
            return Status::InvalidProgram;
        }
        const Mask active = wave.exec;
        const auto has = [&](unsigned reg) {
            return (wave.vector_defined[reg] & active) == active;
        };
        if (!has(inst.a) || (!read && !has(inst.b))) {
            return Status::UndefinedInput;
        }
        const auto byte_limit = LdsByteLimit(wave);
        if (!byte_limit)
            return Status::UndefinedInput;
        std::array<std::size_t, Width> addresses{};
        std::array<Word, Width> data{};
        // Validate every active lane and snapshot all operands before writing
        // any memory or aliased destination register.
        for (unsigned lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane))) {
                continue;
            }
            const Mask byte_address = Mask{wave.vgpr[inst.a][lane]} + inst.imm;
            if (byte_address % sizeof(Word) != 0 || byte_address + sizeof(Word) > *byte_limit) {
                return Status::MemoryFault;
            }
            addresses[lane] = static_cast<std::size_t>(byte_address / sizeof(Word));
            const Word state = defined[addresses[lane]];
            if (LdsOwnedByAnotherLane(state, lane))
                return Status::MemoryFault;
            if ((read || atomic) && (state & 15u) != 15u)
                return Status::UndefinedInput;
            if (!read) {
                data[lane] = wave.vgpr[inst.b][lane];
            }
        }
        if (!read && !atomic) {
            for (unsigned lane = 0; lane < Width; ++lane) {
                if (!(active & LaneBit(lane))) {
                    continue;
                }
                for (unsigned other = 0; other < lane; ++other) {
                    if ((active & LaneBit(other)) && addresses[other] == addresses[lane] &&
                        (lane_private_lds || data[other] != data[lane])) {
                        return Status::ConflictingWrites;
                    }
                }
            }
        }
        for (unsigned lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane))) {
                continue;
            }
            const auto address = addresses[lane];
            if (read) {
                wave.SetVector(inst.dst, lane, lds[address]);
            } else if (atomic) {
                const Word previous = lds[address];
                lds[address] += data[lane];
                wave.SetVector(inst.dst, lane, previous);
            } else {
                lds[address] = data[lane];
                defined[address] = LdsMarkWritten(0, lane, 15u);
            }
        }
        ++wave.pc;
        return Status::Advanced;
    }

    std::vector<WaveState> waves;
    std::vector<bool> waiting;
    std::vector<Word> lds;
    std::vector<Word> defined;
    std::size_t cursor{};
    std::array<std::size_t, GdsOrderedCounterSlots> ordered_waves{};
    std::size_t generation{};
    LdsMode lds_mode;

    void AdvanceOrderedWave(Word slot) {
        auto& wave = ordered_waves.at(slot);
        wave = (wave + 1) % waves.size();
    }
};

} // namespace Shader::Virtual
