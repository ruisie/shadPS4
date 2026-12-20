// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include "shader_recompiler/gcn_wave_registers.h"
#include "shader_recompiler/virtual_bitfield.h"
#include "shader_recompiler/virtual_cube.h"
#include "shader_recompiler/virtual_float32.h"
#include "shader_recompiler/virtual_float64.h"

namespace Shader::Virtual {

// Portable semantic reference for the explicitly enumerated micro-operations.
// This is not a GCN decoder or a Vulkan execution backend. Inputs are supplied
// by a caller; undefined inputs are diagnosed rather than initialized to zero.
using Word = std::uint32_t;
using Mask = std::uint64_t;
constexpr unsigned Width = 64;
constexpr unsigned VectorRegisters = 256;
constexpr unsigned ScalarRegisters = 128;
constexpr unsigned OrdinaryScalarRegisters = 104;
constexpr unsigned ExportTargets = 64;
constexpr unsigned ExportComponents = ExportTargets * 4;
constexpr unsigned InterpComponents = 32 * 4;
constexpr Word ExportDoneBit = 1;
constexpr Word ExportValidMaskBit = 2;
constexpr Word SdwaCompareFlag = 1u << 8;
constexpr Word Float16CompareSrc0High = 1u << 4;
constexpr Word Float16CompareSrc1High = 1u << 5;
constexpr Word DppCompareFlag = 1u << 9;
constexpr Word DppCompareControlMask = 511u;
constexpr Word DppCompareModifiersShift = 10u;
constexpr Word DppCompareFetchInactive = 1u << 14;
constexpr Word DppCompare16Flag = 1u << 15;
constexpr Word DppCompare16Src0High = 1u << 16;
constexpr Word DppCompare16Src1High = 1u << 17;
constexpr Word Float16CompareFlag = 1u << 16;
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
    Mask memtime{};
    bool memtime_defined{};
    bool vskip{};
    bool killed{};
    Word csp{};
    std::uint16_t float_mode_override{};
    Word sleep_ticks{};
    Word priority{};
    bool in_thread_group{};
    bool lod_clamped{};
    // Only TRAPSTS.EXCP[8:0] is represented. Any operation that can raise an
    // exception or memory trap invalidates the snapshot until V_CLREXCP.
    Word exception_status{};
    bool exception_status_known{true};
    // Fragment replay may carry helper lanes for quad operations while only
    // exported lanes are eligible to affect wave synchronization.
    bool gws_export_mask{};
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
    Mask export_lanes = valid;
    Mask export_valid{};
    bool export_done{};
    bool export_has_valid_mask{};
    // Explicit primitive-local parameter provider for diagnostic graphics replay.
    std::array<std::array<Word, 3>, InterpComponents> interp_values{};
    std::array<bool, InterpComponents> interp_defined{};
    Word interp_m0{};
    bool interp_context_defined{};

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

    void SetMemtime(Mask value) {
        memtime = value;
        memtime_defined = true;
    }

    void AdvanceMemtime() {
        if (memtime_defined) {
            ++memtime;
        } else {
            SetMemtime(0);
        }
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
    ScalarAlu,
    VectorAlu,
    ScalarCompare,
    VectorCompare,
    MaskAlu,
    BufferAtomic32,
    PairAlu,
    FloatAlu,
    LdsWideAccess,
    LdsTransfer,
    Swizzle,
    ScalarBufferRead,
    BufferTransfer,
    SpecialMove,
    FloatCompare,
    FloatFma,
    Interpolate,
    VectorTernary,
    ImageLoad2D,
    TessFactorStore,
    GeometryRead,
    GeometryEmit,
    ImageStore2D,
    ImageAtomic2D,
    PatchMemoryTransfer,
    ScalarBitCompare,
    Float64Compare,
    Float64Alu,
    Float64Convert,
    Float64Fma,
    DppAlu,
    SdwaAlu,
    Float64Divide,
    Int64Compare,
    Vector64Shift,
    Vector64Mad,
    RelativeMove,
    FloatClass,
    BufferAtomic64,
    ScalarMemoryRead,
    Float16Alu,
    GdsAccess32,
    GdsAccess64,
    FormattedBufferRead,
    CheckSgprPair,
    PackedFloat16Alu,
    PackedInteger16Alu,
    Float32Divide,
    Half16Alu,
    MixedFloatAlu,
    ScalarPcImmediate,
    ScalarIndirectPc,
    GuestPcEntry,
    LdsSource2,
    VectorQuadSad,
    VectorMaskAlu,
    Gws,
    ScalarMemtime,
    DeviceMemoryBarrier,
    Float64TrigPreop,
    SetHalt,
    SetVskip,
    SetKill,
    Fork,
    Join,
    ForkGlobal,
    ScalarReadFloatMode,
    ScalarWriteFloatMode,
    ScalarReadStatus,
    Sleep,
    SetPriority,
    ScalarReadTrapStatus,
    ClearExceptions,
    ScalarReadModeStatus,
    ScalarWriteModeStatus,
};

constexpr bool MayChangeExceptionStatus(Op op) {
    switch (op) {
    case Op::FloatAlu:
    case Op::FloatCompare:
    case Op::FloatFma:
    case Op::Float64Compare:
    case Op::Float64Alu:
    case Op::Float64Convert:
    case Op::Float64Fma:
    case Op::Float64Divide:
    case Op::DppAlu:
    case Op::SdwaAlu:
    case Op::FloatClass:
    case Op::Float16Alu:
    case Op::PackedFloat16Alu:
    case Op::Float32Divide:
    case Op::Half16Alu:
    case Op::MixedFloatAlu:
    case Op::VectorTernary:
    case Op::Float64TrigPreop:
    case Op::ImageLoad2D:
    case Op::ImageStore2D:
    case Op::ImageAtomic2D:
    case Op::BufferRead32:
    case Op::BufferWrite32:
    case Op::BufferTransfer:
    case Op::FormattedBufferRead:
    case Op::BufferAtomic32:
    case Op::BufferAtomic64:
    case Op::ScalarMemoryRead:
    case Op::ScalarBufferRead:
    case Op::LdsRead32:
    case Op::LdsWrite32:
    case Op::LdsAtomicAdd32:
    case Op::LdsTransfer:
    case Op::LdsWideAccess:
    case Op::LdsSource2:
    case Op::GdsAccess32:
    case Op::GdsAccess64:
    case Op::GeometryRead:
    case Op::GeometryEmit:
    case Op::PatchMemoryTransfer:
        return true;
    default:
        return false;
    }
}

// SETPC has no link destination; SWAPPC writes the next guest byte address.
inline constexpr Word NoPcLink = 128;

// Single half-word instructions retain the other half of the destination.
enum class Half16Function : Word {
    Shl, Shr, Sar, Min3, Max3, Med3,
    Add, Sub, SubReverse, Mul, Min, Max, Ldexp, Mad,
    AddU, AddS, SubS, MadS, Reciprocal, Sqrt,
};
constexpr bool Half16Ternary(Half16Function fn) {
    return (fn >= Half16Function::Min3 && fn <= Half16Function::Med3) ||
           fn == Half16Function::Mad || fn == Half16Function::MadS;
}
constexpr bool Half16Unary(Half16Function fn) {
    return fn == Half16Function::Reciprocal || fn == Half16Function::Sqrt;
}
constexpr bool Half16NonfiniteInputsSupported(Half16Function fn) {
    return (fn >= Half16Function::Add && fn <= Half16Function::Mul) ||
           fn == Half16Function::Ldexp || fn == Half16Function::Mad || Half16Unary(fn);
}
constexpr bool Half16Floating(Half16Function fn) {
    return (fn >= Half16Function::Min3 && fn <= Half16Function::Mad) || Half16Unary(fn);
}
constexpr bool Half16FloatOperand(Half16Function fn, Word index) {
    return Half16Floating(fn) && !(fn == Half16Function::Ldexp && index == 1);
}
constexpr Word Half16FunctionBits(Half16Function fn) {
    const Word value = static_cast<Word>(fn);
    return (value & 7u) | ((value >> 3u) << 24u);
}
constexpr Half16Function DecodeHalf16Function(Word flags) {
    return static_cast<Half16Function>((flags & 7u) | (((flags >> 24u) & 3u) << 3u));
}
constexpr Word Half16DestinationHigh = 1u << 16;
constexpr Word Half16Clamp = 1u << 23;
constexpr Word Half16ControlLimit = 1u << 26;

constexpr bool Half16ControlValid(Word flags, Word third_source, Word second_source = 0) {
    const auto fn = DecodeHalf16Function(flags);
    if (flags >= Half16ControlLimit || fn > Half16Function::Sqrt)
        return false;
    if (!Half16Ternary(fn) && (third_source || (flags & ((3u << 11) | (1u << 15) |
                                                        (1u << 19) | (1u << 22)))))
        return false;
    if (Half16Unary(fn) && (second_source || (flags & ((3u << 9) | (1u << 14) |
                                                       (1u << 18) | (1u << 21)))))
        return false;
    if (!Half16Floating(fn) && (flags & ((15u << 3) | (63u << 17))))
        return false;
    if (fn <= Half16Function::Sar && (flags & Half16Clamp))
        return false;
    if (fn == Half16Function::Ldexp && (flags & ((1u << 18) | (1u << 21))))
        return false;
    return true;
}

// VOP3P integer arithmetic has two independent 16-bit results. Do
// not share overflow, shift or sign state between the halves.
enum class PackedInteger16 : Word {
    MadS, MulU, AddS, SubS, Shl, Shr, Sar, MaxS, MinS,
    MadU, AddU, SubU, MaxU, MinU,
};
constexpr bool PackedIntegerSigned(PackedInteger16 fn) {
    return fn == PackedInteger16::MadS || fn == PackedInteger16::AddS ||
           fn == PackedInteger16::SubS || fn == PackedInteger16::Sar ||
           fn == PackedInteger16::MaxS || fn == PackedInteger16::MinS;
}
constexpr bool PackedIntegerTernary(PackedInteger16 fn) {
    return fn == PackedInteger16::MadS || fn == PackedInteger16::MadU;
}
constexpr bool PackedIntegerShift(PackedInteger16 fn) {
    return fn >= PackedInteger16::Shl && fn <= PackedInteger16::Sar;
}
constexpr std::int32_t SignedHalf(Word value) {
    return static_cast<std::int32_t>(value & 32767u) - static_cast<std::int32_t>(value & 32768u);
}
constexpr Word ArithmeticHalfShift(Word value, Word shift) {
    shift &= 15u;
    value &= 65535u;
    const Word sign = (value & 32768u) ? 65535u : 0u;
    return ((value ^ sign) >> shift) ^ sign;
}
// The arithmetic uses a widened intermediate for clamp; modulo-16 writes
// use the same calculation without saturating. Signed MAD fits int32.
constexpr Word EvalPackedInteger16(PackedInteger16 fn, Word a, Word b, Word c, bool clamp) {
    a &= 65535u; b &= 65535u; c &= 65535u;
    if (PackedIntegerShift(fn)) {
        const Word shift = a & 15u;
        return (fn == PackedInteger16::Shl ? b << shift :
                fn == PackedInteger16::Shr ? b >> shift : ArithmeticHalfShift(b, shift)) & 65535u;
    }
    if (PackedIntegerSigned(fn)) {
        const auto x = SignedHalf(a), y = SignedHalf(b), z = SignedHalf(c);
        std::int32_t result = 0;
        switch (fn) {
        case PackedInteger16::MadS: result = x * y + z; break;
        case PackedInteger16::AddS: result = x + y; break;
        case PackedInteger16::SubS: result = x - y; break;
        case PackedInteger16::MaxS: result = std::max(x,y); break;
        case PackedInteger16::MinS: result = std::min(x,y); break;
        default: break;
        }
        if (clamp) result = std::clamp(result, -32768, 32767);
        return static_cast<Word>(result) & 65535u;
    }
    Word result = 0;
    switch (fn) {
    case PackedInteger16::MadU: result = a * b + c; break;
    case PackedInteger16::MulU: result = a * b; break;
    case PackedInteger16::AddU: result = a + b; break;
    case PackedInteger16::SubU: result = a - b; break;
    case PackedInteger16::MaxU: result = std::max(a,b); break;
    case PackedInteger16::MinU: result = std::min(a,b); break;
    default: break;
    }
    if (clamp) result = std::min(result, 65535u);
    return result & 65535u;
}
constexpr bool PackedIntegerAdmissible(PackedInteger16 fn, Word a, Word b, bool clamp) {
    // The narrow ALU count uses four bits. Saturating shift and unsigned
    // subtraction underflow remain out of admission until observed.
    return !(clamp && PackedIntegerShift(fn)) &&
           !(clamp && fn == PackedInteger16::SubU && (a & 65535u) < (b & 65535u));
}

constexpr bool IsGdsAccess(Op op) {
    return op == Op::GdsAccess32 || op == Op::GdsAccess64;
}

inline constexpr Word BufferTransferStore = 1u << 15;
inline constexpr Word BufferTransferSubword = 1u << 16;
inline constexpr Word BufferTransferSigned = 1u << 17;
// TFE reserves the VGPR immediately after a successful load for the guest
// status result. The admitted profile validates in-range accesses and leaves
// that status register untouched, matching the existing image-TFE contract.
inline constexpr Word BufferTfe = 1u << 29;
// Bits 30 and 31 are outside the encoded address/control fields. They carry
// the MUBUF cache-coherence qualifiers through the virtual ABI.
inline constexpr Word BufferGloballyCoherent = 1u << 30;
inline constexpr Word BufferSystemCoherent = 1u << 31;

constexpr bool HasDynamicBranch(Op op) {
    return op == Op::ScalarIndirectPc || op == Op::Join || op == Op::ForkGlobal;
}

constexpr bool HasBranchTarget(Op op) {
    switch (op) {
    case Op::Branch:
    case Op::BranchExecZero:
    case Op::BranchExecNonzero:
    case Op::BranchScc:
    case Op::BranchSccZero:
    case Op::BranchVccZero:
    case Op::BranchVccNonzero:
    case Op::Fork:
        return true;
    default:
        return false;
    }
}

inline constexpr Word BarrierDrainsGds = 1;

enum class AluFunction : unsigned {
    AddU,
    SubU,
    AddS,
    SubS,
    AddC,
    SubB,
    And,
    Or,
    Xor,
    AndNot,
    OrNot,
    Nand,
    Nor,
    Xnor,
    Shl,
    Shr,
    Sar,
    MinU,
    MaxU,
    MinS,
    MaxS,
    Mul,
    Select,
    Not,
    Pop,
    Ff1,
    Flbit,
    ReverseBits,
    SignedFlbit,
    PopAdd,
    MulHighU,
    MulHighS,
    Mul24U,
    Mul24S,
    BitMask,
    MaskCountLo,
    MaskCountHi,
    ExtractU,
    ExtractS,
    PopZero,
    Ff0,
    PackU16,
    PackS16,
    SignExtend8,
    SignExtend16,
    AbsS,
    AbsDiffS,
    BitClear,
    BitSet,
    WholeQuadMask,
    ConditionalMove,
    MulHigh24U,
    MulHigh24S,
    QuadMask,
};
static_assert(static_cast<Word>(AluFunction::ExtractU) == 37);
static_assert(static_cast<Word>(AluFunction::ExtractS) == 38);
static_assert(static_cast<Word>(AluFunction::PopZero) == 39);
static_assert(static_cast<Word>(AluFunction::Ff0) == 40);
static_assert(static_cast<Word>(AluFunction::PackU16) == 41);
static_assert(static_cast<Word>(AluFunction::PackS16) == 42);
static_assert(static_cast<Word>(AluFunction::SignExtend8) == 43);
static_assert(static_cast<Word>(AluFunction::SignExtend16) == 44);
static_assert(static_cast<Word>(AluFunction::BitSet) == 48);
static_assert(static_cast<Word>(AluFunction::WholeQuadMask) == 49);
enum class PairFunction : unsigned {
    Shl,
    Shr,
    Sar,
    Pop,
    Ff1,
    Flbit,
    PopZero,
    Ff0,
    ReverseBits,
    ExtractU,
    ExtractS,
    BitMask,
    BitClear,
    BitSet,
    SignedFlbit,
    QuadMask,
};
static_assert(static_cast<Word>(PairFunction::PopZero) == 6);
static_assert(static_cast<Word>(PairFunction::Ff0) == 7);
static_assert(static_cast<Word>(PairFunction::ReverseBits) == 8);
static_assert(static_cast<Word>(PairFunction::ExtractU) == 9);
static_assert(static_cast<Word>(PairFunction::ExtractS) == 10);
static_assert(static_cast<Word>(PairFunction::BitMask) == 11);
enum class OperandKind : unsigned { Immediate, Scalar, Vector, MaskWord };
enum class TernaryFunction : unsigned {
    Mad24U,
    Mad24S,
    BitInsert,
    AlignBit,
    AlignByte,
    MinU,
    MaxU,
    MedU,
    MinS,
    MaxS,
    MedS,
    CubeFace,
    CubeS,
    CubeT,
    CubeMajor,
    ExtractU,
    ExtractS,
    SadU,
    ShiftLeftAdd,
    AddShiftLeft,
    Add3,
    ShiftLeftOr,
    AndOr,
    Or3,
    Sad8,
    Sad16,
    PackByte,
    SadHigh8,
    MaskedSad8,
    Lerp8,
};
static_assert(static_cast<Word>(TernaryFunction::ExtractU) == 15);
static_assert(static_cast<Word>(TernaryFunction::ExtractS) == 16);
static_assert(static_cast<Word>(TernaryFunction::SadU) == 17);
static_assert(static_cast<Word>(TernaryFunction::CubeFace) == 11);
static_assert(static_cast<Word>(TernaryFunction::CubeMajor) == 14);
constexpr bool IsCubeFunction(TernaryFunction fn) {
    return fn >= TernaryFunction::CubeFace && fn <= TernaryFunction::CubeMajor;
}
constexpr Cube::Function ToCubeFunction(TernaryFunction fn) {
    return static_cast<Cube::Function>(static_cast<Word>(fn) -
                                       static_cast<Word>(TernaryFunction::CubeFace));
}
constexpr Mask TernaryControl(TernaryFunction fn, OperandKind a, OperandKind b, OperandKind c,
                              Word value) {
    const Word control = static_cast<Word>(a) | (static_cast<Word>(b) << 2) |
                         (static_cast<Word>(c) << 4) | (static_cast<Word>(fn) << 6);
    return Mask{value} | (Mask{control} << 32);
}
constexpr Word ByteSad(Word a, Word b, bool masked) {
    Word sum = 0;
    for (Word shift = 0; shift < 32; shift += 8) {
        const Word x = (a >> shift) & 255u, y = (b >> shift) & 255u;
        if (!masked || y)
            sum += x >= y ? x - y : y - x;
    }
    return sum;
}

constexpr Word ByteLerp(Word a, Word b, Word rounding) {
    Word result = 0;
    for (Word shift = 0; shift < 32; shift += 8) {
        const Word x = (a >> shift) & 255u, y = (b >> shift) & 255u;
        result |= ((x + y + ((rounding >> shift) & 1u)) >> 1u) << shift;
    }
    return result;
}

enum class QuadSadFunction : Word { Packed, MaskedPacked, MaskedWide };

constexpr Word QuadSadWords(QuadSadFunction fn) {
    return fn == QuadSadFunction::MaskedWide ? 4u : 2u;
}

// An eight-byte reference contains four overlapping four-byte windows.
// Every window accumulates independently into its 16- or 32-bit field.
// No carry may escape one packed half into the adjacent half.
constexpr std::array<Word, 4> EvalQuadSad(QuadSadFunction fn, Mask reference, Word query,
                                          const std::array<Word, 4>& accumulator) {
    std::array<Word, 4> result{};
    const bool wide = fn == QuadSadFunction::MaskedWide;
    for (Word window = 0; window < 4; ++window) {
        const Word difference = ByteSad(static_cast<Word>(reference >> (8u * window)), query,
                                        fn != QuadSadFunction::Packed);
        if (wide) {
            result[window] = accumulator[window] + difference;
        } else {
            const Word shift = (window & 1u) * 16u;
            const Word sum = ((accumulator[window / 2] >> shift) & 65535u) + difference;
            result[window / 2] |= (sum & 65535u) << shift;
        }
    }
    return result;
}

inline Word EvalTernary(TernaryFunction fn, Word a, Word b, Word c) {
    if (IsCubeFunction(fn))
        return Cube::Evaluate(ToCubeFunction(fn), a, b, c);
    const auto less = [fn](Word x, Word y) {
        return fn >= TernaryFunction::MinS
                   ? std::bit_cast<std::int32_t>(x) < std::bit_cast<std::int32_t>(y)
                   : x < y;
    };
    switch (fn) {
    case TernaryFunction::Mad24U:
        return (a & 0xffffffu) * (b & 0xffffffu) + c;
    case TernaryFunction::Mad24S:
        return (((a & 0xffffffu) ^ 0x800000u) - 0x800000u) *
                   (((b & 0xffffffu) ^ 0x800000u) - 0x800000u) +
               c;
    case TernaryFunction::ExtractU:
    case TernaryFunction::ExtractS:
        return Bitfield::VectorExtract(a, b, c, fn == TernaryFunction::ExtractS);
    case TernaryFunction::SadU:
        return Bitfield::Sad(a, b, c);
    case TernaryFunction::PackByte:
        return Float32::PackByte(a, b, c);
    case TernaryFunction::SadHigh8:
        return c + (ByteSad(a, b, false) << 16u);
    case TernaryFunction::MaskedSad8:
        return c + ByteSad(a, b, true);
    case TernaryFunction::Lerp8:
        return ByteLerp(a, b, c);
    case TernaryFunction::Sad8:
    case TernaryFunction::Sad16: {
        const unsigned width = fn == TernaryFunction::Sad8 ? 8 : 16;
        const Word mask = (1u << width) - 1;
        Word sum = c;
        for (unsigned shift = 0; shift < 32; shift += width)
            sum = Bitfield::Sad((a >> shift) & mask,(b >> shift) & mask,sum);
        return sum;
    }
    case TernaryFunction::ShiftLeftAdd: return (a << (b & 31u)) + c;
    case TernaryFunction::AddShiftLeft: return (a + b) << (c & 31u);
    case TernaryFunction::Add3: return a + b + c;
    case TernaryFunction::ShiftLeftOr: return (a << (b & 31u)) | c;
    case TernaryFunction::AndOr: return (a & b) | c;
    case TernaryFunction::Or3: return a | b | c;
    case TernaryFunction::BitInsert:
        return (a & b) | (~a & c);
    case TernaryFunction::AlignBit:
    case TernaryFunction::AlignByte: {
        const Word shift = fn == TernaryFunction::AlignBit ? c & 31u : (c & 3u) * 8u;
        return shift == 0 ? b : (b >> shift) | (a << (32 - shift));
    }
    default:
        if (less(b, a)) {
            const Word tmp = a;
            a = b;
            b = tmp;
        }
        if (less(c, b)) {
            const Word tmp = b;
            b = c;
            c = tmp;
        }
        if (less(b, a)) {
            const Word tmp = a;
            a = b;
            b = tmp;
        }
        if (fn == TernaryFunction::MinU || fn == TernaryFunction::MinS)
            return a;
        if (fn == TernaryFunction::MaxU || fn == TernaryFunction::MaxS)
            return c;
        return b;
    }
}
enum class MaskFunction : unsigned {
    Move,
    And,
    Or,
    Xor,
    AndNot,
    OrNot,
    Nand,
    Nor,
    Xnor,
    Not,
    Wqm,
    Select,
    SaveAnd,
    SaveOr,
    SaveXor,
    SaveAndNot,
    SaveOrNot,
    SaveNand,
    SaveNor,
    SaveXnor,
    ConditionalMove,
};
constexpr Word AluControl(AluFunction f, OperandKind a, OperandKind b) {
    return static_cast<Word>(f) | (static_cast<Word>(a) << 8) | (static_cast<Word>(b) << 10);
}

// VOP3B can name an explicit wave-wide scalar mask, independent of VCC.
constexpr bool VectorMaskFunction(AluFunction f) {
    return f == AluFunction::AddU || f == AluFunction::SubU ||
           f == AluFunction::AddC || f == AluFunction::SubB || f == AluFunction::Select;
}
constexpr bool VectorMaskReads(AluFunction f) {
    return f == AluFunction::AddC || f == AluFunction::SubB || f == AluFunction::Select;
}
constexpr bool VectorMaskWrites(AluFunction f) { return f != AluFunction::Select; }

// Token zero is VCC; odd tokens name an aligned ordinary SGPR pair.
// EXEC, M0 and special registers are intentionally not accepted.
constexpr bool VectorMaskTokenValid(Word token) {
    return token == 0 || ((token & 1u) && token < OrdinaryScalarRegisters);
}
constexpr Mask VectorMaskAluControl(AluFunction f, OperandKind a, OperandKind b,
                                    Word input, Word output) {
    return Mask{AluControl(f, a, b)} | (Mask{input} << 32) | (Mask{output} << 40);
}

constexpr Word PairBitMaskControl(OperandKind width, OperandKind offset) {
    return static_cast<Word>(PairFunction::BitMask) | (static_cast<Word>(offset) << 8) |
           (static_cast<Word>(width) << 10);
}
constexpr Word BitCompareControl(bool expected, bool wide, OperandKind source, OperandKind index) {
    return Word{expected} | (Word{wide} << 1) | (static_cast<Word>(source) << 8) |
           (static_cast<Word>(index) << 10);
}
constexpr Word CompareControl(unsigned predicate, bool signed_compare, bool update_exec,
                              OperandKind a, OperandKind b) {
    return predicate | (Word{signed_compare} << 3) | (Word{update_exec} << 4) |
           (static_cast<Word>(a) << 8) | (static_cast<Word>(b) << 10);
}
inline Word ReverseBits32(Word value) {
    Word result = 0;
    for (unsigned bit = 0; bit < 32; ++bit) {
        result = (result << 1) | (value & 1u);
        value >>= 1;
    }
    return result;
}

// Compress each four-bit quad to one scalar bit, unlike S_WQM which
// expands every nonempty quad to four bits in the original lane positions.
constexpr Word CompressQuadMask(Word mask) {
    Word result = 0;
    for (Word quad = 0; quad < 8; ++quad)
        result |= Word(((mask >> (quad * 4)) & 15u) != 0) << quad;
    return result;
}

constexpr Word ExpandQuadMask(Word mask) {
    return ((mask | (mask >> 1) | (mask >> 2) | (mask >> 3)) & 0x11111111u) * 15u;
}

struct AluResult {
    Word value{};
    bool condition{};
    bool writes_condition = true;
};

inline AluResult EvalAlu(AluFunction f, Word a, Word b, bool condition, bool vector,
                         unsigned lane = 0) {
    const auto sa = std::bit_cast<std::int32_t>(a), sb = std::bit_cast<std::int32_t>(b);
    Word result{};
    switch (f) {
    case AluFunction::AddU:
        result = a + b;
        return {result, result < a};
    case AluFunction::SubU:
        return {a - b, a < b};
    case AluFunction::AddS:
        result = a + b;
        return {result, ((~(a ^ b) & (a ^ result)) >> 31) != 0};
    case AluFunction::SubS:
        result = a - b;
        return {result, (((a ^ b) & (a ^ result)) >> 31) != 0};
    case AluFunction::AddC: {
        const Word first = a + b;
        result = first + Word{condition};
        return {result, first < a || result < first};
    }
    case AluFunction::SubB:
        result = a - b;
        return {result - Word{condition}, a < b || result < Word{condition}};
    case AluFunction::And:
        result = a & b;
        break;
    case AluFunction::Or:
        result = a | b;
        break;
    case AluFunction::Xor:
        result = a ^ b;
        break;
    case AluFunction::AndNot:
        result = a & ~b;
        break;
    case AluFunction::OrNot:
        result = a | ~b;
        break;
    case AluFunction::Nand:
        result = ~(a & b);
        break;
    case AluFunction::Nor:
        result = ~(a | b);
        break;
    case AluFunction::Xnor:
        result = ~(a ^ b);
        break;
    case AluFunction::Shl:
        result = a << (b & 31u);
        break;
    case AluFunction::Shr:
        result = a >> (b & 31u);
        break;
    case AluFunction::Sar:
        result = std::bit_cast<Word>(sa >> (b & 31u));
        break;
    case AluFunction::MinU:
        return {a < b ? a : b, a <= b, !vector};
    case AluFunction::MaxU:
        return {a > b ? a : b, a >= b, !vector};
    case AluFunction::MinS:
        return {sa < sb ? a : b, sa <= sb, !vector};
    case AluFunction::MaxS:
        return {sa > sb ? a : b, sa >= sb, !vector};
    case AluFunction::Mul:
        return {a * b, false, false};
    case AluFunction::SignExtend8:
        return {Bitfield::VectorExtract(a, 0, 8, true), false, false};
    case AluFunction::SignExtend16:
        return {Bitfield::VectorExtract(a, 0, 16, true), false, false};
    case AluFunction::AbsS:
    case AluFunction::AbsDiffS: {
        const Word input = f == AluFunction::AbsS ? a : a - b;
        result = input & 0x80000000u ? 0u - input : input;
        return {result, result != 0};
    }
    case AluFunction::BitClear:
        return {a & ~(1u << (b & 31u)), false, false};
    case AluFunction::BitSet:
        return {a | (1u << (b & 31u)), false, false};
    case AluFunction::QuadMask:
        result = CompressQuadMask(a);
        break;
    case AluFunction::WholeQuadMask:
        result = ExpandQuadMask(a);
        break;
    case AluFunction::PackU16:
        return {std::min(a, 0xffffu) | (std::min(b, 0xffffu) << 16), false, false};
    case AluFunction::PackS16: {
        const Word low = static_cast<Word>(std::clamp<std::int32_t>(sa, -32768, 32767));
        const Word high = static_cast<Word>(std::clamp<std::int32_t>(sb, -32768, 32767));
        return {(low & 0xffffu) | (high << 16), false, false};
    }
    case AluFunction::Select:
        return {vector ? (condition ? b : a) : (condition ? a : b), false, false};
    case AluFunction::Not:
        result = ~a;
        break;
    case AluFunction::PopZero:
        a = ~a;
        [[fallthrough]];
    case AluFunction::Pop:
        result = static_cast<Word>(std::popcount(a));
        break;
    case AluFunction::Ff0:
        a = ~a;
        [[fallthrough]];
    case AluFunction::Ff1:
        return {a ? static_cast<Word>(std::countr_zero(a)) : ~Word{0}, false, false};
    case AluFunction::Flbit:
        return {a ? static_cast<Word>(std::countl_zero(a)) : ~Word{0}, false, false};
    case AluFunction::ReverseBits:
        return {ReverseBits32(a), false, false};
    case AluFunction::SignedFlbit: {
        const Word bits = (a & 0x80000000u) ? ~a : a;
        return {bits ? static_cast<Word>(std::countl_zero(bits)) : ~Word{0}, false, false};
    }
    case AluFunction::PopAdd:
        return {static_cast<Word>(std::popcount(a)) + b, false, false};
    case AluFunction::MulHighU:
        return {static_cast<Word>((Mask{a} * b) >> 32), false, false};
    case AluFunction::MulHighS:
        return {static_cast<Word>(static_cast<Mask>(std::int64_t{sa} * sb) >> 32), false, false};
    case AluFunction::MulHigh24U:
        return {Word((Mask{a & 0xffffffu} * (b & 0xffffffu)) >> 32), false, false};
    case AluFunction::MulHigh24S: {
        const auto x = std::bit_cast<std::int32_t>(((a & 0xffffffu) ^ 0x800000u) - 0x800000u);
        const auto y = std::bit_cast<std::int32_t>(((b & 0xffffffu) ^ 0x800000u) - 0x800000u);
        return {Word(static_cast<Mask>(std::int64_t{x} * y) >> 32), false, false};
    }
    case AluFunction::Mul24U:
        return {(a & 0xffffffu) * (b & 0xffffffu), false, false};
    case AluFunction::Mul24S: {
        const Word x = ((a & 0xffffffu) ^ 0x800000u) - 0x800000u;
        const Word y = ((b & 0xffffffu) ^ 0x800000u) - 0x800000u;
        return {x * y, false, false};
    }
    case AluFunction::BitMask:
        return {Bitfield::MakeMask<Word>(a, b), false, false};
    case AluFunction::ExtractU:
    case AluFunction::ExtractS:
        result = Bitfield::ScalarExtract(a, b, f == AluFunction::ExtractS);
        break;
    case AluFunction::MaskCountLo:
    case AluFunction::MaskCountHi: {
        const unsigned count =
            f == AluFunction::MaskCountLo ? (lane < 32 ? lane : 32) : (lane < 32 ? 0 : lane - 32);
        const Word mask = count == 32 ? ~Word{0} : (Word{1} << count) - 1;
        return {static_cast<Word>(std::popcount(a & mask)) + b, false, false};
    }
    }
    return {result, result != 0, !vector};
}

inline bool SpecialDefined(const WaveState& s, Word operand) {
    if (operand < 2)
        return (s.vcc_defined & (1u << operand)) != 0;
    switch (operand) {
    case 2:
    case 3:
    case 7:
        return true;
    case 4:
        return s.m0_defined;
    case 5:
        return s.scc_defined;
    case 6:
        return s.vcc_defined == 3;
    default:
        return false;
    }
}
constexpr bool VccDefinedForLanes(const WaveState& s, Mask lanes) {
    return (!(lanes & 0xffffffffu) || (s.vcc_defined & 1u)) &&
           (!(lanes >> 32) || (s.vcc_defined & 2u));
}
inline Word ReadSpecial(const WaveState& s, Word operand) {
    if (operand < 4)
        return static_cast<Word>((operand < 2 ? s.vcc : s.exec) >> ((operand & 1) * 32));
    switch (operand) {
    case 4:
        return s.m0;
    case 5:
        return s.scc;
    case 6:
        return s.vcc == 0;
    case 7:
        return s.exec == 0;
    default:
        return 0;
    }
}

inline void WriteScalarWord(WaveState& wave, Word dst, Word value) {
    if (dst < ScalarRegisters) {
        wave.SetScalar(dst, value);
    } else if (dst == 132) {
        wave.m0 = value;
        wave.m0_defined = true;
    } else {
        const Word part = dst - ScalarRegisters;
        const unsigned shift = (part & 1u) * 32u;
        const Mask keep = ~(Mask{0xffffffffu} << shift);
        if (part < 2) {
            wave.vcc = (wave.vcc & keep) | (Mask{value} << shift);
            wave.vcc_defined |= 1u << part;
        } else {
            wave.exec = ((wave.exec & keep) | (Mask{value} << shift)) & wave.valid;
        }
    }
}

inline bool OperandValid(OperandKind k, Word operand) {
    return k == OperandKind::Immediate || (k == OperandKind::Scalar && operand < ScalarRegisters) ||
           (k == OperandKind::Vector && operand < VectorRegisters) ||
           (k == OperandKind::MaskWord && operand < 8);
}
inline bool OperandDefined(const WaveState& s, OperandKind k, Word operand, Mask lanes) {
    switch (k) {
    case OperandKind::Immediate:
        return true;
    case OperandKind::Scalar:
        return s.scalar_defined[operand];
    case OperandKind::Vector:
        return (s.vector_defined[operand] & lanes) == lanes;
    case OperandKind::MaskWord:
        return SpecialDefined(s, operand);
    }
    return false;
}
inline Word ReadOperand(const WaveState& s, OperandKind k, Word operand, Word lane) {
    switch (k) {
    case OperandKind::Immediate:
        return operand;
    case OperandKind::Scalar:
        return s.sgpr[operand];
    case OperandKind::Vector:
        return s.vgpr[operand][lane];
    case OperandKind::MaskWord:
        return ReadSpecial(s, operand);
    }
    return 0;
}

inline bool EvalCompare(unsigned predicate, bool signed_compare, Word a, Word b) {
    const bool less =
        signed_compare ? std::bit_cast<std::int32_t>(a) < std::bit_cast<std::int32_t>(b) : a < b;
    switch (predicate) {
    case 0:
        return false;
    case 1:
        return less;
    case 2:
        return a == b;
    case 3:
        return less || a == b;
    case 4:
        return !less && a != b;
    case 5:
        return a != b;
    case 6:
        return !less;
    case 7:
        return true;
    }
    return false;
}

// Binary64 ordering without host double/int64 shader capabilities.
// Quiet predicates only; signaling exception state is not modeled.
constexpr Word Float64Relation(Mask a, Mask b, Word mode) {
    constexpr Mask sign = Mask{1} << 63, inf = Mask{0x7ff} << 52;
    if (!(mode & 4u)) {
        if (!(a & inf)) a &= sign;
        if (!(b & inf)) b &= sign;
    }
    if ((a & ~sign) > inf || (b & ~sign) > inf)
        return 8;
    if (a == b || !((a | b) & ~sign))
        return 2;
    const Mask ka = a & sign ? ~a : a ^ sign;
    const Mask kb = b & sign ? ~b : b ^ sign;
    return ka < kb ? 1u : 4u;
}

// Modifier operations intentionally exclude instructions that write VCC/SCC.
enum class ModifierFunction : Word {
    Move, Not, And, Or, Xor, Shl, Shr, Sar, MinU, MaxU, MinS, MaxS, Mul,
    AddF32, SubF32, SubRevF32, MulF32, ReverseBits, ShlRev, ShrRev, SarRev,
    FindLow, FindHighU, FindHighS, CountBits, MaskBits, Mul24S, Mul24U,
    MultiplyAccumulate,
    LaneMaskCountLow, LaneMaskCountHigh,
    SignedToF32, UnsignedToF32,
    HalfToF32, F32ToHalf,
    MulHigh24U, MulHigh24S, ConditionalSelect,
    HalfAdd, HalfSub, HalfSubRev, HalfMul, HalfMin, HalfMax,
    AddCarryOut, SubBorrowOut, SubRevBorrowOut, AddCarryIn,
    SubBorrowIn, SubRevBorrowIn,
    TruncF32, CeilF32, FloorF32, FractF32, LdexpF32,
    RoundEvenF32, MinF32, MaxF32,
    LegacyMulF32, LegacyMinF32, LegacyMaxF32,
    FrexpExponentF32, FrexpMantissaF32,
    RcpF32, RcpClampF32, RcpLegacyF32, RsqF32, RsqClampF32, RsqLegacyF32,
    SqrtF32, ExpF32, LogF32, LogClampF32, SinF32, CosF32,
    FloorToI32F32, RoundPlusHalfToI32F32,
    F32ToI32, F32ToU32,
    Byte0ToF32, Byte1ToF32, Byte2ToF32, Byte3ToF32,
    OffsetI4ToF32,
    HalfReciprocal, HalfSqrt,
    HalfLdexp,
};
static_assert(static_cast<Word>(ModifierFunction::MultiplyAccumulate) < 32);
static_assert(static_cast<Word>(ModifierFunction::HalfLdexp) < 128);
constexpr bool ModifierIntToFloat(ModifierFunction f) {
    return f == ModifierFunction::SignedToF32 || f == ModifierFunction::UnsignedToF32;
}
constexpr bool ModifierHalfConversion(ModifierFunction f) {
    return f == ModifierFunction::HalfToF32 || f == ModifierFunction::F32ToHalf;
}
constexpr bool ModifierHalfArithmetic(ModifierFunction f) {
    return f >= ModifierFunction::HalfAdd && f <= ModifierFunction::HalfMax;
}
constexpr bool ModifierHalfUnary(ModifierFunction f) {
    return f == ModifierFunction::HalfReciprocal || f == ModifierFunction::HalfSqrt;
}
constexpr bool ModifierHalfLdexp(ModifierFunction f) {
    return f == ModifierFunction::HalfLdexp;
}
constexpr bool ModifierWritesVcc(ModifierFunction f) {
    return f >= ModifierFunction::AddCarryOut && f <= ModifierFunction::SubRevBorrowIn;
}
constexpr bool ModifierReadsVcc(ModifierFunction f) {
    return f >= ModifierFunction::AddCarryIn && f <= ModifierFunction::SubRevBorrowIn;
}
constexpr Float16::Function ModifierHalfFunction(ModifierFunction f) {
    using F = ModifierFunction;
    switch (f) {
    case F::HalfAdd: return Float16::Function::Add;
    case F::HalfSub: return Float16::Function::Sub;
    case F::HalfSubRev: return Float16::Function::SubReverse;
    case F::HalfMul: return Float16::Function::Mul;
    case F::HalfMin: return Float16::Function::Min;
    case F::HalfMax: return Float16::Function::Max;
    default: return Float16::Function::Add;
    }
}
constexpr bool ValidSdwaFloatSelection(ModifierFunction f, Word src, Word dst) {
    if (f == ModifierFunction::HalfToF32)
        return (src == 4 || src == 5) && dst == 6;
    if (f == ModifierFunction::F32ToHalf)
        return src == 6 && (dst == 4 || dst == 5);
    return src == 6 && (f != ModifierFunction::MultiplyAccumulate || dst == 6);
}
constexpr bool ModifierUnary(ModifierFunction f) {
    return f == ModifierFunction::Move || f == ModifierFunction::Not ||
           f == ModifierFunction::ReverseBits ||
           ((f >= ModifierFunction::TruncF32 && f <= ModifierFunction::FractF32) ||
            f == ModifierFunction::RoundEvenF32 ||
            f == ModifierFunction::FrexpExponentF32 ||
            f == ModifierFunction::FrexpMantissaF32 ||
            (f >= ModifierFunction::RcpF32 && f <= ModifierFunction::OffsetI4ToF32)) ||
           (f >= ModifierFunction::FindLow && f <= ModifierFunction::FindHighS) ||
           ModifierIntToFloat(f) || ModifierHalfConversion(f) || ModifierHalfUnary(f);
}
constexpr bool ModifierFloat(ModifierFunction f) {
    return (f >= ModifierFunction::AddF32 && f <= ModifierFunction::MulF32) ||
           ModifierIntToFloat(f) || ModifierHalfConversion(f) ||
           (f >= ModifierFunction::TruncF32 && f <= ModifierFunction::OffsetI4ToF32);
}
constexpr bool ValidModifier(ModifierFunction f) {
    return f <= ModifierFunction::HalfLdexp;
}
constexpr Float32::Function ModifierFloatFunction(ModifierFunction f) {
    using F = ModifierFunction;
    using Fn = Float32::Function;
    switch (f) {
    case F::AddF32: return Fn::Add;
    case F::SubF32:
    case F::SubRevF32: return Fn::Sub;
    case F::MulF32: return Fn::Mul;
    case F::SignedToF32: return Fn::I32ToF32;
    case F::UnsignedToF32: return Fn::U32ToF32;
    case F::HalfToF32: return Fn::F16ToF32;
    case F::F32ToHalf: return Fn::F32ToF16;
    case F::TruncF32: return Fn::Trunc;
    case F::CeilF32: return Fn::Ceil;
    case F::FloorF32: return Fn::Floor;
    case F::FractF32: return Fn::Fract;
    case F::LdexpF32: return Fn::Ldexp;
    case F::RoundEvenF32: return Fn::RoundEven;
    case F::MinF32: return Fn::Min;
    case F::MaxF32: return Fn::Max;
    case F::LegacyMulF32: return Fn::LegacyMul;
    case F::LegacyMinF32: return Fn::LegacyMin;
    case F::LegacyMaxF32: return Fn::LegacyMax;
    case F::FrexpExponentF32: return Fn::FrexpExponent;
    case F::FrexpMantissaF32: return Fn::FrexpMantissa;
    case F::RcpF32: return Fn::Reciprocal;
    case F::RcpClampF32: return Fn::ReciprocalClamp;
    case F::RcpLegacyF32: return Fn::ReciprocalLegacy;
    case F::RsqF32: return Fn::ReciprocalSqrt;
    case F::RsqClampF32: return Fn::ReciprocalSqrtClamp;
    case F::RsqLegacyF32: return Fn::ReciprocalSqrtLegacy;
    case F::SqrtF32: return Fn::Sqrt;
    case F::ExpF32: return Fn::Exp2;
    case F::LogF32: return Fn::Log2;
    case F::LogClampF32: return Fn::Log2Clamp;
    case F::SinF32: return Fn::SinTurns;
    case F::CosF32: return Fn::CosTurns;
    case F::FloorToI32F32: return Fn::FloorToI32;
    case F::RoundPlusHalfToI32F32: return Fn::RoundPlusHalfToI32;
    case F::F32ToI32: return Fn::F32ToI32;
    case F::F32ToU32: return Fn::F32ToU32;
    case F::Byte0ToF32: return Fn::Byte0ToF32;
    case F::Byte1ToF32: return Fn::Byte1ToF32;
    case F::Byte2ToF32: return Fn::Byte2ToF32;
    case F::Byte3ToF32: return Fn::Byte3ToF32;
    case F::OffsetI4ToF32: return Fn::OffsetI4ToF32;
    default: return Fn::Add;
    }
}
inline bool ModifierOutputValid(ModifierFunction f, Word output) {
    if (ModifierHalfArithmetic(f) || ModifierHalfUnary(f) || ModifierHalfLdexp(f))
        return output == 0 || output == 4;
    if (!ModifierFloat(f) && f != ModifierFunction::MultiplyAccumulate)
        return output == 0;
    const auto function = f == ModifierFunction::MultiplyAccumulate
                              ? Float32::Function::Mul
                              : ModifierFloatFunction(f);
    return Float32::ValidModifiers(function, output);
}
inline bool ModifierOperandsValid(ModifierFunction f, Word x, Word y, Word mode) {
    if (!ModifierFloat(f))
        return true;
    if ((f == ModifierFunction::LegacyMinF32 || f == ModifierFunction::LegacyMaxF32) &&
        (!Float32::Finite(x) || !Float32::Finite(y)))
        return false;
    return Float32::ValidOperands(ModifierFloatFunction(f), x, y, mode);
}
inline bool ModifierInputValid(ModifierFunction f, Word m0, Word m1) {
    if (ModifierHalfArithmetic(f))
        return true;
    if (ModifierHalfUnary(f) || ModifierHalfLdexp(f))
        return m1 == 0;
    if (!ModifierFloat(f) && f != ModifierFunction::MultiplyAccumulate)
        return m0 == 0 && m1 == 0;
    const auto function = f == ModifierFunction::MultiplyAccumulate
                              ? Float32::Function::Mul
                              : ModifierFloatFunction(f);
    return Float32::ValidModifiers(function, m0 | (m1 << 2));
}

constexpr Word UnpackPrecisionMode(Word mode, bool wide) {
    mode >>= wide ? 2u : 0u;
    return (mode & 3u) | ((mode >> 2u) & 12u);
}

inline Mask ApplyInstructionFloatMode(Op op, Mask imm, Word override_bits) {
    const auto patch = [&](Mask value, Word shift, bool wide) -> Mask {
        const Word mask = UnpackPrecisionMode(override_bits >> 8u, wide);
        const Word bits = UnpackPrecisionMode(override_bits, wide);
        return (value & ~(Mask{mask} << shift)) | (Mask{bits & mask} << shift);
    };
    switch (op) {
    case Op::FloatAlu:
        return patch(imm, 12u, false);
    case Op::FloatCompare:
        return patch(imm, 12u, (imm & Float16CompareFlag) != 0);
    case Op::FloatFma:
    case Op::Float32Divide:
        return patch(imm, 38u, false);
    case Op::Interpolate:
        return patch(imm, 9u, false);
    case Op::Float16Alu:
        return patch(imm, 4u, true);
    case Op::PackedFloat16Alu:
        return patch(imm, 3u, true);
    case Op::Half16Alu:
        return Half16Floating(DecodeHalf16Function(static_cast<Word>(imm)))
                   ? patch(imm, 3u, true)
                   : imm;
    case Op::MixedFloatAlu:
        return patch(patch(imm, 2u, false), 6u, true);
    case Op::Float64Compare:
        return patch(imm, 7u, true);
    case Op::Float64Alu:
        return patch(imm, 5u, true);
    case Op::Float64Convert:
        return patch(patch(imm, 5u, false), 9u, true);
    case Op::Float64Fma:
    case Op::Float64Divide:
        return patch(imm, 35u, true);
    case Op::SdwaAlu: {
        const auto fn = static_cast<ModifierFunction>((imm & 31u) | ((imm >> 25u) & 96u));
        return (ModifierFloat(fn) || ModifierHalfArithmetic(fn) || ModifierHalfUnary(fn) || ModifierHalfLdexp(fn) ||
                fn == ModifierFunction::MultiplyAccumulate)
                   ? patch(imm, 22u, ModifierHalfArithmetic(fn) || ModifierHalfUnary(fn) ||
                                    ModifierHalfLdexp(fn))
                   : imm;
    }
    case Op::DppAlu: {
        const auto fn = static_cast<ModifierFunction>(((imm >> 18u) & 31u) |
                                                       (((imm >> 32u) & 3u) << 5u));
        return (ModifierFloat(fn) || ModifierHalfArithmetic(fn) || ModifierHalfUnary(fn) ||
                ModifierHalfLdexp(fn) ||
                fn == ModifierFunction::MultiplyAccumulate)
                   ? patch(imm, 23u, ModifierHalfArithmetic(fn) || ModifierHalfUnary(fn) ||
                                    ModifierHalfLdexp(fn))
                   : imm;
    }
    default:
        return imm;
    }
}

constexpr bool ValidDppControl(Word ctrl) {
    return ctrl<256||(ctrl>=0x101&&ctrl<=0x10f)||(ctrl>=0x111&&ctrl<=0x11f)||
           (ctrl>=0x121&&ctrl<=0x12f)||ctrl==0x130||ctrl==0x134||ctrl==0x138||
           ctrl==0x13c||(ctrl>=0x140&&ctrl<=0x143);
}
// Returns Width for an out-of-bounds source. Row/bank masks are write masks.
constexpr Word DppSource(Word ctrl,Word lane) {
    const Word row=lane&~15u,local=lane&15u,shift=ctrl&15u;
    if(ctrl<256)return (lane&~3u)|((ctrl>>(2*(lane&3u)))&3u);
    if(ctrl>=0x101&&ctrl<=0x10f)return local+shift<16?lane+shift:Width;
    if(ctrl>=0x111&&ctrl<=0x11f)return local>=shift?lane-shift:Width;
    if(ctrl>=0x121&&ctrl<=0x12f)return row|((local+16-shift)&15u);
    switch(ctrl){
    case 0x130:return lane+1;
    case 0x134:return (lane+1)&63u;
    case 0x138:return lane?lane-1:Width;
    case 0x13c:return (lane+63)&63u;
    case 0x140:return lane^15u;
    case 0x141:return lane^7u;
    case 0x142:return row?row-1:Width;
    case 0x143:return lane>=32?31:Width;
    default:return Width;
    }
}
constexpr Word DppCompare16Input(Word value, bool high, bool sign_extend) {
    const Word half = (value >> (high ? 16u : 0u)) & 0xffffu;
    return sign_extend ? (half ^ 0x8000u) - 0x8000u : half;
}
inline Word EvalModifier(ModifierFunction f, Word x, Word y, Word mode, Word lane = 0,
                         bool condition = false) {
    using F=ModifierFunction;
    switch(f){
    case F::Move:return x;
    case F::Not:return ~x;
    case F::And:return x&y;
    case F::Or:return x|y;
    case F::Xor:return x^y;
    case F::Shl:return x<<(y&31u);
    case F::Shr:return x>>(y&31u);
    case F::Sar:return EvalAlu(AluFunction::Sar,x,y,false,true).value;
    case F::MinU:return std::min(x,y);
    case F::MaxU:return std::max(x,y);
    case F::MinS:return EvalAlu(AluFunction::MinS,x,y,false,true).value;
    case F::MaxS:return EvalAlu(AluFunction::MaxS,x,y,false,true).value;
    case F::Mul:return x*y;
    case F::AddF32:return Float32::Evaluate(Float32::Function::Add,x,y,mode);
    case F::SubF32:return Float32::Evaluate(Float32::Function::Sub,x,y,mode);
    case F::SubRevF32:return Float32::Evaluate(Float32::Function::Sub,y,x,mode);
    case F::MulF32:return Float32::Evaluate(Float32::Function::Mul,x,y,mode);
    case F::SignedToF32:
        return Float32::Evaluate(Float32::Function::I32ToF32, x, 0, mode);
    case F::UnsignedToF32:
        return Float32::Evaluate(Float32::Function::U32ToF32, x, 0, mode);
    case F::HalfToF32:
        return Float32::Evaluate(Float32::Function::F16ToF32, x, 0, mode);
    case F::F32ToHalf:
        return Float32::Evaluate(Float32::Function::F32ToF16, x, 0, mode);
    case F::ReverseBits:return ReverseBits32(x);
    case F::ShlRev:return y<<(x&31u);
    case F::ShrRev:return y>>(x&31u);
    case F::SarRev:return EvalAlu(AluFunction::Sar,y,x,false,true).value;
    case F::MulHigh24U:return EvalAlu(AluFunction::MulHigh24U,x,y,false,true).value;
    case F::MulHigh24S:return EvalAlu(AluFunction::MulHigh24S,x,y,false,true).value;
    case F::ConditionalSelect:return condition?y:x;
    case F::HalfAdd:
    case F::HalfSub:
    case F::HalfSubRev:
    case F::HalfMul:
    case F::HalfMin:
    case F::HalfMax:
        return Float16::Evaluate(ModifierHalfFunction(f),x,y,mode);
    case F::TruncF32:
    case F::CeilF32:
    case F::FloorF32:
    case F::FractF32:
    case F::LdexpF32:
    case F::RoundEvenF32:
    case F::MinF32:
    case F::MaxF32:
    case F::LegacyMulF32:
    case F::LegacyMinF32:
    case F::LegacyMaxF32:
    case F::FrexpExponentF32:
    case F::FrexpMantissaF32:
    case F::RcpF32:
    case F::RcpClampF32:
    case F::RcpLegacyF32:
    case F::RsqF32:
    case F::RsqClampF32:
    case F::RsqLegacyF32:
    case F::SqrtF32:
    case F::ExpF32:
    case F::LogF32:
    case F::LogClampF32:
    case F::SinF32:
    case F::CosF32:
    case F::FloorToI32F32:
    case F::RoundPlusHalfToI32F32:
    case F::F32ToI32:
    case F::F32ToU32:
    case F::Byte0ToF32:
    case F::Byte1ToF32:
    case F::Byte2ToF32:
    case F::Byte3ToF32:
    case F::OffsetI4ToF32:
        return Float32::Evaluate(ModifierFloatFunction(f), x, y, mode);
    case F::AddCarryOut:return EvalAlu(AluFunction::AddU,x,y,false,true).value;
    case F::SubBorrowOut:return EvalAlu(AluFunction::SubU,x,y,false,true).value;
    case F::SubRevBorrowOut:return EvalAlu(AluFunction::SubU,y,x,false,true).value;
    case F::AddCarryIn:return EvalAlu(AluFunction::AddC,x,y,condition,true).value;
    case F::SubBorrowIn:return EvalAlu(AluFunction::SubB,x,y,condition,true).value;
    case F::SubRevBorrowIn:return EvalAlu(AluFunction::SubB,y,x,condition,true).value;
    case F::FindLow:
        return x ? std::countr_zero(x) : ~0u;
    case F::FindHighU:
        return x ? std::countl_zero(x) : ~0u;
    case F::FindHighS:
        if (x & 0x80000000u)
            x = ~x;
        return x ? std::countl_zero(x) : ~0u;
    case F::CountBits:
        return std::popcount(x) + y;
    case F::MaskBits:
        return ((1u << (x & 31u)) - 1u) << (y & 31u);
    case F::Mul24S: {
        const auto sign_extend = [](Word value) {
            return ((value & 0xffffffu) ^ 0x800000u) - 0x800000u;
        };
        return sign_extend(x) * sign_extend(y);
    }
    case F::Mul24U:
        return (x & 0xffffffu) * (y & 0xffffffu);
    case F::LaneMaskCountLow:
    case F::LaneMaskCountHigh: {
        const unsigned count = f == F::LaneMaskCountLow
                                   ? (lane < 32 ? lane : 32)
                                   : (lane < 32 ? 0 : lane - 32);
        const Word mask = count == 32 ? ~Word{0} : (Word{1} << count) - 1;
        return static_cast<Word>(std::popcount(x & mask)) + y;
    }
    }
    return 0;
}
inline AluResult EvalModifierResult(ModifierFunction f, Word x, Word y, Word mode, Word lane,
                                    bool condition) {
    switch (f) {
    case ModifierFunction::AddCarryOut:
        return EvalAlu(AluFunction::AddU, x, y, false, true, lane);
    case ModifierFunction::SubBorrowOut:
        return EvalAlu(AluFunction::SubU, x, y, false, true, lane);
    case ModifierFunction::SubRevBorrowOut:
        return EvalAlu(AluFunction::SubU, y, x, false, true, lane);
    case ModifierFunction::AddCarryIn:
        return EvalAlu(AluFunction::AddC, x, y, condition, true, lane);
    case ModifierFunction::SubBorrowIn:
        return EvalAlu(AluFunction::SubB, x, y, condition, true, lane);
    case ModifierFunction::SubRevBorrowIn:
        return EvalAlu(AluFunction::SubB, y, x, condition, true, lane);
    default:
        return {EvalModifier(f, x, y, mode, lane, condition), false, false};
    }
}
inline Word ModifierInput(Word bits,Word mod) {
    if(mod&1u)bits&=0x7fffffffu;
    if(mod&2u)bits^=0x80000000u;
    return bits;
}
constexpr Word ModifierInput16(Word bits, Word mod) {
    bits &= 0xffffu;
    if (mod & 1u)
        bits &= 0x7fffu;
    if (mod & 2u)
        bits ^= 0x8000u;
    return bits;
}

// Sub-dword selection operates on raw integer bits. Sign extension fills
// the selected source's upper bits; destination SEXT pads lower bits with zero.
constexpr Word SdwaWidth(Word sel){return sel<4?8u:sel<6?16u:32u;}
constexpr Word SdwaOffset(Word sel){return sel<4?sel*8u:sel<6?(sel-4)*16u:0u;}
constexpr Word LowMask(Word width){return width==32?~Word{0}:(1u<<width)-1u;}
constexpr Word SdwaRead(Word value,Word sel,bool sext){
    const Word width=SdwaWidth(sel),mask=LowMask(width);
    const Word selected=(value>>SdwaOffset(sel))&mask;
    return sext&&(selected&(1u<<(width-1)))?selected|~mask:selected;
}
constexpr Word SdwaWrite(Word old,Word value,Word sel,Word unused){
    const Word width=SdwaWidth(sel),offset=SdwaOffset(sel),low=LowMask(width);
    const Word mask=low<<offset,selected=value&low;
    Word result=selected<<offset;
    if(unused==2)return (old&~mask)|result;
    if(unused==1&&(selected&(1u<<(width-1)))&&width+offset<32)
        result|=~LowMask(width+offset);
    return result;
}
constexpr bool WideInlineValid(Word code){
    return (code>=128&&code<=208)||(code>=240&&code<=247);
}
constexpr Mask WideInline(Word code) {
    if(code==128)return 0;
    if(code<=192)return code-128;
    if(code<=208)return Mask{0}-Mask{code-192};
    constexpr Mask constants[]={0x3fe0000000000000ull,0xbfe0000000000000ull,
        0x3ff0000000000000ull,0xbff0000000000000ull,0x4000000000000000ull,
        0xc000000000000000ull,0x4010000000000000ull,0xc010000000000000ull};
    return constants[code-240];
}
constexpr bool WideOperandValid(Word token,bool vector,bool float_modifiers=true) {
    if(token>=(float_modifiers?1024u:256u))return false;
    const Word reg=token&255u;
    return vector?reg<VectorRegisters-1:reg<ScalarRegisters-1||WideInlineValid(reg);
}
inline bool WideOperandDefined(const WaveState& s,Word token,bool vector,Mask active) {
    const Word reg=token&255u;
    return vector?(s.vector_defined[reg]&active)==active&&
                  (s.vector_defined[reg+1]&active)==active:
           reg>=128|| (s.scalar_defined[reg]&&s.scalar_defined[reg+1]);
}
inline Mask ReadWideOperand(const WaveState& s,Word token,bool vector,Word lane) {
    const Word reg=token&255u;
    Mask value=vector?Mask{s.vgpr[reg][lane]}|(Mask{s.vgpr[reg+1][lane]}<<32):
        reg>=128?WideInline(reg):Mask{s.sgpr[reg]}|(Mask{s.sgpr[reg+1]}<<32);
    if(token&256u)value&=~Float64::Sign;
    if(token&512u)value^=Float64::Sign;
    return value;
}

inline constexpr Word ImageExplicitGradients = 1u << 19;
inline constexpr Word ImageMipOperand = 1u << 6;
inline constexpr Word ImageQueryDimensions = 1u << 17;
inline constexpr Word ImageArrayView = 1u << 18;
inline constexpr Word ImageShaderLodBias = 1u << 20;
inline constexpr Word ImageTexelOffset = 1u << 21;
inline constexpr Word ImageGather = 1u << 22;
inline constexpr Word ImageDepthCompare = 1u << 23;
inline constexpr Word ImageShaderLodClamp = 1u << 24;
inline constexpr Word ImageQueryLod = 1u << 25;
inline constexpr Word ImagePacked = 1u << 26;
inline constexpr Word ImagePackedSigned = 1u << 27;
inline constexpr Word ImageCoarseGradients = 1u << 28;
inline constexpr Word ImageTfe = 1u << 29;
inline constexpr Word ImageGloballyCoherent = 1u << 30;
inline constexpr Word ImageSystemCoherent = 1u << 31;
inline constexpr Word GeometryEmitHalt = 1u << 8;
inline constexpr Word GeometryEmitStreamShift = 4;
inline constexpr Word GeometryEmitStreamMask = 3u << GeometryEmitStreamShift;
inline constexpr Word GeometryEmitStream(Word stream) {
    return stream << GeometryEmitStreamShift;
}
inline constexpr Word GeometrySpecialMisc = 1u << 0;
inline constexpr Word GeometrySpecialClipCull0 = 1u << 1;
inline constexpr Word GeometrySpecialClipCull1 = 1u << 2;

struct Instruction {
    Op op;
    unsigned dst{};
    unsigned a{};
    unsigned b{};
    Mask imm{};
};

constexpr bool IsDppCompare(const Instruction& inst) {
    return (inst.op == Op::FloatCompare || inst.op == Op::VectorCompare ||
            inst.op == Op::FloatClass) &&
           ((inst.imm >> 32) & DppCompareFlag);
}

constexpr bool IsVectorInstruction(const Instruction& inst) {
    switch (inst.op) {
    case Op::VImm:
    case Op::LaneId:
    case Op::VAdd:
    case Op::VCmpEq:
    case Op::ReadLane:
    case Op::ReadFirstLane:
    case Op::WriteLane:
    case Op::VMove:
    case Op::VShiftLeft:
    case Op::VAddCarry:
    case Op::VectorAlu:
    case Op::VectorCompare:
    case Op::FloatAlu:
    case Op::LdsRead32:
    case Op::LdsWrite32:
    case Op::LdsAtomicAdd32:
    case Op::LdsTransfer:
    case Op::LdsSource2:
    case Op::LdsWideAccess:
    case Op::Swizzle:
    case Op::BufferRead32:
    case Op::BufferWrite32:
    case Op::BufferAtomic32:
    case Op::BufferAtomic64:
    case Op::FloatCompare:
    case Op::FloatFma:
    case Op::Interpolate:
    case Op::VectorTernary:
    case Op::ImageLoad2D:
    case Op::TessFactorStore:
    case Op::GeometryRead:
    case Op::ImageStore2D:
    case Op::ImageAtomic2D:
    case Op::PatchMemoryTransfer:
    case Op::Float64Compare:
    case Op::Float64Alu:
    case Op::Float64Convert:
    case Op::Float64Fma:
    case Op::DppAlu:
    case Op::SdwaAlu:
    case Op::Float64Divide:
    case Op::Int64Compare:
    case Op::Vector64Shift:
    case Op::Vector64Mad:
    case Op::FloatClass:
    case Op::Float16Alu:
    case Op::GdsAccess32:
    case Op::GdsAccess64:
    case Op::FormattedBufferRead:
    case Op::PackedFloat16Alu:
    case Op::PackedInteger16Alu:
    case Op::Float32Divide:
    case Op::Half16Alu:
    case Op::MixedFloatAlu:
    case Op::VectorQuadSad:
    case Op::VectorMaskAlu:
    case Op::Gws:
    case Op::Float64TrigPreop:
    case Op::ClearExceptions:
        return true;
    case Op::SpecialMove:
        return inst.dst >= 256u;
    case Op::RelativeMove:
        return (inst.imm & 1u) != 0;
    case Op::BufferTransfer:
        return true;
    default:
        return false;
    }
}

constexpr bool AllowsPackedBufferStride(const Instruction& inst) {
    return inst.op == Op::FormattedBufferRead ||
           (inst.op == Op::BufferTransfer && (inst.imm & BufferTransferSubword));
}

enum class Status : std::uint8_t {
    Advanced,
    Halted,
    InvalidProgram,
    UndefinedInput,
    BudgetExhausted,
    MemoryFault,
    ConflictingWrites,
    BarrierMismatch,
    ResourceUnavailable,
};

inline Status Step(WaveState& s, std::span<const Instruction> code,
                   bool advance_memtime = true) {
    if (advance_memtime)
        s.AdvanceMemtime();
    if (s.sleep_ticks != 0) {
        --s.sleep_ticks;
        return Status::Advanced;
    }
    if (s.halted)
        return Status::Halted;
    if (!s.valid || (s.exec & ~s.valid) || s.pc >= code.size())
        return Status::InvalidProgram;
    auto i = code[s.pc];
    if (s.vskip && IsVectorInstruction(i))
        return ++s.pc, Status::Advanced;
    const auto sr = [](unsigned r) { return r < ScalarRegisters; };
    const auto vr = [](unsigned r) { return r < VectorRegisters; };
    const auto sp = [](unsigned r) { return r < ScalarRegisters - 1; };
    const auto sd = [&](unsigned r) { return s.scalar_defined[r]; };
    const auto vd = [&](unsigned r, Mask lanes) { return (s.vector_defined[r] & lanes) == lanes; };
    const auto next = [&] {
        ++s.pc;
        return Status::Advanced;
    };
    // An empty EXEC issues no vector FP or memory operation, so it cannot
    // change lane-generated status. Scalar memory operations remain wave-wide.
    if (MayChangeExceptionStatus(i.op) && (!IsVectorInstruction(i) || s.exec))
        s.exception_status_known = false;
    if (s.float_mode_override && i.op != Op::ScalarReadFloatMode &&
        i.op != Op::ScalarWriteFloatMode && i.op != Op::ScalarReadTrapStatus &&
        i.op != Op::ScalarReadModeStatus && i.op != Op::ScalarWriteModeStatus &&
        i.op != Op::ClearExceptions)
        i.imm = ApplyInstructionFloatMode(i.op, i.imm, s.float_mode_override);
    const auto target = [&] {
        s.pc = static_cast<std::size_t>(i.imm);
        return Status::Advanced;
    };
    const Mask active = s.exec;
    // Encoded mask sources are an SGPR pair, VCC, EXEC, zero, or all ones.
    const auto mask_source_valid = [&](Word reg) { return sp(reg) || (reg >= 128 && reg <= 131); };
    const auto mask_source_defined = [&](Word reg) {
        return reg < 128 ? sd(reg) && sd(reg + 1) : reg != 128 || s.vcc_defined == 3;
    };
    const auto read_mask_source = [&](Word reg) -> Mask {
        if (reg < 128)
            return Mask{s.sgpr[reg]} | (Mask{s.sgpr[reg + 1]} << 32);
        if (reg == 128)
            return s.vcc;
        if (reg == 129)
            return active;
        return reg == 130 ? 0 : ~Mask{0};
    };
    switch (i.op) {
    case Op::SImm:
        if (!sr(i.dst))
            return Status::InvalidProgram;
        s.SetScalar(i.dst, static_cast<Word>(i.imm));
        return next();
    case Op::ScalarReadFloatMode: {
        if (i.dst >= OrdinaryScalarRegisters || i.a >= 32u || i.b == 0u || i.b > 32u - i.a)
            return Status::InvalidProgram;
        const Word mask = 0xffffffffu >> (32u - i.b);
        if (i.imm > mask || i.a >= 8u || i.b > 8u - i.a)
            return Status::InvalidProgram;
        const Word field_mask = mask << i.a;
        const Word override_mask = static_cast<Word>(s.float_mode_override) >> 8u;
        const Word initial = static_cast<Word>(i.imm) << i.a;
        const Word mode = (initial & ~override_mask) |
                          (static_cast<Word>(s.float_mode_override) & override_mask);
        s.SetScalar(i.dst, (mode >> i.a) & mask);
        return next();
    }
    case Op::ScalarWriteFloatMode: {
        const bool from_sgpr = i.imm == 1;
        if (i.dst >= 8u || i.b == 0u || i.b > 8u - i.dst || i.imm > 1u ||
            (from_sgpr && i.a >= OrdinaryScalarRegisters))
            return Status::InvalidProgram;
        if (from_sgpr && !s.scalar_defined[i.a])
            return Status::UndefinedInput;
        const Word mask = (0xffffffffu >> (32u - i.b)) << i.dst;
        const Word data = (from_sgpr ? s.sgpr[i.a] : i.a) << i.dst;
        s.float_mode_override = static_cast<std::uint16_t>(
            (s.float_mode_override & ~mask) | (data & mask) | (mask << 8u));
        return next();
    }
    case Op::ScalarReadStatus: {
        const Gcn::HardwareRegisterField field{Gcn::StatusRegister, i.a, i.b};
        if (i.dst >= OrdinaryScalarRegisters || i.imm || !Gcn::IsLogicalWaveStatusField(field))
            return Status::InvalidProgram;
        const Word needed = field.Mask() << field.offset;
        if ((needed & Gcn::StatusScc) && !s.scc_defined)
            return Status::UndefinedInput;
        if ((needed & Gcn::StatusVccZero) && s.vcc_defined != 3)
            return Status::UndefinedInput;
        const Word status = (s.scc ? Gcn::StatusScc : 0u) |
                            ((s.priority << 3u) & Gcn::StatusWavePriority) |
                            (!s.exec ? Gcn::StatusExecZero : 0u) |
                            (!s.vcc ? Gcn::StatusVccZero : 0u) |
                            (s.in_thread_group ? Gcn::StatusInThreadGroup : 0u) |
                            Gcn::StatusValid;
        s.SetScalar(i.dst, field.Read(status));
        return next();
    }
    case Op::ScalarReadTrapStatus: {
        const Gcn::HardwareRegisterField field{Gcn::TrapStatusRegister, i.a, i.b};
        if (i.dst >= OrdinaryScalarRegisters || i.imm ||
            !Gcn::IsTrapExceptionField(field))
            return Status::InvalidProgram;
        if (!s.exception_status_known)
            return Status::UndefinedInput;
        s.SetScalar(i.dst, field.Read(s.exception_status));
        return next();
    }
    case Op::ScalarReadModeStatus: {
        const Gcn::HardwareRegisterField field{Gcn::ModeRegister, i.a, i.b};
        if (i.dst >= OrdinaryScalarRegisters || i.imm ||
            !Gcn::IsLodClampedModeReadField(field))
            return Status::InvalidProgram;
        s.SetScalar(i.dst, field.Read(s.lod_clamped ? (1u << Gcn::ModeLodClampedBit) : 0u));
        return next();
    }
    case Op::ScalarWriteModeStatus: {
        const Gcn::HardwareRegisterField field{Gcn::ModeRegister, i.dst, i.b};
        const bool from_sgpr = i.imm == 1;
        if (i.imm > 1 || (from_sgpr && i.a >= OrdinaryScalarRegisters) ||
            !Gcn::IsLodClampedModeField(field))
            return Status::InvalidProgram;
        if (from_sgpr && !s.scalar_defined[i.a])
            return Status::UndefinedInput;
        s.lod_clamped = ((from_sgpr ? s.sgpr[i.a] : i.a) & 1u) != 0u;
        return next();
    }
    case Op::ScalarPcImmediate:
        if ((i.dst & 1u) || i.dst >= OrdinaryScalarRegisters - 1 ||
            i.a || i.b || (i.imm & 3u))
            return Status::InvalidProgram;
        s.SetScalar(i.dst, static_cast<Word>(i.imm));
        s.SetScalar(i.dst + 1, static_cast<Word>(i.imm >> 32));
        return next();
    case Op::ScalarMemtime:
        if ((i.dst & 1u) || i.dst >= OrdinaryScalarRegisters - 1 || i.a || i.b || i.imm)
            return Status::InvalidProgram;
        if (!s.memtime_defined)
            return Status::UndefinedInput;
        s.SetScalar(i.dst, static_cast<Word>(s.memtime));
        s.SetScalar(i.dst + 1, static_cast<Word>(s.memtime >> 32));
        return next();
    case Op::SetVskip:
        if (i.dst || i.a >= ScalarRegisters || i.b >= ScalarRegisters || i.imm)
            return Status::InvalidProgram;
        if (!s.scalar_defined[i.a] || !s.scalar_defined[i.b])
            return Status::UndefinedInput;
        s.vskip = (s.sgpr[i.a] & (Word{1} << (s.sgpr[i.b] & 31u))) != 0;
        return next();
    case Op::SetKill:
        if (i.dst || i.a || i.b || i.imm > 1u)
            return Status::InvalidProgram;
        s.killed = i.imm != 0;
        return next();
    case Op::Fork:
    case Op::ForkGlobal: {
        const bool global = i.op == Op::ForkGlobal;
        if (i.dst || !mask_source_valid(i.a) || (i.a < 128 && (i.a & 1u)) ||
            (global ? ((i.b & 1u) || i.b >= ScalarRegisters - 1 || i.imm == 0 ||
                       i.imm > code.size() || s.pc >= i.imm || Mask{i.imm} * 2 != code.size())
                    : (i.b != 0 || i.imm >= code.size())) ||
            s.csp >= ScalarRegisters / 4)
            return Status::InvalidProgram;
        if (!mask_source_defined(i.a) ||
            (global && (!s.scalar_defined[i.b] || !s.scalar_defined[i.b + 1])))
            return Status::UndefinedInput;
        Word branch_target = static_cast<Word>(i.imm);
        if (global) {
            const Mask address = Mask{s.sgpr[i.b]} | (Mask{s.sgpr[i.b + 1]} << 32);
            if (address & 3u)
                return Status::MemoryFault;
            std::size_t lo = i.imm, hi = code.size();
            while (lo < hi) {
                const auto mid = lo + (hi - lo) / 2;
                const auto& entry = code[mid];
                if (entry.op != Op::GuestPcEntry || entry.a || entry.b ||
                    entry.dst != mid - i.imm || (entry.imm & 3u))
                    return Status::InvalidProgram;
                if (entry.imm < address)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            if (lo == code.size() || code[lo].imm != address)
                return Status::MemoryFault;
            const auto& entry = code[lo];
            if (entry.op != Op::GuestPcEntry || entry.dst != lo - i.imm || entry.dst >= i.imm ||
                code[entry.dst].op == Op::GuestPcEntry)
                return Status::InvalidProgram;
            branch_target = entry.dst;
        }
        const Mask pass = read_mask_source(i.a) & active;
        const Mask fail = ~pass & active;
        const unsigned stack = s.csp * 4;
        if (pass == active)
            return s.pc = branch_target, Status::Advanced;
        if (fail == active)
            return next();
        if (std::popcount(fail) < std::popcount(pass)) {
            s.exec = fail;
            s.sgpr[stack] = branch_target;
            s.sgpr[stack + 1] = static_cast<Word>(pass);
            s.sgpr[stack + 2] = static_cast<Word>(pass >> 32);
            s.sgpr[stack + 3] = 0;
            s.scalar_defined[stack] = s.scalar_defined[stack + 1] =
                s.scalar_defined[stack + 2] = s.scalar_defined[stack + 3] = true;
            ++s.csp;
            return next();
        }
        s.exec = pass;
        s.sgpr[stack] = static_cast<Word>(s.pc + 1);
        s.sgpr[stack + 1] = static_cast<Word>(fail);
        s.sgpr[stack + 2] = static_cast<Word>(fail >> 32);
        s.sgpr[stack + 3] = 0;
        s.scalar_defined[stack] = s.scalar_defined[stack + 1] =
            s.scalar_defined[stack + 2] = s.scalar_defined[stack + 3] = true;
        ++s.csp;
        s.pc = branch_target;
        return Status::Advanced;
    }
    case Op::Join: {
        if (i.dst || i.b || i.imm > 1 || (i.imm ? i.a >= 8 : i.a >= ScalarRegisters))
            return Status::InvalidProgram;
        const Word saved_csp = i.imm ? ReadSpecial(s, i.a) : s.sgpr[i.a];
        if (i.imm ? !SpecialDefined(s, i.a) : !s.scalar_defined[i.a])
            return Status::UndefinedInput;
        if (saved_csp == s.csp)
            return next();
        if (s.csp == 0 || saved_csp > s.csp)
            return Status::InvalidProgram;
        {
            const unsigned stack = (s.csp - 1) * 4;
            if (!s.scalar_defined[stack] || !s.scalar_defined[stack + 1] ||
                !s.scalar_defined[stack + 2] || !s.scalar_defined[stack + 3] ||
                s.sgpr[stack] >= code.size())
                return Status::UndefinedInput;
            s.pc = s.sgpr[stack];
            s.exec = Mask{s.sgpr[stack + 1]} | (Mask{s.sgpr[stack + 2]} << 32);
            --s.csp;
            return Status::Advanced;
        }
    }
    case Op::DeviceMemoryBarrier:
        if (i.dst || i.a || i.b || i.imm)
            return Status::InvalidProgram;
        return next();
    case Op::ScalarIndirectPc: {
        const bool link = i.dst != NoPcLink;
        if ((i.a & 1u) || i.a >= OrdinaryScalarRegisters - 1 ||
            (link && ((i.dst & 1u) || i.dst >= OrdinaryScalarRegisters - 1)) ||
            (!link && i.imm) || (i.imm & 3u) ||
            !i.b || s.pc >= i.b || Mask{i.b} * 2 != code.size())
            return Status::InvalidProgram;
        if (!sd(i.a) || !sd(i.a + 1))
            return Status::UndefinedInput;
        const Mask address = Mask{s.sgpr[i.a]} | (Mask{s.sgpr[i.a+1]} << 32);
        if (address & 3u)
            return Status::MemoryFault;
        // The table is immutable program data, not an instruction stream.
        // Binary search requires the monotonically increasing guest PCs
        // emitted by the compiler. Check the matched entry before linking.
        std::size_t lo = i.b, hi = code.size();
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            const auto& entry = code[mid];
            if (entry.op != Op::GuestPcEntry || entry.a || entry.b ||
                entry.dst != mid - i.b || (entry.imm & 3u))
                return Status::InvalidProgram;
            if (entry.imm < address) lo = mid + 1;
            else hi = mid;
        }
        if (lo == code.size() || code[lo].imm != address)
            return Status::MemoryFault;
        const auto& entry = code[lo];
        if (entry.op != Op::GuestPcEntry || entry.dst != lo - i.b ||
            entry.a || entry.b || entry.dst >= i.b ||
            code[entry.dst].op == Op::GuestPcEntry)
            return Status::InvalidProgram;
        if (link) {
            s.SetScalar(i.dst, static_cast<Word>(i.imm));
            s.SetScalar(i.dst + 1, static_cast<Word>(i.imm >> 32));
        }
        s.pc = entry.dst;
        return Status::Advanced;
    }
    case Op::GuestPcEntry:
        return Status::InvalidProgram;
    case Op::CheckSgprPair:
        if (i.dst || i.b || (i.a & 1u) || i.a >= OrdinaryScalarRegisters - 1)
            return Status::InvalidProgram;
        if (!sd(i.a) || !sd(i.a + 1))
            return Status::UndefinedInput;
        if ((Mask{s.sgpr[i.a]} | (Mask{s.sgpr[i.a + 1]} << 32)) != i.imm)
            return Status::MemoryFault;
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
    case Op::SpecialMove: {
        // dst 0..127 SGPR, 128..132 VCC/EXEC/M0, 256..511 VGPR.
        // a is the source and b its OperandKind; only special-register
        // reads or writes are emitted by the decoder.
        const bool vector = i.dst >= 256 && i.dst < 512;
        if (!(sr(i.dst) || (i.dst >= 128 && i.dst <= 132) || vector) || i.b > 3 || i.imm != 0 ||
            (i.b == 1 && !sr(i.a)) || (i.b == 2 && (!vector || !vr(i.a))) || (i.b == 3 && i.a >= 8))
            return Status::InvalidProgram;
        if (vector && !active)
            return next();
        if ((i.b == 1 && !sd(i.a)) || (i.b == 2 && !vd(i.a, active)) ||
            (i.b == 3 && !SpecialDefined(s, i.a)))
            return Status::UndefinedInput;
        const Word value = i.b == 0   ? i.a
                           : i.b == 1 ? s.sgpr[i.a]
                           : i.b == 3 ? ReadSpecial(s, i.a)
                                      : 0u;
        if (vector) {
            for (Word lane = 0; lane < Width; ++lane)
                if (active & LaneBit(lane))
                    s.SetVector(i.dst - 256, lane, i.b == 2 ? s.vgpr[i.a][lane] : value);
        } else {
            WriteScalarWord(s, i.dst, value);
        }
        return next();
    }
    case Op::VectorTernary: {
        const Word c = static_cast<Word>(i.imm);
        const Word control = static_cast<Word>(i.imm >> 32);
        const auto ka = static_cast<OperandKind>(control & 3);
        const auto kb = static_cast<OperandKind>((control >> 2) & 3);
        const auto kc = static_cast<OperandKind>((control >> 4) & 3);
        const auto fn = static_cast<TernaryFunction>(control >> 6);
        if (!vr(i.dst) || fn > TernaryFunction::Lerp8 || !OperandValid(ka, i.a) ||
            !OperandValid(kb, i.b) || !OperandValid(kc, c))
            return Status::InvalidProgram;
        if (!active)
            return next();
        if (!OperandDefined(s, ka, i.a, active) || !OperandDefined(s, kb, i.b, active) ||
            !OperandDefined(s, kc, c, active))
            return Status::UndefinedInput;
        // Validate the whole active wave before changing even one destination lane.
        if (IsCubeFunction(fn)) {
            for (Word lane = 0; lane < Width; ++lane) {
                if ((active & LaneBit(lane)) &&
                    !Cube::Valid(ToCubeFunction(fn), ReadOperand(s, ka, i.a, lane),
                                 ReadOperand(s, kb, i.b, lane), ReadOperand(s, kc, c, lane)))
                    return Status::UndefinedInput;
            }
        }
        for (Word lane = 0; lane < Width; ++lane) {
            if (active & LaneBit(lane)) {
                s.SetVector(i.dst, lane,
                            EvalTernary(fn, ReadOperand(s, ka, i.a, lane),
                                        ReadOperand(s, kb, i.b, lane),
                                        ReadOperand(s, kc, c, lane)));
            }
        }
        return next();
    }
    case Op::VectorMaskAlu: {
        const auto fn = static_cast<AluFunction>(i.imm & 255u);
        const auto ka = static_cast<OperandKind>((i.imm >> 8) & 3u);
        const auto kb = static_cast<OperandKind>((i.imm >> 10) & 3u);
        const Word input = static_cast<Word>(i.imm >> 32) & 255u;
        const Word output = static_cast<Word>(i.imm >> 40) & 255u;
        const bool reads = VectorMaskReads(fn), writes = VectorMaskWrites(fn);
        if ((static_cast<Word>(i.imm) >= 4096u) || (i.imm >> 48) ||
            !VectorMaskFunction(fn) || !vr(i.dst) ||
            !OperandValid(ka, i.a) || !OperandValid(kb, i.b) ||
            !VectorMaskTokenValid(input) || !VectorMaskTokenValid(output) ||
            (!reads && input) || (!writes && output))
            return Status::InvalidProgram;
        Mask incoming = 0;
        if (active) {
            if (!OperandDefined(s, ka, i.a, active) || !OperandDefined(s, kb, i.b, active))
                return Status::UndefinedInput;
            if (reads) {
                if (!input) {
                    if (s.vcc_defined != 3)
                        return Status::UndefinedInput;
                    incoming = s.vcc;
                } else {
                    if (!s.scalar_defined[input - 1] || !s.scalar_defined[input])
                        return Status::UndefinedInput;
                    incoming = Mask{s.sgpr[input - 1]} | (Mask{s.sgpr[input]} << 32);
                }
            }
        }
        // Read the complete old mask before updating any mask destination;
        // src2 may name the same SGPR pair as sdst, or either may name VCC.
        Mask predicate = 0;
        std::array<Word, Width> results{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const auto result = EvalAlu(fn, ReadOperand(s, ka, i.a, lane),
                ReadOperand(s, kb, i.b, lane), (incoming & LaneBit(lane)) != 0, true, lane);
            results[lane] = result.value;
            if (writes && result.condition)
                predicate |= LaneBit(lane);
        }
        for (Word lane = 0; lane < Width; ++lane)
            if (active & LaneBit(lane))
                s.SetVector(i.dst, lane, results[lane]);
        if (writes) {
            if (!output) {
                s.vcc = predicate;
                s.vcc_defined = 3;
            } else {
                s.SetScalar(output - 1, static_cast<Word>(predicate));
                s.SetScalar(output, static_cast<Word>(predicate >> 32));
            }
        }
        return next();
    }
    case Op::VectorQuadSad: {
        const Word accumulator = static_cast<Word>(i.imm);
        const Word control = static_cast<Word>(i.imm >> 32);
        const auto fn = static_cast<QuadSadFunction>(control & 3u);
        const bool reference_vector = control & 4u;
        const auto query_kind = static_cast<OperandKind>((control >> 3u) & 3u);
        const bool accumulator_vector = control & 32u;
        const Word count = QuadSadWords(fn);
        const Word limit = accumulator_vector ? VectorRegisters : ScalarRegisters;
        if (control >= 64u || fn > QuadSadFunction::MaskedWide ||
            i.dst > VectorRegisters - count ||
            !WideOperandValid(i.a, reference_vector, false) ||
            !OperandValid(query_kind, i.b) || accumulator > limit - count)
            return Status::InvalidProgram;
        if (!active)
            return next();
        if (!WideOperandDefined(s, i.a, reference_vector, active) ||
            !OperandDefined(s, query_kind, i.b, active))
            return Status::UndefinedInput;
        for (Word k = 0; k < count; ++k) {
            if (accumulator_vector ? !vd(accumulator + k, active)
                                   : !s.scalar_defined[accumulator + k])
                return Status::UndefinedInput;
        }
        // Stage complete tuples so overlapping destination/source ranges
        // do not corrupt later components of the same guest instruction.
        std::array<std::array<Word, 4>, Width> results{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            std::array<Word, 4> accum{};
            for (Word k = 0; k < count; ++k)
                accum[k] = accumulator_vector ? s.vgpr[accumulator + k][lane]
                                              : s.sgpr[accumulator + k];
            results[lane] = EvalQuadSad(fn, ReadWideOperand(s, i.a, reference_vector, lane),
                                       ReadOperand(s, query_kind, i.b, lane), accum);
        }
        for (Word lane = 0; lane < Width; ++lane)
            if (active & LaneBit(lane))
                for (Word k = 0; k < count; ++k)
                    s.SetVector(i.dst + k, lane, results[lane][k]);
        return next();
    }
    case Op::Float32Divide: {
        using Fn = Float32::DivisionFunction;
        const Word c = Word(i.imm), control = Word(i.imm >> 32);
        const auto fn = static_cast<Fn>((control >> 10) & 3u);
        const Word output = control >> 16;
        const auto ka = static_cast<OperandKind>(control & 3u),
                   kb = static_cast<OperandKind>((control >> 2) & 3u),
                   kc = static_cast<OperandKind>((control >> 4) & 3u);
        const Word mode = (control >> 6) & 15u;
        if (!vr(i.dst) || (control & 0xf000u) || !VectorMaskTokenValid(output) ||
            (fn != Fn::Scale && output) || fn > Fn::Fixup || !OperandValid(ka,i.a) ||
            !OperandValid(kb,i.b) || !OperandValid(kc,c))
            return Status::InvalidProgram;
        if (!active) {
            if (fn == Fn::Scale) {
                if (output) {
            s.SetScalar(output - 1, Word(Mask{0}));
            s.SetScalar(output, Word(Mask{0} >> 32));
        } else {
            s.vcc = Mask{0}; s.vcc_defined = 3;
        }
            }
            return next();
        }
        if (!OperandDefined(s,ka,i.a,active) || !OperandDefined(s,kb,i.b,active) ||
            !OperandDefined(s,kc,c,active) ||
            (fn == Fn::Fmas && !VccDefinedForLanes(s, active)))
            return Status::UndefinedInput;
        std::array<Word,Width> values{};
        Mask predicate = 0;
        for (Word lane=0;lane<Width;++lane) {
            if (!(active & LaneBit(lane))) continue;
            const Word a=ReadOperand(s,ka,i.a,lane), b=ReadOperand(s,kb,i.b,lane),
                       z=ReadOperand(s,kc,c,lane);
            if (fn == Fn::Scale) {
                const auto result=Float32::DivisionScale(a,b,z,mode);
                if (!result) return Status::UndefinedInput;
                values[lane]=result->value;
                if(result->flag) predicate|=LaneBit(lane);
            } else if (fn == Fn::Fixup) {
                const auto result=Float32::DivisionFixup(a,b,z,mode);
                if (!result) return Status::UndefinedInput;
                values[lane]=*result;
            } else {
                const bool scale_result = (s.vcc & LaneBit(lane)) != 0;
                if (scale_result &&
                    (!Float32::Normal(a) || !Float32::Normal(b) || !Float32::Normal(z)))
                    return Status::UndefinedInput;
                if (scale_result) {
                    const int scale = (z & ~Float32::Sign) >= 0x3f800000u ? 64 : -64;
                    values[lane] = Float32::Fma(a, b, z, mode | 4u, scale);
                } else {
                    values[lane] = Float32::Fma(a, b, z, mode);
                }
            }
        }
        for (Word lane=0;lane<Width;++lane)
            if(active&LaneBit(lane))s.SetVector(i.dst,lane,values[lane]);
        if(fn==Fn::Scale){
            if (output) {
            s.SetScalar(output - 1, Word(predicate));
            s.SetScalar(output, Word(predicate >> 32));
        } else {
            s.vcc = predicate; s.vcc_defined = 3;
        }
        }
        return next();
    }
    case Op::FloatFma: {
        const Word c = static_cast<Word>(i.imm);
        const Word control = static_cast<Word>(i.imm >> 32);
        const auto ka = static_cast<OperandKind>(control & 3);
        const auto kb = static_cast<OperandKind>((control >> 2) & 3);
        const auto kc = static_cast<OperandKind>((control >> 4) & 3);
        const Word mode = (control >> 6) & 15u;
        const auto fn = static_cast<Float32::Ternary>((control >> 10) & 7u);
        const Word modifiers = control >> 13;
        const bool pack_byte = fn == Float32::Ternary::PackByteAccumulate;
        if (!vr(i.dst) || modifiers > 511u || !OperandValid(ka, i.a) || !OperandValid(kb, i.b) ||
            !OperandValid(kc, c) ||
            (pack_byte && (modifiers > 3u || kc != OperandKind::Vector || c != i.dst)))
            return Status::InvalidProgram;
        if (!active)
            return next();
        if (!OperandDefined(s, ka, i.a, active) || !OperandDefined(s, kb, i.b, active) ||
            !OperandDefined(s, kc, c, active))
            return Status::UndefinedInput;
        const auto input = [&](OperandKind kind, Word token, Word lane, Word shift) {
            return Float32::ModifyInput(ReadOperand(s, kind, token, lane),
                                        (modifiers >> shift) & 3u);
        };
        for (Word lane = 0; lane < Width; ++lane) {
            if ((active & LaneBit(lane)) &&
                !Float32::ValidTernary(fn, input(ka, i.a, lane, 0),
                                      input(kb, i.b, lane, 2), input(kc, c, lane, 4), mode))
                return Status::UndefinedInput;
        }
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const auto value = Float32::EvaluateTernary(fn, input(ka, i.a, lane, 0),
                                                        input(kb, i.b, lane, 2),
                                                        input(kc, c, lane, 4), mode);
            s.SetVector(i.dst, lane, Float32::ModifyOutput(value, modifiers >> 6, mode));
        }
        return next();
    }
    case Op::Interpolate: {
        // imm bits 0..6 component, 7..8 P1/P2/MOV, 9..12 FP mode.
        const Word component = i.imm & 127u, fn = (i.imm >> 7) & 3u;
        const Word mode = (i.imm >> 9) & 15u;
        if (!vr(i.dst) || i.imm >= 8192 || fn > 2 || (fn == 2 ? i.a > 2 : !vr(i.a)))
            return Status::InvalidProgram;
        if (!active)
            return next();
        if (!s.interp_context_defined || !s.m0_defined || s.m0 != s.interp_m0 ||
            !s.interp_defined[component] || (fn != 2 && !vd(i.a, active)) ||
            (fn == 1 && !vd(i.dst, active)))
            return Status::UndefinedInput;
        const auto& values = s.interp_values[component];
        if (fn == 2 && i.a == 2) {
            for (Word lane = 0; lane < Width; ++lane)
                if (active & LaneBit(lane))
                    s.SetVector(i.dst, lane, values[0]);
            return next();
        }
        const Word v = values[fn == 2 ? i.a + 1 : fn + 1], p0 = values[0];
        if (!Float32::Finite(v) || !Float32::Finite(p0))
            return Status::UndefinedInput;
        const Word delta = Float32::Evaluate(Float32::Function::Sub, v, p0, mode);
        if (!Float32::Finite(delta))
            return Status::UndefinedInput;
        if (fn != 2) {
            for (Word lane = 0; lane < Width; ++lane)
                if ((active & LaneBit(lane)) &&
                    (!Float32::Finite(s.vgpr[i.a][lane]) ||
                     (fn == 1 && !Float32::Finite(s.vgpr[i.dst][lane]))))
                    return Status::UndefinedInput;
        }
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Word value = fn == 2 ? delta
                                       : Float32::Fma(delta, s.vgpr[i.a][lane],
                                                      fn == 0 ? p0 : s.vgpr[i.dst][lane], mode);
            s.SetVector(i.dst, lane, value);
        }
        return next();
    }
    case Op::Float16Alu: {
        const auto function = static_cast<Float16::Function>(i.imm & 7u);
        const auto kind = (i.imm & 8u) ? OperandKind::Scalar : OperandKind::Vector;
        const Word mode = (i.imm >> 4) & 15u;
        if (i.imm >= 256 || function > Float16::Function::SubReverse || !vr(i.dst) || !vr(i.b) ||
            !OperandValid(kind, i.a))
            return Status::InvalidProgram;
        if (!active)
            return next();
        if (!OperandDefined(s, kind, i.a, active) || !vd(i.b, active) || !vd(i.dst, active))
            return Status::UndefinedInput;
        std::array<Word, Width> values{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Word a = ReadOperand(s, kind, i.a, lane);
            const Word b = s.vgpr[i.b][lane];
            if (!Float16::Admissible(function, a, b, mode))
                return Status::UndefinedInput;
            values[lane] = (s.vgpr[i.dst][lane] & 0xffff0000u) |
                           Float16::Evaluate(function, a, b, mode);
        }
        for (Word lane = 0; lane < Width; ++lane)
            if (active & LaneBit(lane))
                s.SetVector(i.dst, lane, values[lane]);
        return next();
    }
    case Op::MixedFloatAlu: {
        const Word flags = static_cast<Word>(i.imm);
        const Word output = flags & 3u; // full, low half, high half
        const Word fp32_mode = (flags >> 2) & 15u;
        const Word fp16_mode = (flags >> 6) & 15u;
        const std::array source{i.a, i.b, static_cast<Word>(i.imm >> 32)};
        const Word half_input = (flags >> 16) & 7u;
        const Word high_input = (flags >> 19) & 7u;
        const Word absolute = (flags >> 22) & 7u;
        const Word negate = (flags >> 25) & 7u;
        const bool clamp = flags & (1u << 28);
        if (flags >> 29 || output > 2 || !vr(i.dst) ||
            (high_input & ~half_input) || (output && clamp))
            return Status::InvalidProgram;
        std::array<OperandKind, 3> kinds{};
        for (Word k = 0; k < 3; ++k) {
            kinds[k] = static_cast<OperandKind>((flags >> (10 + 2*k)) & 3u);
            if (kinds[k] == OperandKind::MaskWord || !OperandValid(kinds[k], source[k]))
                return Status::InvalidProgram;
        }
        if (!active) return next();
        if (output && !vd(i.dst, active)) return Status::UndefinedInput;
        for (Word k = 0; k < 3; ++k)
            if (!OperandDefined(s, kinds[k], source[k], active))
                return Status::UndefinedInput;
        std::array<Word, Width> values{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane))) continue;
            std::array<Word, 3> operands{};
            for (Word k = 0; k < 3; ++k) {
                Word value = ReadOperand(s, kinds[k], source[k], lane);
                if (half_input & (1u << k)) {
                    value >>= high_input & (1u << k) ? 16 : 0;
                    value = Float16::Flush(value & 65535u, fp16_mode & 4u);
                    value = Float16::ToQuietFloatBits(value);
                }
                if (absolute & (1u << k)) value &= ~Float32::Sign;
                if (negate & (1u << k)) value ^= Float32::Sign;
                operands[k] = Float32::FlushInput(value, fp32_mode);
                if (!Float32::Finite(operands[k]))
                    return Status::UndefinedInput;
            }
            // MIX instructions perform separate multiply/add in this profile,
            // not fused arithmetic. No partially computed destination escapes.
            const Word product = Float32::Mul(operands[0], operands[1], fp32_mode);
            if (!Float32::Finite(product)) return Status::UndefinedInput;
            Word result = Float32::Add(Float32::FlushInput(product, fp32_mode),
                                       operands[2], fp32_mode);
            if (clamp) result = Float32::ModifyOutput(result, 4u, fp32_mode);
            if (output) {
                if (!Float32::Finite(result)) return Status::UndefinedInput;
                Word half = Float16::FromFloatBits(result,
                    static_cast<Float16::Rounding>(fp16_mode & 3u));
                half = Float16::Flush(half, fp16_mode & 8u);
                const Word shift = output == 2 ? 16u : 0u;
                result = (s.vgpr[i.dst][lane] & ~(65535u << shift)) | (half << shift);
            }
            values[lane] = result;
        }
        for (Word lane = 0; lane < Width; ++lane)
            if (active & LaneBit(lane)) s.SetVector(i.dst, lane, values[lane]);
        return next();
    }
    case Op::Half16Alu: {
        const Word flags = static_cast<Word>(i.imm);
        const auto fn = DecodeHalf16Function(flags);
        const Word mode = (flags >> 3) & 15u;
        const bool ternary = Half16Ternary(fn);
        const Word count = Half16Unary(fn) ? 1 : ternary ? 3 : 2;
        const Word destination_shift = flags & Half16DestinationHigh ? 16 : 0;
        const bool clamp = flags & Half16Clamp;
        const std::array source{i.a, i.b, static_cast<Word>(i.imm >> 32)};
        if (!Half16ControlValid(flags, source[2], source[1]) || !vr(i.dst))
            return Status::InvalidProgram;
        std::array<OperandKind, 3> kinds{};
        for (Word k = 0; k < count; ++k) {
            kinds[k] = static_cast<OperandKind>((flags >> (7 + 2 * k)) & 3u);
            if (kinds[k] == OperandKind::MaskWord || !OperandValid(kinds[k], source[k]))
                return Status::InvalidProgram;
        }
        if (!active)
            return next();
        if (!vd(i.dst, active))
            return Status::UndefinedInput;
        for (Word k = 0; k < count; ++k)
            if (!OperandDefined(s, kinds[k], source[k], active))
                return Status::UndefinedInput;
        std::array<Word, Width> values{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            std::array<Word, 3> operands{};
            for (Word k = 0; k < count; ++k) {
                const Word selector = (flags >> (13 + k)) & 1u;
                Word half = (ReadOperand(s, kinds[k], source[k], lane) >> (16 * selector)) & 65535u;
                if (Half16FloatOperand(fn, k)) {
                    if (flags & (1u << (17 + k)))
                        half &= 0x7fffu;
                    if (flags & (1u << (20 + k)))
                        half ^= 0x8000u;
                    half = Float16::Flush(half, mode & 4u);
                    if ((half & 0x7fffu) > Float16::Infinity &&
                        !Half16NonfiniteInputsSupported(fn))
                        return Status::UndefinedInput;
                }
                operands[k] = half;
            }
            Word result{};
            if (!Half16Floating(fn)) {
                const auto integer = fn == Half16Function::Shl ? PackedInteger16::Shl :
                    fn == Half16Function::Shr ? PackedInteger16::Shr :
                    fn == Half16Function::Sar ? PackedInteger16::Sar :
                    fn == Half16Function::AddU ? PackedInteger16::AddU :
                    fn == Half16Function::AddS ? PackedInteger16::AddS :
                    fn == Half16Function::SubS ? PackedInteger16::SubS : PackedInteger16::MadS;
                result = EvalPackedInteger16(integer, operands[0], operands[1], operands[2], clamp);
            } else if (fn >= Half16Function::Add) {
                if (Half16Unary(fn)) {
                    const auto f = fn == Half16Function::Reciprocal ?
                        Float16::UnaryFunction::Reciprocal : Float16::UnaryFunction::Sqrt;
                    if (!Float16::UnaryAdmissible(f, operands[0], mode))
                        return Status::UndefinedInput;
                    result = Float16::EvaluateUnary(f, operands[0], mode);
                } else if (fn == Half16Function::Ldexp) {
                    result = Float16::Ldexp(operands[0], operands[1], mode);
                } else if (fn == Half16Function::Mad) {
                    if (!Float16::UnambiguousMad(operands[0], operands[1], operands[2], mode, result))
                        return Status::UndefinedInput;
                } else {
                    const auto function = fn == Half16Function::Add ? Float16::Function::Add :
                        fn == Half16Function::Sub ? Float16::Function::Sub :
                        fn == Half16Function::SubReverse ? Float16::Function::SubReverse :
                        fn == Half16Function::Mul ? Float16::Function::Mul :
                        fn == Half16Function::Min ? Float16::Function::Min : Float16::Function::Max;
                    if (!Float16::Admissible(function, operands[0], operands[1], mode))
                        return Status::UndefinedInput;
                    result = Float16::Evaluate(function, operands[0], operands[1], mode);
                }
                if (clamp)
                    result = result & Float16::Sign ? 0 : std::min(result, 0x3c00u);
            } else {
                const auto key = [](Word half) {
                    return half & Float16::Sign ? half ^ 65535u : half | Float16::Sign;
                };
                // Sort three values by their IEEE signed ordering. Flush
                // the result once, after comparison, not between operands.
                if (key(operands[1]) < key(operands[0])) std::swap(operands[0], operands[1]);
                if (key(operands[2]) < key(operands[1])) std::swap(operands[1], operands[2]);
                if (key(operands[1]) < key(operands[0])) std::swap(operands[0], operands[1]);
                result = operands[fn == Half16Function::Min3 ? 0 :
                                  fn == Half16Function::Med3 ? 1 : 2];
                result = Float16::Flush(result, mode & 8u);
                if (clamp)
                    result = result & Float16::Sign ? 0 : std::min(result, 0x3c00u);
            }
            const Word mask = 65535u << destination_shift;
            values[lane] = (s.vgpr[i.dst][lane] & ~mask) | (result << destination_shift);
        }
        for (Word lane = 0; lane < Width; ++lane)
            if (active & LaneBit(lane))
                s.SetVector(i.dst, lane, values[lane]);
        return next();
    }
    case Op::PackedInteger16Alu: {
        const Word flags = Word(i.imm);
        const auto fn = static_cast<PackedInteger16>(flags & 15u);
        const Word count = PackedIntegerTernary(fn) ? 3u : 2u;
        const bool clamp = (flags & (1u << 16)) != 0;
        const std::array source{i.a, i.b, Word(i.imm >> 32)};
        if (flags >= (1u << 17) || fn > PackedInteger16::MinU || !vr(i.dst) ||
            (count == 2 && (source[2] || (flags & ((3u << 8) | (1u << 12) | (1u << 15))))) ||
            (clamp && PackedIntegerShift(fn)))
            return Status::InvalidProgram;
        std::array<OperandKind, 3> kinds{};
        for (Word k = 0; k < count; ++k) {
            kinds[k] = static_cast<OperandKind>((flags >> (4 + 2*k)) & 3u);
            if (kinds[k] == OperandKind::MaskWord || !OperandValid(kinds[k], source[k]))
                return Status::InvalidProgram;
        }
        if (!active) return next();
        for (Word k = 0; k < count; ++k)
            if (!OperandDefined(s, kinds[k], source[k], active))
                return Status::UndefinedInput;
        std::array<Word, Width> values{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane))) continue;
            for (Word half = 0; half < 2; ++half) {
                std::array<Word, 3> input{};
                for (Word k = 0; k < count; ++k) {
                    const Word selector = (flags >> (10 + 3*half + k)) & 1u;
                    input[k] = (ReadOperand(s, kinds[k], source[k], lane) >> (16*selector)) & 65535u;
                }
                if (!PackedIntegerAdmissible(fn, input[0], input[1], clamp))
                    return Status::UndefinedInput;
                values[lane] |= EvalPackedInteger16(fn, input[0], input[1], input[2], clamp) << (16*half);
            }
        }
        for (Word lane = 0; lane < Width; ++lane)
            if (active & LaneBit(lane)) s.SetVector(i.dst, lane, values[lane]);
        return next();
    }
    case Op::PackedFloat16Alu: {
        const Word flags = static_cast<Word>(i.imm);
        const auto function = static_cast<Float16::Function>(flags & 7u);
        const Word mode = (flags >> 3) & 15u;
        const bool fused = function == Float16::Function::Fused;
        const Word count = fused ? 3 : 2;
        const std::array source{i.a, i.b, static_cast<Word>(i.imm >> 32)};
        if (flags >= (1u << 26) || !vr(i.dst) || function > Float16::Function::Fused ||
            (!fused && source[2]))
            return Status::InvalidProgram;
        std::array<OperandKind, 3> kinds{};
        for (Word k = 0; k < count; ++k) {
            kinds[k] = static_cast<OperandKind>((flags >> (7 + 2 * k)) & 3u);
            if (kinds[k] == OperandKind::MaskWord || !OperandValid(kinds[k], source[k]))
                return Status::InvalidProgram;
        }
        if (!active)
            return next();
        for (Word k = 0; k < count; ++k) {
            if (!OperandDefined(s, kinds[k], source[k], active))
                return Status::UndefinedInput;
        }
        std::array<Word, Width> values{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            for (Word half = 0; half < 2; ++half) {
                std::array<Word, 3> operands{};
                for (Word k = 0; k < count; ++k) {
                    const Word selector = (flags >> (13 + half * 3 + k)) & 1u;
                    const Word sign = (flags >> (19 + half * 3 + k)) & 1u;
                    const Word input = ReadOperand(s, kinds[k], source[k], lane);
                    operands[k] = ((input >> (16 * selector)) & 0xffffu) ^ (sign << 15);
                }
                if (!Float16::Admissible(function, operands[0], operands[1], mode, operands[2]))
                    return Status::UndefinedInput;
                Word result = Float16::Evaluate(function, operands[0], operands[1], mode, operands[2]);
                if (flags & (1u << 25))
                    result = result & Float16::Sign ? 0 : std::min(result, 0x3c00u);
                values[lane] |= result << (16 * half);
            }
        }
        for (Word lane = 0; lane < Width; ++lane)
            if (active & LaneBit(lane))
                s.SetVector(i.dst, lane, values[lane]);
        return next();
    }
    case Op::FloatCompare:
    case Op::FloatAlu:
    case Op::ScalarAlu:
    case Op::VectorAlu:
    case Op::ScalarCompare:
    case Op::VectorCompare: {
        const bool fp_compare = i.op == Op::FloatCompare;
        const bool fp16_compare = fp_compare && (i.imm & Float16CompareFlag);
        const bool floating = i.op == Op::FloatAlu || fp_compare;
        const bool vector = floating || i.op == Op::VectorAlu || i.op == Op::VectorCompare;
        const bool compare = fp_compare || i.op == Op::ScalarCompare || i.op == Op::VectorCompare;
        const auto function = static_cast<AluFunction>(i.imm & 255u);
        const bool quad_mask = i.op == Op::ScalarAlu &&
            (function == AluFunction::WholeQuadMask || function == AluFunction::QuadMask);
        const bool valid_alu =
            function <= (vector ? AluFunction::MaskCountHi : AluFunction::Ff0) ||
            (vector
                 ? (function == AluFunction::PackU16 || function == AluFunction::PackS16 ||
                    function == AluFunction::MulHigh24U || function == AluFunction::MulHigh24S)
                 : ((function >= AluFunction::SignExtend8 && function <= AluFunction::ConditionalMove) ||
                    function == AluFunction::QuadMask));
        const auto ka = static_cast<OperandKind>((i.imm >> 8) & 3);
        const auto kb = static_cast<OperandKind>((i.imm >> 10) & 3);
        const Word selectors = static_cast<Word>(i.imm >> 32);
        const bool dpp_compare = (i.op == Op::VectorCompare || fp_compare) &&
                                 (selectors & DppCompareFlag);
        const bool dpp_compare16 = dpp_compare && (selectors & DppCompare16Flag);
        const bool sdwa_compare = selectors != 0 && i.op != Op::FloatAlu && !dpp_compare;
        const Word dpp_control = selectors & DppCompareControlMask;
        const Word compare_modifiers = dpp_compare
                                           ? (selectors >> DppCompareModifiersShift) & 15u
                                           : selectors;
        const bool dpp_fetch_inactive = (selectors & DppCompareFetchInactive) != 0;
        const Word dpp_compare_selectors = DppCompareFlag | DppCompareControlMask |
                                           (15u << DppCompareModifiersShift) |
                                           DppCompareFetchInactive | DppCompare16Flag |
                                           DppCompare16Src0High | DppCompare16Src1High;
        const Word fp_compare_controls =
            15u | (fp16_compare ? Float16CompareSrc0High | Float16CompareSrc1High : 0u);
        const bool invalid_selectors =
            fp_compare ? (selectors & ~fp_compare_controls) != SdwaCompareFlag
                       : dpp_compare ? false : i.op != Op::VectorCompare || (selectors >> 8) != 1u ||
                             (selectors & 7u) > 6 || ((selectors >> 3) & 7u) > 6;
        if ((static_cast<Word>(i.imm) & ~(fp16_compare ? Float16CompareFlag : 0u)) >=
                (floating ? 65536u : 4096u) ||
            (i.op == Op::FloatAlu &&
             !Float32::ValidModifiers(static_cast<Float32::Function>(i.imm & 255u), selectors)) ||
            (dpp_compare && ((fp16_compare && !dpp_compare16) ||
                             (dpp_compare16 && fp_compare && !fp16_compare) || i.dst != 0 ||
                             !ValidDppControl(dpp_control) ||
                             ka != OperandKind::Vector || kb != OperandKind::Vector ||
                             (selectors & ~dpp_compare_selectors) != 0u ||
                             (dpp_compare16 && !fp_compare ? compare_modifiers != 0u
                                                           : compare_modifiers >
                                                                 (fp_compare ? 15u : 0u)) ||
                             (!dpp_compare16 &&
                              (selectors & (DppCompare16Src0High | DppCompare16Src1High)) != 0u))) ||
            (sdwa_compare && (invalid_selectors ||
                              (i.dst && (!(i.dst & 1u) || i.dst >= OrdinaryScalarRegisters)))) ||
            (floating ? static_cast<unsigned>(function) >
                            (fp_compare ? 31u : static_cast<Word>(Float32::Function::PackSnorm16))
                      : (!compare && !valid_alu)) ||
            (compare && (i.imm & 224u)) || (!vector && compare && (i.imm & 16u)) ||
            (quad_mask && (i.b != 0 || kb != OperandKind::Immediate)) ||
            (!compare && (vector ? !vr(i.dst) : i.dst >= (quad_mask ? 133u : ScalarRegisters))))
            return Status::InvalidProgram;
        const auto validate = [&](OperandKind k, Word operand) {
            switch (k) {
            case OperandKind::Immediate:
                return true;
            case OperandKind::Scalar:
                return sr(operand);
            case OperandKind::Vector:
                return vector && vr(operand);
            case OperandKind::MaskWord:
                return operand < 8;
            }
            return false;
        };
        if (!validate(ka, i.a) || !validate(kb, i.b))
            return Status::InvalidProgram;
        const auto defined = [&](OperandKind k, Word operand, Mask lanes) {
            switch (k) {
            case OperandKind::Immediate:
                return true;
            case OperandKind::Scalar:
                return sd(operand);
            case OperandKind::Vector:
                return vd(operand, lanes);
            case OperandKind::MaskWord:
                return SpecialDefined(s, operand);
            }
            return false;
        };
        const auto read = [&](OperandKind k, Word operand, unsigned lane) -> Word {
            switch (k) {
            case OperandKind::Immediate:
                return operand;
            case OperandKind::Scalar:
                return s.sgpr[operand];
            case OperandKind::Vector:
                return s.vgpr[operand][lane];
            case OperandKind::MaskWord:
                return ReadSpecial(s, operand);
            }
            return 0;
        };
        const auto compare_lhs = [&](Word lane) -> std::optional<Word> {
            if (!dpp_compare)
                return read(ka, i.a, lane);
            const Word source = DppSource(dpp_control, lane);
            if (source >= Width || !(s.valid & LaneBit(source)) ||
                (!dpp_fetch_inactive && !(active & LaneBit(source))))
                return 0u;
            if (!vd(i.a, LaneBit(source)))
                return std::nullopt;
            return s.vgpr[i.a][source];
        };
        if (i.op == Op::ScalarAlu && function == AluFunction::ConditionalMove) {
            if (kb != OperandKind::Immediate || i.b)
                return Status::InvalidProgram;
            if (!s.scc_defined)
                return Status::UndefinedInput;
            if (!s.scc)
                return next();
            if (!defined(ka, i.a, active))
                return Status::UndefinedInput;
            WriteScalarWord(s,i.dst,read(ka,i.a,0));
            return next();
        }
        const bool needs_flag = !floating && !compare &&
                                (function == AluFunction::AddC || function == AluFunction::SubB ||
                                 function == AluFunction::Select);
        if ((!vector || active) &&
            ((!dpp_compare && !defined(ka, i.a, active)) || !defined(kb, i.b, active) ||
             (needs_flag && (vector ? !VccDefinedForLanes(s, active) : !s.scc_defined)))) {
            return Status::UndefinedInput;
        }
        if (!vector) {
            const auto a = read(ka, i.a, 0), b = read(kb, i.b, 0);
            if (compare) {
                s.scc = EvalCompare(i.imm & 7u, (i.imm & 8u) != 0, a, b);
                s.scc_defined = true;
            } else {
                const auto result = EvalAlu(function, a, b, s.scc, false);
                WriteScalarWord(s, i.dst, result.value);
                if (result.writes_condition) {
                    s.scc = result.condition;
                    s.scc_defined = true;
                }
            }
            return next();
        }
        if (fp_compare) {
            Mask predicate = 0;
            const Word mode = (i.imm >> 12) & 15u;
            const auto input = [&](Word bits, Word modifier, Word high_flag) {
                if (fp16_compare) {
                    const bool high = dpp_compare && dpp_compare16
                        ? (selectors & (high_flag == Float16CompareSrc0High
                                             ? DppCompare16Src0High
                                             : DppCompare16Src1High)) != 0
                        : (selectors & high_flag) != 0;
                    const Word shift = high ? 16u : 0u;
                    return ModifierInput(
                        Float16::ToFloatBits(Float16::Flush((bits >> shift) & 65535u, mode & 4u)),
                        modifier);
                }
                return Float32::FlushInput(ModifierInput(bits, modifier), mode);
            };
            for (Word lane = 0; lane < Width; ++lane) {
                if (!(active & LaneBit(lane)))
                    continue;
                const auto lhs = compare_lhs(lane);
                if (!lhs)
                    return Status::UndefinedInput;
                const Word a = input(*lhs, compare_modifiers & 3u, Float16CompareSrc0High);
                const Word b = input(read(kb, i.b, lane), (compare_modifiers >> 2) & 3u,
                                     Float16CompareSrc1High);
                const auto nan = [](Word x) { return (x & 0x7fffffffu) > 0x7f800000u; };
                Word relation;
                if (nan(a) || nan(b))
                    relation = 8;
                else if (a == b || ((a | b) & 0x7fffffffu) == 0)
                    relation = 2;
                else {
                    const Word ka = a & 0x80000000u ? ~a : a ^ 0x80000000u;
                    const Word kb = b & 0x80000000u ? ~b : b ^ 0x80000000u;
                    relation = ka < kb ? 1 : 4;
                }
                if (i.imm & relation)
                    predicate |= LaneBit(lane);
            }
            if (sdwa_compare && i.dst) {
                s.SetScalar(i.dst - 1, static_cast<Word>(predicate));
                s.SetScalar(i.dst, static_cast<Word>(predicate >> 32));
            } else {
                s.vcc = predicate;
                s.vcc_defined = 3;
            }
            if (i.imm & 16u)
                s.exec = predicate;
            return next();
        }
        if (floating) {
            const auto f = static_cast<Float32::Function>(i.imm & 255u);
            const Word mode = static_cast<Word>(i.imm >> 12) & 15u;
            const auto lhs = [&](Word lane) {
                return Float32::ModifyInput(read(ka, i.a, lane), selectors & 3u);
            };
            const auto rhs = [&](Word lane) {
                return Float32::ModifyInput(read(kb, i.b, lane), (selectors >> 2) & 3u);
            };
            for (unsigned lane = 0; lane < Width; ++lane) {
                if ((active & LaneBit(lane)) &&
                    !Float32::ValidOperands(f, lhs(lane), rhs(lane), mode))
                    return Status::UndefinedInput;
            }
            for (unsigned lane = 0; lane < Width; ++lane) {
                if (active & LaneBit(lane)) {
                    const auto value = Float32::Evaluate(f, lhs(lane), rhs(lane), mode);
                    s.SetVector(i.dst, lane, Float32::ModifyOutput(value, selectors >> 4, mode));
                }
            }
            return next();
        }
        Mask predicate = 0;
        bool write_vcc = compare || function == AluFunction::AddU ||
                         function == AluFunction::SubU || function == AluFunction::AddC ||
                         function == AluFunction::SubB;
        for (unsigned lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const auto a = read(ka, i.a, lane);
            const auto b = read(kb, i.b, lane);
            if (compare) {
                const auto a = compare_lhs(lane);
                if (!a)
                    return Status::UndefinedInput;
                const Word lhs = sdwa_compare ? SdwaRead(*a, selectors & 7u, selectors & 64u) : *a;
                Word rhs =
                    sdwa_compare ? SdwaRead(b, (selectors >> 3) & 7u, selectors & 128u) : b;
                const Word compare_lhs = dpp_compare16
                    ? DppCompare16Input(lhs, (selectors & DppCompare16Src0High) != 0,
                                        (i.imm & 8u) != 0)
                    : lhs;
                if (dpp_compare16)
                    rhs = DppCompare16Input(rhs, (selectors & DppCompare16Src1High) != 0,
                                            (i.imm & 8u) != 0);
                if (EvalCompare(i.imm & 7u, (i.imm & 8u) != 0, compare_lhs, rhs))
                    predicate |= LaneBit(lane);
            } else {
                const auto result =
                    EvalAlu(function, a, b, (s.vcc & LaneBit(lane)) != 0, true, lane);
                s.SetVector(i.dst, lane, result.value);
                if (write_vcc && result.condition)
                    predicate |= LaneBit(lane);
            }
        }
        if (sdwa_compare && i.dst) {
            s.SetScalar(i.dst - 1, static_cast<Word>(predicate));
            s.SetScalar(i.dst, static_cast<Word>(predicate >> 32));
        } else if (write_vcc) {
            s.vcc = predicate;
            s.vcc_defined = 3;
        }
        if (compare && (i.imm & 16u))
            s.exec = predicate;
        return next();
    }
    case Op::SdwaAlu: {
        const auto fn=static_cast<ModifierFunction>((i.imm&31u)|((i.imm>>25u)&96u));
        const auto ka=static_cast<OperandKind>((i.imm>>5)&3u),
                   kb=static_cast<OperandKind>((i.imm>>7)&3u);
        const Word s0=(i.imm>>9)&7u,s1=(i.imm>>12)&7u,
                   ds=(i.imm>>15)&7u,unused=(i.imm>>20)&3u;
        const Word mode = (i.imm >> 22) & 15u, mod0 = (i.imm >> 26) & 3u,
                   mod1 = (i.imm >> 28) & 3u;
        const Word output = i.imm >> 32;
        const bool sx=(i.imm&(1u<<18))!=0,sy=(i.imm&(1u<<19))!=0;
        const bool unary=ModifierUnary(fn),preserve=unused==2&&ds!=6;
        const bool accumulate = fn == ModifierFunction::MultiplyAccumulate;
        const bool half_arithmetic=ModifierHalfArithmetic(fn);
        const bool half_unary=ModifierHalfUnary(fn);
        const bool half_ldexp=ModifierHalfLdexp(fn);
        const bool floating = ModifierFloat(fn) || half_arithmetic || half_unary || half_ldexp || accumulate;
        const bool conditional_select = fn == ModifierFunction::ConditionalSelect;
        const bool reads_vcc = ModifierReadsVcc(fn);
        const bool writes_vcc = ModifierWritesVcc(fn);
        const bool conversion = ModifierIntToFloat(fn);
        const bool ldexp = fn == ModifierFunction::LdexpF32;
        const bool valid_half_arithmetic_selection=(s0==4||s0==5)&&(s1==4||s1==5)&&
                                                  (ds==4||ds==5)&&unused==2&&!sx&&!sy;
        const bool valid_half_selection=(s0==4||s0==5)&&(ds==4||ds==5)&&
                                        unused==2&&s1==6&&!sx&&!sy;
        const bool valid_half_ldexp_selection=(s0==4||s0==5)&&(s1==4||s1==5)&&
                                              (ds==4||ds==5)&&unused==2&&!sx&&!sy;
        const bool bad_float_selection = half_unary
            ? !valid_half_selection
            : half_arithmetic
            ? !valid_half_arithmetic_selection
            : half_ldexp
            ? !valid_half_ldexp_selection
            : conversion
            ? s0 == 6 || ds != 6 || mod0 || output ||
              (fn == ModifierFunction::UnsignedToF32 && sx)
            : !ValidSdwaFloatSelection(fn, s0, ds) ||
              (ldexp ? (s1 > 6 || sx || mod1 != 0) : (s1 != 6 || sx || sy)) ||
              (ModifierHalfConversion(fn) && output);
        if(output > 7 || !ValidModifier(fn)||!vr(i.dst)||
           s0>6||s1>6||ds>6||unused>2||!OperandValid(ka,i.a)||!OperandValid(kb,i.b)||
           (floating ? bad_float_selection : mode || mod0 || mod1 || output) ||
           !ModifierOutputValid(fn, output) || !ModifierInputValid(fn, mod0, mod1) ||
           (unary&&(i.b||kb!=OperandKind::Immediate||s1!=6||sy)))return Status::InvalidProgram;
        if(!active)return next();
        if((conditional_select||reads_vcc)&&!VccDefinedForLanes(s,active))
            return Status::UndefinedInput;
        if(!OperandDefined(s,ka,i.a,active)||
           (!unary&&!OperandDefined(s,kb,i.b,active))||
           ((preserve || accumulate)&&!vd(i.dst,active)))return Status::UndefinedInput;
        std::array<Word, Width> values{};
        Mask predicate = 0;
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Word selected = SdwaRead(ReadOperand(s, ka, i.a, lane), s0, sx);
            const Word x = (half_arithmetic||half_unary||half_ldexp) ? ModifierInput16(selected,mod0) :
                           fn == ModifierFunction::HalfToF32
                               ? ModifierInput(selected << 16, mod0) >> 16
                               : ModifierInput(selected, mod0);
            const Word y = unary ? 0 : half_arithmetic
                ? ModifierInput16(SdwaRead(ReadOperand(s,kb,i.b,lane),s1,sy),mod1)
                : half_ldexp
                ? SdwaRead(ReadOperand(s, kb, i.b, lane), s1, sy) & 0xffffu
                : ModifierInput(SdwaRead(ReadOperand(s, kb, i.b, lane), s1, sy), mod1);
            if (accumulate) {
                const Word old = s.vgpr[i.dst][lane];
                if (!Float32::ValidTernary(Float32::Ternary::MultiplyAdd, x, y, old, mode))
                    return Status::UndefinedInput;
                values[lane] = Float32::ModifyOutput(
                    Float32::EvaluateTernary(Float32::Ternary::MultiplyAdd, x, y, old, mode),
                    output, mode);
                continue;
            }
            if (half_arithmetic) {
                const auto half_fn=ModifierHalfFunction(fn);
                if(!Float16::Admissible(half_fn,x,y,mode))return Status::UndefinedInput;
                Word value=Float16::Evaluate(half_fn,x,y,mode);
                if(output==4)value=value&Float16::Sign?0:std::min(value,0x3c00u);
                values[lane]=SdwaWrite(preserve?s.vgpr[i.dst][lane]:0,value,ds,unused);
                continue;
            }
            if (half_unary) {
                const auto half_fn=fn==ModifierFunction::HalfReciprocal?
                    Float16::UnaryFunction::Reciprocal:Float16::UnaryFunction::Sqrt;
                if(!Float16::UnaryAdmissible(half_fn,x,mode))return Status::UndefinedInput;
                Word value=Float16::EvaluateUnary(half_fn,x,mode);
                if(output==4)value=value&Float16::Sign?0:std::min(value,0x3c00u);
                values[lane]=SdwaWrite(preserve?s.vgpr[i.dst][lane]:0,value,ds,unused);
                continue;
            }
            if (half_ldexp) {
                if((x&0x7fffu)>Float16::Infinity)return Status::UndefinedInput;
                Word value=Float16::Ldexp(x,y,mode);
                if(output==4)value=value&Float16::Sign?0:std::min(value,0x3c00u);
                values[lane]=SdwaWrite(preserve?s.vgpr[i.dst][lane]:0,value,ds,unused);
                continue;
            }
            if (floating && !ModifierOperandsValid(fn, x, y, mode))
                return Status::UndefinedInput;
            const Word old = preserve ? s.vgpr[i.dst][lane] : 0;
            const auto result = EvalModifierResult(fn, x, y, mode, lane,
                                                   (s.vcc & LaneBit(lane)) != 0);
            const Word value = floating ? Float32::ModifyOutput(result.value, output, mode)
                                        : result.value;
            values[lane] = SdwaWrite(old, value, ds, unused);
            if (writes_vcc && result.condition)
                predicate |= LaneBit(lane);
        }
        for (Word lane = 0; lane < Width; ++lane)
            if (active & LaneBit(lane))
                s.SetVector(i.dst, lane, values[lane]);
        if (writes_vcc) {
            s.vcc = predicate;
            s.vcc_defined = 3;
        }
        return next();
    }
    case Op::DppAlu: {
        const Word ctrl=Word(i.imm)&511u,rows=(Word(i.imm)>>10)&15u,
            banks=(Word(i.imm)>>14)&15u,mode=(Word(i.imm)>>23)&15u;
        const bool bound=(i.imm&512u)!=0;
        const bool fetch_inactive=(i.imm&(Mask{1}<<31))!=0;
        const auto fn=static_cast<ModifierFunction>(((i.imm>>18)&31u)|
                                                     (((i.imm>>32)&3u)<<5));
        const Word mod0=Word(i.imm>>27)&3u,mod1=Word(i.imm>>29)&3u;
        const Word output=Word(i.imm>>34)&7u;
        const bool unary=ModifierUnary(fn),accumulate=fn==ModifierFunction::MultiplyAccumulate,
                       half_arithmetic=ModifierHalfArithmetic(fn),
                       half_unary=ModifierHalfUnary(fn),
                       half_ldexp=ModifierHalfLdexp(fn),
                       floating=ModifierFloat(fn)||half_arithmetic||half_unary||half_ldexp||accumulate;
        const bool conditional_select=fn==ModifierFunction::ConditionalSelect;
        const bool reads_vcc=ModifierReadsVcc(fn),writes_vcc=ModifierWritesVcc(fn);
        if((i.imm>>37)!=0||!ValidDppControl(ctrl)||!ValidModifier(fn)||
           !vr(i.dst)||!vr(i.a)||(unary?i.b!=0:!vr(i.b))||
           (writes_vcc&&(!bound||rows!=15u||banks!=15u))||
           !ModifierOutputValid(fn,output)||!ModifierInputValid(fn,mod0,mod1)||
           (fn==ModifierFunction::LdexpF32&&mod1!=0)||
           (!floating&&(mode||mod0||mod1)))return Status::InvalidProgram;
        if(!active)return next();
        std::array<Word,Width> values{};
        Mask writes=0,predicate=0;
        for(Word lane=0;lane<Width;++lane){
            if(!(active&LaneBit(lane))||!(rows&(1u<<(lane/16)))||
               !(banks&(1u<<((lane%16)/4))))continue;
            const Word source=DppSource(ctrl,lane);
            const bool source_valid=source<Width&&(s.valid&LaneBit(source));
            const bool available=source_valid&&(fetch_inactive||(active&LaneBit(source)));
            if(!available&&!bound)continue;
            if((conditional_select||reads_vcc)&&!VccDefinedForLanes(s,LaneBit(lane)))
                return Status::UndefinedInput;
            if((available&&!vd(i.a,LaneBit(source)))||
               (!unary&&!vd(i.b,LaneBit(lane)))||
               ((accumulate||half_arithmetic||half_unary||half_ldexp)&&!vd(i.dst,LaneBit(lane))))
                return Status::UndefinedInput;
            const Word raw_x=available?s.vgpr[i.a][source]:0;
            const Word raw_y=unary?0:s.vgpr[i.b][lane];
            const Word x=(half_arithmetic||half_unary||half_ldexp||
                          fn==ModifierFunction::HalfToF32)
                             ?ModifierInput16(raw_x,mod0):ModifierInput(raw_x,mod0);
            const Word y=half_arithmetic?ModifierInput16(raw_y,mod1):
                         half_ldexp?raw_y&0xffffu:ModifierInput(raw_y,mod1);
            if(accumulate){
                const Word old=s.vgpr[i.dst][lane];
                if(!Float32::ValidTernary(Float32::Ternary::MultiplyAdd,x,y,old,mode))
                    return Status::UndefinedInput;
                values[lane]=Float32::ModifyOutput(
                    Float32::EvaluateTernary(Float32::Ternary::MultiplyAdd,x,y,old,mode),
                    output,mode);
            } else if(half_arithmetic){
                const auto half_fn=ModifierHalfFunction(fn);
                if(!Float16::Admissible(half_fn,x,y,mode))return Status::UndefinedInput;
                Word value=Float16::Evaluate(half_fn,x,y,mode);
                if(output==4)value=value&Float16::Sign?0:std::min(value,0x3c00u);
                values[lane]=(s.vgpr[i.dst][lane]&0xffff0000u)|value;
            } else if(half_unary){
                const auto half_fn=fn==ModifierFunction::HalfReciprocal?
                    Float16::UnaryFunction::Reciprocal:Float16::UnaryFunction::Sqrt;
                if(!Float16::UnaryAdmissible(half_fn,x,mode))return Status::UndefinedInput;
                Word value=Float16::EvaluateUnary(half_fn,x,mode);
                if(output==4)value=value&Float16::Sign?0:std::min(value,0x3c00u);
                values[lane]=(s.vgpr[i.dst][lane]&0xffff0000u)|value;
            } else if(half_ldexp){
                if((x&0x7fffu)>Float16::Infinity)return Status::UndefinedInput;
                Word value=Float16::Ldexp(x,y,mode);
                if(output==4)value=value&Float16::Sign?0:std::min(value,0x3c00u);
                values[lane]=(s.vgpr[i.dst][lane]&0xffff0000u)|value;
            } else {
                if(ModifierFloat(fn)&&!ModifierOperandsValid(fn,x,y,mode))
                    return Status::UndefinedInput;
                const auto result=EvalModifierResult(fn,x,y,mode,lane,
                                                      (s.vcc&LaneBit(lane))!=0);
                values[lane]=floating?Float32::ModifyOutput(result.value,output,mode):result.value;
                if(writes_vcc&&result.condition)predicate|=LaneBit(lane);
            }
            writes|=LaneBit(lane);
        }
        // Snapshot every source before writing any destination (including aliases).
        for(Word lane=0;lane<Width;++lane)if(writes&LaneBit(lane))
            s.SetVector(i.dst,lane,values[lane]);
        if(writes_vcc){s.vcc=predicate;s.vcc_defined=3;}
        return next();
    }
    case Op::Float64Divide:
    case Op::Float64Fma: {
        const bool division=i.op==Op::Float64Divide;
        using Fn=Float64::DivisionFunction;
        const Word third=Word(i.imm),control=Word(i.imm>>32);
        const auto fn=static_cast<Fn>(division ? (control >> 7) & 3u : 0u);
        const Word modifiers = division ? 0u : control >> 7;
        const Word output = division ? control >> 16 : 0u;
        const bool av=(control&1u)!=0,bv=(control&2u)!=0,cv=(control&4u)!=0;
        const auto valid_pair=[](Word token,bool vector){return WideOperandValid(token,vector);};
        if((division?(fn>Fn::Fixup || (control&0xfe00u) || !VectorMaskTokenValid(output) ||
                     (fn!=Fn::Scale && output)):modifiers>511u)||i.dst>=VectorRegisters-1||
           !valid_pair(i.a,av)||!valid_pair(i.b,bv)||!valid_pair(third,cv))
            return Status::InvalidProgram;
        if(!active){
            if(division&&fn==Fn::Scale){
                if (output) {
            s.SetScalar(output - 1, Word(Mask{0}));
            s.SetScalar(output, Word(Mask{0} >> 32));
        } else {
            s.vcc = Mask{0}; s.vcc_defined = 3;
        }
            }
            return next();
        }
        const auto defined=[&](Word token,bool vector){return WideOperandDefined(s,token,vector,active);};
        if(!defined(i.a,av)||!defined(i.b,bv)||!defined(third,cv)||
           (division&&fn==Fn::Fmas&&!VccDefinedForLanes(s,active)))
            return Status::UndefinedInput;
        const auto read=[&](Word token,bool vector,Word lane){return ReadWideOperand(s,token,vector,lane);};
        const Word mode = (control >> 3) & 15u;
        std::array<Mask, Width> values{};
        Mask scale_flags = 0;
        for(Word lane=0;lane<Width;++lane)if(active&LaneBit(lane)){
            const Mask x = Float64::ModifyInput(read(i.a,av,lane), modifiers & 3u),
                       y = Float64::ModifyInput(read(i.b,bv,lane), (modifiers >> 2) & 3u),
                       z = Float64::ModifyInput(read(third,cv,lane), (modifiers >> 4) & 3u);
            if (division && fn == Fn::Scale) {
                const auto result = Float64::DivisionScale(x, y, z, mode);
                if (!result)
                    return Status::UndefinedInput;
                values[lane] = result->value;
                if (result->flag)
                    scale_flags |= LaneBit(lane);
                continue;
            }
            if (division && fn == Fn::Fixup) {
                const auto result = Float64::DivisionFixup(x, y, z, mode);
                if (!result)
                    return Status::UndefinedInput;
                values[lane] = *result;
                continue;
            }
            const bool scale_result = division && (s.vcc & LaneBit(lane));
            if (division ? (scale_result &&
                            (!Float64::Normal(x) || !Float64::Normal(y) || !Float64::Normal(z)))
                         : !Float64::FmaAdmissible(x, y, z, mode))
                return Status::UndefinedInput;
            if (!division) {
                values[lane] = Float64::ModifyOutput(Float64::Fma(x, y, z, mode),
                                                     modifiers >> 6, mode);
            } else {
                const int scale = scale_result
                                      ? ((z & ~Float64::Sign) >= (Float64::Bits{1023} << 52)
                                             ? 128
                                             : -128)
                                      : 0;
                values[lane] = Float64::Fma(x, y, z, mode | 4u, scale);
            }
        }
        for(Word lane=0;lane<Width;++lane)if(active&LaneBit(lane)){
            s.SetVector(i.dst, lane, Word(values[lane]));
            s.SetVector(i.dst + 1, lane, Word(values[lane] >> 32));
        }
        if (division && fn == Fn::Scale) {
            if (output) {
            s.SetScalar(output - 1, Word(scale_flags));
            s.SetScalar(output, Word(scale_flags >> 32));
        } else {
            s.vcc = scale_flags; s.vcc_defined = 3;
        }
        }
        return next();
    }
    case Op::Float64Convert: {
        using F=Float64::Conversion;
        const auto fn=static_cast<F>(i.imm&7u);
        const auto kind=static_cast<OperandKind>((i.imm>>3)&3u);
        const bool wide=Float64::WideSource(fn),out=Float64::WideResult(fn);
        const bool vector=kind==OperandKind::Vector;
        if(i.b||i.imm>=8192u||fn>F::F64ToF32||!vr(i.dst)||(out&&i.dst>=VectorRegisters-1)||
           (wide?(!(vector||kind==OperandKind::Scalar)||!WideOperandValid(i.a,vector)):
                  !OperandValid(kind,i.a)))return Status::InvalidProgram;
        if(!active)return next();
        if(wide?!WideOperandDefined(s,i.a,vector,active):!OperandDefined(s,kind,i.a,active))
            return Status::UndefinedInput;
        const auto read=[&](Word lane)->Mask {
            return wide?ReadWideOperand(s,i.a,vector,lane):ReadOperand(s,kind,i.a,lane);
        };
        for(Word lane=0;lane<Width;++lane)if(active&LaneBit(lane)){
            const Mask x=read(lane);
            if (!Float64::ConversionAdmissible(fn, x))
                return Status::UndefinedInput;
        }
        for(Word lane=0;lane<Width;++lane)if(active&LaneBit(lane)){
            const Mask x=Float64::Convert(fn,read(lane),Word(i.imm>>5)&15u,Word(i.imm>>9));
            s.SetVector(i.dst,lane,Word(x));
            if(out)s.SetVector(i.dst+1,lane,Word(x>>32));
        }
        return next();
    }
    case Op::Float64Alu: {
        const auto fn = Float64::DecodeFunction(i.imm);
        const bool binary = Float64::IsBinary(fn), av = (i.imm & 8u) != 0,
                   bv = (i.imm & 16u) != 0;
        const bool integer = Float64::IntegerOperand(fn), narrow = Float64::NarrowResult(fn);
        const auto kind = static_cast<OperandKind>((i.imm >> 10) & 3u);
        const Word modifiers = Word(i.imm >> 32);
        if ((Word(i.imm) & ~(integer ? 8191u : 5119u)) || fn > Float64::Function::ReciprocalSqrtClamp ||
            !Float64::ValidModifiers(fn, modifiers) ||
            i.dst >= VectorRegisters - Word(!narrow) || !WideOperandValid(i.a, av) ||
            (integer ? (bv || !OperandValid(kind, i.b))
                     : binary ? !WideOperandValid(i.b, bv) : (i.b || bv)))
            return Status::InvalidProgram;
        if (!active)
            return next();
        if (!WideOperandDefined(s, i.a, av, active) ||
            (integer ? !OperandDefined(s, kind, i.b, active)
                     : binary && !WideOperandDefined(s, i.b, bv, active)))
            return Status::UndefinedInput;
        const auto read_rhs = [&](Word lane) -> Mask {
            if (integer)
                return ReadOperand(s, kind, i.b, lane);
            return binary ? Float64::ModifyInput(ReadWideOperand(s, i.b, bv, lane),
                                                  (modifiers >> 2) & 3u) : 0;
        };
        const auto read_lhs = [&](Word lane) {
            return Float64::ModifyInput(ReadWideOperand(s, i.a, av, lane), modifiers & 3u);
        };
        const Word mode = (i.imm >> 5) & 15u;
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane))) continue;
            const Mask lhs = read_lhs(lane);
            const Mask rhs = read_rhs(lane);
            if (!Float64::AluAdmissible(fn, lhs, rhs, mode))
                return Status::UndefinedInput;
        }
        for(Word lane=0;lane<Width;++lane)if(active&LaneBit(lane)){
            const Mask result = Float64::Eval(fn, read_lhs(lane), read_rhs(lane), mode);
            const Mask value = narrow ? result : Float64::ModifyOutput(result, modifiers >> 4, mode);
            s.SetVector(i.dst, lane, static_cast<Word>(value));
            if (!narrow)
                s.SetVector(i.dst + 1, lane, static_cast<Word>(value >> 32));
        }
        return next();
    }
    case Op::Float64TrigPreop: {
        const Word mode = i.imm & 15u, output = (i.imm >> 4) & 7u,
                   modifier = (i.imm >> 8) & 3u;
        if (i.imm >= 1024u || i.dst >= VectorRegisters - 1 || i.b >= VectorRegisters ||
            !WideOperandValid(i.a, true))
            return Status::InvalidProgram;
        if (!active)
            return next();
        if (!WideOperandDefined(s, i.a, true, active) ||
            (s.vector_defined[i.b] & active) != active)
            return Status::UndefinedInput;
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Mask input = Float64::ModifyInput(ReadWideOperand(s, i.a, true, lane), modifier);
            const Word selector = s.vgpr[i.b][lane];
            const Mask value = Float64::TrigPreop(input, selector, mode, output);
            s.SetVector(i.dst, lane, static_cast<Word>(value));
            s.SetVector(i.dst + 1, lane, static_cast<Word>(value >> 32));
        }
        return next();
    }
    case Op::FloatClass: {
        const Word control=static_cast<Word>(i.imm),selectors=static_cast<Word>(i.imm>>32);
        const bool wide=(control&1u)!=0,update=(control&2u)!=0,av=(control&4u)!=0;
        const auto ka=static_cast<OperandKind>((control>>2)&3u),
                   kb=static_cast<OperandKind>((control>>4)&3u);
        const bool dpp=(selectors&DppCompareFlag)!=0;
        const Word dpp_control=selectors&DppCompareControlMask;
        const bool fetch_inactive=(selectors&DppCompareFetchInactive)!=0;
        const Word valid_dpp_selectors=DppCompareFlag|DppCompareControlMask|
                                       DppCompareFetchInactive;
        if(i.dst||control>=64u||(!dpp&&selectors!=0u)||
           (dpp&&((selectors&~valid_dpp_selectors)!=0u||!ValidDppControl(dpp_control)||
                  (wide&&!av)||(!wide&&ka!=OperandKind::Vector)||
                  kb!=OperandKind::Vector))||
           (wide&&(control&8u))||
           (wide?!WideOperandValid(i.a,av,false):!OperandValid(ka,i.a))||
           !OperandValid(kb,i.b))return Status::InvalidProgram;
        if(active&&((!dpp&&(wide?!WideOperandDefined(s,i.a,av,active):
                                    !OperandDefined(s,ka,i.a,active)))||
                    !OperandDefined(s,kb,i.b,active)))return Status::UndefinedInput;
        Mask predicate=0;
        for(Word lane=0;lane<Width;++lane)if(active&LaneBit(lane)){
            Mask x=wide?ReadWideOperand(s,i.a,av,lane):Mask{ReadOperand(s,ka,i.a,lane)};
            if(dpp){
                const Word source=DppSource(dpp_control,lane);
                if(source>=Width||!(s.valid&LaneBit(source))||
                   (!fetch_inactive&&!(active&LaneBit(source))))x=0;
                else if(wide){
                    if(!WideOperandDefined(s,i.a,av,LaneBit(source)))
                        return Status::UndefinedInput;
                    x=ReadWideOperand(s,i.a,av,source);
                }else{
                    if(!OperandDefined(s,OperandKind::Vector,i.a,LaneBit(source)))
                        return Status::UndefinedInput;
                    x=s.vgpr[i.a][source];
                }
            }
            const unsigned frac_bits=wide?52u:23u;
            const Mask exp_mask=wide?0x7ffu:0xffu;
            const bool neg=(x>>(wide?63u:31u))!=0;
            const Mask exp=(x>>frac_bits)&exp_mask,frac=x&((Mask{1}<<frac_bits)-1);
            const unsigned cls=exp==exp_mask?
                (frac?((frac&(Mask{1}<<(frac_bits-1)))?1u:0u):(neg?2u:9u)):
                exp?(neg?3u:8u):frac?(neg?4u:7u):(neg?5u:6u);
            if(ReadOperand(s,kb,i.b,lane)&(1u<<cls))predicate|=LaneBit(lane);
        }
        s.vcc=predicate;s.vcc_defined=3;
        if(update)s.exec=predicate;
        return next();
    }
    case Op::RelativeMove: {
        const bool vector=(i.imm&1u)!=0,source=(i.imm&2u)!=0,
                   dest=(i.imm&4u)!=0,pair=(i.imm&8u)!=0;
        const Word capacity = vector ? VectorRegisters : OrdinaryScalarRegisters;
        const Word limit = i.b ? i.b : capacity;
        const Word width = pair ? 2u : 1u;
        if(i.imm>=16u||limit>capacity||limit<width||(!source&&!dest)||(vector&&pair)||
           (!vector&&source&&dest)||i.dst>limit-width||i.a>limit-width||
           (pair&&((i.a|i.dst)&1u)))return Status::InvalidProgram;
        if(vector&&!active)return next();
        if(!s.m0_defined||(pair&&(s.m0&1u)))return Status::UndefinedInput;
        // Check before addition, including overflow and special SGPR ranges.
        if((source&&s.m0>limit-width-i.a)||(dest&&s.m0>limit-width-i.dst))
            return Status::UndefinedInput;
        const Word src=i.a+(source?s.m0:0u),dst=i.dst+(dest?s.m0:0u);
        if(vector){
            if(!vd(src,active))return Status::UndefinedInput;
            for(Word lane=0;lane<Width;++lane)if(active&LaneBit(lane))
                s.SetVector(dst,lane,s.vgpr[src][lane]);
        }else{
            if(!sd(src)||(pair&&!sd(src+1)))return Status::UndefinedInput;
            const Word lo=s.sgpr[src],hi=pair?s.sgpr[src+1]:0u;
            s.SetScalar(dst,lo);
            if(pair)s.SetScalar(dst+1,hi);
        }
        return next();
    }
    case Op::Vector64Shift: {
        const Word fn=i.imm&3u;
        const bool vector=(i.imm&4u)!=0;
        const auto kind=static_cast<OperandKind>((i.imm>>3)&3u);
        if(i.imm>=32u||fn>2||i.dst>=VectorRegisters-1||
           !WideOperandValid(i.a,vector,false)||!OperandValid(kind,i.b))
            return Status::InvalidProgram;
        if(!active)return next();
        if(!WideOperandDefined(s,i.a,vector,active)||!OperandDefined(s,kind,i.b,active))
            return Status::UndefinedInput;
        for(Word lane=0;lane<Width;++lane)if(active&LaneBit(lane)){
            const Mask x=ReadWideOperand(s,i.a,vector,lane);
            const Word n=ReadOperand(s,kind,i.b,lane)&63u;
            const Mask value=fn==0?x<<n:fn==1?x>>n:
                std::bit_cast<Mask>(std::bit_cast<std::int64_t>(x)>>n);
            s.SetVector(i.dst,lane,Word(value));
            s.SetVector(i.dst+1,lane,Word(value>>32));
        }
        return next();
    }
    case Op::Vector64Mad: {
        const Word third=Word(i.imm),control=Word(i.imm>>32);
        const auto ka=static_cast<OperandKind>(control&3u),
                   kb=static_cast<OperandKind>((control>>2)&3u);
        const bool cv=(control&16u)!=0,sign=(control&32u)!=0;
        const Word output = control >> 8;
        if((control&192u)||!VectorMaskTokenValid(output)||i.dst>=VectorRegisters-1||
           !OperandValid(ka,i.a)||!OperandValid(kb,i.b)||!WideOperandValid(third,cv,false))
            return Status::InvalidProgram;
        if(active&&(!OperandDefined(s,ka,i.a,active)||!OperandDefined(s,kb,i.b,active)||
                    !WideOperandDefined(s,third,cv,active)))return Status::UndefinedInput;
        Mask carry=0;
        for(Word lane=0;lane<Width;++lane)if(active&LaneBit(lane)){
            const Word x=ReadOperand(s,ka,i.a,lane),y=ReadOperand(s,kb,i.b,lane);
            const Mask p=sign?std::bit_cast<Mask>(std::int64_t(std::bit_cast<std::int32_t>(x))*
                                                std::int64_t(std::bit_cast<std::int32_t>(y))):
                              Mask{x}*y;
            const Mask z=ReadWideOperand(s,third,cv,lane),value=p+z;
            const bool overflow=sign?((~(p^z)&(p^value))>>63)!=0:value<p;
            if(overflow)carry|=LaneBit(lane);
            s.SetVector(i.dst,lane,Word(value));
            s.SetVector(i.dst+1,lane,Word(value>>32));
        }
        if (output) {
            s.SetScalar(output - 1, Word(carry));
            s.SetScalar(output, Word(carry >> 32));
        } else {
            s.vcc = carry; s.vcc_defined = 3;
        }
        return next();
    }
    case Op::Int64Compare: {
        const bool av=(i.imm&32u)!=0,bv=(i.imm&64u)!=0,sign=(i.imm&8u)!=0;
        if(!VectorMaskTokenValid(i.dst)||i.imm>=128u||!WideOperandValid(i.a,av,false)||!WideOperandValid(i.b,bv,false))
            return Status::InvalidProgram;
        if(active&&(!WideOperandDefined(s,i.a,av,active)||!WideOperandDefined(s,i.b,bv,active)))
            return Status::UndefinedInput;
        Mask predicate=0;
        for(Word lane=0;lane<Width;++lane)if(active&LaneBit(lane)){
            Mask x=ReadWideOperand(s,i.a,av,lane),y=ReadWideOperand(s,i.b,bv,lane);
            if(sign){x^=Mask{1}<<63;y^=Mask{1}<<63;}
            const Word relation=x<y?1u:x==y?2u:4u;
            if(i.imm&relation)predicate|=LaneBit(lane);
        }
        if (i.dst) {
            s.SetScalar(i.dst - 1, Word(predicate));
            s.SetScalar(i.dst, Word(predicate >> 32));
        } else {
            s.vcc = predicate; s.vcc_defined = 3;
        }
        if(i.imm&16u)s.exec=predicate;
        return next();
    }
    case Op::Float64Compare: {
        const Word control = Word(i.imm), selectors = Word(i.imm >> 32);
        const bool av = (control & 32u) != 0, bv = (control & 64u) != 0;
        const bool dpp = (selectors & DppCompareFlag) != 0;
        const Word dpp_control = selectors & DppCompareControlMask;
        const bool fetch_inactive = (selectors & DppCompareFetchInactive) != 0;
        constexpr Word valid_dpp_selectors = DppCompareFlag | DppCompareControlMask |
                                             DppCompareFetchInactive;
        const auto valid_pair=[](Word token,bool vector){return WideOperandValid(token,vector);};
        if (!VectorMaskTokenValid(i.dst) || control >= 2048u || !valid_pair(i.a, av) ||
            !valid_pair(i.b, bv) ||
            (dpp ? ((selectors & ~valid_dpp_selectors) != 0u || i.dst != 0u ||
                    !ValidDppControl(dpp_control) || !av || !bv)
                 : selectors != 0u))
            return Status::InvalidProgram;
        const auto defined=[&](Word token,bool vector){return WideOperandDefined(s,token,vector,active);};
        if (active && ((!dpp && !defined(i.a, av)) || !defined(i.b, bv)))
            return Status::UndefinedInput;
        const auto read=[&](Word token,bool vector,Word lane){return ReadWideOperand(s,token,vector,lane);};
        Mask predicate = 0;
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            Mask lhs = 0;
            if (!dpp)
                lhs = read(i.a, av, lane);
            if (dpp) {
                const Word source = DppSource(dpp_control, lane);
                const bool source_available = source < Width && (s.valid & LaneBit(source)) &&
                    (fetch_inactive || (active & LaneBit(source)));
                if (!source_available) {
                    lhs = 0;
                } else {
                    if (!WideOperandDefined(s, i.a, av, LaneBit(source)))
                        return Status::UndefinedInput;
                    lhs = read(i.a, av, source);
                }
            }
            if ((control & Float64Relation(lhs, read(i.b, bv, lane), (control >> 7) & 15u)) != 0)
                predicate |= LaneBit(lane);
        }
        if (i.dst) {
            s.SetScalar(i.dst - 1, Word(predicate));
            s.SetScalar(i.dst, Word(predicate >> 32));
        } else {
            s.vcc = predicate; s.vcc_defined = 3;
        }
        if (control & 16u)
            s.exec = predicate;
        return next();
    }
    case Op::ScalarBitCompare: {
        const bool wide = (i.imm & 2) != 0;
        const auto source = static_cast<OperandKind>((i.imm >> 8) & 3u);
        const auto index = static_cast<OperandKind>((i.imm >> 10) & 3u);
        const bool source_valid = wide ? source == OperandKind::Immediate && mask_source_valid(i.a)
                                       : source != OperandKind::Vector && OperandValid(source, i.a);
        if (i.dst || (i.imm & ~Mask{0xf03}) || !source_valid || index == OperandKind::Vector ||
            !OperandValid(index, i.b))
            return Status::InvalidProgram;
        const bool source_defined =
            wide ? mask_source_defined(i.a) : OperandDefined(s, source, i.a, active);
        if (!source_defined || !OperandDefined(s, index, i.b, active))
            return Status::UndefinedInput;
        const Word bit = ReadOperand(s, index, i.b, 0) & (wide ? 63u : 31u);
        const Mask value = wide ? read_mask_source(i.a) : ReadOperand(s, source, i.a, 0);
        s.scc = ((value >> bit) & 1) == (i.imm & 1);
        s.scc_defined = true;
        return next();
    }
    case Op::PairAlu: {
        const auto f = static_cast<PairFunction>(i.imm & 255u);
        const auto kind = static_cast<OperandKind>((i.imm >> 8) & 3u);
        const auto width_kind = static_cast<OperandKind>((i.imm >> 10) & 3u);
        const bool shift = f <= PairFunction::Sar;
        const bool extract = f == PairFunction::ExtractU || f == PairFunction::ExtractS;
        const bool bit_set = f == PairFunction::BitClear || f == PairFunction::BitSet;
        const bool binary = shift || extract;
        const bool make_mask = f == PairFunction::BitMask;
        const bool quad_mask = f == PairFunction::QuadMask;
        const bool writes_pair = binary || bit_set || make_mask || quad_mask || f == PairFunction::ReverseBits;
        const bool lhs_valid =
            make_mask ? width_kind != OperandKind::Vector && OperandValid(width_kind, i.a)
                      : mask_source_valid(i.a);
        if (i.imm >= (make_mask ? 4096u : 1024u) || f > PairFunction::QuadMask || !lhs_valid ||
            (quad_mask && (i.b != 0 || kind != OperandKind::Immediate)) ||
            (writes_pair ? !(sp(i.dst) || i.dst == 128 || i.dst == 129) : !sr(i.dst)) ||
            ((binary || bit_set || make_mask) && (kind == OperandKind::Vector || !OperandValid(kind, i.b))) ||
            (shift && kind == OperandKind::MaskWord && i.b >= 4)) {
            return Status::InvalidProgram;
        }
        const bool lhs_defined =
            make_mask ? OperandDefined(s, width_kind, i.a, active) : mask_source_defined(i.a);
        if (!lhs_defined || ((binary || bit_set || make_mask) && !OperandDefined(s, kind, i.b, active))) {
            return Status::UndefinedInput;
        }
        const Mask a = make_mask ? ReadOperand(s, width_kind, i.a, 0) : read_mask_source(i.a);
        if (writes_pair) {
            Mask value;
            if (make_mask) {
                value =
                    Bitfield::MakeMask<Mask>(static_cast<Word>(a), ReadOperand(s, kind, i.b, 0));
            } else if (bit_set) {
                const Mask bit = Mask{1} << (ReadOperand(s, kind, i.b, 0) & 63u);
                value = f == PairFunction::BitSet ? a | bit : a & ~bit;
            } else if (extract) {
                const Word control = ReadOperand(s, kind, i.b, 0);
                value = Bitfield::ScalarExtract64(a, control, f == PairFunction::ExtractS);
            } else if (shift) {
                const unsigned count = ReadOperand(s, kind, i.b, 0) & 63u;
                value = f == PairFunction::Shl ? a << count
                        : f == PairFunction::Shr
                            ? a >> count
                            : std::bit_cast<Mask>(std::bit_cast<std::int64_t>(a) >> count);
            } else if (quad_mask) {
                value = CompressQuadMask(static_cast<Word>(a)) |
                        (CompressQuadMask(static_cast<Word>(a >> 32)) << 8);
            } else {
                value = Mask{ReverseBits32(static_cast<Word>(a >> 32))} |
                        (Mask{ReverseBits32(static_cast<Word>(a))} << 32);
            }
            if (i.dst == 128) {
                s.vcc = value;
                s.vcc_defined = 3;
            } else if (i.dst == 129) {
                value &= s.valid;
                s.exec = value;
            } else {
                s.SetScalar(i.dst, static_cast<Word>(value));
                s.SetScalar(i.dst + 1, static_cast<Word>(value >> 32));
            }
            if (binary || quad_mask) {
                s.scc = value != 0;
                s.scc_defined = true;
            }
        } else {
            const bool count = f == PairFunction::Pop || f == PairFunction::PopZero;
            const Mask bits = f == PairFunction::PopZero || f == PairFunction::Ff0 ||
                              (f == PairFunction::SignedFlbit && (a >> 63)) ? ~a : a;
            const Word value = count   ? static_cast<Word>(std::popcount(bits))
                               : !bits ? ~Word{0}
                               : (f == PairFunction::Flbit || f == PairFunction::SignedFlbit)
                                   ? static_cast<Word>(std::countl_zero(bits))
                                   : static_cast<Word>(std::countr_zero(bits));
            s.SetScalar(i.dst, value);
            if (count) {
                s.scc = value != 0;
                s.scc_defined = true;
            }
        }
        return next();
    }
    case Op::MaskAlu: {
        const auto f = static_cast<MaskFunction>(i.imm);
        const bool save = i.imm >= 12 && i.imm <= 19;
        if (i.imm > 20 || !mask_source_valid(i.a) || !mask_source_valid(i.b) ||
            (f == MaskFunction::ConditionalMove && i.b != 130) ||
            (save ? !sp(i.dst) : !(sp(i.dst) || i.dst == 128 || i.dst == 129))) {
            return Status::InvalidProgram;
        }
        if (f == MaskFunction::ConditionalMove) {
            if (!s.scc_defined)
                return Status::UndefinedInput;
            if (!s.scc)
                return next();
        }
        if (!mask_source_defined(i.a) || !mask_source_defined(i.b) ||
            (f == MaskFunction::Select && !s.scc_defined))
            return Status::UndefinedInput;
        const Mask a = read_mask_source(i.a), b = save ? active : read_mask_source(i.b);
        Mask value{};
        switch (f) {
        case MaskFunction::Move:
        case MaskFunction::ConditionalMove:
            value = a;
            break;
        case MaskFunction::And:
        case MaskFunction::SaveAnd:
            value = a & b;
            break;
        case MaskFunction::Or:
        case MaskFunction::SaveOr:
            value = a | b;
            break;
        case MaskFunction::Xor:
        case MaskFunction::SaveXor:
            value = a ^ b;
            break;
        case MaskFunction::AndNot:
        case MaskFunction::SaveAndNot:
            value = a & ~b;
            break;
        case MaskFunction::OrNot:
        case MaskFunction::SaveOrNot:
            value = a | ~b;
            break;
        case MaskFunction::Nand:
        case MaskFunction::SaveNand:
            value = ~(a & b);
            break;
        case MaskFunction::Nor:
        case MaskFunction::SaveNor:
            value = ~(a | b);
            break;
        case MaskFunction::Xnor:
        case MaskFunction::SaveXnor:
            value = ~(a ^ b);
            break;
        case MaskFunction::Not:
            value = ~a;
            break;
        case MaskFunction::Wqm:
            value = ExpandQuadMask(static_cast<Word>(a)) |
                    (Mask{ExpandQuadMask(static_cast<Word>(a >> 32))} << 32);
            break;
        case MaskFunction::Select:
            value = s.scc ? a : b;
            break;
        }
        if (save || i.dst == 129)
            value &= s.valid;
        if (save) {
            s.SetScalar(i.dst, static_cast<Word>(active));
            s.SetScalar(i.dst + 1, static_cast<Word>(active >> 32));
            s.exec = value;
        } else if (i.dst == 128) {
            s.vcc = value;
            s.vcc_defined = 3;
        } else if (i.dst == 129) {
            s.exec = value;
        } else {
            s.SetScalar(i.dst, static_cast<Word>(value));
            s.SetScalar(i.dst + 1, static_cast<Word>(value >> 32));
        }
        if (f != MaskFunction::Move && f != MaskFunction::Select && f != MaskFunction::ConditionalMove) {
            s.scc = value != 0;
            s.scc_defined = true;
        }
        return next();
    }
    case Op::VShiftLeft: {
        // a = value VGPR, b = shift source kind (0 immediate, 1 scalar, 2 vector)
        if (!vr(i.dst) || !vr(i.a) || i.b > 2 || (i.b == 1 && i.imm >= ScalarRegisters) ||
            (i.b == 2 && i.imm >= VectorRegisters) || (i.b == 0 && i.imm > 0xffffffffu))
            return Status::InvalidProgram;
        if (!vd(i.a, active) || (active && i.b == 1 && !sd(static_cast<unsigned>(i.imm))) ||
            (i.b == 2 && !vd(static_cast<unsigned>(i.imm), active)))
            return Status::UndefinedInput;
        for (unsigned l = 0; l < Width; ++l) {
            if (!(active & LaneBit(l)))
                continue;
            const Word shift = i.b == 0   ? static_cast<Word>(i.imm)
                               : i.b == 1 ? s.sgpr[i.imm]
                                          : s.vgpr[i.imm][l];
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
                if (result[l] < s.vgpr[i.a][l])
                    carry |= LaneBit(l);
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
    case Op::Swizzle: {
        if (!vr(i.dst) || !vr(i.a) || i.imm > 65535)
            return Status::InvalidProgram;
        const Word control = static_cast<Word>(i.imm);
        std::array<Word, Width> values{};
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(active & LaneBit(lane)))
                continue;
            const Word source =
                control & 0x8000u
                    ? (lane & ~3u) | ((control >> ((lane & 3u) * 2)) & 3u)
                    : (lane & ~31u) | ((((lane & 31u) & (control & 31u)) | ((control >> 5) & 31u)) ^
                                       ((control >> 10) & 31u));
            // Inactive source semantics are not certified for this guest.
            // Admit only fully participating, defined source lanes.
            if (!(active & LaneBit(source)) || !vd(i.a, LaneBit(source)))
                return Status::UndefinedInput;
            values[lane] = s.vgpr[i.a][source];
        }
        for (Word lane = 0; lane < Width; ++lane)
            if (active & LaneBit(lane))
                s.SetVector(i.dst, lane, values[lane]);
        return next();
    }
    case Op::ReadLane:
    case Op::ReadFirstLane: {
        if (!sr(i.dst) || !vr(i.a) || (i.op == Op::ReadLane && (i.imm > 1 || (!i.imm && !sr(i.b)))))
            return Status::InvalidProgram;
        if (i.op == Op::ReadLane && !i.imm && !sd(i.b))
            return Status::UndefinedInput;
        const unsigned first = active ? static_cast<unsigned>(std::countr_zero(active)) : 0u;
        const unsigned l = i.op == Op::ReadLane ? (i.imm ? i.b : s.sgpr[i.b]) & 63u : first;
        if (!(s.valid & LaneBit(l)) || !vd(i.a, LaneBit(l)))
            return Status::UndefinedInput;
        s.SetScalar(i.dst, s.vgpr[i.a][l]);
        return next();
    }
    case Op::WriteLane: {
        if (!vr(i.dst) || i.imm > 3 || (!(i.imm & 1u) && !sr(i.a)) || (!(i.imm & 2u) && !sr(i.b)))
            return Status::InvalidProgram;
        if ((!(i.imm & 1u) && !sd(i.a)) || (!(i.imm & 2u) && !sd(i.b)))
            return Status::UndefinedInput;
        const unsigned l = ((i.imm & 2u) ? i.b : s.sgpr[i.b]) & 63u;
        if (!(s.valid & LaneBit(l)))
            return Status::UndefinedInput;
        // Scalar-sourced write bypasses EXEC; unrelated lanes are untouched.
        s.SetVector(i.dst, l, (i.imm & 1u) ? i.a : s.sgpr[i.a]);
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
        // dst = raw target, a = component enable bits, b = DONE and VM,
        // low 32 bits of imm = four packed source VGPR numbers.
        const bool vm = (i.b & ExportValidMaskBit) != 0;
        if (i.dst >= ExportTargets || i.a > 15 || i.b > (ExportDoneBit | ExportValidMaskBit) ||
            (vm && (!(i.b & ExportDoneBit) || s.export_has_valid_mask)) || (i.imm >> 32) != 0)
            return Status::InvalidProgram;
        const Mask exported = active & s.export_lanes;
        for (unsigned c = 0; c < 4; ++c) {
            const unsigned reg = static_cast<Word>(i.imm >> (c * 8)) & 255u;
            if ((i.a & (1u << c)) && !vd(reg, exported))
                return Status::UndefinedInput;
        }
        for (unsigned c = 0; c < 4; ++c) {
            if (!(i.a & (1u << c)))
                continue;
            const unsigned reg = static_cast<Word>(i.imm >> (c * 8)) & 255u;
            const unsigned component = i.dst * 4 + c;
            for (unsigned lane = 0; lane < Width; ++lane) {
                if (exported & LaneBit(lane))
                    s.exports[component][lane] = s.vgpr[reg][lane];
            }
            s.export_defined[component] |= exported;
        }
        if (vm) {
            s.export_valid = exported;
            s.export_has_valid_mask = true;
        }
        s.export_done |= (i.b & ExportDoneBit) != 0;
        return next();
    }
    case Op::PatchMemoryTransfer:
    case Op::ImageStore2D:
    case Op::ImageAtomic2D:
    case Op::GeometryRead:
    case Op::GeometryEmit:
    case Op::TessFactorStore:
    case Op::ImageLoad2D:
    case Op::BufferAtomic32:
    case Op::BufferAtomic64:
    case Op::ScalarMemoryRead:
    case Op::GdsAccess32:
    case Op::GdsAccess64:
    case Op::ScalarBufferRead:
    case Op::BufferTransfer:
    case Op::FormattedBufferRead:
    case Op::BufferRead32:
    case Op::BufferWrite32:
    case Op::LdsTransfer:
    case Op::LdsWideAccess:
    case Op::LdsRead32:
    case Op::LdsWrite32:
    case Op::LdsAtomicAdd32:
    case Op::Barrier:
        // These operations require workgroup state.
        return Status::InvalidProgram;
    case Op::Halt:
        s.halted = true;
        return Status::Halted;
    case Op::SetHalt:
        if (i.dst || i.a || i.b || i.imm > 1u)
            return Status::InvalidProgram;
        if (i.imm) {
            ++s.pc;
            s.halted = true;
            return Status::Halted;
        }
        return next();
    case Op::Sleep:
        if (i.dst || i.a || i.b || i.imm > 7u)
            return Status::InvalidProgram;
        s.sleep_ticks = i.imm * 64u;
        return next();
    case Op::SetPriority:
        if (i.dst || i.a || i.b || i.imm > 3u)
            return Status::InvalidProgram;
        s.priority = i.imm;
        return next();
    case Op::ClearExceptions:
        if (i.dst || i.a || i.b || i.imm)
            return Status::InvalidProgram;
        s.exception_status &= ~Gcn::TrapExceptionMask;
        s.exception_status_known = true;
        return next();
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
