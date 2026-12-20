// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <bit>
#include <limits>
#include <optional>
#include <vector>
#include "shader_recompiler/frontend/instruction.h"
#include "shader_recompiler/gcn_wave_registers.h"
#include "shader_recompiler/virtual_workgroup_executor.h"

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
    Word buffer_mask{};
    Word write_buffer_mask{};
    Word image_mask{};
    Word write_image_mask{};
    std::optional<Word> tess_factor_sgpr{};
    std::optional<Word> offchip_sgpr{};
    std::optional<Word> geometry_read_sgpr{}, geometry_write_sgpr{};
    bool uses_gds{};
    bool writes_gds{};
    bool uses_ordered_gds{};
    std::optional<Word> fetch_base_vertex_sgpr;
    bool uses_gws{};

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
           op.sdwa_sel == Gcn::SdwaSelector::Invalid && !op.dpp && !op.sdwa;
}

inline Word TakeFloatSignModifier(Gcn::InstOperand& operand) {
    const Word modifier = Word(operand.input_modifier.abs) | (Word(operand.input_modifier.neg) << 1);
    operand.input_modifier.abs = false;
    operand.input_modifier.neg = false;
    return modifier;
}

inline std::optional<Word> TakeFloatOutputModifier(Gcn::InstOperand& operand) {
    const float scale = operand.output_modifier.multiplier;
    Word code;
    if (scale == 0.f) code = 0;
    else if (scale == 2.f) code = 1;
    else if (scale == 4.f) code = 2;
    else if (scale == 0.5f) code = 3;
    else return std::nullopt;
    code |= Word(operand.output_modifier.clamp) << 2;
    operand.output_modifier = {};
    return code;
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

inline std::optional<Word> EncodeVectorMask(const Gcn::InstOperand& operand) {
    if (operand.field == Gcn::OperandField::VccLo && Plain(operand))
        return 0u;
    if (Pair(operand) && VectorMaskTokenValid(operand.code + 1))
        return operand.code + 1;
    return std::nullopt;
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
    case F::ConstFloatPos_0_5:
        return 0x3f000000u;
    case F::ConstFloatNeg_0_5:
        return 0xbf000000u;
    case F::ConstFloatPos_1_0:
        return 0x3f800000u;
    case F::ConstFloatNeg_1_0:
        return 0xbf800000u;
    case F::ConstFloatPos_2_0:
        return 0x40000000u;
    case F::ConstFloatNeg_2_0:
        return 0xc0000000u;
    case F::ConstFloatPos_4_0:
        return 0x40800000u;
    case F::ConstFloatNeg_4_0:
        return 0xc0800000u;
    case F::Inv2Pi:
        return 0x3e22f983u;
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
    case F::M0:
        return 4;
    case F::Scc:
        return 5;
    case F::VccZ:
        return 6;
    case F::ExecZ:
        return 7;
    default:
        return std::nullopt;
    }
}
struct EncodedOperand {
    OperandKind kind;
    Word value;
};

template <typename Control>
inline std::optional<Mask> EncodeBufferAddress(const Control& control,
                                               const Gcn::InstOperand& vector,
                                               const Gcn::InstOperand& scalar) {
    const bool indexed = control.idxen;
    const bool offset = control.offen;
    if ((indexed || offset) && !Vector(vector))
        return std::nullopt;
    const Word reg = indexed || offset ? vector.code : 0;
    Mask flags = control.offset | (indexed ? BufferAddress::Indexed : 0u);
    if (indexed && offset)
        flags |= BufferAddress::VectorOffset;
    if (!indexed && !offset)
        flags |= BufferAddress::NoVector;

    if (Scalar(scalar)) {
        flags |= BufferAddress::ScalarRegister | (Mask{scalar.code} << 32);
    } else if (Plain(scalar) && scalar.field == Gcn::OperandField::M0) {
        flags |= BufferAddress::OffsetM0;
    } else if (auto immediate = Immediate(scalar);
               immediate && scalar.field != Gcn::OperandField::LiteralConst) {
        flags |= Mask{*immediate} << 32;
    } else {
        return std::nullopt;
    }
    return BufferAddress{flags}.Valid(reg) ? std::optional{flags} : std::nullopt;
}

inline std::optional<EncodedOperand> EncodeOperand(const Gcn::InstOperand& op, bool vector) {
    if (Scalar(op))
        return EncodedOperand{OperandKind::Scalar, op.code};
    if (vector && Vector(op))
        return EncodedOperand{OperandKind::Vector, op.code};
    if (auto value = Immediate(op))
        return EncodedOperand{OperandKind::Immediate, *value};
    if (auto mask = MaskWord(op))
        return EncodedOperand{OperandKind::MaskWord, *mask};
    return std::nullopt;
}

inline std::optional<Word> MaskSource(const Gcn::InstOperand& op, bool dest = false) {
    if (Pair(op))
        return op.code;
    if (!Plain(op))
        return std::nullopt;
    using F = Gcn::OperandField;
    if (op.field == F::VccLo)
        return 128;
    if (op.field == F::ExecLo)
        return 129;
    if (!dest && op.field != F::LiteralConst) {
        if (auto value = Immediate(op)) {
            if (*value == 0)
                return 130;
            if (*value == ~Word{0})
                return 131;
        }
    }
    return std::nullopt;
}
} // namespace Detail

struct GeometryCopyAttribute {
    Word byte_offset{}, target{}, component{};
};
struct GeometryRingLayout {
    bool export_stage{};
    Word input_components{};
    Word input_slot{}, stream_slot{};
    Word output_vertices{}, output_dwords{};
    std::span<const GeometryCopyAttribute> copy_attributes;
};

// Checked straight-line subset of the copy shader's ring-to-export mapping.
// Unrecognized dataflow is not treated as an identity mapping.
inline std::optional<std::vector<GeometryCopyAttribute>> ParseVirtualGeometryCopy(
    std::span<const Gcn::GcnInst> code) {
    using Gcn::Opcode;
    using namespace Detail;
    std::array<std::optional<Word>, ScalarRegisters> sgpr{};
    std::array<std::optional<Word>, VectorRegisters> loads{};
    // v0 is the incoming copy-shader ring index. A write to it changes
    // the meaning of subsequent indexed reads, even when the new value
    // itself has a known ring offset.
    bool ring_index_written = false;
    std::optional<Word> ring_descriptor;
    std::array<std::optional<Word>, 4> ring_descriptor_constants{};
    std::vector<GeometryCopyAttribute> attributes;
    const auto constant = [&](const Gcn::InstOperand& op) -> std::optional<Word> {
        if (Scalar(op))
            return sgpr[op.code];
        return Immediate(op);
    };
    bool halted = false;
    for (const auto& inst : code) {
        const auto& d = inst.dst[0];
        const auto a = constant(inst.src[0]), b = constant(inst.src[1]);
        if (halted)
            return std::nullopt;
        switch (inst.opcode) {
        case Opcode::S_NOP:
            break;
        case Opcode::S_TRAP:
            if (inst.encoding != Gcn::InstEncoding::SOPP || inst.control.sopp.simm == 0 ||
                (inst.control.sopp.simm & 0xff00u))
                return std::nullopt;
            break;
        case Opcode::S_TTRACEDATA:
            if (inst.encoding != Gcn::InstEncoding::SOPP || inst.control.sopp.simm != 0)
                return std::nullopt;
            break;
        case Opcode::S_WAITCNT:
            if (!Gcn::IsGcnWaitcntEncodingValid(inst))
                return std::nullopt;
            break;
        case Opcode::S_ENDPGM:
            halted = true;
            break;
        case Opcode::S_MOV_B32:
            if (Scalar(d) && a)
                sgpr[d.code] = *a;
            else if (MaskWord(d) != std::optional<unsigned>{1} || !a)
                return std::nullopt;
            break;
        case Opcode::S_MOVK_I32:
            if (!Scalar(d))
                return std::nullopt;
            sgpr[d.code] = static_cast<Word>(
                static_cast<std::int32_t>(static_cast<std::int16_t>(inst.control.sopk.simm)));
            break;
        case Opcode::S_ADDK_I32:
            if (!Scalar(d) || !sgpr[d.code])
                return std::nullopt;
            *sgpr[d.code] += static_cast<Word>(
                static_cast<std::int32_t>(static_cast<std::int16_t>(inst.control.sopk.simm)));
            break;
        case Opcode::S_ADD_U32:
        case Opcode::S_ADD_I32:
        case Opcode::S_SUB_U32:
        case Opcode::S_SUB_I32:
        case Opcode::S_MUL_I32:
        case Opcode::S_AND_B32:
        case Opcode::S_OR_B32:
        case Opcode::S_XOR_B32:
        case Opcode::S_LSHL_B32:
        case Opcode::S_LSHR_B32:
        case Opcode::S_BFM_B32: {
            if (!Scalar(d) || !a || !b)
                return std::nullopt;
            Word value{};
            // This parser accepts no SCC consumers or branches. Constant
            // folding the arithmetic does not change any admitted export.
            switch (inst.opcode) {
            case Opcode::S_ADD_U32:
            case Opcode::S_ADD_I32:
                value = *a + *b;
                break;
            case Opcode::S_SUB_U32:
            case Opcode::S_SUB_I32:
                value = *a - *b;
                break;
            case Opcode::S_MUL_I32:
                value = *a * *b;
                break;
            case Opcode::S_AND_B32:
                value = *a & *b;
                break;
            case Opcode::S_OR_B32:
                value = *a | *b;
                break;
            case Opcode::S_XOR_B32:
                value = *a ^ *b;
                break;
            case Opcode::S_LSHL_B32:
                if (*b >= 32)
                    return std::nullopt;
                value = *a << *b;
                break;
            case Opcode::S_LSHR_B32:
                if (*b >= 32)
                    return std::nullopt;
                value = *a >> *b;
                break;
            case Opcode::S_BFM_B32:
                value = Bitfield::MakeMask<Word>(*a, *b);
                break;
            default:
                return std::nullopt;
            }
            sgpr[d.code] = value;
            break;
        }
        case Opcode::S_NOT_B32:
            if (!Scalar(d) || !a)
                return std::nullopt;
            sgpr[d.code] = ~*a;
            break;
        case Opcode::V_MOV_B32: {
            const auto& src = inst.src[0];
            if (!Vector(d) || !Vector(src) || !loads[src.code])
                return std::nullopt;
            loads[d.code] = loads[src.code];
            ring_index_written |= d.code == 0;
            break;
        }
        case Opcode::BUFFER_LOAD_DWORD: {
            const auto& buf = inst.control.mubuf;
            const auto& index = inst.src[0];
            const auto& descriptor = inst.src[2];
            const auto offset = constant(inst.src[3]);
            // An offset-only load, a computed index, or a second resource
            // cannot be represented by the single ring-offset map.
            if (inst.encoding != Gcn::InstEncoding::MUBUF || !buf.idxen || buf.offen ||
                !Vector(index) || index.code != 0 || ring_index_written ||
                !Vector(inst.src[1]) || !Scalar(descriptor) ||
                descriptor.code > (ScalarRegisters - 4) / 4 || !offset ||
                buf.tfe || buf.lds || buf.addr64 ||
                *offset > std::numeric_limits<Word>::max() - buf.offset)
                return std::nullopt;
            const Word base = descriptor.code * 4;
            std::array<std::optional<Word>, 4> descriptor_constants{};
            std::copy_n(sgpr.begin() + base, 4, descriptor_constants.begin());
            if (ring_descriptor &&
                (*ring_descriptor != base || ring_descriptor_constants != descriptor_constants))
                return std::nullopt;
            ring_descriptor = base;
            ring_descriptor_constants = descriptor_constants;
            loads[inst.src[1].code] = *offset + buf.offset;
            ring_index_written |= inst.src[1].code == 0;
            break;
        }
        case Opcode::EXP: {
            const auto& exp = inst.control.exp;
            if (exp.compr || exp.vm || (exp.target != 12 && (exp.target < 13 || exp.target > 15) &&
                                        exp.target < 32))
                return std::nullopt;
            for (Word component = 0; component < 4; ++component) {
                if (!(exp.en & (1u << component)))
                    continue;
                const auto& src = inst.src[component];
                if (!Vector(src) || !loads[src.code])
                    return std::nullopt;
                const Word offset = *loads[src.code];
                if (std::ranges::any_of(attributes, [&](const auto& attr) {
                        return attr.byte_offset == offset ||
                               (attr.target == exp.target && attr.component == component);
                    }))
                    return std::nullopt;
                attributes.push_back({offset, static_cast<Word>(exp.target), component});
            }
            break;
        }
        default:
            return std::nullopt;
        }
    }
    if (!halted || attributes.empty())
        return std::nullopt;
    return attributes;
}

struct TessFactorTarget {
    Word descriptor_sgpr;
    Word offset_sgpr;
};

struct OffchipPatchTarget {
    Word descriptor_sgpr;
    std::optional<Word> offset_sgpr;
    bool writable{};
};

struct RelativeRegisterLimits {
    Word scalar = OrdinaryScalarRegisters;
    Word vector = VectorRegisters;

    static constexpr RelativeRegisterLimits FromProgram(Word encoded_sgprs, Word encoded_vgprs) {
        const Word allocated_sgprs = (encoded_sgprs + 1) * 8;
        // VCC aliases the last two allocated SGPRs. Relative accesses to that alias reject.
        return {allocated_sgprs <= OrdinaryScalarRegisters ? allocated_sgprs - 2 : 0,
                (encoded_vgprs + 1) * 4};
    }

    bool operator==(const RelativeRegisterLimits&) const = default;
};

struct FetchShaderReplay {
    Mask address;
    Mask caller_address;
    Word return_sgpr;
    const CompileResult& body;
    std::optional<Word> base_vertex_sgpr;
};

// Wide sources retain the raw pair or inline-constant identity. Integer
// constants are sign-extended, floating constants use their binary64 bits.
struct EncodedWideOperand { Word token{}; bool vector{}; };
inline std::optional<EncodedWideOperand> EncodeWideOperand(Gcn::InstOperand src,
                                                           bool float_modifiers=true) {
    using namespace Detail;
    using F=Gcn::OperandField;
    const Word modifier=(Word(src.input_modifier.abs)<<8)|(Word(src.input_modifier.neg)<<9);
    if(!float_modifiers&&modifier)return std::nullopt;
    src.input_modifier.abs=false;src.input_modifier.neg=false;
    if(Vector(src)&&src.code<VectorRegisters-1)
        return EncodedWideOperand{src.code|modifier,true};
    if(Pair(src))return EncodedWideOperand{src.code|modifier,false};
    if(!Plain(src))return std::nullopt;
    if(src.field==F::ConstZero)return EncodedWideOperand{128u|modifier,false};
    if(src.field==F::SignedConstIntPos||src.field==F::SignedConstIntNeg||
       (src.field>=F::ConstFloatPos_0_5&&src.field<=F::ConstFloatNeg_4_0)) {
        if(WideInlineValid(src.code))return EncodedWideOperand{src.code|modifier,false};
    }
    // The arbitrary 32-bit literal form needs a separate operand kind.
    return std::nullopt;
}

// Shared selection for DPP and SDWA. Arithmetic with condition-code
// side effects is not silently treated as a flag-free operation.
inline std::optional<ModifierFunction> DecodeModifierFunction(Gcn::Opcode opcode) {
    using Gcn::Opcode;
    using F=ModifierFunction;
    switch(opcode){
    case Opcode::V_MOV_B32:
        return F::Move;
    case Opcode::V_NOT_B32:return F::Not;
    case Opcode::V_AND_B32:return F::And;
    case Opcode::V_OR_B32:return F::Or;
    case Opcode::V_XOR_B32:return F::Xor;
    case Opcode::V_LSHL_B32:return F::Shl;
    case Opcode::V_LSHR_B32:return F::Shr;
    case Opcode::V_ASHR_I32:return F::Sar;
    case Opcode::V_MIN_U32:return F::MinU;
    case Opcode::V_MAX_U32:return F::MaxU;
    case Opcode::V_MIN_I32:return F::MinS;
    case Opcode::V_MAX_I32:return F::MaxS;
    case Opcode::V_MUL_LO_U32:return F::Mul;
    case Opcode::V_MUL_LO_I32:return F::Mul;
    case Opcode::V_ADD_F32:return F::AddF32;
    case Opcode::V_SUB_F32:return F::SubF32;
    case Opcode::V_SUBREV_F32:return F::SubRevF32;
    case Opcode::V_MUL_F32:return F::MulF32;
    case Opcode::V_MAC_F32:return F::MultiplyAccumulate;
    case Opcode::V_CVT_F32_I32:return F::SignedToF32;
    case Opcode::V_CVT_F32_U32:return F::UnsignedToF32;
    case Opcode::V_CVT_F32_F16:return F::HalfToF32;
    case Opcode::V_CVT_F16_F32:return F::F32ToHalf;
    case Opcode::V_BFREV_B32:return F::ReverseBits;
    case Opcode::V_LSHLREV_B32:return F::ShlRev;
    case Opcode::V_LSHRREV_B32:return F::ShrRev;
    case Opcode::V_ASHRREV_I32:return F::SarRev;
    case Opcode::V_FFBL_B32:return F::FindLow;
    case Opcode::V_FFBH_U32:return F::FindHighU;
    case Opcode::V_FFBH_I32:return F::FindHighS;
    case Opcode::V_BCNT_U32_B32:return F::CountBits;
    case Opcode::V_MBCNT_LO_U32_B32:return F::LaneMaskCountLow;
    case Opcode::V_MBCNT_HI_U32_B32:return F::LaneMaskCountHigh;
    case Opcode::V_BFM_B32:return F::MaskBits;
    case Opcode::V_MUL_I32_I24:return F::Mul24S;
    case Opcode::V_MUL_U32_U24:return F::Mul24U;
    case Opcode::V_MUL_HI_U32_U24:return F::MulHigh24U;
    case Opcode::V_MUL_HI_I32_I24:return F::MulHigh24S;
    case Opcode::V_CNDMASK_B32:return F::ConditionalSelect;
    case Opcode::V_ADD_F16:return F::HalfAdd;
    case Opcode::V_SUB_F16:return F::HalfSub;
    case Opcode::V_SUBREV_F16:return F::HalfSubRev;
    case Opcode::V_MUL_F16:return F::HalfMul;
    case Opcode::V_MIN_F16:return F::HalfMin;
    case Opcode::V_MAX_F16:return F::HalfMax;
    case Opcode::V_RCP_F16:return F::HalfReciprocal;
    case Opcode::V_SQRT_F16:return F::HalfSqrt;
    case Opcode::V_LDEXP_F16:return F::HalfLdexp;
    case Opcode::V_ADD_I32:return F::AddCarryOut;
    case Opcode::V_SUB_I32:return F::SubBorrowOut;
    case Opcode::V_SUBREV_I32:return F::SubRevBorrowOut;
    case Opcode::V_ADDC_U32:return F::AddCarryIn;
    case Opcode::V_SUBB_U32:return F::SubBorrowIn;
    case Opcode::V_SUBBREV_U32:return F::SubRevBorrowIn;
    case Opcode::V_TRUNC_F32:return F::TruncF32;
    case Opcode::V_CEIL_F32:return F::CeilF32;
    case Opcode::V_FLOOR_F32:return F::FloorF32;
    case Opcode::V_FRACT_F32:return F::FractF32;
    case Opcode::V_LDEXP_F32:return F::LdexpF32;
    case Opcode::V_RNDNE_F32:return F::RoundEvenF32;
    case Opcode::V_MIN_F32:return F::MinF32;
    case Opcode::V_MAX_F32:return F::MaxF32;
    case Opcode::V_MUL_LEGACY_F32:return F::LegacyMulF32;
    case Opcode::V_MIN_LEGACY_F32:return F::LegacyMinF32;
    case Opcode::V_MAX_LEGACY_F32:return F::LegacyMaxF32;
    case Opcode::V_FREXP_EXP_I32_F32:return F::FrexpExponentF32;
    case Opcode::V_FREXP_MANT_F32:return F::FrexpMantissaF32;
    case Opcode::V_RCP_F32:return F::RcpF32;
    case Opcode::V_RCP_CLAMP_F32:return F::RcpClampF32;
    case Opcode::V_RCP_LEGACY_F32:return F::RcpLegacyF32;
    case Opcode::V_RSQ_F32:return F::RsqF32;
    case Opcode::V_RSQ_CLAMP_F32:return F::RsqClampF32;
    case Opcode::V_RSQ_LEGACY_F32:return F::RsqLegacyF32;
    case Opcode::V_SQRT_F32:return F::SqrtF32;
    case Opcode::V_EXP_F32:
    case Opcode::V_EXP_LEGACY_F32:return F::ExpF32;
    case Opcode::V_LOG_F32:
    case Opcode::V_LOG_LEGACY_F32:return F::LogF32;
    case Opcode::V_LOG_CLAMP_F32:return F::LogClampF32;
    case Opcode::V_SIN_F32:return F::SinF32;
    case Opcode::V_COS_F32:return F::CosF32;
    case Opcode::V_CVT_FLR_I32_F32:return F::FloorToI32F32;
    case Opcode::V_CVT_RPI_I32_F32:return F::RoundPlusHalfToI32F32;
    case Opcode::V_CVT_I32_F32:return F::F32ToI32;
    case Opcode::V_CVT_U32_F32:return F::F32ToU32;
    case Opcode::V_CVT_F32_UBYTE0:return F::Byte0ToF32;
    case Opcode::V_CVT_F32_UBYTE1:return F::Byte1ToF32;
    case Opcode::V_CVT_F32_UBYTE2:return F::Byte2ToF32;
    case Opcode::V_CVT_F32_UBYTE3:return F::Byte3ToF32;
    case Opcode::V_CVT_OFF_F32_I4:return F::OffsetI4ToF32;
    default:return std::nullopt;
    }
}
inline CompileResult CompileVirtualProgram(std::span<const Gcn::GcnInst> source,
                                           std::optional<Word> fp32_mode = std::nullopt,
                                           bool allow_interpolation = false,
                                           Word packed_fp16_targets = 0,
                                           std::optional<TessFactorTarget> factor = {},
                                           std::optional<Word> geometry_stream = {},
                                           std::optional<GeometryRingLayout> geometry_ring = {},
                                           std::optional<OffchipPatchTarget> offchip = {},
                                           std::optional<Word> fp64_mode = std::nullopt,
                                           RelativeRegisterLimits relative_limits = {},
                                           const FetchShaderReplay* fetch = nullptr,
                                           std::optional<Mask> guest_base = std::nullopt) {
    using Gcn::Opcode;
    using F = Gcn::OperandField;
    using namespace Detail;
    if (offchip &&
        (offchip->descriptor_sgpr > ScalarRegisters - 4 || offchip->descriptor_sgpr % 4 ||
         (offchip->offset_sgpr && *offchip->offset_sgpr >= ScalarRegisters) ||
         (factor && factor->descriptor_sgpr == offchip->descriptor_sgpr)))
        return {CompileStatus::UnsupportedOperand, 0, {}};
    if (geometry_ring) {
        const auto& ring = *geometry_ring;
        if (!ring.input_components || ring.input_components > 132 || ring.input_components % 4 ||
            (!ring.export_stage &&
             (!ring.output_vertices || ring.output_vertices > 256 || !ring.output_dwords ||
              ring.output_dwords > 132 || ring.input_slot == ring.stream_slot ||
              ring.input_slot > ScalarRegisters - 4 || ring.input_slot % 4 ||
              ring.stream_slot > ScalarRegisters - 4 || ring.stream_slot % 4)))
            return {CompileStatus::UnsupportedOperand, 0, {}};
        if (!ring.export_stage)
            geometry_stream = ring.stream_slot;
    }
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
    if (guest_base && ((*guest_base & 3u) || *guest_base > std::numeric_limits<Mask>::max() - byte_pc))
        return {CompileStatus::InvalidProgram, 0, {}};
    const bool indirect_pc = std::ranges::any_of(source, [&](const auto& inst) {
        return inst.opcode == Opcode::S_SETPC_B64 ||
               (inst.opcode == Opcode::S_SWAPPC_B64 && !fetch) ||
               inst.opcode == Opcode::S_CBRANCH_G_FORK;
    });
    if (indirect_pc && (!guest_base || fetch || source.size() > 4096))
        return {CompileStatus::UnsupportedOperand, 0, {}};
    CompileResult result;
    result.code.reserve(source.size() * (indirect_pc ? 2 : 1));
    std::optional<std::size_t> fetch_call;
    for (std::size_t index = 0; index < source.size(); ++index) {
        const auto& inst = source[index];
        const auto& dst = inst.dst[0];
        const auto& a = inst.src[0];
        const auto& b = inst.src[1];
        const auto bad = [&] {
            return CompileResult{CompileStatus::UnsupportedOperand, pcs[index], {}};
        };
        Instruction op{};
        if (a.dpp && inst.encoding == Gcn::InstEncoding::VOPC) {
            const auto integer = Gcn::DecodeIntegerCompare32(inst.opcode);
            const auto integer16 = Gcn::DecodeIntegerCompare16(inst.opcode);
            const auto floating = Gcn::DecodeFloatCompare(inst.opcode);
            const auto half_predicate = Gcn::DecodeFloat16Compare(inst.opcode);
            const bool float_class = inst.opcode == Opcode::V_CMP_CLASS_F32 ||
                                     inst.opcode == Opcode::V_CMPX_CLASS_F32 ||
                                     inst.opcode == Opcode::V_CMP_CLASS_F64 ||
                                     inst.opcode == Opcode::V_CMPX_CLASS_F64;
            const bool float_class_wide = inst.opcode == Opcode::V_CMP_CLASS_F64 ||
                                          inst.opcode == Opcode::V_CMPX_CLASS_F64;
            const bool valid_float_compare = floating && !floating->wide && fp32_mode &&
                                             *fp32_mode <= 15;
            const bool valid_wide_float_compare = floating && floating->wide && fp64_mode &&
                                                  *fp64_mode <= 15;
            const bool valid_half_compare = half_predicate && fp64_mode && *fp64_mode <= 15;
            if ((!integer && !integer16 && !valid_float_compare && !valid_half_compare &&
                 !valid_wide_float_compare && !float_class) ||
                !Gcn::ValidDppCompareOperands(inst,
                                              floating.has_value() || half_predicate.has_value()) ||
                !ValidDppControl(a.dpp->raw_control))
                return bad();
            if (float_class) {
                if (a.op_sel.op_sel || a.op_sel.op_sel_hi || b.op_sel.op_sel ||
                    b.op_sel.op_sel_hi)
                    return bad();
                auto x = a, y = b;
                x.dpp.reset();
                y.dpp.reset();
                const auto rhs = EncodeOperand(y, true);
                if (!rhs)
                    return bad();
                const Word selectors = DppCompareFlag | a.dpp->raw_control |
                    (a.dpp->fetch_inactive ? DppCompareFetchInactive : 0u);
                const Word update = inst.opcode == Opcode::V_CMPX_CLASS_F32;
                const Word wide_update = inst.opcode == Opcode::V_CMPX_CLASS_F64;
                if (float_class_wide) {
                    const auto lhs = EncodeWideOperand(x, false);
                    if (!lhs || !lhs->vector)
                        return bad();
                    const Word control = 1u | (wide_update << 1) |
                        (Word{lhs->vector} << 2) | (static_cast<Word>(rhs->kind) << 4);
                    result.code.push_back({Op::FloatClass, 0, lhs->token, rhs->value,
                                           Mask{control} | (Mask{selectors} << 32)});
                } else {
                    const auto lhs = EncodeOperand(x, true);
                    if (!lhs)
                        return bad();
                    const Word control = (update << 1) |
                        (static_cast<Word>(lhs->kind) << 2) |
                        (static_cast<Word>(rhs->kind) << 4);
                    result.code.push_back({Op::FloatClass, 0, lhs->value, rhs->value,
                                           Mask{control} | (Mask{selectors} << 32)});
                }
                continue;
            }
            if (valid_wide_float_compare) {
                auto x = a, y = b;
                x.dpp.reset();
                y.dpp.reset();
                const auto lhs = EncodeWideOperand(x), rhs = EncodeWideOperand(y);
                if (!lhs || !rhs || !lhs->vector || !rhs->vector)
                    return bad();
                const Word selectors = DppCompareFlag | a.dpp->raw_control |
                    (a.dpp->fetch_inactive ? DppCompareFetchInactive : 0u);
                const Word predicate = floating->predicate |
                                       (floating->update_exec ? 16u : 0u);
                const Word control = predicate | (Word{lhs->vector} << 5) |
                                     (Word{rhs->vector} << 6) | (Word{*fp64_mode} << 7);
                result.code.push_back({Op::Float64Compare, 0, lhs->token, rhs->token,
                                       Mask{control} | (Mask{selectors} << 32)});
                continue;
            }
            if ((integer16 || half_predicate) &&
                (a.op_sel.op_sel_hi || b.op_sel.op_sel_hi))
                return bad();
            auto x = a, y = b;
            x.dpp.reset();
            y.dpp.reset();
            const Word modifiers = (TakeFloatSignModifier(y) << 2) | TakeFloatSignModifier(x);
            const Word selectors = DppCompareFlag | a.dpp->raw_control |
                                   (modifiers << DppCompareModifiersShift) |
                                   (a.dpp->fetch_inactive ? DppCompareFetchInactive : 0u) |
                                   ((integer16 || half_predicate) ? DppCompare16Flag |
                                        (a.op_sel.op_sel ? DppCompare16Src0High : 0u) |
                                        (b.op_sel.op_sel ? DppCompare16Src1High : 0u)
                                               : 0u);
            Mask control{};
            Op compare_op{};
            if (integer) {
                control = CompareControl(integer->predicate, integer->is_signed,
                                         integer->update_exec, OperandKind::Vector,
                                         OperandKind::Vector);
                compare_op = Op::VectorCompare;
            } else if (integer16) {
                control = CompareControl(integer16->predicate, integer16->is_signed, false,
                                         OperandKind::Vector, OperandKind::Vector);
                compare_op = Op::VectorCompare;
            } else if (floating) {
                control = CompareControl(floating->predicate, false, floating->update_exec,
                                         OperandKind::Vector, OperandKind::Vector) |
                          (Mask{*fp32_mode} << 12);
                compare_op = Op::FloatCompare;
            } else if (half_predicate) {
                control = CompareControl(*half_predicate, false, false,
                                         OperandKind::Vector, OperandKind::Vector) |
                          (Mask{*fp64_mode} << 12) | Float16CompareFlag;
                compare_op = Op::FloatCompare;
            }
            result.code.push_back({compare_op, 0, a.code, b.code,
                                   control | (Mask{selectors} << 32)});
            continue;
        }
        if (const auto cmp = Gcn::DecodeIntegerCompare16(inst.opcode); cmp) {
            const auto& mask_dst = inst.dst[1];
            auto x=a,y=b;
            const bool sdwa=x.sdwa;
            const auto word_select=[](Gcn::SdwaSelector selector){
                return selector==Gcn::SdwaSelector::Word0||
                       selector==Gcn::SdwaSelector::Word1;
            };
            if(sdwa&&(!word_select(x.sdwa_sel)||!word_select(y.sdwa_sel)||
                      x.op_sel.op_sel||x.op_sel.op_sel_hi||
                      y.op_sel.op_sel||y.op_sel.op_sel_hi||
                      x.input_modifier.sext||y.input_modifier.sext||
                      x.input_modifier.abs||x.input_modifier.neg||x.input_modifier.neg_hi||
                      y.input_modifier.abs||y.input_modifier.neg||y.input_modifier.neg_hi))
                return bad();
            const Word sx=sdwa?(x.sdwa_sel==Gcn::SdwaSelector::Word1?5u:4u):
                                    x.op_sel.op_sel?5u:4u;
            const Word sy=sdwa?(y.sdwa_sel==Gcn::SdwaSelector::Word1?5u:4u):
                                    y.op_sel.op_sel?5u:4u;
            x.op_sel.op_sel=false;y.op_sel.op_sel=false;
            if(sdwa){
                x.sdwa=false;y.sdwa=false;
                x.sdwa_sel=Gcn::SdwaSelector::Invalid;
                y.sdwa_sel=Gcn::SdwaSelector::Invalid;
            }
            const auto lhs=EncodeOperand(x,true),rhs=EncodeOperand(y,true);
            if(!lhs||!rhs||!Plain(mask_dst)||
               (inst.encoding!=Gcn::InstEncoding::VOPC&&inst.encoding!=Gcn::InstEncoding::VOP3))
                return bad();
            if(mask_dst.field!=F::VccLo &&
               (inst.encoding!=Gcn::InstEncoding::VOP3||!Pair(mask_dst)))
                return bad();
            const Word mask_register=mask_dst.field==F::VccLo?0u:mask_dst.code+1;
            const Word selectors=SdwaCompareFlag|sx|(sy<<3)|
                                 (Word(cmp->is_signed)<<6)|(Word(cmp->is_signed)<<7);
            op={Op::VectorCompare,mask_register,lhs->value,rhs->value,
                CompareControl(cmp->predicate,cmp->is_signed,false,lhs->kind,rhs->kind)|
                (Mask{selectors}<<32)};
            result.code.push_back(op);
            continue;
        }
        if (const auto cmp = Gcn::DecodeIntegerCompare32(inst.opcode);
            cmp && (inst.encoding == Gcn::InstEncoding::VOPC ||
                    inst.encoding == Gcn::InstEncoding::VOP3) && !a.dpp) {
            const auto& mask_dst = inst.dst[1];
            Word mask_register = 0;
            Mask sdwa = 0;
            auto lhs_operand = a;
            auto rhs_operand = b;
            if (a.sdwa) {
                const auto select_lhs = static_cast<Word>(a.sdwa_sel);
                const auto select_rhs = static_cast<Word>(b.sdwa_sel);
                if (select_lhs > 6 || select_rhs > 6)
                    return bad();
                if (mask_dst.field != F::VccLo) {
                    if (mask_dst.field != F::ScalarGPR || (mask_dst.code & 1u) ||
                        mask_dst.code >= Gcn::ScalarGPRMax)
                        return bad();
                    mask_register = mask_dst.code + 1;
                }
                sdwa = (Mask{SdwaCompareFlag | select_lhs | (select_rhs << 3) |
                             (Word{a.input_modifier.sext} << 6) |
                             (Word{b.input_modifier.sext} << 7)}
                        << 32);
                lhs_operand.sdwa = false;
                rhs_operand.sdwa = false;
                lhs_operand.sdwa_sel = Gcn::SdwaSelector::Invalid;
                rhs_operand.sdwa_sel = Gcn::SdwaSelector::Invalid;
                lhs_operand.input_modifier.sext = false;
                rhs_operand.input_modifier.sext = false;
            } else if (inst.encoding == Gcn::InstEncoding::VOP3) {
                if (!Plain(dst) || !Plain(mask_dst))
                    return bad();
                if (mask_dst.field != F::VccLo) {
                    if (!Pair(mask_dst))
                        return bad();
                    mask_register = mask_dst.code + 1;
                    // Reuse the existing full-dword compare encoding with an SGPR pair.
                    sdwa = Mask{SdwaCompareFlag | 6u | (6u << 3)} << 32;
                }
            } else if (mask_dst.field != F::VccLo) {
                return bad();
            }
            const auto lhs = EncodeOperand(lhs_operand, true);
            const auto rhs = EncodeOperand(rhs_operand, true);
            if (!lhs || !rhs)
                return bad();
            const auto flags = CompareControl(cmp->predicate, cmp->is_signed, cmp->update_exec,
                                              lhs->kind, rhs->kind);
            result.code.push_back({Op::VectorCompare, mask_register, lhs->value, rhs->value,
                                   sdwa | flags});
            continue;
        }
        if(a.sdwa){
            if (const auto compare = Gcn::DecodeFloatCompare(inst.opcode);
                compare && !compare->wide && inst.encoding == Gcn::InstEncoding::VOPC) {
                const auto& mask_dst = inst.dst[1];
                if (!fp32_mode || *fp32_mode > 15 ||
                    (mask_dst.field != F::VccLo && !Pair(mask_dst)) ||
                    a.sdwa_sel != Gcn::SdwaSelector::Dword || b.sdwa_sel != Gcn::SdwaSelector::Dword ||
                    a.input_modifier.sext || b.input_modifier.sext)
                    return bad();
                auto x = a, y = b;
                const Word mod0 = TakeFloatSignModifier(x);
                const Word mod1 = TakeFloatSignModifier(y);
                x.sdwa = false;
                y.sdwa = false;
                x.sdwa_sel = Gcn::SdwaSelector::Invalid;
                y.sdwa_sel = Gcn::SdwaSelector::Invalid;
                const auto lhs = EncodeOperand(x, true), rhs = EncodeOperand(y, true);
                if (!lhs || !rhs)
                    return bad();
                const Word mask_register = mask_dst.field == F::VccLo ? 0u : mask_dst.code + 1;
                const Mask flags = compare->predicate | (compare->update_exec ? 16u : 0u) |
                                   (static_cast<Mask>(lhs->kind) << 8) |
                                   (static_cast<Mask>(rhs->kind) << 10) |
                                   (Mask{*fp32_mode} << 12) |
                                   (Mask{SdwaCompareFlag | mod0 | (mod1 << 2)} << 32);
                result.code.push_back({Op::FloatCompare, mask_register, lhs->value, rhs->value,
                                       flags});
                continue;
            }
            const auto fn=DecodeModifierFunction(inst.opcode);
            if(!fn||
               (ModifierUnary(*fn)?inst.encoding!=Gcn::InstEncoding::VOP1:
                                  inst.encoding!=Gcn::InstEncoding::VOP2))return bad();
            const bool unary=ModifierUnary(*fn);
            const bool half_arithmetic=ModifierHalfArithmetic(*fn);
            const bool half_unary=ModifierHalfUnary(*fn);
            const bool half_ldexp=ModifierHalfLdexp(*fn);
            const bool floating = ModifierFloat(*fn) || half_arithmetic || half_unary || half_ldexp ||
                                  *fn == ModifierFunction::MultiplyAccumulate;
            const bool ldexp = *fn == ModifierFunction::LdexpF32;
            const bool conversion = ModifierIntToFloat(*fn);
            const bool half_conversion = ModifierHalfConversion(*fn);
            auto x=a,y=b,z=dst;
            const Word s0=static_cast<Word>(x.sdwa_sel),
                s1=unary?6u:static_cast<Word>(y.sdwa_sel),
                ds=static_cast<Word>(z.sdwa_sel),unused=static_cast<Word>(z.sdwa_dst);
            if(s0>6||s1>6||ds>6||unused>2)return bad();
            const bool sx=x.input_modifier.sext,sy=!unary&&y.input_modifier.sext;
            if (conversion && (s0 == 6 || ds != 6 ||
                               (*fn == ModifierFunction::UnsignedToF32 && sx)))
                return bad();
            if (half_conversion && (x.field != F::ScalarGPR && x.field != F::VectorGPR))
                return bad();
            const auto arithmetic_mode=half_arithmetic||half_unary||half_ldexp?fp64_mode:fp32_mode;
            const bool valid_half_arithmetic_selection=(s0==4||s0==5)&&
                (s1==4||s1==5)&&(ds==4||ds==5)&&unused==2&&!sx&&!sy;
            const bool valid_half_unary_selection=(s0==4||s0==5)&&(ds==4||ds==5)&&
                                                   unused==2&&s1==6&&!sx&&!sy;
            const bool valid_half_ldexp_selection=(s0==4||s0==5)&&(s1==4||s1==5)&&
                                                   (ds==4||ds==5)&&unused==2&&!sx&&!sy;
            if (floating && (!arithmetic_mode || *arithmetic_mode > 15 ||
                             (!conversion &&
                              (half_arithmetic ? !valid_half_arithmetic_selection :
                               half_unary ? !valid_half_unary_selection :
                               half_ldexp ? !valid_half_ldexp_selection :
                               (!ValidSdwaFloatSelection(*fn, s0, ds) ||
                                (ldexp ? (s1 > 6 || sx) : (s1 != 6 || sx || sy)))))))
                return bad();
            const Word mod0 = floating && !conversion ? TakeFloatSignModifier(x) : 0;
            const Word mod1 = floating && !conversion && !unary ? TakeFloatSignModifier(y) : 0;
            if (ldexp && mod1)
                return bad();
            const auto output = floating && !conversion && !half_conversion
                                    ? TakeFloatOutputModifier(z)
                                                        : std::optional<Word>{0};
            const auto clear=[](Gcn::InstOperand& src){
                src.sdwa=false;
                src.sdwa_sel=Gcn::SdwaSelector::Invalid;
                src.sdwa_dst=Gcn::SdwaDstUnused::Invalid;
                src.input_modifier.sext=false;
            };
            clear(x);clear(y);clear(z);
            if (!output || !Plain(z) ||
                ((!floating || conversion || half_conversion) &&
                 (z.output_modifier.clamp || z.output_modifier.multiplier != 0.f)))
                return bad();
            if (!ModifierOutputValid(*fn, *output) || !ModifierInputValid(*fn, mod0, mod1))
                return bad();
            const auto lhs=EncodeOperand(x,true);
            const auto rhs=unary?std::optional{EncodedOperand{OperandKind::Immediate,0}}:
                                 EncodeOperand(y,true);
            if(!Vector(z)||!lhs||!rhs)return bad();
            op={Op::SdwaAlu,z.code,lhs->value,rhs->value,
                (static_cast<Mask>(*fn)&31u)|(Mask{static_cast<Word>(*fn)&96u}<<25)|
                (static_cast<Mask>(lhs->kind)<<5)|
                (static_cast<Mask>(rhs->kind)<<7)|(Mask{s0}<<9)|(Mask{s1}<<12)|
                (Mask{ds}<<15)|(Mask{sx}<<18)|(Mask{sy}<<19)|(Mask{unused}<<20)|
                (Mask{floating ? *arithmetic_mode : 0u}<<22)|(Mask{mod0}<<26)|(Mask{mod1}<<28)|
                (Mask{*output}<<32)};
            result.code.push_back(op);
            continue;
        }
        if(a.dpp){
            const auto fn=DecodeModifierFunction(inst.opcode);
            const auto& dp=*a.dpp;
            const bool half_arithmetic=fn&&ModifierHalfArithmetic(*fn);
            const bool half_unary=fn&&ModifierHalfUnary(*fn);
            const bool half_ldexp=fn&&ModifierHalfLdexp(*fn);
            const bool writes_vcc=fn&&ModifierWritesVcc(*fn);
            if(!fn||!Vector(dst)||!ValidDppControl(dp.raw_control)||
               (ModifierUnary(*fn)?inst.encoding!=Gcn::InstEncoding::VOP1:
                                  inst.encoding!=Gcn::InstEncoding::VOP2)||
               (writes_vcc&&(!Plain(dst)||!dp.bc||dp.row_mask!=15||dp.bank_mask!=15)))
                return bad();
            const bool floating=ModifierFloat(*fn) || half_arithmetic || half_unary || half_ldexp ||
                                *fn == ModifierFunction::MultiplyAccumulate;
            auto target=dst;
            const auto output=floating?TakeFloatOutputModifier(target):
                                       std::optional<Word>{0};
            if(!output||!Plain(target)||!ModifierOutputValid(*fn,*output))return bad();
            const auto arithmetic_mode=(half_arithmetic||half_unary||half_ldexp)?fp64_mode:fp32_mode;
            if(floating&&(!arithmetic_mode||*arithmetic_mode>15))return bad();
            auto x=a,y=b;x.dpp.reset();
            if(half_arithmetic&&(!Plain(dst)||dst.op_sel.op_sel||dst.op_sel.op_sel_hi||
                                 x.op_sel.op_sel||x.op_sel.op_sel_hi||
                                 y.op_sel.op_sel||y.op_sel.op_sel_hi))return bad();
            if(half_unary&&(!Plain(dst)||dst.op_sel.op_sel||dst.op_sel.op_sel_hi||
                            x.op_sel.op_sel||x.op_sel.op_sel_hi))return bad();
            if(half_ldexp&&(!Plain(dst)||dst.op_sel.op_sel||dst.op_sel.op_sel_hi||
                            x.op_sel.op_sel||x.op_sel.op_sel_hi||
                            y.op_sel.op_sel||y.op_sel.op_sel_hi))return bad();
            const Word m0 = TakeFloatSignModifier(x),
                       m1 = ModifierUnary(*fn) ? 0 : TakeFloatSignModifier(y);
            if(!ModifierInputValid(*fn,m0,m1))return bad();
            if(*fn==ModifierFunction::LdexpF32&&m1)return bad();
            if(half_arithmetic&&(!Plain(x)||!Plain(y)))return bad();
            if(half_unary&&!Plain(x))return bad();
            if(half_ldexp&&(!Plain(x)||!Plain(y)))return bad();
            if(!Vector(x)||(!ModifierUnary(*fn)&&!Vector(y))||(!floating&&(m0||m1)))return bad();
            op={Op::DppAlu,dst.code,x.code,ModifierUnary(*fn)?0u:y.code,
                Mask{dp.raw_control}|(Mask{dp.bc}<<9)|(Mask{dp.row_mask}<<10)|
                (Mask{dp.bank_mask}<<14)|(Mask{static_cast<Word>(*fn)&31u}<<18)|
                (Mask{floating?*arithmetic_mode:0u}<<23)|(Mask{m0}<<27)|(Mask{m1}<<29)|
                (Mask{dp.fetch_inactive}<<31)|
                (Mask{(static_cast<Word>(*fn)>>5)&3u}<<32)|(Mask{*output}<<34)};
            result.code.push_back(op);
            continue;
        }
        const auto half_predicate = Gcn::DecodeFloat16Compare(inst.opcode);
        const auto compare = Gcn::DecodeFloatCompare(inst.opcode);
        if (half_predicate || (compare && !compare->wide && a.sdwa)) {
            const bool half = half_predicate.has_value();
            if (inst.encoding == Gcn::InstEncoding::VOPC) {
                const auto mode = half ? fp64_mode : fp32_mode;
                const auto is_sdwa_word = [](Gcn::SdwaSelector selector) {
                    return selector == Gcn::SdwaSelector::Word0 ||
                           selector == Gcn::SdwaSelector::Word1;
                };
                const auto valid_sdwa_register = [](const Gcn::InstOperand& operand) {
                    return (operand.field == F::ScalarGPR || operand.field == F::VectorGPR) &&
                           operand.sdwa_sel < Gcn::SdwaSelector::Invalid &&
                           !operand.input_modifier.neg_hi;
                };
                const auto valid_selection = [&](Gcn::SdwaSelector selector) {
                    return half ? is_sdwa_word(selector) :
                                   selector == Gcn::SdwaSelector::Dword;
                };
                const auto mask_dst = inst.dst[1];
                const bool sdwa = a.sdwa;
                const bool valid_operands =
                    sdwa ? valid_selection(a.sdwa_sel) && valid_selection(b.sdwa_sel) &&
                               !a.input_modifier.sext && !b.input_modifier.sext &&
                               valid_sdwa_register(a) && valid_sdwa_register(b) &&
                               (mask_dst.field == F::VccLo || Pair(mask_dst))
                         : (half ? ((Scalar(a) || Vector(a)) && (Scalar(b) || Vector(b)) &&
                                   mask_dst.field == F::VccLo)
                                 : false);
                if (!mode || *mode > 15 || !valid_operands)
                    return bad();
                auto x = a, y = b;
                const Word mod0 = TakeFloatSignModifier(x);
                const Word mod1 = TakeFloatSignModifier(y);
                if (sdwa) {
                    x.sdwa = false;
                    y.sdwa = false;
                    x.sdwa_sel = Gcn::SdwaSelector::Invalid;
                    y.sdwa_sel = Gcn::SdwaSelector::Invalid;
                    x.input_modifier.sext = false;
                    y.input_modifier.sext = false;
                }
                const auto lhs = EncodeOperand(x, true), rhs = EncodeOperand(y, true);
                if (!lhs || !rhs || (half && (!(Scalar(x) || Vector(x)) ||
                                              !(Scalar(y) || Vector(y)))))
                    return bad();
                const Word mask_register = mask_dst.field == F::VccLo ? 0u : mask_dst.code + 1;
                const Word predicate = half ? *half_predicate : compare->predicate;
                const bool update_exec = !half && compare->update_exec;
                const Word selections =
                    half && a.sdwa && a.sdwa_sel == Gcn::SdwaSelector::Word1
                        ? Float16CompareSrc0High : 0u;
                const Word selections_rhs =
                    half && b.sdwa && b.sdwa_sel == Gcn::SdwaSelector::Word1
                        ? Float16CompareSrc1High : 0u;
                const Mask control = CompareControl(predicate, false, update_exec,
                                                    lhs->kind, rhs->kind) |
                                     (Mask{*mode} << 12) |
                                     (half ? Float16CompareFlag : 0u) |
                                     (Mask{SdwaCompareFlag | mod0 | (mod1 << 2) |
                                           selections | selections_rhs} << 32);
                result.code.push_back({Op::FloatCompare, mask_register, lhs->value, rhs->value,
                                       control});
                continue;
            }
        }
        if (const auto compare = Gcn::DecodeFloatCompare(inst.opcode); compare) {
            const bool extended = inst.encoding == Gcn::InstEncoding::VOP3;
            const auto& mask_dst = inst.dst[1];
            if ((!extended && inst.encoding != Gcn::InstEncoding::VOPC) ||
                !Plain(mask_dst) || (extended && !Plain(dst)) ||
                (mask_dst.field != F::VccLo && (!extended || !Pair(mask_dst))))
                return bad();
            const Mask predicate = compare->predicate | (compare->update_exec ? 16u : 0u);
            if (compare->wide) {
                const auto lhs = EncodeWideOperand(a), rhs = EncodeWideOperand(b);
                const auto mask = EncodeVectorMask(mask_dst);
                if (!mask || !fp64_mode || *fp64_mode > 15 || !lhs || !rhs)
                    return bad();
                op = {Op::Float64Compare, *mask, lhs->token, rhs->token,
                      predicate | (Mask{lhs->vector} << 5) | (Mask{rhs->vector} << 6) |
                          (Mask{*fp64_mode} << 7)};
            } else {
                auto x = a, y = b;
                const Word mod0 = extended ? TakeFloatSignModifier(x) : 0;
                const Word mod1 = extended ? TakeFloatSignModifier(y) : 0;
                const auto lhs = EncodeOperand(x, true), rhs = EncodeOperand(y, true);
                if (!fp32_mode || *fp32_mode > 15 || !lhs || !rhs)
                    return bad();
                const Word mask_register = mask_dst.field == F::VccLo ? 0u : mask_dst.code + 1;
                const Mask modifiers = (mask_register || mod0 || mod1)
                                           ? Mask{SdwaCompareFlag | mod0 | (mod1 << 2)} << 32
                                           : 0;
                op = {Op::FloatCompare, mask_register, lhs->value, rhs->value,
                      predicate | (static_cast<Mask>(lhs->kind) << 8) |
                          (static_cast<Mask>(rhs->kind) << 10) |
                          (Mask{*fp32_mode} << 12) | modifiers};
            }
            result.code.push_back(op);
            continue;
        }
        switch (inst.opcode) {
        case Opcode::DS_GWS_INIT:
        case Opcode::DS_GWS_SEMA_V:
        case Opcode::DS_GWS_SEMA_BR:
        case Opcode::DS_GWS_SEMA_P:
        case Opcode::DS_GWS_SEMA_RELEASE_ALL:
        case Opcode::DS_GWS_BARRIER: {
            // The resource ID is not an ordinary GDS byte address.
            // Require the reserved offsets to be clear and keep all
            // allocation decisions in the dispatch adapter.
            if (allow_interpolation || !inst.control.ds.gds || inst.control.ds.offset1 ||
                inst.control.ds.offset0 > 63)
                return bad();
            GwsFunction fn;
            switch (inst.opcode) {
            case Opcode::DS_GWS_INIT: fn = GwsFunction::Init; break;
            case Opcode::DS_GWS_SEMA_V: fn = GwsFunction::Signal; break;
            case Opcode::DS_GWS_SEMA_BR: fn = GwsFunction::BulkSignal; break;
            case Opcode::DS_GWS_SEMA_P: fn = GwsFunction::Acquire; break;
            case Opcode::DS_GWS_SEMA_RELEASE_ALL: fn = GwsFunction::ReleaseAll; break;
            case Opcode::DS_GWS_BARRIER: fn = GwsFunction::Barrier; break;
            default: return bad();
            }
            if (GwsHasValue(fn) && !Vector(b))
                return bad();
            result.uses_gws = true;
            const bool drains_gds = GwsCanDrain(fn) && index &&
                source[index - 1].opcode == Opcode::S_WAITCNT &&
                (source[index - 1].control.sopp.simm & 0xf00u) == 0;
            op = {Op::Gws, 0, GwsHasValue(fn) ? b.code : 0u, 0,
                  GwsControl(fn, static_cast<Word>(inst.control.ds.offset0), drains_gds)};
            break;
        }
        case Opcode::DS_ADD_SRC2_U32:
        case Opcode::DS_SUB_SRC2_U32:
        case Opcode::DS_RSUB_SRC2_U32:
        case Opcode::DS_INC_SRC2_U32:
        case Opcode::DS_DEC_SRC2_U32:
        case Opcode::DS_MIN_SRC2_I32:
        case Opcode::DS_MAX_SRC2_I32:
        case Opcode::DS_MIN_SRC2_U32:
        case Opcode::DS_MAX_SRC2_U32:
        case Opcode::DS_AND_SRC2_B32:
        case Opcode::DS_OR_SRC2_B32:
        case Opcode::DS_XOR_SRC2_B32:
        case Opcode::DS_WRITE_SRC2_B32:
        case Opcode::DS_ADD_SRC2_U64:
        case Opcode::DS_SUB_SRC2_U64:
        case Opcode::DS_RSUB_SRC2_U64:
        case Opcode::DS_INC_SRC2_U64:
        case Opcode::DS_DEC_SRC2_U64:
        case Opcode::DS_MIN_SRC2_I64:
        case Opcode::DS_MAX_SRC2_I64:
        case Opcode::DS_MIN_SRC2_U64:
        case Opcode::DS_MAX_SRC2_U64:
        case Opcode::DS_AND_SRC2_B64:
        case Opcode::DS_OR_SRC2_B64:
        case Opcode::DS_XOR_SRC2_B64:
        case Opcode::DS_WRITE_SRC2_B64:
        case Opcode::DS_MIN_SRC2_F32:
        case Opcode::DS_MAX_SRC2_F32:
        case Opcode::DS_MIN_SRC2_F64:
        case Opcode::DS_MAX_SRC2_F64: {
            if (!Vector(a))
                return bad();
            const bool packed_address = (inst.control.ds.offset1 & 128u) != 0;
            bool wide = false;
            AtomicFunction fn;
            switch (inst.opcode) {
            case Opcode::DS_ADD_SRC2_U64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_ADD_SRC2_U32:
                fn = AtomicFunction::Add;
                break;
            case Opcode::DS_SUB_SRC2_U64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_SUB_SRC2_U32:
                fn = AtomicFunction::Sub;
                break;
            case Opcode::DS_RSUB_SRC2_U64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_RSUB_SRC2_U32:
                fn = AtomicFunction::RSub;
                break;
            case Opcode::DS_INC_SRC2_U64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_INC_SRC2_U32:
                fn = AtomicFunction::Inc;
                break;
            case Opcode::DS_DEC_SRC2_U64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_DEC_SRC2_U32:
                fn = AtomicFunction::Dec;
                break;
            case Opcode::DS_MIN_SRC2_I64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_MIN_SRC2_I32:
                fn = AtomicFunction::MinS;
                break;
            case Opcode::DS_MAX_SRC2_I64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_MAX_SRC2_I32:
                fn = AtomicFunction::MaxS;
                break;
            case Opcode::DS_MIN_SRC2_U64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_MIN_SRC2_U32:
                fn = AtomicFunction::MinU;
                break;
            case Opcode::DS_MAX_SRC2_U64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_MAX_SRC2_U32:
                fn = AtomicFunction::MaxU;
                break;
            case Opcode::DS_AND_SRC2_B64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_AND_SRC2_B32:
                fn = AtomicFunction::And;
                break;
            case Opcode::DS_OR_SRC2_B64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_OR_SRC2_B32:
                fn = AtomicFunction::Or;
                break;
            case Opcode::DS_XOR_SRC2_B64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_XOR_SRC2_B32:
                fn = AtomicFunction::Xor;
                break;
            case Opcode::DS_WRITE_SRC2_B64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_WRITE_SRC2_B32:
                fn = AtomicFunction::Swap;
                break;
            case Opcode::DS_MIN_SRC2_F64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_MIN_SRC2_F32:
                fn = AtomicFunction::MinF;
                break;
            case Opcode::DS_MAX_SRC2_F64:
                wide = true;
                [[fallthrough]];
            case Opcode::DS_MAX_SRC2_F32:
                fn = AtomicFunction::MaxF;
                break;
            default: return bad();
            }
            // The immediate displacement is ignored when OFFSET1[7]
            // selects the packed VGPR form. Canonicalize it in the VM ABI.
            const Word offset = packed_address ? 0u :
                (Word(inst.control.ds.offset1) << 8) | inst.control.ds.offset0;
            if (inst.control.ds.gds) {
                result.uses_gds = true;
                result.writes_gds = true;
                // Keep GdsAtomic clear: unlike VGPR-source atomics, SRC2
                // also reads a separate memory location, requiring tracking.
                op = {wide ? Op::GdsAccess64 : Op::GdsAccess32, 0, a.code, 0,
                      Mask{offset | GdsWrite} | (Mask{GdsSource2Control(fn, packed_address)} << 32)};
                break;
            }
            op = {Op::LdsSource2,0,a.code,0,offset | (wide ? LdsSource2Wide : 0u) |
                  (Word(fn) << LdsSource2FunctionShift) |
                  (packed_address ? LdsSource2AddressOffset : 0u)};
            break;
        }
        case Opcode::DS_ORDERED_COUNT: {
            // The first DS source field supplies the add/swap value; M0 and
            // OFFSET0 select the counter. Preserve it in the virtual op.
            if (!inst.control.ds.gds || !Vector(inst.src[0]) || !Vector(dst) ||
                inst.control.ds.offset0 > 252 ||
                (inst.control.ds.offset0 & 3u) || (inst.control.ds.offset1 & 0xe0u) ||
                ((inst.control.ds.offset1 & 2u) && !(inst.control.ds.offset1 & 1u)))
                return bad();
            const Word stage = (inst.control.ds.offset1 >> 2) & 3u;
            const bool release = (inst.control.ds.offset1 & 1u) != 0;
            const bool done = (inst.control.ds.offset1 & 2u) != 0;
            const bool swap = (inst.control.ds.offset1 & 0x10u) != 0;
            const auto fn = swap ? AtomicFunction::Swap : AtomicFunction::Add;
            result.uses_gds = true;
            result.writes_gds = true;
            result.uses_ordered_gds = true;
            op = {Op::GdsAccess32, dst.code, inst.src[0].code, 0,
                  Mask{inst.control.ds.offset0 | GdsWrite | GdsAtomic | GdsReturn |
                       (Word(fn) << GdsFunctionShift)} |
                      (Mask{GdsOrderedCount | GdsOrderedControl(release, done, stage, swap)} << 32)};
            break;
        }
        case Opcode::DS_APPEND:
        case Opcode::DS_CONSUME: {
            // The PS4 GDS form uses M0.base plus the 16-bit byte offset.
            // Do not assume the LDS variant has identical M0 addressing.
            if (!inst.control.ds.gds || !Vector(dst))
                return bad();
            const Word offset = (Word(inst.control.ds.offset1) << 8) | inst.control.ds.offset0;
            const auto fn = inst.opcode == Opcode::DS_CONSUME ? AtomicFunction::Sub :
                                                                AtomicFunction::Add;
            result.uses_gds = true;
            result.writes_gds = true;
            op = {Op::GdsAccess32, dst.code, 0, 0,
                  offset | GdsWrite | GdsAtomic | GdsReturn | GdsWaveCounter |
                  (Word(fn) << GdsFunctionShift)};
            break;
        }
        case Opcode::DS_NOP:
        case Opcode::V_NOP:
        case Opcode::S_NOP:
            // All operations admitted here complete synchronously.
            op.op = Op::Nop;
            break;
        case Opcode::S_TTRACEDATA:
            // Thread-trace writes are ignored when the retail profile has
            // STATUS.TTRACE_EN clear.
            if (inst.encoding != Gcn::InstEncoding::SOPP || inst.control.sopp.simm != 0)
                return bad();
            op.op = Op::Nop;
            break;
        case Opcode::S_TRAP:
            // Retail execution has no installed shader trap handler. Sea
            // Islands converts S_TRAP to a NOP when STATUS.TRAP_EN is clear.
            if (inst.encoding != Gcn::InstEncoding::SOPP ||
                inst.control.sopp.simm == 0 || (inst.control.sopp.simm & 0xff00u))
                return bad();
            op.op = Op::Nop;
            break;
        case Opcode::S_CBRANCH_CDBGSYS:
        case Opcode::S_CBRANCH_CDBGUSER:
        case Opcode::S_CBRANCH_CDBGSYS_OR_USER:
        case Opcode::S_CBRANCH_CDBGSYS_AND_USER:
            // Normal guest queues do not expose the system/user debugger
            // condition bits. The regular game execution profile supplies
            // both as false, so each conditional branch falls through. A
            // debugger-enabled execution context must add those bits to the
            // virtual wave ABI before these opcodes can be admitted there.
            if (inst.encoding != Gcn::InstEncoding::SOPP)
                return bad();
            op.op = Op::Nop;
            break;
        case Opcode::S_WAITCNT:
            // The reference executor retires each memory operation before
            // advancing the wave PC. Keep the no-wait encoding as a NOP and
            // conservatively drain all device memory for any other valid
            // threshold; this can wait more queues than the guest requested.
            if (!Gcn::IsGcnWaitcntEncodingValid(inst))
                return bad();
            if (Gcn::IsGcnWaitcntNoWait(inst)) {
                op.op = Op::Nop;
            } else {
                op.op = Op::DeviceMemoryBarrier;
            }
            break;
        case Opcode::S_SETHALT:
            if (inst.encoding != Gcn::InstEncoding::SOPP ||
                (inst.control.sopp.simm & ~1u))
                return bad();
            op = {Op::SetHalt, 0, 0, 0,
                  static_cast<Word>(inst.control.sopp.simm & 1u)};
            break;
        case Opcode::S_SLEEP:
            if (inst.encoding != Gcn::InstEncoding::SOPP ||
                (inst.control.sopp.simm & ~7u))
                return bad();
            op = {Op::Sleep, 0, 0, 0,
                  static_cast<Word>(inst.control.sopp.simm & 7u)};
            break;
        case Opcode::S_SETPRIO:
            if (inst.encoding != Gcn::InstEncoding::SOPP ||
                (inst.control.sopp.simm & ~3u))
                return bad();
            op = {Op::SetPriority, 0, 0, 0,
                  static_cast<Word>(inst.control.sopp.simm & 3u)};
            break;
        case Opcode::S_SETVSKIP:
            if (inst.encoding != Gcn::InstEncoding::SOPC || !Scalar(a) || !Scalar(b))
                return bad();
            op = {Op::SetVskip, 0, a.code, b.code, 0};
            break;
        case Opcode::S_CBRANCH_I_FORK: {
            const auto mask = MaskSource(a);
            if (!mask)
                return bad();
            const std::int64_t target = std::int64_t{pcs[index]} + 4 +
                                        std::int64_t{inst.control.sopk.simm} * 4;
            if (target < 0 || target > std::numeric_limits<Word>::max())
                return {CompileStatus::InvalidBranch, pcs[index], {}};
            const auto found = std::ranges::lower_bound(pcs, static_cast<Word>(target));
            if (found == pcs.end() || *found != target)
                return {CompileStatus::InvalidBranch, pcs[index], {}};
            op = {Op::Fork, 0, *mask, 0, static_cast<Mask>(found - pcs.begin())};
            break;
        }
        case Opcode::S_CBRANCH_G_FORK: {
            const auto mask = MaskSource(a);
            if (!mask || !Pair(b) || source.size() > std::numeric_limits<Word>::max())
                return bad();
            op = {Op::ForkGlobal, 0, *mask, b.code, static_cast<Mask>(source.size())};
            break;
        }
        case Opcode::S_CBRANCH_JOIN:
            if (Scalar(a)) {
                op = {Op::Join, 0, a.code, 0, 0};
                break;
            }
            if (!Plain(a))
                return bad();
            switch (a.field) {
            case F::VccLo: op = {Op::Join, 0, 0, 0, 1}; break;
            case F::VccHi: op = {Op::Join, 0, 1, 0, 1}; break;
            case F::ExecLo: op = {Op::Join, 0, 2, 0, 1}; break;
            case F::ExecHi: op = {Op::Join, 0, 3, 0, 1}; break;
            case F::M0: op = {Op::Join, 0, 4, 0, 1}; break;
            case F::Scc: op = {Op::Join, 0, 5, 0, 1}; break;
            case F::VccZ: op = {Op::Join, 0, 6, 0, 1}; break;
            case F::ExecZ: op = {Op::Join, 0, 7, 0, 1}; break;
            default: return bad();
            }
            break;
        case Opcode::S_SETKILL:
            if (!allow_interpolation || inst.encoding != Gcn::InstEncoding::SOPP ||
                (inst.control.sopp.simm & ~1u))
                return bad();
            op = {Op::SetKill, 0, 0, 0,
                  static_cast<Word>(inst.control.sopp.simm & 1u)};
            break;
        case Opcode::S_SENDMSG:
        case Opcode::S_SENDMSGHALT: {
            if (!geometry_stream || *geometry_stream > ScalarRegisters - 4 || *geometry_stream % 4)
                return bad();
            const Word msg = inst.control.sopp.simm;
            const Word message = msg & 15u;
            const Word mode = (msg >> 4) & 3u;
            const Word stream = (msg >> 8) & 3u;
            const bool halt = inst.opcode == Opcode::S_SENDMSGHALT;
            // SOPP sendmsg carries message, GS operation, reserved bits and
            // the selected output stream in separate fields. Keep stream 1-3
            // in the virtual operation instead of rejecting the upper bits.
            if ((msg & ~Word{0x33fu}) || (msg & 0xc0u))
                return bad();
            if ((message == 3 && mode == 0) || (message == 2 && mode == 0)) {
                op = halt ? Instruction{Op::SetHalt, 0, 0, 0, 1} : Instruction{Op::Nop};
            }
            else if (message == 2 && mode)
                op = {Op::GeometryEmit, 0, 0, *geometry_stream,
                      mode | GeometryEmitStream(stream) |
                          (halt ? GeometryEmitHalt : 0u)};
            else
                return bad();
            break;
        }
        case Opcode::S_GETREG_B32: {
            const Word selector = static_cast<std::uint16_t>(inst.control.sopk.simm);
            const auto field = Gcn::DecodeHardwareRegisterField(selector);
            if (!Scalar(dst))
                return bad();
            if (const auto mode = Gcn::ReadInitialFloatMode(field, fp32_mode, fp64_mode)) {
                op = {Op::ScalarReadFloatMode, dst.code, field.offset, field.width, *mode};
            } else if (Gcn::IsLodClampedModeReadField(field)) {
                op = {Op::ScalarReadModeStatus, dst.code, field.offset, field.width, 0};
            } else if (Gcn::IsKnownZeroModeField(field)) {
                op = {Op::SImm, dst.code, 0, 0, 0};
            } else if (Gcn::IsLogicalWaveStatusField(field)) {
                op = {Op::ScalarReadStatus, dst.code, field.offset, field.width, 0};
            } else if (Gcn::IsTrapExceptionField(field)) {
                op = {Op::ScalarReadTrapStatus, dst.code, field.offset, field.width, 0};
            } else if (field.reg == Gcn::HardwareIdRegister && field.Within(13, 15)) {
                op = {Op::SImm, dst.code, 0, 0, 0};
            } else {
                return bad();
            }
            break;
        }
        case Opcode::S_SETREG_B32:
        case Opcode::S_SETREG_IMM32_B32: {
            const Word selector = static_cast<std::uint16_t>(inst.control.sopk.simm);
            const auto field = Gcn::DecodeHardwareRegisterField(selector);
            const bool from_sgpr = inst.opcode == Opcode::S_SETREG_B32;
            const bool float_mode = Gcn::IsFloatModeField(field);
            const bool lod_status = Gcn::IsLodClampedModeField(field);
            if ((!float_mode && !lod_status) ||
                (from_sgpr ? !Scalar(dst) :
                             (a.field != F::LiteralConst || !Plain(a))))
                return bad();
            op = {lod_status ? Op::ScalarWriteModeStatus : Op::ScalarWriteFloatMode,
                  field.offset, from_sgpr ? dst.code : a.code, field.width, Mask{from_sgpr}};
            break;
        }
        case Opcode::S_GETPC_B64:
            if (!guest_base || !Pair(dst))
                return bad();
            op = {Op::ScalarPcImmediate,dst.code,0,0,*guest_base + pcs[index] + inst.length};
            break;
        case Opcode::S_MEMTIME:
            if (inst.encoding != Gcn::InstEncoding::SMRD || !Pair(dst))
                return bad();
            op = {Op::ScalarMemtime, dst.code, 0, 0, 0};
            break;
        case Opcode::S_DCACHE_INV:
            if (inst.encoding != Gcn::InstEncoding::SMRD)
                return bad();
            op.op = Op::DeviceMemoryBarrier;
            break;
        case Opcode::S_ICACHE_INV:
            if (inst.encoding != Gcn::InstEncoding::SOPP)
                return bad();
            op.op = Op::DeviceMemoryBarrier;
            break;
        case Opcode::S_SETPC_B64:
            if (!indirect_pc || !Pair(a))
                return bad();
            op = {Op::ScalarIndirectPc,NoPcLink,a.code,static_cast<Word>(source.size()),0};
            break;
        case Opcode::S_SWAPPC_B64:
            if (indirect_pc) {
                if (!Pair(a) || !Pair(dst) || index + 1 == source.size())
                    return bad();
                op = {Op::ScalarIndirectPc,dst.code,a.code,static_cast<Word>(source.size()),
                      *guest_base + pcs[index] + inst.length};
                break;
            }
            if (!fetch || fetch_call || !Pair(a) || !Pair(dst) ||
                dst.code != fetch->return_sgpr || index + 1 == source.size())
                return bad();
            fetch_call = index;
            op = {Op::CheckSgprPair, 0, a.code, 0, fetch->address};
            break;
        case Opcode::S_ENDPGM:
            op.op = Op::Halt;
            break;
        case Opcode::S_BARRIER:
            op.op = Op::Barrier;
            if (index && source[index - 1].opcode == Opcode::S_WAITCNT &&
                (source[index - 1].control.sopp.simm & 0xf00u) == 0)
                op.imm = BarrierDrainsGds;
            break;
        case Opcode::S_MOVK_I32:
        case Opcode::S_CMOVK_I32:
        case Opcode::S_MULK_I32:
        case Opcode::S_ADDK_I32: {
            if (!Scalar(dst))
                return bad();
            const auto immediate = static_cast<Word>(
                static_cast<std::int32_t>(static_cast<std::int16_t>(inst.control.sopk.simm)));
            if (inst.opcode == Opcode::S_MOVK_I32) {
                op = {Op::SImm, dst.code, 0, 0, immediate};
            } else if (inst.opcode == Opcode::S_CMOVK_I32) {
                op = {Op::ScalarAlu, dst.code, immediate, 0,
                      AluControl(AluFunction::ConditionalMove, OperandKind::Immediate,
                                 OperandKind::Immediate)};
            } else {
                op = {Op::ScalarAlu, dst.code, dst.code, immediate,
                      AluControl(inst.opcode == Opcode::S_MULK_I32 ? AluFunction::Mul : AluFunction::AddS,
                                 OperandKind::Scalar, OperandKind::Immediate)};
            }
            break;
        }
        case Opcode::S_MOVRELS_B32:
        case Opcode::S_MOVRELS_B64:
        case Opcode::S_MOVRELD_B32:
        case Opcode::S_MOVRELD_B64: {
            const bool pair=inst.opcode==Opcode::S_MOVRELS_B64||inst.opcode==Opcode::S_MOVRELD_B64;
            const bool source=inst.opcode==Opcode::S_MOVRELS_B32||inst.opcode==Opcode::S_MOVRELS_B64;
            const Word width = pair ? 2u : 1u;
            if ((pair ? (!Pair(dst) || !Pair(a)) : (!Scalar(dst) || !Scalar(a))) ||
                relative_limits.scalar > OrdinaryScalarRegisters ||
                dst.code + width > relative_limits.scalar || a.code + width > relative_limits.scalar)
                return bad();
            op = {Op::RelativeMove, dst.code, a.code, relative_limits.scalar,
                  Word(source ? 2 : 4) | (pair ? 8u : 0u)};
            break;
        }
        case Opcode::V_MOVRELS_B32:
        case Opcode::V_MOVRELD_B32:
        case Opcode::V_MOVRELSD_B32: {
            if (!Vector(dst) || !Vector(a) || relative_limits.vector > VectorRegisters ||
                dst.code >= relative_limits.vector || a.code >= relative_limits.vector)
                return bad();
            const Word flags=inst.opcode==Opcode::V_MOVRELS_B32?3u:
                inst.opcode==Opcode::V_MOVRELD_B32?5u:7u;
            op = {Op::RelativeMove, dst.code, a.code, relative_limits.vector, flags};
            break;
        }
        case Opcode::S_CMOV_B32: {
            const auto src=EncodeOperand(a,false);
            if(!Scalar(dst)||!src) return bad();
            op={Op::ScalarAlu,dst.code,src->value,0,
                AluControl(AluFunction::ConditionalMove,src->kind,OperandKind::Immediate)};
            break;
        }
        case Opcode::S_CMOV_B64: {
            const auto src=MaskSource(a),dest=MaskSource(dst,true);
            if(!src||!dest) return bad();
            op={Op::MaskAlu,*dest,*src,130,static_cast<Mask>(MaskFunction::ConditionalMove)};
            break;
        }
        case Opcode::S_MOV_B32: {
            const auto imm = Immediate(a);
            const auto source_special = MaskWord(a), dest_special = MaskWord(dst);
            if (source_special || (dest_special && *dest_special == 4)) {
                const auto src = EncodeOperand(a, false);
                if (!src || (!Scalar(dst) && (!dest_special || *dest_special > 4)))
                    return bad();
                op = {Op::SpecialMove, Scalar(dst) ? dst.code : 128u + *dest_special, src->value,
                      static_cast<Word>(src->kind)};
            } else if (Scalar(dst)) {
                if (Scalar(a)) {
                    op = {Op::SMove, dst.code, a.code};
                } else if (imm) {
                    op = {Op::SImm, dst.code, 0, 0, *imm};
                } else {
                    return bad();
                }
            } else if (const auto part = MaskWord(dst); part && *part < 4 && (Scalar(a) || imm)) {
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
            } else if (const auto dest = MaskSource(dst, true), src = MaskSource(a); dest && src) {
                op = {Op::MaskAlu, *dest, *src, 130, static_cast<Mask>(MaskFunction::Move)};
            } else {
                return bad();
            }
            break;
        case Opcode::S_WQM_B32:
        case Opcode::S_QUADMASK_B32: {
            const auto src = EncodeOperand(a, false);
            const auto part = MaskWord(dst);
            if (inst.encoding != Gcn::InstEncoding::SOP1 || !src ||
                (!Scalar(dst) && (!part || *part > 4)))
                return bad();
            op = {Op::ScalarAlu, Scalar(dst) ? dst.code : ScalarRegisters + *part, src->value, 0,
                  AluControl(inst.opcode == Opcode::S_WQM_B32 ? AluFunction::WholeQuadMask :
                             AluFunction::QuadMask, src->kind, OperandKind::Immediate)};
            break;
        }
        case Opcode::S_ADD_U32:
        case Opcode::S_SUB_U32:
        case Opcode::S_ADD_I32:
        case Opcode::S_SUB_I32:
        case Opcode::S_ADDC_U32:
        case Opcode::S_SUBB_U32:
        case Opcode::S_AND_B32:
        case Opcode::S_OR_B32:
        case Opcode::S_XOR_B32:
        case Opcode::S_ANDN2_B32:
        case Opcode::S_ORN2_B32:
        case Opcode::S_NAND_B32:
        case Opcode::S_NOR_B32:
        case Opcode::S_XNOR_B32:
        case Opcode::S_LSHL_B32:
        case Opcode::S_LSHR_B32:
        case Opcode::S_ASHR_I32:
        case Opcode::S_MIN_U32:
        case Opcode::S_MAX_U32:
        case Opcode::S_MIN_I32:
        case Opcode::S_MAX_I32:
        case Opcode::S_MUL_I32:
        case Opcode::S_BFM_B32:
        case Opcode::S_BFE_U32:
        case Opcode::S_BFE_I32:
        case Opcode::S_SEXT_I32_I8:
        case Opcode::S_SEXT_I32_I16:
        case Opcode::S_ABS_I32:
        case Opcode::S_ABSDIFF_I32:
        case Opcode::S_CSELECT_B32:
        case Opcode::S_NOT_B32:
        case Opcode::S_BREV_B32:
        case Opcode::S_BCNT0_I32_B32:
        case Opcode::S_BCNT1_I32_B32:
        case Opcode::S_FF0_I32_B32:
        case Opcode::S_FF1_I32_B32:
        case Opcode::S_FLBIT_I32:
        case Opcode::S_FLBIT_I32_B32: {
            AluFunction function{};
            switch (inst.opcode) {
            case Opcode::S_ADD_U32:
                function = AluFunction::AddU;
                break;
            case Opcode::S_SUB_U32:
                function = AluFunction::SubU;
                break;
            case Opcode::S_ADD_I32:
                function = AluFunction::AddS;
                break;
            case Opcode::S_SUB_I32:
                function = AluFunction::SubS;
                break;
            case Opcode::S_ADDC_U32:
                function = AluFunction::AddC;
                break;
            case Opcode::S_SUBB_U32:
                function = AluFunction::SubB;
                break;
            case Opcode::S_AND_B32:
                function = AluFunction::And;
                break;
            case Opcode::S_OR_B32:
                function = AluFunction::Or;
                break;
            case Opcode::S_XOR_B32:
                function = AluFunction::Xor;
                break;
            case Opcode::S_ANDN2_B32:
                function = AluFunction::AndNot;
                break;
            case Opcode::S_ORN2_B32:
                function = AluFunction::OrNot;
                break;
            case Opcode::S_NAND_B32:
                function = AluFunction::Nand;
                break;
            case Opcode::S_NOR_B32:
                function = AluFunction::Nor;
                break;
            case Opcode::S_XNOR_B32:
                function = AluFunction::Xnor;
                break;
            case Opcode::S_LSHL_B32:
                function = AluFunction::Shl;
                break;
            case Opcode::S_LSHR_B32:
                function = AluFunction::Shr;
                break;
            case Opcode::S_ASHR_I32:
                function = AluFunction::Sar;
                break;
            case Opcode::S_MIN_U32:
                function = AluFunction::MinU;
                break;
            case Opcode::S_MAX_U32:
                function = AluFunction::MaxU;
                break;
            case Opcode::S_MIN_I32:
                function = AluFunction::MinS;
                break;
            case Opcode::S_MAX_I32:
                function = AluFunction::MaxS;
                break;
            case Opcode::S_MUL_I32:
                function = AluFunction::Mul;
                break;
            case Opcode::S_BFM_B32:
                function = AluFunction::BitMask;
                break;
            case Opcode::S_BFE_U32:
                function = AluFunction::ExtractU;
                break;
            case Opcode::S_BFE_I32:
                function = AluFunction::ExtractS;
                break;
            case Opcode::S_SEXT_I32_I8:
                function = AluFunction::SignExtend8;
                break;
            case Opcode::S_SEXT_I32_I16:
                function = AluFunction::SignExtend16;
                break;
            case Opcode::S_ABS_I32:
                function = AluFunction::AbsS;
                break;
            case Opcode::S_ABSDIFF_I32:
                function = AluFunction::AbsDiffS;
                break;
            case Opcode::S_CSELECT_B32:
                function = AluFunction::Select;
                break;
            case Opcode::S_NOT_B32:
                function = AluFunction::Not;
                break;
            case Opcode::S_BREV_B32:
                function = AluFunction::ReverseBits;
                break;
            case Opcode::S_BCNT0_I32_B32:
                function = AluFunction::PopZero;
                break;
            case Opcode::S_BCNT1_I32_B32:
                function = AluFunction::Pop;
                break;
            case Opcode::S_FF0_I32_B32:
                function = AluFunction::Ff0;
                break;
            case Opcode::S_FF1_I32_B32:
                function = AluFunction::Ff1;
                break;
            case Opcode::S_FLBIT_I32:
                function = AluFunction::SignedFlbit;
                break;
            case Opcode::S_FLBIT_I32_B32:
                function = AluFunction::Flbit;
                break;
            default:
                return bad();
            }
            const auto lhs = EncodeOperand(a, false);
            const bool unary = function == AluFunction::Not || function == AluFunction::Pop ||
                               function == AluFunction::PopZero || function == AluFunction::Ff1 ||
                               function == AluFunction::Ff0 || function == AluFunction::Flbit ||
                               function == AluFunction::ReverseBits ||
                               function == AluFunction::SignExtend8 ||
                               function == AluFunction::SignExtend16 ||
                               function == AluFunction::AbsS || function == AluFunction::SignedFlbit;
            const auto rhs = unary ? std::optional{EncodedOperand{OperandKind::Immediate, 0}}
                                   : EncodeOperand(b, false);
            if (!Scalar(dst) || !lhs || !rhs)
                return bad();
            op = {Op::ScalarAlu, dst.code, lhs->value, rhs->value,
                  AluControl(function, lhs->kind, rhs->kind)};
            break;
        }
        case Opcode::S_AND_B64:
        case Opcode::S_OR_B64:
        case Opcode::S_XOR_B64:
        case Opcode::S_ANDN2_B64:
        case Opcode::S_ORN2_B64:
        case Opcode::S_NAND_B64:
        case Opcode::S_NOR_B64:
        case Opcode::S_XNOR_B64:
        case Opcode::S_NOT_B64:
        case Opcode::S_WQM_B64:
        case Opcode::S_CSELECT_B64:
        case Opcode::S_AND_SAVEEXEC_B64:
        case Opcode::S_OR_SAVEEXEC_B64:
        case Opcode::S_XOR_SAVEEXEC_B64:
        case Opcode::S_ANDN2_SAVEEXEC_B64:
        case Opcode::S_ORN2_SAVEEXEC_B64:
        case Opcode::S_NAND_SAVEEXEC_B64:
        case Opcode::S_NOR_SAVEEXEC_B64:
        case Opcode::S_XNOR_SAVEEXEC_B64: {
            MaskFunction function{};
            switch (inst.opcode) {
            case Opcode::S_AND_B64:
                function = MaskFunction::And;
                break;
            case Opcode::S_OR_B64:
                function = MaskFunction::Or;
                break;
            case Opcode::S_XOR_B64:
                function = MaskFunction::Xor;
                break;
            case Opcode::S_ANDN2_B64:
                function = MaskFunction::AndNot;
                break;
            case Opcode::S_ORN2_B64:
                function = MaskFunction::OrNot;
                break;
            case Opcode::S_NAND_B64:
                function = MaskFunction::Nand;
                break;
            case Opcode::S_NOR_B64:
                function = MaskFunction::Nor;
                break;
            case Opcode::S_XNOR_B64:
                function = MaskFunction::Xnor;
                break;
            case Opcode::S_NOT_B64:
                function = MaskFunction::Not;
                break;
            case Opcode::S_WQM_B64:
                function = MaskFunction::Wqm;
                break;
            case Opcode::S_CSELECT_B64:
                function = MaskFunction::Select;
                break;
            case Opcode::S_AND_SAVEEXEC_B64:
                function = MaskFunction::SaveAnd;
                break;
            case Opcode::S_OR_SAVEEXEC_B64:
                function = MaskFunction::SaveOr;
                break;
            case Opcode::S_XOR_SAVEEXEC_B64:
                function = MaskFunction::SaveXor;
                break;
            case Opcode::S_ANDN2_SAVEEXEC_B64:
                function = MaskFunction::SaveAndNot;
                break;
            case Opcode::S_ORN2_SAVEEXEC_B64:
                function = MaskFunction::SaveOrNot;
                break;
            case Opcode::S_NAND_SAVEEXEC_B64:
                function = MaskFunction::SaveNand;
                break;
            case Opcode::S_NOR_SAVEEXEC_B64:
                function = MaskFunction::SaveNor;
                break;
            case Opcode::S_XNOR_SAVEEXEC_B64:
                function = MaskFunction::SaveXnor;
                break;
            default:
                return bad();
            }
            const auto lhs = MaskSource(a);
            const auto dest = MaskSource(dst, true);
            const bool unary = function == MaskFunction::Not || function == MaskFunction::Wqm ||
                               static_cast<unsigned>(function) >= 12;
            const auto rhs = unary ? std::optional<Word>{130} : MaskSource(b);
            if (!lhs || !rhs || !dest || (static_cast<unsigned>(function) >= 12 && !Pair(dst)))
                return bad();
            op = {Op::MaskAlu, *dest, *lhs, *rhs, static_cast<Mask>(function)};
            break;
        }
        case Opcode::S_BFM_B64: {
            const auto width = EncodeOperand(a, false), offset = EncodeOperand(b, false);
            const auto dest = MaskSource(dst, true);
            if (!width || !offset || !dest)
                return bad();
            op = {Op::PairAlu, *dest, width->value, offset->value,
                  PairBitMaskControl(width->kind, offset->kind)};
            break;
        }
        case Opcode::S_LSHL_B64:
        case Opcode::S_LSHR_B64:
        case Opcode::S_ASHR_I64:
        case Opcode::S_BREV_B64:
        case Opcode::S_QUADMASK_B64:
        case Opcode::S_BFE_I64:
        case Opcode::S_BFE_U64:
        case Opcode::S_BCNT0_I32_B64:
        case Opcode::S_BCNT1_I32_B64:
        case Opcode::S_FF0_I32_B64:
        case Opcode::S_FF1_I32_B64:
        case Opcode::S_FLBIT_I32_I64:
        case Opcode::S_FLBIT_I32_B64: {
            PairFunction function{};
            switch (inst.opcode) {
            case Opcode::S_LSHL_B64:
                function = PairFunction::Shl;
                break;
            case Opcode::S_LSHR_B64:
                function = PairFunction::Shr;
                break;
            case Opcode::S_ASHR_I64:
                function = PairFunction::Sar;
                break;
            case Opcode::S_BREV_B64:
                function = PairFunction::ReverseBits;
                break;
            case Opcode::S_QUADMASK_B64:
                function = PairFunction::QuadMask;
                break;
            case Opcode::S_BFE_I64:
                function = PairFunction::ExtractS;
                break;
            case Opcode::S_BFE_U64:
                function = PairFunction::ExtractU;
                break;
            case Opcode::S_BCNT0_I32_B64:
                function = PairFunction::PopZero;
                break;
            case Opcode::S_BCNT1_I32_B64:
                function = PairFunction::Pop;
                break;
            case Opcode::S_FF0_I32_B64:
                function = PairFunction::Ff0;
                break;
            case Opcode::S_FF1_I32_B64:
                function = PairFunction::Ff1;
                break;
            case Opcode::S_FLBIT_I32_I64:
                function = PairFunction::SignedFlbit;
                break;
            case Opcode::S_FLBIT_I32_B64:
                function = PairFunction::Flbit;
                break;
            default:
                return bad();
            }
            const bool extract =
                function == PairFunction::ExtractS || function == PairFunction::ExtractU;
            const bool binary = function <= PairFunction::Sar || extract;
            const bool writes_pair = binary || function == PairFunction::ReverseBits ||
                                     function == PairFunction::QuadMask;
            const auto lhs = MaskSource(a);
            const auto dest = writes_pair   ? MaskSource(dst, true)
                              : Scalar(dst) ? std::optional<Word>{dst.code}
                                            : std::nullopt;
            const auto rhs = binary ? EncodeOperand(b, false)
                                    : std::optional{EncodedOperand{OperandKind::Immediate, 0}};
            if (!lhs || !dest || !rhs)
                return bad();
            op = {Op::PairAlu, *dest, *lhs, rhs->value,
                  static_cast<Mask>(function) | (static_cast<Mask>(rhs->kind) << 8)};
            break;
        }
        case Opcode::V_MOV_B32:
            if (!Vector(dst)) {
                return bad();
            }
            if (Vector(a) || Scalar(a)) {
                op = {Op::VMove, dst.code, a.code, Scalar(a) ? 1u : 0u};
            } else if (const auto imm = Immediate(a)) {
                op = {Op::VImm, dst.code, 0, 0, *imm};
            } else if (const auto special = MaskWord(a)) {
                op = {Op::SpecialMove, 256u + dst.code, *special,
                      static_cast<Word>(OperandKind::MaskWord)};
            } else {
                return bad();
            }
            break;
        case Opcode::S_CMPK_EQ_I32:
        case Opcode::S_CMPK_LG_I32:
        case Opcode::S_CMPK_GT_I32:
        case Opcode::S_CMPK_GE_I32:
        case Opcode::S_CMPK_LT_I32:
        case Opcode::S_CMPK_LE_I32:
        case Opcode::S_CMPK_EQ_U32:
        case Opcode::S_CMPK_LG_U32:
        case Opcode::S_CMPK_GT_U32:
        case Opcode::S_CMPK_GE_U32:
        case Opcode::S_CMPK_LT_U32:
        case Opcode::S_CMPK_LE_U32: {
            const auto lhs = EncodeOperand(dst, false);
            if (!lhs)
                return bad();
            const bool signed_compare = inst.opcode <= Opcode::S_CMPK_LE_I32;
            const auto first = signed_compare ? Opcode::S_CMPK_EQ_I32 : Opcode::S_CMPK_EQ_U32;
            const auto offset = static_cast<Word>(inst.opcode) - static_cast<Word>(first);
            constexpr std::array<Word, 6> predicates{2, 5, 4, 6, 1, 3};
            const auto immediate = signed_compare
                                       ? static_cast<Word>(static_cast<std::int32_t>(
                                             static_cast<std::int16_t>(inst.control.sopk.simm)))
                                       : static_cast<std::uint16_t>(inst.control.sopk.simm);
            op = {Op::ScalarCompare, 0, lhs->value, immediate,
                  CompareControl(predicates[offset], signed_compare, false, lhs->kind,
                                 OperandKind::Immediate)};
            break;
        }
        case Opcode::S_BITSET0_B64:
        case Opcode::S_BITSET1_B64: {
            const auto index = EncodeOperand(a, false);
            const auto pair = MaskSource(dst, true);
            if (!index || !pair)
                return bad();
            const auto fn = inst.opcode == Opcode::S_BITSET0_B64 ?
                PairFunction::BitClear : PairFunction::BitSet;
            op = {Op::PairAlu, *pair, *pair, index->value,
                  static_cast<Mask>(fn) | (static_cast<Mask>(index->kind) << 8)};
            break;
        }
        case Opcode::S_BITSET0_B32:
        case Opcode::S_BITSET1_B32: {
            const auto index = EncodeOperand(a, false);
            if (!Scalar(dst) || !index)
                return bad();
            const auto function = inst.opcode == Opcode::S_BITSET0_B32 ?
                AluFunction::BitClear : AluFunction::BitSet;
            op = {Op::ScalarAlu, dst.code, dst.code, index->value,
                  AluControl(function, OperandKind::Scalar, index->kind)};
            break;
        }
        case Opcode::S_BITCMP0_B32:
        case Opcode::S_BITCMP1_B32:
        case Opcode::S_BITCMP0_B64:
        case Opcode::S_BITCMP1_B64: {
            const bool wide =
                inst.opcode == Opcode::S_BITCMP0_B64 || inst.opcode == Opcode::S_BITCMP1_B64;
            const bool expected =
                inst.opcode == Opcode::S_BITCMP1_B32 || inst.opcode == Opcode::S_BITCMP1_B64;
            auto lhs = EncodeOperand(a, false);
            if (wide) {
                const auto pair = MaskSource(a);
                if (!pair)
                    return bad();
                lhs = EncodedOperand{OperandKind::Immediate, *pair};
            }
            const auto rhs = EncodeOperand(b, false);
            if (!lhs || !rhs)
                return bad();
            op = {Op::ScalarBitCompare, 0, lhs->value, rhs->value,
                  BitCompareControl(expected, wide, lhs->kind, rhs->kind)};
            break;
        }
        case Opcode::S_CMP_LT_I32:
        case Opcode::S_CMP_EQ_I32:
        case Opcode::S_CMP_LE_I32:
        case Opcode::S_CMP_GT_I32:
        case Opcode::S_CMP_LG_I32:
        case Opcode::S_CMP_GE_I32:
        case Opcode::S_CMP_LT_U32:
        case Opcode::S_CMP_EQ_U32:
        case Opcode::S_CMP_LE_U32:
        case Opcode::S_CMP_GT_U32:
        case Opcode::S_CMP_LG_U32:
        case Opcode::S_CMP_GE_U32: {
            unsigned predicate{};
            bool signed_compare{};
            switch (inst.opcode) {
            case Opcode::S_CMP_LT_I32:
                predicate = 1;
                signed_compare = true;
                break;
            case Opcode::S_CMP_EQ_I32:
                predicate = 2;
                signed_compare = true;
                break;
            case Opcode::S_CMP_LE_I32:
                predicate = 3;
                signed_compare = true;
                break;
            case Opcode::S_CMP_GT_I32:
                predicate = 4;
                signed_compare = true;
                break;
            case Opcode::S_CMP_LG_I32:
                predicate = 5;
                signed_compare = true;
                break;
            case Opcode::S_CMP_GE_I32:
                predicate = 6;
                signed_compare = true;
                break;
            case Opcode::S_CMP_LT_U32:
                predicate = 1;
                signed_compare = false;
                break;
            case Opcode::S_CMP_EQ_U32:
                predicate = 2;
                signed_compare = false;
                break;
            case Opcode::S_CMP_LE_U32:
                predicate = 3;
                signed_compare = false;
                break;
            case Opcode::S_CMP_GT_U32:
                predicate = 4;
                signed_compare = false;
                break;
            case Opcode::S_CMP_LG_U32:
                predicate = 5;
                signed_compare = false;
                break;
            case Opcode::S_CMP_GE_U32:
                predicate = 6;
                signed_compare = false;
                break;
            default:
                return bad();
            }
            const auto lhs = EncodeOperand(a, false), rhs = EncodeOperand(b, false);
            if (!lhs || !rhs)
                return bad();
            op = {Op::ScalarCompare, 0, lhs->value, rhs->value,
                  CompareControl(predicate, signed_compare, false, lhs->kind, rhs->kind)};
            break;
        }
        case Opcode::V_CMP_CLASS_F32:
        case Opcode::V_CMPX_CLASS_F32:
        case Opcode::V_CMP_CLASS_F64:
        case Opcode::V_CMPX_CLASS_F64: {
            const bool wide=inst.opcode==Opcode::V_CMP_CLASS_F64||
                            inst.opcode==Opcode::V_CMPX_CLASS_F64;
            const bool update=inst.opcode==Opcode::V_CMPX_CLASS_F32||
                              inst.opcode==Opcode::V_CMPX_CLASS_F64;
            const auto rhs=EncodeOperand(b,true);
            if(!rhs||inst.dst[1].field!=F::VccLo||inst.encoding!=Gcn::InstEncoding::VOPC)
                return bad();
            if(wide){
                const auto lhs=EncodeWideOperand(a,false);
                if(!lhs)return bad();
                op={Op::FloatClass,0,lhs->token,rhs->value,
                    1u|(Word(update)<<1)|(Word(lhs->vector)<<2)|
                    (static_cast<Word>(rhs->kind)<<4)};
            }else{
                const auto lhs=EncodeOperand(a,true);
                if(!lhs)return bad();
                op={Op::FloatClass,0,lhs->value,rhs->value,
                    (Word(update)<<1)|(static_cast<Word>(lhs->kind)<<2)|
                    (static_cast<Word>(rhs->kind)<<4)};
            }
            break;
        }
        case Opcode::V_CMP_F_I64:
        case Opcode::V_CMP_LT_I64:
        case Opcode::V_CMP_EQ_I64:
        case Opcode::V_CMP_LE_I64:
        case Opcode::V_CMP_GT_I64:
        case Opcode::V_CMP_NE_I64:
        case Opcode::V_CMP_GE_I64:
        case Opcode::V_CMP_TRU_I64:
        case Opcode::V_CMPX_F_I64:
        case Opcode::V_CMPX_LT_I64:
        case Opcode::V_CMPX_EQ_I64:
        case Opcode::V_CMPX_LE_I64:
        case Opcode::V_CMPX_GT_I64:
        case Opcode::V_CMPX_NE_I64:
        case Opcode::V_CMPX_GE_I64:
        case Opcode::V_CMPX_TRU_I64:
        case Opcode::V_CMP_F_U64:
        case Opcode::V_CMP_LT_U64:
        case Opcode::V_CMP_EQ_U64:
        case Opcode::V_CMP_LE_U64:
        case Opcode::V_CMP_GT_U64:
        case Opcode::V_CMP_NE_U64:
        case Opcode::V_CMP_GE_U64:
        case Opcode::V_CMP_TRU_U64:
        case Opcode::V_CMPX_F_U64:
        case Opcode::V_CMPX_LT_U64:
        case Opcode::V_CMPX_EQ_U64:
        case Opcode::V_CMPX_LE_U64:
        case Opcode::V_CMPX_GT_U64:
        case Opcode::V_CMPX_NE_U64:
        case Opcode::V_CMPX_GE_U64:
        case Opcode::V_CMPX_TRU_U64: {
            const auto lhs=EncodeWideOperand(a,false),rhs=EncodeWideOperand(b,false);
            const Word opcode=static_cast<Word>(inst.opcode);
            const Word first=static_cast<Word>(Opcode::V_CMP_F_I64);
            const bool signed_compare=opcode>=first&&opcode<=first+23;
            const Word pred=opcode-static_cast<Word>(signed_compare?Opcode::V_CMP_F_I64:
                                                                   Opcode::V_CMP_F_U64);
            const auto mask = EncodeVectorMask(inst.dst[1]);
            if(!lhs||!rhs||!mask||
               (inst.encoding!=Gcn::InstEncoding::VOPC&&inst.encoding!=Gcn::InstEncoding::VOP3)||
               (inst.encoding==Gcn::InstEncoding::VOPC&&*mask))
                return bad();
            op={Op::Int64Compare,*mask,lhs->token,rhs->token,
                Mask{pred&23u}|(Mask{signed_compare}<<3)|(Mask{lhs->vector}<<5)|
                (Mask{rhs->vector}<<6)};
            break;
        }
        case Opcode::V_READLANE_B32:
        case Opcode::V_READFIRSTLANE_B32: {
            const bool first = inst.opcode == Opcode::V_READFIRSTLANE_B32;
            const auto lane = first ? std::optional{EncodedOperand{OperandKind::Immediate, 0}}
                                    : EncodeOperand(b, false);
            if (!Scalar(dst) || !Vector(a) || !lane ||
                (lane->kind != OperandKind::Immediate && lane->kind != OperandKind::Scalar)) {
                return bad();
            }
            op = {first ? Op::ReadFirstLane : Op::ReadLane, dst.code, a.code, lane->value,
                  first ? 0u : static_cast<Word>(lane->kind == OperandKind::Immediate)};
            break;
        }
        case Opcode::V_CLREXCP:
            if (inst.encoding != Gcn::InstEncoding::VOP1 &&
                inst.encoding != Gcn::InstEncoding::VOP3)
                return bad();
            op = {Op::ClearExceptions};
            break;
        case Opcode::V_WRITELANE_B32: {
            const auto value = EncodeOperand(a, false), lane = EncodeOperand(b, false);
            const auto legal = [](const auto& operand) {
                return operand && (operand->kind == OperandKind::Immediate ||
                                   operand->kind == OperandKind::Scalar);
            };
            if (!Vector(dst) || !legal(value) || !legal(lane))
                return bad();
            const Word flags = Word{value->kind == OperandKind::Immediate} |
                               (Word{lane->kind == OperandKind::Immediate} << 1);
            op = {Op::WriteLane, dst.code, value->value, lane->value, flags};
            break;
        }
        case Opcode::DS_SWIZZLE_B32:
            if (inst.control.ds.gds || !Vector(dst) || !Vector(a))
                return bad();
            op = {Op::Swizzle, dst.code, a.code, 0,
                  Word(inst.control.ds.offset0) | (Word(inst.control.ds.offset1) << 8)};
            break;
        case Opcode::DS_READ_B32:
        case Opcode::DS_WRITE_B32:
        case Opcode::DS_ADD_RTN_U32: {
            const bool read = inst.opcode == Opcode::DS_READ_B32;
            const bool write = inst.opcode == Opcode::DS_WRITE_B32;
            if (!Vector(a) || (!read && !Vector(b)) ||
                (!write && !Vector(dst))) {
                return bad();
            }
            const auto offset =
                (Word(inst.control.ds.offset1) << 8) | Word(inst.control.ds.offset0);
            if (inst.control.ds.gds) {
                result.uses_gds = true;
                result.writes_gds |= !read;
                const Word flags =
                    read ? 0u : write ? GdsWrite
                                      : GdsWrite | GdsAtomic | GdsReturn |
                                            (static_cast<Word>(AtomicFunction::Add) <<
                                             GdsFunctionShift);
                op = {Op::GdsAccess32, write ? 0u : dst.code, a.code, read ? 0u : b.code,
                      offset | flags};
                break;
            }
            op = {read    ? Op::LdsRead32
                  : write ? Op::LdsWrite32
                          : Op::LdsAtomicAdd32,
                  write ? 0u : dst.code, a.code, read ? 0u : b.code, offset};
            break;
        }
        case Opcode::DS_READ_B96:
        case Opcode::DS_READ_B128:
        case Opcode::DS_WRITE_B96:
        case Opcode::DS_WRITE_B128: {
            const bool store = inst.opcode == Opcode::DS_WRITE_B96 ||
                               inst.opcode == Opcode::DS_WRITE_B128;
            const Word regs = inst.control.ds.size / sizeof(Word);
            const auto& tuple = store ? b : dst;
            if (!Vector(a) || !Vector(tuple) || regs < 3 || regs > 4 ||
                tuple.code > VectorRegisters - regs)
                return bad();
            const Word offset = Word(inst.control.ds.offset0) | (Word(inst.control.ds.offset1) << 8);
            if (inst.control.ds.gds) {
                result.uses_gds = true;
                result.writes_gds |= store;
                const Word flags = offset | (store ? GdsWrite : 0u);
                op = {Op::GdsAccess32, store ? 0u : dst.code, a.code,
                      store ? b.code : 0u, Mask{flags} | (Mask{GdsWideControl(regs)} << 32)};
                break;
            }
            const Word flags = offset | (Word{store} << 18) | ((regs - 2) << 22);
            op = {Op::LdsTransfer, store ? 0u : dst.code, a.code, store ? b.code : 0u, flags};
            break;
        }
        case Opcode::DS_WRXCHG2_RTN_B32:
        case Opcode::DS_WRXCHG2ST64_RTN_B32:
        case Opcode::DS_WRXCHG2_RTN_B64:
        case Opcode::DS_WRXCHG2ST64_RTN_B64: {
            const bool wide = inst.opcode == Opcode::DS_WRXCHG2_RTN_B64 ||
                              inst.opcode == Opcode::DS_WRXCHG2ST64_RTN_B64;
            const bool stride64 = inst.opcode == Opcode::DS_WRXCHG2ST64_RTN_B32 ||
                                  inst.opcode == Opcode::DS_WRXCHG2ST64_RTN_B64;
            const Word width = wide ? 2u : 1u;
            const auto& second = inst.src[2];
            // Equal-offset exchange ordering is not established by the guest profile.
            if (inst.control.ds.offset0 == inst.control.ds.offset1 ||
                !Vector(a) || !Vector(b) || !Vector(second) || !Vector(dst) ||
                b.code > VectorRegisters - width || second.code > VectorRegisters - width ||
                dst.code > VectorRegisters - 2 * width)
                return bad();
            if (inst.control.ds.gds) {
                const Word flags = Word(inst.control.ds.offset0) |
                                   (Word(inst.control.ds.offset1) << 8) |
                                   GdsWrite | GdsAtomic | GdsReturn |
                                   (Word(AtomicFunction::Swap) << GdsFunctionShift);
                result.uses_gds = true;
                result.writes_gds = true;
                op = {wide ? Op::GdsAccess64 : Op::GdsAccess32,
                      dst.code, a.code, b.code,
                      Mask{flags} | (Mask{GdsPairControl(stride64, second.code)} << 32)};
                break;
            }
            const Word flags = Word(inst.control.ds.offset0) |
                               (Word(inst.control.ds.offset1) << 8) |
                               ((wide ? 3u : 2u) << 16) | (1u << 18) | (1u << 20) |
                               (Word{stride64} << 21) | (Word{second.code} << 24);
            op = {Op::LdsTransfer, dst.code, a.code, b.code, (Mask{1} << 32) | flags};
            break;
        }
        case Opcode::DS_READ_I8:
        case Opcode::DS_READ_U8:
        case Opcode::DS_READ_I16:
        case Opcode::DS_READ_U16:
        case Opcode::DS_WRITE_B8:
        case Opcode::DS_WRITE_B16:
        case Opcode::DS_READ2_B32:
        case Opcode::DS_READ2_B64:
        case Opcode::DS_READ2ST64_B32:
        case Opcode::DS_READ2ST64_B64:
        case Opcode::DS_WRITE2_B32:
        case Opcode::DS_WRITE2_B64:
        case Opcode::DS_WRITE2ST64_B32:
        case Opcode::DS_WRITE2ST64_B64: {
            Word log_size{};
            bool store = false, sign = false, dual = false, stride64 = false;
            switch (inst.opcode) {
            case Opcode::DS_READ_I8:
                sign = true;
                break;
            case Opcode::DS_READ_U8:
                break;
            case Opcode::DS_READ_I16:
                sign = true;
                log_size = 1;
                break;
            case Opcode::DS_READ_U16:
                log_size = 1;
                break;
            case Opcode::DS_WRITE_B8:
                store = true;
                break;
            case Opcode::DS_WRITE_B16:
                store = true;
                log_size = 1;
                break;
            case Opcode::DS_READ2_B32:
                dual = true;
                log_size = 2;
                break;
            case Opcode::DS_READ2_B64:
                dual = true;
                log_size = 3;
                break;
            case Opcode::DS_READ2ST64_B32:
                dual = stride64 = true;
                log_size = 2;
                break;
            case Opcode::DS_READ2ST64_B64:
                dual = stride64 = true;
                log_size = 3;
                break;
            case Opcode::DS_WRITE2_B32:
                store = dual = true;
                log_size = 2;
                break;
            case Opcode::DS_WRITE2_B64:
                store = dual = true;
                log_size = 3;
                break;
            case Opcode::DS_WRITE2ST64_B32:
                store = dual = stride64 = true;
                log_size = 2;
                break;
            case Opcode::DS_WRITE2ST64_B64:
                store = dual = stride64 = true;
                log_size = 3;
                break;
            default:
                return bad();
            }
            const Word regs = log_size == 3 ? 2 : 1;
            const auto& second = inst.src[2];
            const bool has_second_data =
                store && dual && inst.control.ds.offset0 != inst.control.ds.offset1;
            if (inst.control.ds.gds) {
                // Dual GDS addresses use the same byte interval in M0 as
                // the single-address forms. Preserve each encoded offset.
                if (!Vector(a))
                    return bad();
                if (!dual) {
                    if ((store ? !Vector(b) : !Vector(dst)) || log_size > 1)
                        return bad();
                    const Word offset = Word(inst.control.ds.offset0) |
                                        (Word(inst.control.ds.offset1) << 8);
                    const Word flags = offset | (store ? GdsWrite : 0u);
                    result.uses_gds = true;
                    result.writes_gds |= store;
                    op = {Op::GdsAccess32, store ? 0u : dst.code, a.code,
                          store ? b.code : 0u, Mask{flags} |
                          (Mask{GdsNarrowControl(log_size == 1, sign)} << 32)};
                    break;
                }
                // Equal-offset degenerations need a guest return/ordering contract.
                if (inst.control.ds.offset0 == inst.control.ds.offset1 ||
                    (store ? !has_second_data || !Vector(b) || !Vector(second) ||
                                 b.code > VectorRegisters - regs ||
                                 second.code > VectorRegisters - regs
                           : !Vector(dst) || dst.code > VectorRegisters - 2 * regs))
                    return bad();
                const Word flags = Word(inst.control.ds.offset0) |
                                   (Word(inst.control.ds.offset1) << 8) |
                                   (store ? GdsWrite : 0u);
                const Word pair = GdsPairControl(stride64, store ? second.code : 0u);
                result.uses_gds = true;
                result.writes_gds |= store;
                op = {regs == 2 ? Op::GdsAccess64 : Op::GdsAccess32,
                      store ? 0u : dst.code, a.code, store ? b.code : 0u,
                      Mask{flags} | (Mask{pair} << 32)};
                break;
            }
            if (!Vector(a) ||
                (store ? !Vector(b) || b.code > VectorRegisters - regs ||
                             (has_second_data &&
                              (!Vector(second) || second.code > VectorRegisters - regs))
                       : !Vector(dst) || dst.code > VectorRegisters - regs * (dual ? 2 : 1)))
                return bad();
            const Word flags =
                Word(inst.control.ds.offset0) | (Word(inst.control.ds.offset1) << 8) |
                (log_size << 16) | (Word{store} << 18) | (Word{sign} << 19) | (Word{dual} << 20) |
                (Word{stride64} << 21) | (has_second_data ? Word{second.code} << 24 : 0u);
            op = {Op::LdsTransfer, store ? 0u : dst.code, a.code, store ? b.code : 0u, flags};
            break;
        }
        case Opcode::DS_READ_B64:
        case Opcode::DS_WRITE_B64:
        case Opcode::DS_ADD_U32:
        case Opcode::DS_SUB_U32:
        case Opcode::DS_RSUB_U32:
        case Opcode::DS_SUB_RTN_U32:
        case Opcode::DS_RSUB_RTN_U32:
        case Opcode::DS_INC_U32:
        case Opcode::DS_INC_RTN_U32:
        case Opcode::DS_DEC_U32:
        case Opcode::DS_DEC_RTN_U32:
        case Opcode::DS_MIN_F32:
        case Opcode::DS_MAX_F32:
        case Opcode::DS_MIN_RTN_F32:
        case Opcode::DS_MAX_RTN_F32:
        case Opcode::DS_MIN_F64:
        case Opcode::DS_MAX_F64:
        case Opcode::DS_MIN_RTN_F64:
        case Opcode::DS_MAX_RTN_F64:
        case Opcode::DS_MIN_I32:
        case Opcode::DS_MIN_RTN_I32:
        case Opcode::DS_MAX_I32:
        case Opcode::DS_MAX_RTN_I32:
        case Opcode::DS_MIN_U32:
        case Opcode::DS_MIN_RTN_U32:
        case Opcode::DS_MAX_U32:
        case Opcode::DS_MAX_RTN_U32:
        case Opcode::DS_AND_B32:
        case Opcode::DS_AND_RTN_B32:
        case Opcode::DS_OR_B32:
        case Opcode::DS_OR_RTN_B32:
        case Opcode::DS_XOR_B32:
        case Opcode::DS_XOR_RTN_B32:
        case Opcode::DS_CMPST_B32:
        case Opcode::DS_CMPST_RTN_B32:
        case Opcode::DS_ADD_U64:
        case Opcode::DS_ADD_RTN_U64:
        case Opcode::DS_SUB_U64:
        case Opcode::DS_RSUB_U64:
        case Opcode::DS_SUB_RTN_U64:
        case Opcode::DS_RSUB_RTN_U64:
        case Opcode::DS_INC_U64:
        case Opcode::DS_INC_RTN_U64:
        case Opcode::DS_DEC_U64:
        case Opcode::DS_DEC_RTN_U64:
        case Opcode::DS_MIN_I64:
        case Opcode::DS_MIN_RTN_I64:
        case Opcode::DS_MAX_I64:
        case Opcode::DS_MAX_RTN_I64:
        case Opcode::DS_MIN_U64:
        case Opcode::DS_MIN_RTN_U64:
        case Opcode::DS_MAX_U64:
        case Opcode::DS_MAX_RTN_U64:
        case Opcode::DS_AND_B64:
        case Opcode::DS_AND_RTN_B64:
        case Opcode::DS_OR_B64:
        case Opcode::DS_OR_RTN_B64:
        case Opcode::DS_XOR_B64:
        case Opcode::DS_XOR_RTN_B64:
        case Opcode::DS_CMPST_B64:
        case Opcode::DS_CMPST_RTN_B64:
        case Opcode::DS_WRXCHG_RTN_B32:
        case Opcode::DS_WRXCHG_RTN_B64:
        case Opcode::DS_WRAP_RTN_B32:
        case Opcode::DS_MSKOR_B32:
        case Opcode::DS_MSKOR_RTN_B32:
        case Opcode::DS_MSKOR_B64:
        case Opcode::DS_MSKOR_RTN_B64:
        case Opcode::DS_CMPST_F32:
        case Opcode::DS_CMPST_RTN_F32:
        case Opcode::DS_CMPST_F64:
        case Opcode::DS_CMPST_RTN_F64:
        case Opcode::DS_CONDXCHG32_RTN_B64:
        case Opcode::DS_CONDXCHG32_RTN_B128: {
            bool wide = false, rtn = false;
            const bool wide128 = inst.opcode == Opcode::DS_CONDXCHG32_RTN_B128;
            Word kind = 2;
            AtomicFunction fn{};
            switch (inst.opcode) {
            case Opcode::DS_READ_B64:
                wide = true;
                kind = 0;
                break;
            case Opcode::DS_WRITE_B64:
                wide = true;
                kind = 1;
                break;
            case Opcode::DS_ADD_U32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::Add;
                break;
            case Opcode::DS_SUB_U32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::Sub;
                break;
            case Opcode::DS_RSUB_U32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::RSub;
                break;
            case Opcode::DS_SUB_RTN_U32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::Sub;
                break;
            case Opcode::DS_RSUB_RTN_U32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::RSub;
                break;
            case Opcode::DS_INC_U32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::Inc;
                break;
            case Opcode::DS_INC_RTN_U32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::Inc;
                break;
            case Opcode::DS_DEC_U32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::Dec;
                break;
            case Opcode::DS_DEC_RTN_U32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::Dec;
                break;
            case Opcode::DS_MIN_F32:
            case Opcode::DS_MIN_RTN_F32:
                wide = false;
                rtn = inst.opcode == Opcode::DS_MIN_RTN_F32;
                fn = AtomicFunction::MinF;
                break;
            case Opcode::DS_MAX_F32:
            case Opcode::DS_MAX_RTN_F32:
                wide = false;
                rtn = inst.opcode == Opcode::DS_MAX_RTN_F32;
                fn = AtomicFunction::MaxF;
                break;
            case Opcode::DS_MIN_F64:
            case Opcode::DS_MIN_RTN_F64:
                wide = true;
                rtn = inst.opcode == Opcode::DS_MIN_RTN_F64;
                fn = AtomicFunction::MinF;
                break;
            case Opcode::DS_MAX_F64:
            case Opcode::DS_MAX_RTN_F64:
                wide = true;
                rtn = inst.opcode == Opcode::DS_MAX_RTN_F64;
                fn = AtomicFunction::MaxF;
                break;
            case Opcode::DS_MIN_I32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::MinS;
                break;
            case Opcode::DS_MIN_RTN_I32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::MinS;
                break;
            case Opcode::DS_MAX_I32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::MaxS;
                break;
            case Opcode::DS_MAX_RTN_I32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::MaxS;
                break;
            case Opcode::DS_MIN_U32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::MinU;
                break;
            case Opcode::DS_MIN_RTN_U32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::MinU;
                break;
            case Opcode::DS_MAX_U32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::MaxU;
                break;
            case Opcode::DS_MAX_RTN_U32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::MaxU;
                break;
            case Opcode::DS_AND_B32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::And;
                break;
            case Opcode::DS_AND_RTN_B32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::And;
                break;
            case Opcode::DS_OR_B32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::Or;
                break;
            case Opcode::DS_OR_RTN_B32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::Or;
                break;
            case Opcode::DS_XOR_B32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::Xor;
                break;
            case Opcode::DS_XOR_RTN_B32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::Xor;
                break;
            case Opcode::DS_CMPST_B32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::CmpSwap;
                break;
            case Opcode::DS_CMPST_RTN_B32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::CmpSwap;
                break;
            case Opcode::DS_ADD_U64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::Add;
                break;
            case Opcode::DS_ADD_RTN_U64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::Add;
                break;
            case Opcode::DS_SUB_U64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::Sub;
                break;
            case Opcode::DS_RSUB_U64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::RSub;
                break;
            case Opcode::DS_SUB_RTN_U64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::Sub;
                break;
            case Opcode::DS_RSUB_RTN_U64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::RSub;
                break;
            case Opcode::DS_INC_U64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::Inc;
                break;
            case Opcode::DS_INC_RTN_U64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::Inc;
                break;
            case Opcode::DS_DEC_U64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::Dec;
                break;
            case Opcode::DS_DEC_RTN_U64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::Dec;
                break;
            case Opcode::DS_MIN_I64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::MinS;
                break;
            case Opcode::DS_MIN_RTN_I64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::MinS;
                break;
            case Opcode::DS_MAX_I64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::MaxS;
                break;
            case Opcode::DS_MAX_RTN_I64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::MaxS;
                break;
            case Opcode::DS_MIN_U64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::MinU;
                break;
            case Opcode::DS_MIN_RTN_U64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::MinU;
                break;
            case Opcode::DS_MAX_U64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::MaxU;
                break;
            case Opcode::DS_MAX_RTN_U64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::MaxU;
                break;
            case Opcode::DS_AND_B64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::And;
                break;
            case Opcode::DS_AND_RTN_B64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::And;
                break;
            case Opcode::DS_OR_B64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::Or;
                break;
            case Opcode::DS_OR_RTN_B64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::Or;
                break;
            case Opcode::DS_XOR_B64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::Xor;
                break;
            case Opcode::DS_XOR_RTN_B64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::Xor;
                break;
            case Opcode::DS_CMPST_B64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::CmpSwap;
                break;
            case Opcode::DS_CMPST_RTN_B64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::CmpSwap;
                break;
            case Opcode::DS_WRAP_RTN_B32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::Wrap;
                break;
            case Opcode::DS_MSKOR_B32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::MaskedOr;
                break;
            case Opcode::DS_MSKOR_RTN_B32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::MaskedOr;
                break;
            case Opcode::DS_MSKOR_B64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::MaskedOr;
                break;
            case Opcode::DS_MSKOR_RTN_B64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::MaskedOr;
                break;
            case Opcode::DS_CMPST_F32:
                wide = false;
                rtn = false;
                fn = AtomicFunction::CmpSwapF;
                break;
            case Opcode::DS_CMPST_RTN_F32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::CmpSwapF;
                break;
            case Opcode::DS_CMPST_F64:
                wide = true;
                rtn = false;
                fn = AtomicFunction::CmpSwapF;
                break;
            case Opcode::DS_CMPST_RTN_F64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::CmpSwapF;
                break;
            case Opcode::DS_CONDXCHG32_RTN_B64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::ConditionalExchange;
                break;
            case Opcode::DS_CONDXCHG32_RTN_B128:
                wide = true;
                rtn = true;
                fn = AtomicFunction::ConditionalExchange;
                break;
            case Opcode::DS_WRXCHG_RTN_B32:
                wide = false;
                rtn = true;
                fn = AtomicFunction::Swap;
                break;
            case Opcode::DS_WRXCHG_RTN_B64:
                wide = true;
                rtn = true;
                fn = AtomicFunction::Swap;
                break;
            default:
                return bad();
            }
            const bool read = kind == 0;
            const bool cmp = kind == 2 && AtomicTwoOperand(fn);
            const auto& value = cmp ? inst.src[2] : b;
            const Word width = wide128 ? 4u : wide ? 2u : 1u;
            if (!Vector(a) ||
                (!read && (!Vector(value) || value.code > VectorRegisters - width)) ||
                ((read || rtn) && (!Vector(dst) || dst.code > VectorRegisters - width)) ||
                (cmp && (!Vector(b) || b.code > VectorRegisters - width)))
                return bad();
            const Word offset =
                (Word(inst.control.ds.offset1) << 8) | Word(inst.control.ds.offset0);
            if (inst.control.ds.gds) {
                result.uses_gds = true;
                result.writes_gds |= !read;
                const Word flags = offset | (read ? 0u : GdsWrite) |
                                   (kind == 2 ? GdsAtomic | (rtn ? GdsReturn : 0u) |
                                                    (EncodeDataShareAtomic(fn) << GdsFunctionShift) |
                                                    (cmp ? Word{b.code} << GdsCompareShift : 0u)
                                              : 0u);
                const Word extension = wide128 ? GdsWideTransfer | GdsWide128 |
                                                       DataShareAtomicExtension(fn)
                                                 : DataShareAtomicExtension(fn);
                op = {wide ? Op::GdsAccess64 : Op::GdsAccess32, read || rtn ? dst.code : 0u,
                      a.code, read ? 0u : value.code,
                      flags | (Mask{extension} << 32)};
                break;
            }
            const Word flags = offset | (Word{wide} << 16) | (kind << 17) | (Word{rtn} << 19) |
                               (kind == 2 ? (EncodeDataShareAtomic(fn) << 20) : 0u) |
                               (cmp ? Word{b.code} << 24 : 0u);
            op = {Op::LdsWideAccess, read || rtn ? dst.code : 0u, a.code, read ? 0u : value.code,
                  flags | (Mask{DataShareAtomicExtension(fn) |
                                 (wide128 ? LdsAtomicWide128 : 0u)} << 32)};
            break;
        }
        case Opcode::V_QSAD_PK_U16_U8:
        case Opcode::V_MQSAD_PK_U16_U8:
        case Opcode::V_MQSAD_U32_U8: {
            const auto fn = inst.opcode == Opcode::V_QSAD_PK_U16_U8 ? QuadSadFunction::Packed :
                            inst.opcode == Opcode::V_MQSAD_PK_U16_U8 ? QuadSadFunction::MaskedPacked :
                                                                      QuadSadFunction::MaskedWide;
            const Word count = QuadSadWords(fn);
            const auto ref = EncodeWideOperand(a, false);
            const auto query = EncodeOperand(b, true);
            const auto& acc = inst.src[2];
            const bool acc_vector = Vector(acc);
            // Clamp and arbitrary wide constants are not silently lowered
            // to wrapping accumulators. Only explicit register tuples
            // (and the supported reference inline operand) are admitted.
            if (inst.encoding != Gcn::InstEncoding::VOP3 || !Vector(dst) ||
                dst.code > VectorRegisters - count || !ref || !query ||
                (!acc_vector && !Scalar(acc)) ||
                acc.code > (acc_vector ? VectorRegisters : Gcn::ScalarGPRMax + 1u) - count)
                return bad();
            const Word control = static_cast<Word>(fn) | (Word(ref->vector) << 2) |
                                 (static_cast<Word>(query->kind) << 3) |
                                 (Word(acc_vector) << 5);
            op = {Op::VectorQuadSad, dst.code, ref->token, query->value,
                  Mask{acc.code} | (Mask{control} << 32)};
            break;
        }
        case Opcode::V_MAD_U32_U24:
        case Opcode::V_MAD_I32_I24:
        case Opcode::V_BFE_U32:
        case Opcode::V_BFE_I32:
        case Opcode::V_SAD_U32:
        case Opcode::V_SAD_U8:
        case Opcode::V_SAD_U16:
        case Opcode::V_SAD_HI_U8:
        case Opcode::V_MSAD_U8:
        case Opcode::V_LERP_U8:
        case Opcode::V_CVT_PK_U8_F32:
        case Opcode::V_LSHL_ADD_U32:
        case Opcode::V_ADD_LSHL_U32:
        case Opcode::V_ADD3_U32:
        case Opcode::V_LSHL_OR_B32:
        case Opcode::V_AND_OR_B32:
        case Opcode::V_OR3_B32:
        case Opcode::V_BFI_B32:
        case Opcode::V_ALIGNBIT_B32:
        case Opcode::V_ALIGNBYTE_B32:
        case Opcode::V_MIN3_U32:
        case Opcode::V_MAX3_U32:
        case Opcode::V_MED3_U32:
        case Opcode::V_MIN3_I32:
        case Opcode::V_MAX3_I32:
        case Opcode::V_MED3_I32:
        case Opcode::V_CUBEID_F32:
        case Opcode::V_CUBESC_F32:
        case Opcode::V_CUBETC_F32:
        case Opcode::V_CUBEMA_F32: {
            TernaryFunction fn{};
            switch (inst.opcode) {
            case Opcode::V_MAD_U32_U24:
                fn = TernaryFunction::Mad24U;
                break;
            case Opcode::V_MAD_I32_I24:
                fn = TernaryFunction::Mad24S;
                break;
            case Opcode::V_BFE_U32:
                fn = TernaryFunction::ExtractU;
                break;
            case Opcode::V_BFE_I32:
                fn = TernaryFunction::ExtractS;
                break;
            case Opcode::V_SAD_U32:
                fn = TernaryFunction::SadU;
                break;
            case Opcode::V_SAD_U8:
                fn = TernaryFunction::Sad8;
                break;
            case Opcode::V_SAD_U16:
                fn = TernaryFunction::Sad16;
                break;
            case Opcode::V_SAD_HI_U8:
                fn = TernaryFunction::SadHigh8;
                break;
            case Opcode::V_MSAD_U8:
                fn = TernaryFunction::MaskedSad8;
                break;
            case Opcode::V_LERP_U8:
                fn = TernaryFunction::Lerp8;
                break;
            case Opcode::V_CVT_PK_U8_F32:
                fn = TernaryFunction::PackByte;
                break;
            case Opcode::V_LSHL_ADD_U32:
                fn = TernaryFunction::ShiftLeftAdd;
                break;
            case Opcode::V_ADD_LSHL_U32:
                fn = TernaryFunction::AddShiftLeft;
                break;
            case Opcode::V_ADD3_U32:
                fn = TernaryFunction::Add3;
                break;
            case Opcode::V_LSHL_OR_B32:
                fn = TernaryFunction::ShiftLeftOr;
                break;
            case Opcode::V_AND_OR_B32:
                fn = TernaryFunction::AndOr;
                break;
            case Opcode::V_OR3_B32:
                fn = TernaryFunction::Or3;
                break;
            case Opcode::V_BFI_B32:
                fn = TernaryFunction::BitInsert;
                break;
            case Opcode::V_ALIGNBIT_B32:
                fn = TernaryFunction::AlignBit;
                break;
            case Opcode::V_ALIGNBYTE_B32:
                fn = TernaryFunction::AlignByte;
                break;
            case Opcode::V_MIN3_U32:
                fn = TernaryFunction::MinU;
                break;
            case Opcode::V_MAX3_U32:
                fn = TernaryFunction::MaxU;
                break;
            case Opcode::V_MED3_U32:
                fn = TernaryFunction::MedU;
                break;
            case Opcode::V_MIN3_I32:
                fn = TernaryFunction::MinS;
                break;
            case Opcode::V_MAX3_I32:
                fn = TernaryFunction::MaxS;
                break;
            case Opcode::V_MED3_I32:
                fn = TernaryFunction::MedS;
                break;
            case Opcode::V_CUBEID_F32:
                fn = TernaryFunction::CubeFace;
                break;
            case Opcode::V_CUBESC_F32:
                fn = TernaryFunction::CubeS;
                break;
            case Opcode::V_CUBETC_F32:
                fn = TernaryFunction::CubeT;
                break;
            case Opcode::V_CUBEMA_F32:
                fn = TernaryFunction::CubeMajor;
                break;
            default:
                return bad();
            }
            const auto lhs = EncodeOperand(a, true), rhs = EncodeOperand(b, true);
            const auto third = EncodeOperand(inst.src[2], true);
            if (!Vector(dst) || !lhs || !rhs || !third)
                return bad();
            op = {Op::VectorTernary, dst.code, lhs->value, rhs->value,
                  TernaryControl(fn, lhs->kind, rhs->kind, third->kind, third->value)};
            break;
        }
        case Opcode::V_DIV_SCALE_F32:
        case Opcode::V_DIV_FMAS_F32:
        case Opcode::V_DIV_FIXUP_F32: {
            using Fn = Float32::DivisionFunction;
            const auto fn = inst.opcode == Opcode::V_DIV_SCALE_F32 ? Fn::Scale :
                            inst.opcode == Opcode::V_DIV_FMAS_F32 ? Fn::Fmas : Fn::Fixup;
            const auto lhs=EncodeOperand(a,true),rhs=EncodeOperand(b,true),
                       third=EncodeOperand(inst.src[2],true);
            const auto mask = fn==Fn::Scale ? EncodeVectorMask(inst.dst[1]) : std::optional<Word>{0};
            if(!fp32_mode||*fp32_mode>15||!Vector(dst)||!lhs||!rhs||!third||!mask)
                return bad();
            const Word control=static_cast<Word>(lhs->kind)|
                               (static_cast<Word>(rhs->kind)<<2)|
                               (static_cast<Word>(third->kind)<<4)|
                               (*fp32_mode<<6)|(static_cast<Word>(fn)<<10)|(*mask<<16);
            op={Op::Float32Divide,dst.code,lhs->value,rhs->value,
                Mask{third->value}|(Mask{control}<<32)};
            break;
        }
        case Opcode::V_DIV_SCALE_F64:
        case Opcode::V_DIV_FMAS_F64:
        case Opcode::V_DIV_FIXUP_F64: {
            using Fn=Float64::DivisionFunction;
            const auto fn=inst.opcode==Opcode::V_DIV_SCALE_F64?Fn::Scale:
                          inst.opcode==Opcode::V_DIV_FMAS_F64?Fn::Fmas:Fn::Fixup;
            const auto lhs=EncodeWideOperand(a),rhs=EncodeWideOperand(b),third=EncodeWideOperand(inst.src[2]);
            const auto mask = fn==Fn::Scale ? EncodeVectorMask(inst.dst[1]) : std::optional<Word>{0};
            if(!fp64_mode||*fp64_mode>15||!Vector(dst)||dst.code>=VectorRegisters-1||
               !lhs||!rhs||!third||!mask)return bad();
            const Word control=Word(lhs->vector)|(Word(rhs->vector)<<1)|(Word(third->vector)<<2)|(*fp64_mode<<3)|
                               (static_cast<Word>(fn)<<7)|(*mask<<16);
            op={Op::Float64Divide,dst.code,lhs->token,rhs->token,
                Mask{third->token}|(Mask{control}<<32)};
            break;
        }
        case Opcode::V_FMA_F64: {
            auto x = a, y = b, z = inst.src[2], target = dst;
            const Word mx = TakeFloatSignModifier(x), my = TakeFloatSignModifier(y),
                       mz = TakeFloatSignModifier(z);
            const auto mo = TakeFloatOutputModifier(target);
            const auto lhs=EncodeWideOperand(x),rhs=EncodeWideOperand(y),third=EncodeWideOperand(z);
            if(!fp64_mode||*fp64_mode>15||!Vector(target)||dst.code>=VectorRegisters-1||
               !lhs||!rhs||!third||!mo)return bad();
            const Word modifiers = mx | (my << 2) | (mz << 4) | (*mo << 6);
            const Word control=Word(lhs->vector)|(Word(rhs->vector)<<1)|(Word(third->vector)<<2)|
                               (*fp64_mode<<3)|(modifiers<<7);
            op={Op::Float64Fma,dst.code,lhs->token,rhs->token,
                Mask{third->token}|(Mask{control}<<32)};
            break;
        }
        case Opcode::V_FMA_F32:
        case Opcode::V_MAD_F32:
        case Opcode::V_MAC_F32:
        case Opcode::V_MAC_LEGACY_F32:
        case Opcode::V_MAD_LEGACY_F32:
        case Opcode::V_MADMK_F32:
        case Opcode::V_MADAK_F32:
        case Opcode::V_MULLIT_F32:
        case Opcode::V_CVT_PKACCUM_U8_F32:
        case Opcode::V_MIN3_F32:
        case Opcode::V_MAX3_F32:
        case Opcode::V_MED3_F32: {
            using Fn = Float32::Ternary;
            const bool mac = inst.opcode == Opcode::V_MAC_F32 ||
                             inst.opcode == Opcode::V_MAC_LEGACY_F32;
            const bool legacy = inst.opcode == Opcode::V_MAC_LEGACY_F32 ||
                                inst.opcode == Opcode::V_MAD_LEGACY_F32;
            const bool pack_byte = inst.opcode == Opcode::V_CVT_PKACCUM_U8_F32;
            const bool read_dst = mac || pack_byte;
            const auto fn = legacy ? Fn::LegacyMultiplyAdd :
                            pack_byte ? Fn::PackByteAccumulate :
                            inst.opcode == Opcode::V_MULLIT_F32 ? Fn::MultiplyLit :
                            inst.opcode == Opcode::V_FMA_F32 ? Fn::Fused :
                            inst.opcode == Opcode::V_MIN3_F32 ? Fn::Min3 :
                            inst.opcode == Opcode::V_MAX3_F32 ? Fn::Max3 :
                            inst.opcode == Opcode::V_MED3_F32 ? Fn::Median3 : Fn::MultiplyAdd;
            auto x = a, y = b, z = inst.src[2], target = dst;
            const Word mx = TakeFloatSignModifier(x);
            Word my = pack_byte ? 0 : TakeFloatSignModifier(y);
            Word mz = read_dst ? 0 : TakeFloatSignModifier(z);
            const auto mo = pack_byte ? std::optional<Word>{0} : TakeFloatOutputModifier(target);
            const auto lhs = EncodeOperand(x, true);
            auto rhs = EncodeOperand(y, true);
            auto third = read_dst
                             ? std::optional{EncodedOperand{OperandKind::Vector, Word(dst.code)}}
                             : EncodeOperand(z, true);
            if (inst.opcode == Opcode::V_MADMK_F32) {
                std::swap(rhs, third);
                std::swap(my, mz);
            }
            if (!fp32_mode || *fp32_mode > 15 || !Vector(target) || !lhs || !rhs || !third || !mo ||
                (pack_byte && inst.encoding != Gcn::InstEncoding::VOP2 &&
                 inst.encoding != Gcn::InstEncoding::VOP3))
                return bad();
            const Word control = static_cast<Word>(lhs->kind) |
                                 (static_cast<Word>(rhs->kind) << 2) |
                                 (static_cast<Word>(third->kind) << 4) | (*fp32_mode << 6) |
                                 (static_cast<Word>(fn) << 10) | (mx << 13) | (my << 15) |
                                 (mz << 17) | (*mo << 19);
            op = {Op::FloatFma, dst.code, lhs->value, rhs->value,
                  Mask{third->value} | (Mask{control} << 32)};
            break;
        }
        case Opcode::V_INTERP_P1_F32:
        case Opcode::V_INTERP_P2_F32:
        case Opcode::V_INTERP_MOV_F32: {
            const Word fn = inst.opcode == Opcode::V_INTERP_P1_F32   ? 0
                            : inst.opcode == Opcode::V_INTERP_P2_F32 ? 1
                                                                     : 2;
            const Word attr = inst.control.vintrp.attr;
            if (!allow_interpolation || !fp32_mode || *fp32_mode > 15 || !Vector(dst) ||
                attr >= 32 || (fn == 2 ? a.code > 2 : !Vector(a)))
                return bad();
            op = {Op::Interpolate, dst.code, a.code, 0,
                  (attr * 4 + inst.control.vintrp.chan) | (fn << 7) | (*fp32_mode << 9)};
            break;
        }
        case Opcode::V_CVT_F64_I32:
        case Opcode::V_CVT_F64_U32:
        case Opcode::V_CVT_F64_F32:
        case Opcode::V_CVT_I32_F64:
        case Opcode::V_CVT_U32_F64:
        case Opcode::V_CVT_F32_F64: {
            using Fn=Float64::Conversion;
            const auto fn=inst.opcode==Opcode::V_CVT_F64_I32?Fn::I32ToF64:
                          inst.opcode==Opcode::V_CVT_F64_U32?Fn::U32ToF64:
                          inst.opcode==Opcode::V_CVT_F64_F32?Fn::F32ToF64:
                          inst.opcode==Opcode::V_CVT_I32_F64?Fn::F64ToI32:
                          inst.opcode==Opcode::V_CVT_U32_F64?Fn::F64ToU32:Fn::F64ToF32;
            if(!fp32_mode||*fp32_mode>15||!fp64_mode||*fp64_mode>15||!Vector(dst)||
               (Float64::WideResult(fn)&&dst.code>=VectorRegisters-1))return bad();
            std::optional<EncodedOperand> src;
            if(Float64::WideSource(fn)){
                const auto wide=EncodeWideOperand(a);
                if(wide)src=EncodedOperand{wide->vector?OperandKind::Vector:OperandKind::Scalar,
                                           wide->token};
            }else src=EncodeOperand(a,true);
            if(!src)return bad();
            op={Op::Float64Convert,dst.code,src->value,0,
                static_cast<Mask>(fn)|(static_cast<Mask>(src->kind)<<3)|
                (Mask{*fp32_mode}<<5)|(Mask{*fp64_mode}<<9)};
            break;
        }
        case Opcode::V_CVT_F32_I32:
        case Opcode::V_CVT_F32_U32:
        case Opcode::V_CVT_I32_F32:
        case Opcode::V_CVT_U32_F32:
        case Opcode::V_CVT_F32_UBYTE0:
        case Opcode::V_CVT_F32_UBYTE1:
        case Opcode::V_CVT_F32_UBYTE2:
        case Opcode::V_CVT_F32_UBYTE3: {
            using F = Float32::Function;
            F f{};
            switch (inst.opcode) {
            case Opcode::V_CVT_F32_I32:
                f = F::I32ToF32;
                break;
            case Opcode::V_CVT_F32_U32:
                f = F::U32ToF32;
                break;
            case Opcode::V_CVT_I32_F32:
                f = F::F32ToI32;
                break;
            case Opcode::V_CVT_U32_F32:
                f = F::F32ToU32;
                break;
            case Opcode::V_CVT_F32_UBYTE0:
                f = F::Byte0ToF32;
                break;
            case Opcode::V_CVT_F32_UBYTE1:
                f = F::Byte1ToF32;
                break;
            case Opcode::V_CVT_F32_UBYTE2:
                f = F::Byte2ToF32;
                break;
            case Opcode::V_CVT_F32_UBYTE3:
                f = F::Byte3ToF32;
                break;
            default:
                return bad();
            }
            const auto src = EncodeOperand(a, true);
            if (!fp32_mode || *fp32_mode > 15 || !Vector(dst) || !src)
                return bad();
            op = {Op::FloatAlu, dst.code, src->value, 0,
                  static_cast<Mask>(f) | (static_cast<Mask>(src->kind) << 8) |
                      (static_cast<Mask>(*fp32_mode) << 12)};
            break;
        }
        case Opcode::V_LSHLREV_B16:
        case Opcode::V_LSHRREV_B16:
        case Opcode::V_ASHRREV_I16:
        case Opcode::V_MIN3_F16:
        case Opcode::V_MAX3_F16:
        case Opcode::V_MED3_F16:
        case Opcode::V_ADD_F16:
        case Opcode::V_SUB_F16:
        case Opcode::V_SUBREV_F16:
        case Opcode::V_MUL_F16:
        case Opcode::V_MIN_F16:
        case Opcode::V_MAX_F16:
        case Opcode::V_LDEXP_F16:
        case Opcode::V_MAD_F16:
        case Opcode::V_ADD_NC_U16:
        case Opcode::V_ADD_NC_I16:
        case Opcode::V_SUB_NC_I16:
        case Opcode::V_MAD_I16:
        case Opcode::V_RCP_F16:
        case Opcode::V_SQRT_F16: {
            using Fn = Half16Function;
            const auto fn = inst.opcode == Opcode::V_LSHLREV_B16 ? Fn::Shl :
                            inst.opcode == Opcode::V_LSHRREV_B16 ? Fn::Shr :
                            inst.opcode == Opcode::V_ASHRREV_I16 ? Fn::Sar :
                            inst.opcode == Opcode::V_MIN3_F16 ? Fn::Min3 :
                            inst.opcode == Opcode::V_MAX3_F16 ? Fn::Max3 :
                            inst.opcode == Opcode::V_MED3_F16 ? Fn::Med3 :
                            inst.opcode == Opcode::V_ADD_F16 ? Fn::Add :
                            inst.opcode == Opcode::V_SUB_F16 ? Fn::Sub :
                            inst.opcode == Opcode::V_SUBREV_F16 ? Fn::SubReverse :
                            inst.opcode == Opcode::V_MUL_F16 ? Fn::Mul :
                            inst.opcode == Opcode::V_MIN_F16 ? Fn::Min :
                            inst.opcode == Opcode::V_MAX_F16 ? Fn::Max :
                            inst.opcode == Opcode::V_LDEXP_F16 ? Fn::Ldexp :
                            inst.opcode == Opcode::V_MAD_F16 ? Fn::Mad :
                            inst.opcode == Opcode::V_ADD_NC_U16 ? Fn::AddU :
                            inst.opcode == Opcode::V_ADD_NC_I16 ? Fn::AddS :
                            inst.opcode == Opcode::V_SUB_NC_I16 ? Fn::SubS :
                            inst.opcode == Opcode::V_RCP_F16 ? Fn::Reciprocal :
                            inst.opcode == Opcode::V_SQRT_F16 ? Fn::Sqrt : Fn::MadS;
            const bool ternary = Half16Ternary(fn);
            const bool floating = Half16Floating(fn);
            // Retain the original compact VOP2 encoding for plain sources.
            if (inst.encoding == Gcn::InstEncoding::VOP2 && fn >= Fn::Add && fn <= Fn::Max &&
                fp64_mode && *fp64_mode <= 15 && Vector(dst) &&
                (Scalar(a) || Vector(a)) && Vector(b)) {
                using Fp = Float16::Function;
                const auto f = fn == Fn::Add ? Fp::Add : fn == Fn::Sub ? Fp::Sub :
                    fn == Fn::SubReverse ? Fp::SubReverse : fn == Fn::Mul ? Fp::Mul :
                    fn == Fn::Min ? Fp::Min : Fp::Max;
                op = {Op::Float16Alu, dst.code, a.code, b.code,
                      static_cast<Mask>(f) | (Scalar(a) ? 8u : 0u) | (Mask{*fp64_mode} << 4)};
                break;
            }
            const bool unary = Half16Unary(fn);
            if ((inst.encoding != Gcn::InstEncoding::VOP3 &&
                 (unary ? inst.encoding != Gcn::InstEncoding::VOP1 :
                  ternary || inst.encoding != Gcn::InstEncoding::VOP2)) ||
                (floating && (!fp64_mode || *fp64_mode > 15)))
                return bad();
            auto target = dst;
            Word flags = Half16FunctionBits(fn);
            if (target.op_sel.op_sel) flags |= Half16DestinationHigh;
            target.op_sel.op_sel = false;
            if (floating)
                flags |= *fp64_mode << 3;
            if (fn > Fn::Sar) {
                if (target.output_modifier.clamp) flags |= Half16Clamp;
                target.output_modifier.clamp = false;
            }
            if (!Vector(target))
                return bad();
            const Word count = unary ? 1 : ternary ? 3 : 2;
            std::array<Word,3> operands{};
            for (Word k = 0; k < count; ++k) {
                auto source = inst.src[k];
                flags |= Word(source.op_sel.op_sel) << (13+k);
                source.op_sel.op_sel = false;
                if (Half16FloatOperand(fn, k)) {
                    flags |= Word(source.input_modifier.abs) << (17+k);
                    flags |= Word(source.input_modifier.neg) << (20+k);
                    source.input_modifier.abs = false;
                    source.input_modifier.neg = false;
                }
                const auto value = EncodeOperand(source,true);
                if (!value || value->kind == OperandKind::MaskWord)
                    return bad();
                operands[k] = value->value;
                if (value->kind == OperandKind::Immediate) {
                    if (source.field == F::LiteralConst) {
                        // The selected literal half remains encoded verbatim.
                    } else if (Half16FloatOperand(fn, k) && (source.field == F::ConstZero ||
                               (source.field >= F::ConstFloatPos_0_5 &&
                                source.field <= F::ConstFloatNeg_4_0))) {
                        operands[k] = Float16::FromFloatBits(value->value,
                                                            Float16::Rounding::NearestEven);
                    } else if (!Half16FloatOperand(fn, k) && (source.field == F::ConstZero ||
                               source.field == F::SignedConstIntPos ||
                               source.field == F::SignedConstIntNeg)) {
                        operands[k] &= 65535u;
                    } else {
                        return bad();
                    }
                }
                flags |= static_cast<Word>(value->kind) << (7+2*k);
            }
            if (!Half16ControlValid(flags, operands[2], operands[1]))
                return bad();
            op = {Op::Half16Alu,target.code,operands[0],operands[1],
                  Mask{flags} | (Mask{operands[2]} << 32)};
            break;
        }
        case Opcode::V_MAD_MIX_F32:
        case Opcode::V_MAD_MIXLO_F16:
        case Opcode::V_MAD_MIXHI_F16: {
            if (inst.encoding != Gcn::InstEncoding::VOP3P ||
                !fp32_mode || *fp32_mode > 15 || !fp64_mode || *fp64_mode > 15)
                return bad();
            const Word output = inst.opcode == Opcode::V_MAD_MIX_F32 ? 0u :
                                inst.opcode == Opcode::V_MAD_MIXLO_F16 ? 1u : 2u;
            auto target = dst;
            Word flags = output | (*fp32_mode << 2) | (*fp64_mode << 6);
            if (target.output_modifier.clamp) {
                if (output) return bad();
                flags |= 1u << 28;
            }
            target.output_modifier.clamp = false;
            if (!Vector(target)) return bad();
            std::array<Word, 3> operands{};
            for (Word k = 0; k < 3; ++k) {
                auto source = inst.src[k];
                const bool half = source.op_sel.op_sel_hi;
                const bool high = source.op_sel.op_sel;
                const bool absolute = source.input_modifier.neg_hi;
                const bool negate = source.input_modifier.neg;
                flags |= Word(half) << (16+k);
                flags |= Word(half && high) << (19+k);
                flags |= Word(absolute) << (22+k);
                flags |= Word(negate) << (25+k);
                source.op_sel = {};
                source.input_modifier.neg = false;
                source.input_modifier.neg_hi = false;
                const auto value = EncodeOperand(source, true);
                if (!value || value->kind == OperandKind::MaskWord) return bad();
                if (value->kind == OperandKind::Immediate && half)
                    return bad(); // mixed inline constant profile needs separate evidence
                flags |= static_cast<Word>(value->kind) << (10+2*k);
                operands[k] = value->value;
            }
            op = {Op::MixedFloatAlu, target.code, operands[0], operands[1],
                  Mask{flags} | (Mask{operands[2]} << 32)};
            break;
        }
        case Opcode::V_PK_MAD_I16:
        case Opcode::V_PK_MUL_LO_U16:
        case Opcode::V_PK_ADD_I16:
        case Opcode::V_PK_SUB_I16:
        case Opcode::V_PK_LSHLREV_B16:
        case Opcode::V_PK_LSHRREV_B16:
        case Opcode::V_PK_ASHRREV_I16:
        case Opcode::V_PK_MAX_I16:
        case Opcode::V_PK_MIN_I16:
        case Opcode::V_PK_MAD_U16:
        case Opcode::V_PK_ADD_U16:
        case Opcode::V_PK_SUB_U16:
        case Opcode::V_PK_MAX_U16:
        case Opcode::V_PK_MIN_U16: {
            using Fn = PackedInteger16;
            Fn fn{};
            switch (inst.opcode) {
            case Opcode::V_PK_MAD_I16: fn = Fn::MadS; break;
            case Opcode::V_PK_MUL_LO_U16: fn = Fn::MulU; break;
            case Opcode::V_PK_ADD_I16: fn = Fn::AddS; break;
            case Opcode::V_PK_SUB_I16: fn = Fn::SubS; break;
            case Opcode::V_PK_LSHLREV_B16: fn = Fn::Shl; break;
            case Opcode::V_PK_LSHRREV_B16: fn = Fn::Shr; break;
            case Opcode::V_PK_ASHRREV_I16: fn = Fn::Sar; break;
            case Opcode::V_PK_MAX_I16: fn = Fn::MaxS; break;
            case Opcode::V_PK_MIN_I16: fn = Fn::MinS; break;
            case Opcode::V_PK_MAD_U16: fn = Fn::MadU; break;
            case Opcode::V_PK_ADD_U16: fn = Fn::AddU; break;
            case Opcode::V_PK_SUB_U16: fn = Fn::SubU; break;
            case Opcode::V_PK_MAX_U16: fn = Fn::MaxU; break;
            case Opcode::V_PK_MIN_U16: fn = Fn::MinU; break;
            default: return bad();
            }
            auto target = dst;
            target.output_modifier.clamp = false;
            const bool clamp = dst.output_modifier.clamp;
            if (inst.encoding != Gcn::InstEncoding::VOP3P || !Vector(target) ||
                (clamp && PackedIntegerShift(fn)))
                return bad();
            const Word count = PackedIntegerTernary(fn) ? 3u : 2u;
            Word flags = static_cast<Word>(fn) | (Word(clamp) << 16);
            std::array<Word, 3> operands{};
            for (Word k = 0; k < count; ++k) {
                auto source = inst.src[k];
                flags |= (Word(source.op_sel.op_sel) << (10+k)) |
                         (Word(source.op_sel.op_sel_hi) << (13+k));
                source.op_sel = {};
                // Integer NEG encodings are not shared with the floating
                // sign-bit operation. Reject them rather than guess.
                const auto encoded = EncodeOperand(source, true);
                if (!encoded || encoded->kind == OperandKind::MaskWord)
                    return bad();
                if (encoded->kind == OperandKind::Immediate &&
                    source.field != F::ConstZero &&
                    source.field != F::SignedConstIntPos && source.field != F::SignedConstIntNeg)
                    return bad();
                // Inline 16-bit constants occupy the low half only.
                operands[k] = encoded->kind == OperandKind::Immediate ?
                              encoded->value & 65535u : encoded->value;
                flags |= static_cast<Word>(encoded->kind) << (4+2*k);
            }
            op = {Op::PackedInteger16Alu, dst.code, operands[0], operands[1],
                  Mask{flags} | (Mask{operands[2]} << 32)};
            break;
        }
        case Opcode::V_PK_ADD_F16:
        case Opcode::V_PK_MUL_F16:
        case Opcode::V_PK_MIN_F16:
        case Opcode::V_PK_MAX_F16:
        case Opcode::V_PK_FMA_F16: {
            using Fn = Float16::Function;
            const auto fn = inst.opcode == Opcode::V_PK_ADD_F16 ? Fn::Add
                            : inst.opcode == Opcode::V_PK_MUL_F16 ? Fn::Mul
                            : inst.opcode == Opcode::V_PK_MIN_F16 ? Fn::Min
                            : inst.opcode == Opcode::V_PK_MAX_F16 ? Fn::Max
                                                                 : Fn::Fused;
            auto target = dst;
            target.output_modifier.clamp = false;
            if (inst.encoding != Gcn::InstEncoding::VOP3P || !fp64_mode || *fp64_mode > 15 ||
                !Vector(target))
                return bad();
            const Word count = fn == Fn::Fused ? 3 : 2;
            Word flags = static_cast<Word>(fn) | (*fp64_mode << 3) |
                         (Word{dst.output_modifier.clamp} << 25);
            std::array<Word, 3> operands{};
            for (Word k = 0; k < count; ++k) {
                auto source = inst.src[k];
                flags |= (Word{source.op_sel.op_sel} << (13 + k)) |
                         (Word{source.op_sel.op_sel_hi} << (16 + k)) |
                         (Word{source.input_modifier.neg} << (19 + k)) |
                         (Word{source.input_modifier.neg_hi} << (22 + k));
                source.op_sel = {};
                source.input_modifier.neg = false;
                source.input_modifier.neg_hi = false;
                const auto operand = EncodeOperand(source, true);
                if (!operand || operand->kind == OperandKind::MaskWord)
                    return bad();
                operands[k] = operand->value;
                if (operand->kind == OperandKind::Immediate) {
                    if (source.field != F::ConstZero &&
                        (source.field < F::ConstFloatPos_0_5 || source.field > F::ConstFloatNeg_4_0))
                        return bad();
                    operands[k] = Float16::FromFloatBits(operand->value, Float16::Rounding::NearestEven);
                }
                flags |= static_cast<Word>(operand->kind) << (7 + 2 * k);
            }
            op = {Op::PackedFloat16Alu, dst.code, operands[0], operands[1],
                  flags | (Mask{operands[2]} << 32)};
            break;
        }
        case Opcode::V_CVT_F16_F32:
        case Opcode::V_CVT_F32_F16:
        case Opcode::V_CVT_PKRTZ_F16_F32: {
            using Fn = Float32::Function;
            const bool narrow = inst.opcode == Opcode::V_CVT_F16_F32;
            const bool widen = inst.opcode == Opcode::V_CVT_F32_F16;
            const auto lhs = EncodeOperand(a, true);
            const auto rhs = narrow || widen
                                 ? std::optional{EncodedOperand{OperandKind::Immediate, 0}}
                                 : EncodeOperand(b, true);
            if (!Vector(dst) || !lhs || !rhs || (narrow && (!fp32_mode || *fp32_mode > 15)) ||
                (widen && lhs->kind == OperandKind::Immediate && a.field != F::LiteralConst)) {
                return bad();
            }
            const auto fn = narrow ? Fn::F32ToF16 : widen ? Fn::F16ToF32 : Fn::PackF16Rtz;
            const Word rounding = narrow ? (*fp32_mode & 3u) : 0;
            op = {Op::FloatAlu, dst.code, lhs->value, rhs->value,
                  static_cast<Mask>(fn) | (static_cast<Mask>(lhs->kind) << 8) |
                      (static_cast<Mask>(rhs->kind) << 10) | (Mask{rounding} << 12)};
            break;
        }
        case Opcode::V_CVT_PKNORM_U16_F32:
        case Opcode::V_CVT_PKNORM_I16_F32:
        case Opcode::V_MUL_LEGACY_F32:
        case Opcode::V_MIN_LEGACY_F32:
        case Opcode::V_MAX_LEGACY_F32:
        case Opcode::V_RCP_F32:
        case Opcode::V_RCP_IFLAG_F32:
        case Opcode::V_RCP_CLAMP_F32:
        case Opcode::V_RCP_LEGACY_F32:
        case Opcode::V_RSQ_CLAMP_F32:
        case Opcode::V_RSQ_LEGACY_F32:
        case Opcode::V_EXP_F32:
        case Opcode::V_EXP_LEGACY_F32:
        case Opcode::V_LOG_F32:
        case Opcode::V_LOG_LEGACY_F32:
        case Opcode::V_LOG_CLAMP_F32:
        case Opcode::V_SIN_F32:
        case Opcode::V_COS_F32:
        case Opcode::V_SQRT_F32:
        case Opcode::V_RSQ_F32:
        case Opcode::V_MIN_F32:
        case Opcode::V_MAX_F32:
        case Opcode::V_FRACT_F32:
        case Opcode::V_FREXP_EXP_I32_F32:
        case Opcode::V_FREXP_MANT_F32:
        case Opcode::V_LDEXP_F32:
        case Opcode::V_CVT_FLR_I32_F32:
        case Opcode::V_CVT_RPI_I32_F32:
        case Opcode::V_CVT_OFF_F32_I4: {
            using Fn = Float32::Function;
            Fn fn{};
            switch (inst.opcode) {
            case Opcode::V_CVT_PKNORM_U16_F32: fn = Fn::PackUnorm16; break;
            case Opcode::V_CVT_PKNORM_I16_F32: fn = Fn::PackSnorm16; break;
            case Opcode::V_MUL_LEGACY_F32: fn = Fn::LegacyMul; break;
            case Opcode::V_MIN_LEGACY_F32: fn = Fn::LegacyMin; break;
            case Opcode::V_MAX_LEGACY_F32: fn = Fn::LegacyMax; break;
            case Opcode::V_RCP_F32:
            case Opcode::V_RCP_IFLAG_F32: fn = Fn::Reciprocal; break;
            case Opcode::V_RCP_CLAMP_F32: fn = Fn::ReciprocalClamp; break;
            case Opcode::V_RCP_LEGACY_F32: fn = Fn::ReciprocalLegacy; break;
            case Opcode::V_RSQ_CLAMP_F32: fn = Fn::ReciprocalSqrtClamp; break;
            case Opcode::V_RSQ_LEGACY_F32: fn = Fn::ReciprocalSqrtLegacy; break;
            case Opcode::V_EXP_F32:
            case Opcode::V_EXP_LEGACY_F32: fn = Fn::Exp2; break;
            case Opcode::V_LOG_F32:
            case Opcode::V_LOG_LEGACY_F32: fn = Fn::Log2; break;
            case Opcode::V_LOG_CLAMP_F32: fn = Fn::Log2Clamp; break;
            case Opcode::V_SIN_F32: fn = Fn::SinTurns; break;
            case Opcode::V_COS_F32: fn = Fn::CosTurns; break;
            case Opcode::V_SQRT_F32: fn = Fn::Sqrt; break;
            case Opcode::V_RSQ_F32: fn = Fn::ReciprocalSqrt; break;
            case Opcode::V_MIN_F32: fn = Fn::Min; break;
            case Opcode::V_MAX_F32: fn = Fn::Max; break;
            case Opcode::V_FRACT_F32: fn = Fn::Fract; break;
            case Opcode::V_FREXP_EXP_I32_F32: fn = Fn::FrexpExponent; break;
            case Opcode::V_FREXP_MANT_F32: fn = Fn::FrexpMantissa; break;
            case Opcode::V_LDEXP_F32: fn = Fn::Ldexp; break;
            case Opcode::V_CVT_FLR_I32_F32: fn = Fn::FloorToI32; break;
            case Opcode::V_CVT_RPI_I32_F32: fn = Fn::RoundPlusHalfToI32; break;
            default: fn = Fn::OffsetI4ToF32; break;
            }
            const bool binary = Float32::IsNormalizedPack(fn) ||
                                fn == Fn::Min || fn == Fn::Max || fn == Fn::Ldexp ||
                                (fn >= Fn::LegacyMul && fn <= Fn::LegacyMax);
            auto x = a, y = b, target = dst;
            const Word mx = TakeFloatSignModifier(x);
            const Word my = binary ? TakeFloatSignModifier(y) : 0u;
            const auto mo = TakeFloatOutputModifier(target);
            const auto lhs = EncodeOperand(x, true);
            const auto rhs = binary ? EncodeOperand(y, true)
                                    : std::optional{EncodedOperand{OperandKind::Immediate, 0}};
            if (!fp32_mode || *fp32_mode > 15 || !Vector(target) || !lhs || !rhs || !mo ||
                (fn == Fn::OffsetI4ToF32 && lhs->kind != OperandKind::Immediate))
                return bad();
            const Word modifiers = mx | (my << 2) | (*mo << 4);
            if (!Float32::ValidModifiers(fn, modifiers))
                return bad();
            op = {Op::FloatAlu, dst.code, lhs->value, rhs->value,
                  static_cast<Mask>(fn) | (static_cast<Mask>(lhs->kind) << 8) |
                      (static_cast<Mask>(rhs->kind) << 10) | (Mask{*fp32_mode} << 12) |
                      (Mask{modifiers} << 32)};
            break;
        }
        case Opcode::V_TRUNC_F32:
        case Opcode::V_CEIL_F32:
        case Opcode::V_FLOOR_F32:
        case Opcode::V_RNDNE_F32: {
            using F = Float32::Function;
            const auto f = inst.opcode == Opcode::V_TRUNC_F32   ? F::Trunc
                           : inst.opcode == Opcode::V_CEIL_F32  ? F::Ceil
                           : inst.opcode == Opcode::V_FLOOR_F32 ? F::Floor
                                                                : F::RoundEven;
            const auto src = EncodeOperand(a, true);
            if (!fp32_mode || *fp32_mode > 15 || !Vector(dst) || !src)
                return bad();
            op = {Op::FloatAlu, dst.code, src->value, 0,
                  static_cast<Mask>(f) | (static_cast<Mask>(src->kind) << 8) |
                      (static_cast<Mask>(*fp32_mode) << 12)};
            break;
        }
        case Opcode::V_LSHL_B64:
        case Opcode::V_LSHR_B64:
        case Opcode::V_ASHR_I64: {
            const auto lhs=EncodeWideOperand(a,false);
            const auto count=EncodeOperand(b,true);
            if(!lhs||!count||!Vector(dst)||dst.code>=VectorRegisters-1)return bad();
            const Word fn=inst.opcode==Opcode::V_LSHL_B64?0u:
                          inst.opcode==Opcode::V_LSHR_B64?1u:2u;
            op={Op::Vector64Shift,dst.code,lhs->token,count->value,
                Mask{fn}|(Mask{lhs->vector}<<2)|(static_cast<Mask>(count->kind)<<3)};
            break;
        }
        case Opcode::V_MAD_U64_U32:
        case Opcode::V_MAD_I64_I32: {
            const auto lhs=EncodeOperand(a,true),rhs=EncodeOperand(b,true);
            const auto third=EncodeWideOperand(inst.src[2],false);
            const auto mask = EncodeVectorMask(inst.dst[1]);
            if(!lhs||!rhs||!third||!Vector(dst)||dst.code>=VectorRegisters-1||!mask)return bad();
            const Word control=static_cast<Word>(lhs->kind)|
                               (static_cast<Word>(rhs->kind)<<2)|
                               (Word(third->vector)<<4)|
                               (Word(inst.opcode==Opcode::V_MAD_I64_I32)<<5)|(*mask<<8);
            op={Op::Vector64Mad,dst.code,lhs->value,rhs->value,
                Mask{third->token}|(Mask{control}<<32)};
            break;
        }
        case Opcode::V_TRIG_PREOP_F64: {
            if (inst.encoding != Gcn::InstEncoding::VOP3 || !fp64_mode || *fp64_mode > 15 ||
                !Vector(dst) || dst.code >= VectorRegisters - 1 || !Vector(b) ||
                b.input_modifier.abs || b.input_modifier.neg || b.op_sel.op_sel || b.op_sel.op_sel_hi)
                return bad();
            auto x = a, target = dst;
            const Word modifier = TakeFloatSignModifier(x);
            const auto output = TakeFloatOutputModifier(target);
            const auto lhs = EncodeWideOperand(x);
            if (!lhs || !lhs->vector || !output)
                return bad();
            op = {Op::Float64TrigPreop, dst.code, lhs->token, b.code,
                  Mask{*fp64_mode} | (Mask{*output} << 4) | (Mask{modifier} << 8)};
            break;
        }
        case Opcode::V_ADD_F64:
        case Opcode::V_MUL_F64:
        case Opcode::V_MIN_F64:
        case Opcode::V_MAX_F64:
        case Opcode::V_TRUNC_F64:
        case Opcode::V_CEIL_F64:
        case Opcode::V_FLOOR_F64:
        case Opcode::V_RCP_F64:
        case Opcode::V_RCP_CLAMP_F64:
        case Opcode::V_RSQ_F64:
        case Opcode::V_RSQ_CLAMP_F64:
        case Opcode::V_SQRT_F64:
        case Opcode::V_FRACT_F64:
        case Opcode::V_FREXP_EXP_I32_F64:
        case Opcode::V_FREXP_MANT_F64:
        case Opcode::V_LDEXP_F64:
        case Opcode::V_RNDNE_F64: {
            using Fn=Float64::Function;
            const auto fn=inst.opcode==Opcode::V_ADD_F64?Fn::Add:
                          inst.opcode==Opcode::V_MUL_F64?Fn::Mul:
                          inst.opcode==Opcode::V_MIN_F64?Fn::Min:
                          inst.opcode==Opcode::V_MAX_F64?Fn::Max:
                          inst.opcode==Opcode::V_TRUNC_F64?Fn::Trunc:
                          inst.opcode==Opcode::V_CEIL_F64?Fn::Ceil:
                          inst.opcode==Opcode::V_FLOOR_F64?Fn::Floor:
                          inst.opcode==Opcode::V_SQRT_F64?Fn::Sqrt:
                          inst.opcode==Opcode::V_RCP_F64?Fn::Reciprocal:
                          inst.opcode==Opcode::V_RCP_CLAMP_F64?Fn::ReciprocalClamp:
                          inst.opcode==Opcode::V_RSQ_F64?Fn::ReciprocalSqrt:
                          inst.opcode==Opcode::V_RSQ_CLAMP_F64?Fn::ReciprocalSqrtClamp:
                          inst.opcode==Opcode::V_FRACT_F64?Fn::Fract:
                          inst.opcode==Opcode::V_FREXP_EXP_I32_F64?Fn::FrexpExponent:
                          inst.opcode==Opcode::V_FREXP_MANT_F64?Fn::FrexpMantissa:
                          inst.opcode==Opcode::V_LDEXP_F64?Fn::Ldexp:Fn::RoundEven;
            const bool binary = Float64::IsBinary(fn), integer = Float64::IntegerOperand(fn);
            auto x = a, y = b, target = dst;
            const Word mx = TakeFloatSignModifier(x);
            const Word my = binary && !integer ? TakeFloatSignModifier(y) : 0;
            const auto mo = TakeFloatOutputModifier(target);
            const auto lhs = EncodeWideOperand(x);
            if (!fp64_mode || *fp64_mode > 15 || !Vector(target) ||
                dst.code >= VectorRegisters - Word(!Float64::NarrowResult(fn)) || !lhs || !mo)
                return bad();
            const Word modifiers = mx | (my << 2) | (*mo << 4);
            if (!Float64::ValidModifiers(fn, modifiers))
                return bad();
            Word rhs_token = 0;
            Mask control = Float64::EncodeFunction(fn) | (Mask{lhs->vector} << 3) |
                           (Mask{*fp64_mode} << 5) | (Mask{modifiers} << 32);
            if (integer) {
                const auto rhs = EncodeOperand(y, true);
                if (!rhs)
                    return bad();
                rhs_token = rhs->value;
                control |= static_cast<Mask>(rhs->kind) << 10;
            } else if (binary) {
                const auto rhs = EncodeWideOperand(y);
                if (!rhs)
                    return bad();
                rhs_token = rhs->token;
                control |= Mask{rhs->vector} << 4;
            }
            op = {Op::Float64Alu, dst.code, lhs->token, rhs_token, control};
            break;
        }
        case Opcode::V_ADD_F32:
        case Opcode::V_SUB_F32:
        case Opcode::V_SUBREV_F32:
        case Opcode::V_MUL_F32: {
            if (!fp32_mode || *fp32_mode > 15)
                return bad();
            const auto f = inst.opcode == Opcode::V_ADD_F32   ? Float32::Function::Add
                           : inst.opcode == Opcode::V_MUL_F32 ? Float32::Function::Mul
                                                              : Float32::Function::Sub;
            const bool reverse = inst.opcode == Opcode::V_SUBREV_F32;
            auto x = reverse ? b : a, y = reverse ? a : b, target = dst;
            const Word mx = TakeFloatSignModifier(x), my = TakeFloatSignModifier(y);
            const auto mo = TakeFloatOutputModifier(target);
            const auto lhs = EncodeOperand(x, true), rhs = EncodeOperand(y, true);
            if (!lhs || !rhs || !mo || !Vector(target))
                return bad();
            op = {Op::FloatAlu, dst.code, lhs->value, rhs->value,
                  static_cast<Mask>(f) | (static_cast<Mask>(lhs->kind) << 8) |
                      (static_cast<Mask>(rhs->kind) << 10) | (Mask{*fp32_mode} << 12) |
                      (Mask{mx | (my << 2) | (*mo << 4)} << 32)};
            break;
        }
        case Opcode::V_ADD_I32:
        case Opcode::V_SUB_I32:
        case Opcode::V_SUBREV_I32:
        case Opcode::V_SUB_CO_U32:
        case Opcode::V_ADDC_U32:
        case Opcode::V_SUBB_U32:
        case Opcode::V_SUBBREV_U32:
        case Opcode::V_AND_B32:
        case Opcode::V_OR_B32:
        case Opcode::V_XOR_B32:
        case Opcode::V_LSHL_B32:
        case Opcode::V_LSHLREV_B32:
        case Opcode::V_LSHR_B32:
        case Opcode::V_LSHRREV_B32:
        case Opcode::V_ASHR_I32:
        case Opcode::V_ASHRREV_I32:
        case Opcode::V_MIN_U32:
        case Opcode::V_MAX_U32:
        case Opcode::V_MIN_I32:
        case Opcode::V_MAX_I32:
        case Opcode::V_MUL_LO_U32:
        case Opcode::V_MUL_LO_I32:
        case Opcode::V_CNDMASK_B32:
        case Opcode::V_NOT_B32:
        case Opcode::V_FFBL_B32:
        case Opcode::V_FFBH_U32:
        case Opcode::V_FFBH_I32:
        case Opcode::V_BFREV_B32:
        case Opcode::V_BCNT_U32_B32:
        case Opcode::V_MUL_HI_U32:
        case Opcode::V_MUL_HI_I32:
        case Opcode::V_MUL_U32_U24:
        case Opcode::V_MUL_I32_I24:
        case Opcode::V_MUL_HI_I32_I24:
        case Opcode::V_MUL_HI_U32_U24:
        case Opcode::V_BFM_B32:
        case Opcode::V_CVT_PK_U16_U32:
        case Opcode::V_CVT_PK_I16_I32:
        case Opcode::V_MBCNT_LO_U32_B32:
        case Opcode::V_MBCNT_HI_U32_B32: {
            AluFunction function{};
            switch (inst.opcode) {
            case Opcode::V_CVT_PK_U16_U32:
                function = AluFunction::PackU16;
                break;
            case Opcode::V_CVT_PK_I16_I32:
                function = AluFunction::PackS16;
                break;
            case Opcode::V_ADD_I32:
                function = AluFunction::AddU;
                break;
            case Opcode::V_SUB_I32:
                function = AluFunction::SubU;
                break;
            case Opcode::V_SUBREV_I32:
                function = AluFunction::SubU;
                break;
            case Opcode::V_SUB_CO_U32:
                function = AluFunction::SubU;
                break;
            case Opcode::V_ADDC_U32:
                function = AluFunction::AddC;
                break;
            case Opcode::V_SUBB_U32:
                function = AluFunction::SubB;
                break;
            case Opcode::V_SUBBREV_U32:
                function = AluFunction::SubB;
                break;
            case Opcode::V_AND_B32:
                function = AluFunction::And;
                break;
            case Opcode::V_OR_B32:
                function = AluFunction::Or;
                break;
            case Opcode::V_XOR_B32:
                function = AluFunction::Xor;
                break;
            case Opcode::V_LSHL_B32:
                function = AluFunction::Shl;
                break;
            case Opcode::V_LSHLREV_B32:
                function = AluFunction::Shl;
                break;
            case Opcode::V_LSHR_B32:
                function = AluFunction::Shr;
                break;
            case Opcode::V_LSHRREV_B32:
                function = AluFunction::Shr;
                break;
            case Opcode::V_ASHR_I32:
                function = AluFunction::Sar;
                break;
            case Opcode::V_ASHRREV_I32:
                function = AluFunction::Sar;
                break;
            case Opcode::V_MIN_U32:
                function = AluFunction::MinU;
                break;
            case Opcode::V_MAX_U32:
                function = AluFunction::MaxU;
                break;
            case Opcode::V_MIN_I32:
                function = AluFunction::MinS;
                break;
            case Opcode::V_MAX_I32:
                function = AluFunction::MaxS;
                break;
            case Opcode::V_MUL_LO_U32:
                function = AluFunction::Mul;
                break;
            case Opcode::V_MUL_LO_I32:
                function = AluFunction::Mul;
                break;
            case Opcode::V_CNDMASK_B32:
                function = AluFunction::Select;
                break;
            case Opcode::V_NOT_B32:
                function = AluFunction::Not;
                break;
            case Opcode::V_FFBL_B32:
                function = AluFunction::Ff1;
                break;
            case Opcode::V_FFBH_U32:
                function = AluFunction::Flbit;
                break;
            case Opcode::V_FFBH_I32:
                function = AluFunction::SignedFlbit;
                break;
            case Opcode::V_BFREV_B32:
                function = AluFunction::ReverseBits;
                break;
            case Opcode::V_BCNT_U32_B32:
                function = AluFunction::PopAdd;
                break;
            case Opcode::V_MUL_HI_U32:
                function = AluFunction::MulHighU;
                break;
            case Opcode::V_MUL_HI_I32:
                function = AluFunction::MulHighS;
                break;
            case Opcode::V_MUL_U32_U24:
                function = AluFunction::Mul24U;
                break;
            case Opcode::V_MUL_I32_I24:
                function = AluFunction::Mul24S;
                break;
            case Opcode::V_MUL_HI_I32_I24:
                function = AluFunction::MulHigh24S;
                break;
            case Opcode::V_MUL_HI_U32_U24:
                function = AluFunction::MulHigh24U;
                break;
            case Opcode::V_BFM_B32:
                function = AluFunction::BitMask;
                break;
            case Opcode::V_MBCNT_LO_U32_B32:
                function = AluFunction::MaskCountLo;
                break;
            case Opcode::V_MBCNT_HI_U32_B32:
                function = AluFunction::MaskCountHi;
                break;
            default:
                return bad();
            }
            const bool reverse =
                inst.opcode == Opcode::V_SUBREV_I32 || inst.opcode == Opcode::V_SUBBREV_U32 ||
                inst.opcode == Opcode::V_LSHLREV_B32 || inst.opcode == Opcode::V_LSHRREV_B32 ||
                inst.opcode == Opcode::V_ASHRREV_I32;
            const auto lhs = EncodeOperand(reverse ? b : a, true);
            const bool unary = function == AluFunction::Not || function == AluFunction::Ff1 ||
                               function == AluFunction::Flbit ||
                               function == AluFunction::SignedFlbit ||
                               function == AluFunction::ReverseBits;
            const auto rhs = unary ? std::optional{EncodedOperand{OperandKind::Immediate, 0}}
                                   : EncodeOperand(reverse ? a : b, true);
            const bool writes_vcc = function == AluFunction::AddU ||
                                    function == AluFunction::SubU ||
                                    function == AluFunction::AddC || function == AluFunction::SubB;
            if (!Vector(dst) || !lhs || !rhs)
                return bad();
            if (VectorMaskFunction(function) && inst.encoding == Gcn::InstEncoding::VOP3) {
                const auto input = VectorMaskReads(function) ? EncodeVectorMask(inst.src[2]) :
                                                               std::optional<Word>{0};
                const auto output = writes_vcc ? EncodeVectorMask(inst.dst[1]) : std::optional<Word>{0};
                if (!input || !output)
                    return bad();
                op = {Op::VectorMaskAlu, dst.code, lhs->value, rhs->value,
                      VectorMaskAluControl(function, lhs->kind, rhs->kind, *input, *output)};
            } else {
                if ((VectorMaskFunction(function) && inst.encoding != Gcn::InstEncoding::VOP2) ||
                    (writes_vcc && inst.dst[1].field != F::VccLo))
                    return bad();
                op = {Op::VectorAlu, dst.code, lhs->value, rhs->value,
                      AluControl(function, lhs->kind, rhs->kind)};
            }
            break;
        }
        case Opcode::S_LOAD_DWORD:
        case Opcode::S_LOAD_DWORDX2:
        case Opcode::S_LOAD_DWORDX4:
        case Opcode::S_LOAD_DWORDX8:
        case Opcode::S_LOAD_DWORDX16: {
            const auto& smrd = inst.control.smrd;
            const Word base = a.code * 2;
            const Word count = smrd.count;
            if (inst.encoding != Gcn::InstEncoding::SMRD || !Scalar(a) ||
                base >= Gcn::ScalarGPRMax || !Scalar(dst) || !std::has_single_bit(count) ||
                count > 16 || dst.code + count > Gcn::ScalarGPRMax + 1 ||
                (!smrd.imm && !Scalar(b)))
                return bad();
            op = {Op::ScalarMemoryRead, dst.code, base, smrd.imm ? Word{smrd.offset} : b.code,
                  count | (smrd.imm ? 0u : 32u)};
            break;
        }
        case Opcode::S_BUFFER_LOAD_DWORD:
        case Opcode::S_BUFFER_LOAD_DWORDX2:
        case Opcode::S_BUFFER_LOAD_DWORDX4:
        case Opcode::S_BUFFER_LOAD_DWORDX8:
        case Opcode::S_BUFFER_LOAD_DWORDX16: {
            const auto& smrd = inst.control.smrd;
            const Word sharp = a.code * 2;
            const Word count = smrd.count;
            if (inst.encoding != Gcn::InstEncoding::SMRD || !Scalar(a) || !Scalar(dst) ||
                sharp % 4 || sharp > ScalarRegisters - 4 || !count || count > 16 ||
                dst.code + count > Gcn::ScalarGPRMax + 1 || (!smrd.imm && !Scalar(b)))
                return bad();
            if (!result.raw_buffer_sgpr)
                result.raw_buffer_sgpr = sharp;
            result.buffer_mask |= 1u << (sharp / 4);
            op = {Op::ScalarBufferRead, dst.code, smrd.imm ? Word{smrd.offset} : b.code, sharp,
                  count | (smrd.imm ? 0u : 32u)};
            break;
        }
        case Opcode::BUFFER_LOAD_UBYTE:
        case Opcode::BUFFER_LOAD_SBYTE:
        case Opcode::BUFFER_LOAD_USHORT:
        case Opcode::BUFFER_LOAD_SSHORT:
        case Opcode::BUFFER_STORE_BYTE:
        case Opcode::BUFFER_STORE_SHORT: {
            const auto& buf = inst.control.mubuf;
            const Word sharp = inst.src[2].code * 4;
            const auto address = EncodeBufferAddress(buf, a, inst.src[3]);
            const bool store = inst.opcode == Opcode::BUFFER_STORE_BYTE ||
                               inst.opcode == Opcode::BUFFER_STORE_SHORT;
            const bool is_signed = inst.opcode == Opcode::BUFFER_LOAD_SBYTE ||
                                   inst.opcode == Opcode::BUFFER_LOAD_SSHORT;
            if (inst.encoding != Gcn::InstEncoding::MUBUF || buf.addr64 || buf.lds ||
                (buf.tfe && store) ||
                !address || !Vector(b) || !Scalar(inst.src[2]) ||
                sharp > ScalarRegisters - 4 || b.code > VectorRegisters - 1 - Word(buf.tfe) ||
                (buf.size != 1 && buf.size != 2))
                return bad();
            if (!result.raw_buffer_sgpr)
                result.raw_buffer_sgpr = sharp;
            result.buffer_mask |= 1u << (sharp / 4);
            if (store) {
                result.writes_buffer = true;
                result.write_buffer_mask |= 1u << (sharp / 4);
            }
            op = {Op::BufferTransfer, b.code, buf.idxen || buf.offen ? a.code : 0, sharp,
                  *address | (Mask{buf.size - 1u} << 13) | BufferTransferSubword |
                      (store ? BufferTransferStore : 0u) | (is_signed ? BufferTransferSigned : 0u) |
                      (buf.tfe ? BufferTfe : 0u) |
                      (buf.glc ? BufferGloballyCoherent : 0u) |
                      (buf.slc ? BufferSystemCoherent : 0u)};
            break;
        }
        case Opcode::BUFFER_WBINVL1_SC:
        case Opcode::BUFFER_WBINVL1:
            if (inst.encoding != Gcn::InstEncoding::MUBUF)
                return bad();
            op.op = Op::DeviceMemoryBarrier;
            break;
        case Opcode::BUFFER_LOAD_DWORDX2:
        case Opcode::BUFFER_LOAD_DWORDX3:
        case Opcode::BUFFER_LOAD_DWORDX4:
        case Opcode::BUFFER_STORE_DWORDX2:
        case Opcode::BUFFER_STORE_DWORDX3:
        case Opcode::BUFFER_STORE_DWORDX4: {
            const auto& buf = inst.control.mubuf;
            const auto soffset = Immediate(inst.src[3]);
            const Word sharp = inst.src[2].code * 4;
            const Word count = buf.count;
            const bool store = inst.opcode == Opcode::BUFFER_STORE_DWORDX2 ||
                               inst.opcode == Opcode::BUFFER_STORE_DWORDX3 ||
                               inst.opcode == Opcode::BUFFER_STORE_DWORDX4;
            if (offchip && sharp == offchip->descriptor_sgpr) {
                const bool scalar_ok =
                    offchip->offset_sgpr
                        ? Scalar(inst.src[3]) && inst.src[3].code == *offchip->offset_sgpr
                        : soffset && *soffset == 0;
                if (inst.encoding != Gcn::InstEncoding::MUBUF || buf.idxen || !buf.offen ||
                    buf.addr64 || buf.lds || buf.tfe || buf.glc || buf.slc || !Vector(a) ||
                    !Vector(b) || !Scalar(inst.src[2]) || !scalar_ok ||
                    (store && !offchip->writable) || count < 2 || count > 4 ||
                    b.code + count > VectorRegisters)
                    return bad();
                result.offchip_sgpr = sharp;
                op = {Op::PatchMemoryTransfer, b.code, a.code, sharp,
                      Mask{buf.offset} | (Mask{count - 1} << 12) | (store ? 16384u : 0u) |
                          (Mask{offchip->offset_sgpr.value_or(ScalarRegisters)} << 15)};
                break;
            }
            if (store && factor && sharp == factor->descriptor_sgpr) {
                if (inst.encoding != Gcn::InstEncoding::MUBUF || buf.idxen || !buf.offen ||
                    buf.addr64 || buf.lds || buf.tfe || buf.glc || buf.slc || !Vector(a) ||
                    !Vector(b) || !Scalar(inst.src[2]) || !Scalar(inst.src[3]) ||
                    sharp > ScalarRegisters - 4 || inst.src[3].code != factor->offset_sgpr ||
                    count < 2 || count > 4 || b.code + count > VectorRegisters)
                    return bad();
                result.tess_factor_sgpr = sharp;
                op = {Op::TessFactorStore, b.code, a.code, sharp,
                      Mask{buf.offset} | (Mask{count - 1} << 12) |
                          (Mask{factor->offset_sgpr} << 14)};
                break;
            }
            const auto address = EncodeBufferAddress(buf, a, inst.src[3]);
            if (inst.encoding != Gcn::InstEncoding::MUBUF || buf.addr64 || buf.lds ||
                (buf.tfe && store) ||
                !address || !Vector(b) ||
                !Scalar(inst.src[2]) || sharp > ScalarRegisters - 4 ||
                count < 2 || count > 4 || b.code + count > VectorRegisters - Word(buf.tfe))
                return bad();
            if (!result.raw_buffer_sgpr)
                result.raw_buffer_sgpr = sharp;
            result.buffer_mask |= 1u << (sharp / 4);
            result.writes_buffer |= store;
            if (store)
                result.write_buffer_mask |= 1u << (sharp / 4);
            op = {Op::BufferTransfer, b.code, buf.idxen || buf.offen ? a.code : 0, sharp,
                  *address | ((count - 1) << 13) |
                      (store ? 32768u : 0u) |
                      (buf.tfe ? BufferTfe : 0u) |
                      (buf.glc ? BufferGloballyCoherent : 0u) |
                      (buf.slc ? BufferSystemCoherent : 0u)};
            break;
        }
        case Opcode::BUFFER_LOAD_FORMAT_X:
        case Opcode::BUFFER_LOAD_FORMAT_XY:
        case Opcode::BUFFER_LOAD_FORMAT_XYZ:
        case Opcode::BUFFER_LOAD_FORMAT_XYZW:
        case Opcode::TBUFFER_LOAD_FORMAT_X:
        case Opcode::TBUFFER_LOAD_FORMAT_XY:
        case Opcode::TBUFFER_LOAD_FORMAT_XYZ:
        case Opcode::TBUFFER_LOAD_FORMAT_XYZW:
        case Opcode::BUFFER_STORE_FORMAT_X:
        case Opcode::BUFFER_STORE_FORMAT_XY:
        case Opcode::BUFFER_STORE_FORMAT_XYZ:
        case Opcode::BUFFER_STORE_FORMAT_XYZW:
        case Opcode::TBUFFER_STORE_FORMAT_X:
        case Opcode::TBUFFER_STORE_FORMAT_XY:
        case Opcode::TBUFFER_STORE_FORMAT_XYZ:
        case Opcode::TBUFFER_STORE_FORMAT_XYZW: {
            const bool typed = inst.encoding == Gcn::InstEncoding::MTBUF;
            const bool store =
                inst.opcode == Opcode::BUFFER_STORE_FORMAT_X ||
                inst.opcode == Opcode::BUFFER_STORE_FORMAT_XY ||
                inst.opcode == Opcode::BUFFER_STORE_FORMAT_XYZ ||
                inst.opcode == Opcode::BUFFER_STORE_FORMAT_XYZW ||
                inst.opcode == Opcode::TBUFFER_STORE_FORMAT_X ||
                inst.opcode == Opcode::TBUFFER_STORE_FORMAT_XY ||
                inst.opcode == Opcode::TBUFFER_STORE_FORMAT_XYZ ||
                inst.opcode == Opcode::TBUFFER_STORE_FORMAT_XYZW;
            const auto& raw = inst.control.mubuf;
            const auto& format = inst.control.mtbuf;
            const auto address = typed ? EncodeBufferAddress(format, a, inst.src[3])
                                       : EncodeBufferAddress(raw, a, inst.src[3]);
            const Word sharp = inst.src[2].code * 4;
            const Word count = typed ? format.count : raw.count;
            const bool tfe = typed ? format.tfe : raw.tfe;
            const bool invalid = typed ? format.addr64 || !format.dfmt
                                       : raw.addr64 || raw.lds;
            if (invalid || (tfe && store) || !count || count > 4 || !address || !Vector(b) ||
                b.code + count > VectorRegisters - Word(tfe) || !Scalar(inst.src[2]) ||
                sharp > ScalarRegisters - 4)
                return bad();
            const Word layout = typed ? static_cast<Word>(format.dfmt) |
                                            (static_cast<Word>(format.nfmt) << 4)
                                      : 0u;
            if (!result.raw_buffer_sgpr)
                result.raw_buffer_sgpr = sharp;
            result.buffer_mask |= 1u << (sharp / 4);
            if (store) {
                result.writes_buffer = true;
                result.write_buffer_mask |= 1u << (sharp / 4);
            }
            op = {Op::FormattedBufferRead, b.code,
                  (*address & BufferAddress::NoVector) ? 0u : a.code, sharp,
                  *address | (Mask{count - 1} << 13) | (Mask{layout} << BufferFormatShift) |
                      (store ? BufferTransferStore : 0u) |
                      (tfe ? BufferTfe : 0u) |
                      ((typed ? format.glc : raw.glc) ? BufferGloballyCoherent : 0u) |
                      ((typed ? format.slc : raw.slc) ? BufferSystemCoherent : 0u)};
            break;
        }
        case Opcode::IMAGE_STORE:
        case Opcode::IMAGE_STORE_MIP:
        case Opcode::IMAGE_ATOMIC_SWAP:
        case Opcode::IMAGE_ATOMIC_CMPSWAP:
        case Opcode::IMAGE_ATOMIC_FCMPSWAP:
        case Opcode::IMAGE_ATOMIC_ADD:
        case Opcode::IMAGE_ATOMIC_SUB:
        case Opcode::IMAGE_ATOMIC_SMIN:
        case Opcode::IMAGE_ATOMIC_UMIN:
        case Opcode::IMAGE_ATOMIC_SMAX:
        case Opcode::IMAGE_ATOMIC_UMAX:
        case Opcode::IMAGE_ATOMIC_AND:
        case Opcode::IMAGE_ATOMIC_OR:
        case Opcode::IMAGE_ATOMIC_XOR:
        case Opcode::IMAGE_ATOMIC_INC:
        case Opcode::IMAGE_ATOMIC_DEC:
        case Opcode::IMAGE_ATOMIC_FMIN:
        case Opcode::IMAGE_ATOMIC_FMAX: {
            const bool has_mip = inst.opcode == Opcode::IMAGE_STORE_MIP;
            const bool atomic = inst.opcode != Opcode::IMAGE_STORE && !has_mip;
            const auto& image = inst.control.mimg;
            const Word sharp = inst.src[2].code * 4;
            const Word count = atomic ? ((inst.opcode == Opcode::IMAGE_ATOMIC_CMPSWAP ||
                                          inst.opcode == Opcode::IMAGE_ATOMIC_FCMPSWAP) ? 2 : 1)
                                      : std::popcount(Word(image.dmask));
            if (!Vector(dst) || !Vector(a) || !Scalar(inst.src[2]) || sharp > ScalarRegisters - 8 ||
                a.code > VectorRegisters - (1 + Word(image.da) + Word(has_mip)) ||
                dst.code > VectorRegisters - count ||
                image.r128 || image.tfe || image.lwe ||
                (atomic ? image.dmask != (count == 2 ? 3u : 1u)
                        : image.dmask == 0))
                return bad();
            result.image_mask |= 1u << (sharp / 4);
            result.write_image_mask |= 1u << (sharp / 4);
            AtomicFunction fn{};
            switch (inst.opcode) {
            case Opcode::IMAGE_STORE:
            case Opcode::IMAGE_STORE_MIP:
                break;
            case Opcode::IMAGE_ATOMIC_SWAP:
                fn = AtomicFunction::Swap;
                break;
            case Opcode::IMAGE_ATOMIC_CMPSWAP:
                fn = AtomicFunction::CmpSwap;
                break;
            case Opcode::IMAGE_ATOMIC_FCMPSWAP:
                fn = AtomicFunction::CmpSwapF;
                break;
            case Opcode::IMAGE_ATOMIC_ADD:
                fn = AtomicFunction::Add;
                break;
            case Opcode::IMAGE_ATOMIC_SUB:
                fn = AtomicFunction::Sub;
                break;
            case Opcode::IMAGE_ATOMIC_SMIN:
                fn = AtomicFunction::MinS;
                break;
            case Opcode::IMAGE_ATOMIC_UMIN:
                fn = AtomicFunction::MinU;
                break;
            case Opcode::IMAGE_ATOMIC_SMAX:
                fn = AtomicFunction::MaxS;
                break;
            case Opcode::IMAGE_ATOMIC_UMAX:
                fn = AtomicFunction::MaxU;
                break;
            case Opcode::IMAGE_ATOMIC_AND:
                fn = AtomicFunction::And;
                break;
            case Opcode::IMAGE_ATOMIC_OR:
                fn = AtomicFunction::Or;
                break;
            case Opcode::IMAGE_ATOMIC_XOR:
                fn = AtomicFunction::Xor;
                break;
            case Opcode::IMAGE_ATOMIC_INC:
                fn = AtomicFunction::Inc;
                break;
            case Opcode::IMAGE_ATOMIC_DEC:
                fn = AtomicFunction::Dec;
                break;
            case Opcode::IMAGE_ATOMIC_FMIN:
                fn = AtomicFunction::MinF;
                break;
            case Opcode::IMAGE_ATOMIC_FMAX:
                fn = AtomicFunction::MaxF;
                break;
            default:
                return bad();
            }
            const Word payload = atomic ? (EncodeBufferImageAtomic(fn) | (image.glc ? 16u : 0u))
                                        : Word(image.dmask) |
                                              (image.glc ? ImageGloballyCoherent : 0u);
            op = {atomic ? Op::ImageAtomic2D : Op::ImageStore2D, dst.code, a.code, sharp,
                  payload | (image.da ? ImageArrayView : 0u) | (has_mip ? ImageMipOperand : 0u) |
                      (image.slc ? ImageSystemCoherent : 0u)};
            break;
        }
        case Opcode::IMAGE_GET_LOD: {
            const auto& image = inst.control.mimg;
            const Word sharp = inst.src[2].code * 4;
            const Word sampler = inst.src[3].code * 4;
            // Implicit derivatives require a fragment quad. The raw and
            // clamped outputs occupy channels Y and X, respectively.
            if (!allow_interpolation || !Vector(dst) || !Vector(a) ||
                !Scalar(inst.src[2]) || !Scalar(inst.src[3]) ||
                sharp > ScalarRegisters - 8 || sampler > ScalarRegisters - 4 ||
                !image.dmask || (image.dmask & ~3u) || image.unrm ||
                dst.code > VectorRegisters - std::popcount(Word(image.dmask)) ||
                a.code > VectorRegisters - (image.da ? 3u : 2u) ||
                image.r128 || image.tfe || image.lwe || image.glc || image.slc)
                return bad();
            result.image_mask |= 1u << (sharp / 4);
            op = {Op::ImageLoad2D, dst.code, a.code, sharp,
                  Mask{image.dmask} | 16u | 65536u | ImageQueryLod |
                      (image.da ? ImageArrayView : 0u) | (Mask{sampler} << 8)};
            break;
        }
        case Opcode::IMAGE_GET_RESINFO: {
            const auto& image = inst.control.mimg;
            const Word sharp = inst.src[2].code * 4;
            if (!Vector(dst) || !Vector(a) || !Scalar(inst.src[2]) || sharp > ScalarRegisters - 8 ||
                !image.dmask || dst.code > VectorRegisters - std::popcount(Word(image.dmask)) ||
                image.r128 || image.tfe || image.lwe || image.glc || image.slc)
                return bad();
            result.image_mask |= 1u << (sharp / 4);
            op = {Op::ImageLoad2D, dst.code, a.code, sharp,
                  ImageQueryDimensions | Word(image.dmask) |
                      (image.da ? ImageArrayView : 0u)};
            break;
        }
        case Opcode::IMAGE_LOAD_PCK:
        case Opcode::IMAGE_LOAD_PCK_SGN:
        case Opcode::IMAGE_LOAD_MIP_PCK:
        case Opcode::IMAGE_LOAD_MIP_PCK_SGN:
        case Opcode::IMAGE_STORE_PCK:
        case Opcode::IMAGE_STORE_MIP_PCK: {
            const auto& image = inst.control.mimg;
            const bool store = inst.opcode == Opcode::IMAGE_STORE_PCK ||
                               inst.opcode == Opcode::IMAGE_STORE_MIP_PCK;
            const bool mip = inst.opcode == Opcode::IMAGE_LOAD_MIP_PCK ||
                             inst.opcode == Opcode::IMAGE_LOAD_MIP_PCK_SGN ||
                             inst.opcode == Opcode::IMAGE_STORE_MIP_PCK;
            const bool sign = inst.opcode == Opcode::IMAGE_LOAD_PCK_SGN ||
                              inst.opcode == Opcode::IMAGE_LOAD_MIP_PCK_SGN;
            const Word sharp = inst.src[2].code * 4;
            if (!Vector(dst) || !Vector(a) || !Scalar(inst.src[2]) ||
                sharp > ScalarRegisters - 8 || !image.dmask ||
                a.code > VectorRegisters - (1 + Word(image.da) + Word(mip)) ||
                dst.code > VectorRegisters - std::popcount(Word(image.dmask)) ||
                image.r128 || image.tfe || image.lwe || image.slc || image.glc)
                return bad();
            result.image_mask |= 1u << (sharp / 4);
            if (store)
                result.write_image_mask |= 1u << (sharp / 4);
            op = {store ? Op::ImageStore2D : Op::ImageLoad2D, dst.code, a.code, sharp,
                  Word(image.dmask) | ImagePacked | (sign ? ImagePackedSigned : 0u) |
                      (mip ? ImageMipOperand : 0u) | (image.da ? ImageArrayView : 0u)};
            break;
        }
        case Opcode::IMAGE_LOAD:
        case Opcode::IMAGE_LOAD_MIP:
        case Opcode::IMAGE_SAMPLE:
        case Opcode::IMAGE_SAMPLE_D:
        case Opcode::IMAGE_SAMPLE_L:
        case Opcode::IMAGE_SAMPLE_B:
        case Opcode::IMAGE_SAMPLE_LZ:
        case Opcode::IMAGE_SAMPLE_O:
        case Opcode::IMAGE_SAMPLE_D_O:
        case Opcode::IMAGE_SAMPLE_L_O:
        case Opcode::IMAGE_SAMPLE_B_O:
        case Opcode::IMAGE_SAMPLE_LZ_O:
        case Opcode::IMAGE_GATHER4:
        case Opcode::IMAGE_GATHER4_L:
        case Opcode::IMAGE_GATHER4_B:
        case Opcode::IMAGE_GATHER4_LZ:
        case Opcode::IMAGE_GATHER4_O:
        case Opcode::IMAGE_GATHER4_L_O:
        case Opcode::IMAGE_GATHER4_B_O:
        case Opcode::IMAGE_GATHER4_LZ_O:
        case Opcode::IMAGE_SAMPLE_C:
        case Opcode::IMAGE_SAMPLE_C_D:
        case Opcode::IMAGE_SAMPLE_C_L:
        case Opcode::IMAGE_SAMPLE_C_B:
        case Opcode::IMAGE_SAMPLE_C_LZ:
        case Opcode::IMAGE_SAMPLE_C_O:
        case Opcode::IMAGE_SAMPLE_C_D_O:
        case Opcode::IMAGE_SAMPLE_C_L_O:
        case Opcode::IMAGE_SAMPLE_C_B_O:
        case Opcode::IMAGE_SAMPLE_C_LZ_O:
        case Opcode::IMAGE_GATHER4_C:
        case Opcode::IMAGE_GATHER4_C_L:
        case Opcode::IMAGE_GATHER4_C_B:
        case Opcode::IMAGE_GATHER4_C_LZ:
        case Opcode::IMAGE_GATHER4_C_O:
        case Opcode::IMAGE_GATHER4_C_L_O:
        case Opcode::IMAGE_GATHER4_C_B_O:
        case Opcode::IMAGE_GATHER4_C_LZ_O:
        case Opcode::IMAGE_SAMPLE_CL:
        case Opcode::IMAGE_SAMPLE_D_CL:
        case Opcode::IMAGE_SAMPLE_B_CL:
        case Opcode::IMAGE_SAMPLE_C_CL:
        case Opcode::IMAGE_SAMPLE_C_D_CL:
        case Opcode::IMAGE_SAMPLE_C_B_CL:
        case Opcode::IMAGE_SAMPLE_CL_O:
        case Opcode::IMAGE_SAMPLE_D_CL_O:
        case Opcode::IMAGE_SAMPLE_B_CL_O:
        case Opcode::IMAGE_SAMPLE_C_CL_O:
        case Opcode::IMAGE_SAMPLE_C_D_CL_O:
        case Opcode::IMAGE_SAMPLE_C_B_CL_O:
        case Opcode::IMAGE_GATHER4_CL:
        case Opcode::IMAGE_GATHER4_B_CL:
        case Opcode::IMAGE_GATHER4_C_CL:
        case Opcode::IMAGE_GATHER4_C_B_CL:
        case Opcode::IMAGE_GATHER4_CL_O:
        case Opcode::IMAGE_GATHER4_B_CL_O:
        case Opcode::IMAGE_GATHER4_C_CL_O:
        case Opcode::IMAGE_GATHER4_C_B_CL_O:
        case Opcode::IMAGE_SAMPLE_CD:
        case Opcode::IMAGE_SAMPLE_CD_CL:
        case Opcode::IMAGE_SAMPLE_C_CD:
        case Opcode::IMAGE_SAMPLE_C_CD_CL:
        case Opcode::IMAGE_SAMPLE_CD_O:
        case Opcode::IMAGE_SAMPLE_CD_CL_O:
        case Opcode::IMAGE_SAMPLE_C_CD_O:
        case Opcode::IMAGE_SAMPLE_C_CD_CL_O: {
            // The clamp is a trailing VADDR operand, after the image coordinates.
            // Normalize to the existing operation families, keeping the clamp
            // distinct so the executor can combine it with the sampler LOD range.
            auto opcode = inst.opcode;
            bool lod_clamp = false;
            bool coarse_gradients = false;
            switch (opcode) {
            case Opcode::IMAGE_SAMPLE_CD_CL:
                lod_clamp = true;
                [[fallthrough]];
            case Opcode::IMAGE_SAMPLE_CD:
                opcode = Opcode::IMAGE_SAMPLE_D;
                coarse_gradients = true;
                break;
            case Opcode::IMAGE_SAMPLE_C_CD_CL:
                lod_clamp = true;
                [[fallthrough]];
            case Opcode::IMAGE_SAMPLE_C_CD:
                opcode = Opcode::IMAGE_SAMPLE_C_D;
                coarse_gradients = true;
                break;
            case Opcode::IMAGE_SAMPLE_CD_CL_O:
                lod_clamp = true;
                [[fallthrough]];
            case Opcode::IMAGE_SAMPLE_CD_O:
                opcode = Opcode::IMAGE_SAMPLE_D_O;
                coarse_gradients = true;
                break;
            case Opcode::IMAGE_SAMPLE_C_CD_CL_O:
                lod_clamp = true;
                [[fallthrough]];
            case Opcode::IMAGE_SAMPLE_C_CD_O:
                opcode = Opcode::IMAGE_SAMPLE_C_D_O;
                coarse_gradients = true;
                break;
            case Opcode::IMAGE_SAMPLE_CL:
                opcode = Opcode::IMAGE_SAMPLE;
                break;
            case Opcode::IMAGE_SAMPLE_D_CL:
                opcode = Opcode::IMAGE_SAMPLE_D;
                break;
            case Opcode::IMAGE_SAMPLE_B_CL:
                opcode = Opcode::IMAGE_SAMPLE_B;
                break;
            case Opcode::IMAGE_SAMPLE_C_CL:
                opcode = Opcode::IMAGE_SAMPLE_C;
                break;
            case Opcode::IMAGE_SAMPLE_C_D_CL:
                opcode = Opcode::IMAGE_SAMPLE_C_D;
                break;
            case Opcode::IMAGE_SAMPLE_C_B_CL:
                opcode = Opcode::IMAGE_SAMPLE_C_B;
                break;
            case Opcode::IMAGE_SAMPLE_CL_O:
                opcode = Opcode::IMAGE_SAMPLE_O;
                break;
            case Opcode::IMAGE_SAMPLE_D_CL_O:
                opcode = Opcode::IMAGE_SAMPLE_D_O;
                break;
            case Opcode::IMAGE_SAMPLE_B_CL_O:
                opcode = Opcode::IMAGE_SAMPLE_B_O;
                break;
            case Opcode::IMAGE_SAMPLE_C_CL_O:
                opcode = Opcode::IMAGE_SAMPLE_C_O;
                break;
            case Opcode::IMAGE_SAMPLE_C_D_CL_O:
                opcode = Opcode::IMAGE_SAMPLE_C_D_O;
                break;
            case Opcode::IMAGE_SAMPLE_C_B_CL_O:
                opcode = Opcode::IMAGE_SAMPLE_C_B_O;
                break;
            case Opcode::IMAGE_GATHER4_CL:
                opcode = Opcode::IMAGE_GATHER4;
                break;
            case Opcode::IMAGE_GATHER4_B_CL:
                opcode = Opcode::IMAGE_GATHER4_B;
                break;
            case Opcode::IMAGE_GATHER4_C_CL:
                opcode = Opcode::IMAGE_GATHER4_C;
                break;
            case Opcode::IMAGE_GATHER4_C_B_CL:
                opcode = Opcode::IMAGE_GATHER4_C_B;
                break;
            case Opcode::IMAGE_GATHER4_CL_O:
                opcode = Opcode::IMAGE_GATHER4_O;
                break;
            case Opcode::IMAGE_GATHER4_B_CL_O:
                opcode = Opcode::IMAGE_GATHER4_B_O;
                break;
            case Opcode::IMAGE_GATHER4_C_CL_O:
                opcode = Opcode::IMAGE_GATHER4_C_O;
                break;
            case Opcode::IMAGE_GATHER4_C_B_CL_O:
                opcode = Opcode::IMAGE_GATHER4_C_B_O;
                break;
            default:
                break;
            }
            lod_clamp |= !coarse_gradients && opcode != inst.opcode;
            const bool gather =
                opcode == Opcode::IMAGE_GATHER4 || opcode == Opcode::IMAGE_GATHER4_L ||
                opcode == Opcode::IMAGE_GATHER4_B || opcode == Opcode::IMAGE_GATHER4_LZ ||
                opcode == Opcode::IMAGE_GATHER4_O || opcode == Opcode::IMAGE_GATHER4_L_O ||
                opcode == Opcode::IMAGE_GATHER4_B_O || opcode == Opcode::IMAGE_GATHER4_LZ_O ||
                opcode == Opcode::IMAGE_GATHER4_C || opcode == Opcode::IMAGE_GATHER4_C_L ||
                opcode == Opcode::IMAGE_GATHER4_C_B || opcode == Opcode::IMAGE_GATHER4_C_LZ ||
                opcode == Opcode::IMAGE_GATHER4_C_O || opcode == Opcode::IMAGE_GATHER4_C_L_O ||
                opcode == Opcode::IMAGE_GATHER4_C_B_O || opcode == Opcode::IMAGE_GATHER4_C_LZ_O;
            const bool comparison =
                opcode == Opcode::IMAGE_SAMPLE_C || opcode == Opcode::IMAGE_SAMPLE_C_D ||
                opcode == Opcode::IMAGE_SAMPLE_C_L || opcode == Opcode::IMAGE_SAMPLE_C_B ||
                opcode == Opcode::IMAGE_SAMPLE_C_LZ || opcode == Opcode::IMAGE_SAMPLE_C_O ||
                opcode == Opcode::IMAGE_SAMPLE_C_D_O || opcode == Opcode::IMAGE_SAMPLE_C_L_O ||
                opcode == Opcode::IMAGE_SAMPLE_C_B_O || opcode == Opcode::IMAGE_SAMPLE_C_LZ_O ||
                opcode == Opcode::IMAGE_GATHER4_C || opcode == Opcode::IMAGE_GATHER4_C_L ||
                opcode == Opcode::IMAGE_GATHER4_C_B || opcode == Opcode::IMAGE_GATHER4_C_LZ ||
                opcode == Opcode::IMAGE_GATHER4_C_O || opcode == Opcode::IMAGE_GATHER4_C_L_O ||
                opcode == Opcode::IMAGE_GATHER4_C_B_O || opcode == Opcode::IMAGE_GATHER4_C_LZ_O;
            const bool explicit_mip = opcode == Opcode::IMAGE_LOAD_MIP;
            const bool explicit_lod =
                opcode == Opcode::IMAGE_SAMPLE_L || opcode == Opcode::IMAGE_SAMPLE_L_O ||
                opcode == Opcode::IMAGE_SAMPLE_C_L || opcode == Opcode::IMAGE_SAMPLE_C_L_O ||
                opcode == Opcode::IMAGE_GATHER4_L || opcode == Opcode::IMAGE_GATHER4_L_O ||
                opcode == Opcode::IMAGE_GATHER4_C_L || opcode == Opcode::IMAGE_GATHER4_C_L_O;
            const bool explicit_gradients =
                opcode == Opcode::IMAGE_SAMPLE_D || opcode == Opcode::IMAGE_SAMPLE_D_O ||
                opcode == Opcode::IMAGE_SAMPLE_C_D || opcode == Opcode::IMAGE_SAMPLE_C_D_O;
            const bool sample_bias =
                opcode == Opcode::IMAGE_SAMPLE_B || opcode == Opcode::IMAGE_SAMPLE_B_O ||
                opcode == Opcode::IMAGE_SAMPLE_C_B || opcode == Opcode::IMAGE_SAMPLE_C_B_O ||
                opcode == Opcode::IMAGE_GATHER4_B || opcode == Opcode::IMAGE_GATHER4_B_O ||
                opcode == Opcode::IMAGE_GATHER4_C_B || opcode == Opcode::IMAGE_GATHER4_C_B_O;
            const bool level_zero =
                opcode == Opcode::IMAGE_SAMPLE_LZ || opcode == Opcode::IMAGE_SAMPLE_LZ_O ||
                opcode == Opcode::IMAGE_SAMPLE_C_LZ || opcode == Opcode::IMAGE_SAMPLE_C_LZ_O ||
                opcode == Opcode::IMAGE_GATHER4_LZ || opcode == Opcode::IMAGE_GATHER4_LZ_O ||
                opcode == Opcode::IMAGE_GATHER4_C_LZ || opcode == Opcode::IMAGE_GATHER4_C_LZ_O;
            const bool offset =
                opcode == Opcode::IMAGE_SAMPLE_O || opcode == Opcode::IMAGE_SAMPLE_D_O ||
                opcode == Opcode::IMAGE_SAMPLE_L_O || opcode == Opcode::IMAGE_SAMPLE_B_O ||
                opcode == Opcode::IMAGE_SAMPLE_LZ_O || opcode == Opcode::IMAGE_GATHER4_LZ_O ||
                opcode == Opcode::IMAGE_SAMPLE_C_O || opcode == Opcode::IMAGE_SAMPLE_C_D_O ||
                opcode == Opcode::IMAGE_SAMPLE_C_L_O || opcode == Opcode::IMAGE_SAMPLE_C_B_O ||
                opcode == Opcode::IMAGE_SAMPLE_C_LZ_O || opcode == Opcode::IMAGE_GATHER4_C_LZ_O ||
                opcode == Opcode::IMAGE_GATHER4_O || opcode == Opcode::IMAGE_GATHER4_L_O ||
                opcode == Opcode::IMAGE_GATHER4_B_O || opcode == Opcode::IMAGE_GATHER4_C_O ||
                opcode == Opcode::IMAGE_GATHER4_C_L_O || opcode == Opcode::IMAGE_GATHER4_C_B_O;
            const bool sampled = opcode != Opcode::IMAGE_LOAD && !explicit_mip;
            const bool storage_load = !sampled;
            const auto& image = inst.control.mimg;
            const Word sharp = inst.src[2].code * 4;
            if (!Vector(dst) || !Vector(a) || !Scalar(inst.src[2]) || sharp > ScalarRegisters - 8 ||
                a.code > VectorRegisters - (image.da ? 3u : 2u) -
                             Word(explicit_mip || explicit_lod || sample_bias) - Word(offset) -
                             Word(comparison) - Word(lod_clamp) -
                             (explicit_gradients ? 4u : 0u) ||
                (explicit_gradients && image.unrm) || (coarse_gradients && !allow_interpolation) ||
                (lod_clamp && (image.unrm || (!explicit_gradients && !allow_interpolation))) ||
                (gather && (image.unrm || std::popcount(Word(image.dmask)) != 1)) ||
                (comparison && (image.unrm || (gather && image.dmask != 1))) ||
                (sample_bias && (!allow_interpolation || image.unrm)) || !image.dmask ||
                dst.code > VectorRegisters - (gather ? 4u : std::popcount(Word(image.dmask))) -
                               Word(image.tfe) ||
                image.r128 || (image.tfe && sampled) || image.lwe ||
                (image.glc && !storage_load) || (image.slc && !storage_load))
                return bad();
            const Word sampler = sampled ? inst.src[3].code * 4 : 0;
            if (sampled && (!Scalar(inst.src[3]) || sampler > ScalarRegisters - 4))
                return bad();
            result.image_mask |= 1u << (sharp / 4);
            op = {Op::ImageLoad2D, dst.code, a.code, sharp,
                  Mask(image.dmask) | (sampled ? 16u : 0u) | (sampled && image.unrm ? 32u : 0u) |
                      (explicit_mip ? 64u : 0u) | (level_zero ? 128u : 0u) |
                      (explicit_lod ? 32768u : 0u) |
                      (allow_interpolation &&
                               (opcode == Opcode::IMAGE_SAMPLE ||
                                opcode == Opcode::IMAGE_SAMPLE_O ||
                                opcode == Opcode::IMAGE_SAMPLE_C ||
                                opcode == Opcode::IMAGE_SAMPLE_C_O || sample_bias ||
                                (gather && !level_zero && !explicit_lod)) &&
                               !image.unrm
                           ? 65536u
                           : 0u) |
                      (image.da ? 262144u : 0u) |
                      (explicit_gradients ? ImageExplicitGradients : 0u) |
                      (coarse_gradients ? ImageCoarseGradients : 0u) |
                      (sample_bias ? ImageShaderLodBias : 0u) | (offset ? ImageTexelOffset : 0u) |
                      (gather ? ImageGather : 0u) |
                      (comparison ? ImageDepthCompare : 0u) |
                      (lod_clamp ? ImageShaderLodClamp : 0u) | (image.tfe ? ImageTfe : 0u) |
                      (image.glc && storage_load ? ImageGloballyCoherent : 0u) |
                      (image.slc && storage_load ? ImageSystemCoherent : 0u) |
                      (Mask{sampler} << 8)};
            break;
        }
        case Opcode::BUFFER_LOAD_DWORD:
        case Opcode::BUFFER_STORE_DWORD:
        case Opcode::BUFFER_ATOMIC_SWAP:
        case Opcode::BUFFER_ATOMIC_CMPSWAP:
        case Opcode::BUFFER_ATOMIC_FCMPSWAP:
        case Opcode::BUFFER_ATOMIC_ADD:
        case Opcode::BUFFER_ATOMIC_SUB:
        case Opcode::BUFFER_ATOMIC_SMIN:
        case Opcode::BUFFER_ATOMIC_UMIN:
        case Opcode::BUFFER_ATOMIC_SMAX:
        case Opcode::BUFFER_ATOMIC_UMAX:
        case Opcode::BUFFER_ATOMIC_AND:
        case Opcode::BUFFER_ATOMIC_OR:
        case Opcode::BUFFER_ATOMIC_XOR:
        case Opcode::BUFFER_ATOMIC_INC:
        case Opcode::BUFFER_ATOMIC_DEC:
        case Opcode::BUFFER_ATOMIC_FMIN:
        case Opcode::BUFFER_ATOMIC_FMAX:
        case Opcode::BUFFER_ATOMIC_SWAP_X2:
        case Opcode::BUFFER_ATOMIC_CMPSWAP_X2:
        case Opcode::BUFFER_ATOMIC_ADD_X2:
        case Opcode::BUFFER_ATOMIC_SUB_X2:
        case Opcode::BUFFER_ATOMIC_SMIN_X2:
        case Opcode::BUFFER_ATOMIC_UMIN_X2:
        case Opcode::BUFFER_ATOMIC_SMAX_X2:
        case Opcode::BUFFER_ATOMIC_UMAX_X2:
        case Opcode::BUFFER_ATOMIC_AND_X2:
        case Opcode::BUFFER_ATOMIC_OR_X2:
        case Opcode::BUFFER_ATOMIC_XOR_X2:
        case Opcode::BUFFER_ATOMIC_INC_X2:
        case Opcode::BUFFER_ATOMIC_DEC_X2:
        case Opcode::BUFFER_ATOMIC_FMIN_X2:
        case Opcode::BUFFER_ATOMIC_FCMPSWAP_X2:
        case Opcode::BUFFER_ATOMIC_FMAX_X2: {
            const auto& buf = inst.control.mubuf;
            const auto soffset = Immediate(inst.src[3]);
            const Word sharp = inst.src[2].code * 4;
            // Only one raw, linear resource; no swizzle, format conversion,
            // per-thread implicit indexing, trap/status, or nonzero scalar offset.
            const bool atomic = inst.opcode != Opcode::BUFFER_LOAD_DWORD &&
                                inst.opcode != Opcode::BUFFER_STORE_DWORD;
            const bool wide = (inst.opcode >= Opcode::BUFFER_ATOMIC_SWAP_X2 &&
                               inst.opcode <= Opcode::BUFFER_ATOMIC_DEC_X2) ||
                              inst.opcode == Opcode::BUFFER_ATOMIC_FMIN_X2 ||
                              inst.opcode == Opcode::BUFFER_ATOMIC_FCMPSWAP_X2 ||
                              inst.opcode == Opcode::BUFFER_ATOMIC_FMAX_X2;
            const bool write = inst.opcode != Opcode::BUFFER_LOAD_DWORD;
            if (offchip && sharp == offchip->descriptor_sgpr) {
                const bool store = inst.opcode == Opcode::BUFFER_STORE_DWORD;
                const bool scalar_ok =
                    offchip->offset_sgpr
                        ? Scalar(inst.src[3]) && inst.src[3].code == *offchip->offset_sgpr
                        : soffset && *soffset == 0;
                if (atomic || inst.encoding != Gcn::InstEncoding::MUBUF || buf.idxen ||
                    !buf.offen || buf.addr64 || buf.lds || buf.tfe || buf.glc || buf.slc ||
                    !Vector(a) || !Vector(b) || !Scalar(inst.src[2]) || !scalar_ok ||
                    (store && !offchip->writable))
                    return bad();
                result.offchip_sgpr = sharp;
                op = {Op::PatchMemoryTransfer, b.code, a.code, sharp,
                      Mask{buf.offset} | (store ? 16384u : 0u) |
                          (Mask{offchip->offset_sgpr.value_or(ScalarRegisters)} << 15)};
                break;
            }
            // Follow native ring elimination's coherent-transfer convention.
            // This is an explicit diagnostic stage profile, not a general buffer store.
            if (geometry_ring && buf.glc && buf.slc && !atomic) {
                const auto& ring = *geometry_ring;
                if (inst.encoding != Gcn::InstEncoding::MUBUF || buf.addr64 || buf.lds || buf.tfe ||
                    !Vector(b) || !Scalar(inst.src[2]) || sharp > ScalarRegisters - 4 ||
                    buf.offset % 4)
                    return bad();
                const bool read = inst.opcode == Opcode::BUFFER_LOAD_DWORD;
                auto& slot = read ? result.geometry_read_sgpr : result.geometry_write_sgpr;
                if ((slot && *slot != sharp) || (read && ring.export_stage))
                    return bad();
                slot = sharp;
                if (read) {
                    if (buf.offset || buf.idxen == buf.offen || !Vector(a))
                        return bad();
                    Word selector{};
                    if (soffset && *soffset % 256 == 0 && *soffset / 256 < ring.input_components)
                        selector = *soffset / 256;
                    else if (Scalar(inst.src[3]))
                        selector = 0x10000u | inst.src[3].code;
                    else
                        return bad();
                    op = {Op::GeometryRead, b.code, a.code, ring.input_slot, selector};
                } else {
                    Word target{}, component{};
                    if (ring.export_stage) {
                        if (buf.offset / 4 >= ring.input_components)
                            return bad();
                        target = buf.offset < 16 ? 12 : 32 + buf.offset / 16 - 1;
                        component = (buf.offset / 4) % 4;
                    } else {
                        const Word stride = ring.output_vertices * 4;
                        if (buf.offset >= stride * ring.output_dwords)
                            return bad();
                        const Word copy_offset = (buf.offset / stride) * stride * 16;
                        const auto attr =
                            std::ranges::find_if(ring.copy_attributes, [&](const auto& entry) {
                                return entry.byte_offset == copy_offset;
                            });
                        if (attr == ring.copy_attributes.end())
                            return bad();
                        target = attr->target;
                        component = attr->component;
                    }
                    if (target >= ExportTargets || component >= 4)
                        return bad();
                    op = {Op::Export, target, 1u << component, ring.export_stage ? 1u : 0u,
                          Mask{b.code} << (component * 8)};
                }
                break;
            }
            if (inst.opcode == Opcode::BUFFER_STORE_DWORD && factor &&
                sharp == factor->descriptor_sgpr) {
                if (inst.encoding != Gcn::InstEncoding::MUBUF || buf.idxen || !buf.offen ||
                    buf.addr64 || buf.lds || buf.tfe || buf.glc || buf.slc || !Vector(a) ||
                    !Vector(b) || !Scalar(inst.src[2]) || !Scalar(inst.src[3]) ||
                    sharp > ScalarRegisters - 4 || inst.src[3].code != factor->offset_sgpr)
                    return bad();
                result.tess_factor_sgpr = sharp;
                op = {Op::TessFactorStore, b.code, a.code, sharp,
                      Mask{buf.offset} | (Mask{factor->offset_sgpr} << 14)};
                break;
            }
            const auto address = EncodeBufferAddress(buf, a, inst.src[3]);
            if (inst.encoding != Gcn::InstEncoding::MUBUF || buf.addr64 || buf.lds ||
                (buf.tfe && write) ||
                !address || !Vector(b) ||
                !Scalar(inst.src[2]) || sharp > ScalarRegisters - 4)
                return bad();
            if (!result.raw_buffer_sgpr)
                result.raw_buffer_sgpr = sharp;
            result.writes_buffer |= write;
            result.buffer_mask |= 1u << (sharp / 4);
            if (write)
                result.write_buffer_mask |= 1u << (sharp / 4);
            Mask flags = *address;
            AtomicFunction fn{};
            if (atomic) {
                switch (inst.opcode) {
                case Opcode::BUFFER_ATOMIC_SWAP:
                case Opcode::BUFFER_ATOMIC_SWAP_X2:
                    fn = AtomicFunction::Swap;
                    break;
                case Opcode::BUFFER_ATOMIC_CMPSWAP:
                case Opcode::BUFFER_ATOMIC_CMPSWAP_X2:
                    fn = AtomicFunction::CmpSwap;
                    break;
                case Opcode::BUFFER_ATOMIC_FCMPSWAP:
                case Opcode::BUFFER_ATOMIC_FCMPSWAP_X2:
                    fn = AtomicFunction::CmpSwapF;
                    break;
                case Opcode::BUFFER_ATOMIC_ADD:
                case Opcode::BUFFER_ATOMIC_ADD_X2:
                    fn = AtomicFunction::Add;
                    break;
                case Opcode::BUFFER_ATOMIC_SUB:
                case Opcode::BUFFER_ATOMIC_SUB_X2:
                    fn = AtomicFunction::Sub;
                    break;
                case Opcode::BUFFER_ATOMIC_SMIN:
                case Opcode::BUFFER_ATOMIC_SMIN_X2:
                    fn = AtomicFunction::MinS;
                    break;
                case Opcode::BUFFER_ATOMIC_UMIN:
                case Opcode::BUFFER_ATOMIC_UMIN_X2:
                    fn = AtomicFunction::MinU;
                    break;
                case Opcode::BUFFER_ATOMIC_SMAX:
                case Opcode::BUFFER_ATOMIC_SMAX_X2:
                    fn = AtomicFunction::MaxS;
                    break;
                case Opcode::BUFFER_ATOMIC_UMAX:
                case Opcode::BUFFER_ATOMIC_UMAX_X2:
                    fn = AtomicFunction::MaxU;
                    break;
                case Opcode::BUFFER_ATOMIC_AND:
                case Opcode::BUFFER_ATOMIC_AND_X2:
                    fn = AtomicFunction::And;
                    break;
                case Opcode::BUFFER_ATOMIC_OR:
                case Opcode::BUFFER_ATOMIC_OR_X2:
                    fn = AtomicFunction::Or;
                    break;
                case Opcode::BUFFER_ATOMIC_XOR:
                case Opcode::BUFFER_ATOMIC_XOR_X2:
                    fn = AtomicFunction::Xor;
                    break;
                case Opcode::BUFFER_ATOMIC_INC:
                case Opcode::BUFFER_ATOMIC_INC_X2:
                    fn = AtomicFunction::Inc;
                    break;
                case Opcode::BUFFER_ATOMIC_DEC:
                case Opcode::BUFFER_ATOMIC_DEC_X2:
                    fn = AtomicFunction::Dec;
                    break;
                case Opcode::BUFFER_ATOMIC_FMIN:
                case Opcode::BUFFER_ATOMIC_FMIN_X2:
                    fn = AtomicFunction::MinF;
                    break;
                case Opcode::BUFFER_ATOMIC_FMAX:
                case Opcode::BUFFER_ATOMIC_FMAX_X2:
                    fn = AtomicFunction::MaxF;
                    break;
                default:
                    return bad();
                }
                const Word operands = (wide ? 2u : 1u) * (AtomicTwoOperand(fn) ? 2u : 1u);
                if (b.code > VectorRegisters - operands - Word(buf.tfe))
                    return bad();
                flags |= (Mask{EncodeBufferImageAtomic(fn)} << 13) |
                         (buf.glc ? 1u << 17 : 0u);
            }
            flags |= (buf.glc ? BufferGloballyCoherent : 0u) |
                     (buf.slc ? BufferSystemCoherent : 0u) |
                     (buf.tfe ? BufferTfe : 0u);
            op = {wide    ? Op::BufferAtomic64
                  : atomic ? Op::BufferAtomic32
                  : write ? Op::BufferWrite32
                          : Op::BufferRead32,
                  b.code, buf.idxen || buf.offen ? a.code : 0, sharp, flags};
            break;
        }
        case Opcode::EXP: {
            const auto& exp = inst.control.exp;
            // Packed FP16 color exports are explicitly selected by the caller.
            // Keep both packed pairs intact until the fragment-stage decoder.
            const bool legal_target = exp.target <= 8 || (exp.target == 9 && exp.en == 0) ||
                                      (exp.target >= 12 && exp.target <= 15) || exp.target >= 32;
            const bool packed = exp.target < 8 && (packed_fp16_targets & (1u << exp.target));
            const bool terminal_mask = allow_interpolation && exp.target <= 9 && exp.done &&
                                       index + 1 < source.size() &&
                                       source[index + 1].opcode == Opcode::S_ENDPGM;
            if ((exp.vm && !terminal_mask) || !legal_target || bool(exp.compr) != packed) {
                return bad();
            }
            const Word flags = (exp.done ? ExportDoneBit : 0u) |
                               (exp.vm ? ExportValidMaskBit : 0u);
            if (packed) {
                if ((exp.en & 2u && !(exp.en & 1u)) || (exp.en & 8u && !(exp.en & 4u)))
                    return bad();
                Word registers = 0;
                for (unsigned pair = 0; pair < 2; ++pair) {
                    if (exp.en & (1u << (pair * 2))) {
                        if (!Vector(inst.src[pair]))
                            return bad();
                        registers |= Word{inst.src[pair].code} << (pair * 16);
                    }
                }
                op = {Op::Export, static_cast<Word>(exp.target), static_cast<Word>(exp.en & 5u),
                      flags, registers};
                break;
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
                  flags, registers};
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
    // Prove the drain on every reachable predecessor, rather than relying
    // on the lexical instruction preceding a barrier. A join preserves the
    // certificate only when all incoming paths have drained LGKM. Unknown
    // effects kill the fact; loops converge by monotonically losing facts.
    // Indirect control flow and expanded fetch bodies retain the existing
    // conservative handling below.
    const bool analyze_drain = !indirect_pc && !fetch_call &&
                               result.code.size() == source.size();
    if (analyze_drain) {
        enum class Drain : unsigned char { Unreachable, Drained, Unknown };
        std::vector<Drain> incoming(source.size(), Drain::Unreachable);
        std::vector<std::size_t> worklist;
        const auto propagate = [&](std::size_t target, Drain fact) {
            if (target >= incoming.size())
                return;
            auto& old = incoming[target];
            const auto joined = old == Drain::Unreachable ? fact :
                                old == fact ? old : Drain::Unknown;
            if (joined != old) {
                old = joined;
                worklist.push_back(target);
            }
        };
        propagate(0, Drain::Unknown);
        while (!worklist.empty()) {
            const auto index = worklist.back();
            worklist.pop_back();
            const auto& decoded = source[index];
            const auto& inst = result.code[index];
            auto fact = incoming[index];
            if (decoded.opcode == Opcode::S_WAITCNT &&
                (decoded.control.sopp.simm & 0xf00u) == 0) {
                fact = Drain::Drained;
            } else if (decoded.opcode != Opcode::S_WAITCNT &&
                       decoded.opcode != Opcode::S_NOP &&
                       decoded.opcode != Opcode::V_NOP &&
                       inst.op != Op::SImm && inst.op != Op::ScalarAlu &&
                       inst.op != Op::ScalarPcImmediate && !HasBranchTarget(inst.op)) {
                // Includes both barrier forms, LDS/GDS and scalar memory.
                // Do not carry a certificate through an unclassified op.
                fact = Drain::Unknown;
            }
            if (HasBranchTarget(inst.op))
                propagate(static_cast<std::size_t>(inst.imm), fact);
            if (inst.op != Op::Branch && inst.op != Op::Halt)
                propagate(index + 1, fact);
        }
        for (std::size_t index = 0; index < result.code.size(); ++index) {
            auto& inst = result.code[index];
            const bool drained = incoming[index] == Drain::Drained;
            if (inst.op == Op::Barrier)
                inst.imm = drained ? BarrierDrainsGds : 0;
            else if (inst.op == Op::Gws && GwsCanDrain(DecodeGwsFunction(inst.imm))) {
                inst.imm &= ~Mask{GwsDrainsGds};
                if (drained)
                    inst.imm |= GwsDrainsGds;
            }
        }
    }
    if (fetch_call) {
        const auto& body = fetch->body;
        const auto call = *fetch_call;
        if (!body || body.code.empty() || body.code.back().op != Op::Halt || body.writes_buffer ||
            body.image_mask || body.uses_gds || body.uses_gws ||
            body.geometry_read_sgpr || body.geometry_write_sgpr ||
            body.tess_factor_sgpr || body.offchip_sgpr ||
            std::ranges::any_of(std::span{body.code}.first(body.code.size() - 1),
                                [](const auto& inst) {
                                    return HasBranchTarget(inst.op) || HasDynamicBranch(inst.op) || inst.op == Op::Halt ||
                                           inst.op == Op::CheckSgprPair;
                                }) ||
            fetch->caller_address > std::numeric_limits<Mask>::max() - pcs[call + 1])
            return {CompileStatus::UnsupportedOperand, pcs[call], {}};
        const Mask return_address = fetch->caller_address + pcs[call + 1];
        const auto added = body.code.size() + 1;
        for (auto& inst : result.code) {
            if (HasBranchTarget(inst.op) && inst.imm > call)
                inst.imm += added;
        }
        const std::array link{
            Instruction{Op::SImm, fetch->return_sgpr, 0, 0, static_cast<Word>(return_address)},
            Instruction{Op::SImm, fetch->return_sgpr + 1, 0, 0,
                        static_cast<Word>(return_address >> 32)}};
        result.code.insert(result.code.begin() + call + 1, link.begin(), link.end());
        result.code.insert(result.code.begin() + call + 1 + link.size(), body.code.begin(),
                           body.code.end() - 1);
        result.buffer_mask |= body.buffer_mask;
        if (!result.raw_buffer_sgpr)
            result.raw_buffer_sgpr = body.raw_buffer_sgpr;
        result.fetch_base_vertex_sgpr = fetch->base_vertex_sgpr;
    }
    const auto clear_drain_certificate = [](Instruction& target) {
        if (target.op == Op::Barrier)
            target.imm = 0;
        else if (target.op == Op::Gws)
            target.imm &= ~Mask{GwsDrainsGds};
    };
    if (!analyze_drain) {
        for (const auto& inst : result.code) {
            if (HasBranchTarget(inst.op))
                clear_drain_certificate(result.code[inst.imm]);
        }
    }
    if (indirect_pc) {
        // A computed branch may reach any decoded instruction, including
        // either barrier form that would otherwise inherit a waitcnt.
        for (auto& inst : result.code)
            clear_drain_certificate(inst);
        for (Word index = 0; index < pcs.size(); ++index)
            result.code.push_back({Op::GuestPcEntry,index,0,0,*guest_base + pcs[index]});
    }
    // Binding slots cannot be reinterpreted across image and buffer kinds.
    const Word factor_mask = result.tess_factor_sgpr ? 1u << (*result.tess_factor_sgpr / 4) : 0;
    const Word offchip_mask = result.offchip_sgpr ? 1u << (*result.offchip_sgpr / 4) : 0;
    if (offchip_mask &
        (factor_mask | result.buffer_mask | result.image_mask | (result.image_mask << 1)))
        return {CompileStatus::UnsupportedOperand, 0, {}};
    const Word ring_read = result.geometry_read_sgpr ? 1u << (*result.geometry_read_sgpr / 4) : 0;
    const Word ring_write =
        result.geometry_write_sgpr ? 1u << (*result.geometry_write_sgpr / 4) : 0;
    if ((ring_read & ring_write) ||
        ((ring_read | ring_write) &
         (factor_mask | result.buffer_mask | result.image_mask | (result.image_mask << 1))) ||
        (result.image_mask & (result.image_mask << 1)) ||
        (result.buffer_mask & (result.image_mask | (result.image_mask << 1))) ||
        (factor_mask & (result.buffer_mask | result.image_mask | (result.image_mask << 1))))
        return {CompileStatus::UnsupportedOperand, 0, {}};
    return result;
}

} // namespace Shader::Virtual
