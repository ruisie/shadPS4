// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <limits>
#include <utility>
#include "shader_recompiler/frontend/opcodes.h"
#include "shader_recompiler/frontend/translate/translate.h"
#include "shader_recompiler/ir/attribute.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/virtual_float16.h"

namespace Shader::Gcn {

static std::pair<u32, u32> SdwaField(SdwaSelector selection) {
    const u32 index = static_cast<u32>(selection);
    if (selection < SdwaSelector::Word0)
        return {8, index * 8};
    if (selection < SdwaSelector::Dword)
        return {16, (index - static_cast<u32>(SdwaSelector::Word0)) * 16};
    return {32, 0};
}

static bool NativeFp32ArithmeticSupported(const Profile& profile,
                                          const RuntimeInfo& runtime_info) {
    if (profile.fast_shader_math) {
        return true;
    }

    const auto denorm_mode = runtime_info.props.fp_denorm_mode32;
    const bool denorm_supported = [&] {
        switch (denorm_mode) {
        case AmdGpu::FpDenormMode::InOutFlush:
            return profile.support_fp32_denorm_flush;
        case AmdGpu::FpDenormMode::InOutAllow:
            return profile.support_fp32_denorm_preserve;
        case AmdGpu::FpDenormMode::InAllowOutFlush:
        case AmdGpu::FpDenormMode::InFlushOutAllow:
            return false;
        }
        return false;
    }();
    if (!denorm_supported) {
        return false;
    }

    const auto round_mode = runtime_info.props.fp_round_mode32;
    if (round_mode != AmdGpu::FpRoundMode::NearestEven &&
        (round_mode != AmdGpu::FpRoundMode::ToZero || !profile.support_fp32_round_to_zero)) {
        return false;
    }

    return profile.support_fp32_signed_zero_inf_nan_preserve;
}

static bool IsNativeFp32Arithmetic(Opcode opcode) {
    switch (opcode) {
    case Opcode::V_ADD_F32:
    case Opcode::V_SUB_F32:
    case Opcode::V_SUBREV_F32:
    case Opcode::V_MAC_LEGACY_F32:
    case Opcode::V_MUL_LEGACY_F32:
    case Opcode::V_MUL_F32:
    case Opcode::V_MIN_LEGACY_F32:
    case Opcode::V_MAX_LEGACY_F32:
    case Opcode::V_MIN_F32:
    case Opcode::V_MAX_F32:
    case Opcode::V_MAC_F32:
    case Opcode::V_MADMK_F32:
    case Opcode::V_MADAK_F32:
    case Opcode::V_LDEXP_F32:
    case Opcode::V_CVT_F32_I32:
    case Opcode::V_CVT_F32_U32:
    case Opcode::V_CVT_U32_F32:
    case Opcode::V_CVT_I32_F32:
    case Opcode::V_CVT_FLR_I32_F32:
    case Opcode::V_CVT_RPI_I32_F32:
    case Opcode::V_CVT_OFF_F32_I4:
    case Opcode::V_CVT_F32_UBYTE0:
    case Opcode::V_CVT_F32_UBYTE1:
    case Opcode::V_CVT_F32_UBYTE2:
    case Opcode::V_CVT_F32_UBYTE3:
    case Opcode::V_FRACT_F32:
    case Opcode::V_TRUNC_F32:
    case Opcode::V_CEIL_F32:
    case Opcode::V_RNDNE_F32:
    case Opcode::V_FLOOR_F32:
    case Opcode::V_EXP_F32:
    case Opcode::V_EXP_LEGACY_F32:
    case Opcode::V_LOG_CLAMP_F32:
    case Opcode::V_LOG_F32:
    case Opcode::V_LOG_LEGACY_F32:
    case Opcode::V_RCP_F32:
    case Opcode::V_RCP_LEGACY_F32:
    case Opcode::V_RCP_IFLAG_F32:
    case Opcode::V_RCP_CLAMP_F32:
    case Opcode::V_RSQ_CLAMP_F32:
    case Opcode::V_RSQ_LEGACY_F32:
    case Opcode::V_RSQ_F32:
    case Opcode::V_SQRT_F32:
    case Opcode::V_SIN_F32:
    case Opcode::V_COS_F32:
    case Opcode::V_FREXP_EXP_I32_F32:
    case Opcode::V_FREXP_MANT_F32:
    case Opcode::V_MAD_LEGACY_F32:
    case Opcode::V_MAD_F32:
    case Opcode::V_CUBEID_F32:
    case Opcode::V_CUBESC_F32:
    case Opcode::V_CUBETC_F32:
    case Opcode::V_CUBEMA_F32:
    case Opcode::V_FMA_F32:
    case Opcode::V_MULLIT_F32:
    case Opcode::V_MIN3_F32:
    case Opcode::V_MAX3_F32:
    case Opcode::V_MED3_F32:
        return true;
    default:
        return false;
    }
}

static bool IsUnverifiedNativeFpApproximation(Opcode opcode) {
    switch (opcode) {
    case Opcode::V_RCP_F32:
    case Opcode::V_RCP_LEGACY_F32:
    case Opcode::V_RCP_IFLAG_F32:
    case Opcode::V_RCP_CLAMP_F32:
    case Opcode::V_RSQ_F32:
    case Opcode::V_RSQ_LEGACY_F32:
    case Opcode::V_RSQ_CLAMP_F32:
    case Opcode::V_EXP_F32:
    case Opcode::V_EXP_LEGACY_F32:
    case Opcode::V_LOG_CLAMP_F32:
    case Opcode::V_LOG_F32:
    case Opcode::V_LOG_LEGACY_F32:
    case Opcode::V_SIN_F32:
    case Opcode::V_COS_F32:
    case Opcode::V_SQRT_F32:
    case Opcode::V_RCP_F16:
    case Opcode::V_SQRT_F16:
        return true;
    default:
        return false;
    }
}

static bool RequiresVirtualFpSemantics(Opcode opcode) {
    switch (opcode) {
    case Opcode::V_DIV_SCALE_F32:
    case Opcode::V_DIV_FMAS_F32:
    case Opcode::V_DIV_FIXUP_F32:
    case Opcode::V_DIV_SCALE_F64:
    case Opcode::V_DIV_FMAS_F64:
    case Opcode::V_DIV_FIXUP_F64:
        // The native sequence has no proof for DIV_SCALE's VCC result,
        // DIV_FMAS's VCC input, or DIV_FIXUP's guest exceptional-value and
        // exception-state behavior. Keep the complete sequence on one path.
        return true;
    case Opcode::V_TRIG_PREOP_F64:
        // Native FP64 arithmetic does not implement the guest pre-op's
        // selector/exponent reduction and rounding contract.
        return true;
    case Opcode::V_PK_FMA_F16:
        // The native path rounds an FP32 FMA and then packs to FP16. It does
        // not prove the guest's single final FP16 rounding at halfway cases.
        return true;
    case Opcode::V_SQRT_F64:
        // GCN specifies an approximate square root; host OpSqrt does not prove
        // the guest approximation or its edge cases.
        return true;
    default:
        return false;
    }
}

static bool IsUnverifiedNativeFpToInteger(Opcode opcode) {
    switch (opcode) {
    case Opcode::V_CVT_I32_F32:
    case Opcode::V_CVT_U32_F32:
    case Opcode::V_CVT_FLR_I32_F32:
    case Opcode::V_CVT_RPI_I32_F32:
    case Opcode::V_CVT_I32_F64:
    case Opcode::V_CVT_U32_F64:
        // SPIR-V conversion results are undefined for NaN and out-of-range
        // inputs. The virtual evaluator carries the GCN saturation/sign
        // rules explicitly, so native lowering cannot be admitted here.
        return true;
    default:
        return false;
    }
}

static bool IsUnverifiedNativeFpDecomposition(Opcode opcode) {
    switch (opcode) {
    case Opcode::V_FREXP_EXP_I32_F32:
    case Opcode::V_FREXP_MANT_F32:
    case Opcode::V_FREXP_EXP_I32_F64:
    case Opcode::V_FREXP_MANT_F64:
        // SPIR-V frexp does not establish the guest handling of subnormals,
        // signed zero, and non-finite mantissas. The virtual evaluator has
        // an explicit GCN candidate for both halves of the result.
        return true;
    default:
        return false;
    }
}

static bool IsUnverifiedNativeFpPacking(Opcode opcode) {
    switch (opcode) {
    case Opcode::V_CVT_PKACCUM_U8_F32:
        // The native lowering depends on the device rounding and denormal
        // profile. The virtual implementation applies the guest mode and
        // preserves the destination byte lanes explicitly.
        return true;
    default:
        return false;
    }
}

static bool NativeFp16ArithmeticSupported(const Profile& profile,
                                          const RuntimeInfo& runtime_info) {
    if (!profile.support_float16) {
        return false;
    }

    const auto fp32_denorm = runtime_info.props.fp_denorm_mode32;
    const auto fp16_denorm = runtime_info.props.fp_denorm_mode16_64;
    if (fp32_denorm != fp16_denorm && !profile.supports_denorm_behavior_independence) {
        return false;
    }
    const auto supports_denorm = [](AmdGpu::FpDenormMode mode, bool preserve, bool flush) {
        switch (mode) {
        case AmdGpu::FpDenormMode::InOutFlush:
            return flush;
        case AmdGpu::FpDenormMode::InOutAllow:
            return preserve;
        case AmdGpu::FpDenormMode::InAllowOutFlush:
        case AmdGpu::FpDenormMode::InFlushOutAllow:
            // Vulkan exposes preserve and flush as whole-width execution
            // modes, not the mixed input/output modes used by GCN.
            return false;
        }
        return false;
    };
    if (!supports_denorm(fp32_denorm, profile.support_fp32_denorm_preserve,
                         profile.support_fp32_denorm_flush) ||
        !supports_denorm(fp16_denorm, profile.support_fp16_denorm_preserve,
                         profile.support_fp16_denorm_flush)) {
        return false;
    }

    const auto fp32_round = runtime_info.props.fp_round_mode32;
    const auto fp16_round = runtime_info.props.fp_round_mode16_64;
    if (fp32_round != fp16_round && !profile.supports_rounding_mode_independence) {
        return false;
    }
    const auto supports_round = [](AmdGpu::FpRoundMode mode, bool round_to_zero) {
        return mode == AmdGpu::FpRoundMode::NearestEven ||
               (mode == AmdGpu::FpRoundMode::ToZero && round_to_zero);
    };
    if (!supports_round(fp32_round, profile.support_fp32_round_to_zero) ||
        !supports_round(fp16_round, profile.support_fp16_round_to_zero)) {
        return false;
    }

    return profile.fast_shader_math ||
           (profile.support_fp32_signed_zero_inf_nan_preserve &&
            profile.support_fp16_signed_zero_inf_nan_preserve);
}

static bool IsNativeFp16Arithmetic(Opcode opcode) {
    switch (opcode) {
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
    case Opcode::V_RCP_F16:
    case Opcode::V_SQRT_F16:
    case Opcode::V_PK_ADD_F16:
    case Opcode::V_PK_MUL_F16:
    case Opcode::V_PK_MIN_F16:
    case Opcode::V_PK_MAX_F16:
    case Opcode::V_PK_FMA_F16:
    case Opcode::V_MAD_MIX_F32:
    case Opcode::V_MAD_MIXLO_F16:
    case Opcode::V_MAD_MIXHI_F16:
        return true;
    default:
        return false;
    }
}

static bool NativeFp64ArithmeticSupported(const Profile& profile,
                                          const RuntimeInfo& runtime_info) {
    if (!profile.support_float64) {
        return false;
    }
    if (profile.fast_shader_math) {
        return true;
    }

    const auto fp32_denorm = runtime_info.props.fp_denorm_mode32;
    const auto fp64_denorm = runtime_info.props.fp_denorm_mode16_64;
    if (fp32_denorm != fp64_denorm && !profile.supports_denorm_behavior_independence) {
        return false;
    }
    const auto supports_denorm = [](AmdGpu::FpDenormMode mode, bool preserve, bool flush) {
        switch (mode) {
        case AmdGpu::FpDenormMode::InOutFlush:
            return flush;
        case AmdGpu::FpDenormMode::InOutAllow:
            return preserve;
        case AmdGpu::FpDenormMode::InAllowOutFlush:
        case AmdGpu::FpDenormMode::InFlushOutAllow:
            return false;
        }
        return false;
    };
    if (!supports_denorm(fp64_denorm, profile.support_fp64_denorm_preserve,
                         profile.support_fp64_denorm_flush)) {
        return false;
    }

    const auto fp32_round = runtime_info.props.fp_round_mode32;
    const auto fp64_round = runtime_info.props.fp_round_mode16_64;
    if (fp32_round != fp64_round && !profile.supports_rounding_mode_independence) {
        return false;
    }
    if (fp64_round != AmdGpu::FpRoundMode::NearestEven &&
        (fp64_round != AmdGpu::FpRoundMode::ToZero || !profile.support_fp64_round_to_zero)) {
        return false;
    }

    return profile.support_fp64_signed_zero_inf_nan_preserve;
}

static bool IsNativeFp64Arithmetic(Opcode opcode) {
    switch (opcode) {
    case Opcode::V_CVT_I32_F64:
    case Opcode::V_CVT_F64_I32:
    case Opcode::V_CVT_F64_U32:
    case Opcode::V_CVT_U32_F64:
    case Opcode::V_CVT_F32_F64:
    case Opcode::V_CVT_F64_F32:
    case Opcode::V_TRUNC_F64:
    case Opcode::V_FLOOR_F64:
    case Opcode::V_CEIL_F64:
    case Opcode::V_RNDNE_F64:
    case Opcode::V_FREXP_EXP_I32_F64:
    case Opcode::V_FREXP_MANT_F64:
    case Opcode::V_FRACT_F64:
    case Opcode::V_FMA_F64:
    case Opcode::V_LDEXP_F64:
    case Opcode::V_ADD_F64:
    case Opcode::V_MUL_F64:
    case Opcode::V_MIN_F64:
    case Opcode::V_MAX_F64:
        return true;
    default:
        return false;
    }
}

// These integer families are lane-local but do not share the generic
// floating-point modifier semantics. Only admit explicitly modeled fields.
static bool PlainIntegerOperand(const InstOperand& operand, bool allow_half = false,
                                bool allow_clamp = false) {
    return !operand.input_modifier.abs && !operand.input_modifier.neg &&
           !operand.input_modifier.neg_hi && !operand.input_modifier.sext &&
           !operand.dpp && !operand.sdwa && operand.sdwa_sel == SdwaSelector::Invalid &&
           operand.sdwa_dst == SdwaDstUnused::Invalid && !operand.op_sel.op_sel_hi &&
           (allow_half || !operand.op_sel.op_sel) &&
           (allow_clamp || !operand.output_modifier.clamp) &&
           operand.output_modifier.multiplier == 0.f;
}

static bool IntegerRegisterTuple(const InstOperand& operand, u32 words, bool vector_only = false) {
    if (operand.field == OperandField::VectorGPR) {
        return words <= 256u && operand.code <= 256u - words;
    }
    if (!vector_only && operand.field == OperandField::ScalarGPR) {
        return words <= ScalarGPRMax + 1u && operand.code <= ScalarGPRMax + 1u - words;
    }
    return false;
}

static bool PlainIntegerWord(const InstOperand& operand) {
    if (!PlainIntegerOperand(operand)) {
        return false;
    }
    if (IntegerRegisterTuple(operand, 1)) {
        return true;
    }
    switch (operand.field) {
    case OperandField::ConstZero:
    case OperandField::SignedConstIntPos:
    case OperandField::SignedConstIntNeg:
    case OperandField::LiteralConst:
        return true;
    default:
        return false;
    }
}

static bool ValidSdwaRegister(const InstOperand& source) {
    return (source.field == OperandField::VectorGPR || source.field == OperandField::ScalarGPR) &&
           source.sdwa_sel < SdwaSelector::Invalid && !source.input_modifier.neg_hi;
}

static bool ValidSdwaInteger(const InstOperand& source) {
    return ValidSdwaRegister(source) && !source.input_modifier.abs && !source.input_modifier.neg;
}

static bool ValidSdwaFloat(const InstOperand& source) {
    return ValidSdwaRegister(source) && source.sdwa_sel == SdwaSelector::Dword &&
           !source.input_modifier.sext;
}

static bool IsSdwaWord(SdwaSelector selector) {
    return selector == SdwaSelector::Word0 || selector == SdwaSelector::Word1;
}

static bool ValidSdwaCompareDest(const InstOperand& dst) {
    return dst.field == OperandField::VccLo ||
           (dst.field == OperandField::ScalarGPR && (dst.code & 1u) == 0 &&
            dst.code < ScalarGPRMax);
}

static bool IsDwordFloatAlu(Opcode opcode) {
    switch (opcode) {
    case Opcode::V_ADD_F32:
    case Opcode::V_SUB_F32:
    case Opcode::V_SUBREV_F32:
    case Opcode::V_MUL_F32:
    case Opcode::V_MIN_F32:
    case Opcode::V_MAX_F32:
    case Opcode::V_FRACT_F32:
    case Opcode::V_TRUNC_F32:
    case Opcode::V_CEIL_F32:
    case Opcode::V_RNDNE_F32:
    case Opcode::V_FLOOR_F32:
        return true;
    default:
        return false;
    }
}

IR::U32 Translator::ReadSdwaInteger(const InstOperand& source) {
    const IR::U32 bits = GetSrc(source);
    const auto [width, offset] = SdwaField(source.sdwa_sel);
    if (width == 32)
        return bits;
    return IR::U32{ir.BitFieldExtract(bits, ir.Imm32(offset), ir.Imm32(width),
                                     source.input_modifier.sext)};
}

bool Translator::TryEmitSdwaInteger(const GcnInst& inst) {
    const auto& dst = inst.dst[0];
    const auto& a = inst.src[0];
    const auto& b = inst.src[1];
    const bool unary = inst.encoding == InstEncoding::VOP1;
    if ((!unary && inst.encoding != InstEncoding::VOP2) ||
        dst.field != OperandField::VectorGPR || dst.sdwa_sel == SdwaSelector::Invalid ||
        dst.sdwa_dst == SdwaDstUnused::Invalid || dst.output_modifier.clamp ||
        dst.output_modifier.multiplier != 0.f || !ValidSdwaInteger(a) ||
        (!unary && !ValidSdwaInteger(b)))
        return false;

    const auto read = [&](const InstOperand& source) { return ReadSdwaInteger(source); };
    const auto shift_count = [&](const InstOperand& source) -> IR::U32 {
        return IR::U32{ir.BitwiseAnd(read(source), ir.Imm32(31u))};
    };
    IR::U32 result;
    switch (inst.opcode) {
    case Opcode::V_CNDMASK_B32: {
        const IR::U32 lhs = read(a);
        const IR::U32 rhs = read(b);
        result = IR::U32{ir.Select(ir.InverseBallot(ReadVccMask()), rhs, lhs)};
        break;
    }
    case Opcode::V_MOV_B32:
    case Opcode::V_MOV_FED_B32:
        result = read(a);
        break;
    case Opcode::V_NOT_B32:
        result = IR::U32{ir.BitwiseNot(read(a))};
        break;
    case Opcode::V_BFREV_B32:
        result = ir.BitReverse(read(a));
        break;
    case Opcode::V_FFBL_B32:
        result = ir.FindILsb(read(a));
        break;
    case Opcode::V_FFBH_U32:
    case Opcode::V_FFBH_I32: {
        const IR::U32 src = read(a);
        const bool signed_msb = inst.opcode == Opcode::V_FFBH_I32;
        const IR::U32 msb = signed_msb ? ir.FindSMsb(src) : ir.FindUMsb(src);
        const IR::U32 sentinel = ir.Imm32(~0u);
        const IR::U1 found = ir.INotEqual(msb, sentinel);
        result = IR::U32{ir.Select(found, ir.ISub(ir.Imm32(31u), msb), sentinel)};
        break;
    }
    case Opcode::V_BCNT_U32_B32:
        result = ir.IAdd(ir.BitCount(read(a)), read(b));
        break;
    case Opcode::V_MBCNT_LO_U32_B32:
    case Opcode::V_MBCNT_HI_U32_B32:
        result = ir.MaskedBitCount(read(a), read(b), inst.opcode == Opcode::V_MBCNT_HI_U32_B32);
        break;
    case Opcode::V_BFM_B32: {
        const IR::U32 width = shift_count(a);
        const IR::U32 offset = shift_count(b);
        const IR::U32 ones = ir.ISub(ir.ShiftLeftLogical(ir.Imm32(1u), width), ir.Imm32(1u));
        result = ir.ShiftLeftLogical(ones, offset);
        break;
    }
    case Opcode::V_MUL_I32_I24:
    case Opcode::V_MUL_U32_U24: {
        const bool is_signed = inst.opcode == Opcode::V_MUL_I32_I24;
        const IR::U32 lhs = ir.BitFieldExtract(read(a), ir.Imm32(0u), ir.Imm32(24u), is_signed);
        const IR::U32 rhs = ir.BitFieldExtract(read(b), ir.Imm32(0u), ir.Imm32(24u), is_signed);
        result = ir.IMul(lhs, rhs);
        break;
    }
    case Opcode::V_AND_B32:
        result = IR::U32{ir.BitwiseAnd(read(a), read(b))};
        break;
    case Opcode::V_OR_B32:
        result = IR::U32{ir.BitwiseOr(read(a), read(b))};
        break;
    case Opcode::V_XOR_B32:
        result = IR::U32{ir.BitwiseXor(read(a), read(b))};
        break;
    case Opcode::V_LSHL_B32:
        result = IR::U32{ir.ShiftLeftLogical(read(a), shift_count(b))};
        break;
    case Opcode::V_LSHLREV_B32:
        result = IR::U32{ir.ShiftLeftLogical(read(b), shift_count(a))};
        break;
    case Opcode::V_LSHR_B32:
        result = IR::U32{ir.ShiftRightLogical(read(a), shift_count(b))};
        break;
    case Opcode::V_LSHRREV_B32:
        result = IR::U32{ir.ShiftRightLogical(read(b), shift_count(a))};
        break;
    case Opcode::V_ASHR_I32:
        result = IR::U32{ir.ShiftRightArithmetic(read(a), shift_count(b))};
        break;
    case Opcode::V_ASHRREV_I32:
        result = IR::U32{ir.ShiftRightArithmetic(read(b), shift_count(a))};
        break;
    case Opcode::V_MIN_I32:
    case Opcode::V_MIN_U32:
        result = ir.IMin(read(a), read(b), inst.opcode == Opcode::V_MIN_I32);
        break;
    case Opcode::V_MAX_I32:
    case Opcode::V_MAX_U32:
        result = ir.IMax(read(a), read(b), inst.opcode == Opcode::V_MAX_I32);
        break;
    default:
        return false;
    }

    WriteSdwaDestination(dst, result);
    return true;
}

void Translator::WriteSdwaDestination(const InstOperand& dst, IR::U32 result) {
    const IR::VectorReg reg{dst.code};
    const auto [width, offset] = SdwaField(dst.sdwa_sel);
    if (dst.sdwa_dst == SdwaDstUnused::Preserve) {
        const IR::U32 old_value = ir.GetVectorReg<IR::U32>(reg);
        result = IR::U32{ir.BitFieldInsert(old_value, result, ir.Imm32(offset), ir.Imm32(width))};
    } else {
        result = IR::U32{ir.BitFieldExtract(result, ir.Imm32(0u), ir.Imm32(width),
                                           dst.sdwa_dst == SdwaDstUnused::Sext)};
        result = IR::U32{ir.ShiftLeftLogical(result, ir.Imm32(offset))};
    }
    ir.SetVectorReg(reg, result);
}

bool Translator::TryEmitSdwaIntegerCompare(const GcnInst& inst) {
    const auto cmp = DecodeIntegerCompare32(inst.opcode);
    if (!cmp || !ValidSdwaInteger(inst.src[0]) || !ValidSdwaInteger(inst.src[1]) ||
        !ValidSdwaCompareDest(inst.dst[1]))
        return false;

    constexpr std::array conditions{ConditionOp::F,  ConditionOp::LT, ConditionOp::EQ,
                                    ConditionOp::LE, ConditionOp::GT, ConditionOp::LG,
                                    ConditionOp::GE, ConditionOp::TRU};
    V_CMP_U32(conditions[cmp->predicate], cmp->is_signed, cmp->update_exec, inst);
    return true;
}

void Translator::EmitVectorAlu(const GcnInst& inst) {
    if (RequiresVirtualFpSemantics(inst.opcode)) {
        // LogMissingOpcode marks translation_failed and
        // requires_virtual_execution. PipelineCache then drops this partial
        // native IR before SPIR-V emission and returns the original GCN
        // program to the virtual compiler, which validates the exact variant.
        info.requires_virtual_execution = true;
        return LogMissingOpcode(inst);
    }
    if (IsUnverifiedNativeFpApproximation(inst.opcode)) {
        // Host reciprocal and square-root instructions do not establish the
        // guest approximation table or exceptional-value rules.  The virtual
        // evaluator is the only admitted path until those are captured.
        return LogMissingOpcode(inst);
    }
    if (IsUnverifiedNativeFpToInteger(inst.opcode)) {
        return LogMissingOpcode(inst);
    }
    if (IsUnverifiedNativeFpDecomposition(inst.opcode)) {
        return LogMissingOpcode(inst);
    }
    if (IsUnverifiedNativeFpPacking(inst.opcode)) {
        return LogMissingOpcode(inst);
    }
    if (IsNativeFp32Arithmetic(inst.opcode) &&
        !NativeFp32ArithmeticSupported(profile, runtime_info)) {
        return LogMissingOpcode(inst);
    }
    if (const auto cmp = DecodeFloatCompare(inst.opcode);
        cmp && !cmp->wide && !NativeFp32ArithmeticSupported(profile, runtime_info)) {
        return LogMissingOpcode(inst);
    }
    if ((IsNativeFp16Arithmetic(inst.opcode) || DecodeFloat16Compare(inst.opcode)) &&
        !NativeFp16ArithmeticSupported(profile, runtime_info)) {
        return LogMissingOpcode(inst);
    }
    if (IsNativeFp64Arithmetic(inst.opcode) &&
        !NativeFp64ArithmeticSupported(profile, runtime_info)) {
        return LogMissingOpcode(inst);
    }
    if (const auto cmp = DecodeFloatCompare(inst.opcode);
        cmp && cmp->wide && !NativeFp64ArithmeticSupported(profile, runtime_info)) {
        return LogMissingOpcode(inst);
    }
    const auto& src = inst.src[0];
    if (src.sdwa) {
        if (const auto cmp = DecodeFloat16Compare(inst.opcode))
            return EmitFloat16Compare(inst, *cmp);
        if (const auto cmp = DecodeFloatCompare(inst.opcode);
            cmp && !cmp->wide && inst.encoding == InstEncoding::VOPC && ValidSdwaFloat(src) &&
            ValidSdwaFloat(inst.src[1]) && ValidSdwaCompareDest(inst.dst[1]))
            return EmitFloatCompare(inst, *cmp);
        const auto& dst = inst.dst[0];
        const bool unary = inst.encoding == InstEncoding::VOP1;
        if (unary && ValidSdwaRegister(src) && !src.input_modifier.sext &&
            dst.field == OperandField::VectorGPR && dst.sdwa_dst != SdwaDstUnused::Invalid &&
            !dst.output_modifier.clamp && dst.output_modifier.multiplier == 0.f) {
            if (inst.opcode == Opcode::V_CVT_F16_F32 && src.sdwa_sel == SdwaSelector::Dword &&
                IsSdwaWord(dst.sdwa_sel))
                return V_CVT_F16_F32(inst);
            if (inst.opcode == Opcode::V_CVT_F32_F16 && IsSdwaWord(src.sdwa_sel) &&
                dst.sdwa_sel == SdwaSelector::Dword)
                return V_CVT_F32_F16(inst);
        }
        const bool signed_conversion = inst.opcode == Opcode::V_CVT_F32_I32;
        if (unary && (signed_conversion || inst.opcode == Opcode::V_CVT_F32_U32) &&
            ValidSdwaInteger(src) && src.sdwa_sel < SdwaSelector::Dword &&
            (signed_conversion || !src.input_modifier.sext) &&
            dst.field == OperandField::VectorGPR && dst.sdwa_sel == SdwaSelector::Dword &&
            dst.sdwa_dst != SdwaDstUnused::Invalid && !dst.output_modifier.clamp &&
            dst.output_modifier.multiplier == 0.f) {
            const auto value = ReadSdwaInteger(src);
            SetDst(dst, signed_conversion ? ir.ConvertSToF(32, 32, value)
                                          : ir.ConvertUToF(32, 32, value));
            return;
        }
        if (IsDwordFloatAlu(inst.opcode) && (unary || inst.encoding == InstEncoding::VOP2) &&
            dst.field == OperandField::VectorGPR && dst.sdwa_sel == SdwaSelector::Dword &&
            dst.sdwa_dst != SdwaDstUnused::Invalid && ValidSdwaFloat(src) &&
            (unary || ValidSdwaFloat(inst.src[1]))) {
            auto plain = inst;
            plain.src[0].sdwa = false;
            return EmitVectorAlu(plain);
        }
        if (inst.encoding == InstEncoding::VOPC ? TryEmitSdwaIntegerCompare(inst)
                                                : TryEmitSdwaInteger(inst))
            return;
        info.requires_virtual_execution = true;
        return LogMissingOpcode(inst);
    }
    if (src.dpp) {
        const auto& dpp = *src.dpp;
        const bool identity = dpp.raw_control == 0xe4u && dpp.row_mask == 15 && dpp.bank_mask == 15;
        const bool plain_move = inst.opcode == Opcode::V_MOV_B32 &&
                                inst.encoding == InstEncoding::VOP1 && !src.input_modifier.abs &&
                                !src.input_modifier.neg && !src.input_modifier.neg_hi;
        const bool float_alu = IsDwordFloatAlu(inst.opcode) &&
                               (inst.encoding == InstEncoding::VOP1 ||
                                inst.encoding == InstEncoding::VOP2);
        if (identity && !plain_move && !float_alu) {
            auto lane_local = inst;
            lane_local.src[0].dpp.reset();
            lane_local.src[0].sdwa_sel = SdwaSelector::Dword;
            lane_local.src[1].sdwa_sel = SdwaSelector::Dword;
            lane_local.dst[0].sdwa_sel = SdwaSelector::Dword;
            lane_local.dst[0].sdwa_dst = SdwaDstUnused::Pad;
            if (TryEmitSdwaInteger(lane_local))
                return;
        }
        if (!identity || (!plain_move && !float_alu)) {
            info.requires_virtual_execution = true;
            return LogMissingOpcode(inst);
        }
    }
    if (const auto cmp = DecodeIntegerCompare16(inst.opcode); cmp) {
        if (inst.src[0].sdwa || inst.src[0].dpp)
            return LogMissingOpcode(inst);
        const auto input = [&](const InstOperand& operand) {
            return ir.BitFieldExtract(GetSrc(operand), ir.Imm32(operand.op_sel.op_sel ? 16u : 0u),
                                      ir.Imm32(16u), cmp->is_signed);
        };
        const auto lhs = input(inst.src[0]), rhs = input(inst.src[1]);
        IR::U1 predicate;
        switch (cmp->predicate) {
        case 1: predicate = ir.ILessThan(lhs,rhs,cmp->is_signed); break;
        case 2: predicate = ir.IEqual(lhs,rhs); break;
        case 3: predicate = ir.ILessThanEqual(lhs,rhs,cmp->is_signed); break;
        case 4: predicate = ir.IGreaterThan(lhs,rhs,cmp->is_signed); break;
        case 5: predicate = ir.INotEqual(lhs,rhs); break;
        case 6: predicate = ir.IGreaterThanEqual(lhs,rhs,cmp->is_signed); break;
        default: return LogMissingOpcode(inst);
        }
        SetDst64(inst.dst[1], ir.Ballot(ir.LogicalAnd(ir.GetExec(),predicate)));
        return;
    }
    if (const auto predicate = DecodeFloat16Compare(inst.opcode); predicate) {
        return EmitFloat16Compare(inst, *predicate);
    }
    if (const auto comparison = DecodeFloatCompare(inst.opcode); comparison) {
        return EmitFloatCompare(inst, *comparison);
    }
    switch (inst.opcode) {
        // VOP2
    case Opcode::V_CNDMASK_B32:
        return V_CNDMASK_B32(inst);
    case Opcode::V_READLANE_B32:
        return V_READLANE_B32(inst);
    case Opcode::V_WRITELANE_B32:
        return V_WRITELANE_B32(inst);
    case Opcode::V_ADD_F32:
        return V_ADD_F32(inst);
    case Opcode::V_SUB_F32:
        return V_SUB_F32(inst);
    case Opcode::V_SUBREV_F32:
        return V_SUBREV_F32(inst);
    case Opcode::V_MAC_LEGACY_F32:
        return V_MAC_LEGACY_F32(inst);
    case Opcode::V_MUL_LEGACY_F32:
        return V_MUL_LEGACY_F32(inst);
    case Opcode::V_MUL_F32:
        return V_MUL_F32(inst);
    case Opcode::V_MUL_HI_I32_I24:
    case Opcode::V_MUL_HI_U32_U24: {
        const bool sign = inst.opcode == Opcode::V_MUL_HI_I32_I24;
        const IR::U32 x{ir.BitFieldExtract(GetSrc(inst.src[0]), ir.Imm32(0), ir.Imm32(24), sign)};
        const IR::U32 y{ir.BitFieldExtract(GetSrc(inst.src[1]), ir.Imm32(0), ir.Imm32(24), sign)};
        SetDst(inst.dst[0], ir.IMulHi(x,y,sign));
        return;
    }
    case Opcode::V_MUL_I32_I24:
        return V_MUL_I32_I24(inst, true);
    case Opcode::V_MUL_U32_U24:
        return V_MUL_I32_I24(inst, false);
    case Opcode::V_MIN_LEGACY_F32:
        return V_MIN_F32(inst, true);
    case Opcode::V_MAX_LEGACY_F32:
        return V_MAX_F32(inst, true);
    case Opcode::V_MIN_F32:
        return V_MIN_F32(inst, false);
    case Opcode::V_MAX_F32:
        return V_MAX_F32(inst);
    case Opcode::V_MIN_I32:
        return V_MIN_I32(inst);
    case Opcode::V_MAX_I32:
        return V_MAX_U32(true, inst);
    case Opcode::V_MIN_U32:
        return V_MIN_U32(inst);
    case Opcode::V_MAX_U32:
        return V_MAX_U32(false, inst);
    case Opcode::V_LSHR_B32:
        return V_LSHR_B32(inst);
    case Opcode::V_LSHRREV_B32:
        return V_LSHRREV_B32(inst);
    case Opcode::V_ASHR_I32:
        return V_ASHR_I32(inst);
    case Opcode::V_ASHRREV_I32:
        return V_ASHRREV_I32(inst);
    case Opcode::V_LSHL_B32:
        return V_LSHL_B32(inst);
    case Opcode::V_LSHLREV_B32:
        return V_LSHLREV_B32(inst);
    case Opcode::V_AND_B32:
        return V_AND_B32(inst);
    case Opcode::V_OR_B32:
        return V_OR_B32(false, inst);
    case Opcode::V_XOR_B32:
        return V_OR_B32(true, inst);
    case Opcode::V_BFM_B32:
        return V_BFM_B32(inst);
    case Opcode::V_MAC_F32:
        return V_MAC_F32(inst);
    case Opcode::V_MADMK_F32:
        return V_MADMK_F32(inst);
    case Opcode::V_MADAK_F32:
        return V_FMA_F32(inst);
    case Opcode::V_BCNT_U32_B32:
        return V_BCNT_U32_B32(inst);
    case Opcode::V_MBCNT_LO_U32_B32:
        return V_MBCNT_U32_B32(false, inst);
    case Opcode::V_MBCNT_HI_U32_B32:
        return V_MBCNT_U32_B32(true, inst);
    case Opcode::V_ADD_I32:
        return V_ADD_I32(inst);
    case Opcode::V_SUB_I32:
    case Opcode::V_SUB_CO_U32:
        return V_SUB_I32(inst);
    case Opcode::V_SUBREV_I32:
        return V_SUBREV_I32(inst);
    case Opcode::V_ADDC_U32:
        return V_ADDC_U32(inst);
    case Opcode::V_SUBB_U32:
        return V_SUBB_U32(inst);
    case Opcode::V_SUBBREV_U32:
        return V_SUBBREV_U32(inst);
    case Opcode::V_LDEXP_F32:
        return V_LDEXP_F32(inst);
    case Opcode::V_LDEXP_F16: {
        const auto src0 = GetSrc16<IR::F32>(inst.src[0]);
        const IR::U32 src1{GetSrc(inst.src[1])};
        SetDst16(inst.dst[0], ir.FPLdexp(src0, src1));
        return;
    }
    case Opcode::V_CVT_PKACCUM_U8_F32: {
        using RoundMode = AmdGpu::FpRoundMode;
        const auto denorm_mode = runtime_info.props.fp_denorm_mode32;
        const auto round_mode = runtime_info.props.fp_round_mode32;
        if ((denorm_mode == AmdGpu::FpDenormMode::InOutFlush &&
             !profile.support_fp32_denorm_flush) ||
            (denorm_mode == AmdGpu::FpDenormMode::InOutAllow &&
             !profile.support_fp32_denorm_preserve) ||
            (denorm_mode != AmdGpu::FpDenormMode::InOutFlush &&
             denorm_mode != AmdGpu::FpDenormMode::InOutAllow) ||
            inst.encoding != InstEncoding::VOP2 && inst.encoding != InstEncoding::VOP3) {
            info.requires_virtual_execution = true;
            return LogMissingOpcode(inst);
        }

        const IR::F32 input{GetSrc<IR::F32>(inst.src[0])};
        const IR::U32 selector{GetSrc(inst.src[1])};
        const IR::U32 old_value{GetSrc(inst.dst[0])};
        const IR::U1 valid = ir.LogicalAnd(ir.LogicalNot(ir.FPIsNan(input)),
                                           ir.FPGreaterThanEqual(input, ir.Imm32(0.0f)));
        // The value is sanitized before rounding and clamped afterwards, so
        // directed rounding is represented by explicit ceil/floor operations
        // rather than the host's ambient floating-point mode.
        const IR::F32 safe_input{ir.Select(valid, input, ir.Imm32(0.0f))};
        const IR::F32 rounded = [&] {
            switch (round_mode) {
            case RoundMode::NearestEven:
                return IR::F32{ir.FPRoundEven(safe_input)};
            case RoundMode::PlusInf:
                return IR::F32{ir.FPCeil(safe_input)};
            case RoundMode::MinInf:
                return IR::F32{ir.FPFloor(safe_input)};
            case RoundMode::ToZero:
                return IR::F32{ir.FPTrunc(safe_input)};
            }
            UNREACHABLE();
        }();
        const IR::F32 clamped{ir.FPClamp(rounded, ir.Imm32(0.0f), ir.Imm32(255.0f))};
        const IR::U32 converted{ir.ConvertFToU(32, clamped)};
        const IR::U32 value{ir.Select(valid, converted, ir.Imm32(0u))};
        const IR::U32 shift{ir.ShiftLeftLogical(ir.BitwiseAnd(selector, ir.Imm32(3u)),
                                                ir.Imm32(3u))};
        SetDst(inst.dst[0], ir.BitFieldInsert(old_value, value, shift, ir.Imm32(8u)));
        return;
    }
    case Opcode::V_CVT_PKNORM_U16_F32:
        return V_CVT_PKNORM_U16_F32(inst);
    case Opcode::V_CVT_PKNORM_I16_F32:
        return V_CVT_PKNORM_I16_F32(inst);
    case Opcode::V_CVT_PKRTZ_F16_F32:
        return V_CVT_PKRTZ_F16_F32(inst);
    case Opcode::V_ADD_F16:
        return V_ADD_F16(inst);
    case Opcode::V_SUB_F16:
    case Opcode::V_SUBREV_F16:
        return V_SUB_F16(inst);
    case Opcode::V_MUL_F16:
        return V_MUL_F16(inst);
    case Opcode::V_MAX_F16:
        return V_MAX_F16(inst);
    case Opcode::V_MIN_F16:
        return V_MIN_F16(inst);
    case Opcode::V_RCP_F16: {
        const auto src = GetSrc16<IR::F32>(inst.src[0]);
        SetDst16(inst.dst[0], ir.FPRecip(src));
        return;
    }
    case Opcode::V_SQRT_F16: {
        const auto src = GetSrc16<IR::F32>(inst.src[0]);
        SetDst16(inst.dst[0], ir.FPSqrt(src));
        return;
    }

        // VOP1
    case Opcode::V_MOV_B32:
        return V_MOV(inst);
    case Opcode::V_MOV_FED_B32: {
        const auto& source = inst.src[0];
        const auto& target = inst.dst[0];
        if ((inst.encoding != InstEncoding::VOP1 && inst.encoding != InstEncoding::VOP3) ||
            source.input_modifier.abs || source.input_modifier.neg ||
            source.input_modifier.neg_hi || target.output_modifier.clamp ||
            target.output_modifier.multiplier != 0.f)
            return LogMissingOpcode(inst);
        return V_MOV(inst);
    }
    case Opcode::V_CLREXCP:
        // Exception status is not exposed by the native SSA ABI. Do not turn
        // a state-changing instruction into a silent no-op.
        return LogMissingOpcode(inst);
    case Opcode::V_READFIRSTLANE_B32:
        return V_READFIRSTLANE_B32(inst);
    case Opcode::V_CVT_I32_F64:
    case Opcode::V_CVT_F64_I32:
    case Opcode::V_CVT_F64_U32: {
        if (!profile.support_float64)
            return LogMissingOpcode(inst);
        switch (inst.opcode) {
        case Opcode::V_CVT_I32_F64:
            return V_CVT_I32_F64(inst);
        case Opcode::V_CVT_F64_I32:
            return V_CVT_F64_I32(inst);
        case Opcode::V_CVT_F64_U32:
            return V_CVT_F64_U32(inst);
        default:
            UNREACHABLE();
        }
    }
    case Opcode::V_CVT_U32_F64: {
        if (!profile.support_float64)
            return LogMissingOpcode(inst);
        const IR::F64 src{GetSrc64<IR::F64>(inst.src[0])};
        SetDst(inst.dst[0], ir.ConvertFToU(32, src));
        return;
    }
    case Opcode::V_CVT_F32_I32:
        return V_CVT_F32_I32(inst);
    case Opcode::V_CVT_F32_U32:
        return V_CVT_F32_U32(inst);
    case Opcode::V_CVT_U32_F32:
        return V_CVT_U32_F32(inst);
    case Opcode::V_CVT_I32_F32:
        return V_CVT_I32_F32(inst);
    case Opcode::V_CVT_F16_F32:
        return V_CVT_F16_F32(inst);
    case Opcode::V_CVT_F32_F16:
        return V_CVT_F32_F16(inst);
    case Opcode::V_CVT_FLR_I32_F32:
        return V_CVT_FLR_I32_F32(inst);
    case Opcode::V_CVT_F32_F64:
    case Opcode::V_CVT_F64_F32:
        if (!profile.support_float64)
            return LogMissingOpcode(inst);
        return inst.opcode == Opcode::V_CVT_F32_F64 ? V_CVT_F32_F64(inst)
                                                    : V_CVT_F64_F32(inst);
    case Opcode::V_CVT_RPI_I32_F32:
        return V_CVT_RPI_I32_F32(inst);
    case Opcode::V_CVT_OFF_F32_I4:
        return V_CVT_OFF_F32_I4(inst);
    case Opcode::V_CVT_F32_UBYTE0:
        return V_CVT_F32_UBYTE(0, inst);
    case Opcode::V_CVT_F32_UBYTE1:
        return V_CVT_F32_UBYTE(1, inst);
    case Opcode::V_CVT_F32_UBYTE2:
        return V_CVT_F32_UBYTE(2, inst);
    case Opcode::V_CVT_F32_UBYTE3:
        return V_CVT_F32_UBYTE(3, inst);
    case Opcode::V_TRUNC_F64:
    case Opcode::V_FLOOR_F64:
        if (!profile.support_float64)
            return LogMissingOpcode(inst);
        return inst.opcode == Opcode::V_TRUNC_F64 ? V_TRUNC_F64(inst)
                                                  : V_FLOOR_F64(inst);
    case Opcode::V_CEIL_F64:
    case Opcode::V_RNDNE_F64: {
        if (!profile.support_float64) {
            info.requires_virtual_execution = true;
            return LogMissingOpcode(inst);
        }
        const IR::F64 src{GetSrc64<IR::F64>(inst.src[0])};
        if (inst.opcode == Opcode::V_CEIL_F64) {
            SetDst64(inst.dst[0], ir.FPCeil(src));
        } else {
            SetDst64(inst.dst[0], ir.FPRoundEven(src));
        }
        return;
    }
    case Opcode::V_FRACT_F32:
        return V_FRACT_F32(inst);
    case Opcode::V_TRUNC_F32:
        return V_TRUNC_F32(inst);
    case Opcode::V_CEIL_F32:
        return V_CEIL_F32(inst);
    case Opcode::V_RNDNE_F32:
        return V_RNDNE_F32(inst);
    case Opcode::V_FLOOR_F32:
        return V_FLOOR_F32(inst);
    case Opcode::V_EXP_F32:
    case Opcode::V_EXP_LEGACY_F32:
        return V_EXP_F32(inst);
    case Opcode::V_LOG_CLAMP_F32:
        return V_LOG_CLAMP_F32(inst);
    case Opcode::V_LOG_F32:
    case Opcode::V_LOG_LEGACY_F32:
        return V_LOG_F32(inst);
    case Opcode::V_RCP_F32:
        return V_RCP_F32(inst);
    case Opcode::V_RCP_LEGACY_F32:
        return V_RCP_LEGACY_F32(inst);
    case Opcode::V_RCP_F64:
    case Opcode::V_RCP_CLAMP_F64:
    case Opcode::V_RSQ_F64:
    case Opcode::V_RSQ_CLAMP_F64:
        return V_RCP_F64(inst);
    case Opcode::V_RCP_IFLAG_F32:
        return V_RCP_F32(inst);
    case Opcode::V_RCP_CLAMP_F32:
        return V_RCP_CLAMP_F32(inst);
    case Opcode::V_RSQ_CLAMP_F32:
        return V_RSQ_CLAMP_F32(inst);
    case Opcode::V_RSQ_LEGACY_F32:
        return V_RSQ_LEGACY_F32(inst);
    case Opcode::V_RSQ_F32:
        return V_RSQ_F32(inst);
    case Opcode::V_SQRT_F32:
        return V_SQRT_F32(inst);
    case Opcode::V_SIN_F32:
        return V_SIN_F32(inst);
    case Opcode::V_COS_F32:
        return V_COS_F32(inst);
    case Opcode::V_NOT_B32:
        return V_NOT_B32(inst);
    case Opcode::V_BFREV_B32:
        return V_BFREV_B32(inst);
    case Opcode::V_FFBH_U32:
        return V_FFBH_U32(inst);
    case Opcode::V_FFBL_B32:
        return V_FFBL_B32(inst);
    case Opcode::V_FFBH_I32:
        return V_FFBH_I32(inst);
    case Opcode::V_FREXP_EXP_I32_F64:
    case Opcode::V_FREXP_MANT_F64:
    case Opcode::V_FRACT_F64:
        if (!profile.support_float64)
            return LogMissingOpcode(inst);
        switch (inst.opcode) {
        case Opcode::V_FREXP_EXP_I32_F64:
            return V_FREXP_EXP_I32_F64(inst);
        case Opcode::V_FREXP_MANT_F64:
            return V_FREXP_MANT_F64(inst);
        case Opcode::V_FRACT_F64:
            return V_FRACT_F64(inst);
        default:
            UNREACHABLE();
        }
    case Opcode::V_FREXP_EXP_I32_F32:
        return V_FREXP_EXP_I32_F32(inst);
    case Opcode::V_FREXP_MANT_F32:
        return V_FREXP_MANT_F32(inst);
    case Opcode::V_MOVRELD_B32:
        return V_MOVRELD_B32(inst);
    case Opcode::V_MOVRELS_B32:
        return V_MOVRELS_B32(inst);
    case Opcode::V_MOVRELSD_B32:
        return V_MOVRELSD_B32(inst);

        // VOPC
        //     V_CMP_{OP8}_I32
    case Opcode::V_CMP_F_I32:
        return V_CMP_U32(ConditionOp::F, true, false, inst);
    case Opcode::V_CMP_TRU_I32:
        return V_CMP_U32(ConditionOp::TRU, true, false, inst);
    case Opcode::V_CMP_LT_I32:
        return V_CMP_U32(ConditionOp::LT, true, false, inst);
    case Opcode::V_CMP_EQ_I32:
        return V_CMP_U32(ConditionOp::EQ, true, false, inst);
    case Opcode::V_CMP_LE_I32:
        return V_CMP_U32(ConditionOp::LE, true, false, inst);
    case Opcode::V_CMP_GT_I32:
        return V_CMP_U32(ConditionOp::GT, true, false, inst);
    case Opcode::V_CMP_NE_I32:
        return V_CMP_U32(ConditionOp::LG, true, false, inst);
    case Opcode::V_CMP_GE_I32:
        return V_CMP_U32(ConditionOp::GE, true, false, inst);
    case Opcode::V_CMPX_LE_I32:
        return V_CMP_U32(ConditionOp::LE, true, true, inst);

        //     V_CMPX_{OP8}_I32
    case Opcode::V_CMPX_F_I32:
        return V_CMP_U32(ConditionOp::F, true, true, inst);
    case Opcode::V_CMPX_TRU_I32:
        return V_CMP_U32(ConditionOp::TRU, true, true, inst);
    case Opcode::V_CMPX_LT_I32:
        return V_CMP_U32(ConditionOp::LT, true, true, inst);
    case Opcode::V_CMPX_EQ_I32:
        return V_CMP_U32(ConditionOp::EQ, true, true, inst);
    case Opcode::V_CMPX_GT_I32:
        return V_CMP_U32(ConditionOp::GT, true, true, inst);
    case Opcode::V_CMPX_LG_I32:
        return V_CMP_U32(ConditionOp::LG, true, true, inst);
    case Opcode::V_CMPX_GE_I32:
        return V_CMP_U32(ConditionOp::GE, true, true, inst);

        //     V_CMP_{OP8}_U32
    case Opcode::V_CMP_F_U32:
        return V_CMP_U32(ConditionOp::F, false, false, inst);
    case Opcode::V_CMP_LT_U32:
        return V_CMP_U32(ConditionOp::LT, false, false, inst);
    case Opcode::V_CMP_EQ_U32:
        return V_CMP_U32(ConditionOp::EQ, false, false, inst);
    case Opcode::V_CMP_LE_U32:
        return V_CMP_U32(ConditionOp::LE, false, false, inst);
    case Opcode::V_CMP_GT_U32:
        return V_CMP_U32(ConditionOp::GT, false, false, inst);
    case Opcode::V_CMP_NE_U32:
        return V_CMP_U32(ConditionOp::LG, false, false, inst);
    case Opcode::V_CMP_GE_U32:
        return V_CMP_U32(ConditionOp::GE, false, false, inst);
    case Opcode::V_CMP_TRU_U32:
        return V_CMP_U32(ConditionOp::TRU, false, false, inst);

        //     V_CMPX_{OP8}_U32
    case Opcode::V_CMPX_F_U32:
        return V_CMP_U32(ConditionOp::F, false, true, inst);
    case Opcode::V_CMPX_LT_U32:
        return V_CMP_U32(ConditionOp::LT, false, true, inst);
    case Opcode::V_CMPX_EQ_U32:
        return V_CMP_U32(ConditionOp::EQ, false, true, inst);
    case Opcode::V_CMPX_LE_U32:
        return V_CMP_U32(ConditionOp::LE, false, true, inst);
    case Opcode::V_CMPX_GT_U32:
        return V_CMP_U32(ConditionOp::GT, false, true, inst);
    case Opcode::V_CMPX_NE_U32:
        return V_CMP_U32(ConditionOp::LG, false, true, inst);
    case Opcode::V_CMPX_GE_U32:
        return V_CMP_U32(ConditionOp::GE, false, true, inst);
    case Opcode::V_CMPX_TRU_U32:
        return V_CMP_U32(ConditionOp::TRU, false, true, inst);

        //     V_CMP_{OP8}_I64
    case Opcode::V_CMP_F_I64:
        return V_CMP_U64(ConditionOp::F, true, false, inst);
    case Opcode::V_CMP_LT_I64:
        return V_CMP_U64(ConditionOp::LT, true, false, inst);
    case Opcode::V_CMP_EQ_I64:
        return V_CMP_U64(ConditionOp::EQ, true, false, inst);
    case Opcode::V_CMP_LE_I64:
        return V_CMP_U64(ConditionOp::LE, true, false, inst);
    case Opcode::V_CMP_GT_I64:
        return V_CMP_U64(ConditionOp::GT, true, false, inst);
    case Opcode::V_CMP_NE_I64:
        return V_CMP_U64(ConditionOp::LG, true, false, inst);
    case Opcode::V_CMP_GE_I64:
        return V_CMP_U64(ConditionOp::GE, true, false, inst);
    case Opcode::V_CMP_TRU_I64:
        return V_CMP_U64(ConditionOp::TRU, true, false, inst);

        //     V_CMPX_{OP8}_I64
    case Opcode::V_CMPX_F_I64:
        return V_CMP_U64(ConditionOp::F, true, true, inst);
    case Opcode::V_CMPX_LT_I64:
        return V_CMP_U64(ConditionOp::LT, true, true, inst);
    case Opcode::V_CMPX_EQ_I64:
        return V_CMP_U64(ConditionOp::EQ, true, true, inst);
    case Opcode::V_CMPX_LE_I64:
        return V_CMP_U64(ConditionOp::LE, true, true, inst);
    case Opcode::V_CMPX_GT_I64:
        return V_CMP_U64(ConditionOp::GT, true, true, inst);
    case Opcode::V_CMPX_NE_I64:
        return V_CMP_U64(ConditionOp::LG, true, true, inst);
    case Opcode::V_CMPX_GE_I64:
        return V_CMP_U64(ConditionOp::GE, true, true, inst);
    case Opcode::V_CMPX_TRU_I64:
        return V_CMP_U64(ConditionOp::TRU, true, true, inst);

        //     V_CMP_{OP8}_U64
    case Opcode::V_CMP_F_U64:
        return V_CMP_U64(ConditionOp::F, false, false, inst);
    case Opcode::V_CMP_LE_U64:
        return V_CMP_U64(ConditionOp::LE, false, false, inst);
    case Opcode::V_CMP_GE_U64:
        return V_CMP_U64(ConditionOp::GE, false, false, inst);
    case Opcode::V_CMP_TRU_U64:
        return V_CMP_U64(ConditionOp::TRU, false, false, inst);
    case Opcode::V_CMP_EQ_U64:
        return V_CMP_U64(ConditionOp::EQ, false, false, inst);
    case Opcode::V_CMP_NE_U64:
        return V_CMP_U64(ConditionOp::LG, false, false, inst);
    case Opcode::V_CMP_GT_U64:
        return V_CMP_U64(ConditionOp::GT, false, false, inst);
    case Opcode::V_CMP_LT_U64:
        return V_CMP_U64(ConditionOp::LT, false, false, inst);

        //     V_CMPX_{OP8}_U64
    case Opcode::V_CMPX_F_U64:
        return V_CMP_U64(ConditionOp::F, false, true, inst);
    case Opcode::V_CMPX_LT_U64:
        return V_CMP_U64(ConditionOp::LT, false, true, inst);
    case Opcode::V_CMPX_EQ_U64:
        return V_CMP_U64(ConditionOp::EQ, false, true, inst);
    case Opcode::V_CMPX_LE_U64:
        return V_CMP_U64(ConditionOp::LE, false, true, inst);
    case Opcode::V_CMPX_GT_U64:
        return V_CMP_U64(ConditionOp::GT, false, true, inst);
    case Opcode::V_CMPX_LG_U64:
        return V_CMP_U64(ConditionOp::LG, false, true, inst);
    case Opcode::V_CMPX_GE_U64:
        return V_CMP_U64(ConditionOp::GE, false, true, inst);
    case Opcode::V_CMPX_TRU_U64:
        return V_CMP_U64(ConditionOp::TRU, false, true, inst);

    case Opcode::V_CMP_CLASS_F32:
        return EmitFloatClass(inst, false, false);
    case Opcode::V_CMPX_CLASS_F32:
        return EmitFloatClass(inst, false, true);
    case Opcode::V_CMP_CLASS_F64:
        return EmitFloatClass(inst, true, false);
    case Opcode::V_CMPX_CLASS_F64:
        return EmitFloatClass(inst, true, true);

        // VOP3a
    case Opcode::V_MAD_LEGACY_F32:
        return V_MAD_LEGACY_F32(inst);
    case Opcode::V_MAD_F32:
        return V_MAD_F32(inst);
    case Opcode::V_MAD_I32_I24:
        return V_MAD_I32_I24(inst);
    case Opcode::V_MAD_U32_U24:
        return V_MAD_U32_U24(inst);
    case Opcode::V_CUBEID_F32:
        return V_CUBEID_F32(inst);
    case Opcode::V_CUBESC_F32:
        return V_CUBESC_F32(inst);
    case Opcode::V_CUBETC_F32:
        return V_CUBETC_F32(inst);
    case Opcode::V_CUBEMA_F32:
        return V_CUBEMA_F32(inst);
    case Opcode::V_BFE_U32:
        return V_BFE_U32(false, inst);
    case Opcode::V_BFE_I32:
        return V_BFE_U32(true, inst);
    case Opcode::V_BFI_B32:
        return V_BFI_B32(inst);
    case Opcode::V_FMA_F32:
        return V_FMA_F32(inst);
    case Opcode::V_MULLIT_F32: {
        const IR::F32 lhs{GetSrc<IR::F32>(inst.src[0])};
        const IR::F32 rhs{GetSrc<IR::F32>(inst.src[1])};
        const IR::F32 literal{GetSrc<IR::F32>(inst.src[2])};
        // V_MULLIT uses the literal operand as an admissibility sentinel;
        // when it is not positive GCN returns the canonical invalid value.
        const auto valid = ir.LogicalAnd(ir.FPGreaterThan(literal, ir.Imm32(0.0f)),
                                         ir.LogicalNot(ir.FPIsNan(literal)));
        const IR::F32 product{LegacyMul(lhs, rhs)};
        const IR::F32 invalid{ir.BitCast<IR::F32>(ir.Imm32(0xff7fffffu))};
        SetDst(inst.dst[0], IR::F32{ir.Select(valid, product, invalid)});
        return;
    }
    case Opcode::V_FMA_F64:
        if (!profile.support_float64)
            return LogMissingOpcode(inst);
        return V_FMA_F64(inst);
    case Opcode::V_LDEXP_F64: {
        if (!profile.support_float64) {
            info.requires_virtual_execution = true;
            return LogMissingOpcode(inst);
        }
        const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
        const IR::U32 src1{GetSrc(inst.src[1])};
        SetDst64(inst.dst[0], ir.FPLdexp(src0, src1));
        return;
    }
    case Opcode::V_MIN3_F32:
        return V_MIN3_F32(inst);
    case Opcode::V_MIN3_I32:
        return V_MIN3_U32(true, inst);
    case Opcode::V_MIN3_U32:
        return V_MIN3_U32(false, inst);
    case Opcode::V_MAX3_F32:
        return V_MAX3_F32(inst);
    case Opcode::V_MAX3_I32:
        return V_MAX3_U32(true, inst);
    case Opcode::V_MAX3_U32:
        return V_MAX3_U32(false, inst);
    case Opcode::V_MED3_F32:
        return V_MED3_F32(inst);
    case Opcode::V_MED3_I32:
        return V_MED3_U32(true, inst);
    case Opcode::V_MED3_U32:
        return V_MED3_U32(false, inst);
    case Opcode::V_SAD_U8:
    case Opcode::V_SAD_U16:
    case Opcode::V_SAD_HI_U8:
    case Opcode::V_MSAD_U8:
    case Opcode::V_LERP_U8: {
        const auto& dst = inst.dst[0];
        if (!PlainIntegerOperand(dst) || !IntegerRegisterTuple(dst, 1, true) ||
            !PlainIntegerWord(inst.src[0]) || !PlainIntegerWord(inst.src[1]) ||
            !PlainIntegerWord(inst.src[2])) {
            info.requires_virtual_execution = true;
            return LogMissingOpcode(inst);
        }
        const IR::U32 x{GetSrc(inst.src[0])}, y{GetSrc(inst.src[1])};
        const IR::U32 accum{GetSrc(inst.src[2])};
        const unsigned width = inst.opcode == Opcode::V_SAD_U16 ? 16 : 8;
        IR::U32 result = ir.Imm32(0);
        for (u32 shift = 0; shift < 32; shift += width) {
            const IR::U32 a{ir.BitFieldExtract(x, ir.Imm32(shift), ir.Imm32(width))};
            const IR::U32 b{ir.BitFieldExtract(y, ir.Imm32(shift), ir.Imm32(width))};
            if (inst.opcode == Opcode::V_LERP_U8) {
                const auto rounding = ir.BitFieldExtract(accum, ir.Imm32(shift), ir.Imm32(1));
                const auto average = ir.ShiftRightLogical(ir.IAdd(ir.IAdd(a, b), rounding),
                                                          ir.Imm32(1));
                result = ir.BitwiseOr(result, ir.ShiftLeftLogical(average, ir.Imm32(shift)));
            } else {
                IR::U32 diff{ir.ISub(ir.IMax(a, b, false), ir.IMin(a, b, false))};
                if (inst.opcode == Opcode::V_MSAD_U8) {
                    diff = IR::U32{ir.Select(ir.IEqual(b, ir.Imm32(0)), ir.Imm32(0), diff)};
                }
                result = ir.IAdd(result, diff);
            }
        }
        if (inst.opcode != Opcode::V_LERP_U8) {
            if (inst.opcode == Opcode::V_SAD_HI_U8) {
                result = ir.ShiftLeftLogical(result, ir.Imm32(16));
            }
            result = ir.IAdd(accum, result);
        }
        SetDst(dst, result);
        return;
    }
    case Opcode::V_QSAD_PK_U16_U8:
    case Opcode::V_MQSAD_PK_U16_U8:
    case Opcode::V_MQSAD_U32_U8: {
        const auto& dst = inst.dst[0];
        const auto& reference = inst.src[0];
        const auto& query = inst.src[1];
        const auto& accumulator = inst.src[2];
        const bool wide = inst.opcode == Opcode::V_MQSAD_U32_U8;
        const bool masked = inst.opcode != Opcode::V_QSAD_PK_U16_U8;
        const u32 words = wide ? 4 : 2;
        if (inst.encoding != InstEncoding::VOP3 || !PlainIntegerOperand(dst) ||
            !IntegerRegisterTuple(dst, words, true) || !PlainIntegerOperand(reference) ||
            !IntegerRegisterTuple(reference, 2) || !PlainIntegerWord(query) ||
            !PlainIntegerOperand(accumulator) || !IntegerRegisterTuple(accumulator, words)) {
            info.requires_virtual_execution = true;
            return LogMissingOpcode(inst);
        }
        // Snapshot all input registers before publishing any of the output
        // tuple. The destination may overlap either multiword source.
        auto word = reference;
        const IR::U32 ref_lo{GetSrc(word)};
        ++word.code;
        const IR::U32 ref_hi{GetSrc(word)};
        const IR::U32 q{GetSrc(query)};
        std::array<IR::U32, 4> acc;
        std::array<IR::U32, 4> out;
        for (u32 i = 0; i < words; ++i) {
            word = accumulator;
            word.code += i;
            acc[i] = GetSrc(word);
            out[i] = ir.Imm32(0);
        }
        // Construct each overlapping byte window using two U32 words;
        // this lowering does not require a native shaderInt64 operation.
        for (u32 window = 0; window < 4; ++window) {
            IR::U32 sum = ir.Imm32(0);
            for (u32 byte = 0; byte < 4; ++byte) {
                const u32 index = window + byte;
                const auto x = ir.BitFieldExtract(index < 4 ? ref_lo : ref_hi,
                                                 ir.Imm32((index & 3u) * 8), ir.Imm32(8));
                const auto y = ir.BitFieldExtract(q, ir.Imm32(byte * 8), ir.Imm32(8));
                IR::U32 diff{ir.ISub(ir.IMax(x, y, false), ir.IMin(x, y, false))};
                if (masked) {
                    diff = IR::U32{ir.Select(ir.IEqual(y, ir.Imm32(0)), ir.Imm32(0), diff)};
                }
                sum = ir.IAdd(sum, diff);
            }
            if (wide) {
                out[window] = ir.IAdd(acc[window], sum);
            } else {
                const u32 index = window / 2;
                const auto shift = ir.Imm32((window & 1u) * 16);
                const auto old = ir.BitFieldExtract(acc[index], shift, ir.Imm32(16));
                out[index] = ir.BitFieldInsert(out[index], ir.IAdd(old, sum), shift,
                                               ir.Imm32(16));
            }
        }
        for (u32 i = 0; i < words; ++i) {
            auto target = dst;
            target.code += i;
            SetDst(target, out[i]);
        }
        return;
    }
    case Opcode::V_SAD_U32:
        return V_SAD_U32(inst);
    case Opcode::V_CVT_PK_U16_U32:
        return V_CVT_PK_U16_U32(inst);
    case Opcode::V_CVT_PK_I16_I32:
        return V_CVT_PK_I16_I32(inst);
    case Opcode::V_CVT_PK_U8_F32:
        return V_CVT_PK_U8_F32(inst);
    case Opcode::V_LSHL_B64:
        return V_LSHL_B64(inst);
    case Opcode::V_LSHR_B64:
        return V_LSHR_B64(inst);
    case Opcode::V_ASHR_I64:
        return V_ASHR_I64(inst);
    case Opcode::V_ADD_F64:
        if (!profile.support_float64)
            return LogMissingOpcode(inst);
        return V_ADD_F64(inst);
    case Opcode::V_ALIGNBIT_B32:
        return V_ALIGNBIT_B32(inst);
    case Opcode::V_ALIGNBYTE_B32:
        return V_ALIGNBYTE_B32(inst);
    case Opcode::V_MUL_F64:
    case Opcode::V_MIN_F64:
    case Opcode::V_MAX_F64:
        if (!profile.support_float64)
            return LogMissingOpcode(inst);
        switch (inst.opcode) {
        case Opcode::V_MUL_F64:
            return V_MUL_F64(inst);
        case Opcode::V_MIN_F64:
            return V_MIN_F64(inst);
        case Opcode::V_MAX_F64:
            return V_MAX_F64(inst);
        default:
            UNREACHABLE();
        }
    case Opcode::V_MUL_LO_U32:
        return V_MUL_LO_U32(inst);
    case Opcode::V_MUL_HI_U32:
        return V_MUL_HI_U32(false, inst);
    case Opcode::V_MUL_LO_I32:
        return V_MUL_LO_U32(inst);
    case Opcode::V_MUL_HI_I32:
        return V_MUL_HI_U32(true, inst);
    case Opcode::V_MAD_U64_U32:
    case Opcode::V_MAD_I64_I32:
        return V_MAD_U64_U32(inst);
    case Opcode::V_LSHRREV_B16:
        return V_LSHRREV_B16(inst);
    case Opcode::V_ASHRREV_I16:
        return V_ASHRREV_I16(inst);
    case Opcode::V_LSHLREV_B16:
        return V_LSHLREV_B16(inst);
    case Opcode::V_ADD_NC_U16:
    case Opcode::V_ADD_NC_I16:
    case Opcode::V_SUB_NC_I16:
    case Opcode::V_MAD_I16: {
        const auto& dst = inst.dst[0];
        const bool is_signed = inst.opcode != Opcode::V_ADD_NC_U16;
        const bool mad = inst.opcode == Opcode::V_MAD_I16;
        if (!PlainIntegerOperand(dst, true, true) || !IntegerRegisterTuple(dst, 1, true)) {
            info.requires_virtual_execution = true;
            return LogMissingOpcode(inst);
        }
        std::array<IR::U32, 3> values;
        for (u32 i = 0; i < (mad ? 3u : 2u); ++i) {
            auto source = inst.src[i];
            const bool high = source.op_sel.op_sel;
            source.op_sel.op_sel = false;
            if (!PlainIntegerWord(source)) {
                info.requires_virtual_execution = true;
                return LogMissingOpcode(inst);
            }
            IR::U32 raw{GetSrc(source)};
            // Inline integer operands occupy the low half. Unlike register
            // and literal operands, their upper half is not sign-extended.
            if (source.field == OperandField::SignedConstIntPos ||
                source.field == OperandField::SignedConstIntNeg) {
                raw = ir.BitwiseAnd(raw, ir.Imm32(0xffff));
            }
            values[i] = ir.BitFieldExtract(raw, ir.Imm32(high ? 16 : 0), ir.Imm32(16),
                                           is_signed);
        }
        IR::U32 result;
        if (mad) {
            result = ir.IAdd(ir.IMul(values[0], values[1]), values[2]);
        } else if (inst.opcode == Opcode::V_SUB_NC_I16) {
            result = ir.ISub(values[0], values[1]);
        } else {
            result = ir.IAdd(values[0], values[1]);
        }
        if (is_signed) {
            SetDst16<true>(dst, result);
        } else {
            SetDst16<false>(dst, result);
        }
        return;
    }
    case Opcode::V_ADD_LSHL_U32:
        return V_ADD_LSHL_U32(inst);
    case Opcode::V_LSHL_ADD_U32:
        return V_LSHL_ADD_U32(inst);
    case Opcode::V_MIN3_F16:
        return V_MIN3_F16(inst);
    case Opcode::V_MAX3_F16:
        return V_MAX3_F16(inst);
    case Opcode::V_MED3_F16:
        return V_MED3_F16(inst);
    case Opcode::V_ADD3_U32:
        return V_ADD3_U32(inst);
    case Opcode::V_LSHL_OR_B32:
        return V_LSHL_OR_B32(inst);
    case Opcode::V_AND_OR_B32:
        return V_AND_OR_B32(inst);
    case Opcode::V_OR3_B32:
        return V_OR3_B32(inst);
    case Opcode::V_NOP:
        return;

    // VOP3P
    case Opcode::V_PK_MAD_I16:
    case Opcode::V_PK_ASHRREV_I16:
    case Opcode::V_PK_MAX_I16:
    case Opcode::V_PK_MIN_I16: {
        const auto src0 = GetSrcPk<IR::U32,true>(inst.src[0]);
        const auto src1 = GetSrcPk<IR::U32,true>(inst.src[1]);
        if(inst.opcode==Opcode::V_PK_MAD_I16) {
            const auto src2=GetSrcPk<IR::U32,true>(inst.src[2]);
            SetDstPk<IR::U32,true>(inst.dst[0],
                {ir.IAdd(ir.IMul(src0.first,src1.first),src2.first),
                 ir.IAdd(ir.IMul(src0.second,src1.second),src2.second)});
        } else if(inst.opcode==Opcode::V_PK_ASHRREV_I16) {
            SetDstPk<IR::U32,true>(inst.dst[0],
                {ir.ShiftRightArithmetic(src1.first,ir.BitwiseAnd(src0.first,ir.Imm32(15u))),
                 ir.ShiftRightArithmetic(src1.second,ir.BitwiseAnd(src0.second,ir.Imm32(15u)))});
        } else if(inst.opcode==Opcode::V_PK_MAX_I16) {
            SetDstPk<IR::U32,true>(inst.dst[0],
                {ir.SMax(src0.first,src1.first),ir.SMax(src0.second,src1.second)});
        } else {
            SetDstPk<IR::U32,true>(inst.dst[0],
                {ir.SMin(src0.first,src1.first),ir.SMin(src0.second,src1.second)});
        }
        return;
    }
    case Opcode::V_PK_MUL_LO_U16:
        return V_PK_MUL_LO_U16(inst);
    case Opcode::V_PK_ADD_I16:
        return V_PK_ADD_I16(inst);
    case Opcode::V_PK_SUB_I16:
        return V_PK_SUB_I16(inst);
    case Opcode::V_PK_LSHRREV_B16:
        return V_PK_LSHRREV_B16(inst);
    case Opcode::V_PK_LSHLREV_B16:
        return V_PK_LSHLREV_B16(inst);
    case Opcode::V_PK_MAD_U16:
        return V_PK_MAD_U16(inst);
    case Opcode::V_PK_ADD_U16:
        return V_PK_ADD_U16(inst);
    case Opcode::V_PK_SUB_U16:
        return V_PK_SUB_U16(inst);
    case Opcode::V_PK_MAX_U16:
        return V_PK_MAX_U16(inst);
    case Opcode::V_PK_MIN_U16:
        return V_PK_MIN_U16(inst);
    case Opcode::V_PK_FMA_F16:
        return V_PK_FMA_F16(inst);
    case Opcode::V_PK_ADD_F16:
        return V_PK_ADD_F16(inst);
    case Opcode::V_PK_MUL_F16:
        return V_PK_MUL_F16(inst);
    case Opcode::V_PK_MIN_F16:
        return V_PK_MIN_F16(inst);
    case Opcode::V_PK_MAX_F16:
        return V_PK_MAX_F16(inst);
    case Opcode::V_MAD_MIX_F32:
        return V_MAD_MIX_F32(inst);
    case Opcode::V_MAD_MIXLO_F16:
        return V_MAD_MIXLO_F16(inst);
    case Opcode::V_MAD_MIXHI_F16:
        return V_MAD_MIXHI_F16(inst);
    case Opcode::V_MAD_F16: {
        const auto src0 = GetSrc16<IR::F32>(inst.src[0]);
        const auto src1 = GetSrc16<IR::F32>(inst.src[1]);
        const auto src2 = GetSrc16<IR::F32>(inst.src[2]);
        SetDst16(inst.dst[0], ir.FPFma(src0, src1, src2));
        return;
    }

    default:
        LogMissingOpcode(inst);
    }
}

// VOP2

void Translator::V_CNDMASK_B32(const GcnInst& inst) {
    IR::U64 mask;
    if (inst.src[2].field == OperandField::Undefined) {
        mask = ReadVccMask();
    } else {
        mask = GetSrc64(inst.src[2]);
    }
    const IR::Value result = ir.Select(ir.InverseBallot(mask), GetSrc<IR::F32>(inst.src[1]),
                                       GetSrc<IR::F32>(inst.src[0]));
    SetDst(inst.dst[0], IR::U32F32{result});
}

void Translator::V_ADD_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};
    SetDst(inst.dst[0], ir.FPAdd(src0, src1));
}

void Translator::V_ADD_F64(const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    const IR::F64 src1{GetSrc64<IR::F64>(inst.src[1])};
    SetDst64(inst.dst[0], ir.FPAdd(src0, src1));
}

void Translator::V_SUB_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};
    SetDst(inst.dst[0], ir.FPSub(src0, src1));
}

void Translator::V_SUBREV_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};
    SetDst(inst.dst[0], ir.FPSub(src1, src0));
}

void Translator::V_MUL_F32(const GcnInst& inst) {
    SetDst(inst.dst[0], ir.FPMul(GetSrc<IR::F32>(inst.src[0]), GetSrc<IR::F32>(inst.src[1])));
}

void Translator::V_MUL_LEGACY_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};
    SetDst(inst.dst[0], LegacyMul(src0, src1));
}

void Translator::V_MAC_LEGACY_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};
    const IR::F32 dst0{GetSrc<IR::F32>(inst.dst[0])};
    SetDst(inst.dst[0], ir.FPAdd(LegacyMul(src0, src1), dst0));
}

void Translator::V_MAD_LEGACY_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};
    const IR::F32 src2{GetSrc<IR::F32>(inst.src[2])};
    SetDst(inst.dst[0], ir.FPAdd(LegacyMul(src0, src1), src2));
}

void Translator::V_MUL_I32_I24(const GcnInst& inst, bool is_signed) {
    const IR::U32 src0{
        ir.BitFieldExtract(GetSrc(inst.src[0]), ir.Imm32(0), ir.Imm32(24), is_signed)};
    const IR::U32 src1{
        ir.BitFieldExtract(GetSrc(inst.src[1]), ir.Imm32(0), ir.Imm32(24), is_signed)};
    SetDst(inst.dst[0], ir.IMul(src0, src1));
}

void Translator::V_MIN_F32(const GcnInst& inst, bool is_legacy) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};

    const IR::F32 fpmin = ir.FPMin(src0, src1);
    const IR::F32 result =
        is_legacy
            ? IR::F32{ir.Select(ir.LogicalOr(ir.FPIsNan(src0), ir.FPIsNan(src1)), src1, fpmin)}
            : fpmin;
    SetDst(inst.dst[0], result);
}

void Translator::V_MAX_F32(const GcnInst& inst, bool is_legacy) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};

    const IR::F32 fpmax = ir.FPMax(src0, src1);
    const IR::F32 result =
        is_legacy
            ? IR::F32{ir.Select(ir.LogicalOr(ir.FPIsNan(src0), ir.FPIsNan(src1)), src1, fpmax)}
            : fpmax;
    SetDst(inst.dst[0], result);
}

void Translator::V_MIN_I32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.SMin(src0, src1));
}

void Translator::V_MIN_U32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.IMin(src0, src1, false));
}

void Translator::V_MAX_U32(bool is_signed, const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.IMax(src0, src1, is_signed));
}

void Translator::V_LSHR_B32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.ShiftRightLogical(src0, ir.BitwiseAnd(src1, ir.Imm32(0x1F))));
}

void Translator::V_LSHRREV_B32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.ShiftRightLogical(src1, ir.BitwiseAnd(src0, ir.Imm32(0x1F))));
}

void Translator::V_ASHR_I32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.ShiftRightArithmetic(src0, ir.BitwiseAnd(src1, ir.Imm32(0x1F))));
}

void Translator::V_ASHRREV_I32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.ShiftRightArithmetic(src1, ir.BitwiseAnd(src0, ir.Imm32(0x1F))));
}

void Translator::V_LSHL_B32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.ShiftLeftLogical(src0, ir.BitwiseAnd(src1, ir.Imm32(0x1F))));
}

void Translator::V_LSHLREV_B32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.ShiftLeftLogical(src1, ir.BitwiseAnd(src0, ir.Imm32(0x1F))));
}

void Translator::V_AND_B32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.BitwiseAnd(src0, src1));
}

void Translator::V_OR_B32(bool is_xor, const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0],
           is_xor ? IR::U32{ir.BitwiseXor(src0, src1)} : IR::U32{ir.BitwiseOr(src0, src1)});
}

void Translator::V_BFM_B32(const GcnInst& inst) {
    // bitmask width, S0[4:0]
    const IR::U32 src0{ir.BitFieldExtract(GetSrc(inst.src[0]), ir.Imm32(0), ir.Imm32(5))};
    // bitmask offset, S1[4:0]
    const IR::U32 src1{ir.BitFieldExtract(GetSrc(inst.src[1]), ir.Imm32(0), ir.Imm32(5))};
    const IR::U32 ones = ir.ISub(ir.ShiftLeftLogical(ir.Imm32(1), src0), ir.Imm32(1));
    SetDst(inst.dst[0], ir.ShiftLeftLogical(ones, src1));
}

void Translator::V_MAC_F32(const GcnInst& inst) {
    const auto src0 = GetSrc<IR::F32>(inst.src[0]);
    const auto src1 = GetSrc<IR::F32>(inst.src[1]);
    const auto dst0 = GetSrc<IR::F32>(inst.dst[0]);
    SetDst(inst.dst[0], ir.FPAdd(ir.FPMul(src0, src1), dst0));
}

void Translator::V_MADMK_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};
    const IR::F32 k{GetSrc<IR::F32>(inst.src[2])};
    SetDst(inst.dst[0], ir.FPAdd(ir.FPMul(src0, k), src1));
}

void Translator::V_BCNT_U32_B32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.IAdd(ir.BitCount(src0), src1));
}

void Translator::V_MBCNT_U32_B32(bool hi, const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.MaskedBitCount(src0, src1, hi));
}

void Translator::V_ADD_I32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 result{ir.IAdd(src0, src1)};
    SetDst(inst.dst[0], result);

    SetCarryOut(inst, ir.ILessThan(result, src0, false));
}

void Translator::V_SUB_I32(const GcnInst& inst) {
    // Unsigned components
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 result{ir.ISub(src0, src1)};
    SetDst(inst.dst[0], result);

    const IR::U1 did_underflow{ir.IGreaterThan(src1, src0, false)};
    SetCarryOut(inst, did_underflow);
}

void Translator::V_SUBREV_I32(const GcnInst& inst) {
    // Unsigned components
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 result{ir.ISub(src1, src0)};
    SetDst(inst.dst[0], result);

    const IR::U1 did_underflow{ir.IGreaterThan(src0, src1, false)};
    SetCarryOut(inst, did_underflow);
}

void Translator::V_ADDC_U32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 carry{GetCarryIn(inst)};
    const IR::U32 result1{ir.IAdd(src0, src1)};
    const IR::U32 result2{ir.IAdd(result1, carry)};
    const IR::U1 carry_out1{ir.ILessThan(result1, src0, false)};
    const IR::U1 carry_out2{ir.ILessThan(result2, result1, false)};
    SetDst(inst.dst[0], result2);

    const IR::U1 did_overflow{ir.LogicalOr(carry_out1, carry_out2)};
    SetCarryOut(inst, did_overflow);
}

void Translator::V_SUBB_U32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 carry{GetCarryIn(inst)};
    const IR::U32 result{ir.ISub(ir.ISub(src0, src1), carry)};
    SetDst(inst.dst[0], result);

    const IR::U1 underflow{ir.IGreaterThan(src1, src0, false)};
    const IR::U32 difference{ir.ISub(src0, src1)};
    const IR::U1 borrow_underflow{ir.IGreaterThan(carry, difference, false)};
    SetCarryOut(inst, ir.LogicalOr(underflow, borrow_underflow));
}

void Translator::V_SUBBREV_U32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 carry{GetCarryIn(inst)};
    const IR::U32 result{ir.ISub(ir.ISub(src1, src0), carry)};
    SetDst(inst.dst[0], result);

    const IR::U1 underflow{ir.IGreaterThan(src0, src1, false)};
    const IR::U32 difference{ir.ISub(src1, src0)};
    const IR::U1 borrow_underflow{ir.IGreaterThan(carry, difference, false)};
    SetCarryOut(inst, ir.LogicalOr(underflow, borrow_underflow));
}

void Translator::V_LDEXP_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.FPLdexp(src0, src1));
}

void Translator::V_CVT_PKNORM_U16_F32(const GcnInst& inst) {
    const IR::Value vec_f32 =
        ir.CompositeConstruct(GetSrc<IR::F32>(inst.src[0]), GetSrc<IR::F32>(inst.src[1]));
    SetDst(inst.dst[0], ir.Pack2x16(AmdGpu::NumberFormat::Unorm, vec_f32));
}

void Translator::V_CVT_PKNORM_I16_F32(const GcnInst& inst) {
    const IR::Value vec_f32 =
        ir.CompositeConstruct(GetSrc<IR::F32>(inst.src[0]), GetSrc<IR::F32>(inst.src[1]));
    SetDst(inst.dst[0], ir.Pack2x16(AmdGpu::NumberFormat::Snorm, vec_f32));
}

static IR::U32 ConvertToHalfBits(IR::IREmitter& ir, const IR::U32& bits, AmdGpu::FpRoundMode mode) {
    using Mode = AmdGpu::FpRoundMode;
    if (bits.IsImmediate()) {
        const auto rounding = static_cast<Virtual::Float16::Rounding>(static_cast<u32>(mode));
        return ir.Imm32(Virtual::Float16::FromFloatBits(bits.U32(), rounding));
    }
    const auto sign = ir.BitFieldExtract(bits, ir.Imm32(31u), ir.Imm32(1u));
    const auto magnitude = ir.BitwiseAnd(bits, ir.Imm32(0x7fffffffu));
    const auto exponent = ir.ShiftRightLogical(magnitude, ir.Imm32(23u));
    const auto fraction = ir.BitwiseAnd(magnitude, ir.Imm32(0x7fffffu));
    const auto significand = ir.BitwiseOr(fraction, ir.Imm32(0x800000u));
    const auto normal_range = ir.IGreaterThanEqual(exponent, ir.Imm32(113u), false);
    const auto subnormal_shift = ir.UMin(ir.ISub(ir.Imm32(126u), exponent), ir.Imm32(31u));
    const auto subnormal = ir.ShiftRightLogical(significand, subnormal_shift);
    const auto normal =
        ir.ShiftRightLogical(ir.ISub(magnitude, ir.Imm32(0x38000000u)), ir.Imm32(13u));
    IR::U32 finite{ir.Select(normal_range, normal, subnormal)};
    IR::U32 finite_overflow = ir.Imm32(0x7bffu);

    if (mode != Mode::ToZero) {
        const IR::U32 shift{ir.Select(normal_range, ir.Imm32(13u), subnormal_shift)};
        const auto mask = ir.ISub(ir.ShiftLeftLogical(ir.Imm32(1u), shift), ir.Imm32(1u));
        const auto remainder = ir.BitwiseAnd(significand, mask);
        IR::U1 round_up;
        if (mode == Mode::NearestEven) {
            const auto halfway = ir.ShiftRightLogical(ir.IAdd(mask, ir.Imm32(1u)), ir.Imm32(1u));
            const auto odd = ir.INotEqual(ir.BitwiseAnd(finite, ir.Imm32(1u)), ir.Imm32(0u));
            round_up = ir.LogicalOr(ir.IGreaterThan(remainder, halfway, false),
                                    ir.LogicalAnd(ir.IEqual(remainder, halfway), odd));
            finite_overflow = ir.Imm32(0x7c00u);
        } else {
            const auto away = ir.IEqual(sign, ir.Imm32(u32{mode == Mode::MinInf}));
            const auto inexact = ir.LogicalAnd(ir.INotEqual(magnitude, ir.Imm32(0u)),
                                               ir.INotEqual(remainder, ir.Imm32(0u)));
            round_up = ir.LogicalAnd(away, inexact);
            finite_overflow = IR::U32{ir.Select(away, ir.Imm32(0x7c00u), finite_overflow)};
        }
        const IR::U32 increment{ir.Select(round_up, ir.Imm32(1u), ir.Imm32(0u))};
        finite = ir.IAdd(finite, increment);
    }

    const auto nan = ir.BitwiseOr(ir.Imm32(0x7e00u), ir.ShiftRightLogical(fraction, ir.Imm32(13u)));
    const auto nonfinite = ir.Select(ir.IEqual(fraction, ir.Imm32(0u)), ir.Imm32(0x7c00u), nan);
    const auto overflow =
        ir.Select(ir.IEqual(exponent, ir.Imm32(255u)), nonfinite, finite_overflow);
    const IR::U32 half{
        ir.Select(ir.IGreaterThan(exponent, ir.Imm32(142u), false), overflow, finite)};
    return IR::U32{ir.BitwiseOr(ir.ShiftLeftLogical(sign, ir.Imm32(15u)), half)};
}

void Translator::V_CVT_PKRTZ_F16_F32(const GcnInst& inst) {
    const auto low = ConvertToHalfBits(ir, ir.BitCast<IR::U32>(GetSrc<IR::F32>(inst.src[0])),
                                       AmdGpu::FpRoundMode::ToZero);
    const auto high = ConvertToHalfBits(ir, ir.BitCast<IR::U32>(GetSrc<IR::F32>(inst.src[1])),
                                        AmdGpu::FpRoundMode::ToZero);
    SetDst(inst.dst[0], ir.BitwiseOr(low, ir.ShiftLeftLogical(high, ir.Imm32(16u))));
}

void Translator::V_ADD_F16(const GcnInst& inst) {
    const auto src0 = GetSrc16<IR::F32>(inst.src[0]);
    const auto src1 = GetSrc16<IR::F32>(inst.src[1]);

    const auto result = ir.FPAdd(src0, src1);

    SetDst16(inst.dst[0], result);
}

void Translator::V_SUB_F16(const GcnInst& inst) {
    const bool reverse = inst.opcode == Opcode::V_SUBREV_F16;
    const auto src0 = GetSrc16<IR::F32>(inst.src[reverse ? 1 : 0]);
    const auto src1 = GetSrc16<IR::F32>(inst.src[reverse ? 0 : 1]);

    const auto result = ir.FPSub(src0, src1);

    SetDst16(inst.dst[0], result);
}

void Translator::V_MUL_F16(const GcnInst& inst) {
    const auto src0 = GetSrc16<IR::F32>(inst.src[0]);
    const auto src1 = GetSrc16<IR::F32>(inst.src[1]);

    const auto result = ir.FPMul(src0, src1);

    SetDst16(inst.dst[0], result);
}

void Translator::V_MAX_F16(const GcnInst& inst) {
    const auto src0 = GetSrc16<IR::F32>(inst.src[0]);
    const auto src1 = GetSrc16<IR::F32>(inst.src[1]);

    const auto result = ir.FPMax(src0, src1);

    SetDst16(inst.dst[0], result);
}

void Translator::V_MIN_F16(const GcnInst& inst) {
    const auto src0 = GetSrc16<IR::F32>(inst.src[0]);
    const auto src1 = GetSrc16<IR::F32>(inst.src[1]);

    const auto result = ir.FPMin(src0, src1);

    SetDst16(inst.dst[0], result);
}

// VOP1

void Translator::V_MOV(const GcnInst& inst) {
    SetDst(inst.dst[0], GetSrc<IR::F32>(inst.src[0]));
}

void Translator::V_CVT_I32_F64(const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    SetDst(inst.dst[0], ir.ConvertFToS(32, src0));
}

void Translator::V_CVT_F64_I32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    SetDst64(inst.dst[0], ir.ConvertSToF(64, 32, src0));
}

void Translator::V_CVT_F64_U32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    SetDst64(inst.dst[0], ir.ConvertUToF(64, 32, src0));
}

void Translator::V_CVT_F32_I32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    SetDst(inst.dst[0], ir.ConvertSToF(32, 32, src0));
}

void Translator::V_CVT_F32_U32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    SetDst(inst.dst[0], ir.ConvertUToF(32, 32, src0));
}

void Translator::V_CVT_U32_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.ConvertFToU(32, src0));
}

void Translator::V_CVT_I32_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.ConvertFToS(32, src0));
}

void Translator::V_CVT_F16_F32(const GcnInst& inst) {
    const auto bits = ir.BitCast<IR::U32>(GetSrc<IR::F32>(inst.src[0]));
    SetDst(inst.dst[0], ConvertToHalfBits(ir, bits, runtime_info.props.fp_round_mode32));
}

void Translator::V_CVT_F32_F16(const GcnInst& inst) {
    auto source = inst.src[0];
    source.input_modifier = {};
    const IR::U32 bits = source.sdwa ? ReadSdwaInteger(source) : IR::U32{GetSrc(source)};
    IR::U32 result;
    if (bits.IsImmediate()) {
        result = ir.Imm32(Virtual::Float16::ToQuietFloatBits(bits.U32()));
    } else {
        const auto sign =
            ir.ShiftLeftLogical(ir.BitwiseAnd(bits, ir.Imm32(0x8000u)), ir.Imm32(16u));
        const auto exponent = ir.BitFieldExtract(bits, ir.Imm32(10u), ir.Imm32(5u));
        const auto fraction = ir.BitwiseAnd(bits, ir.Imm32(0x3ffu));
        const auto zero_fraction = ir.IEqual(fraction, ir.Imm32(0u));
        const auto wide_fraction = ir.ShiftLeftLogical(fraction, ir.Imm32(13u));
        const auto normal_exponent =
            ir.ShiftLeftLogical(ir.IAdd(exponent, ir.Imm32(112u)), ir.Imm32(23u));
        const auto normal = ir.BitwiseOr(normal_exponent, wide_fraction);

        const auto top = ir.FindUMsb(ir.BitwiseOr(fraction, ir.Imm32(1u)));
        const auto subnormal_exponent =
            ir.ShiftLeftLogical(ir.IAdd(top, ir.Imm32(103u)), ir.Imm32(23u));
        const auto subnormal_bits = ir.ShiftLeftLogical(fraction, ir.ISub(ir.Imm32(23u), top));
        const auto subnormal =
            ir.BitwiseOr(subnormal_exponent, ir.BitwiseAnd(subnormal_bits, ir.Imm32(0x7fffffu)));
        const auto small = ir.Select(zero_fraction, ir.Imm32(0u), subnormal);
        const auto nonfinite = ir.Select(zero_fraction, ir.Imm32(0x7f800000u),
                                         ir.BitwiseOr(ir.Imm32(0x7fc00000u), wide_fraction));
        const auto finite = ir.Select(ir.IEqual(exponent, ir.Imm32(0u)), small, normal);
        const IR::U32 magnitude{ir.Select(ir.IEqual(exponent, ir.Imm32(31u)), nonfinite, finite)};
        result = ir.BitwiseOr(sign, magnitude);
    }
    if (inst.src[0].input_modifier.abs)
        result = ir.BitwiseAnd(result, ir.Imm32(0x7fffffffu));
    if (inst.src[0].input_modifier.neg)
        result = ir.BitwiseXor(result, ir.Imm32(0x80000000u));
    SetDst(inst.dst[0], ir.BitCast<IR::F32>(result));
}

void Translator::V_CVT_RPI_I32_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.ConvertFToI(32, true, ir.FPFloor(ir.FPAdd(src0, ir.Imm32(0.5f)))));
}

void Translator::V_CVT_FLR_I32_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.ConvertFToI(32, true, ir.FPFloor(src0)));
}

void Translator::V_CVT_OFF_F32_I4(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    if (!src0.IsImmediate()) {
        return LogMissingOpcode(inst);
    }
    static constexpr std::array IntToFloat = {
        0.0f,     0.0625f,  0.1250f,  0.1875f,  0.2500f,  0.3125f,  0.3750f,  0.4375f,
        -0.5000f, -0.4375f, -0.3750f, -0.3125f, -0.2500f, -0.1875f, -0.1250f, -0.0625f};
    SetDst(inst.dst[0], ir.Imm32(IntToFloat[src0.U32() & 0xF]));
}

void Translator::V_CVT_F32_F64(const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPConvert(32, src0));
}

void Translator::V_CVT_F64_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst64(inst.dst[0], ir.FPConvert(64, src0));
}

void Translator::V_CVT_F32_UBYTE(u32 index, const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 byte = ir.BitFieldExtract(src0, ir.Imm32(8 * index), ir.Imm32(8));
    SetDst(inst.dst[0], ir.ConvertUToF(32, 32, byte));
}

void Translator::V_TRUNC_F64(const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    SetDst64(inst.dst[0], ir.FPTrunc(src0));
}

void Translator::V_FLOOR_F64(const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    SetDst64(inst.dst[0], ir.FPFloor(src0));
}

void Translator::V_FRACT_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPFract(src0));
}

void Translator::V_TRUNC_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPTrunc(src0));
}

void Translator::V_CEIL_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPCeil(src0));
}

void Translator::V_RNDNE_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPRoundEven(src0));
}

void Translator::V_FLOOR_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPFloor(src0));
}

void Translator::V_EXP_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPExp2(src0));
}

void Translator::V_LOG_CLAMP_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 result{ir.FPLog2(src0)};
    const IR::F32 max_val{ir.Imm32(std::numeric_limits<float>::max())};
    const IR::F32 min_val{ir.Imm32(-std::numeric_limits<float>::max())};
    SetDst(inst.dst[0], ir.FPClamp(result, min_val, max_val));
}

void Translator::V_LOG_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPLog2(src0));
}

void Translator::V_RCP_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPRecip(src0));
}

void Translator::V_RCP_LEGACY_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const auto result = ir.FPRecip(src0);
    const auto inf = ir.FPIsInf(result);

    const auto raw_result = ir.ConvertFToU(32, result);
    const auto sign_bit = ir.ShiftRightLogical(raw_result, ir.Imm32(31u));
    const auto sign_bit_set = ir.INotEqual(sign_bit, ir.Imm32(0u));
    const IR::F32 inf_result{ir.Select(sign_bit_set, ir.Imm32(-0.0f), ir.Imm32(0.0f))};
    const IR::F32 val{ir.Select(inf, inf_result, result)};

    SetDst(inst.dst[0], val);
}

void Translator::V_RCP_F64(const GcnInst& inst) {
    // The native SPIR-V reciprocal operations do not expose the guest
    // approximation table, denormal mode, or the signed-invalid-input rules.
    // The virtual FP64 executor has the corresponding bit-level admission and
    // rounding implementation, so do not silently substitute host arithmetic.
    info.requires_virtual_execution = true;
    return LogMissingOpcode(inst);
}

void Translator::V_RSQ_LEGACY_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 result{ir.FPRecipSqrt(src0)};
    const IR::F32 max_val{ir.Imm32(std::numeric_limits<float>::max())};
    const IR::F32 min_val{ir.Imm32(-std::numeric_limits<float>::max())};
    const IR::F32 clamped{ir.FPClamp(result, min_val, max_val)};
    const IR::F32 zero{ir.Imm32(0.0f)};
    const IR::F32 output{ir.Select(ir.FPEqual(src0, zero), zero, clamped)};
    SetDst(inst.dst[0], output);
}

void Translator::V_RSQ_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPRecipSqrt(src0));
}

void Translator::V_RCP_CLAMP_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 result{ir.FPRecip(src0)};
    const IR::F32 max_val{ir.Imm32(std::numeric_limits<float>::max())};
    const IR::F32 min_val{ir.Imm32(-std::numeric_limits<float>::max())};
    SetDst(inst.dst[0], ir.FPClamp(result, min_val, max_val));
}

void Translator::V_RSQ_CLAMP_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 result{ir.FPRecipSqrt(src0)};
    const IR::F32 max_val{ir.Imm32(std::numeric_limits<float>::max())};
    const IR::F32 min_val{ir.Imm32(-std::numeric_limits<float>::max())};
    SetDst(inst.dst[0], ir.FPClamp(result, min_val, max_val));
}

void Translator::V_SQRT_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPSqrt(src0));
}

void Translator::V_SIN_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPSin(src0));
}

void Translator::V_COS_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPCos(src0));
}

void Translator::V_NOT_B32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    SetDst(inst.dst[0], ir.BitwiseNot(src0));
}

void Translator::V_BFREV_B32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    SetDst(inst.dst[0], ir.BitReverse(src0));
}

void Translator::V_FFBH_U32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    // Gcn wants the MSB position counting from the left, but SPIR-V counts from the rightmost (LSB)
    // position
    const IR::U32 msb_pos = ir.FindUMsb(src0);
    const IR::U32 pos_from_left = ir.ISub(ir.Imm32(31), msb_pos);
    // Select 0xFFFFFFFF if src0 was 0
    const IR::U1 cond = ir.INotEqual(src0, ir.Imm32(0));
    SetDst(inst.dst[0], IR::U32{ir.Select(cond, pos_from_left, ir.Imm32(~0U))});
}

void Translator::V_FFBL_B32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    SetDst(inst.dst[0], ir.FindILsb(src0));
}

void Translator::V_FFBH_I32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    // Gcn wants the MSB position counting from the left, but SPIR-V counts from the rightmost (LSB)
    // position
    const IR::U32 msb_pos = ir.FindSMsb(src0);
    const IR::U32 pos_from_left = ir.ISub(ir.Imm32(31), msb_pos);
    // Select 0xFFFFFFFF if src0 was 0 or -1
    const IR::U32 minusOne = ir.Imm32(~0U);
    const IR::U1 cond =
        ir.LogicalAnd(ir.INotEqual(src0, ir.Imm32(0)), ir.INotEqual(src0, minusOne));
    SetDst(inst.dst[0], IR::U32{ir.Select(cond, pos_from_left, minusOne)});
}

void Translator::V_FREXP_EXP_I32_F64(const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPFrexpExp(src0));
}

void Translator::V_FREXP_MANT_F64(const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    SetDst64(inst.dst[0], ir.FPFrexpSig(src0));
}

void Translator::V_FRACT_F64(const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    SetDst64(inst.dst[0], ir.FPFract(src0));
}

void Translator::V_FREXP_EXP_I32_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPFrexpExp(src0));
}

void Translator::V_FREXP_MANT_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    SetDst(inst.dst[0], ir.FPFrexpSig(src0));
}

void Translator::V_MOVRELD_B32(const GcnInst& inst) {
    info.has_movrel = true;
    const IR::U32 src_val{GetSrc(inst.src[0])};
    const IR::VectorReg dst_reg{inst.dst[0].code};
    const IR::U32 m0 = ir.GetM0();

    ir.VMovRelD(dst_reg, src_val, m0);
}

void Translator::V_MOVRELS_B32(const GcnInst& inst) {
    info.has_movrel = true;
    const IR::VectorReg src_reg{inst.src[0].code};
    const IR::U32 m0 = ir.GetM0();

    SetDst(inst.dst[0], ir.VMovRelS(src_reg, m0));
}

void Translator::V_MOVRELSD_B32(const GcnInst& inst) {
    info.has_movrel = true;
    const IR::VectorReg src_reg{inst.src[0].code};
    const IR::VectorReg dst_reg{inst.dst[0].code};
    const IR::U32 m0 = ir.GetM0();

    const IR::U32 src_val = ir.VMovRelS(src_reg, m0);
    ir.VMovRelD(dst_reg, src_val, m0);
}

// VOPC

void Translator::EmitFloat16Compare(const GcnInst& inst, u32 predicate) {
    const auto is_register = [](const InstOperand& src) {
        return src.field == OperandField::ScalarGPR || src.field == OperandField::VectorGPR;
    };
    const bool sdwa = inst.src[0].sdwa;
    const auto valid_sdwa_source = [](const InstOperand& src) {
        return ValidSdwaRegister(src) && !src.input_modifier.sext && IsSdwaWord(src.sdwa_sel);
    };
    const bool valid_operands =
        sdwa ? valid_sdwa_source(inst.src[0]) && valid_sdwa_source(inst.src[1]) &&
                   ValidSdwaCompareDest(inst.dst[1])
             : is_register(inst.src[0]) && is_register(inst.src[1]) &&
                   inst.dst[1].field == OperandField::VccLo;
    if (inst.encoding != InstEncoding::VOPC || !valid_operands) {
        info.requires_virtual_execution |= sdwa;
        return LogMissingOpcode(inst);
    }

    const auto input = [&](const InstOperand& src) -> IR::F32 {
        IR::U32 bits;
        if (sdwa) {
            auto unmodified = src;
            unmodified.input_modifier = {};
            bits = ReadSdwaInteger(unmodified);
            if (src.input_modifier.abs)
                bits = ir.BitwiseAnd(bits, ir.Imm32(0x7fffu));
            if (src.input_modifier.neg)
                bits = ir.BitwiseXor(bits, ir.Imm32(0x8000u));
        } else {
            bits = GetSrc(src);
        }
        if (!(static_cast<u32>(runtime_info.props.fp_denorm_mode16_64) & 1u)) {
            const auto exponent = ir.BitwiseAnd(bits, ir.Imm32(0x7c00u));
            const auto zero = ir.IEqual(exponent, ir.Imm32(0u));
            bits = IR::U32{ir.Select(zero, ir.BitwiseAnd(bits, ir.Imm32(0x8000u)), bits)};
        }
        const auto unpacked = ir.Unpack2x16(AmdGpu::NumberFormat::Float, bits);
        return IR::F32{ir.CompositeExtract(unpacked, 0)};
    };
    const auto a = input(inst.src[0]);
    const auto b = input(inst.src[1]);
    const IR::U1 result = [&] {
        switch (predicate) {
        case 0:
            return ir.Imm1(false);
        case 1:
            return ir.FPLessThan(a, b, true);
        case 2:
            return ir.FPEqual(a, b, true);
        case 3:
            return ir.FPLessThanEqual(a, b, true);
        case 4:
            return ir.FPGreaterThan(a, b, true);
        case 5:
            return ir.FPNotEqual(a, b, true);
        case 6:
            return ir.FPGreaterThanEqual(a, b, true);
        default:
            return ir.LogicalNot(ir.LogicalOr(ir.FPIsNan(a), ir.FPIsNan(b)));
        }
    }();
    SetDst64(inst.dst[1], ir.Ballot(ir.LogicalAnd(ir.GetExec(), result)));
}

IR::U64 Translator::GetFloat64Bits(const InstOperand& operand) {
    if (operand.field != OperandField::LiteralConst)
        return GetSrc64<IR::U64>(operand);
    u64 literal = u64{operand.code} << 32;
    if (operand.input_modifier.abs)
        literal &= ~(u64{1} << 63);
    if (operand.input_modifier.neg)
        literal ^= u64{1} << 63;
    return ir.Imm64(literal);
}

IR::U1 Translator::CompareFloat64Bits(const GcnInst& inst, u32 predicate) {
    struct OrderedBits {
        IR::U32 high;
        IR::U32 low;
        IR::U1 nan;
    };
    const auto input = [&](const InstOperand& operand) -> OrderedBits {
        const auto unpacked = ir.UnpackUint2x32(GetFloat64Bits(operand));
        IR::U32 low{ir.CompositeExtract(unpacked, 0)};
        IR::U32 high{ir.CompositeExtract(unpacked, 1)};
        const IR::U32 magnitude = ir.BitwiseAnd(high, ir.Imm32(0x7fffffffu));
        constexpr u32 exponent_mask = 0x7ff00000u;
        const auto nan = ir.LogicalOr(
            ir.IGreaterThan(magnitude, ir.Imm32(exponent_mask), false),
            ir.LogicalAnd(ir.IEqual(magnitude, ir.Imm32(exponent_mask)),
                          ir.INotEqual(low, ir.Imm32(0u))));
        const bool preserve = static_cast<u32>(runtime_info.props.fp_denorm_mode16_64) & 1u;
        const auto zero = preserve ? ir.LogicalAnd(ir.IEqual(magnitude, ir.Imm32(0u)),
                                                  ir.IEqual(low, ir.Imm32(0u)))
                                   : ir.ILessThan(magnitude, ir.Imm32(0x00100000u), false);
        high = IR::U32{ir.Select(zero, ir.Imm32(0u), high)};
        low = IR::U32{ir.Select(zero, ir.Imm32(0u), low)};
        const auto negative = ir.ILessThan(high, ir.Imm32(0u), true);
        const auto high_sign = IR::U32{ir.Select(negative, ir.Imm32(~0u), ir.Imm32(0x80000000u))};
        const auto low_sign = IR::U32{ir.Select(negative, ir.Imm32(~0u), ir.Imm32(0u))};
        return {IR::U32{ir.BitwiseXor(high, high_sign)}, IR::U32{ir.BitwiseXor(low, low_sign)}, nan};
    };
    if (predicate == 0 || predicate == 15)
        return ir.Imm1(predicate == 15);
    const auto a = input(inst.src[0]);
    const auto b = input(inst.src[1]);
    const auto nan = ir.LogicalOr(a.nan, b.nan);
    const auto same_high = ir.IEqual(a.high, b.high);
    const auto less = [&](const OrderedBits& lhs, const OrderedBits& rhs) {
        return ir.LogicalOr(ir.ILessThan(lhs.high, rhs.high, false),
                            ir.LogicalAnd(same_high, ir.ILessThan(lhs.low, rhs.low, false)));
    };
    IR::U1 relation = ir.Imm1(false);
    if (predicate & 1u)
        relation = less(a, b);
    if (predicate & 2u)
        relation = ir.LogicalOr(relation, ir.LogicalAnd(same_high, ir.IEqual(a.low, b.low)));
    if (predicate & 4u)
        relation = ir.LogicalOr(relation, less(b, a));
    return predicate & 8u ? ir.LogicalOr(nan, relation)
                          : ir.LogicalAnd(ir.LogicalNot(nan), relation);
}

void Translator::EmitFloatCompare(const GcnInst& inst, FloatCompare comparison) {
    const auto input = [&](const InstOperand& operand) -> IR::F32F64 {
        if (comparison.wide)
            return GetSrc64<IR::F64>(operand);
        return GetSrc<IR::F32>(operand);
    };
    const bool ordered = (comparison.predicate & 8u) == 0;
    const IR::U1 result = [&] {
        if (comparison.wide && !profile.support_float64)
            return CompareFloat64Bits(inst, comparison.predicate);
        const auto a = input(inst.src[0]);
        const auto b = input(inst.src[1]);
        switch (comparison.predicate & 7u) {
        case 0:
            return ordered ? ir.Imm1(false) : ir.LogicalOr(ir.FPIsNan(a), ir.FPIsNan(b));
        case 1:
            return ir.FPLessThan(a, b, ordered);
        case 2:
            return ir.FPEqual(a, b, ordered);
        case 3:
            return ir.FPLessThanEqual(a, b, ordered);
        case 4:
            return ir.FPGreaterThan(a, b, ordered);
        case 5:
            return ir.FPNotEqual(a, b, ordered);
        case 6:
            return ir.FPGreaterThanEqual(a, b, ordered);
        default:
            return ordered ? ir.LogicalNot(ir.LogicalOr(ir.FPIsNan(a), ir.FPIsNan(b)))
                           : ir.Imm1(true);
        }
    }();
    const auto masked = ir.LogicalAnd(ir.GetExec(), result);
    if (comparison.update_exec)
        ir.SetExec(masked);
    SetDst64(inst.dst[1], ir.Ballot(masked));
}

void Translator::V_CMP_U32(ConditionOp op, bool is_signed, bool set_exec, const GcnInst& inst) {
    const bool sdwa = inst.src[0].sdwa;
    const IR::U32 src0 = sdwa ? ReadSdwaInteger(inst.src[0]) : GetSrc(inst.src[0]);
    const IR::U32 src1 = sdwa ? ReadSdwaInteger(inst.src[1]) : GetSrc(inst.src[1]);
    const IR::U1 result = [&] {
        switch (op) {
        case ConditionOp::F:
            return ir.Imm1(false);
        case ConditionOp::TRU:
            return ir.Imm1(true);
        case ConditionOp::EQ:
            return ir.IEqual(src0, src1);
        case ConditionOp::LG:
            return ir.INotEqual(src0, src1);
        case ConditionOp::GT:
            return ir.IGreaterThan(src0, src1, is_signed);
        case ConditionOp::LT:
            return ir.ILessThan(src0, src1, is_signed);
        case ConditionOp::LE:
            return ir.ILessThanEqual(src0, src1, is_signed);
        case ConditionOp::GE:
            return ir.IGreaterThanEqual(src0, src1, is_signed);
        default:
            UNREACHABLE();
        }
    }();
    // Compare results contain only guest EXEC-active lanes, including CMP.
    const IR::U1 masked{ir.LogicalAnd(ir.GetExec(), result)};
    if (set_exec)
        ir.SetExec(masked);
    SetDst64(inst.dst[1], ir.Ballot(masked));
}

void Translator::V_CMP_U64(ConditionOp op, bool is_signed, bool set_exec, const GcnInst& inst) {
    const IR::U64 src0{GetSrc64(inst.src[0])};
    const IR::U64 src1{GetSrc64(inst.src[1])};
    const IR::U1 result = [&] {
        switch (op) {
        case ConditionOp::F:
            return ir.Imm1(false);
        case ConditionOp::TRU:
            return ir.Imm1(true);
        case ConditionOp::EQ:
            return ir.IEqual(src0, src1);
        case ConditionOp::LG:
            return ir.INotEqual(src0, src1);
        case ConditionOp::GT:
            return ir.IGreaterThan(src0, src1, is_signed);
        case ConditionOp::LT:
            return ir.ILessThan(src0, src1, is_signed);
        case ConditionOp::LE:
            return ir.ILessThanEqual(src0, src1, is_signed);
        case ConditionOp::GE:
            return ir.IGreaterThanEqual(src0, src1, is_signed);
        default:
            UNREACHABLE();
        }
    }();
    // Compare results contain only guest EXEC-active lanes, including CMP.
    const IR::U1 masked{ir.LogicalAnd(ir.GetExec(), result)};
    if (set_exec)
        ir.SetExec(masked);
    SetDst64(inst.dst[1], ir.Ballot(masked));
}

void Translator::EmitFloatClass(const GcnInst& inst, bool wide, bool update_exec) {
    IR::U32 high, low;
    if (wide) {
        const auto words = ir.UnpackUint2x32(GetFloat64Bits(inst.src[0]));
        high = IR::U32{ir.CompositeExtract(words, 1)};
        low = IR::U32{ir.CompositeExtract(words, 0)};
    } else {
        high = GetSrc(inst.src[0]);
        low = ir.Imm32(0u);
    }
    const u32 fraction_bits = wide ? 20 : 23;
    const u32 exponent_max = wide ? 2047 : 255;
    const IR::U32 exponent = ir.BitFieldExtract(high, ir.Imm32(fraction_bits),
                                              ir.Imm32(wide ? 11u : 8u));
    const IR::U32 fraction = ir.BitwiseAnd(high, ir.Imm32((1u << fraction_bits) - 1));
    const auto nonzero = ir.INotEqual(ir.BitwiseOr(low, fraction), ir.Imm32(0u));
    const auto negative = ir.ILessThan(high, ir.Imm32(0u), true);
    const auto signed_class = [&](u32 neg, u32 pos) {
        return IR::U32{ir.Select(negative, ir.Imm32(neg), ir.Imm32(pos))};
    };
    const auto quiet = ir.INotEqual(ir.BitwiseAnd(fraction, ir.Imm32(1u << (fraction_bits - 1))),
                                   ir.Imm32(0u));
    const auto nan = IR::U32{ir.Select(quiet, ir.Imm32(1u), ir.Imm32(0u))};
    const auto nonfinite = ir.Select(nonzero, nan, signed_class(2, 9));
    const auto finite = ir.Select(ir.INotEqual(exponent, ir.Imm32(0u)), signed_class(3, 8),
                                  IR::U32{ir.Select(nonzero, signed_class(4, 7), signed_class(5, 6))});
    const auto number_class = IR::U32{
        ir.Select(ir.IEqual(exponent, ir.Imm32(exponent_max)), nonfinite, finite)};
    const auto bit = ir.ShiftLeftLogical(ir.Imm32(1u), number_class);
    const auto selected = ir.INotEqual(ir.BitwiseAnd(GetSrc(inst.src[1]), bit), ir.Imm32(0u));
    const auto matched = ir.LogicalAnd(ir.GetExec(), selected);
    if (update_exec)
        ir.SetExec(matched);
    SetDst64(inst.dst[1], ir.Ballot(matched));
}

// VOP3a

void Translator::V_MAD_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};
    const IR::F32 src2{GetSrc<IR::F32>(inst.src[2])};
    SetDst(inst.dst[0], ir.FPAdd(ir.FPMul(src0, src1), src2));
}

void Translator::V_MAD_I32_I24(const GcnInst& inst, bool is_signed) {
    const IR::U32 src0{
        ir.BitFieldExtract(GetSrc(inst.src[0]), ir.Imm32(0), ir.Imm32(24), is_signed)};
    const IR::U32 src1{
        ir.BitFieldExtract(GetSrc(inst.src[1]), ir.Imm32(0), ir.Imm32(24), is_signed)};
    const IR::U32 src2{GetSrc(inst.src[2])};
    SetDst(inst.dst[0], ir.IAdd(ir.IMul(src0, src1), src2));
}

void Translator::V_MAD_U32_U24(const GcnInst& inst) {
    V_MAD_I32_I24(inst, false);
}

void Translator::V_CUBEID_F32(const GcnInst& inst) {
    const auto x = GetSrc<IR::F32>(inst.src[0]);
    const auto y = GetSrc<IR::F32>(inst.src[1]);
    const auto z = GetSrc<IR::F32>(inst.src[2]);

    SetDst(inst.dst[0], ir.CubeFaceIndex(x, y, z));
}

void Translator::V_CUBESC_F32(const GcnInst& inst) {
    const auto x = GetSrc<IR::F32>(inst.src[0]);
    const auto y = GetSrc<IR::F32>(inst.src[1]);
    const auto z = GetSrc<IR::F32>(inst.src[2]);

    SetDst(inst.dst[0], ir.CubeFaceCoordS(x, y, z));
}

void Translator::V_CUBETC_F32(const GcnInst& inst) {
    const auto x = GetSrc<IR::F32>(inst.src[0]);
    const auto y = GetSrc<IR::F32>(inst.src[1]);
    const auto z = GetSrc<IR::F32>(inst.src[2]);

    SetDst(inst.dst[0], ir.CubeFaceCoordT(x, y, z));
}

void Translator::V_CUBEMA_F32(const GcnInst& inst) {
    const auto x = GetSrc<IR::F32>(inst.src[0]);
    const auto y = GetSrc<IR::F32>(inst.src[1]);
    const auto z = GetSrc<IR::F32>(inst.src[2]);

    SetDst(inst.dst[0], ir.CubeFaceMajorAxis(x, y, z));
}

void Translator::V_BFE_U32(bool is_signed, const GcnInst& inst) {
    const auto source = GetSrc(inst.src[0]);
    const IR::U32 offset{ir.BitwiseAnd(GetSrc(inst.src[1]), ir.Imm32(31))};
    const IR::U32 width{ir.BitwiseAnd(GetSrc(inst.src[2]), ir.Imm32(31))};
    const auto count = ir.IMin(width, IR::U32{ir.ISub(ir.Imm32(32), offset)}, false);
    SetDst(inst.dst[0], ir.BitFieldExtract(source, offset, count, is_signed));
}

void Translator::V_BFI_B32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 src2{GetSrc(inst.src[2])};
    SetDst(inst.dst[0],
           ir.BitwiseOr(ir.BitwiseAnd(src0, src1), ir.BitwiseAnd(ir.BitwiseNot(src0), src2)));
}

void Translator::V_FMA_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};
    const IR::F32 src2{GetSrc<IR::F32>(inst.src[2])};
    SetDst(inst.dst[0], ir.FPFma(src0, src1, src2));
}

void Translator::V_FMA_F64(const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    const IR::F64 src1{GetSrc64<IR::F64>(inst.src[1])};
    const IR::F64 src2{GetSrc64<IR::F64>(inst.src[2])};
    SetDst64(inst.dst[0], ir.FPFma(src0, src1, src2));
}

void Translator::V_MIN3_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};
    const IR::F32 src2{GetSrc<IR::F32>(inst.src[2])};
    SetDst(inst.dst[0], ir.FPMinTri(src0, src1, src2));
}

void Translator::V_MIN3_U32(bool is_signed, const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 src2{GetSrc(inst.src[2])};
    SetDst(inst.dst[0], ir.IMinTri(src0, src1, src2, is_signed));
}

void Translator::V_MAX3_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};
    const IR::F32 src2{GetSrc<IR::F32>(inst.src[2])};
    SetDst(inst.dst[0], ir.FPMaxTri(src0, src1, src2));
}

void Translator::V_MAX3_U32(bool is_signed, const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 src2{GetSrc(inst.src[2])};
    SetDst(inst.dst[0], ir.IMaxTri(src0, src1, src2, is_signed));
}

void Translator::V_MED3_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};
    const IR::F32 src2{GetSrc<IR::F32>(inst.src[2])};
    SetDst(inst.dst[0], ir.FPMedTri(src0, src1, src2));
}

void Translator::V_MED3_U32(bool is_signed, const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 src2{GetSrc(inst.src[2])};
    SetDst(inst.dst[0], ir.IMedTri(src0, src1, src2, is_signed));
}

void Translator::V_SAD(const GcnInst& inst) {
    const IR::U32 abs_diff = ir.IAbs(ir.ISub(GetSrc(inst.src[0]), GetSrc(inst.src[1])));
    SetDst(inst.dst[0], ir.IAdd(abs_diff, GetSrc(inst.src[2])));
}

void Translator::V_SAD_U32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 src2{GetSrc(inst.src[2])};
    IR::U32 result;
    if (src0.IsImmediate() && src0.U32() == 0U) {
        result = src1;
    } else if (src1.IsImmediate() && src1.U32() == 0U) {
        result = src0;
    } else {
        const IR::U32 max{ir.IMax(src0, src1, false)};
        const IR::U32 min{ir.IMin(src0, src1, false)};
        result = ir.ISub(max, min);
    }
    SetDst(inst.dst[0], ir.IAdd(result, src2));
}

void Translator::V_CVT_PK_U16_U32(const GcnInst& inst) {
    const auto low = ir.UMin(GetSrc<IR::U32>(inst.src[0]), ir.Imm32(0xffffu));
    const auto high = ir.UMin(GetSrc<IR::U32>(inst.src[1]), ir.Imm32(0xffffu));
    const IR::Value vec_u32 =
        ir.CompositeConstruct(ir.BitCast<IR::F32>(low), ir.BitCast<IR::F32>(high));
    SetDst(inst.dst[0], ir.Pack2x16(AmdGpu::NumberFormat::Uint, vec_u32));
}

void Translator::V_CVT_PK_I16_I32(const GcnInst& inst) {
    const auto low = ir.SClamp(GetSrc<IR::U32>(inst.src[0]), ir.Imm32(-32768), ir.Imm32(32767));
    const auto high = ir.SClamp(GetSrc<IR::U32>(inst.src[1]), ir.Imm32(-32768), ir.Imm32(32767));
    const IR::Value vec_u32 =
        ir.CompositeConstruct(ir.BitCast<IR::F32>(low), ir.BitCast<IR::F32>(high));
    SetDst(inst.dst[0], ir.Pack2x16(AmdGpu::NumberFormat::Sint, vec_u32));
}

void Translator::V_CVT_PK_U8_F32(const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 src2{GetSrc(inst.src[2])};

    const IR::F32 clamped{ir.FPClamp(ir.FPRoundEven(src0), ir.Imm32(0.0f), ir.Imm32(255.0f))};
    const IR::F32 value{ir.Select(ir.FPIsNan(src0), ir.Imm32(0.0f), clamped)};
    const IR::U32 value_uint{ir.ConvertFToU(32, value)};
    const IR::U32 offset{ir.ShiftLeftLogical(ir.BitwiseAnd(src1, ir.Imm32(3)), ir.Imm32(3))};
    SetDst(inst.dst[0], ir.BitFieldInsert(src2, value_uint, offset, ir.Imm32(8)));
}

void Translator::V_LSHL_B64(const GcnInst& inst) {
    const IR::U64 src0{GetSrc64(inst.src[0])};
    const IR::U64 src1{GetSrc64(inst.src[1])};
    SetDst64(inst.dst[0], ir.ShiftLeftLogical(src0, ir.BitwiseAnd(src1, ir.Imm64(u64(0x3F)))));
}

void Translator::V_LSHR_B64(const GcnInst& inst) {
    const IR::U64 src0{GetSrc64(inst.src[0])};
    const IR::U64 src1{GetSrc64(inst.src[1])};
    SetDst64(inst.dst[0], ir.ShiftRightLogical(src0, ir.BitwiseAnd(src1, ir.Imm64(u64(0x3F)))));
}

void Translator::V_ASHR_I64(const GcnInst& inst) {
    const IR::U64 src0{GetSrc64(inst.src[0])};
    const IR::U64 src1{GetSrc64(inst.src[1])};
    SetDst64(inst.dst[0], ir.ShiftRightArithmetic(src0, ir.BitwiseAnd(src1, ir.Imm64(u64(0x3F)))));
}

void Translator::V_ALIGNBIT_B32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 src2{ir.BitwiseAnd(GetSrc(inst.src[2]), ir.Imm32(0x1F))};
    const IR::U32 lo{ir.ShiftRightLogical(src1, src2)};
    const IR::U32 hi{
        ir.ShiftLeftLogical(ir.ShiftLeftLogical(src0, ir.Imm32(1)), ir.ISub(ir.Imm32(31), src2))};
    SetDst(inst.dst[0], ir.BitwiseOr(lo, hi));
}

void Translator::V_ALIGNBYTE_B32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 src2{ir.BitwiseAnd(GetSrc(inst.src[2]), ir.Imm32(0x3))};
    const IR::U32 shift{ir.ShiftLeftLogical(src2, ir.Imm32(3))};
    const IR::U32 lo{ir.ShiftRightLogical(src1, shift)};
    const IR::U32 hi{
        ir.ShiftLeftLogical(ir.ShiftLeftLogical(src0, ir.Imm32(1)), ir.ISub(ir.Imm32(31), shift))};
    SetDst(inst.dst[0], ir.BitwiseOr(lo, hi));
}

void Translator::V_MUL_F64(const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    const IR::F64 src1{GetSrc64<IR::F64>(inst.src[1])};
    SetDst64(inst.dst[0], ir.FPMul(src0, src1));
}

void Translator::V_MIN_F64(const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    const IR::F64 src1{GetSrc64<IR::F64>(inst.src[1])};
    SetDst64(inst.dst[0], ir.FPMin(src0, src1));
}

void Translator::V_MAX_F64(const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    const IR::F64 src1{GetSrc64<IR::F64>(inst.src[1])};
    SetDst64(inst.dst[0], ir.FPMax(src0, src1));
}

void Translator::V_MUL_LO_U32(const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.IMul(src0, src1));
}

void Translator::V_MUL_HI_U32(bool is_signed, const GcnInst& inst) {
    const IR::U32 src0{GetSrc(inst.src[0])};
    const IR::U32 src1{GetSrc(inst.src[1])};
    const IR::U32 hi{ir.IMulHi(src0, src1, is_signed)};
    SetDst(inst.dst[0], hi);
}

void Translator::V_MAD_U64_U32(const GcnInst& inst) {
    const auto src0 = GetSrc<IR::U32>(inst.src[0]);
    const auto src1 = GetSrc<IR::U32>(inst.src[1]);
    const auto src2 = GetSrc64<IR::U64>(inst.src[2]);

    const bool is_signed = inst.opcode == Opcode::V_MAD_I64_I32;
    const auto extend = [&](const IR::U32& value) -> IR::U64 {
        return is_signed ? IR::U64{ir.SConvert(64, value)} : IR::U64{ir.UConvert(64, value)};
    };
    const IR::U64 mul_result = ir.IMul(extend(src0), extend(src1));
    const IR::U64 sum_result = ir.IAdd(mul_result, src2);

    SetDst64(inst.dst[0], sum_result);

    IR::U1 did_overflow;
    if (is_signed) {
        const auto zero = ir.Imm64(u64{0});
        const auto product_negative = ir.ILessThan(mul_result, zero, true);
        const auto addend_negative = ir.ILessThan(src2, zero, true);
        const auto result_negative = ir.ILessThan(sum_result, zero, true);
        did_overflow = ir.LogicalAnd(
            ir.LogicalNot(ir.LogicalXor(product_negative, addend_negative)),
            ir.LogicalXor(product_negative, result_negative));
    } else {
        did_overflow = ir.ILessThan(sum_result, mul_result, false);
    }
    SetCarryOut(inst, did_overflow);
}

void Translator::V_LSHLREV_B16(const GcnInst& inst) {
    const auto shift = GetSrc16<IR::U32>(inst.src[0]);
    const auto src = GetSrc16<IR::U32>(inst.src[1]);

    const auto result = ir.ShiftLeftLogical(src, ir.BitwiseAnd(shift, ir.Imm32(0xF)));

    SetDst16(inst.dst[0], result);
}

void Translator::V_LSHRREV_B16(const GcnInst& inst) {
    const auto shift = GetSrc16<IR::U32>(inst.src[0]);
    const auto src = GetSrc16<IR::U32>(inst.src[1]);

    const auto result = ir.ShiftRightLogical(src, ir.BitwiseAnd(shift, ir.Imm32(0xF)));

    SetDst16(inst.dst[0], result);
}

void Translator::V_ASHRREV_I16(const GcnInst& inst) {
    const auto shift = GetSrc16<IR::U32, true>(inst.src[0]);
    const auto src = GetSrc16<IR::U32, true>(inst.src[1]);

    const auto result = ir.ShiftRightArithmetic(src, ir.BitwiseAnd(shift, ir.Imm32(0xF)));

    SetDst16<true>(inst.dst[0], result);
}

void Translator::V_ADD_LSHL_U32(const GcnInst& inst) {
    const auto src0 = GetSrc<IR::U32>(inst.src[0]);
    const auto src1 = GetSrc<IR::U32>(inst.src[1]);
    const auto src2 = GetSrc<IR::U32>(inst.src[2]);

    const auto shift = ir.BitwiseAnd(src2, ir.Imm32(0x1F));

    const auto result = ir.ShiftLeftLogical(ir.IAdd(src0, src1), shift);

    SetDst(inst.dst[0], result);
}

void Translator::V_LSHL_ADD_U32(const GcnInst& inst) {
    const auto src0 = GetSrc<IR::U32>(inst.src[0]);
    const auto src1 = GetSrc<IR::U32>(inst.src[1]);
    const auto src2 = GetSrc<IR::U32>(inst.src[2]);

    const auto shift = ir.BitwiseAnd(src1, ir.Imm32(0x1F));

    const auto result = ir.IAdd(ir.ShiftLeftLogical(src0, shift), src2);

    SetDst(inst.dst[0], result);
}

void Translator::V_MIN3_F16(const GcnInst& inst) {
    const auto src0 = GetSrc16<IR::F32>(inst.src[0]);
    const auto src1 = GetSrc16<IR::F32>(inst.src[1]);
    const auto src2 = GetSrc16<IR::F32>(inst.src[2]);

    const auto result = ir.FPMinTri(src0, src1, src2);

    SetDst16(inst.dst[0], result);
}

void Translator::V_MAX3_F16(const GcnInst& inst) {
    const auto src0 = GetSrc16<IR::F32>(inst.src[0]);
    const auto src1 = GetSrc16<IR::F32>(inst.src[1]);
    const auto src2 = GetSrc16<IR::F32>(inst.src[2]);

    const auto result = ir.FPMaxTri(src0, src1, src2);

    SetDst16(inst.dst[0], result);
}

void Translator::V_MED3_F16(const GcnInst& inst) {
    const auto src0 = GetSrc16<IR::F32>(inst.src[0]);
    const auto src1 = GetSrc16<IR::F32>(inst.src[1]);
    const auto src2 = GetSrc16<IR::F32>(inst.src[2]);

    const auto result = ir.FPMedTri(src0, src1, src2);

    SetDst16(inst.dst[0], result);
}

void Translator::V_ADD3_U32(const GcnInst& inst) {
    const auto src0 = GetSrc<IR::U32>(inst.src[0]);
    const auto src1 = GetSrc<IR::U32>(inst.src[1]);
    const auto src2 = GetSrc<IR::U32>(inst.src[2]);

    SetDst(inst.dst[0], ir.IAdd(src0, ir.IAdd(src1, src2)));
}

void Translator::V_PK_MUL_LO_U16(const GcnInst& inst) {
    const auto src0 = GetSrcPk<IR::U32>(inst.src[0]);
    const auto src1 = GetSrcPk<IR::U32>(inst.src[1]);

    const auto result_lo = ir.IMul(src0.first, src1.first);
    const auto result_hi = ir.IMul(src0.second, src1.second);

    SetDstPk<IR::U32, false>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_ADD_I16(const GcnInst& inst) {
    const auto src0 = GetSrcPk<IR::U32, true>(inst.src[0]);
    const auto src1 = GetSrcPk<IR::U32, true>(inst.src[1]);

    const auto result_lo = ir.IAdd(src0.first, src1.first);
    const auto result_hi = ir.IAdd(src0.second, src1.second);

    SetDstPk<IR::U32, true>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_SUB_I16(const GcnInst& inst) {
    const auto src0 = GetSrcPk<IR::U32, true>(inst.src[0]);
    const auto src1 = GetSrcPk<IR::U32, true>(inst.src[1]);

    const auto result_lo = ir.ISub(src0.first, src1.first);
    const auto result_hi = ir.ISub(src0.second, src1.second);

    SetDstPk<IR::U32, true>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_LSHLREV_B16(const GcnInst& inst) {
    const auto shift = GetSrcPk<IR::U32>(inst.src[0]);
    const auto src = GetSrcPk<IR::U32>(inst.src[1]);

    const auto result_lo = ir.ShiftLeftLogical(src.first, shift.first);
    const auto result_hi = ir.ShiftLeftLogical(src.second, shift.second);

    SetDstPk<IR::U32, false>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_LSHRREV_B16(const GcnInst& inst) {
    const auto shift = GetSrcPk<IR::U32>(inst.src[0]);
    const auto src = GetSrcPk<IR::U32>(inst.src[1]);

    const auto result_lo = ir.ShiftRightLogical(src.first, shift.first);
    const auto result_hi = ir.ShiftRightLogical(src.second, shift.second);

    SetDstPk<IR::U32, false>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_MAD_U16(const GcnInst& inst) {
    const auto src0 = GetSrcPk<IR::U32>(inst.src[0]);
    const auto src1 = GetSrcPk<IR::U32>(inst.src[1]);
    const auto src2 = GetSrcPk<IR::U32>(inst.src[2]);

    const auto result_lo = ir.IAdd(ir.IMul(src0.first, src1.first), src2.first);
    const auto result_hi = ir.IAdd(ir.IMul(src0.second, src1.second), src2.second);

    SetDstPk<IR::U32, false>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_ADD_U16(const GcnInst& inst) {
    const auto src0 = GetSrcPk<IR::U32>(inst.src[0]);
    const auto src1 = GetSrcPk<IR::U32>(inst.src[1]);

    const auto result_lo = ir.IAdd(src0.first, src1.first);
    const auto result_hi = ir.IAdd(src0.second, src1.second);

    SetDstPk<IR::U32, false>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_SUB_U16(const GcnInst& inst) {
    const auto src0 = GetSrcPk<IR::U32>(inst.src[0]);
    const auto src1 = GetSrcPk<IR::U32>(inst.src[1]);

    const auto result_lo = ir.ISub(src0.first, src1.first);
    const auto result_hi = ir.ISub(src0.second, src1.second);

    SetDstPk<IR::U32, false>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_MAX_U16(const GcnInst& inst) {
    const auto src0 = GetSrcPk<IR::U32>(inst.src[0]);
    const auto src1 = GetSrcPk<IR::U32>(inst.src[1]);

    const auto result_lo = ir.UMax(src0.first, src1.first);
    const auto result_hi = ir.UMax(src0.second, src1.second);

    SetDstPk<IR::U32, false>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_MIN_U16(const GcnInst& inst) {
    const auto src0 = GetSrcPk<IR::U32>(inst.src[0]);
    const auto src1 = GetSrcPk<IR::U32>(inst.src[1]);

    const auto result_lo = ir.UMin(src0.first, src1.first);
    const auto result_hi = ir.UMin(src0.second, src1.second);

    SetDstPk<IR::U32, false>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_FMA_F16(const GcnInst& inst) {
    const auto src0 = GetSrcPk<IR::F32>(inst.src[0]);
    const auto src1 = GetSrcPk<IR::F32>(inst.src[1]);
    const auto src2 = GetSrcPk<IR::F32>(inst.src[2]);

    const auto result_lo = ir.FPFma(src0.first, src1.first, src2.first);
    const auto result_hi = ir.FPFma(src0.second, src1.second, src2.second);

    SetDstPk<IR::F32>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_ADD_F16(const GcnInst& inst) {
    const auto src0 = GetSrcPk<IR::F32>(inst.src[0]);
    const auto src1 = GetSrcPk<IR::F32>(inst.src[1]);

    const auto result_lo = ir.FPAdd(src0.first, src1.first);
    const auto result_hi = ir.FPAdd(src0.second, src1.second);

    SetDstPk<IR::F32>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_MUL_F16(const GcnInst& inst) {
    const auto src0 = GetSrcPk<IR::F32>(inst.src[0]);
    const auto src1 = GetSrcPk<IR::F32>(inst.src[1]);

    const auto result_lo = ir.FPMul(src0.first, src1.first);
    const auto result_hi = ir.FPMul(src0.second, src1.second);

    SetDstPk<IR::F32>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_MIN_F16(const GcnInst& inst) {
    const auto src0 = GetSrcPk<IR::F32>(inst.src[0]);
    const auto src1 = GetSrcPk<IR::F32>(inst.src[1]);

    const auto result_lo = ir.FPMin(src0.first, src1.first);
    const auto result_hi = ir.FPMin(src0.second, src1.second);

    SetDstPk<IR::F32>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_MAX_F16(const GcnInst& inst) {
    const auto src0 = GetSrcPk<IR::F32>(inst.src[0]);
    const auto src1 = GetSrcPk<IR::F32>(inst.src[1]);

    const auto result_lo = ir.FPMax(src0.first, src1.first);
    const auto result_hi = ir.FPMax(src0.second, src1.second);

    SetDstPk<IR::F32>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_LSHL_OR_B32(const GcnInst& inst) {
    const auto src0 = GetSrc<IR::U32>(inst.src[0]);
    const auto src1 = GetSrc<IR::U32>(inst.src[1]);
    const auto src2 = GetSrc<IR::U32>(inst.src[2]);

    const auto shift = ir.BitwiseAnd(src1, ir.Imm32(0x1F));

    const auto result = ir.BitwiseOr(ir.ShiftLeftLogical(src0, shift), src2);

    SetDst(inst.dst[0], result);
}

void Translator::V_AND_OR_B32(const GcnInst& inst) {
    const auto src0 = GetSrc<IR::U32>(inst.src[0]);
    const auto src1 = GetSrc<IR::U32>(inst.src[1]);
    const auto src2 = GetSrc<IR::U32>(inst.src[2]);

    const auto result = ir.BitwiseOr(ir.BitwiseAnd(src0, src1), src2);

    SetDst(inst.dst[0], result);
}

void Translator::V_OR3_B32(const GcnInst& inst) {
    const auto src0 = GetSrc<IR::U32>(inst.src[0]);
    const auto src1 = GetSrc<IR::U32>(inst.src[1]);
    const auto src2 = GetSrc<IR::U32>(inst.src[2]);

    const auto result = ir.BitwiseOr(ir.BitwiseOr(src0, src1), src2);

    SetDst(inst.dst[0], result);
}

void Translator::V_MAD_MIX_F32(const GcnInst& inst) {
    const auto src0 = GetSrcMix(inst.src[0]);
    const auto src1 = GetSrcMix(inst.src[1]);
    const auto src2 = GetSrcMix(inst.src[2]);

    const IR::F32 result = ir.FPAdd(ir.FPMul(src0, src1), src2);

    SetDst(inst.dst[0], result);
}

void Translator::V_MAD_MIXLO_F16(const GcnInst& inst) {
    const auto src0 = GetSrcMix(inst.src[0]);
    const auto src1 = GetSrcMix(inst.src[1]);
    const auto src2 = GetSrcMix(inst.src[2]);

    const IR::F32 result = ir.FPAdd(ir.FPMul(src0, src1), src2);
    const IR::F16 result_f16 = ir.FPConvert(16, result);
    const IR::U16 result_f16_u16 = ir.BitCast<IR::U16, IR::F16>(result_f16);

    const IR::U32 old_value{GetSrc(inst.dst[0])};
    const IR::U32 new_value{
        ir.BitFieldInsert(old_value, ir.UConvert(32, result_f16_u16), ir.Imm32(0U), ir.Imm32(16U))};
    SetDst(inst.dst[0], new_value);
}

void Translator::V_MAD_MIXHI_F16(const GcnInst& inst) {
    const auto src0 = GetSrcMix(inst.src[0]);
    const auto src1 = GetSrcMix(inst.src[1]);
    const auto src2 = GetSrcMix(inst.src[2]);

    const IR::F32 result = ir.FPAdd(ir.FPMul(src0, src1), src2);
    const IR::F16 result_f16 = ir.FPConvert(16, result);
    const IR::U16 result_f16_u16 = ir.BitCast<IR::U16, IR::F16>(result_f16);

    const IR::U32 old_value{GetSrc(inst.dst[0])};
    const IR::U32 new_value{ir.BitFieldInsert(old_value, ir.UConvert(32, result_f16_u16),
                                              ir.Imm32(16U), ir.Imm32(16U))};
    SetDst(inst.dst[0], new_value);
}

IR::U64 Translator::ReadVccMask() {
    return ir.PackUint2x32(ir.CompositeConstruct(ir.GetVccLo(), ir.GetVccHi()));
}

IR::U32 Translator::GetCarryIn(const GcnInst& inst) {
    IR::U64 carry;
    if (inst.src_count == 3) { // VOP3
        carry = GetSrc64(inst.src[2]);
    } else { // VOP2
        carry = ReadVccMask();
    }

    return IR::U32{ir.Select(ir.InverseBallot(carry), ir.Imm32(1), ir.Imm32(0))};
}

void Translator::SetCarryOut(const GcnInst& inst, const IR::U1& carry) {
    const auto mask = ir.Ballot(ir.LogicalAnd(ir.GetExec(), carry));
    if (inst.dst_count == 2) { // VOP3
        SetDst64(inst.dst[1], mask);
    } else { // VOP2
        const auto unpacked = ir.UnpackUint2x32(mask);
        const IR::U32 lo{ir.CompositeExtract(unpacked, 0U)};
        const IR::U32 hi{ir.CompositeExtract(unpacked, 1U)};
        ir.SetVccLo(lo);
        ir.SetVccHi(hi);
    }
}

IR::F32 Translator::LegacyMul(const IR::F32& a, const IR::F32& b) {
    // DX9 rules, 0.0 * x = 0.0
    const IR::F32 zero{ir.Imm32(0.0f)};
    const IR::U1 either_zero{ir.LogicalOr(ir.FPEqual(a, zero), ir.FPEqual(b, zero))};
    return IR::F32{ir.Select(either_zero, zero, ir.FPMul(a, b))};
}

} // namespace Shader::Gcn
