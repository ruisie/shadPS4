// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <limits>
#include "shader_recompiler/frontend/opcodes.h"
#include "shader_recompiler/frontend/translate/translate.h"
#include "shader_recompiler/ir/attribute.h"
#include "shader_recompiler/profile.h"

namespace Shader::Gcn {

namespace {

std::pair<u32, u32> SdwaField(SdwaSelector sel) {
    const u32 n = static_cast<u32>(sel);
    if (n < 4) {
        return {8, n * 8};
    }
    if (n < 6) {
        return {16, (n - 4) * 16};
    }
    return {32, 0};
}

bool IsModifierFloat32(Opcode op) {
    switch (op) {
    case Opcode::V_ADD_F32:
    case Opcode::V_SUB_F32:
    case Opcode::V_SUBREV_F32:
    case Opcode::V_MUL_F32:
    case Opcode::V_MIN_F32:
    case Opcode::V_MAX_F32:
        return true;
    default:
        return false;
    }
}

} // namespace

void Translator::EmitVectorAlu(const GcnInst& inst) {
    const auto& src = inst.src[0];
    const auto& dst = inst.dst[0];
    if (src.dpp || src.sdwa) {
        const bool dpp = src.dpp.has_value();
        const bool unary = inst.encoding == InstEncoding::VOP1;
        const bool floating = IsModifierFloat32(inst.opcode);
        const auto valid_source = [&](const InstOperand& op) {
            if (op.field != OperandField::VectorGPR && op.field != OperandField::ScalarGPR) {
                return false;
            }
            if (op.input_modifier.neg_hi ||
                (!floating && (op.input_modifier.abs || op.input_modifier.neg))) {
                return false;
            }
            if (dpp) {
                return !op.input_modifier.sext;
            }
            return op.sdwa_sel != SdwaSelector::Invalid &&
                   (!floating || (op.sdwa_sel == SdwaSelector::Dword && !op.input_modifier.sext));
        };
        // Comparisons use the same selected operands, but write a scalar
        // wave mask rather than a VGPR. Handle them before the ALU path.
        if (!dpp && inst.encoding == InstEncoding::VOPC) {
            const u32 op = static_cast<u32>(inst.opcode);
            const bool integer = (op >= static_cast<u32>(Opcode::V_CMP_F_I32) &&
                                  op <= static_cast<u32>(Opcode::V_CMP_TRU_I32)) ||
                                 (op >= static_cast<u32>(Opcode::V_CMPX_F_I32) &&
                                  op <= static_cast<u32>(Opcode::V_CMPX_TRU_I32)) ||
                                 (op >= static_cast<u32>(Opcode::V_CMP_F_U32) &&
                                  op <= static_cast<u32>(Opcode::V_CMP_TRU_U32)) ||
                                 (op >= static_cast<u32>(Opcode::V_CMPX_F_U32) &&
                                  op <= static_cast<u32>(Opcode::V_CMPX_TRU_U32));
            const bool fp32 = op >= static_cast<u32>(Opcode::V_CMP_F_F32) &&
                              op <= static_cast<u32>(Opcode::V_CMPX_TRU_F32);
            const auto valid_compare_src = [&](const InstOperand& operand) {
                if (operand.field != OperandField::VectorGPR &&
                    operand.field != OperandField::ScalarGPR) {
                    return false;
                }
                return !operand.input_modifier.neg_hi &&
                    (integer ? (operand.sdwa_sel != SdwaSelector::Invalid &&
                                !operand.input_modifier.abs && !operand.input_modifier.neg)
                             : (fp32 && operand.sdwa_sel == SdwaSelector::Dword &&
                                !operand.input_modifier.sext));
            };
            const auto& mask_dst = inst.dst[1];
            if ((!integer && !fp32) || !valid_compare_src(src) ||
                !valid_compare_src(inst.src[1]) ||
                (mask_dst.field != OperandField::VccLo &&
                 (mask_dst.field != OperandField::ScalarGPR || (mask_dst.code & 1u) != 0))) {
                return LogMissingOpcode(inst);
            }
            if (integer) {
                constexpr std::array conditions{ConditionOp::F, ConditionOp::LT, ConditionOp::EQ,
                    ConditionOp::LE, ConditionOp::GT, ConditionOp::LG, ConditionOp::GE,
                    ConditionOp::TRU};
                const u32 predicate = op - static_cast<u32>(OpcodeMap::OP_MAP_VOPC);
                return V_CMP_U32(conditions[predicate & 7u],
                                 op < static_cast<u32>(Opcode::V_CMP_F_U32),
                                 (predicate & 16u) != 0, inst);
            }
            auto plain = inst;
            plain.src[0].sdwa = false;
            plain.src[0].sdwa_sel = SdwaSelector::Invalid;
            plain.src[1].sdwa_sel = SdwaSelector::Invalid;
            return EmitVectorAlu(plain);
        }
        if ((!unary && inst.encoding != InstEncoding::VOP2) ||
            dst.field != OperandField::VectorGPR || !valid_source(src) ||
            (!unary && !valid_source(inst.src[1])) ||
            (!dpp && (dst.sdwa_sel == SdwaSelector::Invalid ||
                      dst.sdwa_dst == SdwaDstUnused::Invalid)) ||
            (floating && !dpp && dst.sdwa_sel != SdwaSelector::Dword) ||
            (!floating && (dst.output_modifier.clamp || dst.output_modifier.multiplier != 0.f))) {
            return LogMissingOpcode(inst);
        }

        const auto read = [&](const InstOperand& operand) -> IR::U32 {
            auto raw = operand;
            raw.input_modifier = {};
            raw.dpp.reset();
            raw.sdwa_sel = SdwaSelector::Invalid;
            const IR::U32 bits = GetSrc(raw);
            if (dpp) {
                return bits;
            }
            const auto [width, offset] = SdwaField(operand.sdwa_sel);
            return width == 32 ? bits : IR::U32{ir.BitFieldExtract(
                bits, ir.Imm32(offset), ir.Imm32(width), operand.input_modifier.sext)};
        };

        IR::U32 a = read(src);
        const IR::U32 b = unary ? ir.Imm32(0u) : read(inst.src[1]);
        IR::U1 write = ir.GetExec();
        if (dpp) {
            const auto& ctrl = *src.dpp;
            // Fetch-inactive requires retaining source values across EXEC
            // boundaries, which native graphics subgroups cannot guarantee.
            if (ctrl.fetch_inactive || ctrl.op == DppCtrl::Invalid) {
                return LogMissingOpcode(inst);
            }
            const bool crosses_half_wave =
                ctrl.op == DppCtrl::DppWaveShl || ctrl.op == DppCtrl::DppWaveRol ||
                ctrl.op == DppCtrl::DppWaveShr || ctrl.op == DppCtrl::DppWaveRor ||
                ctrl.op == DppCtrl::DppRowBroadcast15 || ctrl.op == DppCtrl::DppRowBroadcast31;
            if (crosses_half_wave && info.hw_stage != HwStage::Compute &&
                profile.subgroup_size != 64) {
                return LogMissingOpcode(inst);
            }
            const IR::U32 lane = ir.LaneId();
            const IR::U32 local = ir.BitwiseAnd(lane, ir.Imm32(15u));
            const IR::U32 row = ir.BitwiseAnd(lane, ir.Imm32(~15u));
            const IR::U32 row_id = ir.ShiftRightLogical(lane, ir.Imm32(4u));
            const IR::U32 bank_id = ir.ShiftRightLogical(local, ir.Imm32(2u));
            const auto enabled = [&](u32 mask, const IR::U32& index) {
                return ir.INotEqual(ir.BitwiseAnd(ir.ShiftRightLogical(ir.Imm32(mask), index),
                                                ir.Imm32(1u)), ir.Imm32(0u));
            };
            write = ir.LogicalAnd(write, ir.LogicalAnd(enabled(ctrl.row_mask, row_id),
                                                      enabled(ctrl.bank_mask, bank_id)));
            IR::U32 target = lane;
            IR::U1 in_bounds = ir.Imm1(true);
            switch (ctrl.op) {
            case DppCtrl::DppQuadPerm: {
                const auto shift = ir.ShiftLeftLogical(ir.BitwiseAnd(lane, ir.Imm32(3u)),
                                                       ir.Imm32(1u));
                const auto index = ir.BitFieldExtract(ir.Imm32(ctrl.value), shift, ir.Imm32(2u));
                target = ir.BitwiseOr(ir.BitwiseAnd(lane, ir.Imm32(~3u)), index);
                break;
            }
            case DppCtrl::DppRowShl:
                target = ir.IAdd(lane, ir.Imm32(ctrl.value));
                in_bounds = ir.ILessThan(ir.IAdd(local, ir.Imm32(ctrl.value)), ir.Imm32(16u), false);
                break;
            case DppCtrl::DppRowShr:
                target = ir.ISub(lane, ir.Imm32(ctrl.value));
                in_bounds = ir.IGreaterThanEqual(local, ir.Imm32(ctrl.value), false);
                break;
            case DppCtrl::DppRowRor:
                target = ir.BitwiseOr(row, ir.BitwiseAnd(ir.IAdd(local,
                    ir.Imm32(16u - ctrl.value)), ir.Imm32(15u)));
                break;
            case DppCtrl::DppWaveShl:
                target = ir.IAdd(lane, ir.Imm32(1u));
                in_bounds = ir.ILessThan(lane, ir.Imm32(63u), false);
                break;
            case DppCtrl::DppWaveRol:
                target = ir.BitwiseAnd(ir.IAdd(lane, ir.Imm32(1u)), ir.Imm32(63u));
                break;
            case DppCtrl::DppWaveShr:
                target = ir.ISub(lane, ir.Imm32(1u));
                in_bounds = ir.INotEqual(lane, ir.Imm32(0u));
                break;
            case DppCtrl::DppWaveRor:
                target = ir.BitwiseAnd(ir.IAdd(lane, ir.Imm32(63u)), ir.Imm32(63u));
                break;
            case DppCtrl::DppRowBroadcast15:
                target = ir.ISub(row, ir.Imm32(1u));
                in_bounds = ir.INotEqual(row, ir.Imm32(0u));
                break;
            case DppCtrl::DppRowBroadcast31:
                target = ir.Imm32(31u);
                in_bounds = ir.IGreaterThanEqual(lane, ir.Imm32(32u), false);
                break;
            case DppCtrl::DppRowMirror:
                target = ir.BitwiseXor(lane, ir.Imm32(15u));
                break;
            case DppCtrl::DppRowHalfMirror:
                target = ir.BitwiseXor(lane, ir.Imm32(7u));
                break;
            default:
                return LogMissingOpcode(inst);
            }
            // Invalid or inactive source lanes are never used as shuffle
            // indices. A bound-controlled operation reads zero; otherwise
            // it preserves the original destination.
            const IR::U32 safe{ir.Select(in_bounds, target, lane)};
            const bool quad_local = ctrl.op == DppCtrl::DppQuadPerm;
            const auto source_exec = IR::U32{ir.Select(ir.GetExec(), ir.Imm32(1), ir.Imm32(0))};
            const auto source_lane = quad_local ? IR::U32{ir.BitwiseAnd(safe, ir.Imm32(3))} : safe;
            const auto selected_exec = quad_local ? ir.QuadBroadcast(source_exec, source_lane)
                                                  : ir.Shuffle(source_exec, source_lane);
            const auto available = ir.LogicalAnd(in_bounds,
                ir.INotEqual(selected_exec, ir.Imm32(0)));
            const IR::U32 read_lane{ir.Select(available, safe, lane)};
            const IR::U32 shuffled = quad_local
                ? ir.QuadBroadcast(a, IR::U32{ir.BitwiseAnd(read_lane, ir.Imm32(3))})
                : ir.Shuffle(a, read_lane);
            a = IR::U32{ir.Select(available, shuffled, ir.Imm32(0u))};
            if (!ctrl.bc) {
                write = ir.LogicalAnd(write, available);
            }
        }

        const auto shift = [&](const IR::U32& v) -> IR::U32 {
            return IR::U32{ir.BitwiseAnd(v, ir.Imm32(31u))};
        };
        IR::U32 result;
        if (floating) {
            const auto to_float = [&](const IR::U32& v, const InstOperand& operand) {
                IR::F32 f = ir.BitCast<IR::F32>(v);
                if (operand.input_modifier.abs) {
                    f = ir.FPAbs(f);
                }
                if (operand.input_modifier.neg) {
                    f = ir.FPNeg(f);
                }
                return f;
            };
            const auto x = to_float(a, src);
            const auto y = to_float(b, inst.src[1]);
            IR::F32 f;
            switch (inst.opcode) {
            case Opcode::V_ADD_F32: f = ir.FPAdd(x, y); break;
            case Opcode::V_SUB_F32: f = ir.FPSub(x, y); break;
            case Opcode::V_SUBREV_F32: f = ir.FPSub(y, x); break;
            case Opcode::V_MUL_F32: f = ir.FPMul(x, y); break;
            case Opcode::V_MIN_F32: f = ir.FPMin(x, y); break;
            case Opcode::V_MAX_F32: f = ir.FPMax(x, y); break;
            default: return LogMissingOpcode(inst);
            }
            if (dst.output_modifier.multiplier != 0.f) {
                f = ir.FPMul(f, ir.Imm32(dst.output_modifier.multiplier));
            }
            if (dst.output_modifier.clamp) {
                f = runtime_info.props.dx10_clamp ? ir.FPSaturate(f) :
                    ir.FPClamp(f, ir.Imm32(0.f), ir.Imm32(1.f));
            }
            result = ir.BitCast<IR::U32>(f);
        } else {
            switch (inst.opcode) {
            case Opcode::V_MOV_B32: result = a; break;
            case Opcode::V_NOT_B32: result = ir.BitwiseNot(a); break;
            case Opcode::V_AND_B32: result = ir.BitwiseAnd(a, b); break;
            case Opcode::V_OR_B32: result = ir.BitwiseOr(a, b); break;
            case Opcode::V_XOR_B32: result = ir.BitwiseXor(a, b); break;
            case Opcode::V_LSHL_B32: result = ir.ShiftLeftLogical(a, shift(b)); break;
            case Opcode::V_LSHLREV_B32: result = ir.ShiftLeftLogical(b, shift(a)); break;
            case Opcode::V_LSHR_B32: result = ir.ShiftRightLogical(a, shift(b)); break;
            case Opcode::V_LSHRREV_B32: result = ir.ShiftRightLogical(b, shift(a)); break;
            case Opcode::V_ASHR_I32: result = ir.ShiftRightArithmetic(a, shift(b)); break;
            case Opcode::V_ASHRREV_I32: result = ir.ShiftRightArithmetic(b, shift(a)); break;
            case Opcode::V_MIN_I32:
            case Opcode::V_MIN_U32: result = ir.IMin(a, b, inst.opcode == Opcode::V_MIN_I32); break;
            case Opcode::V_MAX_I32:
            case Opcode::V_MAX_U32: result = ir.IMax(a, b, inst.opcode == Opcode::V_MAX_I32); break;
            case Opcode::V_BFREV_B32: result = ir.BitReverse(a); break;
            case Opcode::V_FFBL_B32: result = ir.FindILsb(a); break;
            case Opcode::V_FFBH_U32:
            case Opcode::V_FFBH_I32: {
                const auto msb = inst.opcode == Opcode::V_FFBH_I32 ? ir.FindSMsb(a) : ir.FindUMsb(a);
                result = IR::U32{ir.Select(ir.INotEqual(msb, ir.Imm32(~0u)),
                                          ir.ISub(ir.Imm32(31u), msb), ir.Imm32(~0u))};
                break;
            }
            case Opcode::V_BCNT_U32_B32: result = ir.IAdd(ir.BitCount(a), b); break;
            case Opcode::V_MBCNT_LO_U32_B32:
            case Opcode::V_MBCNT_HI_U32_B32:
                result = ir.MaskedBitCount(a, b, inst.opcode == Opcode::V_MBCNT_HI_U32_B32); break;
            case Opcode::V_BFM_B32:
                result = ir.ShiftLeftLogical(ir.ISub(ir.ShiftLeftLogical(ir.Imm32(1u), shift(a)),
                                                   ir.Imm32(1u)), shift(b)); break;
            case Opcode::V_MUL_I32_I24:
            case Opcode::V_MUL_U32_U24: {
                const bool sign = inst.opcode == Opcode::V_MUL_I32_I24;
                result = ir.IMul(ir.BitFieldExtract(a, ir.Imm32(0u), ir.Imm32(24u), sign),
                                 ir.BitFieldExtract(b, ir.Imm32(0u), ir.Imm32(24u), sign));
                break;
            }
            case Opcode::V_CNDMASK_B32: {
                const auto mask = ir.PackUint2x32(ir.CompositeConstruct(ir.GetVccLo(), ir.GetVccHi()));
                result = IR::U32{ir.Select(ir.InverseBallot(mask), b, a)};
                break;
            }
            default: return LogMissingOpcode(inst);
            }
        }

        const IR::VectorReg reg{dst.code};
        const IR::U32 old = ir.GetVectorReg(reg);
        if (!dpp) {
            const auto [width, offset] = SdwaField(dst.sdwa_sel);
            if (width != 32) {
                if (dst.sdwa_dst == SdwaDstUnused::Preserve) {
                    result = IR::U32{ir.BitFieldInsert(old, result, ir.Imm32(offset), ir.Imm32(width))};
                } else {
                    result = ir.ShiftLeftLogical(ir.BitFieldExtract(result, ir.Imm32(0u),
                        ir.Imm32(width), dst.sdwa_dst == SdwaDstUnused::Sext), ir.Imm32(offset));
                }
            }
        }
        ir.SetVectorReg(reg, IR::U32{ir.Select(write, result, old)});
        return;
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
    case Opcode::V_MUL_I32_I24:
        return V_MUL_I32_I24(inst, true);
    case Opcode::V_MUL_U32_U24:
        return V_MUL_I32_I24(inst, false);
    case Opcode::V_MUL_HI_I32_I24:
    case Opcode::V_MUL_HI_U32_U24: {
        const bool sign = inst.opcode == Opcode::V_MUL_HI_I32_I24;
        const auto a = ir.BitFieldExtract(GetSrc(inst.src[0]), ir.Imm32(0), ir.Imm32(24), sign);
        const auto b = ir.BitFieldExtract(GetSrc(inst.src[1]), ir.Imm32(0), ir.Imm32(24), sign);
        return SetDst(inst.dst[0], ir.IMulHi(a, b, sign));
    }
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
    case Opcode::V_LDEXP_F64:
        return SetDst64(inst.dst[0], ir.FPLdexp(GetSrc64<IR::F64>(inst.src[0]), GetSrc(inst.src[1])));
    case Opcode::V_LDEXP_F16:
        return SetDst16(inst.dst[0], ir.FPLdexp(GetSrc16<IR::F32>(inst.src[0]),
                                               GetSrc16<IR::U32, true>(inst.src[1])));
    case Opcode::V_RCP_F16:
        return SetDst16(inst.dst[0], ir.FPRecip(GetSrc16<IR::F32>(inst.src[0])));
    case Opcode::V_SQRT_F16:
        return SetDst16(inst.dst[0], ir.FPSqrt(GetSrc16<IR::F32>(inst.src[0])));
    case Opcode::V_ADD_NC_U16:
        return SetDst16<false>(inst.dst[0], ir.IAdd(GetSrc16<IR::U32>(inst.src[0]),
                                                    GetSrc16<IR::U32>(inst.src[1])));
    case Opcode::V_ADD_NC_I16:
        return SetDst16<true>(inst.dst[0], ir.IAdd(GetSrc16<IR::U32, true>(inst.src[0]),
                                                   GetSrc16<IR::U32, true>(inst.src[1])));
    case Opcode::V_SUB_NC_I16:
        return SetDst16<true>(inst.dst[0], ir.ISub(GetSrc16<IR::U32, true>(inst.src[0]),
                                                   GetSrc16<IR::U32, true>(inst.src[1])));
    case Opcode::V_MAD_I16: {
        const auto a = GetSrc16<IR::U32, true>(inst.src[0]);
        const auto b = GetSrc16<IR::U32, true>(inst.src[1]);
        const auto c = GetSrc16<IR::U32, true>(inst.src[2]);
        return SetDst16<true>(inst.dst[0], ir.IAdd(ir.IMul(a, b), c));
    }
    case Opcode::V_MAD_F16: {
        const auto a = GetSrc16<IR::F32>(inst.src[0]);
        const auto b = GetSrc16<IR::F32>(inst.src[1]);
        const auto c = GetSrc16<IR::F32>(inst.src[2]);
        return SetDst16(inst.dst[0], ir.FPAdd(ir.FPMul(a, b), c));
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

        // VOP1
    case Opcode::V_MOV_B32:
        return V_MOV(inst);
    case Opcode::V_READFIRSTLANE_B32:
        return V_READFIRSTLANE_B32(inst);
    case Opcode::V_CVT_I32_F64:
        return V_CVT_I32_F64(inst);
    case Opcode::V_CVT_U32_F64:
        return SetDst(inst.dst[0], ir.ConvertFToU(32, GetSrc64<IR::F64>(inst.src[0])));
    case Opcode::V_CVT_F64_I32:
        return V_CVT_F64_I32(inst);
    case Opcode::V_CVT_F64_U32:
        return V_CVT_F64_U32(inst);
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
        return V_CVT_F32_F64(inst);
    case Opcode::V_CVT_F64_F32:
        return V_CVT_F64_F32(inst);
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
        return V_TRUNC_F64(inst);
    case Opcode::V_FLOOR_F64:
        return V_FLOOR_F64(inst);
    case Opcode::V_CEIL_F64:
        return SetDst64(inst.dst[0], ir.FPCeil(GetSrc64<IR::F64>(inst.src[0])));
    case Opcode::V_RNDNE_F64:
        return SetDst64(inst.dst[0], ir.FPRoundEven(GetSrc64<IR::F64>(inst.src[0])));
    case Opcode::V_RSQ_F64:
        return SetDst64(inst.dst[0], ir.FPRecipSqrt(GetSrc64<IR::F64>(inst.src[0])));
    case Opcode::V_SQRT_F64: {
        const auto src64 = GetSrc64<IR::F64>(inst.src[0]);
        return SetDst64(inst.dst[0], ir.FPSqrt64(src64));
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
        return V_EXP_F32(inst);
    case Opcode::V_LOG_CLAMP_F32:
        return V_LOG_CLAMP_F32(inst);
    case Opcode::V_LOG_F32:
        return V_LOG_F32(inst);
    case Opcode::V_RCP_F32:
        return V_RCP_F32(inst);
    case Opcode::V_RCP_LEGACY_F32:
        return V_RCP_LEGACY_F32(inst);
    case Opcode::V_RCP_F64:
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
        return V_FREXP_EXP_I32_F64(inst);
    case Opcode::V_FREXP_MANT_F64:
        return V_FREXP_MANT_F64(inst);
    case Opcode::V_FRACT_F64:
        return V_FRACT_F64(inst);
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
        // V_CMP_*_F32
    case Opcode::V_CMP_F_F32:
        return V_CMP_F32(ConditionOp::F, true, false, inst);
    case Opcode::V_CMP_LT_F32:
        return V_CMP_F32(ConditionOp::LT, true, false, inst);
    case Opcode::V_CMP_EQ_F32:
        return V_CMP_F32(ConditionOp::EQ, true, false, inst);
    case Opcode::V_CMP_LE_F32:
        return V_CMP_F32(ConditionOp::LE, true, false, inst);
    case Opcode::V_CMP_GT_F32:
        return V_CMP_F32(ConditionOp::GT, true, false, inst);
    case Opcode::V_CMP_LG_F32:
        return V_CMP_F32(ConditionOp::LG, true, false, inst);
    case Opcode::V_CMP_GE_F32:
        return V_CMP_F32(ConditionOp::GE, true, false, inst);
    case Opcode::V_CMP_O_F32:
        return V_CMP_F32(ConditionOp::U, false, false, inst);
    case Opcode::V_CMP_U_F32:
        return V_CMP_F32(ConditionOp::U, true, false, inst);
    case Opcode::V_CMP_NGE_F32:
        return V_CMP_F32(ConditionOp::LT, false, false, inst);
    case Opcode::V_CMP_NLG_F32:
        return V_CMP_F32(ConditionOp::EQ, false, false, inst);
    case Opcode::V_CMP_NGT_F32:
        return V_CMP_F32(ConditionOp::LE, false, false, inst);
    case Opcode::V_CMP_NLE_F32:
        return V_CMP_F32(ConditionOp::GT, false, false, inst);
    case Opcode::V_CMP_NEQ_F32:
        return V_CMP_F32(ConditionOp::LG, false, false, inst);
    case Opcode::V_CMP_NLT_F32:
        return V_CMP_F32(ConditionOp::GE, false, false, inst);
    case Opcode::V_CMP_TRU_F32:
        return V_CMP_F32(ConditionOp::TRU, true, false, inst);

        // V_CMPX_*_F32
    case Opcode::V_CMPX_F_F32:
        return V_CMP_F32(ConditionOp::F, true, true, inst);
    case Opcode::V_CMPX_LT_F32:
        return V_CMP_F32(ConditionOp::LT, true, true, inst);
    case Opcode::V_CMPX_EQ_F32:
        return V_CMP_F32(ConditionOp::EQ, true, true, inst);
    case Opcode::V_CMPX_LE_F32:
        return V_CMP_F32(ConditionOp::LE, true, true, inst);
    case Opcode::V_CMPX_GT_F32:
        return V_CMP_F32(ConditionOp::GT, true, true, inst);
    case Opcode::V_CMPX_LG_F32:
        return V_CMP_F32(ConditionOp::LG, true, true, inst);
    case Opcode::V_CMPX_GE_F32:
        return V_CMP_F32(ConditionOp::GE, true, true, inst);
    case Opcode::V_CMPX_O_F32:
        return V_CMP_F32(ConditionOp::U, false, true, inst);
    case Opcode::V_CMPX_U_F32:
        return V_CMP_F32(ConditionOp::U, true, true, inst);
    case Opcode::V_CMPX_NGE_F32:
        return V_CMP_F32(ConditionOp::LT, false, true, inst);
    case Opcode::V_CMPX_NLG_F32:
        return V_CMP_F32(ConditionOp::EQ, false, true, inst);
    case Opcode::V_CMPX_NGT_F32:
        return V_CMP_F32(ConditionOp::LE, false, true, inst);
    case Opcode::V_CMPX_NLE_F32:
        return V_CMP_F32(ConditionOp::GT, false, true, inst);
    case Opcode::V_CMPX_NEQ_F32:
        return V_CMP_F32(ConditionOp::LG, false, true, inst);
    case Opcode::V_CMPX_NLT_F32:
        return V_CMP_F32(ConditionOp::GE, false, true, inst);
    case Opcode::V_CMPX_TRU_F32:
        return V_CMP_F32(ConditionOp::TRU, true, true, inst);

        // V_CMP_*_F64
    case Opcode::V_CMP_F_F64:
        return V_CMP_F64(ConditionOp::F, true, false, inst);
    case Opcode::V_CMP_LT_F64:
        return V_CMP_F64(ConditionOp::LT, true, false, inst);
    case Opcode::V_CMP_EQ_F64:
        return V_CMP_F64(ConditionOp::EQ, true, false, inst);
    case Opcode::V_CMP_LE_F64:
        return V_CMP_F64(ConditionOp::LE, true, false, inst);
    case Opcode::V_CMP_GT_F64:
        return V_CMP_F64(ConditionOp::GT, true, false, inst);
    case Opcode::V_CMP_LG_F64:
        return V_CMP_F64(ConditionOp::LG, true, false, inst);
    case Opcode::V_CMP_GE_F64:
        return V_CMP_F64(ConditionOp::GE, true, false, inst);
    case Opcode::V_CMP_O_F64:
        return V_CMP_F64(ConditionOp::U, false, false, inst);
    case Opcode::V_CMP_U_F64:
        return V_CMP_F64(ConditionOp::U, true, false, inst);
    case Opcode::V_CMP_NGE_F64:
        return V_CMP_F64(ConditionOp::LT, false, false, inst);
    case Opcode::V_CMP_NLG_F64:
        return V_CMP_F64(ConditionOp::EQ, false, false, inst);
    case Opcode::V_CMP_NGT_F64:
        return V_CMP_F64(ConditionOp::LE, false, false, inst);
    case Opcode::V_CMP_NLE_F64:
        return V_CMP_F64(ConditionOp::GT, false, false, inst);
    case Opcode::V_CMP_NEQ_F64:
        return V_CMP_F64(ConditionOp::LG, false, false, inst);
    case Opcode::V_CMP_NLT_F64:
        return V_CMP_F64(ConditionOp::GE, false, false, inst);
    case Opcode::V_CMP_TRU_F64:
        return V_CMP_F64(ConditionOp::TRU, true, false, inst);

        // V_CMPX_*_F64
    case Opcode::V_CMPX_F_F64:
        return V_CMP_F64(ConditionOp::F, true, true, inst);
    case Opcode::V_CMPX_LT_F64:
        return V_CMP_F64(ConditionOp::LT, true, true, inst);
    case Opcode::V_CMPX_EQ_F64:
        return V_CMP_F64(ConditionOp::EQ, true, true, inst);
    case Opcode::V_CMPX_LE_F64:
        return V_CMP_F64(ConditionOp::LE, true, true, inst);
    case Opcode::V_CMPX_GT_F64:
        return V_CMP_F64(ConditionOp::GT, true, true, inst);
    case Opcode::V_CMPX_LG_F64:
        return V_CMP_F64(ConditionOp::LG, true, true, inst);
    case Opcode::V_CMPX_GE_F64:
        return V_CMP_F64(ConditionOp::GE, true, true, inst);
    case Opcode::V_CMPX_O_F64:
        return V_CMP_F64(ConditionOp::U, false, true, inst);
    case Opcode::V_CMPX_U_F64:
        return V_CMP_F64(ConditionOp::U, true, true, inst);
    case Opcode::V_CMPX_NGE_F64:
        return V_CMP_F64(ConditionOp::LT, false, true, inst);
    case Opcode::V_CMPX_NLG_F64:
        return V_CMP_F64(ConditionOp::EQ, false, true, inst);
    case Opcode::V_CMPX_NGT_F64:
        return V_CMP_F64(ConditionOp::LE, false, true, inst);
    case Opcode::V_CMPX_NLE_F64:
        return V_CMP_F64(ConditionOp::GT, false, true, inst);
    case Opcode::V_CMPX_NEQ_F64:
        return V_CMP_F64(ConditionOp::LG, false, true, inst);
    case Opcode::V_CMPX_NLT_F64:
        return V_CMP_F64(ConditionOp::GE, false, true, inst);
    case Opcode::V_CMPX_TRU_F64:
        return V_CMP_F64(ConditionOp::TRU, true, true, inst);

        // V_CMP_*_I32
    case Opcode::V_CMP_F_I32:
        return V_CMP_U32(ConditionOp::F, true, false, inst);
    case Opcode::V_CMP_LT_I32:
        return V_CMP_U32(ConditionOp::LT, true, false, inst);
    case Opcode::V_CMP_EQ_I32:
        return V_CMP_U32(ConditionOp::EQ, true, false, inst);
    case Opcode::V_CMP_LE_I32:
        return V_CMP_U32(ConditionOp::LE, true, false, inst);
    case Opcode::V_CMP_GT_I32:
        return V_CMP_U32(ConditionOp::GT, true, false, inst);
    case Opcode::V_CMP_LG_I32:
        return V_CMP_U32(ConditionOp::LG, true, false, inst);
    case Opcode::V_CMP_GE_I32:
        return V_CMP_U32(ConditionOp::GE, true, false, inst);
    case Opcode::V_CMP_TRU_I32:
        return V_CMP_U32(ConditionOp::TRU, true, false, inst);

        // V_CMPX_*_I32
    case Opcode::V_CMPX_F_I32:
        return V_CMP_U32(ConditionOp::F, true, true, inst);
    case Opcode::V_CMPX_LT_I32:
        return V_CMP_U32(ConditionOp::LT, true, true, inst);
    case Opcode::V_CMPX_EQ_I32:
        return V_CMP_U32(ConditionOp::EQ, true, true, inst);
    case Opcode::V_CMPX_LE_I32:
        return V_CMP_U32(ConditionOp::LE, true, true, inst);
    case Opcode::V_CMPX_GT_I32:
        return V_CMP_U32(ConditionOp::GT, true, true, inst);
    case Opcode::V_CMPX_LG_I32:
        return V_CMP_U32(ConditionOp::LG, true, true, inst);
    case Opcode::V_CMPX_GE_I32:
        return V_CMP_U32(ConditionOp::GE, true, true, inst);
    case Opcode::V_CMPX_TRU_I32:
        return V_CMP_U32(ConditionOp::TRU, true, true, inst);

        // V_CMP_*_I64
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
    case Opcode::V_CMP_LG_I64:
        return V_CMP_U64(ConditionOp::LG, true, false, inst);
    case Opcode::V_CMP_GE_I64:
        return V_CMP_U64(ConditionOp::GE, true, false, inst);
    case Opcode::V_CMP_TRU_I64:
        return V_CMP_U64(ConditionOp::TRU, true, false, inst);

        // V_CMPX_*_I64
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
    case Opcode::V_CMPX_LG_I64:
        return V_CMP_U64(ConditionOp::LG, true, true, inst);
    case Opcode::V_CMPX_GE_I64:
        return V_CMP_U64(ConditionOp::GE, true, true, inst);
    case Opcode::V_CMPX_TRU_I64:
        return V_CMP_U64(ConditionOp::TRU, true, true, inst);

        // V_CMP_*_U32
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
    case Opcode::V_CMP_LG_U32:
        return V_CMP_U32(ConditionOp::LG, false, false, inst);
    case Opcode::V_CMP_GE_U32:
        return V_CMP_U32(ConditionOp::GE, false, false, inst);
    case Opcode::V_CMP_TRU_U32:
        return V_CMP_U32(ConditionOp::TRU, false, false, inst);

        // V_CMPX_*_U32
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
    case Opcode::V_CMPX_LG_U32:
        return V_CMP_U32(ConditionOp::LG, false, true, inst);
    case Opcode::V_CMPX_GE_U32:
        return V_CMP_U32(ConditionOp::GE, false, true, inst);
    case Opcode::V_CMPX_TRU_U32:
        return V_CMP_U32(ConditionOp::TRU, false, true, inst);

        // V_CMP_*_U64
    case Opcode::V_CMP_F_U64:
        return V_CMP_U64(ConditionOp::F, false, false, inst);
    case Opcode::V_CMP_LT_U64:
        return V_CMP_U64(ConditionOp::LT, false, false, inst);
    case Opcode::V_CMP_EQ_U64:
        return V_CMP_U64(ConditionOp::EQ, false, false, inst);
    case Opcode::V_CMP_LE_U64:
        return V_CMP_U64(ConditionOp::LE, false, false, inst);
    case Opcode::V_CMP_GT_U64:
        return V_CMP_U64(ConditionOp::GT, false, false, inst);
    case Opcode::V_CMP_LG_U64:
        return V_CMP_U64(ConditionOp::LG, false, false, inst);
    case Opcode::V_CMP_GE_U64:
        return V_CMP_U64(ConditionOp::GE, false, false, inst);
    case Opcode::V_CMP_TRU_U64:
        return V_CMP_U64(ConditionOp::TRU, false, false, inst);

        // V_CMPX_*_U64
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

    case Opcode::V_CMP_LT_I16:
    case Opcode::V_CMP_LT_U16:
    case Opcode::V_CMP_EQ_I16:
    case Opcode::V_CMP_EQ_U16:
    case Opcode::V_CMP_LE_I16:
    case Opcode::V_CMP_LE_U16:
    case Opcode::V_CMP_GT_I16:
    case Opcode::V_CMP_GT_U16:
    case Opcode::V_CMP_NE_I16:
    case Opcode::V_CMP_NE_U16:
    case Opcode::V_CMP_GE_I16:
    case Opcode::V_CMP_GE_U16: {
        const auto opcode = static_cast<u32>(inst.opcode);
        const bool sign = opcode < static_cast<u32>(Opcode::V_CMP_LT_U16);
        const auto a = sign ? GetSrc16<IR::U32, true>(inst.src[0]) : GetSrc16<IR::U32>(inst.src[0]);
        const auto b = sign ? GetSrc16<IR::U32, true>(inst.src[1]) : GetSrc16<IR::U32>(inst.src[1]);
        const auto pred = opcode - static_cast<u32>(sign ? Opcode::V_CMP_LT_I16 : Opcode::V_CMP_LT_U16);
        const IR::U1 result = [&] {
            switch (pred) {
            case 0: return ir.ILessThan(a, b, sign);
            case 1: return ir.IEqual(a, b);
            case 2: return ir.ILessThanEqual(a, b, sign);
            case 3: return ir.IGreaterThan(a, b, sign);
            case 4: return ir.INotEqual(a, b);
            default: return ir.IGreaterThanEqual(a, b, sign);
            }
        }();
        return SetDst64(inst.dst[1], ir.Ballot(ir.LogicalAnd(ir.GetExec(), result)));
    }
    case Opcode::V_CMP_F_F16:
    case Opcode::V_CMP_LT_F16:
    case Opcode::V_CMP_EQ_F16:
    case Opcode::V_CMP_LE_F16:
    case Opcode::V_CMP_GT_F16:
    case Opcode::V_CMP_LG_F16:
    case Opcode::V_CMP_GE_F16:
    case Opcode::V_CMP_O_F16: {
        const auto valid = [](const InstOperand& operand) {
            return operand.field == OperandField::ScalarGPR ||
                   operand.field == OperandField::VectorGPR;
        };
        if (!valid(inst.src[0]) || !valid(inst.src[1])) {
            return LogMissingOpcode(inst);
        }
        const auto read_half = [&](const InstOperand& operand) {
            auto raw = operand;
            raw.input_modifier = {};
            const IR::U32 word = GetSrc(raw);
            IR::U32 bits = ir.BitFieldExtract(word, ir.Imm32(operand.op_sel.op_sel ? 16u : 0u),
                                              ir.Imm32(16u));
            if (operand.input_modifier.abs) {
                bits = ir.BitwiseAnd(bits, ir.Imm32(0x7fffu));
            }
            if (operand.input_modifier.neg) {
                bits = ir.BitwiseXor(bits, ir.Imm32(0x8000u));
            }
            // Unpacking to FP32 would otherwise preserve FP16 subnormals even
            // when the guest has selected flush-to-zero for FP16 inputs.
            if (!(static_cast<u32>(runtime_info.props.fp_denorm_mode16_64) & 1u)) {
                const auto exponent = ir.BitwiseAnd(bits, ir.Imm32(0x7c00u));
                bits = IR::U32{ir.Select(ir.IEqual(exponent, ir.Imm32(0u)),
                                        ir.BitwiseAnd(bits, ir.Imm32(0x8000u)), bits)};
            }
            return IR::F32{ir.CompositeExtract(ir.Unpack2x16(AmdGpu::NumberFormat::Float, bits), 0)};
        };
        const auto a = read_half(inst.src[0]);
        const auto b = read_half(inst.src[1]);
        const auto pred = static_cast<u32>(inst.opcode) - static_cast<u32>(Opcode::V_CMP_F_F16);
        const IR::U1 result = [&] {
            switch (pred) {
            case 0: return ir.Imm1(false);
            case 1: return ir.FPLessThan(a, b, true);
            case 2: return ir.FPEqual(a, b, true);
            case 3: return ir.FPLessThanEqual(a, b, true);
            case 4: return ir.FPGreaterThan(a, b, true);
            case 5: return ir.FPNotEqual(a, b, true);
            case 6: return ir.FPGreaterThanEqual(a, b, true);
            default: return ir.LogicalNot(ir.LogicalOr(ir.FPIsNan(a), ir.FPIsNan(b)));
            }
        }();
        return SetDst64(inst.dst[1], ir.Ballot(ir.LogicalAnd(ir.GetExec(), result)));
    }
    case Opcode::V_CMP_CLASS_F32:
    case Opcode::V_CMPX_CLASS_F32:
    case Opcode::V_CMP_CLASS_F64:
    case Opcode::V_CMPX_CLASS_F64:
        return V_CMP_CLASS_F32(inst);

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
    case Opcode::V_FMA_F64:
        return V_FMA_F64(inst);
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
    case Opcode::V_SAD_HI_U8:
    case Opcode::V_SAD_U16:
    case Opcode::V_MSAD_U8:
        return V_PACKED_SAD(inst);
    case Opcode::V_QSAD_PK_U16_U8:
    case Opcode::V_MQSAD_PK_U16_U8:
    case Opcode::V_MQSAD_U32_U8:
        return V_QUAD_SAD(inst);
    case Opcode::V_LERP_U8:
        return V_LERP_U8(inst);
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
        return V_ADD_F64(inst);
    case Opcode::V_ALIGNBIT_B32:
        return V_ALIGNBIT_B32(inst);
    case Opcode::V_ALIGNBYTE_B32:
        return V_ALIGNBYTE_B32(inst);
    case Opcode::V_MUL_F64:
        return V_MUL_F64(inst);
    case Opcode::V_MIN_F64:
        return V_MIN_F64(inst);
    case Opcode::V_MAX_F64:
        return V_MAX_F64(inst);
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
    case Opcode::V_PK_MAD_I16: {
        const auto a = GetSrcPk<IR::U32, true>(inst.src[0]);
        const auto b = GetSrcPk<IR::U32, true>(inst.src[1]);
        const auto c = GetSrcPk<IR::U32, true>(inst.src[2]);
        return SetDstPk<IR::U32, true>(inst.dst[0],
            {ir.IAdd(ir.IMul(a.first, b.first), c.first),
             ir.IAdd(ir.IMul(a.second, b.second), c.second)});
    }
    case Opcode::V_PK_ASHRREV_I16: {
        const auto shift = GetSrcPk<IR::U32>(inst.src[0]);
        const auto src = GetSrcPk<IR::U32, true>(inst.src[1]);
        return SetDstPk<IR::U32, true>(inst.dst[0],
            {ir.ShiftRightArithmetic(src.first, ir.BitwiseAnd(shift.first, ir.Imm32(15u))),
             ir.ShiftRightArithmetic(src.second, ir.BitwiseAnd(shift.second, ir.Imm32(15u)))});
    }
    case Opcode::V_PK_MIN_I16:
    case Opcode::V_PK_MAX_I16: {
        const auto a = GetSrcPk<IR::U32, true>(inst.src[0]);
        const auto b = GetSrcPk<IR::U32, true>(inst.src[1]);
        const bool min = inst.opcode == Opcode::V_PK_MIN_I16;
        return SetDstPk<IR::U32, true>(inst.dst[0],
            {min ? ir.IMin(a.first, b.first, true) : ir.IMax(a.first, b.first, true),
             min ? ir.IMin(a.second, b.second, true) : ir.IMax(a.second, b.second, true)});
    }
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

    default:
        LogMissingOpcode(inst);
    }
}

// VOP2

void Translator::V_CNDMASK_B32(const GcnInst& inst) {
    IR::U64 mask;
    if (inst.src[2].field == OperandField::Undefined) {
        mask = ir.PackUint2x32(ir.CompositeConstruct(ir.GetVccLo(), ir.GetVccHi()));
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

void Translator::V_CVT_PKRTZ_F16_F32(const GcnInst& inst) {
    const auto lo = EncodeHalf(GetSrc<IR::F32>(inst.src[0]), AmdGpu::FpRoundMode::ToZero);
    const auto hi = EncodeHalf(GetSrc<IR::F32>(inst.src[1]), AmdGpu::FpRoundMode::ToZero);
    SetDst(inst.dst[0], ir.BitwiseOr(lo, ir.ShiftLeftLogical(hi, ir.Imm32(16))));
}

void Translator::V_ADD_F16(const GcnInst& inst) {
    const auto src0 = GetSrc16<IR::F32>(inst.src[0]);
    const auto src1 = GetSrc16<IR::F32>(inst.src[1]);

    const auto result = ir.FPAdd(src0, src1);

    SetDst16(inst.dst[0], result);
}

void Translator::V_SUB_F16(const GcnInst& inst) {
    const auto src0 = GetSrc16<IR::F32>(inst.src[0]);
    const auto src1 = GetSrc16<IR::F32>(inst.src[1]);

    const auto result = inst.opcode == Opcode::V_SUBREV_F16 ? ir.FPSub(src1, src0) :
                                                              ir.FPSub(src0, src1);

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
    SetDst(inst.dst[0], EncodeHalf(GetSrc<IR::F32>(inst.src[0])));
}

void Translator::V_CVT_F32_F16(const GcnInst& inst) {
    SetDst(inst.dst[0], DecodeHalf(GetSrc(inst.src[0])));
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
    ASSERT(src0.IsImmediate());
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

    const auto raw_result = ir.BitCast<IR::U32>(IR::F32{result});
    const auto sign_bit = ir.ShiftRightLogical(raw_result, ir.Imm32(31u));
    const auto sign_bit_set = ir.INotEqual(sign_bit, ir.Imm32(0u));
    const IR::F32 inf_result{ir.Select(sign_bit_set, ir.Imm32(-0.0f), ir.Imm32(0.0f))};
    const IR::F32 val{ir.Select(inf, inf_result, result)};

    SetDst(inst.dst[0], val);
}

void Translator::V_RCP_F64(const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    SetDst64(inst.dst[0], ir.FPRecip(src0));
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

void Translator::V_CMP_F32(ConditionOp op, bool ordered, bool set_exec, const GcnInst& inst) {
    const IR::F32 src0{GetSrc<IR::F32>(inst.src[0])};
    const IR::F32 src1{GetSrc<IR::F32>(inst.src[1])};
    const IR::U1 result = [&] {
        switch (op) {
        case ConditionOp::F:
            return ir.Imm1(false);
        case ConditionOp::EQ:
            return ir.FPEqual(src0, src1, ordered);
        case ConditionOp::LG:
            return ir.FPNotEqual(src0, src1, ordered);
        case ConditionOp::GT:
            return ir.FPGreaterThan(src0, src1, ordered);
        case ConditionOp::LT:
            return ir.FPLessThan(src0, src1, ordered);
        case ConditionOp::LE:
            return ir.FPLessThanEqual(src0, src1, ordered);
        case ConditionOp::GE:
            return ir.FPGreaterThanEqual(src0, src1, ordered);
        case ConditionOp::TRU:
            return ir.Imm1(true);
        case ConditionOp::U: {
            const auto unordered = ir.LogicalOr(ir.FPIsNan(src0), ir.FPIsNan(src1));
            return ordered ? unordered : ir.LogicalNot(unordered);
        }
        default:
            UNREACHABLE();
        }
    }();
    // Guest comparison masks contain results from EXEC-active lanes only.
    const IR::U1 masked{ir.LogicalAnd(ir.GetExec(), result)};
    if (set_exec) {
        ir.SetExec(masked);
    }
    SetDst64(inst.dst[1], ir.Ballot(masked));
}

void Translator::V_CMP_F64(ConditionOp op, bool ordered, bool set_exec, const GcnInst& inst) {
    const IR::F64 src0{GetSrc64<IR::F64>(inst.src[0])};
    const IR::F64 src1{GetSrc64<IR::F64>(inst.src[1])};
    const IR::U1 result = [&] {
        switch (op) {
        case ConditionOp::F:
            return ir.Imm1(false);
        case ConditionOp::EQ:
            return ir.FPEqual(src0, src1, ordered);
        case ConditionOp::LG:
            return ir.FPNotEqual(src0, src1, ordered);
        case ConditionOp::GT:
            return ir.FPGreaterThan(src0, src1, ordered);
        case ConditionOp::LT:
            return ir.FPLessThan(src0, src1, ordered);
        case ConditionOp::LE:
            return ir.FPLessThanEqual(src0, src1, ordered);
        case ConditionOp::GE:
            return ir.FPGreaterThanEqual(src0, src1, ordered);
        case ConditionOp::TRU:
            return ir.Imm1(true);
        case ConditionOp::U: {
            const auto unordered = ir.LogicalOr(ir.FPIsNan(src0), ir.FPIsNan(src1));
            return ordered ? unordered : ir.LogicalNot(unordered);
        }
        default:
            UNREACHABLE();
        }
    }();
    // Guest comparison masks contain results from EXEC-active lanes only.
    const IR::U1 masked{ir.LogicalAnd(ir.GetExec(), result)};
    if (set_exec) {
        ir.SetExec(masked);
    }
    SetDst64(inst.dst[1], ir.Ballot(masked));
}

void Translator::V_CMP_U32(ConditionOp op, bool is_signed, bool set_exec, const GcnInst& inst) {
    const auto read = [&](const InstOperand& operand) -> IR::U32 {
        const IR::U32 raw = GetSrc(operand);
        if (operand.sdwa_sel == SdwaSelector::Invalid) {
            return raw;
        }
        const auto [width, offset] = SdwaField(operand.sdwa_sel);
        return width == 32 ? raw : IR::U32{ir.BitFieldExtract(raw, ir.Imm32(offset),
                                                          ir.Imm32(width), operand.input_modifier.sext)};
    };
    const IR::U32 src0 = read(inst.src[0]);
    const IR::U32 src1 = read(inst.src[1]);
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
    // Guest comparison masks contain results from EXEC-active lanes only.
    const IR::U1 masked{ir.LogicalAnd(ir.GetExec(), result)};
    if (set_exec) {
        ir.SetExec(masked);
    }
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
    // Guest comparison masks contain results from EXEC-active lanes only.
    const IR::U1 masked{ir.LogicalAnd(ir.GetExec(), result)};
    if (set_exec) {
        ir.SetExec(masked);
    }
    SetDst64(inst.dst[1], ir.Ballot(masked));
}

void Translator::V_CMP_CLASS_F32(const GcnInst& inst) {
    const bool fp64 = inst.opcode == Opcode::V_CMP_CLASS_F64 ||
                      inst.opcode == Opcode::V_CMPX_CLASS_F64;
    const IR::U32 mask{GetSrc(inst.src[1])};
    // Classify the IEEE-754 representation directly: this preserves signed
    // zero, subnormal values and the distinction between quiet/signaling NaNs.
    IR::U32 bits;
    IR::U32 fraction_lo = ir.Imm32(0);
    if (fp64) {
        // Unpack the raw encoding without depending on host FP64 classification.
        // FP64 literal constants supply the high dword. Other U64 sources
        // already apply abs/neg in GetSrc64; do not apply those twice.
        if (inst.src[0].field == OperandField::LiteralConst) {
            u32 high = inst.src[0].code;
            if (inst.src[0].input_modifier.abs) {
                high &= 0x7fffffffu;
            }
            if (inst.src[0].input_modifier.neg) {
                high ^= 0x80000000u;
            }
            bits = ir.Imm32(high);
        } else {
            const auto pair = ir.UnpackUint2x32(GetSrc64<IR::U64>(inst.src[0]));
            fraction_lo = IR::U32{ir.CompositeExtract(pair, 0)};
            bits = IR::U32{ir.CompositeExtract(pair, 1)};
        }
    } else {
        bits = GetSrc(inst.src[0]);
    }
    const u32 exp_mask = fp64 ? 0x7ff00000u : 0x7f800000u;
    const u32 fraction_mask = fp64 ? 0x000fffffu : 0x007fffffu;
    const u32 quiet_mask = fp64 ? 0x00080000u : 0x00400000u;
    const IR::U1 negative = ir.INotEqual(ir.BitwiseAnd(bits, ir.Imm32(0x80000000u)), ir.Imm32(0));
    const IR::U32 exponent{ir.BitwiseAnd(bits, ir.Imm32(exp_mask))};
    const IR::U32 fraction{ir.BitwiseAnd(bits, ir.Imm32(fraction_mask))};
    const auto exp_zero = ir.IEqual(exponent, ir.Imm32(0));
    const auto exp_max = ir.IEqual(exponent, ir.Imm32(exp_mask));
    const auto frac_zero = ir.IEqual(ir.BitwiseOr(fraction, fraction_lo), ir.Imm32(0));
    const auto quiet = ir.INotEqual(ir.BitwiseAnd(fraction, ir.Imm32(quiet_mask)), ir.Imm32(0));
    const auto signed_class = [&](u32 neg, u32 pos) {
        return IR::U32{ir.Select(negative, ir.Imm32(neg), ir.Imm32(pos))};
    };
    const IR::U32 zero_or_subnormal{
        ir.Select(frac_zero, signed_class(5, 6), signed_class(4, 7))};
    const IR::U32 inf_or_nan{ir.Select(
        frac_zero, signed_class(2, 9), IR::U32{ir.Select(quiet, ir.Imm32(1), ir.Imm32(0))})};
    const IR::U32 finite_class{
        ir.Select(exp_zero, zero_or_subnormal, signed_class(3, 8))};
    const IR::U32 class_index{ir.Select(exp_max, inf_or_nan, finite_class)};
    const auto class_bit = ir.ShiftLeftLogical(ir.Imm32(1), class_index);
    const auto matched = ir.INotEqual(ir.BitwiseAnd(mask, class_bit), ir.Imm32(0));
    const auto active = ir.LogicalAnd(ir.GetExec(), matched);
    if (inst.opcode == Opcode::V_CMPX_CLASS_F32 || inst.opcode == Opcode::V_CMPX_CLASS_F64) {
        ir.SetExec(active);
    }
    SetDst64(inst.dst[1], ir.Ballot(active));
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
    const IR::U32 src0{GetSrc(inst.src[0])};
    IR::U32 src1{GetSrc(inst.src[1])};
    IR::U32 src2{GetSrc(inst.src[2])};
    if (!src1.IsImmediate()) {
        src1 = ir.BitwiseAnd(src1, ir.Imm32(0x1F));
    }
    if (!src2.IsImmediate()) {
        src2 = ir.BitwiseAnd(src2, ir.Imm32(0x1F));
    }
    SetDst(inst.dst[0], ir.BitFieldExtract(src0, src1, src2, is_signed));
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

// Packed SAD operates in an unsigned domain. The accumulation wraps in
// the destination width, not in the width of each source component.
static IR::U32 PackedSad(IR::IREmitter& ir, const IR::U32& lhs,
                         const IR::U32& rhs, u32 width, bool masked) {
    IR::U32 sum = ir.Imm32(0);
    for (u32 shift = 0; shift < 32; shift += width) {
        const IR::U32 a = ir.BitFieldExtract(lhs, ir.Imm32(shift), ir.Imm32(width));
        const IR::U32 b = ir.BitFieldExtract(rhs, ir.Imm32(shift), ir.Imm32(width));
        IR::U32 diff = ir.ISub(ir.IMax(a, b, false), ir.IMin(a, b, false));
        if (masked) {
            diff = IR::U32{ir.Select(ir.IEqual(b, ir.Imm32(0)), ir.Imm32(0), diff)};
        }
        sum = ir.IAdd(sum, diff);
    }
    return sum;
}

void Translator::V_PACKED_SAD(const GcnInst& inst) {
    const IR::U32 lhs = GetSrc(inst.src[0]);
    const IR::U32 rhs = GetSrc(inst.src[1]);
    const IR::U32 accumulator = GetSrc(inst.src[2]);
    const u32 width = inst.opcode == Opcode::V_SAD_U16 ? 16 : 8;
    const bool masked = inst.opcode == Opcode::V_MSAD_U8;
    IR::U32 sum = PackedSad(ir, lhs, rhs, width, masked);
    if (inst.opcode == Opcode::V_SAD_HI_U8) {
        sum = ir.ShiftLeftLogical(sum, ir.Imm32(16));
    }
    SetDst(inst.dst[0], ir.IAdd(accumulator, sum));
}

void Translator::V_QUAD_SAD(const GcnInst& inst) {
    const IR::U64 windows = GetSrc64(inst.src[0]);
    const IR::U32 reference = GetSrc(inst.src[1]);
    const bool wide_accum = inst.opcode == Opcode::V_MQSAD_U32_U8;
    const bool masked = inst.opcode != Opcode::V_QSAD_PK_U16_U8;

    // Capture all accumulator words before modifying an overlapping VGPR
    // destination. The 32-bit variant has four independent accumulators.
    std::array<IR::U32, 4> accumulators{};
    if (wide_accum) {
        if (inst.src[2].field != OperandField::VectorGPR &&
            inst.src[2].field != OperandField::ScalarGPR) {
            LogMissingOpcode(inst);
            return;
        }
        auto src = inst.src[2];
        for (u32 i = 0; i < 4; ++i) {
            src.code = inst.src[2].code + i;
            accumulators[i] = GetSrc(src);
        }
    } else {
        const auto words = ir.UnpackUint2x32(GetSrc64(inst.src[2]));
        for (u32 i = 0; i < 4; ++i) {
            accumulators[i] = ir.BitFieldExtract(
                IR::U32{ir.CompositeExtract(words, i / 2)}, ir.Imm32(16 * (i % 2)),
                ir.Imm32(16));
        }
    }

    std::array<IR::U32, 4> results{};
    for (u32 i = 0; i < 4; ++i) {
        const auto shifted = ir.ShiftRightLogical(windows, ir.Imm64(u64{i * 8}));
        const auto words = ir.UnpackUint2x32(shifted);
        const IR::U32 window{ir.CompositeExtract(words, 0)};
        results[i] = ir.IAdd(accumulators[i], PackedSad(ir, window, reference, 8, masked));
    }

    if (wide_accum) {
        auto dst = inst.dst[0];
        for (u32 i = 0; i < 4; ++i) {
            dst.code = inst.dst[0].code + i;
            SetDst(dst, results[i]);
        }
    } else {
        const auto pack = [&](u32 first) {
            return ir.BitFieldInsert(ir.BitwiseAnd(results[first], ir.Imm32(0xffffu)),
                                     results[first + 1], ir.Imm32(16), ir.Imm32(16));
        };
        SetDst64(inst.dst[0], ir.PackUint2x32(ir.CompositeConstruct(pack(0), pack(2))));
    }
}

void Translator::V_LERP_U8(const GcnInst& inst) {
    const IR::U32 lhs = GetSrc(inst.src[0]);
    const IR::U32 rhs = GetSrc(inst.src[1]);
    const IR::U32 rounding = GetSrc(inst.src[2]);
    IR::U32 result = ir.Imm32(0);
    for (u32 i = 0; i < 4; ++i) {
        const auto shift = ir.Imm32(i * 8);
        const IR::U32 a = ir.BitFieldExtract(lhs, shift, ir.Imm32(8));
        const IR::U32 b = ir.BitFieldExtract(rhs, shift, ir.Imm32(8));
        const IR::U32 round = ir.BitFieldExtract(rounding, shift, ir.Imm32(1));
        const auto average = ir.ShiftRightLogical(ir.IAdd(ir.IAdd(a, b), round), ir.Imm32(1));
        result = ir.BitFieldInsert(result, average, shift, ir.Imm32(8));
    }
    SetDst(inst.dst[0], result);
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
    const IR::Value vec_u32 =
        ir.CompositeConstruct(ir.BitCast<IR::F32>(GetSrc<IR::U32>(inst.src[0])),
                              ir.BitCast<IR::F32>(GetSrc<IR::U32>(inst.src[1])));
    SetDst(inst.dst[0], ir.Pack2x16(AmdGpu::NumberFormat::Uint, vec_u32));
}

void Translator::V_CVT_PK_I16_I32(const GcnInst& inst) {
    const IR::Value vec_u32 =
        ir.CompositeConstruct(ir.BitCast<IR::F32>(GetSrc<IR::U32>(inst.src[0])),
                              ir.BitCast<IR::F32>(GetSrc<IR::U32>(inst.src[1])));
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
        if (!is_signed) {
            return IR::U64{ir.UConvert(64, value)};
        }
        const IR::U32 hi{ir.ShiftRightArithmetic(value, ir.Imm32(31))};
        return ir.PackUint2x32(ir.CompositeConstruct(value, hi));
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

    const auto result_lo = ir.ShiftLeftLogical(src.first, ir.BitwiseAnd(shift.first, ir.Imm32(15u)));
    const auto result_hi = ir.ShiftLeftLogical(src.second, ir.BitwiseAnd(shift.second, ir.Imm32(15u)));

    SetDstPk<IR::U32, false>(inst.dst[0], {result_lo, result_hi});
}

void Translator::V_PK_LSHRREV_B16(const GcnInst& inst) {
    const auto shift = GetSrcPk<IR::U32>(inst.src[0]);
    const auto src = GetSrcPk<IR::U32>(inst.src[1]);

    const auto result_lo = ir.ShiftRightLogical(src.first, ir.BitwiseAnd(shift.first, ir.Imm32(15u)));
    const auto result_hi = ir.ShiftRightLogical(src.second, ir.BitwiseAnd(shift.second, ir.Imm32(15u)));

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

IR::U32 Translator::GetCarryIn(const GcnInst& inst) {
    IR::U64 carry;
    if (inst.src_count == 3) { // VOP3
        carry = GetSrc64(inst.src[2]);
    } else { // VOP2
        carry = ir.PackUint2x32(ir.CompositeConstruct(ir.GetVccLo(), ir.GetVccHi()));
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
