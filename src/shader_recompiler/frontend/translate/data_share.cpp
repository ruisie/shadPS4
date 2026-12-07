// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include "shader_recompiler/frontend/translate/translate.h"
#include "shader_recompiler/ir/reg.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"

namespace Shader::Gcn {

void Translator::EmitDataShare(const GcnInst& inst) {
    switch (inst.opcode) {
        // DS
    case Opcode::DS_NOP:
        return;
    case Opcode::DS_ADD_U32:
        return DS_OP(inst, AtomicOp::Add, false);
    case Opcode::DS_ADD_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Add, false);
    case Opcode::DS_SUB_U32:
        return DS_OP(inst, AtomicOp::Sub, false);
    case Opcode::DS_SUB_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Sub, false);
    case Opcode::DS_RSUB_U32:
        return DS_OP(inst, AtomicOp::Rsub, false);
    case Opcode::DS_RSUB_RTN_U32:
        return DS_OP(inst, AtomicOp::Rsub, true);
    case Opcode::DS_MSKOR_B32:
        return DS_OP(inst, AtomicOp::MaskOr, false);
    case Opcode::DS_MSKOR_RTN_B32:
        return DS_OP(inst, AtomicOp::MaskOr, true);
    case Opcode::DS_RSUB_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Rsub, false);
    case Opcode::DS_RSUB_RTN_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Rsub, true);
    case Opcode::DS_MSKOR_B64:
        return DS_OP<IR::U64>(inst, AtomicOp::MaskOr, false);
    case Opcode::DS_MSKOR_RTN_B64:
        return DS_OP<IR::U64>(inst, AtomicOp::MaskOr, true);
    case Opcode::DS_INC_U32:
        return DS_OP(inst, AtomicOp::Inc, false);
    case Opcode::DS_INC_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Inc, false);
    case Opcode::DS_INC_RTN_U32:
        return DS_OP(inst, AtomicOp::Inc, true);
    case Opcode::DS_INC_RTN_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Inc, true);
    case Opcode::DS_DEC_U32:
        return DS_OP(inst, AtomicOp::Dec, false);
    case Opcode::DS_DEC_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Dec, false);
    case Opcode::DS_DEC_RTN_U32:
        return DS_OP(inst, AtomicOp::Dec, true);
    case Opcode::DS_DEC_RTN_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Dec, true);
    case Opcode::DS_MIN_I32:
        return DS_OP(inst, AtomicOp::Smin, false);
    case Opcode::DS_MIN_I64:
        return DS_OP<IR::U64>(inst, AtomicOp::Smin, false);
    case Opcode::DS_MAX_I32:
        return DS_OP(inst, AtomicOp::Smax, false);
    case Opcode::DS_MAX_I64:
        return DS_OP<IR::U64>(inst, AtomicOp::Smax, false);
    case Opcode::DS_MIN_U32:
        return DS_OP(inst, AtomicOp::Umin, false);
    case Opcode::DS_MIN_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Umin, false);
    case Opcode::DS_MAX_U32:
        return DS_OP(inst, AtomicOp::Umax, false);
    case Opcode::DS_MAX_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Umax, false);
    case Opcode::DS_MAX_F32:
        return DS_OP_F32(inst, AtomicOp::Fmax, false);
    case Opcode::DS_MIN_F32:
        return DS_OP_F32(inst, AtomicOp::Fmin, false);
    case Opcode::DS_MAX_RTN_F32:
        return DS_OP_F32(inst, AtomicOp::Fmax, true);
    case Opcode::DS_MIN_RTN_F32:
        return DS_OP_F32(inst, AtomicOp::Fmin, true);
    case Opcode::DS_WRXCHG_RTN_B32:
        return DS_OP(inst, AtomicOp::Swap, true);
    case Opcode::DS_WRXCHG_RTN_B64:
        return DS_OP<IR::U64>(inst, AtomicOp::Swap, true);
    case Opcode::DS_WRXCHG2_RTN_B32:
        return DS_EXCHANGE_PAIR(inst, false);
    case Opcode::DS_WRXCHG2ST64_RTN_B32:
        return DS_EXCHANGE_PAIR(inst, true);
    case Opcode::DS_WRXCHG2_RTN_B64:
        return DS_EXCHANGE_PAIR<IR::U64>(inst, false);
    case Opcode::DS_WRXCHG2ST64_RTN_B64:
        return DS_EXCHANGE_PAIR<IR::U64>(inst, true);
    case Opcode::DS_AND_B32:
        return DS_OP(inst, AtomicOp::And, false);
    case Opcode::DS_AND_B64:
        return DS_OP<IR::U64>(inst, AtomicOp::And, false);
    case Opcode::DS_OR_B32:
        return DS_OP(inst, AtomicOp::Or, false);
    case Opcode::DS_OR_B64:
        return DS_OP<IR::U64>(inst, AtomicOp::Or, false);
    case Opcode::DS_XOR_B32:
        return DS_OP(inst, AtomicOp::Xor, false);
    case Opcode::DS_XOR_B64:
        return DS_OP<IR::U64>(inst, AtomicOp::Xor, false);
    case Opcode::DS_WRITE_B32:
        return DS_WRITE(32, false, false, false, inst);
    case Opcode::DS_WRITE2_B32:
        return DS_WRITE(32, false, true, false, inst);
    case Opcode::DS_WRITE2ST64_B32:
        return DS_WRITE(32, false, true, true, inst);
    case Opcode::DS_ADD_RTN_U32:
        return DS_OP(inst, AtomicOp::Add, true);
    case Opcode::DS_ADD_RTN_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Add, true);
    case Opcode::DS_SUB_RTN_U32:
        return DS_OP(inst, AtomicOp::Sub, true);
    case Opcode::DS_SUB_RTN_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Sub, true);
    case Opcode::DS_MIN_RTN_I32:
        return DS_OP(inst, AtomicOp::Smin, true);
    case Opcode::DS_MIN_RTN_I64:
        return DS_OP<IR::U64>(inst, AtomicOp::Smin, true);
    case Opcode::DS_MIN_RTN_U32:
        return DS_OP(inst, AtomicOp::Umin, true);
    case Opcode::DS_MIN_RTN_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Umin, true);
    case Opcode::DS_MAX_RTN_I32:
        return DS_OP(inst, AtomicOp::Smax, true);
    case Opcode::DS_MAX_RTN_I64:
        return DS_OP<IR::U64>(inst, AtomicOp::Smax, true);
    case Opcode::DS_MAX_RTN_U32:
        return DS_OP(inst, AtomicOp::Umax, true);
    case Opcode::DS_MAX_RTN_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Umax, true);
    case Opcode::DS_AND_RTN_B32:
        return DS_OP(inst, AtomicOp::And, true);
    case Opcode::DS_AND_RTN_B64:
        return DS_OP<IR::U64>(inst, AtomicOp::And, true);
    case Opcode::DS_OR_RTN_B32:
        return DS_OP(inst, AtomicOp::Or, true);
    case Opcode::DS_OR_RTN_B64:
        return DS_OP<IR::U64>(inst, AtomicOp::Or, true);
    case Opcode::DS_XOR_RTN_B32:
        return DS_OP(inst, AtomicOp::Xor, true);
    case Opcode::DS_XOR_RTN_B64:
        return DS_OP<IR::U64>(inst, AtomicOp::Xor, true);
    case Opcode::DS_CMPST_B32:
        return DS_CMPST(32, false, inst);
    case Opcode::DS_CMPST_RTN_B32:
        return DS_CMPST(32, true, inst);
    case Opcode::DS_CMPST_B64:
        return DS_CMPST(64, false, inst);
    case Opcode::DS_CMPST_RTN_B64:
        return DS_CMPST(64, true, inst);
    case Opcode::DS_SWIZZLE_B32:
        return DS_SWIZZLE_B32(inst);
    case Opcode::DS_READ_B32:
        return DS_READ(32, false, false, false, inst);
    case Opcode::DS_READ2_B32:
        return DS_READ(32, false, true, false, inst);
    case Opcode::DS_READ2ST64_B32:
        return DS_READ(32, false, true, true, inst);
    case Opcode::DS_READ_U8:
        return DS_READ(8, false, false, false, inst);
    case Opcode::DS_READ_I8:
        return DS_READ(8, true, false, false, inst);
    case Opcode::DS_READ_U16:
        return DS_READ(16, false, false, false, inst);
    case Opcode::DS_READ_I16:
        return DS_READ(16, true, false, false, inst);
    case Opcode::DS_READ_B96:
        return DS_READ(96, false, false, false, inst);
    case Opcode::DS_READ_B128:
        return DS_READ(128, false, false, false, inst);
    case Opcode::DS_CONSUME:
        return DS_CONSUME(inst);
    case Opcode::DS_ORDERED_COUNT:
        return DS_ORDERED_COUNT(inst);
    case Opcode::DS_APPEND:
        return DS_APPEND(inst);
    case Opcode::DS_WRITE_B8:
        return DS_WRITE(8, false, false, false, inst);
    case Opcode::DS_WRITE_B16:
        return DS_WRITE(16, false, false, false, inst);
    case Opcode::DS_WRITE_B96:
        return DS_WRITE(96, false, false, false, inst);
    case Opcode::DS_WRITE_B128:
        return DS_WRITE(128, false, false, false, inst);
    case Opcode::DS_WRITE_B64:
        return DS_WRITE(64, false, false, false, inst);
    case Opcode::DS_WRITE2_B64:
        return DS_WRITE(64, false, true, false, inst);
    case Opcode::DS_WRITE2ST64_B64:
        return DS_WRITE(64, false, true, true, inst);
    case Opcode::DS_READ_B64:
        return DS_READ(64, false, false, false, inst);
    case Opcode::DS_READ2_B64:
        return DS_READ(64, false, true, false, inst);
    case Opcode::DS_READ2ST64_B64:
        return DS_READ(64, false, true, true, inst);
    default:
        LogMissingOpcode(inst);
    }
}

// VOP2

void Translator::V_READFIRSTLANE_B32(const GcnInst& inst) {
    const IR::U32 value{GetSrc(inst.src[0])};
    // Keep guest EXEC in the IR through descriptor analysis and wave lowering.
    SetDst(inst.dst[0], ir.ReadFirstLane(value, ir.GetExec()));
}

void Translator::V_READLANE_B32(const GcnInst& inst) {
    ASSERT(inst.src[0].field == OperandField::VectorGPR);
    const IR::U32 value{GetSrc(inst.src[0])};
    const IR::U32 lane{GetSrc(inst.src[1])};
    SetDst(inst.dst[0], ir.ReadLane(value, lane));
}

void Translator::V_WRITELANE_B32(const GcnInst& inst) {
    const IR::VectorReg dst{inst.dst[0].code};
    const IR::U32 value{GetSrc(inst.src[0])};
    const IR::U32 lane{GetSrc(inst.src[1])};
    const IR::U32 old_value{GetSrc(inst.dst[0])};
    ir.SetVectorReg(dst, ir.WriteLane(old_value, value, lane));
}

// DS

template <typename T>
void Translator::DS_OP(const GcnInst& inst, AtomicOp op, bool rtn) {
    const bool is_gds = inst.control.ds.gds;
    const IR::U32 addr{GetSrc(inst.src[0])};
    const T data = [&] {
        if constexpr (std::is_same_v<T, IR::U32>) {
            return GetSrc(inst.src[1]);
        } else {
            return GetSrc64(inst.src[1]);
        }
    }();
    const IR::U32 offset =
        ir.Imm32((u32(inst.control.ds.offset1) << 8u) + u32(inst.control.ds.offset0));
    const IR::U32 addr_offset = ir.IAdd(addr, offset);
    const T original_val = [&] -> T {
        switch (op) {
        case AtomicOp::Swap:
            return ir.SharedAtomicSwap(addr_offset, data, is_gds);
        case AtomicOp::Add:
            return ir.SharedAtomicIAdd(addr_offset, data, is_gds);
        case AtomicOp::Umin:
            return ir.SharedAtomicIMin(addr_offset, data, false, is_gds);
        case AtomicOp::Smin:
            return ir.SharedAtomicIMin(addr_offset, data, true, is_gds);
        case AtomicOp::Umax:
            return ir.SharedAtomicIMax(addr_offset, data, false, is_gds);
        case AtomicOp::Smax:
            return ir.SharedAtomicIMax(addr_offset, data, true, is_gds);
        case AtomicOp::And:
            return ir.SharedAtomicAnd(addr_offset, data, is_gds);
        case AtomicOp::Or:
            return ir.SharedAtomicOr(addr_offset, data, is_gds);
        case AtomicOp::Xor:
            return ir.SharedAtomicXor(addr_offset, data, is_gds);
        case AtomicOp::Sub:
            return ir.SharedAtomicISub(addr_offset, data, is_gds);
        case AtomicOp::Rsub:
            return ir.SharedAtomicRSub(addr_offset, data, is_gds);
        case AtomicOp::MaskOr: {
            const T replacement = [&] {
                if constexpr (std::is_same_v<T, IR::U32>) {
                    return GetSrc(inst.src[2]);
                } else {
                    return GetSrc64(inst.src[2]);
                }
            }();
            return ir.SharedAtomicMaskOr(addr_offset, data, replacement, is_gds);
        }
        case AtomicOp::Inc:
            return ir.SharedAtomicInc<T>(addr_offset, data, is_gds);
        case AtomicOp::Dec:
            return ir.SharedAtomicDec<T>(addr_offset, data, is_gds);
        default:
            UNREACHABLE();
        }
    }();
    if (rtn) {
        if constexpr (std::is_same_v<T, IR::U32>) {
            SetDst(inst.dst[0], original_val);
        } else {
            SetDst64(inst.dst[0], original_val);
        }
    }
}

template <typename T>
void Translator::DS_EXCHANGE_PAIR(const GcnInst& inst, bool stride64) {
    constexpr bool wide = std::is_same_v<T, IR::U64>;
    const bool is_gds = inst.control.ds.gds;
    const u32 stride = (wide ? 8 : 4) * (stride64 ? 64 : 1);
    const IR::U32 base{GetSrc(inst.src[0])};
    const IR::U32 addr0 = ir.IAdd(base, ir.Imm32(u32(inst.control.ds.offset0) * stride));
    const IR::U32 addr1 = ir.IAdd(base, ir.Imm32(u32(inst.control.ds.offset1) * stride));
    const auto get_value = [&](const InstOperand& operand) -> T {
        if constexpr (wide) {
            return GetSrc64(operand);
        } else {
            return GetSrc(operand);
        }
    };
    // Read both operands before either returned word can overwrite a source
    // register. Each address is an independently atomic exchange.
    const T value0 = get_value(inst.src[1]);
    const T value1 = get_value(inst.src[2]);
    const T old0 = ir.SharedAtomicSwap(addr0, value0, is_gds);
    const T old1 = ir.SharedAtomicSwap(addr1, value1, is_gds);
    auto second = inst.dst[0];
    second.code += wide ? 2 : 1;
    if constexpr (wide) {
        SetDst64(inst.dst[0], old0);
        SetDst64(second, old1);
    } else {
        SetDst(inst.dst[0], old0);
        SetDst(second, old1);
    }
}

void Translator::DS_OP_F32(const GcnInst& inst, AtomicOp op, bool rtn) {
    const bool is_gds = inst.control.ds.gds;
    const IR::U32 addr{GetSrc(inst.src[0])};
    const IR::F32 data{GetSrc<IR::F32>(inst.src[1])};

    const IR::U32 offset =
        ir.Imm32((u32(inst.control.ds.offset1) << 8u) + u32(inst.control.ds.offset0));
    const IR::U32 addr_offset = ir.IAdd(addr, offset);
    const IR::F32 original_val = [&] {
        switch (op) {
        case AtomicOp::Fmax:
            return ir.SharedAtomicFMax(addr_offset, data, is_gds);
        case AtomicOp::Fmin:
            return ir.SharedAtomicFMin(addr_offset, data, is_gds);
        default:
            UNREACHABLE();
        }
    }();
    if (rtn) {
        SetDst(inst.dst[0], original_val);
    }
}

void Translator::DS_CMPST(int bit_size, bool rtn, const GcnInst& inst) {
    const bool is_gds = inst.control.ds.gds;
    const IR::U32 addr{GetSrc(inst.src[0])};
    const IR::U32 offset =
        ir.Imm32((u32(inst.control.ds.offset1) << 8u) + u32(inst.control.ds.offset0));
    const IR::U32 addr_offset = ir.IAdd(addr, offset);
    if (bit_size == 64) {
        const IR::U64 cmp_value{GetSrc64(inst.src[1])};
        const IR::U64 write_value{GetSrc64(inst.src[2])};
        const IR::U64 original_val =
            ir.SharedAtomicCmpSwap(addr_offset, write_value, cmp_value, is_gds);
        if (rtn) {
            SetDst64(inst.dst[0], original_val);
        }
    } else {
        const IR::U32 cmp_value{GetSrc(inst.src[1])};
        const IR::U32 write_value{GetSrc(inst.src[2])};
        const IR::U32 original_val =
            ir.SharedAtomicCmpSwap(addr_offset, write_value, cmp_value, is_gds);
        if (rtn) {
            SetDst(inst.dst[0], original_val);
        }
    }
}

void Translator::DS_WRITE(int bit_size, bool is_signed, bool is_pair, bool stride64,
                          const GcnInst& inst) {
    const bool is_gds = inst.control.ds.gds;
    const IR::U32 addr{ir.GetVectorReg(IR::VectorReg(inst.src[0].code))};
    const IR::VectorReg data0{inst.src[1].code};
    const IR::VectorReg data1{inst.src[2].code};
    const u32 offset = (inst.control.ds.offset1 << 8u) + inst.control.ds.offset0;
    if (bit_size == 8 || bit_size == 96 || bit_size == 128) {
        if (info.hw_stage != HwStage::Compute && !is_gds) {
            return LogMissingOpcode(inst);
        }
        const IR::U32 effective = ir.IAdd(addr, ir.Imm32(offset));
        if (bit_size == 8) {
            ir.WriteShared(8, ir.UConvert(8, ir.GetVectorReg(data0)), effective, is_gds);
        } else {
            for (u32 i = 0; i < u32(bit_size / 32); ++i) {
                ir.WriteShared(32, ir.GetVectorReg(data0 + static_cast<int>(i)),
                               ir.IAdd(effective, ir.Imm32(i * 4)), is_gds);
            }
        }
        return;
    }
    if (info.hw_stage == HwStage::Fragment && !is_gds) {
        if (linear_quad_lds && (bit_size == 32 || bit_size == 64)) {
            const u32 stride = (bit_size / 8) * (stride64 ? 64 : 1);
            const auto write = [&](u32 imm, IR::VectorReg reg) {
                const IR::U32 address = ir.IAdd(addr, ir.Imm32(imm));
                WriteLinearQuadLds(address, ir.GetVectorReg(reg));
                if (bit_size == 64) {
                    WriteLinearQuadLds(ir.IAdd(address, ir.Imm32(4)), ir.GetVectorReg(reg + 1));
                }
            };
            write(is_pair ? inst.control.ds.offset0 * stride : offset, data0);
            if (is_pair) {
                write(inst.control.ds.offset1 * stride, data1);
            }
            return;
        }
        ASSERT_MSG(!is_pair && bit_size == 32 && offset % 256 == 0,
                   "Unexpected shared memory offset alignment: {}", offset);
        ir.SetVectorReg(GetScratchVgpr(offset), ir.GetVectorReg(data0));
        return;
    }
    if (is_pair) {
        const u32 adj = (bit_size == 32 ? 4 : 8) * (stride64 ? 64 : 1);
        const IR::U32 addr0 = ir.IAdd(addr, ir.Imm32(u32(inst.control.ds.offset0 * adj)));
        if (bit_size == 64) {
            ir.WriteShared(64,
                           ir.PackUint2x32(ir.CompositeConstruct(ir.GetVectorReg(data0),
                                                                 ir.GetVectorReg(data0 + 1))),
                           addr0, is_gds);
        } else if (bit_size == 32) {
            ir.WriteShared(32, ir.GetVectorReg(data0), addr0, is_gds);
        } else if (bit_size == 16) {
            ir.WriteShared(16, ir.UConvert(16, ir.GetVectorReg(data0)), addr0, is_gds);
        }
        const IR::U32 addr1 = ir.IAdd(addr, ir.Imm32(u32(inst.control.ds.offset1 * adj)));
        if (bit_size == 64) {
            ir.WriteShared(64,
                           ir.PackUint2x32(ir.CompositeConstruct(ir.GetVectorReg(data1),
                                                                 ir.GetVectorReg(data1 + 1))),
                           addr1, is_gds);
        } else if (bit_size == 32) {
            ir.WriteShared(32, ir.GetVectorReg(data1), addr1, is_gds);
        } else if (bit_size == 16) {
            ir.WriteShared(16, ir.UConvert(16, ir.GetVectorReg(data1)), addr1, is_gds);
        }
    } else {
        const IR::U32 addr0 = ir.IAdd(addr, ir.Imm32(offset));
        if (bit_size == 64) {
            const IR::Value data =
                ir.CompositeConstruct(ir.GetVectorReg(data0), ir.GetVectorReg(data0 + 1));
            ir.WriteShared(bit_size, ir.PackUint2x32(data), addr0, is_gds);
        } else if (bit_size == 32) {
            ir.WriteShared(bit_size, ir.GetVectorReg(data0), addr0, is_gds);
        } else if (bit_size == 16) {
            ir.WriteShared(bit_size, ir.UConvert(16, ir.GetVectorReg(data0)), addr0, is_gds);
        }
    }
}

void Translator::DS_READ(int bit_size, bool is_signed, bool is_pair, bool stride64,
                         const GcnInst& inst) {
    const bool is_gds = inst.control.ds.gds;
    const IR::U32 addr{ir.GetVectorReg(IR::VectorReg(inst.src[0].code))};
    IR::VectorReg dst_reg{inst.dst[0].code};
    const u32 offset = (inst.control.ds.offset1 << 8u) + inst.control.ds.offset0;
    if (bit_size == 8 || bit_size == 96 || bit_size == 128 ||
        (bit_size == 16 && is_signed)) {
        if (info.hw_stage != HwStage::Compute && !is_gds) {
            return LogMissingOpcode(inst);
        }
        const IR::U32 effective = ir.IAdd(addr, ir.Imm32(offset));
        if (bit_size == 8 || bit_size == 16) {
            const auto value = ir.LoadShared(bit_size, is_signed, effective, is_gds);
            if (bit_size == 8) {
                const IR::U8 narrow{value};
                ir.SetVectorReg(dst_reg, IR::U32{is_signed ? ir.SConvert(32, narrow)
                                                          : ir.UConvert(32, narrow)});
            } else {
                ir.SetVectorReg(dst_reg, IR::U32{ir.SConvert(32, IR::U16{value})});
            }
        } else {
            // Keep the address SSA value and load every word before updating
            // the destination tuple, which may overlap the address VGPR.
            std::array<IR::U32, 4> words{};
            for (u32 i = 0; i < u32(bit_size / 32); ++i) {
                words[i] = IR::U32{ir.LoadShared(32, false,
                    ir.IAdd(effective, ir.Imm32(i * 4)), is_gds)};
            }
            for (u32 i = 0; i < u32(bit_size / 32); ++i) {
                ir.SetVectorReg(dst_reg++, words[i]);
            }
        }
        return;
    }
    if (info.hw_stage == HwStage::Fragment && !is_gds) {
        if (linear_quad_lds && (bit_size == 32 || bit_size == 64)) {
            const u32 stride = (bit_size / 8) * (stride64 ? 64 : 1);
            const auto read = [&](u32 imm) {
                const IR::U32 address = ir.IAdd(addr, ir.Imm32(imm));
                ir.SetVectorReg(dst_reg++, ReadLinearQuadLds(address));
                if (bit_size == 64) {
                    ir.SetVectorReg(dst_reg++, ReadLinearQuadLds(ir.IAdd(address, ir.Imm32(4))));
                }
            };
            read(is_pair ? inst.control.ds.offset0 * stride : offset);
            if (is_pair) {
                read(inst.control.ds.offset1 * stride);
            }
            return;
        }
        ASSERT_MSG(!is_pair && bit_size == 32 && offset % 256 == 0,
                   "Unexpected shared memory offset alignment: {}", offset);
        ir.SetVectorReg(dst_reg, ir.GetVectorReg(GetScratchVgpr(offset)));
        return;
    }
    if (is_pair) {
        // Pair loads are either 32 or 64-bit
        const u32 adj = (bit_size == 32 ? 4 : 8) * (stride64 ? 64 : 1);
        const IR::U32 addr0 = ir.IAdd(addr, ir.Imm32(u32(inst.control.ds.offset0 * adj)));
        const IR::Value data0 = ir.LoadShared(bit_size, is_signed, addr0, is_gds);
        if (bit_size == 64) {
            const auto vector = ir.UnpackUint2x32(IR::U64{data0});
            ir.SetVectorReg(dst_reg++, IR::U32{ir.CompositeExtract(vector, 0)});
            ir.SetVectorReg(dst_reg++, IR::U32{ir.CompositeExtract(vector, 1)});
        } else if (bit_size == 32) {
            ir.SetVectorReg(dst_reg++, IR::U32{data0});
        } else if (bit_size == 16) {
            ir.SetVectorReg(dst_reg++, IR::U32{ir.UConvert(32, IR::U16{data0})});
        }
        const IR::U32 addr1 = ir.IAdd(addr, ir.Imm32(u32(inst.control.ds.offset1 * adj)));
        const IR::Value data1 = ir.LoadShared(bit_size, is_signed, addr1, is_gds);
        if (bit_size == 64) {
            const auto vector = ir.UnpackUint2x32(IR::U64{data1});
            ir.SetVectorReg(dst_reg++, IR::U32{ir.CompositeExtract(vector, 0)});
            ir.SetVectorReg(dst_reg++, IR::U32{ir.CompositeExtract(vector, 1)});
        } else if (bit_size == 32) {
            ir.SetVectorReg(dst_reg++, IR::U32{data1});
        } else if (bit_size == 16) {
            ir.SetVectorReg(dst_reg++, IR::U32{ir.UConvert(32, IR::U16{data1})});
        }
    } else {
        const IR::U32 addr0 = ir.IAdd(addr, ir.Imm32(offset));
        const IR::Value data = ir.LoadShared(bit_size, is_signed, addr0, is_gds);
        if (bit_size == 64) {
            const auto vector = ir.UnpackUint2x32(IR::U64{data});
            ir.SetVectorReg(dst_reg, IR::U32{ir.CompositeExtract(vector, 0)});
            ir.SetVectorReg(dst_reg + 1, IR::U32{ir.CompositeExtract(vector, 1)});
        } else if (bit_size == 32) {
            ir.SetVectorReg(dst_reg, IR::U32{data});
        } else if (bit_size == 16) {
            ir.SetVectorReg(dst_reg++, IR::U32{ir.UConvert(32, IR::U16{data})});
        }
    }
}

// Snapshot each quad lane's effective address and value at the dominating,
// unconditional write. Later reads need no subgroup operation, so they can
// execute in a divergent branch or loop without reading inactive lanes.
void Translator::WriteLinearQuadLds(const IR::U32& addr, const IR::U32& data) {
    if (dynamic_quad_lds) {
        ir.FragmentLdsStore(addr, data, ir.GetExec());
        return;
    }
    const IR::U32 active{ir.Select(ir.GetExec(), ir.Imm32(1), ir.Imm32(0))};
    const auto aligned = ir.BitwiseAnd(addr, ir.Imm32(~3u));
    for (u32 lane = 0; lane < 4; ++lane) {
        const auto index = ir.Imm32(lane);
        quad_lds_stores.push_back({ir.QuadBroadcast(aligned, index),
                                   ir.QuadBroadcast(data, index),
                                   ir.QuadBroadcast(active, index)});
    }
}

IR::U32 Translator::ReadLinearQuadLds(const IR::U32& addr) {
    if (dynamic_quad_lds) {
        return ir.FragmentLdsLoad(addr);
    }
    IR::U32 result = ir.Imm32(0);
    const auto aligned = ir.BitwiseAnd(addr, ir.Imm32(~3u));
    const auto valid = ir.ILessThan(addr, ir.Imm32(64u * 1024u), false);
    for (const auto& [stored_addr, stored_data, stored_active] : quad_lds_stores) {
        const auto hit = ir.LogicalAnd(ir.IEqual(aligned, stored_addr),
                                      ir.INotEqual(stored_active, ir.Imm32(0)));
        result = IR::U32{ir.Select(hit, stored_data, result)};
    }
    return IR::U32{ir.Select(valid, result, ir.Imm32(0))};
}

void Translator::DS_SWIZZLE_B32(const GcnInst& inst) {
    const u8 offset0 = inst.control.ds.offset0;
    const u8 offset1 = inst.control.ds.offset1;
    const IR::U32 src{GetSrc(inst.src[0])};
    if (offset1 & 0x80) {
        if (offset0 == 0x0 || offset0 == 0x55 || offset0 == 0xAA || offset0 == 0xFF) {
            SetDst(inst.dst[0], ir.QuadBroadcast(src, ir.Imm32(offset0 & 3)));
        } else {
            const IR::U32 lane_id = ir.LaneId();
            const IR::U32 id_in_quad = ir.BitwiseAnd(lane_id, ir.Imm32(3));
            const IR::U32 base = ir.ShiftLeftLogical(id_in_quad, ir.Imm32(1));
            const IR::U32 sel = ir.BitFieldExtract(ir.Imm32(offset0), base, ir.Imm32(2));
            if (info.hw_stage == HwStage::Fragment) {
                // Quad swizzles are quad communication, not generic subgroup
                // shuffles. Use constant broadcast indices even when each lane
                // selects a different source, so helper lanes participate.
                IR::U32 result = ir.Imm32(0);
                for (u32 i = 0; i < 4; ++i) {
                    const auto index = ir.Imm32(i);
                    result = IR::U32{ir.Select(ir.IEqual(sel, index),
                                               ir.QuadBroadcast(src, index), result)};
                }
                SetDst(inst.dst[0], result);
            } else {
                const IR::U32 quad_base = ir.BitwiseAnd(lane_id, ir.Imm32(~3u));
                SetDst(inst.dst[0], ir.Shuffle(src, ir.BitwiseOr(quad_base, sel)));
            }
        }
    } else {
        const u8 and_mask = (offset0 & 0x1f) | (~u8{0} << 5);
        const u8 or_mask = (offset0 >> 5) | ((offset1 & 0x3) << 3);
        const u8 xor_mask = offset1 >> 2;
        if (or_mask == 0u && and_mask == 255u) {
            SetDst(inst.dst[0], ir.ShuffleXor(src, ir.Imm32(xor_mask)));
        } else {
            const IR::U32 lane_id = ir.LaneId();
            const IR::U32 local = ir.BitwiseAnd(lane_id, ir.Imm32(31u));
            const IR::U32 half = ir.BitwiseAnd(lane_id, ir.Imm32(~31u));
            const IR::U32 index = ir.BitwiseXor(
                ir.BitwiseOr(ir.BitwiseAnd(local, ir.Imm32(and_mask)), ir.Imm32(or_mask)),
                ir.Imm32(xor_mask));
            SetDst(inst.dst[0], ir.Shuffle(src, ir.BitwiseOr(index, half)));
        }
    }
}

void Translator::DS_APPEND(const GcnInst& inst) {
    const u32 inst_offset = (u32(inst.control.ds.offset1) << 8u) + inst.control.ds.offset0;
    const IR::U32 base = ir.BitFieldExtract(ir.GetM0(), ir.Imm32(16), ir.Imm32(16));
    const IR::U32 gds_offset = ir.IAdd(base, ir.Imm32(inst_offset));
    const IR::U32 prev = ir.DataAppend(ir.ShiftRightLogical(gds_offset, ir.Imm32(2u)));
    SetDst(inst.dst[0], prev);
}

void Translator::DS_CONSUME(const GcnInst& inst) {
    const u32 inst_offset = (u32(inst.control.ds.offset1) << 8u) + inst.control.ds.offset0;
    const IR::U32 base = ir.BitFieldExtract(ir.GetM0(), ir.Imm32(16), ir.Imm32(16));
    const IR::U32 gds_offset = ir.IAdd(base, ir.Imm32(inst_offset));
    const IR::U32 prev = ir.DataConsume(ir.ShiftRightLogical(gds_offset, ir.Imm32(2u)));
    SetDst(inst.dst[0], prev);
}

void Translator::DS_ORDERED_COUNT(const GcnInst& inst) {
    const u32 flags = (u32(inst.control.ds.offset1) << 8) | inst.control.ds.offset0;
    const u32 op = (flags >> 12) & 3;
    ASSERT_MSG(info.hw_stage == HwStage::Compute, "Ordered count requires compute");
    const auto [x, y, z] = runtime_info.hw.cs.workgroup_size;
    // Multiple guest waves are handled by ordered workgroup-wide election
    // when the structured IR proves that all invocations reach the site.
    ASSERT_MSG(profile.subgroup_size > 0 && profile.subgroup_size <= 64 &&
                   u64{x} * y * z > 0 && u64{x} * y * z <= 1024 &&
                   (flags & 0x100) && ((flags >> 10) & 3) == 0 && op <= 1,
               "Unsupported ordered-count mode: {:#x}", flags);
    info.serial_ordered_count = true;
    const IR::U32 base = ir.BitFieldExtract(ir.GetM0(), ir.Imm32(16), ir.Imm32(16));
    const IR::U32 offset = ir.IAdd(base, ir.Imm32(u32(inst.control.ds.offset0)));
    SetDst(inst.dst[0], ir.SerialOrderedCount(ir.ShiftRightLogical(offset, ir.Imm32(2)),
                                             IR::U32{GetSrc(inst.src[0])}, op == 1));
}

} // namespace Shader::Gcn
