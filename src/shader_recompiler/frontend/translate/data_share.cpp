// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/logging/log.h"
#include "shader_recompiler/frontend/translate/translate.h"
#include "shader_recompiler/ir/reg.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"

namespace Shader::Gcn {

void Translator::EmitDataShare(const GcnInst& inst) {
    switch (inst.opcode) {
    case Opcode::DS_GWS_INIT:
    case Opcode::DS_GWS_SEMA_V:
    case Opcode::DS_GWS_SEMA_BR:
    case Opcode::DS_GWS_SEMA_P:
    case Opcode::DS_GWS_SEMA_RELEASE_ALL:
    case Opcode::DS_GWS_BARRIER:
        // Native GDS memory atomics do not provide a wave waiting queue.
        return LogMissingOpcode(inst);
    default:
        break;
    }
    if (inst.control.ds.gds) {
        switch (inst.opcode) {
        case Opcode::DS_READ_I8:
        case Opcode::DS_READ_U8:
        case Opcode::DS_READ_I16:
        case Opcode::DS_READ_U16:
        case Opcode::DS_WRITE_B8:
        case Opcode::DS_WRITE_B16:
            // GDS subword stores use a masked transaction in the virtual path.
            // Native LDS lowering cannot model the separate global address space.
            return LogMissingOpcode(inst);
        default:
            break;
        }
    }
    switch (inst.opcode) {
    case Opcode::DS_READ_I8:
    case Opcode::DS_READ_U8:
    case Opcode::DS_READ_I16:
        return DS_NARROW(inst, false);
    case Opcode::DS_WRITE_B8:
        return DS_NARROW(inst, true);
    case Opcode::DS_READ_U16:
    case Opcode::DS_WRITE_B16:
        if (info.hw_stage == HwStage::Compute && !inst.control.ds.gds &&
            !profile.supports_workgroup_explicit_memory_layout) {
            return DS_NARROW(inst, inst.opcode == Opcode::DS_WRITE_B16);
        }
        break;
    case Opcode::DS_NOP:
        return;
    case Opcode::DS_SWIZZLE_B32:
        return DS_SWIZZLE_B32(inst);
    case Opcode::DS_APPEND:
    case Opcode::DS_CONSUME:
        if (!inst.control.ds.gds || inst.dst[0].field != OperandField::VectorGPR ||
            inst.dst[0].code >= runtime_info.props.num_allocated_vgprs) {
            // The native patcher lowers these operations to the GDS counter
            // buffer ABI.  LDS forms and non-vector destinations have no
            // equivalent in that ABI.
            return LogMissingOpcode(inst);
        }
        return inst.opcode == Opcode::DS_APPEND ? DS_APPEND(inst) : DS_CONSUME(inst);
    default:
        break;
    }
    if (info.hw_stage == HwStage::Fragment && !inst.control.ds.gds)
        return LogMissingOpcode(inst);
    has_other_lds |= !inst.control.ds.gds;
    switch (inst.opcode) {
        // DS
    case Opcode::DS_ADD_SRC2_U32:
        return DS_SOURCE2(inst, AtomicOp::Add, 32);
    case Opcode::DS_ADD_SRC2_U64:
        return DS_SOURCE2(inst, AtomicOp::Add, 64);
    case Opcode::DS_SUB_SRC2_U32:
        return DS_SOURCE2(inst, AtomicOp::Sub, 32);
    case Opcode::DS_SUB_SRC2_U64:
        return DS_SOURCE2(inst, AtomicOp::Sub, 64);
    case Opcode::DS_RSUB_SRC2_U32:
        return DS_SOURCE2(inst, AtomicOp::Rsub, 32);
    case Opcode::DS_RSUB_SRC2_U64:
        return DS_SOURCE2(inst, AtomicOp::Rsub, 64);
    case Opcode::DS_INC_SRC2_U32:
        return DS_SOURCE2(inst, AtomicOp::Inc, 32);
    case Opcode::DS_INC_SRC2_U64:
        return DS_SOURCE2(inst, AtomicOp::Inc, 64);
    case Opcode::DS_DEC_SRC2_U32:
        return DS_SOURCE2(inst, AtomicOp::Dec, 32);
    case Opcode::DS_DEC_SRC2_U64:
        return DS_SOURCE2(inst, AtomicOp::Dec, 64);
    case Opcode::DS_MIN_SRC2_I32:
        return DS_SOURCE2(inst, AtomicOp::Smin, 32);
    case Opcode::DS_MIN_SRC2_I64:
        return DS_SOURCE2(inst, AtomicOp::Smin, 64);
    case Opcode::DS_MAX_SRC2_I32:
        return DS_SOURCE2(inst, AtomicOp::Smax, 32);
    case Opcode::DS_MAX_SRC2_I64:
        return DS_SOURCE2(inst, AtomicOp::Smax, 64);
    case Opcode::DS_MIN_SRC2_U32:
        return DS_SOURCE2(inst, AtomicOp::Umin, 32);
    case Opcode::DS_MIN_SRC2_U64:
        return DS_SOURCE2(inst, AtomicOp::Umin, 64);
    case Opcode::DS_MAX_SRC2_U32:
        return DS_SOURCE2(inst, AtomicOp::Umax, 32);
    case Opcode::DS_MAX_SRC2_U64:
        return DS_SOURCE2(inst, AtomicOp::Umax, 64);
    case Opcode::DS_AND_SRC2_B32:
        return DS_SOURCE2(inst, AtomicOp::And, 32);
    case Opcode::DS_AND_SRC2_B64:
        return DS_SOURCE2(inst, AtomicOp::And, 64);
    case Opcode::DS_OR_SRC2_B32:
        return DS_SOURCE2(inst, AtomicOp::Or, 32);
    case Opcode::DS_OR_SRC2_B64:
        return DS_SOURCE2(inst, AtomicOp::Or, 64);
    case Opcode::DS_XOR_SRC2_B32:
        return DS_SOURCE2(inst, AtomicOp::Xor, 32);
    case Opcode::DS_XOR_SRC2_B64:
        return DS_SOURCE2(inst, AtomicOp::Xor, 64);
    case Opcode::DS_WRITE_SRC2_B32:
        return DS_SOURCE2(inst, AtomicOp::Swap, 32);
    case Opcode::DS_WRITE_SRC2_B64:
        return DS_SOURCE2(inst, AtomicOp::Swap, 64);
    case Opcode::DS_MIN_SRC2_F32:
        return DS_SOURCE2(inst, AtomicOp::Fmin, 32);
    case Opcode::DS_MIN_SRC2_F64:
        return DS_SOURCE2(inst, AtomicOp::Fmin, 64);
    case Opcode::DS_MAX_SRC2_F32:
        return DS_SOURCE2(inst, AtomicOp::Fmax, 32);
    case Opcode::DS_MAX_SRC2_F64:
        return DS_SOURCE2(inst, AtomicOp::Fmax, 64);
    case Opcode::DS_ADD_U32:
        return DS_OP(inst, AtomicOp::Add, false);
    case Opcode::DS_ADD_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Add, false);
    case Opcode::DS_SUB_U32:
        return DS_OP(inst, AtomicOp::Sub, false);
    case Opcode::DS_RSUB_U32:
        return DS_OP(inst, AtomicOp::Rsub, false);
    case Opcode::DS_SUB_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Sub, false);
    case Opcode::DS_RSUB_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Rsub, false);
    case Opcode::DS_INC_U32:
        return DS_OP(inst, AtomicOp::Inc, false);
    case Opcode::DS_INC_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Inc, false);
    case Opcode::DS_DEC_U32:
        return DS_OP(inst, AtomicOp::Dec, false);
    case Opcode::DS_DEC_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Dec, false);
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
    case Opcode::DS_MIN_F64:
        return DS_OP_F64(inst, AtomicOp::Fmin, false);
    case Opcode::DS_MAX_F64:
        return DS_OP_F64(inst, AtomicOp::Fmax, false);
    case Opcode::DS_MIN_RTN_F64:
        return DS_OP_F64(inst, AtomicOp::Fmin, true);
    case Opcode::DS_MAX_RTN_F64:
        return DS_OP_F64(inst, AtomicOp::Fmax, true);
    case Opcode::DS_MAX_F32:
        return DS_OP_F32(inst, AtomicOp::Fmax, false);
    case Opcode::DS_MIN_F32:
        return DS_OP_F32(inst, AtomicOp::Fmin, false);
    case Opcode::DS_MAX_RTN_F32:
        return DS_OP_F32(inst, AtomicOp::Fmax, true);
    case Opcode::DS_MIN_RTN_F32:
        return DS_OP_F32(inst, AtomicOp::Fmin, true);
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
    case Opcode::DS_WRITE_B96:
    case Opcode::DS_WRITE_B128:
        return DS_WIDE(inst, true);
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
    case Opcode::DS_RSUB_RTN_U32:
        return DS_OP(inst, AtomicOp::Rsub, true);
    case Opcode::DS_SUB_RTN_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Sub, true);
    case Opcode::DS_RSUB_RTN_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Rsub, true);
    case Opcode::DS_INC_RTN_U32:
        return DS_OP(inst, AtomicOp::Inc, true);
    case Opcode::DS_INC_RTN_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Inc, true);
    case Opcode::DS_DEC_RTN_U32:
        return DS_OP(inst, AtomicOp::Dec, true);
    case Opcode::DS_DEC_RTN_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Dec, true);
    case Opcode::DS_MIN_RTN_I32:
        return DS_OP(inst, AtomicOp::Smin, true);
    case Opcode::DS_MIN_RTN_I64:
        return DS_OP<IR::U64>(inst, AtomicOp::Smin, true);
    case Opcode::DS_MAX_RTN_I32:
        return DS_OP(inst, AtomicOp::Smax, true);
    case Opcode::DS_MAX_RTN_I64:
        return DS_OP<IR::U64>(inst, AtomicOp::Smax, true);
    case Opcode::DS_MIN_RTN_U32:
        return DS_OP(inst, AtomicOp::Umin, true);
    case Opcode::DS_MIN_RTN_U64:
        return DS_OP<IR::U64>(inst, AtomicOp::Umin, true);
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
    case Opcode::DS_WRXCHG_RTN_B32:
        return DS_OP(inst, AtomicOp::Swap, true);
    case Opcode::DS_WRXCHG_RTN_B64:
        return DS_OP<IR::U64>(inst, AtomicOp::Swap, true);
    case Opcode::DS_WRXCHG2_RTN_B32:
        return DS_EXCHANGE_PAIR(32, false, inst);
    case Opcode::DS_WRXCHG2ST64_RTN_B32:
        return DS_EXCHANGE_PAIR(32, true, inst);
    case Opcode::DS_WRXCHG2_RTN_B64:
        return DS_EXCHANGE_PAIR(64, false, inst);
    case Opcode::DS_WRXCHG2ST64_RTN_B64:
        return DS_EXCHANGE_PAIR(64, true, inst);
    case Opcode::DS_WRAP_RTN_B32:
        return DS_WRAP(inst);
    case Opcode::DS_MSKOR_B32:
        return DS_MASKED_OR(32, false, inst);
    case Opcode::DS_MSKOR_RTN_B32:
        return DS_MASKED_OR(32, true, inst);
    case Opcode::DS_MSKOR_B64:
        return DS_MASKED_OR(64, false, inst);
    case Opcode::DS_MSKOR_RTN_B64:
        return DS_MASKED_OR(64, true, inst);
    case Opcode::DS_CMPST_F32:
        return DS_CMPST(32, false, inst, true);
    case Opcode::DS_CMPST_RTN_F32:
        return DS_CMPST(32, true, inst, true);
    case Opcode::DS_CMPST_F64:
        return DS_CMPST(64, false, inst, true);
    case Opcode::DS_CMPST_RTN_F64:
        return DS_CMPST(64, true, inst, true);
    case Opcode::DS_CMPST_B32:
        return DS_CMPST(32, false, inst);
    case Opcode::DS_CMPST_RTN_B32:
        return DS_CMPST(32, true, inst);
    case Opcode::DS_CMPST_B64:
        return DS_CMPST(64, false, inst);
    case Opcode::DS_CMPST_RTN_B64:
        return DS_CMPST(64, true, inst);
    case Opcode::DS_READ_B32:
        return DS_READ(32, false, false, false, inst);
    case Opcode::DS_READ_B96:
    case Opcode::DS_READ_B128:
        return DS_WIDE(inst, false);
    case Opcode::DS_READ2_B32:
        return DS_READ(32, false, true, false, inst);
    case Opcode::DS_READ2ST64_B32:
        return DS_READ(32, false, true, true, inst);
    case Opcode::DS_READ_U16:
        return DS_READ(16, false, false, false, inst);
    case Opcode::DS_WRITE_B16:
        return DS_WRITE(16, false, false, false, inst);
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
    if (info.hw_stage == HwStage::Compute) {
        // GCN selects the first bit of guest EXEC, not host participation.
        // Southern Islands ISA: an empty EXEC selects lane zero.
        const IR::U64 exec = ir.Ballot(ir.GetExec());
        const IR::U32 lane{
            ir.Select(ir.IEqual(exec, ir.Imm64(u64{0})), ir.Imm32(0u), ir.FindILsb(exec))};
        SetDst(inst.dst[0], ir.ReadLane(value, lane));
        return;
    }
    SetDst(inst.dst[0], ir.ReadFirstLane(value));
}

void Translator::V_READLANE_B32(const GcnInst& inst) {
    if (inst.src[0].field != OperandField::VectorGPR) {
        return LogMissingOpcode(inst);
    }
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
            return ir.SharedAtomicIRSub(addr_offset, data, is_gds);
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

// Source-two forms read another LDS location, not a data VGPR. Native
// lowering is admitted only after both byte ranges and cross-invocation
// ownership are proven by ValidateLdsAccesses. Packed source-two addresses
// carry the destination byte address and signed displacement in one VGPR.
void Translator::DS_SOURCE2(const GcnInst& inst, AtomicOp op, u32 bit_size) {
    const auto& ds = inst.control.ds;
    const auto& addr = inst.src[0];
    const bool wide = bit_size == 64;
    if (info.hw_stage != HwStage::Compute || ds.gds ||
        addr.field != OperandField::VectorGPR ||
        addr.code >= runtime_info.props.num_allocated_vgprs ||
        (wide && (!profile.support_int64 || !profile.supports_shared_int64_atomics))) {
        return LogMissingOpcode(inst);
    }

    const u32 encoded = (u32(ds.offset1) << 8u) | u32(ds.offset0);
    const bool packed = (encoded & 0x8000u) != 0;
    const s32 displacement = packed ? 0 : (s32(encoded & 0x3fffu) - s32(encoded & 0x4000u)) * 4;
    const IR::U32 raw = ir.GetVectorReg(IR::VectorReg(addr.code));
    lds_accesses.push_back({raw.TryInst(), inst.opcode, pc >= inst.length ? pc - inst.length : 0,
                            0, bit_size / 8, true, displacement, packed});
    IR::U32 address = raw;
    IR::U32 relative = ir.Imm32(static_cast<u32>(displacement));
    if (packed) {
        address = ir.BitwiseAnd(raw, ir.Imm32(0x1ffffu));
        relative = ir.ShiftLeftLogical(ir.ShiftRightArithmetic(raw, ir.Imm32(17u)),
                                       ir.Imm32(2u));
    }
    const IR::U32 source = ir.IAdd(address, relative);

    // Read the entire source value before the destination is modified. Do not
    // split the 64-bit atomic into two independent 32-bit operations.
    const auto emit = [&]<typename T>(const T& operand) {
        switch (op) {
        case AtomicOp::Swap:
            static_cast<void>(ir.SharedAtomicSwap(address, operand, false));
            break;
        case AtomicOp::Add:
            static_cast<void>(ir.SharedAtomicIAdd(address, operand, false));
            break;
        case AtomicOp::Sub:
            static_cast<void>(ir.SharedAtomicISub(address, operand, false));
            break;
        case AtomicOp::Rsub:
            static_cast<void>(ir.SharedAtomicIRSub(address, operand, false));
            break;
        case AtomicOp::Smin:
        case AtomicOp::Umin:
            static_cast<void>(ir.SharedAtomicIMin(address, operand, op == AtomicOp::Smin, false));
            break;
        case AtomicOp::Smax:
        case AtomicOp::Umax:
            static_cast<void>(ir.SharedAtomicIMax(address, operand, op == AtomicOp::Smax, false));
            break;
        case AtomicOp::And:
            static_cast<void>(ir.SharedAtomicAnd(address, operand, false));
            break;
        case AtomicOp::Or:
            static_cast<void>(ir.SharedAtomicOr(address, operand, false));
            break;
        case AtomicOp::Xor:
            static_cast<void>(ir.SharedAtomicXor(address, operand, false));
            break;
        case AtomicOp::Inc:
            static_cast<void>(ir.SharedAtomicInc<T>(address, operand, false));
            break;
        case AtomicOp::Dec:
            static_cast<void>(ir.SharedAtomicDec<T>(address, operand, false));
            break;
        case AtomicOp::Fmin:
        case AtomicOp::Fmax:
            if constexpr (std::is_same_v<T, IR::U64>) {
                if (op == AtomicOp::Fmin)
                    static_cast<void>(ir.SharedAtomicFMinBits64(address, operand, false));
                else
                    static_cast<void>(ir.SharedAtomicFMaxBits64(address, operand, false));
            } else {
                const auto value = ir.BitCast<IR::F32>(operand);
                if (op == AtomicOp::Fmin)
                    static_cast<void>(ir.SharedAtomicFMin(address, value, false));
                else
                    static_cast<void>(ir.SharedAtomicFMax(address, value, false));
            }
            break;
        default:
            UNREACHABLE();
        }
    };

    if (wide) {
        emit(IR::U64{ir.LoadShared(64, false, source, false)});
    } else {
        emit(IR::U32{ir.LoadShared(32, false, source, false)});
    }
}

void Translator::DS_OP_F64(const GcnInst& inst, AtomicOp op, bool rtn) {
    const bool is_gds = inst.control.ds.gds;
    const IR::U32 addr{GetSrc(inst.src[0])};
    const IR::U32 offset = ir.Imm32((u32(inst.control.ds.offset1) << 8u) |
                                   u32(inst.control.ds.offset0));
    const IR::U32 address = ir.IAdd(addr, offset);
    const IR::U64 data{GetSrc64(inst.src[1])};
    const IR::U64 old = op == AtomicOp::Fmin ? ir.SharedAtomicFMinBits64(address, data, is_gds)
                                            : ir.SharedAtomicFMaxBits64(address, data, is_gds);
    if (rtn) {
        SetDst64(inst.dst[0], old);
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

void Translator::DS_EXCHANGE_PAIR(int bit_size, bool stride64, const GcnInst& inst) {
    // Keep the same admission boundary as virtual execution. Equal addresses
    // require guest-specific collision semantics that are not established.
    if (inst.control.ds.gds || inst.control.ds.offset0 == inst.control.ds.offset1) {
        return LogMissingOpcode(inst);
    }
    const IR::U32 addr{GetSrc(inst.src[0])};
    const u32 scale = (bit_size / 8) * (stride64 ? 64 : 1);
    const IR::U32 addr0 = ir.IAdd(addr, ir.Imm32(u32(inst.control.ds.offset0) * scale));
    const IR::U32 addr1 = ir.IAdd(addr, ir.Imm32(u32(inst.control.ds.offset1) * scale));
    IR::VectorReg dst{inst.dst[0].code};
    // Snapshot both source values before producing any destination registers.
    if (bit_size == 64) {
        const IR::U64 src0{GetSrc64(inst.src[1])};
        const IR::U64 src1{GetSrc64(inst.src[2])};
        const IR::U64 old0{ir.SharedAtomicSwap(addr0, src0, false)};
        const IR::U64 old1{ir.SharedAtomicSwap(addr1, src1, false)};
        const auto pair0 = ir.UnpackUint2x32(old0);
        const auto pair1 = ir.UnpackUint2x32(old1);
        ir.SetVectorReg(dst++, IR::U32{ir.CompositeExtract(pair0, 0)});
        ir.SetVectorReg(dst++, IR::U32{ir.CompositeExtract(pair0, 1)});
        ir.SetVectorReg(dst++, IR::U32{ir.CompositeExtract(pair1, 0)});
        ir.SetVectorReg(dst, IR::U32{ir.CompositeExtract(pair1, 1)});
    } else {
        const IR::U32 src0{GetSrc(inst.src[1])};
        const IR::U32 src1{GetSrc(inst.src[2])};
        const IR::U32 old0{ir.SharedAtomicSwap(addr0, src0, false)};
        const IR::U32 old1{ir.SharedAtomicSwap(addr1, src1, false)};
        ir.SetVectorReg(dst++, old0);
        ir.SetVectorReg(dst, old1);
    }
}

void Translator::DS_WRAP(const GcnInst& inst) {
    const IR::U32 addr{GetSrc(inst.src[0])};
    const IR::U32 offset =
        ir.Imm32((u32(inst.control.ds.offset1) << 8u) + u32(inst.control.ds.offset0));
    const IR::U32 address = ir.IAdd(addr, offset);
    const IR::U32 limit{GetSrc(inst.src[1])};
    const IR::U32 increment{GetSrc(inst.src[2])};
    const IR::U32 old = ir.SharedAtomicWrap(address, increment, limit, inst.control.ds.gds);
    SetDst(inst.dst[0], old);
}

void Translator::DS_MASKED_OR(int bit_size, bool rtn, const GcnInst& inst) {
    const bool is_gds = inst.control.ds.gds;
    const IR::U32 addr{GetSrc(inst.src[0])};
    const IR::U32 offset =
        ir.Imm32((u32(inst.control.ds.offset1) << 8u) + u32(inst.control.ds.offset0));
    const IR::U32 address = ir.IAdd(addr, offset);
    if (bit_size == 64) {
        const IR::U64 mask{GetSrc64(inst.src[1])};
        const IR::U64 data{GetSrc64(inst.src[2])};
        const IR::U64 old{ir.SharedAtomicMaskedOr(address, data, mask, is_gds)};
        if (rtn) {
            SetDst64(inst.dst[0], old);
        }
    } else {
        const IR::U32 mask{GetSrc(inst.src[1])};
        const IR::U32 data{GetSrc(inst.src[2])};
        const IR::U32 old{ir.SharedAtomicMaskedOr(address, data, mask, is_gds)};
        if (rtn) {
            SetDst(inst.dst[0], old);
        }
    }
}

void Translator::DS_CMPST(int bit_size, bool rtn, const GcnInst& inst, bool floating) {
    const bool is_gds = inst.control.ds.gds;
    const IR::U32 addr{GetSrc(inst.src[0])};
    const IR::U32 offset =
        ir.Imm32((u32(inst.control.ds.offset1) << 8u) + u32(inst.control.ds.offset0));
    const IR::U32 addr_offset = ir.IAdd(addr, offset);
    if (bit_size == 64) {
        const IR::U64 cmp_value{GetSrc64(inst.src[1])};
        const IR::U64 write_value{GetSrc64(inst.src[2])};
        const IR::U64 original_val =
            floating ? ir.SharedAtomicFCmpSwapBits(addr_offset, write_value, cmp_value, is_gds)
                     : ir.SharedAtomicCmpSwap(addr_offset, write_value, cmp_value, is_gds);
        if (rtn) {
            SetDst64(inst.dst[0], original_val);
        }
    } else {
        const IR::U32 cmp_value{GetSrc(inst.src[1])};
        const IR::U32 write_value{GetSrc(inst.src[2])};
        const IR::U32 original_val =
            floating ? ir.SharedAtomicFCmpSwapBits(addr_offset, write_value, cmp_value, is_gds)
                     : ir.SharedAtomicCmpSwap(addr_offset, write_value, cmp_value, is_gds);
        if (rtn) {
            SetDst(inst.dst[0], original_val);
        }
    }
}

void Translator::DS_WRITE(int bit_size, bool is_signed, bool is_pair, bool stride64,
                          const GcnInst& inst) {
    const bool is_gds = inst.control.ds.gds;
    if (is_gds && is_pair) {
        // Paired GDS transactions require M0 bounds and joint validation.
        // The virtual path preserves both addresses as one guest operation.
        return LogMissingOpcode(inst);
    }
    const IR::U32 addr{ir.GetVectorReg(IR::VectorReg(inst.src[0].code))};
    const IR::VectorReg data0{inst.src[1].code};
    const IR::VectorReg data1{inst.src[2].code};
    const u32 offset = (inst.control.ds.offset1 << 8u) + inst.control.ds.offset0;
    if (info.hw_stage == HwStage::Fragment) {
        if (is_gds || is_pair || bit_size != 32 || offset % 256 != 0) {
            // Fragment LDS replay uses the private scratch slot selected by
            // the validated 256-byte offset. GDS and other DS forms have a
            // different address/visibility contract.
            return LogMissingOpcode(inst);
        }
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
        if (!is_gds && inst.control.ds.offset0 == inst.control.ds.offset1)
            return;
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
    if (is_gds && is_pair) {
        // Paired GDS transactions require M0 bounds and joint validation.
        // The virtual path preserves both addresses as one guest operation.
        return LogMissingOpcode(inst);
    }
    const IR::U32 addr{ir.GetVectorReg(IR::VectorReg(inst.src[0].code))};
    IR::VectorReg dst_reg{inst.dst[0].code};
    const u32 offset = (inst.control.ds.offset1 << 8u) + inst.control.ds.offset0;
    if (info.hw_stage == HwStage::Fragment) {
        if (is_gds || is_pair || bit_size != 32 || offset % 256 != 0) {
            // Keep fragment LDS replay restricted to the validated scratch
            // representation; do not reinterpret GDS or paired transactions.
            return LogMissingOpcode(inst);
        }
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

namespace {

using Dimensions = std::array<u32, 3>;

struct LdsAddress {
    u32 base{};
    std::array<u32, 3> stride{};
    std::shared_ptr<const std::vector<u32>> table{};

    bool operator==(const LdsAddress& other) const {
        if (table && other.table) {
            return table == other.table || *table == *other.table;
        }
        return !table && !other.table && base == other.base && stride == other.stride;
    }

    bool Uniform() const {
        return !table && std::ranges::all_of(stride, [](u32 value) { return value == 0; });
    }

    u32 At(u32 x, u32 y, u32 z, const Dimensions& dims) const {
        if (table) {
            return (*table)[(z * dims[1] + y) * dims[0] + x];
        }
        return base + x * stride[0] + y * stride[1] + z * stride[2];
    }

    bool Aligned(u32 alignment) const {
        const auto aligned = [alignment](u32 value) { return value % alignment == 0; };
        return table ? std::ranges::all_of(*table, aligned)
                     : aligned(base) && std::ranges::all_of(stride, aligned);
    }

    std::optional<u32> Maximum(const Dimensions& dims) const {
        if (table) {
            return std::ranges::max(*table);
        }
        u32 maximum = base;
        for (u32 i = 0; i < dims.size(); ++i) {
            if (!dims[i]) {
                return std::nullopt;
            }
            const u64 term = u64{dims[i] - 1} * stride[i];
            if (term > std::numeric_limits<u32>::max() - maximum) {
                return std::nullopt;
            }
            maximum += static_cast<u32>(term);
        }
        return maximum;
    }

    bool Disjoint(const Dimensions& dims, u32 bytes) const {
        if (table) {
            auto sorted = *table;
            std::ranges::sort(sorted);
            return std::ranges::adjacent_find(
                       sorted, [bytes](u32 lo, u32 hi) { return hi - lo < bytes; }) == sorted.end();
        }
        // From the smallest to largest stride, each dimension must separate
        // the complete span of all lower-stride coordinates.
        std::array<std::pair<u32, u32>, 3> axes{};
        for (u32 i = 0; i < dims.size(); ++i) {
            axes[i] = {stride[i], dims[i]};
        }
        std::ranges::sort(axes);
        u64 span = bytes;
        for (const auto& [step, count] : axes) {
            if (count <= 1) {
                continue;
            }
            if (step < span) {
                return false;
            }
            span += u64{count - 1} * step;
        }
        return true;
    }
};

using AddressFact = std::optional<LdsAddress>;

constexpr u32 MaxLdsAnalysisInvocations = 1024;

template <typename Evaluate>
AddressFact EnumerateLdsAddress(const Dimensions& dims, Evaluate&& eval) {
    if (u64{dims[0]} * dims[1] > MaxLdsAnalysisInvocations / dims[2]) {
        return std::nullopt;
    }
    std::vector<u32> addresses;
    addresses.reserve(dims[0] * dims[1] * dims[2]);
    for (u32 z = 0; z < dims[2]; ++z) {
        for (u32 y = 0; y < dims[1]; ++y) {
            for (u32 x = 0; x < dims[0]; ++x) {
                const std::optional<u32> address = eval(x, y, z);
                if (!address) {
                    return std::nullopt;
                }
                addresses.push_back(*address);
            }
        }
    }
    const u32 first = addresses.front();
    if (std::ranges::all_of(addresses, [first](u32 address) { return address == first; })) {
        return LdsAddress{.base = first};
    }
    return LdsAddress{.table = std::make_shared<const std::vector<u32>>(std::move(addresses))};
}

AddressFact AddAddress(const LdsAddress& a, const LdsAddress& b, const Dimensions& dims) {
    constexpr u32 max = std::numeric_limits<u32>::max();
    if (a.table || b.table) {
        return EnumerateLdsAddress(dims, [&](u32 x, u32 y, u32 z) -> std::optional<u32> {
            const u32 left = a.At(x, y, z, dims), right = b.At(x, y, z, dims);
            return right > max - left ? std::nullopt : std::optional{left + right};
        });
    }
    if (b.base > max - a.base) {
        return std::nullopt;
    }
    LdsAddress result{.base = a.base + b.base};
    for (u32 i = 0; i < dims.size(); ++i) {
        if (b.stride[i] > max - a.stride[i]) {
            return std::nullopt;
        }
        result.stride[i] = a.stride[i] + b.stride[i];
    }
    return result.Maximum(dims) ? AddressFact{result} : std::nullopt;
}

AddressFact ScaleAddress(const LdsAddress& a, u32 factor, const Dimensions& dims) {
    constexpr u32 max = std::numeric_limits<u32>::max();
    if (a.table) {
        return EnumerateLdsAddress(dims, [&](u32 x, u32 y, u32 z) -> std::optional<u32> {
            const u64 scaled = u64{a.At(x, y, z, dims)} * factor;
            return scaled > max ? std::nullopt : std::optional{static_cast<u32>(scaled)};
        });
    }
    if (u64{a.base} * factor > max) {
        return std::nullopt;
    }
    LdsAddress result{.base = a.base * factor};
    for (u32 i = 0; i < dims.size(); ++i) {
        if (u64{a.stride[i]} * factor > max) {
            return std::nullopt;
        }
        result.stride[i] = a.stride[i] * factor;
    }
    return result.Maximum(dims) ? AddressFact{result} : std::nullopt;
}

// Signed address arithmetic must not wrap a negative displacement into
// another allocation. Enumerating the finite workgroup also handles
// nonlinear address expressions already represented as a table.
AddressFact DisplaceAddress(const LdsAddress& address, s32 displacement, const Dimensions& dims) {
    if (displacement >= 0)
        return AddAddress(address, LdsAddress{.base = static_cast<u32>(displacement)}, dims);
    return EnumerateLdsAddress(dims, [&](u32 x, u32 y, u32 z) -> std::optional<u32> {
        const s64 result = s64{address.At(x, y, z, dims)} + displacement;
        if (result < 0 || result > std::numeric_limits<u32>::max())
            return std::nullopt;
        return static_cast<u32>(result);
    });
}

struct LdsRegisters {
    std::array<AddressFact, IR::NumVectorRegs> vgprs{};
    std::array<AddressFact, IR::NumScalarRegs> sgprs{};
    std::optional<u32> m0;
    bool full_exec{};

    bool Merge(const LdsRegisters& incoming) {
        bool changed = false;
        const auto intersect = [&changed](auto& dst, const auto& src) {
            if (dst && dst != src) {
                dst.reset();
                changed = true;
            }
        };
        for (u32 i = 0; i < vgprs.size(); ++i) {
            intersect(vgprs[i], incoming.vgprs[i]);
        }
        for (u32 i = 0; i < sgprs.size(); ++i) {
            intersect(sgprs[i], incoming.sgprs[i]);
        }
        intersect(m0, incoming.m0);
        if (full_exec && !incoming.full_exec) {
            full_exec = false;
            changed = true;
        }
        return changed;
    }
};

struct LdsByteAccess {
    u32 first_invocation;
    bool multiple_invocations{};
    bool write{};
};

bool ProvePackedLdsAccess(std::unordered_map<u32, LdsByteAccess>& bytes, const LdsAddress& address,
                          const Dimensions& dims, u32 size, bool store) {
    u32 invocation = 0;
    for (u32 z = 0; z < dims[2]; ++z) {
        for (u32 y = 0; y < dims[1]; ++y) {
            for (u32 x = 0; x < dims[0]; ++x, ++invocation) {
                const u32 first = address.At(x, y, z, dims);
                for (u32 offset = 0; offset < size; ++offset) {
                    auto& access = bytes.try_emplace(first + offset, invocation).first->second;
                    access.multiple_invocations |= access.first_invocation != invocation;
                    access.write |= store;
                    if (access.write && access.multiple_invocations) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

// Reject a native source-two operation if another invocation can update
// any of its source bytes. Also require destination ownership even for
// commutative atomics: guest serial ordering may be observable by a later
// instruction. The source may alias the destination of the *same* lane.
bool ProveSource2Access(const LdsAddress& dst, const LdsAddress& src, const Dimensions& dims,
                        u32 size, u32 limit) {
    if (u64{dims[0]} * dims[1] > MaxLdsAnalysisInvocations / dims[2])
        return false;
    if (!dst.Aligned(size) || !src.Aligned(size))
        return false;
    const auto dst_max = dst.Maximum(dims);
    const auto src_max = src.Maximum(dims);
    if (!dst_max || !src_max || u64{*dst_max} + size > limit || u64{*src_max} + size > limit)
        return false;

    std::unordered_map<u32, LdsByteAccess> bytes;
    // Record all writers first and then all readers. Shared read-only
    // source ranges are legal, whereas inter-invocation source/dst overlap
    // would require guest-specific atomic arbitration.
    return ProvePackedLdsAccess(bytes, dst, dims, size, true) &&
           ProvePackedLdsAccess(bytes, src, dims, size, false);
}

template <typename Observe>
LdsRegisters AnalyzeLdsBlock(const IR::Block& block, LdsRegisters state, const Dimensions& dims,
                             Observe&& observe) {
    std::unordered_map<const IR::Inst*, LdsAddress> values;
    const auto lookup = [&](const IR::Value& value) -> AddressFact {
        if (const auto* inst = value.TryInst()) {
            const auto it = values.find(inst);
            return it == values.end() ? std::nullopt : AddressFact{it->second};
        }
        if (value.Type() == IR::Type::U32) {
            return LdsAddress{.base = value.U32()};
        }
        if (value.Type() == IR::Type::F32) {
            return LdsAddress{.base = std::bit_cast<u32>(value.F32())};
        }
        return std::nullopt;
    };
    for (const auto& inst : block.Instructions()) {
        AddressFact fact;
        switch (inst.GetOpcode()) {
        case IR::Opcode::GetScalarRegister:
            fact = state.sgprs[static_cast<u32>(inst.Arg(0).ScalarReg())];
            break;
        case IR::Opcode::SetScalarRegister: {
            const auto value = lookup(inst.Arg(1));
            state.sgprs[static_cast<u32>(inst.Arg(0).ScalarReg())] =
                value && value->Uniform() ? value : std::nullopt;
            break;
        }
        case IR::Opcode::GetM0:
            if (state.m0) {
                fact = LdsAddress{.base = *state.m0};
            }
            break;
        case IR::Opcode::GetVectorRegister:
            fact = state.vgprs[static_cast<u32>(inst.Arg(0).VectorReg())];
            break;
        case IR::Opcode::SetVectorRegister: {
            auto& reg = state.vgprs[static_cast<u32>(inst.Arg(0).VectorReg())];
            const auto next = lookup(inst.Arg(1));
            if (state.full_exec) {
                reg = next;
            } else if (reg != next) {
                reg.reset();
            }
            break;
        }
        case IR::Opcode::GetAttributeU32:
            if (inst.Arg(0).Attribute() == IR::Attribute::LocalInvocationId &&
                inst.Arg(1).IsImmediate() && inst.Arg(1).U32() < dims.size()) {
                LdsAddress local{};
                const u32 axis = inst.Arg(1).U32();
                local.stride[axis] = dims[axis] > 1 ? 1 : 0;
                fact = local;
            }
            break;
        case IR::Opcode::BitCastU32F32:
        case IR::Opcode::BitCastF32U32:
            fact = lookup(inst.Arg(0));
            break;
        case IR::Opcode::IAdd32:
        case IR::Opcode::IMul32:
        case IR::Opcode::ShiftLeftLogical32:
        case IR::Opcode::BitwiseAnd32:
        case IR::Opcode::BitwiseOr32:
        case IR::Opcode::BitwiseXor32: {
            const auto a = lookup(inst.Arg(0));
            const auto b = lookup(inst.Arg(1));
            if (!a || !b) {
                break;
            }
            if (inst.GetOpcode() == IR::Opcode::IAdd32) {
                fact = AddAddress(*a, *b, dims);
            } else if (inst.GetOpcode() == IR::Opcode::IMul32) {
                if (a->Uniform()) {
                    fact = ScaleAddress(*b, a->base, dims);
                } else if (b->Uniform()) {
                    fact = ScaleAddress(*a, b->base, dims);
                } else {
                    fact =
                        EnumerateLdsAddress(dims, [&](u32 x, u32 y, u32 z) -> std::optional<u32> {
                            const u64 product = u64{a->At(x, y, z, dims)} * b->At(x, y, z, dims);
                            if (product > std::numeric_limits<u32>::max()) {
                                return std::nullopt;
                            }
                            return static_cast<u32>(product);
                        });
                }
            } else if (inst.GetOpcode() == IR::Opcode::ShiftLeftLogical32) {
                if (b->Uniform() && b->base < 32) {
                    fact = ScaleAddress(*a, 1u << b->base, dims);
                }
            } else {
                const auto bitwise = [op = inst.GetOpcode()](u32 lhs, u32 rhs) {
                    if (op == IR::Opcode::BitwiseAnd32) {
                        return lhs & rhs;
                    }
                    return op == IR::Opcode::BitwiseOr32 ? lhs | rhs : lhs ^ rhs;
                };
                if (a->Uniform() && b->Uniform()) {
                    fact = LdsAddress{.base = bitwise(a->base, b->base)};
                } else {
                    fact = EnumerateLdsAddress(dims, [&](u32 x, u32 y, u32 z) {
                        return bitwise(a->At(x, y, z, dims), b->At(x, y, z, dims));
                    });
                }
            }
            break;
        }
        case IR::Opcode::SetM0: {
            const auto value = lookup(inst.Arg(0));
            state.m0 = value && value->Uniform() ? std::optional<u32>{value->base} : std::nullopt;
            break;
        }
        case IR::Opcode::SetExec: {
            const auto& exec = inst.Arg(0);
            state.full_exec = exec.IsImmediate() && exec.Type() == IR::Type::U1 && exec.U1();
            break;
        }
        case IR::Opcode::VMovRelD:
            state.vgprs.fill(std::nullopt);
            break;
        default:
            break;
        }
        if (fact) {
            values.emplace(&inst, *fact);
        }
        observe(inst, fact, state.m0);
    }
    return state;
}

} // namespace

void Translator::ValidateLdsAccesses(std::span<IR::Block* const> blocks) {
    if (lds_accesses.empty()) {
        return;
    }
    const auto& cs = runtime_info.hw.cs;
    const auto& dims = cs.workgroup_size;
    const auto reject = [&](const LdsAccess& access) {
        LOG_ERROR(Render_Recompiler,
                  "Cannot prove LDS access in shader {:#x} at PC {:#x}: opcode {}", info.pgm_hash,
                  access.pc, u32(access.opcode));
        info.translation_failed = true;
        info.requires_virtual_execution = true;
    };
    const auto* entry = blocks.front();
    if (!entry->ImmPredecessors().empty() ||
        std::ranges::any_of(dims, [](u32 count) { return count == 0; })) {
        return reject(lds_accesses.front());
    }
    const auto narrow =
        std::ranges::find_if(lds_accesses, [](const auto& access) { return access.size < 4; });
    const bool packed = dims != Dimensions{1, 1, 1} && narrow != lds_accesses.end();
    if (packed && (has_other_lds || u64{dims[0]} * dims[1] > MaxLdsAnalysisInvocations / dims[2])) {
        return reject(*narrow);
    }

    std::unordered_map<const IR::Block*, LdsRegisters> inputs;
    inputs.try_emplace(entry);
    std::deque<const IR::Block*> worklist{entry};
    while (!worklist.empty()) {
        const auto* block = worklist.front();
        worklist.pop_front();
        const auto output = AnalyzeLdsBlock(*block, inputs.at(block), dims,
                                            [](const auto&, const auto&, const auto&) {});
        for (const auto* successor : block->ImmSuccessors()) {
            auto [it, inserted] = inputs.try_emplace(successor, output);
            if (inserted || it->second.Merge(output)) {
                worklist.push_back(successor);
            }
        }
    }

    std::unordered_map<const IR::Inst*, const LdsAccess*> sites;
    std::unordered_set<const IR::Block*> access_blocks;
    for (const auto& access : lds_accesses) {
        if (inputs.contains(access.address->GetParent())) {
            sites.emplace(access.address, &access);
            access_blocks.insert(access.address->GetParent());
        }
    }
    std::unordered_map<u32, LdsByteAccess> byte_accesses;
    for (const auto* block : blocks) {
        if (!access_blocks.contains(block)) {
            continue;
        }
        AnalyzeLdsBlock(
            *block, inputs.at(block), dims,
            [&](const IR::Inst& inst, const AddressFact& address, std::optional<u32> m0) {
                const auto site = sites.find(&inst);
                if (site == sites.end()) {
                    return;
                }
                const auto& access = *site->second;
                if (!address || !m0 || (*m0 > 0xffffu && *m0 != 0xffffffffu)) {
                    return reject(access);
                }
                const u32 limit = *m0 == 0xffffffffu ? cs.shared_memory_size
                                                     : std::min(cs.shared_memory_size, *m0);
                if (access.source2_packed) {
                    const auto target = EnumerateLdsAddress(dims, [&](u32 x, u32 y, u32 z) {
                        return address->At(x, y, z, dims) & 0x1ffffu;
                    });
                    const auto source = EnumerateLdsAddress(
                        dims, [&](u32 x, u32 y, u32 z) -> std::optional<u32> {
                            const u32 raw = address->At(x, y, z, dims);
                            const s32 displacement = (std::bit_cast<s32>(raw) >> 17) * 4;
                            const s32 other = static_cast<s32>(raw & 0x1ffffu) + displacement;
                            return other >= 0 ? std::optional<u32>{static_cast<u32>(other)}
                                              : std::nullopt;
                        });
                    if (!target || !source ||
                        !ProveSource2Access(*target, *source, dims, access.size, limit))
                        reject(access);
                    return;
                }
                const auto effective =
                    AddAddress(*address, LdsAddress{.base = access.offset}, dims);
                const u32 alignment = access.source2_displacement ? access.size :
                                      access.size < 4 ? access.size : 16;
                if (!effective || !effective->Aligned(alignment)) {
                    return reject(access);
                }
                if (access.source2_displacement) {
                    const auto source = DisplaceAddress(*effective, *access.source2_displacement, dims);
                    if (!source || !ProveSource2Access(*effective, *source, dims, access.size, limit))
                        reject(access);
                    return;
                }
                const auto maximum_fact = effective->Maximum(dims);
                if (!maximum_fact)
                    return reject(access);
                const u32 maximum = *maximum_fact;
                if (u64{maximum} + access.size > limit ||
                    (access.size < 4 && u64{maximum & ~3u} + 4 > limit) ||
                    (packed && !ProvePackedLdsAccess(byte_accesses, *effective, dims, access.size,
                                                     access.store)) ||
                    (!packed && access.store && !effective->Disjoint(dims, access.size))) {
                    reject(access);
                }
            });
        if (info.translation_failed) {
            return;
        }
    }
}

void Translator::DS_WIDE(const GcnInst& inst, bool store) {
    const u32 size = inst.control.ds.size;
    const u32 regs = size / 4;
    const auto& address_operand = inst.src[0];
    const auto& tuple = store ? inst.src[1] : inst.dst[0];
    const u32 allocated_vgprs = runtime_info.props.num_allocated_vgprs;
    // GDS and graphics LDS have different address and execution contracts.
    // Reject tuples outside the known allocation, not just the IR register file.
    if (info.hw_stage != HwStage::Compute || inst.control.ds.gds || (size != 12 && size != 16) ||
        address_operand.field != OperandField::VectorGPR ||
        tuple.field != OperandField::VectorGPR || regs > allocated_vgprs ||
        address_operand.code >= allocated_vgprs || tuple.code > allocated_vgprs - regs) {
        info.requires_virtual_execution = info.hw_stage == HwStage::Fragment && !inst.control.ds.gds;
        return LogMissingOpcode(inst);
    }

    const u32 offset = (u32(inst.control.ds.offset1) << 8u) | u32(inst.control.ds.offset0);
    const IR::U32 base = ir.GetVectorReg(IR::VectorReg(address_operand.code));
    lds_accesses.push_back({base.TryInst(), inst.opcode, pc >= inst.length ? pc - inst.length : 0,
                            offset, size, store});
    const IR::U32 address = ir.IAdd(base, ir.Imm32(offset));
    const IR::VectorReg first{tuple.code};
    std::array<IR::U32, 4> words{};
    if (store) {
        for (u32 i = 0; i < regs; ++i) {
            words[i] = ir.GetVectorReg(first + static_cast<int>(i));
        }
        for (u32 i = 0; i < regs; ++i) {
            ir.WriteShared(32, words[i], ir.IAdd(address, ir.Imm32(i * 4)), false);
        }
    } else {
        for (u32 i = 0; i < regs; ++i) {
            words[i] = IR::U32{ir.LoadShared(32, false, ir.IAdd(address, ir.Imm32(i * 4)), false)};
        }
        // Snapshot all words before changing any destination, including the
        // case where the destination tuple overlaps the address register.
        for (u32 i = 0; i < regs; ++i) {
            ir.SetVectorReg(first + static_cast<int>(i), words[i]);
        }
    }
}

void Translator::DS_NARROW(const GcnInst& inst, bool store) {
    const u32 size = inst.control.ds.size;
    const bool sign = inst.opcode == Opcode::DS_READ_I8 || inst.opcode == Opcode::DS_READ_I16;
    const auto& address_operand = inst.src[0];
    const auto& data_operand = store ? inst.src[1] : inst.dst[0];
    const u32 allocated_vgprs = runtime_info.props.num_allocated_vgprs;
    if (info.hw_stage != HwStage::Compute || inst.control.ds.gds || (size != 1 && size != 2) ||
        address_operand.field != OperandField::VectorGPR ||
        data_operand.field != OperandField::VectorGPR || address_operand.code >= allocated_vgprs ||
        data_operand.code >= allocated_vgprs) {
        info.requires_virtual_execution = info.hw_stage == HwStage::Fragment && !inst.control.ds.gds;
        return LogMissingOpcode(inst);
    }
    const u32 offset = (u32(inst.control.ds.offset1) << 8u) | u32(inst.control.ds.offset0);
    const IR::U32 base = ir.GetVectorReg(IR::VectorReg(address_operand.code));
    lds_accesses.push_back({base.TryInst(), inst.opcode, pc >= inst.length ? pc - inst.length : 0,
                            offset, size, store});
    const IR::U32 effective = ir.IAdd(base, ir.Imm32(offset));
    const IR::U32 address = ir.BitwiseAnd(effective, ir.Imm32(~3u));
    const IR::U32 bit_offset =
        ir.ShiftLeftLogical(IR::U32{ir.BitwiseAnd(effective, ir.Imm32(3u))}, ir.Imm32(3u));
    const IR::U32 width = ir.Imm32(size * 8);
    const IR::VectorReg data_reg{data_operand.code};
    if (runtime_info.hw.cs.workgroup_size != Dimensions{1, 1, 1}) {
        // Validation requires every byte written by this sequence to be private to its
        // invocation. Neighboring bytes may have distinct owners in the same atomic word.
        if (store) {
            const IR::U32 data = ir.GetVectorReg(data_reg);
            const IR::U32 keep =
                ir.BitwiseNot(ir.BitFieldInsert(ir.Imm32(0u), ir.Imm32(~0u), bit_offset, width));
            const IR::U32 set = ir.BitFieldInsert(ir.Imm32(0u), data, bit_offset, width);
            static_cast<void>(ir.SharedAtomicAnd(address, keep, false));
            static_cast<void>(ir.SharedAtomicOr(address, set, false));
        } else {
            const IR::U32 word{ir.SharedAtomicOr(address, ir.Imm32(0u), false)};
            ir.SetVectorReg(data_reg, ir.BitFieldExtract(word, bit_offset, width, sign));
        }
        return;
    }
    const IR::U32 old_word{ir.LoadShared(32, false, address, false)};
    if (store) {
        const IR::U32 data = ir.GetVectorReg(data_reg);
        const IR::U32 updated{ir.BitFieldInsert(old_word, data, bit_offset, width)};
        ir.WriteShared(32, updated, address, false);
    } else {
        ir.SetVectorReg(data_reg, ir.BitFieldExtract(old_word, bit_offset, width, sign));
    }
}

void Translator::DS_SWIZZLE_B32(const GcnInst& inst) {
    const u8 offset0 = inst.control.ds.offset0;
    const u8 offset1 = inst.control.ds.offset1;
    const IR::U32 src{GetSrc(inst.src[0])};
    if (offset1 & 0x80) {
        if (offset0 == 0xe4) {
            SetDst(inst.dst[0], src);
            return;
        }
        if (offset0 == 0x0 || offset0 == 0x55 || offset0 == 0xAA || offset0 == 0xFF) {
            SetDst(inst.dst[0], ir.QuadBroadcast(src, ir.Imm32(offset0 & 3)));
        } else {
            const IR::U32 lane_id = ir.LaneId();
            const IR::U32 id_in_quad = ir.BitwiseAnd(lane_id, ir.Imm32(3));
            const IR::U32 base = ir.ShiftLeftLogical(id_in_quad, ir.Imm32(1));
            const IR::U32 sel = ir.BitFieldExtract(ir.Imm32(offset0), base, ir.Imm32(2));
            const IR::U32 quad_base = ir.BitwiseAnd(lane_id, ir.Imm32(~3u));
            SetDst(inst.dst[0], ir.Shuffle(src, ir.BitwiseOr(quad_base, sel)));
        }
    } else {
        const u8 and_mask = (offset0 & 0x1f) | 0xe0u;
        const u8 or_mask = (offset0 >> 5) | ((offset1 & 0x3) << 3);
        const u8 xor_mask = offset1 >> 2;
        if (or_mask == 0u && and_mask == 255u && xor_mask == 0u) {
            SetDst(inst.dst[0], src);
        } else if (or_mask == 0u && and_mask == 255u) {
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

} // namespace Shader::Gcn
