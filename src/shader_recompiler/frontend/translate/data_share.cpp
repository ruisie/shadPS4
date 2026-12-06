// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <limits>
#include <optional>
#include <unordered_map>
#include <vector>

#include "shader_recompiler/frontend/control_flow_graph.h"
#include "shader_recompiler/frontend/translate/translate.h"
#include "shader_recompiler/ir/reg.h"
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
    case Opcode::DS_MAX_F32:
        return DS_OP_F32(inst, AtomicOp::Fmax);
    case Opcode::DS_MIN_F32:
        return DS_OP_F32(inst, AtomicOp::Fmin);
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
    case Opcode::DS_READ_B96:
    case Opcode::DS_READ_B128:
        return DS_WIDE(inst, false);
    case Opcode::DS_READ2_B32:
        return DS_READ(32, false, true, false, inst);
    case Opcode::DS_READ2ST64_B32:
        return DS_READ(32, false, true, true, inst);
    case Opcode::DS_READ_I8:
    case Opcode::DS_READ_U8:
    case Opcode::DS_READ_I16:
        return DS_NARROW(inst, false);
    case Opcode::DS_READ_U16:
        return DS_READ(16, false, false, false, inst);
    case Opcode::DS_CONSUME:
        return DS_CONSUME(inst);
    case Opcode::DS_APPEND:
        return DS_APPEND(inst);
    case Opcode::DS_WRITE_B8:
        return DS_NARROW(inst, true);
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

void Translator::DS_OP_F32(const GcnInst& inst, AtomicOp op) {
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
    SetDst(inst.dst[0], original_val);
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
    if (info.hw_stage == HwStage::Fragment) {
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
    const IR::U32 addr{ir.GetVectorReg(IR::VectorReg(inst.src[0].code))};
    IR::VectorReg dst_reg{inst.dst[0].code};
    const u32 offset = (inst.control.ds.offset1 << 8u) + inst.control.ds.offset0;
    if (info.hw_stage == HwStage::Fragment) {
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

namespace {

using Dimensions = std::array<u32, 3>;

// Exact nonnegative affine expression over the local invocation coordinates.
// Unknown, nonlinear and wrapping expressions never become address proofs.
struct AffineLdsAddress {
    u32 base{};
    std::array<u32, 3> stride{};

    bool Uniform() const {
        return std::ranges::all_of(stride, [](u32 value) { return value == 0; });
    }

    std::optional<u32> Maximum(const Dimensions& dims) const {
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

using AddressFact = std::optional<AffineLdsAddress>;

AddressFact AddAddress(const AffineLdsAddress& a, const AffineLdsAddress& b,
                       const Dimensions& dims) {
    constexpr u32 max = std::numeric_limits<u32>::max();
    if (b.base > max - a.base) {
        return std::nullopt;
    }
    AffineLdsAddress result{a.base + b.base};
    for (u32 i = 0; i < dims.size(); ++i) {
        if (b.stride[i] > max - a.stride[i]) {
            return std::nullopt;
        }
        result.stride[i] = a.stride[i] + b.stride[i];
    }
    return result.Maximum(dims) ? AddressFact{result} : std::nullopt;
}

AddressFact ScaleAddress(const AffineLdsAddress& a, u32 factor, const Dimensions& dims) {
    constexpr u32 max = std::numeric_limits<u32>::max();
    if (u64{a.base} * factor > max) {
        return std::nullopt;
    }
    AffineLdsAddress result{a.base * factor};
    for (u32 i = 0; i < dims.size(); ++i) {
        if (u64{a.stride[i]} * factor > max) {
            return std::nullopt;
        }
        result.stride[i] = a.stride[i] * factor;
    }
    return result.Maximum(dims) ? AddressFact{result} : std::nullopt;
}

struct WideLdsAddress {
    AffineLdsAddress address;
    u32 m0;
};

std::optional<WideLdsAddress> ProveWideLdsAddress(const IR::Block& block, IR::VectorReg reg,
                                                  const Dimensions& dims) {
    if (std::ranges::any_of(dims, [](u32 count) { return count == 0; })) {
        return std::nullopt;
    }
    std::array<AddressFact, IR::NumVectorRegs> vgprs{};
    std::array<AddressFact, IR::NumScalarRegs> sgprs{};
    std::unordered_map<const IR::Inst*, AffineLdsAddress> values;
    std::optional<u32> m0;
    std::vector<const IR::Block*> chain{&block};
    for (const auto* cfg = block.cfg_block; cfg && cfg->linear_predecessor;) {
        const auto* pred = cfg->linear_predecessor;
        if (!pred->ir_block || pred->begin >= cfg->begin) {
            break;
        }
        chain.push_back(pred->ir_block);
        cfg = pred;
    }
    const auto local_id = [&](u32 axis) {
        AffineLdsAddress result{};
        if (dims[axis] > 1) {
            result.stride[axis] = 1;
        }
        return result;
    };
    // Production emits the Compute prologue after translation. Seed its
    // documented v0/v1/v2 values only for the unique, non-reentered entry.
    // An unconditional forward chain can inherit those definitions.
    // Other starting blocks have no facts. Direct test translation can
    // instead obtain the same values from an already emitted prologue.
    const auto* entry = chain.back()->cfg_block;
    if (entry && entry->begin == 0 && entry->num_predecessors == 0) {
        for (u32 axis = 0; axis < dims.size(); ++axis) {
            vgprs[axis] = local_id(axis);
        }
    }
    const auto lookup = [&](const IR::Value& value) -> AddressFact {
        if (const auto* inst = value.TryInst()) {
            const auto it = values.find(inst);
            return it == values.end() ? std::nullopt : AddressFact{it->second};
        }
        if (value.Type() == IR::Type::U32) {
            return AffineLdsAddress{value.U32()};
        }
        if (value.Type() == IR::Type::F32) {
            return AffineLdsAddress{std::bit_cast<u32>(value.F32())};
        }
        return std::nullopt;
    };
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        // Values are local pre-SSA temporaries; only architectural register
        // facts cross block boundaries.
        values.clear();
        for (const auto& inst : (*it)->Instructions()) {
            AddressFact fact;
            switch (inst.GetOpcode()) {
            case IR::Opcode::GetScalarRegister:
                fact = sgprs[static_cast<u32>(inst.Arg(0).ScalarReg())];
                break;
            case IR::Opcode::SetScalarRegister: {
                const auto value = lookup(inst.Arg(1));
                sgprs[static_cast<u32>(inst.Arg(0).ScalarReg())] =
                    value && value->Uniform() ? value : std::nullopt;
                break;
            }
            case IR::Opcode::GetM0:
                if (m0) {
                    fact = AffineLdsAddress{*m0};
                }
                break;
            case IR::Opcode::GetVectorRegister:
                fact = vgprs[static_cast<u32>(inst.Arg(0).VectorReg())];
                break;
            case IR::Opcode::SetVectorRegister:
                vgprs[static_cast<u32>(inst.Arg(0).VectorReg())] = lookup(inst.Arg(1));
                break;
            case IR::Opcode::GetAttributeU32:
                if (inst.Arg(0).Attribute() == IR::Attribute::LocalInvocationId &&
                    inst.Arg(1).IsImmediate() && inst.Arg(1).U32() < dims.size()) {
                    fact = local_id(inst.Arg(1).U32());
                }
                break;
            case IR::Opcode::BitCastU32F32:
            case IR::Opcode::BitCastF32U32:
                fact = lookup(inst.Arg(0));
                break;
            case IR::Opcode::IAdd32:
            case IR::Opcode::IMul32:
            case IR::Opcode::ShiftLeftLogical32:
            case IR::Opcode::BitwiseAnd32: {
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
                    }
                } else if (inst.GetOpcode() == IR::Opcode::ShiftLeftLogical32) {
                    if (b->Uniform() && b->base < 32) {
                        fact = ScaleAddress(*a, 1u << b->base, dims);
                    }
                } else if (a->Uniform() && b->Uniform()) {
                    fact = AffineLdsAddress{a->base & b->base};
                }
                break;
            }
            case IR::Opcode::SetM0: {
                const auto value = lookup(inst.Arg(0));
                m0 = value && value->Uniform() ? std::optional<u32>{value->base} : std::nullopt;
                break;
            }
            case IR::Opcode::SetExec:
            case IR::Opcode::VMovRelD:
                // A changed active mask or a relative write may invalidate
                // lane-local definitions. Reestablish them explicitly.
                vgprs.fill(std::nullopt);
                values.clear();
                break;
            default:
                break;
            }
            if (fact) {
                values.emplace(&inst, *fact);
            }
        }
    }
    const auto& address = vgprs[static_cast<u32>(reg)];
    return address && m0 ? std::optional{WideLdsAddress{*address, *m0}} : std::nullopt;
}

} // namespace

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
        return LogMissingOpcode(inst);
    }

    const auto& cs = runtime_info.hw.cs;
    const auto facts =
        ProveWideLdsAddress(ir.GetBlock(), IR::VectorReg(address_operand.code), cs.workgroup_size);
    if (!facts || (facts->m0 > 0xffffu && facts->m0 != 0xffffffffu)) {
        return LogMissingOpcode(inst);
    }
    const u32 offset = (u32(inst.control.ds.offset1) << 8u) | u32(inst.control.ds.offset0);
    const auto effective = AddAddress(facts->address, AffineLdsAddress{offset}, cs.workgroup_size);
    const u32 limit = facts->m0 == 0xffffffffu ? cs.shared_memory_size
                                               : std::min(cs.shared_memory_size, facts->m0);
    // Prove the entire active-coordinate domain, without wrapping, before
    // emitting any part of the transaction. Writes additionally need disjoint
    // spans; a uniform address in a multi-invocation group is not sufficient.
    if (!effective || effective->base % 16 != 0 ||
        std::ranges::any_of(effective->stride, [](u32 step) { return step % 16 != 0; }) ||
        u64{*effective->Maximum(cs.workgroup_size)} + size > limit ||
        (store && !effective->Disjoint(cs.workgroup_size, size))) {
        return LogMissingOpcode(inst);
    }

    const IR::U32 address =
        ir.IAdd(ir.GetVectorReg(IR::VectorReg(address_operand.code)), ir.Imm32(offset));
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
    if (info.hw_stage != HwStage::Compute || inst.control.ds.gds ||
        (size != 1 && size != 2) || (store && size != 1) ||
        address_operand.field != OperandField::VectorGPR ||
        data_operand.field != OperandField::VectorGPR ||
        address_operand.code >= allocated_vgprs || data_operand.code >= allocated_vgprs) {
        return LogMissingOpcode(inst);
    }
    const auto& cs = runtime_info.hw.cs;
    // A widened read or read/modify/write must not race a different lane
    // accessing an adjacent byte in the same host dword.
    if (cs.workgroup_size != Dimensions{1, 1, 1}) {
        return LogMissingOpcode(inst);
    }
    const auto facts =
        ProveWideLdsAddress(ir.GetBlock(), IR::VectorReg(address_operand.code), cs.workgroup_size);
    if (!facts || !facts->address.Uniform() || (facts->m0 > 0xffffu && facts->m0 != 0xffffffffu)) {
        return LogMissingOpcode(inst);
    }
    const u32 offset = (u32(inst.control.ds.offset1) << 8u) | u32(inst.control.ds.offset0);
    const auto effective = AddAddress(facts->address, AffineLdsAddress{offset}, cs.workgroup_size);
    if (!effective || effective->base % size != 0) {
        return LogMissingOpcode(inst);
    }
    const u32 limit = facts->m0 == 0xffffffffu ? cs.shared_memory_size
                                               : std::min(cs.shared_memory_size, facts->m0);
    const u32 dword = effective->base & ~3u;
    // Prove both the guest transfer and the entire host backing access before
    // emitting memory effects. Never access padding beyond the guest limit.
    if (u64{effective->base} + size > limit || u64{dword} + 4 > limit) {
        return LogMissingOpcode(inst);
    }
    const IR::U32 address = ir.Imm32(dword);
    const IR::U32 bit_offset = ir.Imm32((effective->base & 3u) * 8);
    const IR::U32 width = ir.Imm32(size * 8);
    const IR::VectorReg data_reg{data_operand.code};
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

} // namespace Shader::Gcn
