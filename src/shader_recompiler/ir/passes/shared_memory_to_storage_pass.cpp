// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"

namespace Shader::Optimization {

IR::Type CalculateSpecialSharedAtomicTypes(IR::Program& program);

static bool IsSharedAccess(const IR::Inst& inst) {
    const auto opcode = inst.GetOpcode();
    switch (opcode) {
    case IR::Opcode::LoadSharedU16:
    case IR::Opcode::LoadSharedU32:
    case IR::Opcode::LoadSharedU64:
    case IR::Opcode::WriteSharedU16:
    case IR::Opcode::WriteSharedU32:
    case IR::Opcode::WriteSharedU64:
    case IR::Opcode::SharedAtomicIAdd32:
    case IR::Opcode::SharedAtomicISub32:
    case IR::Opcode::SharedAtomicIRSub32:
    case IR::Opcode::SharedAtomicSMin32:
    case IR::Opcode::SharedAtomicUMin32:
    case IR::Opcode::SharedAtomicSMax32:
    case IR::Opcode::SharedAtomicUMax32:
    case IR::Opcode::SharedAtomicFMin32:
    case IR::Opcode::SharedAtomicFMax32:
    case IR::Opcode::SharedAtomicInc32:
    case IR::Opcode::SharedAtomicDec32:
    case IR::Opcode::SharedAtomicAnd32:
    case IR::Opcode::SharedAtomicOr32:
    case IR::Opcode::SharedAtomicXor32:
    case IR::Opcode::SharedAtomicIAdd64:
    case IR::Opcode::SharedAtomicISub64:
    case IR::Opcode::SharedAtomicIRSub64:
    case IR::Opcode::SharedAtomicSMin64:
    case IR::Opcode::SharedAtomicUMin64:
    case IR::Opcode::SharedAtomicSMax64:
    case IR::Opcode::SharedAtomicUMax64:
    case IR::Opcode::SharedAtomicInc64:
    case IR::Opcode::SharedAtomicDec64:
    case IR::Opcode::SharedAtomicAnd64:
    case IR::Opcode::SharedAtomicOr64:
    case IR::Opcode::SharedAtomicXor64:
    case IR::Opcode::SharedAtomicSwap32:
    case IR::Opcode::SharedAtomicWrap32:
    case IR::Opcode::SharedAtomicMaskedOr32:
    case IR::Opcode::SharedAtomicFCmpSwapBits32:
    case IR::Opcode::SharedAtomicCmpSwap32:
    case IR::Opcode::SharedAtomicSwap64:
    case IR::Opcode::SharedAtomicMaskedOr64:
    case IR::Opcode::SharedAtomicFMinBits64:
    case IR::Opcode::SharedAtomicFMaxBits64:
    case IR::Opcode::SharedAtomicFCmpSwapBits64:
    case IR::Opcode::SharedAtomicCmpSwap64:
        return true;
    default:
        return false;
    }
}

IR::Type CalculateSharedMemoryTypes(IR::Program& program) {
    IR::Type used_types{IR::Type::Void};
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (!IsSharedAccess(inst)) {
                continue;
            }
            switch (inst.GetOpcode()) {
            case IR::Opcode::LoadSharedU16:
            case IR::Opcode::WriteSharedU16:
                used_types |= IR::Type::U16;
                break;
            case IR::Opcode::LoadSharedU32:
            case IR::Opcode::WriteSharedU32:
            case IR::Opcode::SharedAtomicIAdd32:
            case IR::Opcode::SharedAtomicISub32:
            case IR::Opcode::SharedAtomicIRSub32:
            case IR::Opcode::SharedAtomicSMin32:
            case IR::Opcode::SharedAtomicUMin32:
            case IR::Opcode::SharedAtomicSMax32:
            case IR::Opcode::SharedAtomicUMax32:
            case IR::Opcode::SharedAtomicInc32:
            case IR::Opcode::SharedAtomicDec32:
            case IR::Opcode::SharedAtomicAnd32:
            case IR::Opcode::SharedAtomicOr32:
            case IR::Opcode::SharedAtomicXor32:
            case IR::Opcode::SharedAtomicSwap32:
            case IR::Opcode::SharedAtomicWrap32:
            case IR::Opcode::SharedAtomicMaskedOr32:
            case IR::Opcode::SharedAtomicFCmpSwapBits32:
            case IR::Opcode::SharedAtomicCmpSwap32:
                used_types |= IR::Type::U32;
                break;
            case IR::Opcode::SharedAtomicFMin32:
            case IR::Opcode::SharedAtomicFMax32:
                used_types |= IR::Type::F32;
                break;
            case IR::Opcode::LoadSharedU64:
            case IR::Opcode::WriteSharedU64:
            case IR::Opcode::SharedAtomicIAdd64:
            case IR::Opcode::SharedAtomicISub64:
            case IR::Opcode::SharedAtomicIRSub64:
            case IR::Opcode::SharedAtomicSMin64:
            case IR::Opcode::SharedAtomicUMin64:
            case IR::Opcode::SharedAtomicSMax64:
            case IR::Opcode::SharedAtomicUMax64:
            case IR::Opcode::SharedAtomicInc64:
            case IR::Opcode::SharedAtomicDec64:
            case IR::Opcode::SharedAtomicAnd64:
            case IR::Opcode::SharedAtomicOr64:
            case IR::Opcode::SharedAtomicXor64:
            case IR::Opcode::SharedAtomicSwap64:
            case IR::Opcode::SharedAtomicMaskedOr64:
            case IR::Opcode::SharedAtomicFMinBits64:
            case IR::Opcode::SharedAtomicFMaxBits64:
            case IR::Opcode::SharedAtomicFCmpSwapBits64:
            case IR::Opcode::SharedAtomicCmpSwap64:
                used_types |= IR::Type::U64;
                break;
            default:
                break;
            }
        }
    }
    return used_types;
}

void SharedMemoryToStoragePass(IR::Program& program, const RuntimeInfo& runtime_info,
                               const Profile& profile) {
    if (program.info.hw_stage != HwStage::Compute) {
        return;
    }

    // Run this pass if:
    // * There are shared memory instructions.
    // * One of the following is true:
    //   * Requested shared memory size is too large for the host shared memory.
    //   * Workgroup explicit memory is not supported and multiple shared memory types are used.
    const u32 shared_memory_size = runtime_info.hw.cs.shared_memory_size;
    auto used_types = CalculateSharedMemoryTypes(program);
    const bool has_float = True(used_types & IR::Type::F32);
    if (has_float && !profile.supports_shared_fp32_atomic_min_max) {
        used_types = (used_types & ~IR::Type::F32) | IR::Type::U32;
    }
    const bool needs_int64_spill =
        True(CalculateSpecialSharedAtomicTypes(program) & IR::Type::U64) &&
        !profile.supports_shared_int64_atomics && profile.supports_buffer_int64_atomics;
    if (used_types == IR::Type::Void ||
        (!needs_int64_spill && shared_memory_size <= profile.max_shared_memory_size &&
         (profile.supports_workgroup_explicit_memory_layout ||
          std::popcount(static_cast<u32>(used_types)) == 1))) {
        return;
    }

    if (has_float) {
        // Keep any integer aliases and add the actual storage atomic alias.
        used_types |= profile.supports_buffer_fp32_atomic_min_max ? IR::Type::F32 : IR::Type::U32;
    }
    ASSERT_MSG(!True(used_types & IR::Type::U64) || shared_memory_size % 8 == 0,
               "64-bit LDS spill requires an aligned workgroup stride");

    // Add a buffer binding for shared memory storage buffer.
    const u32 binding = static_cast<u32>(program.info.buffers.size());
    program.info.buffers.push_back(BufferResource{
        .used_types = used_types,
        .buffer_type = BufferType::SharedMemory,
        .is_written = true,
    });

    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (!IsSharedAccess(inst)) {
                continue;
            }
            IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
            const IR::U32 handle = ir.Imm32(binding);
            const IR::U32 offset = ir.IMul(ir.GetAttributeU32(IR::Attribute::WorkgroupIndex),
                                           ir.Imm32(shared_memory_size));
            const IR::U32 byte_address = ir.IAdd(IR::U32{inst.Arg(0)}, offset);
            // Buffer operations consume element indices; LDS consumes bytes.
            const IR::U32 address16 = ir.ShiftRightLogical(byte_address, ir.Imm32(1u));
            const IR::U32 address32 = ir.ShiftRightLogical(byte_address, ir.Imm32(2u));
            const IR::U32 address64 = ir.ShiftRightLogical(byte_address, ir.Imm32(3u));
            const bool wide = inst.GetOpcode() == IR::Opcode::LoadSharedU64 ||
                              (inst.NumArgs() > 1 && inst.Arg(1).Type() == IR::Type::U64);
            const IR::U32 address = wide ? address64 : address32;
            switch (inst.GetOpcode()) {
            case IR::Opcode::SharedAtomicIAdd32:
            case IR::Opcode::SharedAtomicIAdd64:
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicIAdd(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicISub32:
            case IR::Opcode::SharedAtomicISub64:
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicISub(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicIRSub32:
            case IR::Opcode::SharedAtomicIRSub64:
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicIRSub(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicSMin32:
            case IR::Opcode::SharedAtomicUMin32:
            case IR::Opcode::SharedAtomicSMin64:
            case IR::Opcode::SharedAtomicUMin64: {
                const bool is_signed = inst.GetOpcode() == IR::Opcode::SharedAtomicSMin32 ||
                                       inst.GetOpcode() == IR::Opcode::SharedAtomicSMin64;
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicIMin(handle, address, inst.Arg(1), is_signed, {}));
                continue;
            }
            case IR::Opcode::SharedAtomicSMax32:
            case IR::Opcode::SharedAtomicUMax32:
            case IR::Opcode::SharedAtomicSMax64:
            case IR::Opcode::SharedAtomicUMax64: {
                const bool is_signed = inst.GetOpcode() == IR::Opcode::SharedAtomicSMax32 ||
                                       inst.GetOpcode() == IR::Opcode::SharedAtomicSMax64;
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicIMax(handle, address, inst.Arg(1), is_signed, {}));
                continue;
            }
            case IR::Opcode::SharedAtomicFMin32:
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicFMin(handle, address32, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicFMax32:
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicFMax(handle, address32, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicInc32:
            case IR::Opcode::SharedAtomicInc64:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicInc(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicDec32:
            case IR::Opcode::SharedAtomicDec64:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicDec(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicAnd32:
            case IR::Opcode::SharedAtomicAnd64:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicAnd(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicOr32:
            case IR::Opcode::SharedAtomicOr64:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicOr(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicXor32:
            case IR::Opcode::SharedAtomicXor64:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicXor(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicSwap32:
            case IR::Opcode::SharedAtomicSwap64:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicSwap(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicWrap32:
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicWrap(handle, address, inst.Arg(1), inst.Arg(2), {}));
                continue;
            case IR::Opcode::SharedAtomicMaskedOr32:
            case IR::Opcode::SharedAtomicMaskedOr64:
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicMaskedOr(handle, address, inst.Arg(1), inst.Arg(2), {}));
                continue;
            case IR::Opcode::SharedAtomicFMinBits64:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicFMinBits64(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicFMaxBits64:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicFMaxBits64(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicFCmpSwapBits32:
            case IR::Opcode::SharedAtomicFCmpSwapBits64:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicFCmpSwapBits(handle, address, inst.Arg(1), inst.Arg(2), {}));
                continue;
            case IR::Opcode::SharedAtomicCmpSwap32:
            case IR::Opcode::SharedAtomicCmpSwap64:
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicCmpSwap(handle, address, inst.Arg(1), inst.Arg(2), {}));
                continue;
            case IR::Opcode::LoadSharedU16:
                inst.ReplaceUsesWithAndRemove(ir.LoadBufferU16(handle, address16, {}));
                break;
            case IR::Opcode::LoadSharedU32:
                inst.ReplaceUsesWithAndRemove(ir.LoadBufferU32(1, handle, address, {}));
                break;
            case IR::Opcode::LoadSharedU64:
                inst.ReplaceUsesWithAndRemove(ir.LoadBufferU64(handle, address, {}));
                break;
            case IR::Opcode::WriteSharedU16:
                ir.StoreBufferU16(handle, address16, IR::U16{inst.Arg(1)}, {});
                inst.Invalidate();
                break;
            case IR::Opcode::WriteSharedU32:
                ir.StoreBufferU32(1, handle, address, inst.Arg(1), {});
                inst.Invalidate();
                break;
            case IR::Opcode::WriteSharedU64:
                ir.StoreBufferU64(handle, address, IR::U64{inst.Arg(1)}, {});
                inst.Invalidate();
                break;
            default:
                UNREACHABLE();
            }
        }
    }
}

} // namespace Shader::Optimization
