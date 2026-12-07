// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include "common/logging/log.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
#include "shader_recompiler/ir/shared_memory.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"

namespace Shader::Optimization {

static bool IsSharedAccess(const IR::Inst& inst) {
    const auto opcode = inst.GetOpcode();
    switch (opcode) {
    case IR::Opcode::LoadSharedU8:
    case IR::Opcode::LoadSharedU16:
    case IR::Opcode::LoadSharedU32:
    case IR::Opcode::LoadSharedU64:
    case IR::Opcode::WriteSharedU8:
    case IR::Opcode::WriteSharedU16:
    case IR::Opcode::WriteSharedU32:
    case IR::Opcode::WriteSharedU64:
    case IR::Opcode::SharedAtomicIAdd32:
    case IR::Opcode::SharedAtomicISub32:
    case IR::Opcode::SharedAtomicSMin32:
    case IR::Opcode::SharedAtomicUMin32:
    case IR::Opcode::SharedAtomicSMax32:
    case IR::Opcode::SharedAtomicUMax32:
    case IR::Opcode::SharedAtomicInc32:
    case IR::Opcode::SharedAtomicDec32:
    case IR::Opcode::SharedAtomicAnd32:
    case IR::Opcode::SharedAtomicOr32:
    case IR::Opcode::SharedAtomicXor32:
    case IR::Opcode::SharedAtomicIAdd64:
    case IR::Opcode::SharedAtomicISub64:
    case IR::Opcode::SharedAtomicSMin64:
    case IR::Opcode::SharedAtomicUMin64:
    case IR::Opcode::SharedAtomicSMax64:
    case IR::Opcode::SharedAtomicUMax64:
    case IR::Opcode::SharedAtomicInc64:
    case IR::Opcode::SharedAtomicDec64:
    case IR::Opcode::SharedAtomicAnd64:
    case IR::Opcode::SharedAtomicOr64:
    case IR::Opcode::SharedAtomicXor64:
    case IR::Opcode::SharedAtomicRSub32:
    case IR::Opcode::SharedAtomicMaskOr32:
    case IR::Opcode::SharedAtomicSwap32:
    case IR::Opcode::SharedAtomicCmpSwap32:
    case IR::Opcode::SharedAtomicRSub64:
    case IR::Opcode::SharedAtomicMaskOr64:
    case IR::Opcode::SharedAtomicSwap64:
    case IR::Opcode::SharedAtomicCmpSwap64:
    case IR::Opcode::SharedAtomicFMin32:
    case IR::Opcode::SharedAtomicFMax32:
        return !inst.Flags<SharedMemory::Flags>().is_gds.Value() &&
               !inst.Flags<SharedMemory::Flags>().is_scratch.Value();
    default:
        return false;
    }
}

IR::Type CalculateSharedMemoryTypes(IR::Program& program, const Profile& profile) {
    IR::Type used_types{IR::Type::Void};
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (!IsSharedAccess(inst)) {
                continue;
            }
            switch (inst.GetOpcode()) {
            case IR::Opcode::SharedAtomicFMin32:
            case IR::Opcode::SharedAtomicFMax32:
                used_types |= profile.supports_shared_fp32_atomic_min_max ? IR::Type::F32 : IR::Type::U32;
                break;
            case IR::Opcode::LoadSharedU8:
            case IR::Opcode::WriteSharedU8:
                used_types |= IR::Type::U8;
                break;
            case IR::Opcode::LoadSharedU16:
            case IR::Opcode::WriteSharedU16:
                used_types |= IR::Type::U16;
                break;
            case IR::Opcode::LoadSharedU32:
            case IR::Opcode::WriteSharedU32:
            case IR::Opcode::SharedAtomicIAdd32:
            case IR::Opcode::SharedAtomicISub32:
            case IR::Opcode::SharedAtomicSMin32:
            case IR::Opcode::SharedAtomicUMin32:
            case IR::Opcode::SharedAtomicSMax32:
            case IR::Opcode::SharedAtomicUMax32:
            case IR::Opcode::SharedAtomicInc32:
            case IR::Opcode::SharedAtomicDec32:
            case IR::Opcode::SharedAtomicAnd32:
            case IR::Opcode::SharedAtomicOr32:
            case IR::Opcode::SharedAtomicXor32:
            case IR::Opcode::SharedAtomicRSub32:
            case IR::Opcode::SharedAtomicMaskOr32:
            case IR::Opcode::SharedAtomicSwap32:
            case IR::Opcode::SharedAtomicCmpSwap32:
                used_types |= IR::Type::U32;
                break;
            case IR::Opcode::LoadSharedU64:
            case IR::Opcode::WriteSharedU64:
            case IR::Opcode::SharedAtomicIAdd64:
            case IR::Opcode::SharedAtomicISub64:
            case IR::Opcode::SharedAtomicSMin64:
            case IR::Opcode::SharedAtomicUMin64:
            case IR::Opcode::SharedAtomicSMax64:
            case IR::Opcode::SharedAtomicUMax64:
            case IR::Opcode::SharedAtomicInc64:
            case IR::Opcode::SharedAtomicDec64:
            case IR::Opcode::SharedAtomicAnd64:
            case IR::Opcode::SharedAtomicOr64:
            case IR::Opcode::SharedAtomicXor64:
            case IR::Opcode::SharedAtomicRSub64:
            case IR::Opcode::SharedAtomicMaskOr64:
            case IR::Opcode::SharedAtomicSwap64:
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
    const auto used_types = CalculateSharedMemoryTypes(program, profile);
    bool spillable = true;
    bool has_float_atomics = false;
    bool has_int64_atomics = false;
    bool has_ordered_count = false;
    for (auto* block : program.blocks) {
        for (const auto& inst : block->Instructions()) {
            has_ordered_count |= inst.GetOpcode() == IR::Opcode::SerialOrderedCount;
            if (!IsSharedAccess(inst)) {
                continue;
            }
            switch (inst.GetOpcode()) {
            case IR::Opcode::SharedAtomicFMin32:
            case IR::Opcode::SharedAtomicFMax32:
                has_float_atomics = true;
                break;
            case IR::Opcode::SharedAtomicIAdd64:
            case IR::Opcode::SharedAtomicISub64:
            case IR::Opcode::SharedAtomicSMin64:
            case IR::Opcode::SharedAtomicUMin64:
            case IR::Opcode::SharedAtomicSMax64:
            case IR::Opcode::SharedAtomicUMax64:
            case IR::Opcode::SharedAtomicAnd64:
            case IR::Opcode::SharedAtomicOr64:
            case IR::Opcode::SharedAtomicXor64:
            case IR::Opcode::SharedAtomicRSub64:
            case IR::Opcode::SharedAtomicMaskOr64:
            case IR::Opcode::SharedAtomicSwap64:
            case IR::Opcode::SharedAtomicCmpSwap64:
            case IR::Opcode::SharedAtomicInc64:
            case IR::Opcode::SharedAtomicDec64:
                has_int64_atomics = true;
                spillable &= profile.supports_buffer_int64_atomics;
                break;
            default:
                break;
            }
        }
    }
    // Logical wave64 collectives and reconvergence use one u32 per invocation
    // (or two words per logical wave for ordered count). Reserve this space
    // before choosing the guest LDS backing so full guest LDS cannot force a
    // silent native-wave32 fallback. Use the existing storage-buffer spill.
    const auto [x, y, z] = runtime_info.hw.cs.workgroup_size;
    const u32 threads = x * y * z;
    const u32 ordered_words = has_ordered_count && (profile.subgroup_size != 64 || threads > 64)
        ? ((threads + 63) / 64) * 2 : 0;
    const u32 wave_words = profile.subgroup_size != 0 && profile.subgroup_size != 64
        ? threads : 0;
    const u32 scratch = std::max(wave_words, ordered_words) * sizeof(u32);
    const u64 required = u64{Common::AlignUp(shared_memory_size, 4)} + scratch;
    // The profile does not separately advertise the 8-bit workgroup
    // explicit-layout feature. Keep byte accesses in typed storage instead.
    const bool native_layout = False(used_types & IR::Type::U8) &&
        (profile.supports_workgroup_explicit_memory_layout ||
         std::popcount(static_cast<u32>(used_types)) == 1);
    const bool native_atomics = !has_int64_atomics || profile.supports_shared_int64_atomics;
    if (used_types == IR::Type::Void ||
        (required <= profile.max_shared_memory_size && native_layout && native_atomics)) {
        return;
    }
    if (!spillable) {
        // Do not narrow guest 64-bit atomics merely to reserve optional scratch.
        // Preserve native LDS if it fits and let wave lowering check its budget.
        if (shared_memory_size > profile.max_shared_memory_size || !native_layout ||
            !native_atomics) {
            LOG_ERROR(Render_Recompiler, "Guest LDS cannot be spilled without equivalent 64-bit atomics");
            program.info.translation_failed = true;
        }
        return;
    }
    auto buffer_types = used_types;
    if (has_float_atomics) {
        buffer_types |= profile.supports_buffer_fp32_atomic_min_max ? IR::Type::F32 : IR::Type::U32;
    }

    // Add a buffer binding for shared memory storage buffer.
    const u32 binding = static_cast<u32>(program.info.buffers.size());
    program.info.buffers.push_back(BufferResource{
        .used_types = buffer_types,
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
            // Shared memory offsets are byte addresses, while the already
            // resource-patched buffer IR consumes element indices. In
            // particular, do not multiply the per-workgroup stride again.
            u32 shift = 2;
            switch (inst.GetOpcode()) {
            case IR::Opcode::LoadSharedU8:
            case IR::Opcode::WriteSharedU8:
                shift = 0;
                break;
            case IR::Opcode::LoadSharedU16:
            case IR::Opcode::WriteSharedU16:
                shift = 1;
                break;
            case IR::Opcode::LoadSharedU64:
            case IR::Opcode::WriteSharedU64:
            case IR::Opcode::SharedAtomicIAdd64:
            case IR::Opcode::SharedAtomicISub64:
            case IR::Opcode::SharedAtomicSMin64:
            case IR::Opcode::SharedAtomicUMin64:
            case IR::Opcode::SharedAtomicSMax64:
            case IR::Opcode::SharedAtomicUMax64:
            case IR::Opcode::SharedAtomicInc64:
            case IR::Opcode::SharedAtomicDec64:
            case IR::Opcode::SharedAtomicAnd64:
            case IR::Opcode::SharedAtomicOr64:
            case IR::Opcode::SharedAtomicXor64:
            case IR::Opcode::SharedAtomicRSub64:
            case IR::Opcode::SharedAtomicMaskOr64:
            case IR::Opcode::SharedAtomicSwap64:
            case IR::Opcode::SharedAtomicCmpSwap64:
                shift = 3;
                break;
            default:
                break;
            }
            const IR::U32 byte_address = ir.IAdd(IR::U32{inst.Arg(0)}, offset);
            const IR::U32 address = ir.ShiftRightLogical(byte_address, ir.Imm32(shift));
            switch (inst.GetOpcode()) {
            case IR::Opcode::SharedAtomicIAdd32:
            case IR::Opcode::SharedAtomicIAdd64:
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicIAdd(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicFMin32:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicFMin(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicFMax32:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicFMax(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicISub32:
            case IR::Opcode::SharedAtomicISub64:
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicISub(handle, address, inst.Arg(1), {}));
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
            case IR::Opcode::SharedAtomicRSub32:
            case IR::Opcode::SharedAtomicRSub64:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicRSub(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicMaskOr32:
            case IR::Opcode::SharedAtomicMaskOr64:
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicMaskOr(handle, address, inst.Arg(1), inst.Arg(2), {}));
                continue;
            case IR::Opcode::SharedAtomicSwap32:
            case IR::Opcode::SharedAtomicSwap64:
                inst.ReplaceUsesWithAndRemove(ir.BufferAtomicSwap(handle, address, inst.Arg(1), {}));
                continue;
            case IR::Opcode::SharedAtomicCmpSwap32:
            case IR::Opcode::SharedAtomicCmpSwap64:
                inst.ReplaceUsesWithAndRemove(
                    ir.BufferAtomicCmpSwap(handle, address, inst.Arg(1), inst.Arg(2), {}));
                continue;
            case IR::Opcode::LoadSharedU8:
                inst.ReplaceUsesWithAndRemove(ir.LoadBufferU8(handle, address, {}));
                break;
            case IR::Opcode::LoadSharedU16:
                inst.ReplaceUsesWithAndRemove(ir.LoadBufferU16(handle, address, {}));
                break;
            case IR::Opcode::LoadSharedU32:
                inst.ReplaceUsesWithAndRemove(ir.LoadBufferU32(1, handle, address, {}));
                break;
            case IR::Opcode::LoadSharedU64:
                inst.ReplaceUsesWithAndRemove(ir.LoadBufferU64(handle, address, {}));
                break;
            case IR::Opcode::WriteSharedU8:
                ir.StoreBufferU8(handle, address, IR::U8{inst.Arg(1)}, {});
                inst.Invalidate();
                break;
            case IR::Opcode::WriteSharedU16:
                ir.StoreBufferU16(handle, address, IR::U16{inst.Arg(1)}, {});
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
