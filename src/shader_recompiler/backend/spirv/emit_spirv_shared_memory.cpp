// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"
#include "shader_recompiler/ir/microinstruction.h"
#include "shader_recompiler/ir/shared_memory.h"

namespace Shader::Backend::SPIRV {

using PointerType = EmitContext::PointerType;
using SharedFlags = SharedMemory::Flags;

static std::pair<Id, Id> FragmentLdsPointer(EmitContext& ctx, Id address) {
    const auto valid = ctx.OpULessThan(ctx.U1[1], address,
                                      ctx.ConstU32(EmitContext::FragmentLdsBytes));
    const auto index = ctx.OpShiftRightLogical(ctx.U32[1], address, ctx.ConstU32(2));
    const auto safe = ctx.OpSelect(ctx.U32[1], valid, index, ctx.u32_zero_value);
    return {ctx.OpAccessChain(ctx.fragment_lds_u32_pointer, ctx.fragment_lds, safe), valid};
}

Id EmitFragmentLdsLoad(EmitContext& ctx, Id address) {
    const auto [ptr, valid] = FragmentLdsPointer(ctx, address);
    const auto value = ctx.OpLoad(ctx.U32[1], ptr);
    return ctx.OpSelect(ctx.U32[1], valid, value, ctx.u32_zero_value);
}

void EmitFragmentLdsStore(EmitContext& ctx, Id address, Id value, Id active) {
    // At a proven converged site, mirror each EXEC-active quad lane's write
    // into all four private LDS arrays. Later divergent reads are local loads.
    const auto scope = ctx.ConstU32(static_cast<u32>(spv::Scope::Subgroup));
    const auto mask = ctx.OpSelect(ctx.U32[1], active, ctx.u32_one_value, ctx.u32_zero_value);
    for (u32 lane = 0; lane < 4; ++lane) {
        const auto id = ctx.ConstU32(lane);
        const auto a = ctx.OpGroupNonUniformQuadBroadcast(ctx.U32[1], scope, address, id);
        const auto v = ctx.OpGroupNonUniformQuadBroadcast(ctx.U32[1], scope, value, id);
        const auto m = ctx.OpGroupNonUniformQuadBroadcast(ctx.U32[1], scope, mask, id);
        const auto [ptr, valid] = FragmentLdsPointer(ctx, a);
        const auto write = ctx.OpLogicalAnd(ctx.U1[1], valid,
            ctx.OpINotEqual(ctx.U1[1], m, ctx.u32_zero_value));
        const auto old = ctx.OpLoad(ctx.U32[1], ptr);
        ctx.OpStore(ptr, ctx.OpSelect(ctx.U32[1], write, v, old));
    }
}

Id EmitLoadSharedU8(EmitContext& ctx, IR::Inst* inst, Id offset) {
    bool is_scratch = inst->Flags<SharedFlags>().is_scratch.Value();
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U8, is_scratch);
    return ctx.OpLoad(ctx.U8, pointer);
}

Id EmitLoadSharedU16(EmitContext& ctx, IR::Inst* inst, Id offset) {
    bool is_scratch = inst->Flags<SharedFlags>().is_scratch.Value();
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U16, is_scratch);
    return ctx.OpLoad(ctx.U16, pointer);
}

Id EmitLoadSharedU32(EmitContext& ctx, IR::Inst* inst, Id offset) {
    bool is_scratch = inst->Flags<SharedFlags>().is_scratch.Value();
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U32, is_scratch);
    return ctx.OpLoad(ctx.U32[1], pointer);
}

Id EmitLoadSharedU64(EmitContext& ctx, IR::Inst* inst, Id offset) {
    bool is_scratch = inst->Flags<SharedFlags>().is_scratch.Value();
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U64, is_scratch);
    return ctx.OpLoad(ctx.U64, pointer);
}

void EmitWriteSharedU8(EmitContext& ctx, IR::Inst* inst, Id offset, Id value) {
    bool is_scratch = inst->Flags<SharedFlags>().is_scratch.Value();
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U8, is_scratch);
    ctx.OpStore(pointer, value);
}

void EmitWriteSharedU16(EmitContext& ctx, IR::Inst* inst, Id offset, Id value) {
    bool is_scratch = inst->Flags<SharedFlags>().is_scratch.Value();
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U16, is_scratch);
    ctx.OpStore(pointer, value);
}

void EmitWriteSharedU32(EmitContext& ctx, IR::Inst* inst, Id offset, Id value) {
    bool is_scratch = inst->Flags<SharedFlags>().is_scratch.Value();
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U32, is_scratch);
    ctx.OpStore(pointer, value);
}

void EmitWriteSharedU64(EmitContext& ctx, IR::Inst* inst, Id offset, Id value) {
    bool is_scratch = inst->Flags<SharedFlags>().is_scratch.Value();
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U64, is_scratch);
    ctx.OpStore(pointer, value);
}

} // namespace Shader::Backend::SPIRV
