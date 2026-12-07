// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/ir/shared_memory.h"
#include "shader_recompiler/ir/microinstruction.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

namespace {
using PointerType = EmitContext::PointerType;
using PointerSize = EmitContext::PointerSize;

using AtomicFunc = Id (Sirit::Module::*)(Id, Id, Id, Id, Id);
using AtomicIncDecFunc = Id (Sirit::Module::*)(Id, Id, Id, Id);
using AtomicCmpSwpFunc = Id (Sirit::Module::*)(Id, Id, Id, Id, Id, Id, Id);

static std::pair<Id, Id> SharedAtomicArgs(EmitContext& ctx) {
    const Id scope{ctx.ConstU32(static_cast<u32>(spv::Scope::Workgroup))};
    const Id semantics{ctx.u32_zero_value};
    return {scope, semantics};
}

static std::pair<Id, Id> BufferAtomicArgs(EmitContext& ctx) {
    const Id scope{ctx.ConstU32(static_cast<u32>(spv::Scope::Device))};
    const Id semantics{ctx.u32_zero_value};
    return {scope, semantics};
}

Id FixImageAtomicCoords(EmitContext& ctx, Id coords, AmdGpu::ImageType image_type);

static Id GetImageAtomicPointer(EmitContext& ctx, u32 handle, Id coords, bool is_float) {
    const auto& texture = ctx.images[handle & 0xFFFF];
    const Id spv_pointer_type = is_float ? ctx.image_f32 : ctx.image_u32;
    const Id fixed_coords = FixImageAtomicCoords(ctx, coords, texture.view_type);
    return ctx.OpImageTexelPointer(spv_pointer_type, texture.id, fixed_coords, ctx.u32_zero_value);
}

static Id SharedAtomicB32(EmitContext& ctx, Id offset, Id value, AtomicFunc atomic_func,
                          bool is_float = false) {
    const Id type = is_float ? ctx.F32[1] : ctx.U32[1];
    PointerType pointer_type = is_float ? PointerType::F32 : PointerType::U32;
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, pointer_type);
    const auto [scope, semantics]{SharedAtomicArgs(ctx)};
    return (ctx.*atomic_func)(type, pointer, scope, semantics, value);
}

// GCN INC/DEC wrap at the supplied unsigned limit, unlike SPIR-V
// AtomicIIncrement/Decrement. Retry compare/exchange when another lane wins.
// All non-native read/modify/write atomics must retry against the actual
// observed word. A load followed by a separate store loses updates when
// multiple guest lanes address the same LDS/GDS/buffer location.
template <typename Transform>
Id AtomicTransform(EmitContext& ctx, Id type, Id pointer, Id scope, Id semantics,
                   Transform&& transform) {
    const auto zero = ctx.ConstantNull(type);
    const auto initial = ctx.OpAtomicIAdd(type, pointer, scope, semantics, zero);
    const auto header = ctx.OpLabel();
    const auto body = ctx.OpLabel();
    const auto retry = ctx.OpLabel();
    const auto done = ctx.OpLabel();
    const auto expected_var = ctx.DefineVariable(type, std::nullopt, spv::StorageClass::Private,
                                                 zero);
    ctx.OpStore(expected_var, initial);
    ctx.OpBranch(header);
    ctx.AddLabel(header);
    ctx.OpLoopMerge(done, retry, spv::LoopControlMask::MaskNone);
    ctx.OpBranch(body);
    ctx.AddLabel(body);
    const auto expected = ctx.OpLoad(type, expected_var);
    const auto desired = transform(expected);
    const auto actual = ctx.OpAtomicCompareExchange(type, pointer, scope, semantics,
                                                    semantics, desired, expected);
    ctx.OpStore(expected_var, actual);
    ctx.OpBranchConditional(ctx.OpIEqual(ctx.U1[1], actual, expected), done, retry);
    ctx.AddLabel(retry);
    ctx.OpBranch(header);
    ctx.AddLabel(done);
    return actual;
}

Id BoundedAtomic(EmitContext& ctx, Id type, Id pointer, Id scope, Id semantics,
                 Id limit, bool increment) {
    const auto zero = ctx.ConstantNull(type);
    const auto one = type == ctx.U64 ? ctx.Constant(ctx.U64, u64{1}) : ctx.u32_one_value;
    return AtomicTransform(ctx, type, pointer, scope, semantics, [&](Id expected) {
        const auto at_limit = increment ? ctx.OpUGreaterThanEqual(ctx.U1[1], expected, limit) :
            ctx.OpLogicalOr(ctx.U1[1], ctx.OpIEqual(ctx.U1[1], expected, zero),
                            ctx.OpUGreaterThan(ctx.U1[1], expected, limit));
        const auto changed = increment ? ctx.OpIAdd(type, expected, one) :
                                         ctx.OpISub(type, expected, one);
        return ctx.OpSelect(type, at_limit, increment ? zero : limit, changed);
    });
}


Id SharedAtomicU32IncDec(EmitContext& ctx, Id offset, AtomicIncDecFunc atomic_func) {
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U32);
    const auto [scope, semantics]{SharedAtomicArgs(ctx)};
    return (ctx.*atomic_func)(ctx.U32[1], pointer, scope, semantics);
}

Id SharedAtomicU64(EmitContext& ctx, Id offset, Id value, AtomicFunc atomic_func) {
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U64);
    const auto [scope, semantics]{SharedAtomicArgs(ctx)};
    return (ctx.*atomic_func)(ctx.U64, pointer, scope, semantics, value);
}

Id SharedAtomicU64IncDec(EmitContext& ctx, Id offset, AtomicIncDecFunc atomic_func) {
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U64);
    const auto [scope, semantics]{SharedAtomicArgs(ctx)};
    return (ctx.*atomic_func)(ctx.U64, pointer, scope, semantics);
}

Id SharedAtomicU32CmpSwap(EmitContext& ctx, Id offset, Id value, Id cmp_value) {
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U32);
    const auto [scope, semantics]{SharedAtomicArgs(ctx)};
    return ctx.OpAtomicCompareExchange(ctx.U32[1], pointer, scope, semantics, semantics, value,
                                       cmp_value);
}

Id SharedAtomicU64CmpSwap(EmitContext& ctx, Id offset, Id value, Id cmp_value) {
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U64);
    const auto [scope, semantics]{SharedAtomicArgs(ctx)};
    return ctx.OpAtomicCompareExchange(ctx.U64, pointer, scope, semantics, semantics, value,
                                       cmp_value);
}

Id BufferAtomicB32(EmitContext& ctx, u32 handle, Id address, Id value, AtomicFunc atomic_func,
                   bool is_float = false) {
    const Id type = is_float ? ctx.F32[1] : ctx.U32[1];
    PointerType pointer_type = is_float ? PointerType::F32 : PointerType::U32;
    const Id ptr = ctx.EmitBufferAccess(handle, address, pointer_type);
    const auto [scope, semantics]{BufferAtomicArgs(ctx)};
    return (ctx.*atomic_func)(type, ptr, scope, semantics, value);
}

Id BufferAtomicU32IncDec(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address,
                         AtomicIncDecFunc atomic_func) {
    const Id ptr = ctx.EmitBufferAccess(handle, address, PointerType::U32);
    const auto [scope, semantics]{BufferAtomicArgs(ctx)};
    return (ctx.*atomic_func)(ctx.U32[1], ptr, scope, semantics);
}

Id BufferAtomicU32CmpSwap(EmitContext& ctx, u32 handle, Id address, Id value, Id cmp_value,
                          AtomicCmpSwpFunc atomic_func) {
    const Id ptr = ctx.EmitBufferAccess(handle, address, PointerType::U32);
    const auto [scope, semantics]{BufferAtomicArgs(ctx)};
    return (ctx.*atomic_func)(ctx.U32[1], ptr, scope, semantics, semantics, value, cmp_value);
}

Id BufferAtomicU64(EmitContext& ctx, u32 handle, Id address, Id value, AtomicFunc atomic_func) {
    const Id ptr = ctx.EmitBufferAccess(handle, address, PointerType::U64);
    const auto [scope, semantics]{BufferAtomicArgs(ctx)};
    return (ctx.*atomic_func)(ctx.U64, ptr, scope, semantics, value);
}

Id FixImageAtomicCoords(EmitContext& ctx, Id coords, AmdGpu::ImageType image_type) {
    switch (image_type) {
    case AmdGpu::ImageType::Color1D: {
        // Lowered to 2D with height 1
        const auto x = coords;
        return ctx.OpCompositeConstruct(ctx.U32[2], x, ctx.u32_zero_value);
    }
    case AmdGpu::ImageType::Color1DArray: {
        // Lowered to 2D array with height 1
        const auto x = ctx.OpCompositeExtract(ctx.U32[1], coords, 0U);
        const auto slice = ctx.OpCompositeExtract(ctx.U32[1], coords, 1U);
        return ctx.OpCompositeConstruct(ctx.U32[3], x, ctx.u32_zero_value, slice);
    }
    default:
        return coords;
    }
}

Id ImageAtomicB32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value,
                  AtomicFunc atomic_func, bool is_float = false) {
    const Id pointer{GetImageAtomicPointer(ctx, handle, coords, is_float)};
    const auto [scope, semantics]{BufferAtomicArgs(ctx)};
    return (ctx.*atomic_func)(is_float ? ctx.F32[1] : ctx.U32[1], pointer, scope, semantics, value);
}

Id ImageAtomicU32CmpSwap(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value,
                         Id cmp_value, AtomicCmpSwpFunc atomic_func) {
    const Id pointer{GetImageAtomicPointer(ctx, handle, coords, false)};
    const auto [scope, semantics]{BufferAtomicArgs(ctx)};
    return (ctx.*atomic_func)(ctx.U32[1], pointer, scope, semantics, semantics, value, cmp_value);
}
} // Anonymous namespace

Id EmitSharedAtomicIAdd32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicB32(ctx, offset, value, &Sirit::Module::OpAtomicIAdd);
}

Id EmitSharedAtomicIAdd64(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicU64(ctx, offset, value, &Sirit::Module::OpAtomicIAdd);
}

Id EmitSharedAtomicUMax32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicB32(ctx, offset, value, &Sirit::Module::OpAtomicUMax);
}

Id EmitSharedAtomicUMax64(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicU64(ctx, offset, value, &Sirit::Module::OpAtomicUMax);
}

Id EmitSharedAtomicSMax32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicB32(ctx, offset, value, &Sirit::Module::OpAtomicSMax);
}

Id EmitSharedAtomicSMax64(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicU64(ctx, offset, value, &Sirit::Module::OpAtomicSMax);
}

Id EmitSharedAtomicUMin32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicB32(ctx, offset, value, &Sirit::Module::OpAtomicUMin);
}

Id EmitSharedAtomicUMin64(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicU64(ctx, offset, value, &Sirit::Module::OpAtomicUMin);
}

Id EmitSharedAtomicSMin32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicB32(ctx, offset, value, &Sirit::Module::OpAtomicSMin);
}

Id EmitSharedAtomicSMin64(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicU64(ctx, offset, value, &Sirit::Module::OpAtomicSMin);
}

Id EmitSharedAtomicAnd32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicB32(ctx, offset, value, &Sirit::Module::OpAtomicAnd);
}

Id EmitSharedAtomicAnd64(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicU64(ctx, offset, value, &Sirit::Module::OpAtomicAnd);
}

Id EmitSharedAtomicOr32(EmitContext& ctx, IR::Inst* inst, Id offset, Id value) {
    const bool scratch = inst->Flags<SharedMemory::Flags>().is_scratch.Value();
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U32, scratch);
    const auto [scope, semantics] = SharedAtomicArgs(ctx);
    return ctx.OpAtomicOr(ctx.U32[1], pointer, scope, semantics, value);
}

Id EmitSharedAtomicOr64(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicU64(ctx, offset, value, &Sirit::Module::OpAtomicOr);
}

Id EmitSharedAtomicXor32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicB32(ctx, offset, value, &Sirit::Module::OpAtomicXor);
}

Id EmitSharedAtomicXor64(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicU64(ctx, offset, value, &Sirit::Module::OpAtomicXor);
}

Id EmitSharedAtomicISub32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicB32(ctx, offset, value, &Sirit::Module::OpAtomicISub);
}

Id EmitSharedAtomicISub64(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicU64(ctx, offset, value, &Sirit::Module::OpAtomicISub);
}

Id EmitSharedAtomicRSub32(EmitContext& ctx, Id offset, Id value) {
    const auto pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U32);
    const auto [scope, semantics] = SharedAtomicArgs(ctx);
    const auto type = ctx.U32[1];
    return AtomicTransform(ctx, type, pointer, scope, semantics, [&](Id expected) {
        return ctx.OpISub(type, value, expected);
    });
}

Id EmitSharedAtomicMaskOr32(EmitContext& ctx, Id offset, Id mask, Id value) {
    const auto pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U32);
    const auto [scope, semantics] = SharedAtomicArgs(ctx);
    const auto type = ctx.U32[1];
    return AtomicTransform(ctx, type, pointer, scope, semantics, [&](Id expected) {
        const auto preserved = ctx.OpBitwiseAnd(type, expected, ctx.OpNot(type, mask));
        const auto replacement = ctx.OpBitwiseAnd(type, value, mask);
        return ctx.OpBitwiseOr(type, preserved, replacement);
    });
}

Id EmitSharedAtomicRSub64(EmitContext& ctx, Id offset, Id value) {
    const auto pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U64);
    const auto [scope, semantics] = SharedAtomicArgs(ctx);
    const auto type = ctx.U64;
    return AtomicTransform(ctx, type, pointer, scope, semantics, [&](Id expected) {
        return ctx.OpISub(type, value, expected);
    });
}

Id EmitSharedAtomicMaskOr64(EmitContext& ctx, Id offset, Id mask, Id value) {
    const auto pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U64);
    const auto [scope, semantics] = SharedAtomicArgs(ctx);
    const auto type = ctx.U64;
    return AtomicTransform(ctx, type, pointer, scope, semantics, [&](Id expected) {
        const auto preserved = ctx.OpBitwiseAnd(type, expected, ctx.OpNot(type, mask));
        const auto replacement = ctx.OpBitwiseAnd(type, value, mask);
        return ctx.OpBitwiseOr(type, preserved, replacement);
    });
}

Id EmitSharedAtomicSwap32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicB32(ctx, offset, value, &Sirit::Module::OpAtomicExchange);
}

Id EmitSharedAtomicSwap64(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicU64(ctx, offset, value, &Sirit::Module::OpAtomicExchange);
}

Id EmitSharedAtomicCmpSwap32(EmitContext& ctx, Id offset, Id value, Id cmp_value) {
    return SharedAtomicU32CmpSwap(ctx, offset, value, cmp_value);
}

Id EmitSharedAtomicCmpSwap64(EmitContext& ctx, Id offset, Id value, Id cmp_value) {
    return SharedAtomicU64CmpSwap(ctx, offset, value, cmp_value);
}

Id EmitSharedAtomicInc32(EmitContext& ctx, Id offset, Id limit) {
    const auto ptr = ctx.EmitSharedMemoryAccess(offset, PointerType::U32);
    const auto [scope, semantics] = SharedAtomicArgs(ctx);
    return BoundedAtomic(ctx, ctx.U32[1], ptr, scope, semantics, limit, true);
}

Id EmitSharedAtomicInc64(EmitContext& ctx, Id offset, Id limit) {
    const auto ptr = ctx.EmitSharedMemoryAccess(offset, PointerType::U64);
    const auto [scope, semantics] = SharedAtomicArgs(ctx);
    return BoundedAtomic(ctx, ctx.U64, ptr, scope, semantics, limit, true);
}

Id EmitSharedAtomicDec32(EmitContext& ctx, Id offset, Id limit) {
    const auto ptr = ctx.EmitSharedMemoryAccess(offset, PointerType::U32);
    const auto [scope, semantics] = SharedAtomicArgs(ctx);
    return BoundedAtomic(ctx, ctx.U32[1], ptr, scope, semantics, limit, false);
}

Id EmitSharedAtomicDec64(EmitContext& ctx, Id offset, Id limit) {
    const auto ptr = ctx.EmitSharedMemoryAccess(offset, PointerType::U64);
    const auto [scope, semantics] = SharedAtomicArgs(ctx);
    return BoundedAtomic(ctx, ctx.U64, ptr, scope, semantics, limit, false);
}

Id EmitBufferAtomicIAdd32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, handle, address, value, &Sirit::Module::OpAtomicIAdd);
}

Id EmitBufferAtomicIAdd64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, handle, address, value, &Sirit::Module::OpAtomicIAdd);
}

Id EmitBufferAtomicISub32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, handle, address, value, &Sirit::Module::OpAtomicISub);
}

Id EmitBufferAtomicISub64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, handle, address, value, &Sirit::Module::OpAtomicISub);
}

Id EmitBufferAtomicSMin32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, handle, address, value, &Sirit::Module::OpAtomicSMin);
}

Id EmitBufferAtomicSMin64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, handle, address, value, &Sirit::Module::OpAtomicSMin);
}

Id EmitBufferAtomicUMin32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, handle, address, value, &Sirit::Module::OpAtomicUMin);
}

Id EmitBufferAtomicUMin64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, handle, address, value, &Sirit::Module::OpAtomicUMin);
}

Id EmitBufferAtomicSMax32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, handle, address, value, &Sirit::Module::OpAtomicSMax);
}

Id EmitBufferAtomicSMax64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, handle, address, value, &Sirit::Module::OpAtomicSMax);
}

Id EmitBufferAtomicUMax32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, handle, address, value, &Sirit::Module::OpAtomicUMax);
}

Id EmitBufferAtomicUMax64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, handle, address, value, &Sirit::Module::OpAtomicUMax);
}

Id EmitBufferAtomicInc32(EmitContext& ctx, IR::Inst*, u32 handle, Id address, Id limit) {
    const auto ptr = ctx.EmitBufferAccess(handle, address, PointerType::U32);
    const auto [scope, semantics] = BufferAtomicArgs(ctx);
    return BoundedAtomic(ctx, ctx.U32[1], ptr, scope, semantics, limit, true);
}

Id EmitBufferAtomicInc64(EmitContext& ctx, IR::Inst*, u32 handle, Id address, Id limit) {
    const auto ptr = ctx.EmitBufferAccess(handle, address, PointerType::U64);
    const auto [scope, semantics] = BufferAtomicArgs(ctx);
    return BoundedAtomic(ctx, ctx.U64, ptr, scope, semantics, limit, true);
}

Id EmitBufferAtomicDec32(EmitContext& ctx, IR::Inst*, u32 handle, Id address, Id limit) {
    const auto ptr = ctx.EmitBufferAccess(handle, address, PointerType::U32);
    const auto [scope, semantics] = BufferAtomicArgs(ctx);
    return BoundedAtomic(ctx, ctx.U32[1], ptr, scope, semantics, limit, false);
}

Id EmitBufferAtomicDec64(EmitContext& ctx, IR::Inst*, u32 handle, Id address, Id limit) {
    const auto ptr = ctx.EmitBufferAccess(handle, address, PointerType::U64);
    const auto [scope, semantics] = BufferAtomicArgs(ctx);
    return BoundedAtomic(ctx, ctx.U64, ptr, scope, semantics, limit, false);
}

Id EmitBufferAtomicAnd32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, handle, address, value, &Sirit::Module::OpAtomicAnd);
}

Id EmitBufferAtomicAnd64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, handle, address, value, &Sirit::Module::OpAtomicAnd);
}

Id EmitBufferAtomicOr32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, handle, address, value, &Sirit::Module::OpAtomicOr);
}

Id EmitBufferAtomicOr64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, handle, address, value, &Sirit::Module::OpAtomicOr);
}

Id EmitBufferAtomicXor32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, handle, address, value, &Sirit::Module::OpAtomicXor);
}

Id EmitBufferAtomicXor64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, handle, address, value, &Sirit::Module::OpAtomicXor);
}

Id EmitBufferAtomicRSub32(EmitContext& ctx, IR::Inst*, u32 handle, Id address, Id value) {
    const auto pointer = ctx.EmitBufferAccess(handle, address, PointerType::U32);
    const auto [scope, semantics] = BufferAtomicArgs(ctx);
    const auto type = ctx.U32[1];
    return AtomicTransform(ctx, type, pointer, scope, semantics, [&](Id expected) {
        return ctx.OpISub(type, value, expected);
    });
}

Id EmitBufferAtomicMaskOr32(EmitContext& ctx, IR::Inst*, u32 handle, Id address, Id mask, Id value) {
    const auto pointer = ctx.EmitBufferAccess(handle, address, PointerType::U32);
    const auto [scope, semantics] = BufferAtomicArgs(ctx);
    const auto type = ctx.U32[1];
    return AtomicTransform(ctx, type, pointer, scope, semantics, [&](Id expected) {
        const auto preserved = ctx.OpBitwiseAnd(type, expected, ctx.OpNot(type, mask));
        const auto replacement = ctx.OpBitwiseAnd(type, value, mask);
        return ctx.OpBitwiseOr(type, preserved, replacement);
    });
}

Id EmitBufferAtomicRSub64(EmitContext& ctx, IR::Inst*, u32 handle, Id address, Id value) {
    const auto pointer = ctx.EmitBufferAccess(handle, address, PointerType::U64);
    const auto [scope, semantics] = BufferAtomicArgs(ctx);
    const auto type = ctx.U64;
    return AtomicTransform(ctx, type, pointer, scope, semantics, [&](Id expected) {
        return ctx.OpISub(type, value, expected);
    });
}

Id EmitBufferAtomicMaskOr64(EmitContext& ctx, IR::Inst*, u32 handle, Id address, Id mask, Id value) {
    const auto pointer = ctx.EmitBufferAccess(handle, address, PointerType::U64);
    const auto [scope, semantics] = BufferAtomicArgs(ctx);
    const auto type = ctx.U64;
    return AtomicTransform(ctx, type, pointer, scope, semantics, [&](Id expected) {
        const auto preserved = ctx.OpBitwiseAnd(type, expected, ctx.OpNot(type, mask));
        const auto replacement = ctx.OpBitwiseAnd(type, value, mask);
        return ctx.OpBitwiseOr(type, preserved, replacement);
    });
}

Id EmitBufferAtomicSwap32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, handle, address, value, &Sirit::Module::OpAtomicExchange);
}

Id EmitBufferAtomicSwap64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, handle, address, value, &Sirit::Module::OpAtomicExchange);
}

Id EmitBufferAtomicCmpSwap32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value,
                             Id cmp_value) {
    return BufferAtomicU32CmpSwap(ctx, handle, address, value, cmp_value,
                                  &Sirit::Module::OpAtomicCompareExchange);
}

Id EmitBufferAtomicCmpSwap64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value,
                             Id cmp_value) {
    const Id ptr = ctx.EmitBufferAccess(handle, address, PointerType::U64);
    const auto [scope, semantics]{BufferAtomicArgs(ctx)};
    return ctx.OpAtomicCompareExchange(ctx.U64, ptr, scope, semantics, semantics, value,
                                       cmp_value);
}

Id EmitBufferAtomicFCmpSwap32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value,
                              Id cmp_value) {
    const auto u32_value = ctx.OpBitcast(ctx.U32[1], value);
    const auto u32_cmp = ctx.OpBitcast(ctx.U32[1], cmp_value);
    const auto result = BufferAtomicU32CmpSwap(ctx, handle, address, u32_value, u32_cmp,
                                               &Sirit::Module::OpAtomicCompareExchange);
    return ctx.OpBitcast(ctx.F32[1], result);
}

Id EmitImageAtomicIAdd32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {
    return ImageAtomicB32(ctx, inst, handle, coords, value, &Sirit::Module::OpAtomicIAdd);
}

Id EmitImageAtomicSMin32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {
    return ImageAtomicB32(ctx, inst, handle, coords, value, &Sirit::Module::OpAtomicSMin);
}

Id EmitImageAtomicUMin32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {
    return ImageAtomicB32(ctx, inst, handle, coords, value, &Sirit::Module::OpAtomicUMin);
}

Id EmitImageAtomicSMax32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {
    return ImageAtomicB32(ctx, inst, handle, coords, value, &Sirit::Module::OpAtomicSMax);
}

Id EmitImageAtomicUMax32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {
    return ImageAtomicB32(ctx, inst, handle, coords, value, &Sirit::Module::OpAtomicUMax);
}

Id EmitImageAtomicInc32(EmitContext& ctx, IR::Inst*, u32 handle, Id coords, Id limit) {
    const auto ptr = GetImageAtomicPointer(ctx, handle, coords, false);
    const auto [scope, semantics] = BufferAtomicArgs(ctx);
    return BoundedAtomic(ctx, ctx.U32[1], ptr, scope, semantics, limit, true);
}

Id EmitImageAtomicDec32(EmitContext& ctx, IR::Inst*, u32 handle, Id coords, Id limit) {
    const auto ptr = GetImageAtomicPointer(ctx, handle, coords, false);
    const auto [scope, semantics] = BufferAtomicArgs(ctx);
    return BoundedAtomic(ctx, ctx.U32[1], ptr, scope, semantics, limit, false);
}

Id EmitImageAtomicAnd32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {
    return ImageAtomicB32(ctx, inst, handle, coords, value, &Sirit::Module::OpAtomicAnd);
}

Id EmitImageAtomicOr32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {
    return ImageAtomicB32(ctx, inst, handle, coords, value, &Sirit::Module::OpAtomicOr);
}

Id EmitImageAtomicXor32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {
    return ImageAtomicB32(ctx, inst, handle, coords, value, &Sirit::Module::OpAtomicXor);
}

Id EmitImageAtomicExchange32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {
    return ImageAtomicB32(ctx, inst, handle, coords, value, &Sirit::Module::OpAtomicExchange);
}

Id EmitImageAtomicCmpSwap32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value,
                            Id cmp_value) {
    return ImageAtomicU32CmpSwap(ctx, inst, handle, coords, value, cmp_value,
                                 &Sirit::Module::OpAtomicCompareExchange);
}

Id EmitDataAppend(EmitContext& ctx, Id gds_dw_offset, Id exec) {
    UNREACHABLE_MSG("SPIR-V Instruction");
}

Id EmitDataConsume(EmitContext& ctx, Id gds_dw_offset, Id exec) {
    UNREACHABLE_MSG("SPIR-V Instruction");
}

Id EmitSerialOrderedCount(EmitContext& ctx, IR::Inst* inst, u32 handle, Id offset,
                          Id value, Id exec) {
    const auto [x, y, z] = ctx.runtime_info.hw.cs.workgroup_size;
    const u32 waves = (x * y * z + 63) / 64;
    if (ctx.profile.subgroup_size != 64 || waves > 1) {
        // Each logical wave owns two scratch dwords. Elect its first active
        // lane, then execute exactly one atomic per nonempty wave in guest
        // wave order. All invocations encounter every barrier.
        const auto index = ctx.OpLoad(ctx.U32[1], ctx.local_invocation_index);
        const auto wave = ctx.OpShiftRightLogical(ctx.U32[1], index, ctx.ConstU32(6u));
        const auto lane = ctx.OpBitwiseAnd(ctx.U32[1], index, ctx.ConstU32(63u));
        const auto base = ctx.OpShiftLeftLogical(ctx.U32[1], wave, ctx.ConstU32(3u));
        const auto sentinel = ctx.ConstU32(~0u);
        const auto first_ptr = ctx.EmitSharedMemoryAccess(base, PointerType::U32, true);
        const auto result_ptr = ctx.EmitSharedMemoryAccess(
            ctx.OpIAdd(ctx.U32[1], base, ctx.ConstU32(4u)), PointerType::U32, true);
        const auto init = ctx.OpLabel();
        const auto initialized = ctx.OpLabel();
        ctx.OpSelectionMerge(initialized, spv::SelectionControlMask::MaskNone);
        ctx.OpBranchConditional(ctx.OpIEqual(ctx.U1[1], lane, ctx.u32_zero_value), init, initialized);
        ctx.AddLabel(init);
        ctx.OpStore(first_ptr, sentinel);
        ctx.OpStore(result_ptr, ctx.u32_zero_value);
        ctx.OpBranch(initialized);
        ctx.AddLabel(initialized);
        EmitBarrier(ctx);
        const auto [wg_scope, wg_semantics] = SharedAtomicArgs(ctx);
        const auto candidate = ctx.OpSelect(ctx.U32[1], exec, lane, sentinel);
        ctx.OpAtomicUMin(ctx.U32[1], first_ptr, wg_scope, wg_semantics, candidate);
        EmitBarrier(ctx);
        const auto first = ctx.OpLoad(ctx.U32[1], first_ptr);
        const auto elected = ctx.OpIEqual(ctx.U1[1], lane, first);
        const auto ordered_semantics = ctx.ConstU32(static_cast<u32>(
            spv::MemorySemanticsMask::AcquireRelease | spv::MemorySemanticsMask::WorkgroupMemory |
            spv::MemorySemanticsMask::UniformMemory));
        for (u32 w = 0; w < waves; ++w) {
            const auto yes = ctx.OpLabel();
            const auto done = ctx.OpLabel();
            const auto execute = ctx.OpLogicalAnd(ctx.U1[1], elected,
                ctx.OpIEqual(ctx.U1[1], wave, ctx.ConstU32(w)));
            ctx.OpSelectionMerge(done, spv::SelectionControlMask::MaskNone);
            ctx.OpBranchConditional(execute, yes, done);
            ctx.AddLabel(yes);
            const auto ptr = ctx.EmitBufferAccess(handle, offset, PointerType::U32);
            const auto [device_scope, semantics] = BufferAtomicArgs(ctx);
            const auto result = inst->Flags<u32>() != 0
                ? ctx.OpAtomicExchange(ctx.U32[1], ptr, device_scope, semantics, value)
                : ctx.OpAtomicIAdd(ctx.U32[1], ptr, device_scope, semantics, value);
            ctx.OpStore(result_ptr, result);
            ctx.OpBranch(done);
            ctx.AddLabel(done);
            ctx.OpControlBarrier(wg_scope, wg_scope, ordered_semantics);
        }
        const auto previous = ctx.OpLoad(ctx.U32[1], result_ptr);
        EmitBarrier(ctx);
        return previous;
    }
    const auto scope = ctx.ConstU32(static_cast<u32>(spv::Scope::Subgroup));
    const auto ballot = ctx.OpGroupNonUniformBallot(ctx.U32[4], scope, exec);
    const auto all = ctx.OpGroupNonUniformBallot(ctx.U32[4], scope, ctx.true_value);
    const auto nonempty = ctx.OpGroupNonUniformBallotBitCount(
        ctx.U32[1], scope, spv::GroupOperation::Reduce, ballot);
    const auto active = ctx.OpINotEqual(ctx.U1[1], nonempty, ctx.u32_zero_value);
    // FindLSB is undefined for an empty mask. Use the first participating host lane
    // as the broadcast source when guest EXEC is empty, but perform no atomic.
    const auto safe_ballot = ctx.OpSelect(ctx.U32[4], active, ballot, all);
    const auto first = ctx.OpGroupNonUniformBallotFindLSB(ctx.U32[1], scope, safe_ballot);
    const auto elected = ctx.OpLogicalAnd(ctx.U1[1], exec,
        ctx.OpIEqual(ctx.U1[1], first, EmitLaneId(ctx)));
    const auto yes = ctx.OpLabel();
    const auto no = ctx.OpLabel();
    const auto merge = ctx.OpLabel();
    ctx.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
    ctx.OpBranchConditional(elected, yes, no);
    ctx.AddLabel(yes);
    const auto ptr = ctx.EmitBufferAccess(handle, offset, PointerType::U32);
    const auto [device_scope, semantics] = BufferAtomicArgs(ctx);
    const auto result = inst->Flags<u32>() != 0
        ? ctx.OpAtomicExchange(ctx.U32[1], ptr, device_scope, semantics, value)
        : ctx.OpAtomicIAdd(ctx.U32[1], ptr, device_scope, semantics, value);
    ctx.OpBranch(merge);
    ctx.AddLabel(no);
    ctx.OpBranch(merge);
    ctx.AddLabel(merge);
    const auto previous = ctx.OpPhi(ctx.U32[1], result, yes, ctx.u32_zero_value, no);
    return ctx.OpGroupNonUniformBroadcast(ctx.U32[1], scope, previous, first);
}

// Compare float encodings instead of relying on the host denormal/NaN
// mode. The monotonic unsigned key orders negative numbers in reverse,
// positive numbers forward, and -0 before +0. A numeric operand wins over
// NaN; if both are NaN, preserve and quiet the resident payload.
static Id FMinMaxFallback(EmitContext& ctx, Id ptr, Id value, bool is_min,
                          bool shared = false) {
    const auto [scope, semantics] = shared ? SharedAtomicArgs(ctx) : BufferAtomicArgs(ctx);
    const auto type = ctx.U32[1];
    const auto incoming = ctx.OpBitcast(type, value);
    const auto sign = ctx.ConstU32(0x80000000u);
    const auto magnitude = ctx.ConstU32(0x7fffffffu);
    const auto infinity = ctx.ConstU32(0x7f800000u);
    const auto quiet = ctx.ConstU32(0x00400000u);
    const auto is_nan = [&](Id bits) {
        return ctx.OpUGreaterThan(ctx.U1[1], ctx.OpBitwiseAnd(type, bits, magnitude), infinity);
    };
    const auto key = [&](Id bits) {
        const auto negative = ctx.OpINotEqual(ctx.U1[1],
            ctx.OpBitwiseAnd(type, bits, sign), ctx.u32_zero_value);
        return ctx.OpSelect(type, negative, ctx.OpNot(type, bits),
                            ctx.OpBitwiseXor(type, bits, sign));
    };
    const auto incoming_nan = is_nan(incoming);
    const auto incoming_key = key(incoming);
    const auto initial = ctx.OpAtomicIAdd(type, ptr, scope, semantics, ctx.u32_zero_value);
    const auto slot = ctx.DefineVariable(type, std::nullopt, spv::StorageClass::Private,
                                         ctx.u32_zero_value);
    ctx.OpStore(slot, initial);
    const auto header = ctx.OpLabel();
    const auto body = ctx.OpLabel();
    const auto retry = ctx.OpLabel();
    const auto done = ctx.OpLabel();
    ctx.OpBranch(header);
    ctx.AddLabel(header);
    ctx.OpLoopMerge(done, retry, spv::LoopControlMask::MaskNone);
    ctx.OpBranch(body);
    ctx.AddLabel(body);
    const auto old = ctx.OpLoad(type, slot);
    const auto old_nan = is_nan(old);
    const auto old_key = key(old);
    const auto better = is_min ? ctx.OpULessThan(ctx.U1[1], incoming_key, old_key) :
                                 ctx.OpUGreaterThan(ctx.U1[1], incoming_key, old_key);
    const auto numeric = ctx.OpSelect(type, better, incoming, old);
    const auto resident_nan = ctx.OpSelect(type, incoming_nan,
                                            ctx.OpBitwiseOr(type, old, quiet), incoming);
    const auto resident_number = ctx.OpSelect(type, incoming_nan, old, numeric);
    const auto next = ctx.OpSelect(type, old_nan, resident_nan, resident_number);
    const auto actual = ctx.OpAtomicCompareExchange(type, ptr, scope, semantics, semantics,
                                                    next, old);
    ctx.OpStore(slot, actual);
    ctx.OpBranchConditional(ctx.OpIEqual(ctx.U1[1], actual, old), done, retry);
    ctx.AddLabel(retry);
    ctx.OpBranch(header);
    ctx.AddLabel(done);
    return ctx.OpBitcast(ctx.F32[1], actual);
}

static Id ImageAtomicFMinMax(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value,
                             bool is_min) {
    if (ctx.profile.supports_image_fp32_atomic_min_max) {
        auto atomic_fn = is_min ? &Sirit::Module::OpAtomicFMin : &Sirit::Module::OpAtomicFMax;
        return ImageAtomicB32(ctx, inst, handle, coords, value, atomic_fn, true);
    } else {
        const Id ptr{GetImageAtomicPointer(ctx, handle, coords, false)};
        return FMinMaxFallback(ctx, ptr, value, is_min);
    }
}

Id EmitImageAtomicFMax32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {
    return ImageAtomicFMinMax(ctx, inst, handle, coords, value, false);
}

Id EmitImageAtomicFMin32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {
    return ImageAtomicFMinMax(ctx, inst, handle, coords, value, true);
}

static Id BufferAtomicFMinMax(EmitContext& ctx, u32 handle, Id address, Id value, bool is_min) {
    if (ctx.profile.supports_buffer_fp32_atomic_min_max) {
        return BufferAtomicB32(ctx, handle, address, value,
                               is_min ? &Sirit::Module::OpAtomicFMin : &Sirit::Module::OpAtomicFMax,
                               true);
    } else {
        const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U32)};
        return FMinMaxFallback(ctx, ptr, value, is_min);
    }
}

Id EmitBufferAtomicFMin32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicFMinMax(ctx, handle, address, value, true);
}

Id EmitBufferAtomicFMax32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicFMinMax(ctx, handle, address, value, false);
}

static Id SharedAtomicFMinMax(EmitContext& ctx, Id offset, Id value, bool is_min) {
    if (ctx.profile.supports_shared_fp32_atomic_min_max) {
        auto atomic_fn = is_min ? &Sirit::Module::OpAtomicFMin : &Sirit::Module::OpAtomicFMax;
        return SharedAtomicB32(ctx, offset, value, atomic_fn, true);
    } else {
        const Id ptr{ctx.EmitSharedMemoryAccess(offset, PointerType::U32)};
        return FMinMaxFallback(ctx, ptr, value, is_min, true);
    }
}

Id EmitSharedAtomicFMin32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicFMinMax(ctx, offset, value, true);
}

Id EmitSharedAtomicFMax32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicFMinMax(ctx, offset, value, false);
}

} // namespace Shader::Backend::SPIRV
