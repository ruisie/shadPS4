// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

namespace {
using PointerType = EmitContext::PointerType;
using PointerSize = EmitContext::PointerSize;

using AtomicFunc = Id (Sirit::Module::*)(Id, Id, Id, Id, Id);
using AtomicCmpSwpFunc = Id (Sirit::Module::*)(Id, Id, Id, Id, Id, Id, Id);

struct AtomicArgs {
    Id scope;
    Id semantics;
    Id failure_semantics;
};

static AtomicArgs SharedAtomicArgs(EmitContext& ctx) {
    return {ctx.ConstU32(static_cast<u32>(spv::Scope::Workgroup)), ctx.u32_zero_value,
            ctx.u32_zero_value};
}

static AtomicArgs BufferAtomicArgs(EmitContext& ctx) {
    return {ctx.ConstU32(static_cast<u32>(spv::Scope::Device)), ctx.u32_zero_value,
            ctx.u32_zero_value};
}

static AtomicArgs BufferAtomicArgs(EmitContext& ctx, const IR::Inst* inst) {
    const Id scope{ctx.ConstU32(static_cast<u32>(spv::Scope::Device))};
    if (!inst)
        return {scope, ctx.u32_zero_value, ctx.u32_zero_value};
    const auto info = inst->Flags<IR::BufferInstInfo>();
    if (!info.globally_coherent && !info.system_coherent)
        return {scope, ctx.u32_zero_value, ctx.u32_zero_value};
    constexpr u32 memory_semantics =
        static_cast<u32>(spv::MemorySemanticsMask::AcquireRelease |
                         spv::MemorySemanticsMask::CrossWorkgroupMemory);
    constexpr u32 failure_semantics =
        memory_semantics & ~static_cast<u32>(spv::MemorySemanticsMask::Release);
    return {scope, ctx.ConstU32(memory_semantics), ctx.ConstU32(failure_semantics)};
}

static AtomicArgs ImageAtomicArgs(EmitContext& ctx, const IR::Inst* inst) {
    const Id scope{ctx.ConstU32(static_cast<u32>(spv::Scope::Device))};
    if (!inst)
        return {scope, ctx.u32_zero_value, ctx.u32_zero_value};
    const auto info = inst->Flags<IR::TextureInstInfo>();
    if (!info.globally_coherent && !info.system_coherent)
        return {scope, ctx.u32_zero_value, ctx.u32_zero_value};
    constexpr u32 memory_semantics =
        static_cast<u32>(spv::MemorySemanticsMask::AcquireRelease |
                         spv::MemorySemanticsMask::CrossWorkgroupMemory);
    constexpr u32 failure_semantics =
        memory_semantics & ~static_cast<u32>(spv::MemorySemanticsMask::Release);
    return {scope, ctx.ConstU32(memory_semantics), ctx.ConstU32(failure_semantics)};
}

// Evaluate the replacement from an atomically observed old value and retry
// if another invocation modifies the location. The successful CAS returns the
// old value, including when the replacement is identical to it.
template <typename Transform>
static Id AtomicTransform(EmitContext& ctx, Id type, Id pointer, Id scope, Id semantics,
                          Id failure_semantics, Transform transform) {
    // Helper invocations do not perform storage side effects, and the result of
    // an atomic operation in a helper is undefined. Never retry CAS on them.
    const bool fragment = ctx.sw_stage == SwStage::Fragment;
    Id skip{}, merge{};
    if (fragment) {
        const Id helper{ctx.OpLoad(ctx.U1[1], ctx.helper_invocation)};
        const Id demoted{ctx.OpLoad(ctx.U1[1], ctx.demoted_invocation)};
        const Id inactive{ctx.OpLogicalOr(ctx.U1[1], helper, demoted)};
        const Id active{ctx.OpLabel()};
        skip = ctx.OpLabel();
        merge = ctx.OpLabel();
        ctx.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        ctx.OpBranchConditional(inactive, skip, active);
        ctx.AddLabel(active);
    }
    const Id loop{ctx.OpLabel()};
    const Id retry{ctx.OpLabel()};
    const Id done{ctx.OpLabel()};
    ctx.OpBranch(loop);
    ctx.AddLabel(loop);
    const Id old{ctx.OpAtomicLoad(type, pointer, scope, failure_semantics)};
    const Id replacement{transform(old)};
    const Id observed{ctx.OpAtomicCompareExchange(type, pointer, scope, semantics,
                                                   failure_semantics, replacement, old)};
    const Id success{ctx.OpIEqual(ctx.U1[1], observed, old)};
    ctx.OpLoopMerge(done, retry, spv::LoopControlMask::MaskNone);
    ctx.OpBranchConditional(success, done, retry);
    ctx.AddLabel(retry);
    ctx.OpBranch(loop);
    ctx.AddLabel(done);
    if (!fragment) {
        return old;
    }
    ctx.OpBranch(merge);
    ctx.AddLabel(skip);
    const Id undefined{ctx.OpUndef(type)};
    ctx.OpBranch(merge);
    ctx.AddLabel(merge);
    return ctx.OpPhi(type, old, done, undefined, skip);
}

static Id BoundedAtomic(EmitContext& ctx, Id type, Id pointer, Id scope, Id semantics,
                        Id failure_semantics, Id limit, Id zero, Id one, bool increment) {
    return AtomicTransform(ctx, type, pointer, scope, semantics, failure_semantics, [&](Id old) {
        if (increment) {
            const Id wrap{ctx.OpUGreaterThanEqual(ctx.U1[1], old, limit)};
            return ctx.OpSelect(type, wrap, zero, ctx.OpIAdd(type, old, one));
        }
        const Id wrap{ctx.OpLogicalOr(ctx.U1[1], ctx.OpIEqual(ctx.U1[1], old, zero),
                                      ctx.OpUGreaterThan(ctx.U1[1], old, limit))};
        return ctx.OpSelect(type, wrap, limit, ctx.OpISub(type, old, one));
    });
}

static Id ReverseSubtractAtomic(EmitContext& ctx, Id type, Id pointer, Id scope, Id semantics,
                                Id failure_semantics, Id value) {
    return AtomicTransform(ctx, type, pointer, scope, semantics, failure_semantics,
                           [&](Id old) { return ctx.OpISub(type, value, old); });
}

Id FixImageAtomicCoords(EmitContext& ctx, Id coords, AmdGpu::ImageType image_type);

static Id GetImageAtomicPointer(EmitContext& ctx, u32 handle, Id coords, bool is_float) {
    const auto& texture = ctx.images[handle & 0xFFFF];
    const Id spv_pointer_type = is_float ? ctx.image_f32 : ctx.image_u32;
    return ctx.OpImageTexelPointer(spv_pointer_type, texture.id,
                                   FixImageAtomicCoords(ctx, coords, texture.view_type),
                                   ctx.ConstU32(0U));
}

static Id SharedAtomicB32(EmitContext& ctx, Id offset, Id value, AtomicFunc atomic_func,
                          bool is_float = false) {
    const Id type = is_float ? ctx.F32[1] : ctx.U32[1];
    PointerType pointer_type = is_float ? PointerType::F32 : PointerType::U32;
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, pointer_type);
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return (ctx.*atomic_func)(type, pointer, scope, semantics, value);
}

Id SharedAtomicU64(EmitContext& ctx, Id offset, Id value, AtomicFunc atomic_func) {
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U64);
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return (ctx.*atomic_func)(ctx.U64, pointer, scope, semantics, value);
}

Id SharedAtomicU32CmpSwap(EmitContext& ctx, Id offset, Id value, Id cmp_value) {
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U32);
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return ctx.OpAtomicCompareExchange(ctx.U32[1], pointer, scope, semantics, failure_semantics,
                                       value, cmp_value);
}

Id SharedAtomicU64CmpSwap(EmitContext& ctx, Id offset, Id value, Id cmp_value) {
    const Id pointer = ctx.EmitSharedMemoryAccess(offset, PointerType::U64);
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return ctx.OpAtomicCompareExchange(ctx.U64, pointer, scope, semantics, failure_semantics,
                                       value, cmp_value);
}

Id BufferAtomicB32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value,
                   AtomicFunc atomic_func, bool is_float = false) {
    const Id type = is_float ? ctx.F32[1] : ctx.U32[1];
    PointerType pointer_type = is_float ? PointerType::F32 : PointerType::U32;
    const Id ptr = ctx.EmitBufferAccess(handle, address, pointer_type);
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return (ctx.*atomic_func)(type, ptr, scope, semantics, value);
}

Id BufferAtomicU32CmpSwap(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value,
                          Id cmp_value, AtomicCmpSwpFunc atomic_func) {
    const Id ptr = ctx.EmitBufferAccess(handle, address, PointerType::U32);
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return (ctx.*atomic_func)(ctx.U32[1], ptr, scope, semantics, failure_semantics, value,
                              cmp_value);
}

Id BufferAtomicU64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value,
                   AtomicFunc atomic_func) {
    const Id ptr = ctx.EmitBufferAccess(handle, address, PointerType::U64);
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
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
    const auto [scope, semantics, failure_semantics]{ImageAtomicArgs(ctx, inst)};
    return (ctx.*atomic_func)(is_float ? ctx.F32[1] : ctx.U32[1], pointer, scope, semantics, value);
}

Id ImageAtomicU32CmpSwap(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value,
                         Id cmp_value, AtomicCmpSwpFunc atomic_func) {
    const Id pointer{GetImageAtomicPointer(ctx, handle, coords, false)};
    const auto [scope, semantics, failure_semantics]{ImageAtomicArgs(ctx, inst)};
    return (ctx.*atomic_func)(ctx.U32[1], pointer, scope, semantics, failure_semantics, value,
                              cmp_value);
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

Id EmitSharedAtomicOr32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicB32(ctx, offset, value, &Sirit::Module::OpAtomicOr);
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

Id EmitSharedAtomicIRSub32(EmitContext& ctx, Id offset, Id value) {
    const Id pointer{ctx.EmitSharedMemoryAccess(offset, PointerType::U32)};
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return ReverseSubtractAtomic(ctx, ctx.U32[1], pointer, scope, semantics, failure_semantics,
                                 value);
}

Id EmitSharedAtomicIRSub64(EmitContext& ctx, Id offset, Id value) {
    const Id pointer{ctx.EmitSharedMemoryAccess(offset, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return ReverseSubtractAtomic(ctx, ctx.U64, pointer, scope, semantics, failure_semantics,
                                 value);
}

Id EmitSharedAtomicSwap32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicB32(ctx, offset, value, &Sirit::Module::OpAtomicExchange);
}

Id EmitSharedAtomicSwap64(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicU64(ctx, offset, value, &Sirit::Module::OpAtomicExchange);
}

static Id WrapAtomic(EmitContext& ctx, Id ptr, Id scope, Id semantics, Id failure_semantics,
                     Id increment, Id limit) {
    const Id type = ctx.U32[1];
    return AtomicTransform(ctx, type, ptr, scope, semantics, failure_semantics, [&](Id old) {
        const Id wraps = ctx.OpUGreaterThanEqual(ctx.U1[1], old, limit);
        return ctx.OpSelect(type, wraps, ctx.OpISub(type, old, limit),
                            ctx.OpIAdd(type, old, increment));
    });
}

Id EmitSharedAtomicWrap32(EmitContext& ctx, Id offset, Id increment, Id limit) {
    const Id ptr{ctx.EmitSharedMemoryAccess(offset, PointerType::U32)};
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return WrapAtomic(ctx, ptr, scope, semantics, failure_semantics, increment, limit);
}

static Id MaskedOrAtomic(EmitContext& ctx, Id type, Id ptr, Id scope, Id semantics,
                         Id failure_semantics, Id value, Id mask) {
    return AtomicTransform(ctx, type, ptr, scope, semantics, failure_semantics, [&](Id old) {
        const Id keep{ctx.OpNot(type, mask)};
        return ctx.OpBitwiseOr(type, ctx.OpBitwiseAnd(type, old, keep), value);
    });
}

Id EmitSharedAtomicMaskedOr32(EmitContext& ctx, Id offset, Id value, Id mask) {
    const Id ptr{ctx.EmitSharedMemoryAccess(offset, PointerType::U32)};
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return MaskedOrAtomic(ctx, ctx.U32[1], ptr, scope, semantics, failure_semantics, value, mask);
}

Id EmitSharedAtomicMaskedOr64(EmitContext& ctx, Id offset, Id value, Id mask) {
    const Id ptr{ctx.EmitSharedMemoryAccess(offset, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return MaskedOrAtomic(ctx, ctx.U64, ptr, scope, semantics, failure_semantics, value, mask);
}

// Integer-bit floating comparisons are independent of the host FP64
// arithmetic mode. For numerical CAS, NaNs never compare equal and both
// encodings of zero compare equal. The guest's special-value policy still
// needs a hardware oracle; finite normals match the virtual executor.
struct AtomicFloatBits {
    Id type, sign, magnitude, infinity, zero;

    static AtomicFloatBits Make(EmitContext& ctx, bool wide) {
        if (wide) {
            return {ctx.U64,
                    ctx.Constant(ctx.U64, u64{0x8000000000000000ull}),
                    ctx.Constant(ctx.U64, u64{0x7fffffffffffffffull}),
                    ctx.Constant(ctx.U64, u64{0x7ff0000000000000ull}), ctx.u64_zero_value};
        }
        return {ctx.U32[1], ctx.ConstU32(0x80000000u), ctx.ConstU32(0x7fffffffu),
                ctx.ConstU32(0x7f800000u), ctx.u32_zero_value};
    }

    Id Magnitude(EmitContext& ctx, Id bits) const {
        return ctx.OpBitwiseAnd(type, bits, magnitude);
    }

    Id IsNan(EmitContext& ctx, Id bits) const {
        return ctx.OpUGreaterThan(ctx.U1[1], Magnitude(ctx, bits), infinity);
    }

    Id IsZero(EmitContext& ctx, Id bits) const {
        return ctx.OpIEqual(ctx.U1[1], Magnitude(ctx, bits), zero);
    }

    Id Key(EmitContext& ctx, Id bits) const {
        const Id negative = ctx.OpINotEqual(ctx.U1[1], ctx.OpBitwiseAnd(type, bits, sign), zero);
        return ctx.OpSelect(type, negative, ctx.OpNot(type, bits),
                            ctx.OpBitwiseXor(type, bits, sign));
    }

    Id Equal(EmitContext& ctx, Id a, Id b) const {
        const Id both_zero = ctx.OpLogicalAnd(ctx.U1[1], IsZero(ctx, a), IsZero(ctx, b));
        const Id same = ctx.OpLogicalOr(ctx.U1[1], ctx.OpIEqual(ctx.U1[1], a, b), both_zero);
        const Id ordered = ctx.OpLogicalNot(ctx.U1[1],
            ctx.OpLogicalOr(ctx.U1[1], IsNan(ctx, a), IsNan(ctx, b)));
        return ctx.OpLogicalAnd(ctx.U1[1], same, ordered);
    }
};

static Id FloatCompareAtomicBits(EmitContext& ctx, Id pointer, Id scope, Id semantics,
                                 Id failure_semantics, Id value, Id compare, bool wide) {
    const auto bits = AtomicFloatBits::Make(ctx, wide);
    return AtomicTransform(ctx, bits.type, pointer, scope, semantics, failure_semantics, [&](Id old) {
        return ctx.OpSelect(bits.type, bits.Equal(ctx, old, compare), value, old);
    });
}

static Id FloatMinMaxAtomicBits(EmitContext& ctx, Id pointer, Id scope, Id semantics,
                                Id failure_semantics, Id value, bool is_min, bool wide = true) {
    const auto bits = AtomicFloatBits::Make(ctx, wide);
    const Id key = bits.Key(ctx, value);
    const Id value_nan = bits.IsNan(ctx, value);
    return AtomicTransform(ctx, bits.type, pointer, scope, semantics, failure_semantics, [&](Id old) {
        const Id old_key = bits.Key(ctx, old);
        const Id better = is_min ? ctx.OpULessThan(ctx.U1[1], key, old_key)
                                 : ctx.OpUGreaterThan(ctx.U1[1], key, old_key);
        // Preserve the old bits for equal values. Prefer the numeric operand
        // over a NaN; unlike native arithmetic this never canonicalizes it.
        const Id use_value = ctx.OpLogicalAnd(ctx.U1[1], ctx.OpLogicalNot(ctx.U1[1], value_nan),
            ctx.OpLogicalOr(ctx.U1[1], bits.IsNan(ctx, old), better));
        return ctx.OpSelect(bits.type, use_value, value, old);
    });
}

Id EmitSharedAtomicFMinBits64(EmitContext& ctx, Id offset, Id value) {
    const Id ptr{ctx.EmitSharedMemoryAccess(offset, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return FloatMinMaxAtomicBits(ctx, ptr, scope, semantics, failure_semantics, value, true);
}

Id EmitSharedAtomicFMaxBits64(EmitContext& ctx, Id offset, Id value) {
    const Id ptr{ctx.EmitSharedMemoryAccess(offset, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return FloatMinMaxAtomicBits(ctx, ptr, scope, semantics, failure_semantics, value, false);
}

Id EmitSharedAtomicFCmpSwapBits32(EmitContext& ctx, Id offset, Id value, Id compare) {
    const Id ptr{ctx.EmitSharedMemoryAccess(offset, PointerType::U32)};
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return FloatCompareAtomicBits(ctx, ptr, scope, semantics, failure_semantics, value, compare,
                                  false);
}

Id EmitSharedAtomicFCmpSwapBits64(EmitContext& ctx, Id offset, Id value, Id compare) {
    const Id ptr{ctx.EmitSharedMemoryAccess(offset, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return FloatCompareAtomicBits(ctx, ptr, scope, semantics, failure_semantics, value, compare,
                                  true);
}

Id EmitSharedAtomicCmpSwap32(EmitContext& ctx, Id offset, Id value, Id cmp_value) {
    return SharedAtomicU32CmpSwap(ctx, offset, value, cmp_value);
}

Id EmitSharedAtomicCmpSwap64(EmitContext& ctx, Id offset, Id value, Id cmp_value) {
    return SharedAtomicU64CmpSwap(ctx, offset, value, cmp_value);
}

Id EmitSharedAtomicInc32(EmitContext& ctx, Id offset, Id limit) {
    const Id ptr{ctx.EmitSharedMemoryAccess(offset, PointerType::U32)};
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return BoundedAtomic(ctx, ctx.U32[1], ptr, scope, semantics, failure_semantics, limit,
                         ctx.u32_zero_value, ctx.ConstU32(1u), true);
}

Id EmitSharedAtomicInc64(EmitContext& ctx, Id offset, Id limit) {
    const Id ptr{ctx.EmitSharedMemoryAccess(offset, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return BoundedAtomic(ctx, ctx.U64, ptr, scope, semantics, failure_semantics, limit,
                         ctx.u64_zero_value, ctx.Constant(ctx.U64, u64{1}), true);
}

Id EmitSharedAtomicDec32(EmitContext& ctx, Id offset, Id limit) {
    const Id ptr{ctx.EmitSharedMemoryAccess(offset, PointerType::U32)};
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return BoundedAtomic(ctx, ctx.U32[1], ptr, scope, semantics, failure_semantics, limit,
                         ctx.u32_zero_value, ctx.ConstU32(1u), false);
}

Id EmitSharedAtomicDec64(EmitContext& ctx, Id offset, Id limit) {
    const Id ptr{ctx.EmitSharedMemoryAccess(offset, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{SharedAtomicArgs(ctx)};
    return BoundedAtomic(ctx, ctx.U64, ptr, scope, semantics, failure_semantics, limit,
                         ctx.u64_zero_value, ctx.Constant(ctx.U64, u64{1}), false);
}

Id EmitBufferAtomicIAdd32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicIAdd);
}

Id EmitBufferAtomicIAdd64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicIAdd);
}

Id EmitBufferAtomicISub32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicISub);
}

Id EmitBufferAtomicISub64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicISub);
}

Id EmitBufferAtomicIRSub32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    const Id pointer{ctx.EmitBufferAccess(handle, address, PointerType::U32)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return ReverseSubtractAtomic(ctx, ctx.U32[1], pointer, scope, semantics, failure_semantics,
                                 value);
}

Id EmitBufferAtomicIRSub64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    const Id pointer{ctx.EmitBufferAccess(handle, address, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return ReverseSubtractAtomic(ctx, ctx.U64, pointer, scope, semantics, failure_semantics,
                                 value);
}

Id EmitBufferAtomicSMin32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicSMin);
}

Id EmitBufferAtomicSMin64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicSMin);
}

Id EmitBufferAtomicUMin32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicUMin);
}

Id EmitBufferAtomicUMin64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicUMin);
}

Id EmitBufferAtomicSMax32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicSMax);
}

Id EmitBufferAtomicSMax64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicSMax);
}

Id EmitBufferAtomicUMax32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicUMax);
}

Id EmitBufferAtomicUMax64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicUMax);
}

Id EmitBufferAtomicInc32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id limit) {
    const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U32)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return BoundedAtomic(ctx, ctx.U32[1], ptr, scope, semantics, failure_semantics, limit,
                         ctx.u32_zero_value, ctx.ConstU32(1u), true);
}

Id EmitBufferAtomicInc64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id limit) {
    const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return BoundedAtomic(ctx, ctx.U64, ptr, scope, semantics, failure_semantics, limit,
                         ctx.u64_zero_value, ctx.Constant(ctx.U64, u64{1}), true);
}

Id EmitBufferAtomicDec32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id limit) {
    const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U32)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return BoundedAtomic(ctx, ctx.U32[1], ptr, scope, semantics, failure_semantics, limit,
                         ctx.u32_zero_value, ctx.ConstU32(1u), false);
}

Id EmitBufferAtomicDec64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id limit) {
    const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return BoundedAtomic(ctx, ctx.U64, ptr, scope, semantics, failure_semantics, limit,
                         ctx.u64_zero_value, ctx.Constant(ctx.U64, u64{1}), false);
}

Id EmitBufferAtomicAnd32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicAnd);
}

Id EmitBufferAtomicAnd64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicAnd);
}

Id EmitBufferAtomicOr32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicOr);
}

Id EmitBufferAtomicOr64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicOr);
}

Id EmitBufferAtomicXor32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicXor);
}

Id EmitBufferAtomicXor64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicXor);
}

Id EmitBufferAtomicSwap32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicB32(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicExchange);
}

Id EmitBufferAtomicSwap64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicU64(ctx, inst, handle, address, value, &Sirit::Module::OpAtomicExchange);
}

Id EmitBufferAtomicWrap32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address,
                          Id increment, Id limit) {
    const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U32)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return WrapAtomic(ctx, ptr, scope, semantics, failure_semantics, increment, limit);
}

Id EmitBufferAtomicMaskedOr32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address,
                               Id value, Id mask) {
    const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U32)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return MaskedOrAtomic(ctx, ctx.U32[1], ptr, scope, semantics, failure_semantics, value, mask);
}

Id EmitBufferAtomicMaskedOr64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address,
                               Id value, Id mask) {
    const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return MaskedOrAtomic(ctx, ctx.U64, ptr, scope, semantics, failure_semantics, value, mask);
}

Id EmitBufferAtomicFMinBits64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address,
                                Id value) {
    const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return FloatMinMaxAtomicBits(ctx, ptr, scope, semantics, failure_semantics, value, true);
}

Id EmitBufferAtomicFMaxBits64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address,
                                Id value) {
    const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return FloatMinMaxAtomicBits(ctx, ptr, scope, semantics, failure_semantics, value, false);
}

Id EmitBufferAtomicFCmpSwapBits32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address,
                                Id value, Id compare) {
    const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U32)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return FloatCompareAtomicBits(ctx, ptr, scope, semantics, failure_semantics, value, compare,
                                  false);
}

Id EmitBufferAtomicFCmpSwapBits64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address,
                                Id value, Id compare) {
    const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return FloatCompareAtomicBits(ctx, ptr, scope, semantics, failure_semantics, value, compare,
                                  true);
}

Id EmitBufferAtomicCmpSwap32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value,
                             Id cmp_value) {
    return BufferAtomicU32CmpSwap(ctx, inst, handle, address, value, cmp_value,
                                  &Sirit::Module::OpAtomicCompareExchange);
}

Id EmitBufferAtomicCmpSwap64(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value,
                             Id cmp_value) {
    const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U64)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    return ctx.OpAtomicCompareExchange(ctx.U64, ptr, scope, semantics, failure_semantics, value,
                                       cmp_value);
}

Id EmitBufferAtomicFCmpSwap32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value,
                              Id cmp_value) {
    const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U32)};
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};
    const Id bits{ctx.OpBitcast(ctx.U32[1], value)};
    const Id compare_bits{ctx.OpBitcast(ctx.U32[1], cmp_value)};
    const Id result{FloatCompareAtomicBits(ctx, ptr, scope, semantics, failure_semantics, bits,
                                           compare_bits, false)};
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

Id EmitImageAtomicInc32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id limit) {
    const Id ptr{GetImageAtomicPointer(ctx, handle, coords, false)};
    const auto [scope, semantics, failure_semantics]{ImageAtomicArgs(ctx, inst)};
    return BoundedAtomic(ctx, ctx.U32[1], ptr, scope, semantics, failure_semantics, limit,
                         ctx.u32_zero_value, ctx.ConstU32(1u), true);
}

Id EmitImageAtomicDec32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id limit) {
    const Id ptr{GetImageAtomicPointer(ctx, handle, coords, false)};
    const auto [scope, semantics, failure_semantics]{ImageAtomicArgs(ctx, inst)};
    return BoundedAtomic(ctx, ctx.U32[1], ptr, scope, semantics, failure_semantics, limit,
                         ctx.u32_zero_value, ctx.ConstU32(1u), false);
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

Id EmitImageAtomicFCmpSwapBits32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords,
                                  Id value, Id compare) {
    const Id ptr{GetImageAtomicPointer(ctx, handle, coords, false)};
    const auto [scope, semantics, failure_semantics]{ImageAtomicArgs(ctx, inst)};
    return FloatCompareAtomicBits(ctx, ptr, scope, semantics, failure_semantics, value, compare,
                                  false);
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

static Id FMinMaxFallback(EmitContext& ctx, Id ptr, Id value, bool is_min,
                          const IR::Inst* inst = nullptr) {
    const auto [scope, semantics, failure_semantics]{BufferAtomicArgs(ctx, inst)};

    const Id true_label{ctx.OpLabel()};
    const Id false_label{ctx.OpLabel()};
    const Id merge_label{ctx.OpLabel()};

    const auto u32_value = ctx.OpBitcast(ctx.U32[1], value);
    const auto sign_bit_set = ctx.OpINotEqual(
        ctx.U1[1],
        ctx.OpBitFieldUExtract(ctx.U32[1], u32_value, ctx.ConstU32(31u), ctx.ConstU32(1u)),
        ctx.u32_zero_value);

    ctx.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
    ctx.OpBranchConditional(sign_bit_set, true_label, false_label);

    ctx.AddLabel(true_label);
    const Id sign_bit_set_atomic =
        is_min ? ctx.OpAtomicUMax(ctx.U32[1], ptr, scope, semantics, u32_value)
               : ctx.OpAtomicUMin(ctx.U32[1], ptr, scope, semantics, u32_value);
    ctx.OpBranch(merge_label);

    ctx.AddLabel(false_label);
    const Id sign_bit_unset_atomic =
        is_min ? ctx.OpAtomicSMin(ctx.U32[1], ptr, scope, semantics, u32_value)
               : ctx.OpAtomicSMax(ctx.U32[1], ptr, scope, semantics, u32_value);
    ctx.OpBranch(merge_label);

    ctx.AddLabel(merge_label);
    Id result =
        ctx.OpPhi(ctx.U32[1], sign_bit_set_atomic, true_label, sign_bit_unset_atomic, false_label);
    return ctx.OpBitcast(ctx.F32[1], result);
}

static Id ImageAtomicFMinMax(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value,
                             bool is_min) {
    const auto& texture = ctx.images[handle & 0xffffu];
    if (!texture.atomic_float_bits && ctx.profile.supports_image_fp32_atomic_min_max) {
        auto atomic_fn = is_min ? &Sirit::Module::OpAtomicFMin : &Sirit::Module::OpAtomicFMax;
        return ImageAtomicB32(ctx, inst, handle, coords, value, atomic_fn, true);
    }
    // Raw R32_UINT view and a same-width CAS loop. In particular, this
    // does not use integer atomics with a pointer into an R32_SFLOAT image.
    const Id ptr{GetImageAtomicPointer(ctx, handle, coords, false)};
    const auto [scope, semantics, failure_semantics]{ImageAtomicArgs(ctx, inst)};
    const Id bits{ctx.OpBitcast(ctx.U32[1], value)};
    return ctx.OpBitcast(ctx.F32[1],
                        FloatMinMaxAtomicBits(ctx, ptr, scope, semantics, failure_semantics, bits,
                                              is_min, false));
}

Id EmitImageAtomicFMax32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {
    return ImageAtomicFMinMax(ctx, inst, handle, coords, value, false);
}

Id EmitImageAtomicFMin32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id value) {
    return ImageAtomicFMinMax(ctx, inst, handle, coords, value, true);
}

static Id BufferAtomicFMinMax(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value,
                              bool is_min) {
    if (ctx.profile.supports_buffer_fp32_atomic_min_max) {
        return BufferAtomicB32(ctx, inst, handle, address, value,
                               is_min ? &Sirit::Module::OpAtomicFMin : &Sirit::Module::OpAtomicFMax,
                               true);
    } else {
        const Id ptr{ctx.EmitBufferAccess(handle, address, PointerType::U32)};
        return FMinMaxFallback(ctx, ptr, value, is_min, inst);
    }
}

Id EmitBufferAtomicFMin32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicFMinMax(ctx, inst, handle, address, value, true);
}

Id EmitBufferAtomicFMax32(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address, Id value) {
    return BufferAtomicFMinMax(ctx, inst, handle, address, value, false);
}

static Id SharedAtomicFMinMax(EmitContext& ctx, Id offset, Id value, bool is_min) {
    if (ctx.profile.supports_shared_fp32_atomic_min_max) {
        auto atomic_fn = is_min ? &Sirit::Module::OpAtomicFMin : &Sirit::Module::OpAtomicFMax;
        return SharedAtomicB32(ctx, offset, value, atomic_fn, true);
    } else {
        const Id ptr{ctx.EmitSharedMemoryAccess(offset, PointerType::U32)};
        return FMinMaxFallback(ctx, ptr, value, is_min);
    }
}

Id EmitSharedAtomicFMin32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicFMinMax(ctx, offset, value, true);
}

Id EmitSharedAtomicFMax32(EmitContext& ctx, Id offset, Id value) {
    return SharedAtomicFMinMax(ctx, offset, value, false);
}

} // namespace Shader::Backend::SPIRV
