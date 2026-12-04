// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

static void RequireComputeWave64(const EmitContext& ctx) {
    ASSERT_MSG(ctx.sw_stage != SwStage::Compute || ctx.profile.subgroup_size == 64,
               "Guest wave instruction requires virtual Wave64 execution");
}

Id SubgroupScope(EmitContext& ctx) {
    return ctx.ConstU32(static_cast<u32>(spv::Scope::Subgroup));
}

Id EmitWaveId(EmitContext& ctx) {
    ASSERT_MSG(ctx.profile.subgroup_size == 64, "Unpatched WaveId for subgroup size {}",
               ctx.profile.subgroup_size);
    return ctx.OpLoad(ctx.U32[1], ctx.subgroup_id);
}

Id EmitSubgroupId(EmitContext& ctx) {
    return ctx.OpLoad(ctx.U32[1], ctx.subgroup_id);
}

Id EmitLaneId(EmitContext& ctx) {
    return ctx.OpLoad(ctx.U32[1], ctx.subgroup_local_invocation_id);
}

Id EmitQuadBroadcast(EmitContext& ctx, Id value, Id index) {
    RequireComputeWave64(ctx);
    return ctx.OpGroupNonUniformQuadBroadcast(ctx.U32[1], SubgroupScope(ctx), value, index);
}

Id EmitReadFirstLane(EmitContext& ctx, Id value) {
    RequireComputeWave64(ctx);
    return ctx.OpGroupNonUniformBroadcastFirst(ctx.U32[1], SubgroupScope(ctx), value);
}

Id EmitShuffle(EmitContext& ctx, Id value, Id index) {
    RequireComputeWave64(ctx);
    return ctx.OpGroupNonUniformShuffle(ctx.U32[1], SubgroupScope(ctx), value, index);
}

Id EmitShuffleXor(EmitContext& ctx, Id value, Id mask) {
    RequireComputeWave64(ctx);
    return ctx.OpGroupNonUniformShuffleXor(ctx.U32[1], SubgroupScope(ctx), value, mask);
}

Id EmitReadLane(EmitContext& ctx, Id value, Id lane) {
    RequireComputeWave64(ctx);
    // Shuffle accepts a dynamic lane index without dynamic broadcast support.
    const Id target{ctx.OpBitwiseAnd(ctx.U32[1], lane, ctx.ConstU32(63u))};
    return ctx.OpGroupNonUniformShuffle(ctx.U32[1], SubgroupScope(ctx), value, target);
}

Id EmitWriteLane(EmitContext& ctx, Id value, Id write_value, Id lane) {
    ASSERT_MSG(ctx.profile.subgroup_size == 64,
               "WriteLane requires a logical Wave64 execution path");
    const Id target{ctx.OpBitwiseAnd(ctx.U32[1], lane, ctx.ConstU32(63u))};
    const Id current{ctx.OpLoad(ctx.U32[1], ctx.subgroup_local_invocation_id)};
    const Id match{ctx.OpIEqual(ctx.U1[1], current, target)};
    return ctx.OpSelect(ctx.U32[1], match, write_value, value);
}

Id EmitBallot(EmitContext& ctx, Id bit) {
    RequireComputeWave64(ctx);
    const Id ballot{ctx.OpGroupNonUniformBallot(ctx.U32[4], SubgroupScope(ctx), bit)};
    return ctx.OpBitcast(ctx.U64, ctx.OpVectorShuffle(ctx.U32[2], ballot, ballot, 0, 1));
}

Id EmitBallotFindLsb(EmitContext& ctx, Id mask) {
    RequireComputeWave64(ctx);
    const Id value{ctx.OpCompositeConstruct(ctx.U32[4], ctx.OpBitcast(ctx.U32[2], mask),
                                            ctx.u32_zero_value, ctx.u32_zero_value)};
    return ctx.OpGroupNonUniformBallotFindLSB(ctx.U32[1], SubgroupScope(ctx), value);
}

Id EmitInverseBallot(EmitContext& ctx, Id mask) {
    RequireComputeWave64(ctx);
    const Id value{ctx.OpCompositeConstruct(ctx.U32[4], ctx.OpBitcast(ctx.U32[2], mask),
                                            ctx.u32_zero_value, ctx.u32_zero_value)};
    return ctx.OpGroupNonUniformInverseBallot(ctx.U1[1], SubgroupScope(ctx), value);
}

Id EmitGroupAny(EmitContext& ctx, Id bit) {
    RequireComputeWave64(ctx);
    // A ballot expresses the same predicate without requiring GroupNonUniformVote.
    const Id mask{EmitBallot(ctx, bit)};
    return ctx.OpINotEqual(ctx.U1[1], mask, ctx.u64_zero_value);
}

} // namespace Shader::Backend::SPIRV
