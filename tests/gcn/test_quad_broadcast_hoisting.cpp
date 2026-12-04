// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <cstring>
#include <gtest/gtest.h>
#include "gcn_test_runner.hpp"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"
#include "common/object_pool.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"

namespace Shader {
namespace {

TEST(QuadBroadcastHoisting, OnlySpeculatableConstantLaneBeforeDiscard) {
    Common::ObjectPool<IR::Inst> pool;
    IR::Block header{pool}, body{pool}, merge{pool};
    Info info{};
    info.hw_stage = HwStage::Fragment;
    IR::Program program{info};
    IR::IREmitter head{header}, branch{body};
    const auto lane = head.LaneId();
    const auto condition = head.IEqual(lane, head.Imm32(0));
    const auto derived = branch.IAdd(lane, branch.Imm32(7));
    auto* eligible = branch.QuadBroadcast(derived, branch.Imm32(1)).Inst();
    auto* dynamic = branch.QuadBroadcast(lane, lane).Inst();
    branch.Discard();
    auto* after_discard = branch.QuadBroadcast(lane, branch.Imm32(1)).Inst();

    using Node = IR::AbstractSyntaxNode;
    const auto block_node = [](IR::Block* block) {
        Node node{};
        node.type = Node::Type::Block;
        node.data.block = block;
        return node;
    };
    Node if_node{};
    if_node.type = Node::Type::If;
    if_node.data.if_node = {condition, &body, &merge};
    Node end_if{};
    end_if.type = Node::Type::EndIf;
    end_if.data.end_if.merge = &merge;
    program.syntax_list = {block_node(&header), if_node, block_node(&body),
                           end_if, block_node(&merge)};
    program.blocks = {&header, &body, &merge};
    RuntimeInfo runtime{};
    Profile profile{};
    Optimization::LowerWave64BallotPass(program, runtime, profile);

    EXPECT_EQ(eligible->GetOpcode(), IR::Opcode::Void);
    EXPECT_EQ(dynamic->GetOpcode(), IR::Opcode::QuadBroadcast);
    EXPECT_EQ(after_discard->GetOpcode(), IR::Opcode::QuadBroadcast);
    unsigned count = 0;
    for (const auto& inst : header.Instructions()) {
        if (inst.GetOpcode() == IR::Opcode::QuadBroadcast) {
            ++count;
            EXPECT_EQ(inst.Arg(0).Inst()->GetParent(), &header);
            EXPECT_EQ(inst.Arg(1).U32(), 1u);
        }
    }
    EXPECT_EQ(count, 1u);
}

TEST(QuadBroadcastHoisting, DivergentFragmentStoreRetainsOriginalLocation) {
    Common::ObjectPool<IR::Inst> pool;
    IR::Block entry{pool}, header{pool}, body{pool}, merge{pool};
    entry.immediate_dominator = &entry;
    header.immediate_dominator = &entry;
    body.immediate_dominator = &header;
    merge.immediate_dominator = &header;
    Info info{};
    info.hw_stage = HwStage::Fragment;
    IR::Program program{info};
    IR::IREmitter start{entry}, head{header}, branch{body};
    const auto lane = start.LaneId();
    const auto condition = head.IEqual(lane, head.Imm32(0));
    branch.FragmentLdsStore(lane, lane, branch.Imm1(true));
    auto* store = &body.back();
    using Node = IR::AbstractSyntaxNode;
    const auto block_node = [](IR::Block* block) {
        Node node{};
        node.type = Node::Type::Block;
        node.data.block = block;
        return node;
    };
    Node if_node{};
    if_node.type = Node::Type::If;
    if_node.data.if_node = {condition, &body, &merge};
    Node end_if{};
    end_if.type = Node::Type::EndIf;
    end_if.data.end_if.merge = &merge;
    program.syntax_list = {block_node(&entry), block_node(&header), if_node,
                           block_node(&body), end_if, block_node(&merge)};
    program.blocks = {&entry, &header, &body, &merge};
    RuntimeInfo runtime{};
    Profile profile{};
    Optimization::LowerWave64BallotPass(program, runtime, profile);
    EXPECT_TRUE(program.masked_fragment_lds);
    EXPECT_EQ(store->GetOpcode(), IR::Opcode::FragmentLdsStore);
    EXPECT_EQ(store->GetParent(), &body);
    EXPECT_EQ(store->Arg(0), IR::Value{lane});
    EXPECT_EQ(store->Arg(1), IR::Value{lane});
}

TEST(QuadBroadcastHoisting, ComputeWave64UsesLogicalQuadOnWave32) {
    Common::ObjectPool<IR::Inst> pool;
    IR::Block block{pool};
    Info info{};
    info.hw_stage = HwStage::Compute;
    IR::Program program{info};
    IR::IREmitter ir{block};
    auto* quad = ir.QuadBroadcast(ir.LaneId(), ir.Imm32(2)).Inst();
    IR::AbstractSyntaxNode node{};
    node.type = IR::AbstractSyntaxNode::Type::Block;
    node.data.block = &block;
    program.syntax_list = {node};
    program.blocks = {&block};
    RuntimeInfo runtime{};
    runtime.Initialize(HwStage::Compute, SwStage::Compute);
    runtime.hw.cs.workgroup_size = {64, 1, 1};
    Profile profile{};
    profile.subgroup_size = 32;
    profile.max_shared_memory_size = 32768;
    Optimization::LowerWave64BallotPass(program, runtime, profile);
    EXPECT_EQ(quad->GetOpcode(), IR::Opcode::Void);
    unsigned writes = 0, loads = 0, barriers = 0;
    for (const auto& inst : block.Instructions()) {
        writes += inst.GetOpcode() == IR::Opcode::WriteSharedU32;
        loads += inst.GetOpcode() == IR::Opcode::LoadSharedU32;
        barriers += inst.GetOpcode() == IR::Opcode::Barrier;
    }
    EXPECT_EQ(writes, 1u);
    EXPECT_EQ(loads, 1u);
    EXPECT_EQ(barriers, 2u);
}

TEST(QuadBroadcastHoisting, DivergentComputeUsesMaskedWave64Backend) {
    Common::ObjectPool<IR::Inst> pool;
    IR::Block header{pool}, body{pool}, merge{pool};
    Info info{};
    info.hw_stage = HwStage::Compute;
    info.sw_stage = SwStage::Compute;
    IR::Program program{info};
    IR::IREmitter head{header}, branch{body};
    const auto lane = head.LaneId();
    const auto cond = head.IEqual(lane, head.Imm32(0));
    auto* ballot = branch.Ballot(cond).Inst();
    using Node = IR::AbstractSyntaxNode;
    const auto block_node = [](IR::Block* block) {
        Node node{};
        node.type = Node::Type::Block;
        node.data.block = block;
        return node;
    };
    Node if_node{};
    if_node.type = Node::Type::If;
    if_node.data.if_node = {cond, &body, &merge};
    Node end_if{};
    end_if.type = Node::Type::EndIf;
    end_if.data.end_if.merge = &merge;
    program.syntax_list = {block_node(&header), if_node, block_node(&body),
                           end_if, block_node(&merge)};
    program.blocks = {&header, &body, &merge};
    RuntimeInfo runtime{};
    runtime.Initialize(HwStage::Compute, SwStage::Compute);
    runtime.hw.cs.workgroup_size = {96, 1, 1};
    Profile profile{};
    profile.subgroup_size = 32;
    profile.max_shared_memory_size = 32768;
    Optimization::LowerWave64BallotPass(program, runtime, profile);
    EXPECT_TRUE(program.masked_wave64);
    EXPECT_EQ(ballot->GetOpcode(), IR::Opcode::Ballot);
    EXPECT_GE(info.shared_scratch_segment.size, 96u * sizeof(u32));
    EXPECT_TRUE(info.loads.Get(IR::Attribute::LocalInvocationIndex));
}

TEST(QuadBroadcastHoisting, MaskedWave64NestedBranchAndUnevenLoop) {
    const auto runner = gcn_test::Runner::instance();
    if (!runner) {
        GTEST_SKIP() << runner.error().message;
    }
    Common::ObjectPool<IR::Inst> pool;
    IR::Block entry{pool}, branch{pool}, join{pool}, header{pool}, body{pool},
              cont{pool}, exit{pool};
    Info info{};
    info.hw_stage = HwStage::Compute;
    info.sw_stage = SwStage::Compute;
    info.flattened_ud_buf.resize(4);
    const auto buffer = AmdGpu::Buffer::Null();
    std::memcpy(info.flattened_ud_buf.data(), &buffer, sizeof(buffer));
    info.buffers.push_back(BufferResource{.used_types = IR::Type::U32,
                                          .buffer_type = BufferType::Guest,
                                          .is_written = true});
    IR::Program program{info};
    IR::IREmitter a{entry}, b{branch}, j{join}, h{header}, c{body}, t{cont}, e{exit};
    a.Prologue();
    const auto index = a.GetAttributeU32(IR::Attribute::LocalInvocationIndex);
    const auto lane = a.LaneId();
    const auto base = a.IMul(index, a.Imm32(5));
    const auto even = a.IEqual(a.BitwiseAnd(lane, a.Imm32(1)), a.Imm32(0));
    const auto source = a.IAdd(index, a.Imm32(100));
    const auto ballot = b.UnpackUint2x32(b.Ballot(b.Imm1(true)));
    b.StoreBufferU32(1, b.Imm32(0), base, b.CompositeExtract(ballot, 0), {});
    b.StoreBufferU32(1, b.Imm32(0), b.IAdd(base, b.Imm32(1)),
                     b.CompositeExtract(ballot, 1), {});
    b.StoreBufferU32(1, b.Imm32(0), b.IAdd(base, b.Imm32(2)),
                     b.ReadLane(source, b.Imm32(32)), {});

    auto& phi = *header.PrependNewInst(header.begin(), IR::Opcode::Phi, {}, u32(IR::Type::U32));
    const IR::U32 iteration{&phi};
    const auto limit = a.IAdd(a.BitwiseAnd(lane, a.Imm32(3)), a.Imm32(1));
    const auto loop_ballot = c.UnpackUint2x32(c.Ballot(c.Imm1(true)));
    c.StoreBufferU32(1, c.Imm32(0), c.IAdd(base, c.Imm32(3)),
                     c.CompositeExtract(loop_ballot, 0), {});
    const auto next = t.IAdd(iteration, t.Imm32(1));
    phi.AddPhiOperand(&join, j.Imm32(0));
    phi.AddPhiOperand(&cont, next);
    const auto repeat = t.ILessThan(next, limit, false);
    e.StoreBufferU32(1, e.Imm32(0), e.IAdd(base, e.Imm32(4)), next, {});
    e.Epilogue();

    using Node = IR::AbstractSyntaxNode;
    const auto block_node = [](IR::Block* block) {
        Node node{};
        node.type = Node::Type::Block;
        node.data.block = block;
        return node;
    };
    Node if_node{}, end_if{}, loop{}, repeat_node{}, ret{};
    if_node.type = Node::Type::If;
    if_node.data.if_node = {even, &branch, &join};
    end_if.type = Node::Type::EndIf;
    end_if.data.end_if.merge = &join;
    loop.type = Node::Type::Loop;
    loop.data.loop = {&body, &cont, &exit};
    repeat_node.type = Node::Type::Repeat;
    repeat_node.data.repeat = {repeat, &header, &exit};
    ret.type = Node::Type::Return;
    program.syntax_list = {block_node(&entry), if_node, block_node(&branch), end_if,
                           block_node(&join), block_node(&header), loop, block_node(&body),
                           block_node(&cont), repeat_node, block_node(&exit), ret};
    program.blocks = {&entry, &branch, &join, &header, &body, &cont, &exit};
    program.post_order_blocks = {&exit, &cont, &body, &header, &join, &branch, &entry};
    RuntimeInfo runtime{};
    runtime.Initialize(HwStage::Compute, SwStage::Compute);
    runtime.hw.cs.workgroup_size = {96, 1, 1};
    Profile profile{};
    profile.supported_spirv = 0x00010600;
    profile.subgroup_size = 32;
    profile.max_shared_memory_size = 32768;
    Optimization::LowerWave64BallotPass(program, runtime, profile);
    ASSERT_TRUE(program.masked_wave64);
    Optimization::CollectShaderInfoPass(program, profile);
    Backend::Bindings bindings{};
    const auto spirv = Backend::SPIRV::EmitSPIRV(profile, runtime, program, bindings);
    const auto result = (*runner)->run<std::array<u32, 96 * 5>>(spirv);
    ASSERT_TRUE(result.has_value());
    for (u32 i = 0; i < 96; ++i) {
        const u32 local = i % 64;
        const bool selected = local % 2 == 0;
        EXPECT_EQ((*result)[5 * i], selected ? 0x55555555u : 0u);
        EXPECT_EQ((*result)[5 * i + 1], selected && i < 64 ? 0x55555555u : 0u);
        EXPECT_EQ((*result)[5 * i + 2], selected && i < 64 ? 132u : 0u);
        u32 expected_mask = 0;
        for (u32 bit = 0; bit < 32; ++bit) {
            if (bit % 4 >= local % 4) {
                expected_mask |= 1u << bit;
            }
        }
        EXPECT_EQ((*result)[5 * i + 3], expected_mask);
        EXPECT_EQ((*result)[5 * i + 4], local % 4 + 1);
    }
}

TEST(QuadBroadcastHoisting, FragmentLdsLoopLoadDependentStoreEmitsQuadConvergence) {
    Common::ObjectPool<IR::Inst> pool;
    IR::Block entry{pool}, header{pool}, body{pool}, inner{pool}, merge{pool},
              cont{pool}, exit{pool};
    Info info{};
    info.hw_stage = HwStage::Fragment;
    info.sw_stage = SwStage::Fragment;
    IR::Program program{info};
    IR::IREmitter a{entry}, h{header}, b{body}, i{inner}, m{merge}, t{cont}, e{exit};
    const auto lane = a.BitwiseAnd(a.LaneId(), a.Imm32(3));
    const auto addr = a.ShiftLeftLogical(lane, a.Imm32(2));
    a.FragmentLdsStore(addr, a.IAdd(lane, a.Imm32(10)), a.Imm1(true));
    auto& phi = *header.PrependNewInst(header.begin(), IR::Opcode::Phi, {}, u32(IR::Type::U32));
    const IR::U32 iteration{&phi};
    const auto cond = b.IEqual(b.BitwiseAnd(lane, b.Imm32(1)), b.Imm32(0));
    const auto previous = i.FragmentLdsLoad(addr);
    i.FragmentLdsStore(addr, i.IAdd(previous, iteration), i.Imm1(true));
    auto* store = &inner.back();
    const auto next = t.IAdd(iteration, t.Imm32(1));
    phi.AddPhiOperand(&entry, a.Imm32(0));
    phi.AddPhiOperand(&cont, next);
    const auto repeat = t.ILessThan(next, a.IAdd(lane, a.Imm32(1)), false);
    e.KeepAlive(e.FragmentLdsLoad(addr));

    using Node = IR::AbstractSyntaxNode;
    const auto block_node = [](IR::Block* block) {
        Node node{};
        node.type = Node::Type::Block;
        node.data.block = block;
        return node;
    };
    Node loop{}, if_node{}, end_if{}, repeat_node{}, ret{};
    loop.type = Node::Type::Loop;
    loop.data.loop = {&body, &cont, &exit};
    if_node.type = Node::Type::If;
    if_node.data.if_node = {cond, &inner, &merge};
    end_if.type = Node::Type::EndIf;
    end_if.data.end_if.merge = &merge;
    repeat_node.type = Node::Type::Repeat;
    repeat_node.data.repeat = {repeat, &header, &exit};
    ret.type = Node::Type::Return;
    program.syntax_list = {block_node(&entry), block_node(&header), loop, block_node(&body),
                           if_node, block_node(&inner), end_if, block_node(&merge),
                           block_node(&cont), repeat_node, block_node(&exit), ret};
    program.blocks = {&entry, &header, &body, &inner, &merge, &cont, &exit};
    program.post_order_blocks = {&exit, &cont, &merge, &inner, &body, &header, &entry};
    RuntimeInfo runtime{};
    runtime.Initialize(HwStage::Fragment, SwStage::Fragment);
    Profile profile{};
    profile.supported_spirv = 0x00010600;
    profile.subgroup_size = 32;
    Optimization::LowerWave64BallotPass(program, runtime, profile);
    ASSERT_TRUE(program.masked_fragment_lds);
    ASSERT_EQ(store->GetOpcode(), IR::Opcode::FragmentLdsStore);
    Optimization::CollectShaderInfoPass(program, profile);
    Backend::Bindings bindings{};
    const auto binary = Backend::SPIRV::EmitSPIRV(profile, runtime, program, bindings);
    ASSERT_GT(binary.size(), 5u);
    unsigned broadcasts = 0, barriers = 0, loops = 0;
    for (size_t p = 5; p < binary.size();) {
        const auto words = binary[p] >> 16;
        ASSERT_GT(words, 0u);
        ASSERT_LE(words, binary.size() - p);
        const auto op = static_cast<spv::Op>(binary[p] & 0xffff);
        broadcasts += op == spv::Op::OpGroupNonUniformQuadBroadcast;
        barriers += op == spv::Op::OpControlBarrier;
        loops += op == spv::Op::OpLoopMerge;
        p += words;
    }
    EXPECT_GE(broadcasts, 28u); // 2 stores x 4 lanes x 3 operands, plus loop vote
    EXPECT_EQ(barriers, 0u);
    EXPECT_EQ(loops, 1u);

    profile.supports_fragment_quad_control = true;
    Backend::Bindings extended_bindings{};
    const auto extended = Backend::SPIRV::EmitSPIRV(profile, runtime, program, extended_bindings);
    bool derivatives = false, full_quads = false, reconvergence = false;
    for (size_t p = 5; p < extended.size();) {
        const auto words = extended[p] >> 16;
        ASSERT_GT(words, 0u);
        ASSERT_LE(words, extended.size() - p);
        if (static_cast<spv::Op>(extended[p] & 0xffff) == spv::Op::OpExecutionMode) {
            ASSERT_GE(words, 3u);
            derivatives |= extended[p + 2] == 5088;
            full_quads |= extended[p + 2] == 5089;
            reconvergence |= extended[p + 2] == 6023;
        }
        p += words;
    }
    EXPECT_TRUE(derivatives);
    EXPECT_TRUE(full_quads);
    EXPECT_TRUE(reconvergence);
}

TEST(QuadBroadcastHoisting, ScratchReservationDoesNotNarrowAtomic64) {
    Common::ObjectPool<IR::Inst> pool;
    IR::Block block{pool};
    Info info{};
    info.hw_stage = HwStage::Compute;
    IR::Program program{info};
    IR::IREmitter ir{block};
    const auto atomic = ir.SharedAtomicCmpSwap(ir.Imm32(0), ir.Imm64(u64{1}),
                                               ir.Imm64(u64{2}), false);
    program.blocks = {&block};
    RuntimeInfo runtime{};
    runtime.Initialize(HwStage::Compute, SwStage::Compute);
    runtime.hw.cs.workgroup_size = {64, 1, 1};
    runtime.hw.cs.shared_memory_size = 32768;
    Profile profile{};
    profile.subgroup_size = 32;
    profile.max_shared_memory_size = 32768;
    profile.supports_shared_int64_atomics = true;
    Optimization::SharedMemoryToStoragePass(program, runtime, profile);
    EXPECT_TRUE(info.buffers.empty());
    EXPECT_EQ(atomic.Inst()->GetOpcode(), IR::Opcode::SharedAtomicCmpSwap64);
}

TEST(QuadBroadcastHoisting, SpillAtomic64WhenOnlyBufferAtomic64IsSupported) {
    Common::ObjectPool<IR::Inst> pool;
    IR::Block block{pool};
    Info info{};
    info.hw_stage = HwStage::Compute;
    IR::Program program{info};
    IR::IREmitter ir{block};
    ir.SharedAtomicIAdd(ir.Imm32(0), ir.Imm64(u64{1}), false);
    program.blocks = {&block};
    RuntimeInfo runtime{};
    runtime.Initialize(HwStage::Compute, SwStage::Compute);
    runtime.hw.cs.workgroup_size = {64, 1, 1};
    runtime.hw.cs.shared_memory_size = 1024;
    Profile profile{};
    profile.subgroup_size = 32;
    profile.max_shared_memory_size = 32768;
    profile.supports_shared_int64_atomics = false;
    profile.supports_buffer_int64_atomics = true;
    Optimization::SharedMemoryToStoragePass(program, runtime, profile);
    ASSERT_EQ(info.buffers.size(), 1u);
    EXPECT_EQ(info.buffers.front().buffer_type, BufferType::SharedMemory);
    bool found = false;
    for (const auto& inst : block.Instructions()) {
        found |= inst.GetOpcode() == IR::Opcode::BufferAtomicIAdd64;
    }
    EXPECT_TRUE(found);
}

} // namespace
} // namespace Shader
