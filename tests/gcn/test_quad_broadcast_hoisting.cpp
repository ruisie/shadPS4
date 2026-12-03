// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <gtest/gtest.h>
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

TEST(QuadBroadcastHoisting, FragmentStoreCanUseDominatingDefinition) {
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
    EXPECT_EQ(store->GetOpcode(), IR::Opcode::Void);
    ASSERT_EQ(header.back().GetOpcode(), IR::Opcode::FragmentLdsStore);
    EXPECT_EQ(header.back().Arg(0), IR::Value{lane});
    EXPECT_EQ(header.back().Arg(1), IR::Value{lane});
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

} // namespace
} // namespace Shader
