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

} // namespace
} // namespace Shader
