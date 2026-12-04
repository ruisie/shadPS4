// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <unordered_set>
#include <vector>
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/workgroup_convergence.h"

namespace Shader::Optimization {

using BlockSet = std::unordered_set<const IR::Block*>;

// Positive proof only. Unknown values, memory reads, Phi cycles and physical
// subgroup state never become workgroup-uniform by default. The bounded walk
// also prevents a pathological SSA expression from exhausting the compiler stack.
inline bool IsWorkgroupUniform(const IR::Value& value, unsigned& budget, const BlockSet& converged,
                               bool single_wave) {
    if (value.IsImmediate()) {
        return true;
    }
    if (budget == 0) {
        return false;
    }
    --budget;
    const auto* inst = value.TryInst();
    if (!inst) {
        return false;
    }
    using O = IR::Opcode;
    switch (inst->GetOpcode()) {
    case O::GetAttributeU32:
        return inst->Arg(0).Attribute() == IR::Attribute::WorkgroupId ||
               inst->Arg(0).Attribute() == IR::Attribute::WorkgroupIndex;
    case O::GetUserData:
        return inst->Arg(0).IsImmediate();
    case O::Ballot:
    case O::GroupAny:
        // A completed, legalized gather has the same result for every lane
        // of this workgroup only when it contains one logical wave.
        return single_wave && converged.contains(inst->GetParent());
    case O::ConditionRef:
    case O::IAdd32:
    case O::ISub32:
    case O::IMul32:
    case O::BitwiseAnd32:
    case O::BitwiseOr32:
    case O::BitwiseXor32:
    case O::BitwiseNot32:
    case O::BitwiseAnd64:
    case O::BitwiseOr64:
    case O::BitwiseXor64:
    case O::BitwiseNot64:
    case O::IEqual32:
    case O::IEqual64:
    case O::INotEqual32:
    case O::INotEqual64:
    case O::ULessThan32:
    case O::SLessThan32:
    case O::UGreaterThan32:
    case O::SGreaterThan32:
    case O::ULessThanEqual32:
    case O::SLessThanEqual32:
    case O::UGreaterThanEqual32:
    case O::SGreaterThanEqual32:
    case O::LogicalAnd:
    case O::LogicalOr:
    case O::LogicalXor:
    case O::LogicalNot:
    case O::SelectU1:
    case O::SelectU32:
    case O::SelectU64:
        for (size_t i = 0; i < inst->NumArgs(); ++i) {
            if (!IsWorkgroupUniform(inst->Arg(i), budget, converged, single_wave)) {
                return false;
            }
        }
        return true;
    default:
        return false;
    }
}

inline BlockSet FindConvergedBlocks(const IR::Program& program, bool single_wave) {
    using Type = IR::AbstractSyntaxNode::Type;
    WorkgroupConvergence proof;
    BlockSet result;
    std::vector<const IR::Block*> merges;
    const IR::Block* last_block = nullptr;
    for (const auto& node : program.syntax_list) {
        switch (node.type) {
        case Type::Block:
            last_block = node.data.block;
            if (proof.IsConverged()) {
                result.insert(node.data.block);
            }
            break;
        case Type::If: {
            unsigned budget = 256;
            proof.EnterSelection(
                IsWorkgroupUniform(node.data.if_node.cond, budget, result, single_wave));
            merges.push_back(node.data.if_node.merge);
            break;
        }
        case Type::EndIf:
            if (merges.empty() || merges.back() != node.data.end_if.merge ||
                !proof.LeaveSelection()) {
                return {};
            }
            merges.pop_back();
            break;
        case Type::Loop:
            // The header was emitted just before the loop node, but can be
            // revisited by only a subset of invocations on later iterations.
            result.erase(last_block);
            proof.LoseProof();
            break;
        case Type::Repeat:
        case Type::Break:
        case Type::Return:
        case Type::Unreachable:
            // Without a proof of uniform trip counts and no escaping path,
            // even a later merge is insufficient to establish convergence.
            proof.LoseProof();
            break;
        }
    }
    return proof.IsBalanced() ? result : BlockSet{};
}

} // namespace Shader::Optimization
