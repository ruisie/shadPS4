// SPDX-FileCopyrightText: Copyright 2025 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <unordered_map>
#include <queue>
#include "shader_recompiler/ir/program.h"

namespace Shader::Optimization {

// A dynamic write lane can alias any following read and must stop the walk.
// An immediate source is a broadcast constant, not an instruction pointer.
static IR::Value SearchChain(IR::Value value, u32 lane) {
    while (auto* inst = value.TryInst()) {
        if (inst->GetOpcode() != IR::Opcode::WriteLane ||
            !inst->Arg(2).IsImmediate() || (inst->Arg(2).U32() & 63u) == lane) {
            break;
        }
        value = inst->Arg(0);
    }
    return value;
}

static bool IsMatchingWrite(const IR::Inst* inst, u32 lane) {
    return inst && inst->GetOpcode() == IR::Opcode::WriteLane &&
           inst->Arg(2).IsImmediate() && (inst->Arg(2).U32() & 63u) == lane;
}

static bool IsPossibleToEliminate(IR::Value value, u32 lane) {
    boost::container::small_vector<IR::Inst*, 16> visited;
    std::queue<IR::Value> queue;
    queue.push(value);
    while (!queue.empty()) {
        const auto current = SearchChain(queue.front(), lane);
        queue.pop();
        auto* inst = current.TryInst();
        if (!inst || IsMatchingWrite(inst, lane) ||
            inst->GetOpcode() == IR::Opcode::UndefU32) {
            continue;
        }
        // A readlane, dynamic writelane, or arbitrary vector expression is
        // not a scalar phi source. Leave the original exchange intact.
        if (inst->GetOpcode() != IR::Opcode::Phi) {
            return false;
        }
        if (std::ranges::find(visited, inst) != visited.end()) {
            continue;
        }
        visited.push_back(inst);
        for (size_t i = 0; i < inst->NumArgs(); ++i) {
            queue.push(inst->Arg(i));
        }
    }
    return true;
}

// Eliminate lane exchanges only when the operand is invariant over every
// invocation, not merely uniform within the current native subgroup. Restrict
// the proof to entry-block pure expressions; divergent phi/vector loads are
// not admitted here.
static bool IsEntryUniform(IR::Value value, u32 depth = 0) {
    if (value.IsEmpty() || depth >= 32) {
        return false;
    }
    if (value.IsImmediate()) {
        return true;
    }
    const auto* inst = value.TryInst();
    if (!inst || !inst->GetParent() || !inst->GetParent()->ImmPredecessors().empty()) {
        return false;
    }
    switch (inst->GetOpcode()) {
    case IR::Opcode::GetUserData:
        return true;
    case IR::Opcode::IAdd32:
    case IR::Opcode::ISub32:
    case IR::Opcode::IMul32:
    case IR::Opcode::BitwiseAnd32:
    case IR::Opcode::BitwiseOr32:
    case IR::Opcode::BitwiseXor32:
    case IR::Opcode::BitwiseNot32:
    case IR::Opcode::ShiftLeftLogical32:
    case IR::Opcode::ShiftRightLogical32:
    case IR::Opcode::ShiftRightArithmetic32:
    case IR::Opcode::IEqual32:
    case IR::Opcode::INotEqual32:
    case IR::Opcode::LogicalAnd:
    case IR::Opcode::LogicalOr:
    case IR::Opcode::LogicalNot:
    case IR::Opcode::SelectU32:
        for (size_t i = 0; i < inst->NumArgs(); ++i) {
            if (!IsEntryUniform(inst->Arg(i), depth + 1)) {
                return false;
            }
        }
        return true;
    default:
        return false;
    }
}

using PhiMap = std::unordered_map<IR::Inst*, IR::Value>;

static IR::Value GetRealValue(PhiMap& phi_map, IR::Value value, u32 lane) {
    const auto source = SearchChain(value, lane);
    auto* inst = source.TryInst();
    if (!inst) {
        return source;
    }
    if (IsMatchingWrite(inst, lane)) {
        return inst->Arg(1);
    }

    // If this is a phi, duplicate it and populate its arguments with real values.
    if (inst->GetOpcode() == IR::Opcode::Phi) {
        // We are in a phi cycle, use the already duplicated phi.
        const auto [it, is_new_phi] = phi_map.try_emplace(inst);
        if (!is_new_phi) {
            return it->second;
        }

        // Create new phi and insert it right before the old one.
        const auto insert_point = IR::Block::InstructionList::s_iterator_to(*inst);
        IR::Block* block = inst->GetParent();
        IR::Inst* const new_phi{&*block->PrependNewInst(insert_point, IR::Opcode::Phi)};
        new_phi->SetFlags(IR::Type::U32);
        it->second = IR::Value{new_phi};

        // Gather all arguments.
        boost::container::small_vector<IR::Value, 5> phi_args;
        for (size_t arg_index = 0; arg_index < inst->NumArgs(); arg_index++) {
            IR::Value arg = inst->Arg(arg_index);
            if (!arg.IsImmediate()) {
                arg = GetRealValue(phi_map, arg, lane);
            }
            phi_args.push_back(arg);
        }
        for (size_t arg_index = 0; arg_index < inst->NumArgs(); arg_index++) {
            new_phi->AddPhiOperand(inst->PhiBlock(arg_index), phi_args[arg_index]);
        }
        return IR::Value{new_phi};
    }
    if (inst->GetOpcode() == IR::Opcode::UndefU32) {
        return IR::Value{inst};
    }
    UNREACHABLE();
}

void ReadLaneEliminationPass(IR::Program& program) {
    PhiMap phi_map;
    std::vector<IR::Inst*> worklist;
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            const auto op = inst.GetOpcode();
            if (op != IR::Opcode::ReadLane && op != IR::Opcode::ReadFirstLane) {
                continue;
            }
            if (IsEntryUniform(inst.Arg(0))) {
                inst.ReplaceUsesWith(inst.Arg(0));
                continue;
            }
            if (op != IR::Opcode::ReadLane || !inst.Arg(1).IsImmediate()) {
                continue;
            }

            const u32 lane = inst.Arg(1).U32() & 63u;
            const auto source = SearchChain(inst.Arg(0), lane);
            auto* prod = source.TryInst();
            IR::Value replacement{};

            // Check simple case of no control flow and phis.
            if (!prod) {
                replacement = source;
            } else if (IsMatchingWrite(prod, lane)) {
                replacement = prod->Arg(1);
            } else if (prod->GetOpcode() == IR::Opcode::Phi &&
                       IsPossibleToEliminate(source, lane)) {
                replacement = GetRealValue(phi_map, source, lane);
                for (const auto& [_, phi_value] : phi_map) {
                    worklist.push_back(phi_value.Inst());
                }
                phi_map.clear();
            }
            if (replacement.IsEmpty()) {
                continue;
            }

            for (auto& [user, operand] : inst.Uses()) {
                if (user->GetOpcode() == IR::Opcode::Phi) {
                    worklist.push_back(user);
                }
            }
            inst.ReplaceUsesWith(replacement);
        }
    }
    // Attempt to resolve phis that have become trivial
    while (!worklist.empty()) {
        IR::Inst* phi = worklist.back();
        worklist.pop_back();

        if (phi->GetOpcode() == IR::Opcode::Void) {
            continue;
        }

        IR::Value same;
        bool non_trivial = false;
        for (size_t i = 0; i < phi->NumArgs(); ++i) {
            const IR::Value op{phi->Arg(i)};
            if (op == same || op == IR::Value{phi}) {
                // Unique value or self-reference
                continue;
            }
            if (!same.IsEmpty()) {
                // The phi merges at least two values: not trivial
                non_trivial = true;
                break;
            }
            same = op;
        }
        if (non_trivial) {
            continue;
        }

        IR::Block* block = phi->GetParent();
        if (same.IsEmpty()) {
            continue;
        }

        // Add phi users to worklist since they may have become trivial
        for (const auto& [user, operand] : phi->Uses()) {
            if (user->GetOpcode() == IR::Opcode::Phi && user != phi) {
                worklist.push_back(user);
            }
        }
        phi->ReplaceUsesWithAndRemove(same);
        auto it = IR::Block::InstructionList::s_iterator_to(*phi);
        block->Instructions().erase(it);
    }
}

} // namespace Shader::Optimization
