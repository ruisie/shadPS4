// SPDX-FileCopyrightText: Copyright 2025 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <optional>
#include <unordered_set>
#include <vector>
#include "shader_recompiler/ir/ir_emitter.h"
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

// Entry-defined expressions can be evaluated for a different logical lane
// without communicating with a different host subgroup. Only admit pure
// expressions over the logical lane ID and draw/dispatch-invariant inputs.
// In particular, a vertex attribute, fragment input, memory read, phi, or
// collective is not a replayable leaf. Keep this proof separate from the
// actual cloning so an unsuccessful attempt never changes the graph.
static bool IsLaneReplayArithmetic(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::IAdd32:
    case IR::Opcode::IAdd64:
    case IR::Opcode::ISub32:
    case IR::Opcode::ISub64:
    case IR::Opcode::IMul32:
    case IR::Opcode::IMul64:
    case IR::Opcode::BitwiseAnd32:
    case IR::Opcode::BitwiseAnd64:
    case IR::Opcode::BitwiseOr32:
    case IR::Opcode::BitwiseOr64:
    case IR::Opcode::BitwiseXor32:
    case IR::Opcode::BitwiseXor64:
    case IR::Opcode::BitwiseNot32:
    case IR::Opcode::BitwiseNot64:
    case IR::Opcode::ShiftLeftLogical32:
    case IR::Opcode::ShiftLeftLogical64:
    case IR::Opcode::ShiftRightLogical32:
    case IR::Opcode::ShiftRightLogical64:
    case IR::Opcode::ShiftRightArithmetic32:
    case IR::Opcode::ShiftRightArithmetic64:
    case IR::Opcode::BitFieldInsert32:
    case IR::Opcode::BitFieldInsert64:
    case IR::Opcode::BitFieldSExtract:
    case IR::Opcode::BitFieldUExtract:
    case IR::Opcode::BitCount32:
    case IR::Opcode::BitCount64:
    case IR::Opcode::FindILsb32:
    case IR::Opcode::FindILsb64:
    case IR::Opcode::FindSMsb32:
    case IR::Opcode::FindUMsb32:
    case IR::Opcode::FindUMsb64:
    case IR::Opcode::SMin32:
    case IR::Opcode::UMin32:
    case IR::Opcode::SMax32:
    case IR::Opcode::UMax32:
    case IR::Opcode::IEqual32:
    case IR::Opcode::IEqual64:
    case IR::Opcode::INotEqual32:
    case IR::Opcode::INotEqual64:
    case IR::Opcode::SLessThan32:
    case IR::Opcode::SLessThan64:
    case IR::Opcode::ULessThan32:
    case IR::Opcode::ULessThan64:
    case IR::Opcode::SGreaterThan32:
    case IR::Opcode::SGreaterThan64:
    case IR::Opcode::UGreaterThan32:
    case IR::Opcode::UGreaterThan64:
    case IR::Opcode::SLessThanEqual32:
    case IR::Opcode::SLessThanEqual64:
    case IR::Opcode::ULessThanEqual32:
    case IR::Opcode::ULessThanEqual64:
    case IR::Opcode::SGreaterThanEqual32:
    case IR::Opcode::SGreaterThanEqual64:
    case IR::Opcode::UGreaterThanEqual32:
    case IR::Opcode::UGreaterThanEqual64:
    case IR::Opcode::LogicalAnd:
    case IR::Opcode::LogicalOr:
    case IR::Opcode::LogicalXor:
    case IR::Opcode::LogicalNot:
    case IR::Opcode::SelectU1:
    case IR::Opcode::SelectU32:
    case IR::Opcode::SelectU64:
    case IR::Opcode::SelectF32:
    case IR::Opcode::PackUint2x32:
    case IR::Opcode::UnpackUint2x32:
    case IR::Opcode::CompositeConstructU32x2:
    case IR::Opcode::CompositeConstructU32x3:
    case IR::Opcode::CompositeConstructU32x4:
    case IR::Opcode::CompositeExtractU32x2:
    case IR::Opcode::CompositeExtractU32x3:
    case IR::Opcode::CompositeExtractU32x4:
    case IR::Opcode::BitCastU32F32:
    case IR::Opcode::BitCastF32U32:
    case IR::Opcode::ConvertU64U32:
    case IR::Opcode::ConvertU32U16:
    case IR::Opcode::ConvertU16U32:
    case IR::Opcode::ConvertU32U8:
    case IR::Opcode::ConvertU8U32:
    case IR::Opcode::CompositeConstructU32x2x2:
    case IR::Opcode::CompositeInsertU32x2:
    case IR::Opcode::CompositeInsertU32x3:
    case IR::Opcode::CompositeInsertU32x4:
    case IR::Opcode::CompositeShuffleU32x2:
    case IR::Opcode::CompositeShuffleU32x3:
    case IR::Opcode::CompositeShuffleU32x4:
    case IR::Opcode::CompositeConstructF32x2:
    case IR::Opcode::CompositeConstructF32x3:
    case IR::Opcode::CompositeConstructF32x4:
    case IR::Opcode::CompositeConstructF32x2x2:
    case IR::Opcode::CompositeExtractF32x2:
    case IR::Opcode::CompositeExtractF32x3:
    case IR::Opcode::CompositeExtractF32x4:
    case IR::Opcode::CompositeInsertF32x2:
    case IR::Opcode::CompositeInsertF32x3:
    case IR::Opcode::CompositeInsertF32x4:
    case IR::Opcode::CompositeShuffleF32x2:
    case IR::Opcode::CompositeShuffleF32x3:
    case IR::Opcode::CompositeShuffleF32x4:
    case IR::Opcode::BitCastU16F16:
    case IR::Opcode::BitCastF16U16:
    case IR::Opcode::PackDouble2x32:
    case IR::Opcode::UnpackDouble2x32:
    case IR::Opcode::PackUnorm2x16:
    case IR::Opcode::UnpackUnorm2x16:
    case IR::Opcode::PackSnorm2x16:
    case IR::Opcode::UnpackSnorm2x16:
    case IR::Opcode::PackUint2x16:
    case IR::Opcode::UnpackUint2x16:
    case IR::Opcode::PackSint2x16:
    case IR::Opcode::UnpackSint2x16:
    case IR::Opcode::PackHalf2x16:
    case IR::Opcode::UnpackHalf2x16:
    case IR::Opcode::PackUnorm4x8:
    case IR::Opcode::UnpackUnorm4x8:
    case IR::Opcode::PackSnorm4x8:
    case IR::Opcode::UnpackSnorm4x8:
    case IR::Opcode::PackUint4x8:
    case IR::Opcode::UnpackUint4x8:
    case IR::Opcode::PackSint4x8:
    case IR::Opcode::UnpackSint4x8:
    case IR::Opcode::PackUfloat10_11_11:
    case IR::Opcode::UnpackUfloat10_11_11:
    case IR::Opcode::PackUnorm2_10_10_10:
    case IR::Opcode::UnpackUnorm2_10_10_10:
    case IR::Opcode::PackSnorm2_10_10_10:
    case IR::Opcode::UnpackSnorm2_10_10_10:
    case IR::Opcode::PackUint2_10_10_10:
    case IR::Opcode::UnpackUint2_10_10_10:
    case IR::Opcode::PackSint2_10_10_10:
    case IR::Opcode::UnpackSint2_10_10_10:
    case IR::Opcode::FPAbs32:
    case IR::Opcode::FPAbs64:
    case IR::Opcode::FPAdd32:
    case IR::Opcode::FPAdd64:
    case IR::Opcode::FPSub32:
    case IR::Opcode::FPFma32:
    case IR::Opcode::FPFma64:
    case IR::Opcode::FPMax32:
    case IR::Opcode::FPMax64:
    case IR::Opcode::FPMin32:
    case IR::Opcode::FPMin64:
    case IR::Opcode::FPMinTri32:
    case IR::Opcode::FPMaxTri32:
    case IR::Opcode::FPMul32:
    case IR::Opcode::FPMul64:
    case IR::Opcode::FPDiv32:
    case IR::Opcode::FPDiv64:
    case IR::Opcode::FPNeg32:
    case IR::Opcode::FPNeg64:
    case IR::Opcode::FPRecip32:
    case IR::Opcode::FPRecip64:
    case IR::Opcode::FPRecipSqrt32:
    case IR::Opcode::FPRecipSqrt64:
    case IR::Opcode::FPSqrt:
    case IR::Opcode::FPSqrt64:
    case IR::Opcode::FPSin:
    case IR::Opcode::FPExp2:
    case IR::Opcode::FPPow:
    case IR::Opcode::FPLdexp:
    case IR::Opcode::FPLdexp64:
    case IR::Opcode::FPCos:
    case IR::Opcode::FPLog2:
    case IR::Opcode::FPSaturate32:
    case IR::Opcode::FPSaturate64:
    case IR::Opcode::FPClamp32:
    case IR::Opcode::FPClamp64:
    case IR::Opcode::FPRoundEven32:
    case IR::Opcode::FPRoundEven64:
    case IR::Opcode::FPFloor32:
    case IR::Opcode::FPFloor64:
    case IR::Opcode::FPCeil32:
    case IR::Opcode::FPCeil64:
    case IR::Opcode::FPTrunc32:
    case IR::Opcode::FPTrunc64:
    case IR::Opcode::FPFract32:
    case IR::Opcode::FPFract64:
    case IR::Opcode::FPFrexpSig32:
    case IR::Opcode::FPFrexpSig64:
    case IR::Opcode::FPFrexpExp32:
    case IR::Opcode::FPFrexpExp64:
    case IR::Opcode::FPOrdEqual32:
    case IR::Opcode::FPOrdEqual64:
    case IR::Opcode::FPUnordEqual32:
    case IR::Opcode::FPUnordEqual64:
    case IR::Opcode::FPOrdNotEqual32:
    case IR::Opcode::FPOrdNotEqual64:
    case IR::Opcode::FPUnordNotEqual32:
    case IR::Opcode::FPUnordNotEqual64:
    case IR::Opcode::FPOrdLessThan32:
    case IR::Opcode::FPOrdLessThan64:
    case IR::Opcode::FPUnordLessThan32:
    case IR::Opcode::FPUnordLessThan64:
    case IR::Opcode::FPOrdGreaterThan32:
    case IR::Opcode::FPOrdGreaterThan64:
    case IR::Opcode::FPUnordGreaterThan32:
    case IR::Opcode::FPUnordGreaterThan64:
    case IR::Opcode::FPOrdLessThanEqual32:
    case IR::Opcode::FPOrdLessThanEqual64:
    case IR::Opcode::FPUnordLessThanEqual32:
    case IR::Opcode::FPUnordLessThanEqual64:
    case IR::Opcode::FPOrdGreaterThanEqual32:
    case IR::Opcode::FPOrdGreaterThanEqual64:
    case IR::Opcode::FPUnordGreaterThanEqual32:
    case IR::Opcode::FPUnordGreaterThanEqual64:
    case IR::Opcode::FPIsNan32:
    case IR::Opcode::FPIsNan64:
    case IR::Opcode::FPIsInf32:
    case IR::Opcode::FPIsInf64:
    case IR::Opcode::FPCmpClass32:
    case IR::Opcode::INeg32:
    case IR::Opcode::INeg64:
    case IR::Opcode::IAbs32:
    case IR::Opcode::SClamp32:
    case IR::Opcode::UClamp32:
    case IR::Opcode::ConvertS32F32:
    case IR::Opcode::ConvertS32F64:
    case IR::Opcode::ConvertU32F32:
    case IR::Opcode::ConvertU32F64:
    case IR::Opcode::ConvertF16F32:
    case IR::Opcode::ConvertF32F16:
    case IR::Opcode::ConvertF32F64:
    case IR::Opcode::ConvertF64F32:
    case IR::Opcode::ConvertF32S32:
    case IR::Opcode::ConvertF32U32:
    case IR::Opcode::ConvertF64S32:
    case IR::Opcode::ConvertF64U32:
    case IR::Opcode::ConvertF32U16:
    case IR::Opcode::ConvertS32S8:
    case IR::Opcode::ConvertS32S16:
        return true;
    default:
        return false;
    }
}

enum class LaneDependency : u8 {
    Uniform,
    Lane,
    Unsupported,
};

class LaneExpression {
public:
    LaneDependency Analyze(IR::Value value, u32 depth = 0) {
        if (value.IsEmpty() || depth >= 64) {
            return LaneDependency::Unsupported;
        }
        if (value.IsImmediate()) {
            return LaneDependency::Uniform;
        }
        const auto* inst = value.TryInst();
        if (!inst || !inst->GetParent() || !inst->GetParent()->ImmPredecessors().empty()) {
            return LaneDependency::Unsupported;
        }
        if (const auto it = dependencies.find(inst); it != dependencies.end()) {
            return it->second;
        }
        if (dependencies.size() >= 256 || !visiting.insert(inst).second) {
            return LaneDependency::Unsupported;
        }
        auto result = LaneDependency::Uniform;
        switch (inst->GetOpcode()) {
        case IR::Opcode::GetUserData:
            break;
        case IR::Opcode::LaneId:
            result = LaneDependency::Lane;
            break;
        case IR::Opcode::WriteLane:
            // A scalar write updates exactly one logical lane. Replaying it
            // at a different lane is sound only if the index and data are
            // wave-invariant. The previous vector value may vary by lane.
            if (Analyze(inst->Arg(1), depth + 1) != LaneDependency::Uniform ||
                Analyze(inst->Arg(2), depth + 1) != LaneDependency::Uniform ||
                Analyze(inst->Arg(0), depth + 1) == LaneDependency::Unsupported) {
                result = LaneDependency::Unsupported;
            } else {
                result = LaneDependency::Lane;
            }
            break;
        default:
            if (!IsLaneReplayArithmetic(inst->GetOpcode())) {
                result = LaneDependency::Unsupported;
                break;
            }
            for (size_t i = 0; i < inst->NumArgs(); ++i) {
                const auto dependency = Analyze(inst->Arg(i), depth + 1);
                if (dependency == LaneDependency::Unsupported) {
                    result = dependency;
                    break;
                }
                if (dependency == LaneDependency::Lane) {
                    result = dependency;
                }
            }
            break;
        }
        visiting.erase(inst);
        dependencies.emplace(inst, result);
        return result;
    }

    IR::Value Replay(IR::Value value, const IR::U32& target, IR::Block& block,
                     IR::Block::iterator point) {
        const auto dependency = Analyze(value);
        ASSERT(dependency != LaneDependency::Unsupported);
        if (dependency == LaneDependency::Uniform) {
            return value;
        }
        const auto* inst = value.Inst();
        if (inst->GetOpcode() == IR::Opcode::LaneId) {
            return target;
        }
        if (const auto it = replayed.find(inst); it != replayed.end()) {
            return it->second;
        }
        if (inst->GetOpcode() == IR::Opcode::WriteLane) {
            const auto previous = Replay(inst->Arg(0), target, block, point);
            IR::IREmitter ir{block, point};
            const auto index = ir.BitwiseAnd(IR::U32{inst->Arg(2)}, ir.Imm32(63));
            const auto match = ir.IEqual(target, index);
            const auto value_at_lane = ir.Select(match, inst->Arg(1), previous);
            return replayed.emplace(inst, value_at_lane).first->second;
        }
        // Recursively materialize dependencies first. The copy must be
        // dominated by its new operands even when the read was not in entry.
        std::vector<IR::Value> args;
        args.reserve(inst->NumArgs());
        for (size_t i = 0; i < inst->NumArgs(); ++i) {
            args.push_back(Replay(inst->Arg(i), target, block, point));
        }
        auto* copy = &*block.PrependNewInst(point, *inst);
        for (size_t i = 0; i < args.size(); ++i) {
            copy->SetArg(i, args[i]);
        }
        return replayed.emplace(inst, IR::Value{copy}).first->second;
    }

private:
    std::unordered_map<const IR::Inst*, LaneDependency> dependencies;
    std::unordered_set<const IR::Inst*> visiting;
    std::unordered_map<const IR::Inst*, IR::Value> replayed;
};

static bool TryEliminatePureExchange(IR::Inst& inst) {
    const auto op = inst.GetOpcode();
    LaneExpression proof;
    const auto dependency = proof.Analyze(inst.Arg(0));
    if (dependency == LaneDependency::Uniform) {
        inst.ReplaceUsesWithAndRemove(inst.Arg(0));
        return true;
    }
    if (dependency != LaneDependency::Lane ||
        (op != IR::Opcode::ReadLane && op != IR::Opcode::Shuffle)) {
        return false;
    }
    auto& block = *inst.GetParent();
    const auto point = IR::Block::InstructionList::s_iterator_to(inst);
    IR::IREmitter ir{block, point};
    // ReadLane and Shuffle take an absolute guest lane index. Recompute the
    // pure expression even when that index belongs to the other host half.
    // Do not use the current host lane ID to guess the guest high bit.
    const IR::U32 index = ir.BitwiseAnd(IR::U32{inst.Arg(1)}, ir.Imm32(63));
    inst.ReplaceUsesWithAndRemove(proof.Replay(inst.Arg(0), index, block, point));
    return true;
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
            if (op != IR::Opcode::ReadLane && op != IR::Opcode::ReadFirstLane &&
                op != IR::Opcode::Shuffle && op != IR::Opcode::ShuffleXor &&
                op != IR::Opcode::QuadBroadcast) {
                continue;
            }
            if (TryEliminatePureExchange(inst)) {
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
