// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <unordered_set>
#include <vector>
#include "common/logging/classes.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/logical_wave_layout.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/workgroup_convergence.h"

namespace Shader::Optimization {

using BlockSet = std::unordered_set<const IR::Block*>;

// Positive proof only. Unknown values, memory reads, Phi cycles and physical
// subgroup state never become workgroup-uniform by default. The bounded walk
// also prevents a pathological SSA expression from exhausting the compiler stack.
static bool IsWorkgroupUniform(const IR::Value& value, unsigned& budget, const BlockSet& converged,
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

static BlockSet FindConvergedBlocks(const IR::Program& program, bool single_wave) {
    using Type = IR::AbstractSyntaxNode::Type;
    WorkgroupConvergence proof;
    BlockSet result;
    std::vector<const IR::Block*> merges;
    for (const auto& node : program.syntax_list) {
        switch (node.type) {
        case Type::Block:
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

static IR::U32 ScratchOffset(IR::IREmitter& ir, const IR::U32& index) {
    return ir.ShiftLeftLogical(index, ir.Imm32(2u));
}

// Scratch is written exactly once per invocation. No physical subgroup ID,
// subgroup ordering or cross-subgroup broadcasting is needed.
static IR::U64 GatherBallot(IR::IREmitter& ir, const IR::U32& index, const IR::U32& base,
                            const IR::U1& predicate, const LogicalWaveLayout& layout) {
    ir.WriteSharedU32Scratch(IR::U32{ir.Select(predicate, ir.Imm32(1u), ir.Imm32(0u))},
                             ScratchOffset(ir, index));
    ir.Barrier();
    IR::U32 lo = ir.Imm32(0u);
    IR::U32 hi = ir.Imm32(0u);
    for (u32 i = 0; i < LogicalWaveLayout::Width; ++i) {
        const IR::U32 source = ir.IAdd(base, ir.Imm32(i));
        const auto valid = ir.ILessThan(source, ir.Imm32(layout.invocations), false);
        const IR::U32 safe = ir.UMin(source, ir.Imm32(layout.invocations - 1));
        const auto bit = ir.LoadSharedU32Scratch(ScratchOffset(ir, safe));
        const IR::U32 masked{ir.Select(valid, bit, ir.Imm32(0u))};
        const IR::U32 shifted = ir.ShiftLeftLogical(masked, ir.Imm32(i & 31u));
        if (i < 32) {
            lo = ir.BitwiseOr(lo, shifted);
        } else {
            hi = ir.BitwiseOr(hi, shifted);
        }
    }
    // Prevent subsequent operations from reusing scratch until all reads finish.
    ir.Barrier();
    return ir.PackUint2x32(ir.CompositeConstruct(lo, hi));
}

void LowerWave64BallotPass(IR::Program& program, const RuntimeInfo& runtime_info,
                           const Profile& profile) {
    if (program.info.hw_stage != HwStage::Compute || profile.subgroup_size == 64) {
        return;
    }

    const auto [x, y, z] = runtime_info.hw.cs.workgroup_size;
    const auto layout = LogicalWaveLayout::Make(x, y, z);
    if (!layout) {
        LOG_WARNING(Render_Recompiler, "Invalid logical wave workgroup dimensions");
        return;
    }
    const bool scratch_fits =
        layout->FitsScratch(runtime_info.hw.cs.shared_memory_size, profile.max_shared_memory_size);
    const auto converged_blocks = FindConvergedBlocks(
        program, scratch_fits && layout->invocations <= LogicalWaveLayout::Width);
    std::vector<IR::Inst*> worklist;
    for (IR::Block* block : program.blocks) {
        const bool converged = converged_blocks.contains(block);
        for (IR::Inst& inst : block->Instructions()) {
            switch (inst.GetOpcode()) {
            case IR::Opcode::LaneId:
            case IR::Opcode::WaveId:
            case IR::Opcode::MaskedBitCount32:
            case IR::Opcode::InverseBallot:
            case IR::Opcode::BallotFindLsb:
                worklist.push_back(&inst);
                break;
            case IR::Opcode::ReadLane:
            case IR::Opcode::Shuffle:
            case IR::Opcode::ShuffleXor:
            case IR::Opcode::QuadBroadcast:
            case IR::Opcode::Ballot:
            case IR::Opcode::GroupAny:
                if (converged && scratch_fits) {
                    worklist.push_back(&inst);
                } else {
                    LOG_WARNING(Render_Recompiler,
                                "{} requires virtual wave execution (converged={}, scratch={})",
                                inst.GetOpcode(), converged, scratch_fits);
                }
                break;
            case IR::Opcode::WriteLane:
                if (converged) {
                    worklist.push_back(&inst);
                } else {
                    LOG_WARNING(Render_Recompiler, "WriteLane requires virtual wave execution");
                }
                break;
            default:
                break;
            }
        }
    }

    for (IR::Inst* inst : worklist) {
        IR::IREmitter ir{*inst->GetParent(), IR::Block::InstructionList::s_iterator_to(*inst)};
        const IR::U32 index = ir.GetAttributeU32(IR::Attribute::LocalInvocationIndex);
        const IR::U32 lane = ir.BitwiseAnd(index, ir.Imm32(LogicalWaveLayout::LaneMask));
        const IR::U32 base = ir.BitwiseAnd(index, ir.Imm32(~LogicalWaveLayout::LaneMask));
        switch (inst->GetOpcode()) {
        case IR::Opcode::LaneId:
            inst->ReplaceUsesWithAndRemove(lane);
            break;
        case IR::Opcode::WaveId:
            inst->ReplaceUsesWithAndRemove(ir.ShiftRightLogical(index, ir.Imm32(6u)));
            break;
        case IR::Opcode::MaskedBitCount32: {
            const IR::U64 mask =
                ir.ISub(ir.ShiftLeftLogical(ir.Imm64(u64{1}), lane), ir.Imm64(u64{1}));
            const IR::U32 word{
                ir.CompositeExtract(ir.UnpackUint2x32(mask), inst->Arg(2).U1() ? 1u : 0u)};
            const auto count = ir.BitCount(ir.BitwiseAnd(IR::U32{inst->Arg(0)}, word));
            inst->ReplaceUsesWithAndRemove(ir.IAdd(count, IR::U32{inst->Arg(1)}));
            break;
        }
        case IR::Opcode::InverseBallot: {
            const IR::U64 bit =
                ir.BitwiseAnd(ir.ShiftRightLogical(IR::U64{inst->Arg(0)}, lane), ir.Imm64(u64{1}));
            inst->ReplaceUsesWithAndRemove(ir.INotEqual(bit, ir.Imm64(u64{0})));
            break;
        }
        case IR::Opcode::BallotFindLsb:
            inst->ReplaceUsesWithAndRemove(ir.FindILsb(IR::U64{inst->Arg(0)}));
            break;
        case IR::Opcode::WriteLane: {
            const IR::U32 target =
                ir.BitwiseAnd(IR::U32{inst->Arg(2)}, ir.Imm32(LogicalWaveLayout::LaneMask));
            const auto match = ir.IEqual(lane, target);
            inst->ReplaceUsesWithAndRemove(ir.Select(match, inst->Arg(1), inst->Arg(0)));
            break;
        }
        case IR::Opcode::ReadLane:
        case IR::Opcode::Shuffle:
        case IR::Opcode::ShuffleXor:
        case IR::Opcode::QuadBroadcast: {
            const auto opcode = inst->GetOpcode();
            IR::U32 target{inst->Arg(1)};
            if (opcode == IR::Opcode::ShuffleXor) {
                target = ir.BitwiseXor(lane, target);
            } else if (opcode == IR::Opcode::QuadBroadcast) {
                target = ir.BitwiseOr(ir.BitwiseAnd(lane, ir.Imm32(~3u)),
                                      ir.BitwiseAnd(target, ir.Imm32(3u)));
            } else if (opcode == IR::Opcode::ReadLane) {
                target = ir.BitwiseAnd(target, ir.Imm32(LogicalWaveLayout::LaneMask));
            }
            ir.WriteSharedU32Scratch(IR::U32{inst->Arg(0)}, ScratchOffset(ir, index));
            ir.Barrier();
            const IR::U32 source = ir.IAdd(base, target);
            // A missing lane in the final partial wave is undefined; keep the
            // actual LDS access in bounds rather than reading another workgroup.
            const auto valid =
                ir.LogicalAnd(ir.ILessThan(target, ir.Imm32(LogicalWaveLayout::Width), false),
                              ir.ILessThan(source, ir.Imm32(layout->invocations), false));
            // Avoid reading another logical wave even for an invalid shuffle index.
            const IR::U32 safe{ir.Select(valid, source, index)};
            const auto value = ir.LoadSharedU32Scratch(ScratchOffset(ir, safe));
            ir.Barrier();
            inst->ReplaceUsesWithAndRemove(value);
            program.info.shared_scratch_segment.SetMinSize(layout->ScratchBytes());
            break;
        }
        case IR::Opcode::Ballot:
        case IR::Opcode::GroupAny: {
            const bool any = inst->GetOpcode() == IR::Opcode::GroupAny;
            const auto mask = GatherBallot(ir, index, base, IR::U1{inst->Arg(0)}, *layout);
            if (any) {
                inst->ReplaceUsesWithAndRemove(ir.INotEqual(mask, ir.Imm64(u64{0})));
            } else {
                inst->ReplaceUsesWithAndRemove(mask);
            }
            program.info.shared_scratch_segment.SetMinSize(layout->ScratchBytes());
            break;
        }
        default:
            break;
        }
    }
}
} // namespace Shader::Optimization
