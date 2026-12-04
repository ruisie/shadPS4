// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <vector>
#include "common/logging/classes.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/logical_wave_layout.h"
#include "shader_recompiler/profile.h"

namespace Shader::Optimization {

// Only the straight-line entry prefix is proven converged here. In particular,
// a condition that is wave-uniform is NOT necessarily workgroup-uniform.
// General divergent execution requires the virtual-wave execution path.
static std::vector<IR::Block*> EntryPrefix(const IR::Program& program) {
    using Type = IR::AbstractSyntaxNode::Type;
    std::vector<IR::Block*> blocks;
    for (const auto& node : program.syntax_list) {
        if (node.type != Type::Block) {
            break;
        }
        blocks.push_back(node.data.block);
    }
    return blocks;
}

static IR::U32 ScratchOffset(IR::IREmitter& ir, const IR::U32& index) {
    return ir.ShiftLeftLogical(index, ir.Imm32(2u));
}

// Scratch is written exactly once per invocation. No physical subgroup ID,
// subgroup ordering or cross-subgroup broadcasting is needed.
static IR::U64 GatherBallot(IR::IREmitter& ir, const IR::U32& index,
                            const IR::U32& base, const IR::U1& predicate,
                            const LogicalWaveLayout& layout) {
    ir.WriteSharedU32Scratch(
        IR::U32{ir.Select(predicate, ir.Imm32(1u), ir.Imm32(0u))},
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
    const bool scratch_fits = layout->FitsScratch(runtime_info.hw.cs.shared_memory_size,
                                                   profile.max_shared_memory_size);
    const auto prefix = EntryPrefix(program);
    std::vector<IR::Inst*> worklist;
    for (IR::Block* block : program.blocks) {
        const bool converged = std::ranges::find(prefix, block) != prefix.end();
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
            const IR::U64 mask = ir.ISub(ir.ShiftLeftLogical(ir.Imm64(u64{1}), lane),
                                        ir.Imm64(u64{1}));
            const IR::U32 word{
                ir.CompositeExtract(ir.UnpackUint2x32(mask), inst->Arg(2).U1() ? 1u : 0u)};
            const auto count = ir.BitCount(ir.BitwiseAnd(IR::U32{inst->Arg(0)}, word));
            inst->ReplaceUsesWithAndRemove(ir.IAdd(count, IR::U32{inst->Arg(1)}));
            break;
        }
        case IR::Opcode::InverseBallot: {
            const IR::U64 bit = ir.BitwiseAnd(
                ir.ShiftRightLogical(IR::U64{inst->Arg(0)}, lane), ir.Imm64(u64{1}));
            inst->ReplaceUsesWithAndRemove(ir.INotEqual(bit, ir.Imm64(u64{0})));
            break;
        }
        case IR::Opcode::BallotFindLsb:
            inst->ReplaceUsesWithAndRemove(ir.FindILsb(IR::U64{inst->Arg(0)}));
            break;
        case IR::Opcode::WriteLane: {
            const IR::U32 target = ir.BitwiseAnd(IR::U32{inst->Arg(2)},
                                                 ir.Imm32(LogicalWaveLayout::LaneMask));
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
            const auto valid = ir.LogicalAnd(
                ir.ILessThan(target, ir.Imm32(LogicalWaveLayout::Width), false),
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
