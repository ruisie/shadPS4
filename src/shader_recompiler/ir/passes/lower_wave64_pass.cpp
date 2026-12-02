// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/logging/classes.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"

namespace Shader::Optimization {

// Prove uniformity from a deliberately narrow whitelist of pure operations.
// A wave-uniform SGPR or a subgroup result is not necessarily workgroup-uniform.
// Reject phis (including loop-carried cycles), memory reads and unknown operations.
static bool IsWorkgroupUniform(const IR::Value& value, u32 depth = 0) {
    if (value.IsImmediate()) {
        return true;
    }
    if (depth >= 32) {
        return false;
    }
    const auto* inst = value.TryInst();
    if (!inst) {
        return false;
    }
    switch (inst->GetOpcode()) {
    case IR::Opcode::GetUserData:
        return true;
    case IR::Opcode::GetAttributeU32:
        return inst->Arg(0).Attribute() == IR::Attribute::WorkgroupId ||
               inst->Arg(0).Attribute() == IR::Attribute::WorkgroupIndex;
    case IR::Opcode::ConditionRef:
    case IR::Opcode::LogicalAnd:
    case IR::Opcode::LogicalOr:
    case IR::Opcode::LogicalXor:
    case IR::Opcode::LogicalNot:
    case IR::Opcode::IEqual32:
    case IR::Opcode::IEqual64:
    case IR::Opcode::INotEqual32:
    case IR::Opcode::INotEqual64:
    case IR::Opcode::ULessThan32:
    case IR::Opcode::SLessThan32:
    case IR::Opcode::ULessThanEqual32:
    case IR::Opcode::SLessThanEqual32:
    case IR::Opcode::UGreaterThan32:
    case IR::Opcode::SGreaterThan32:
    case IR::Opcode::UGreaterThanEqual32:
    case IR::Opcode::SGreaterThanEqual32:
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
    case IR::Opcode::SelectU1:
    case IR::Opcode::SelectU32:
    case IR::Opcode::SelectU64:
        for (size_t i = 0; i < inst->NumArgs(); ++i) {
            if (!IsWorkgroupUniform(inst->Arg(i), depth + 1)) {
                return false;
            }
        }
        return true;
    default:
        return false;
    }
}

// Workgroup barriers are valid in conditional regions only when every invocation
// takes the same path. Loops remain conservative until their exit conditions and
// loop-carried phis can be proven uniform as well.
static std::vector<IR::Block*> FindUniformBlocks(const IR::Program& program) {
    using Type = IR::AbstractSyntaxNode::Type;
    std::vector<IR::Block*> blocks;
    std::vector<bool> uniform{true};
    for (const auto& node : program.syntax_list) {
        switch (node.type) {
        case Type::If:
            uniform.push_back(uniform.back() && IsWorkgroupUniform(node.data.if_node.cond));
            break;
        case Type::Loop:
            uniform.push_back(false);
            break;
        case Type::EndIf:
        case Type::Repeat:
            if (uniform.size() == 1) {
                return {};
            }
            uniform.pop_back();
            break;
        case Type::Return:
        case Type::Unreachable:
            return blocks;
        case Type::Block:
            if (uniform.back()) {
                blocks.push_back(node.data.block);
            }
            break;
        default:
            break;
        }
    }
    return blocks;
}

static IR::Inst* FindBallotForMaskedBitCount(const IR::Inst& mbcnt) {
    IR::Value value = mbcnt.Arg(0);
    if (value.IsImmediate()) {
        return nullptr;
    }
    IR::Inst* inst = value.Inst();
    if (inst->GetOpcode() != IR::Opcode::CompositeExtractU32x2 || inst->Arg(0).IsImmediate()) {
        return nullptr;
    }
    inst = inst->Arg(0).Inst();
    if (inst->GetOpcode() != IR::Opcode::UnpackUint2x32 || inst->Arg(0).IsImmediate()) {
        return nullptr;
    }
    inst = inst->Arg(0).Inst();
    return inst->GetOpcode() == IR::Opcode::Ballot ? inst : nullptr;
}

void LowerWave64BallotPass(IR::Program& program, const RuntimeInfo& runtime_info,
                           const Profile& profile) {
    if (program.info.hw_stage != HwStage::Compute || profile.subgroup_size == 0) {
        return;
    }

    const auto [size_x, size_y, size_z] = runtime_info.hw.cs.workgroup_size;
    const u32 num_threads = size_x * size_y * size_z;
    if (num_threads == 0) {
        return;
    }

    const bool emulate_wave = profile.subgroup_size < 64;
    const u32 ordered_scratch = ((num_threads + 63) / 64) * 2 * sizeof(u32);
    const u32 scratch_size = num_threads * sizeof(u32);
    const u32 guest_size = runtime_info.hw.cs.shared_memory_size;
    const u64 total_size = u64{Common::AlignUp(guest_size, 4)} + scratch_size;
    const bool can_use_scratch = total_size <= profile.max_shared_memory_size;
    std::vector<IR::Inst*> worklist;
    const auto uniform_blocks = FindUniformBlocks(program);
    for (IR::Block* block : program.blocks) {
        const bool is_uniform = std::ranges::contains(uniform_blocks, block);
        const auto push_worklist = [&](IR::Inst& inst) {
            if (is_uniform && can_use_scratch) {
                worklist.push_back(&inst);
            } else {
                LOG_WARNING(Render_Recompiler, "{} instruction requires uniform control flow and available LDS",
                            inst.GetOpcode());
            }
        };
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::SerialOrderedCount) {
                if (emulate_wave || num_threads > 64) {
                    const u32 needed = emulate_wave ? std::max(scratch_size, ordered_scratch)
                                                     : ordered_scratch;
                    ASSERT_MSG(is_uniform &&
                                   u64{Common::AlignUp(guest_size, 4)} + needed <=
                                       profile.max_shared_memory_size,
                               "Ordered count requires uniform control flow and available LDS");
                    program.info.shared_scratch_segment.SetMinSize(ordered_scratch);
                    program.info.shared_scratch_segment.SetMinAlignment(4);
                    program.info.shared_scratch_segment.UseType(IR::Type::U32);
                    program.info.loads.Set(IR::Attribute::LocalInvocationIndex);
                }
            } else if (!emulate_wave) {
                continue;
            } else if (inst.GetOpcode() == IR::Opcode::ReadLane ||
                inst.GetOpcode() == IR::Opcode::Shuffle ||
                inst.GetOpcode() == IR::Opcode::ShuffleXor ||
                inst.GetOpcode() == IR::Opcode::Ballot) {
                push_worklist(inst);
            } else if (inst.GetOpcode() == IR::Opcode::WaveId ||
                       inst.GetOpcode() == IR::Opcode::LaneId ||
                       inst.GetOpcode() == IR::Opcode::WriteLane ||
                       inst.GetOpcode() == IR::Opcode::InverseBallot ||
                       inst.GetOpcode() == IR::Opcode::BallotFindLsb) {
                worklist.push_back(&inst);
            } else if (inst.GetOpcode() == IR::Opcode::MaskedBitCount32) {
                IR::Inst* const ballot = FindBallotForMaskedBitCount(inst);
                if (ballot == nullptr ||
                    (can_use_scratch && std::ranges::contains(uniform_blocks, ballot->GetParent()))) {
                    worklist.push_back(&inst);
                }
            }
        }
    }
    if (worklist.empty()) {
        return;
    }

    Info::SharedMemorySegment& shared_scratch_segment = program.info.shared_scratch_segment;

    for (IR::Inst* inst : worklist) {
        LOG_INFO(Render_Recompiler, "Lowering {} instruction for wave64", inst->GetOpcode());
        IR::IREmitter ir{*inst->GetParent(), IR::Block::InstructionList::s_iterator_to(*inst)};
        // GCN lanes follow the workgroup's linear invocation index. Vulkan does
        // not require native subgroup IDs to enumerate contiguous guest lanes.
        const IR::U32 invocation_index = ir.GetAttributeU32(IR::Attribute::LocalInvocationIndex);
        const IR::U32 lane = ir.BitwiseAnd(invocation_index, ir.Imm32(63));
        const IR::U32 wave_base = ir.BitwiseAnd(invocation_index, ir.Imm32(~63u));
        const auto byte_offset = [&](const IR::U32& index) {
            return ir.ShiftLeftLogical(index, ir.Imm32(2));
        };
        const auto load_lane = [&](const IR::U32& target_lane) {
            const IR::U32 target = ir.IAdd(wave_base, target_lane);
            const IR::U1 valid = ir.ILessThan(target, ir.Imm32(num_threads), false);
            const IR::U32 safe_target{ir.Select(valid, target, wave_base)};
            const IR::U32 loaded = ir.LoadSharedU32Scratch(byte_offset(safe_target));
            return IR::U32{ir.Select(valid, loaded, ir.Imm32(0))};
        };
        if (inst->GetOpcode() == IR::Opcode::Ballot) {
            // Initialize one distinct slot per invocation, then atomically OR
            // each half-wave's bits into its first slot. No subgroup layout
            // assumptions and no 64-load gather per invocation.
            ir.WriteSharedU32Scratch(ir.Imm32(0), byte_offset(invocation_index));
            ir.Barrier();
            const auto half_base = ir.BitwiseAnd(invocation_index, ir.Imm32(~31u));
            const IR::U32 bit{ir.Select(IR::U1{inst->Arg(0)}, ir.Imm32(1), ir.Imm32(0))};
            const auto shifted = ir.ShiftLeftLogical(bit, ir.BitwiseAnd(lane, ir.Imm32(31)));
            ir.AtomicOrSharedU32Scratch(byte_offset(half_base), shifted);
            ir.Barrier();
            const auto lo = load_lane(ir.Imm32(0));
            const auto hi = load_lane(ir.Imm32(32));
            const auto mask = ir.PackUint2x32(ir.CompositeConstruct(lo, hi));
            ir.Barrier();
            inst->ReplaceUsesWithAndRemove(mask);
            shared_scratch_segment.SetMinSize(scratch_size);
        } else if (inst->GetOpcode() == IR::Opcode::ReadLane ||
                   inst->GetOpcode() == IR::Opcode::Shuffle ||
                   inst->GetOpcode() == IR::Opcode::ShuffleXor) {
            const IR::U32 index = inst->GetOpcode() == IR::Opcode::ShuffleXor
                ? ir.BitwiseXor(lane, IR::U32{inst->Arg(1)})
                : IR::U32{inst->Arg(1)};
            const IR::U32 target_lane = ir.BitwiseAnd(index, ir.Imm32(63));
            ir.WriteSharedU32Scratch(IR::U32{inst->Arg(0)}, byte_offset(invocation_index));
            ir.Barrier();
            const auto value = load_lane(target_lane);
            ir.Barrier();
            inst->ReplaceUsesWithAndRemove(value);
            shared_scratch_segment.SetMinSize(scratch_size);
        } else if (inst->GetOpcode() == IR::Opcode::InverseBallot) {
            const auto shifted = ir.ShiftRightLogical(IR::U64{inst->Arg(0)}, lane);
            const IR::U32 low{ir.CompositeExtract(ir.UnpackUint2x32(shifted), 0)};
            inst->ReplaceUsesWithAndRemove(
                ir.INotEqual(ir.BitwiseAnd(low, ir.Imm32(1)), ir.Imm32(0)));
        } else if (inst->GetOpcode() == IR::Opcode::BallotFindLsb) {
            inst->ReplaceUsesWithAndRemove(ir.FindILsb(IR::U64{inst->Arg(0)}));
        } else if (inst->GetOpcode() == IR::Opcode::WriteLane) {
            const auto target = ir.BitwiseAnd(IR::U32{inst->Arg(2)}, ir.Imm32(63));
            inst->ReplaceUsesWithAndRemove(ir.Select(ir.IEqual(lane, target),
                                                   inst->Arg(1), inst->Arg(0)));
        } else if (inst->GetOpcode() == IR::Opcode::LaneId) {
            inst->ReplaceUsesWithAndRemove(lane);
        } else if (inst->GetOpcode() == IR::Opcode::MaskedBitCount32) {
            const IR::U32 subgroup_invocation_id = ir.BitwiseAnd(invocation_index, ir.Imm32(63));
            const IR::U64 mask = ir.ISub(
                ir.ShiftLeftLogical(ir.Imm64(u64{1}), subgroup_invocation_id), ir.Imm64(u64{1}));
            const IR::U32 thread_mask{
                ir.CompositeExtract(ir.UnpackUint2x32(mask), inst->Arg(2).U1() ? 1u : 0u)};
            const IR::U32 masked_value{
                ir.BitCount(ir.BitwiseAnd(IR::U32{inst->Arg(0)}, thread_mask))};
            inst->ReplaceUsesWithAndRemove(ir.IAdd(masked_value, IR::U32{inst->Arg(1)}));
        } else if (inst->GetOpcode() == IR::Opcode::WaveId) {
            const IR::U32 scaled_wave_id = ir.ShiftRightLogical(invocation_index, ir.Imm32(6));
            inst->ReplaceUsesWithAndRemove(scaled_wave_id);
        }
    }
}

} // namespace Shader::Optimization
