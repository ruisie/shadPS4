// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/logging/classes.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"

namespace Shader::Optimization {

// Workgroup barriers must be reached by every invocation. Restrict shared-memory
// lowering to unconditional blocks before any possible early return.
static std::vector<IR::Block*> FindUniformBlocks(const IR::Program& program) {
    using Type = IR::AbstractSyntaxNode::Type;
    std::vector<IR::Block*> blocks;
    u32 depth = 0;
    for (const auto& node : program.syntax_list) {
        switch (node.type) {
        case Type::If:
        case Type::Loop:
            ++depth;
            break;
        case Type::EndIf:
        case Type::Repeat:
            if (depth == 0) {
                return {};
            }
            --depth;
            break;
        case Type::Return:
        case Type::Unreachable:
            return blocks;
        case Type::Block:
            if (depth == 0) {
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
    if (program.info.hw_stage != HwStage::Compute || profile.subgroup_size != 32) {
        return;
    }

    const auto [size_x, size_y, size_z] = runtime_info.hw.cs.workgroup_size;
    const u32 num_threads = size_x * size_y * size_z;
    if (num_threads <= 32 || num_threads % 32 != 0) {
        return;
    }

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
            if (inst.GetOpcode() == IR::Opcode::ReadLane) {
                push_worklist(inst);
            } else if (inst.GetOpcode() == IR::Opcode::Ballot) {
                const auto is_unpack = [](const IR::Use& use) {
                    return use.user->GetOpcode() == IR::Opcode::UnpackUint2x32;
                };
                if (std::ranges::any_of(inst.Uses(), is_unpack)) {
                    push_worklist(inst);
                }
            } else if (inst.GetOpcode() == IR::Opcode::WaveId) {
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
        const IR::U32 subgroup_id = ir.SubgroupId();
        const IR::U32 lane = ir.LaneId();
        const IR::U32 invocation_index =
            ir.IAdd(ir.ShiftLeftLogical(subgroup_id, ir.Imm32(5)), lane);
        const IR::U32 wave_base = ir.BitwiseAnd(invocation_index, ir.Imm32(~63u));
        const auto byte_offset = [&](const IR::U32& index) {
            return ir.ShiftLeftLogical(index, ir.Imm32(2));
        };
        if (inst->GetOpcode() == IR::Opcode::Ballot) {
            const IR::U32 mask_low{
                ir.CompositeExtract(ir.UnpackUint2x32(ir.Ballot(IR::U1{inst->Arg(0)})), 0)};
            // Every invocation owns a distinct slot, avoiding non-atomic
            // concurrent stores to the same workgroup memory location.
            ir.WriteSharedU32Scratch(mask_low, byte_offset(invocation_index));
            ir.Barrier();
            const IR::U32 lo = ir.LoadSharedU32Scratch(byte_offset(wave_base));
            const IR::U32 hi_index = ir.IAdd(wave_base, ir.Imm32(32));
            const IR::U1 has_hi = ir.ILessThan(hi_index, ir.Imm32(num_threads), false);
            const IR::U32 safe_hi{ir.Select(has_hi, hi_index, wave_base)};
            const IR::U32 hi = ir.LoadSharedU32Scratch(byte_offset(safe_hi));
            const IR::U32 hi_mask{ir.Select(has_hi, hi, ir.Imm32(0))};
            const IR::U64 mask = ir.PackUint2x32(ir.CompositeConstruct(lo, hi_mask));
            ir.Barrier();
            inst->ReplaceUsesWithAndRemove(mask);
            shared_scratch_segment.SetMinSize(scratch_size);
        } else if (inst->GetOpcode() == IR::Opcode::ReadLane) {
            const IR::U32 target_lane = ir.BitwiseAnd(IR::U32{inst->Arg(1)}, ir.Imm32(63));
            ir.WriteSharedU32Scratch(IR::U32{inst->Arg(0)}, byte_offset(invocation_index));
            ir.Barrier();
            const IR::U32 target = ir.IAdd(wave_base, target_lane);
            const IR::U1 valid = ir.ILessThan(target, ir.Imm32(num_threads), false);
            const IR::U32 safe_target{ir.Select(valid, target, wave_base)};
            const IR::U32 loaded = ir.LoadSharedU32Scratch(byte_offset(safe_target));
            const IR::U32 value{ir.Select(valid, loaded, ir.Imm32(0))};
            ir.Barrier();
            inst->ReplaceUsesWithAndRemove(value);
            shared_scratch_segment.SetMinSize(scratch_size);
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
            u32 subgroup_size = profile.subgroup_size;
            ASSERT(subgroup_size < 64);
            ASSERT(std::popcount(subgroup_size) == 1);
            const u32 scale = 64 / subgroup_size;
            const u32 shift = std::countr_zero(scale);
            const IR::U32 scaled_wave_id = ir.ShiftRightLogical(subgroup_id, ir.Imm32(shift));
            inst->ReplaceUsesWithAndRemove(scaled_wave_id);
        }
    }
}

} // namespace Shader::Optimization
