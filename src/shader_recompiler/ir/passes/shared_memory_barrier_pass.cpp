// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/passes/resource_pass.h"
#include "shader_recompiler/ir/passes/workgroup_convergence_analysis.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/logical_wave_layout.h"
#include "shader_recompiler/profile.h"

namespace Shader::Optimization {

static bool IsSpilledShared(const IR::Inst& inst, const Info& info) {
    if (!IsBufferInstruction(inst) || !inst.Arg(0).IsImmediate() ||
        inst.Arg(0).Type() != IR::Type::U32) {
        return false;
    }
    const u32 binding = inst.Arg(0).U32();
    return binding < info.buffers.size() &&
           info.buffers[binding].buffer_type == BufferType::SharedMemory;
}

static LdsAccess ClassifyAccess(const IR::Inst& inst, const Info& info) {
    if (IsSpilledShared(inst, info)) {
        if (IsBufferAtomic(inst)) {
            return LdsAccess::ReadWrite;
        }
        return IsBufferStore(inst) ? LdsAccess::Write : LdsAccess::Read;
    }
    const auto opcode = inst.GetOpcode();
    if (opcode >= IR::Opcode::SharedAtomicIAdd32 && opcode <= IR::Opcode::SharedAtomicCmpSwap64) {
        return inst.Flags<bool>() ? LdsAccess::None : LdsAccess::ReadWrite;
    }
    if (IsDataRingInstruction(inst)) {
        return LdsAccess::None;
    }
    switch (opcode) {
    case IR::Opcode::LoadSharedU16:
    case IR::Opcode::LoadSharedU32:
    case IR::Opcode::LoadSharedU64:
        return LdsAccess::Read;
    case IR::Opcode::WriteSharedU16:
    case IR::Opcode::WriteSharedU32:
    case IR::Opcode::WriteSharedU64:
        return LdsAccess::Write;
    default:
        return LdsAccess::None;
    }
}

static bool EmitBarrierInBlock(IR::Block* block, const Info& info, bool subgroup) {
    const auto emit = [subgroup](IR::IREmitter& ir) {
        if (subgroup) {
            ir.SubgroupBarrier();
        } else {
            ir.Barrier();
        }
    };
    LdsHazards hazards;
    bool accessed = false;
    for (IR::Inst& inst : block->Instructions()) {
        if (inst.GetOpcode() == IR::Opcode::Barrier) {
            // A guest workgroup barrier already establishes the dependency.
            hazards.Reset();
            continue;
        }
        const auto access = ClassifyAccess(inst, info);
        if (access == LdsAccess::None) {
            continue;
        }
        accessed = true;
        if (hazards.Observe(access)) {
            IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
            emit(ir);
        }
    }
    if (hazards.Pending()) {
        IR::IREmitter ir{*block};
        emit(ir);
    }
    return accessed;
}

void SharedMemoryBarrierPass(IR::Program& program, const RuntimeInfo& runtime_info,
                             const Profile& profile) {
    if (program.info.hw_stage != HwStage::Compute || runtime_info.hw.cs.shared_memory_size == 0) {
        return;
    }
    const auto [x, y, z] = runtime_info.hw.cs.workgroup_size;
    const auto layout = LogicalWaveLayout::Make(x, y, z);
    if (!layout) {
        return;
    }
    // A physical Wave32 cannot establish logical Wave64 dependencies using
    // only subgroup memory barriers. Prefer workgroup control barriers only
    // where all participants are proven converged. Unknown expressions are
    // never treated as uniform merely because they don't read LocalId.
    const bool requires_control = profile.subgroup_size != LogicalWaveLayout::Width ||
                                  (profile.needs_lds_barriers &&
                                   layout->invocations <= LogicalWaveLayout::Width);
    const auto converged = requires_control ? FindConvergedBlocks(program, false) : BlockSet{};
    bool pending_divergent_lds = false;
    bool unresolved_logical_wave = false;
    for (const auto& node : program.syntax_list) {
        if (node.type != IR::AbstractSyntaxNode::Type::Block) {
            continue;
        }
        auto* block = node.data.block;
        const bool control = requires_control && converged.contains(block);
        if (control && pending_divergent_lds) {
            auto insert_point = std::ranges::find_if_not(block->Instructions(), IR::IsPhi);
            IR::IREmitter ir{*block, insert_point};
            ir.Barrier();
            pending_divergent_lds = false;
        }
        const bool accessed = EmitBarrierInBlock(block, program.info, !control);
        if (accessed && requires_control && !control) {
            // Preserve the legacy memory dependency without manufacturing a
            // workgroup rendezvous on a divergent path. A full logical-wave
            // virtual path is still required for such accesses.
            pending_divergent_lds = true;
            unresolved_logical_wave = true;
        }
    }
    if (unresolved_logical_wave) {
        LOG_WARNING(Render_Recompiler,
                    "LDS dependencies require a virtual Wave64 path in unproved control flow");
    }
}

} // namespace Shader::Optimization
