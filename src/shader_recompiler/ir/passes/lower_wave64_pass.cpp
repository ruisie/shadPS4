// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <optional>
#include <vector>
#include <unordered_map>
#include <unordered_set>

#include "common/logging/log.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/dominance.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
#include "shader_recompiler/profile.h"

namespace Shader::Optimization {

// Pure integer/boolean operations may be duplicated outside a divergent
// branch. Do not speculate guest memory, shader side effects, or collectives.
static bool IsWaveReduction(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::GroupIAdd32:
    case IR::Opcode::GroupSMin32:
    case IR::Opcode::GroupUMin32:
    case IR::Opcode::GroupSMax32:
    case IR::Opcode::GroupUMax32:
    case IR::Opcode::GroupBitwiseAnd32:
    case IR::Opcode::GroupBitwiseOr32:
    case IR::Opcode::GroupBitwiseXor32:
        return true;
    default:
        return false;
    }
}

static u32 WaveReductionIdentity(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::GroupIAdd32: return 0x0u;
    case IR::Opcode::GroupSMin32: return 0x7fffffffu;
    case IR::Opcode::GroupUMin32: return 0xffffffffu;
    case IR::Opcode::GroupSMax32: return 0x80000000u;
    case IR::Opcode::GroupUMax32: return 0x0u;
    case IR::Opcode::GroupBitwiseAnd32: return 0xffffffffu;
    case IR::Opcode::GroupBitwiseOr32: return 0x0u;
    case IR::Opcode::GroupBitwiseXor32: return 0x0u;
    default: UNREACHABLE();
    }
}

static IR::U32 CombineWaveReduction(IR::IREmitter& ir, IR::Opcode op,
                                    const IR::U32& lhs, const IR::U32& rhs) {
    switch (op) {
    case IR::Opcode::GroupIAdd32: return IR::U32{ir.IAdd(lhs, rhs)};
    case IR::Opcode::GroupSMin32: return IR::U32{ir.SMin(lhs, rhs)};
    case IR::Opcode::GroupUMin32: return IR::U32{ir.UMin(lhs, rhs)};
    case IR::Opcode::GroupSMax32: return IR::U32{ir.SMax(lhs, rhs)};
    case IR::Opcode::GroupUMax32: return IR::U32{ir.UMax(lhs, rhs)};
    case IR::Opcode::GroupBitwiseAnd32: return IR::U32{ir.BitwiseAnd(lhs, rhs)};
    case IR::Opcode::GroupBitwiseOr32: return IR::U32{ir.BitwiseOr(lhs, rhs)};
    case IR::Opcode::GroupBitwiseXor32: return IR::U32{ir.BitwiseXor(lhs, rhs)};
    default: UNREACHABLE();
    }
}

static bool IsPureArithmetic(IR::Opcode op) {
    switch (op) {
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
    case IR::Opcode::BitwiseAnd64:
    case IR::Opcode::BitwiseOr64:
    case IR::Opcode::BitwiseXor64:
    case IR::Opcode::BitwiseNot64:
    case IR::Opcode::ShiftLeftLogical64:
    case IR::Opcode::ShiftRightLogical64:
    case IR::Opcode::ShiftRightArithmetic64:
    case IR::Opcode::IAdd64:
    case IR::Opcode::ISub64:
    case IR::Opcode::PackUint2x32:
    case IR::Opcode::UnpackUint2x32:
    case IR::Opcode::CompositeConstructU32x2:
    case IR::Opcode::CompositeExtractU32x2:
    case IR::Opcode::FindILsb32:
    case IR::Opcode::FindILsb64:
    case IR::Opcode::BitCount32:
        return true;
    default:
        return false;
    }
}

static bool IsUniformLeaf(const IR::Inst& inst) {
    if (inst.GetOpcode() == IR::Opcode::GetUserData) {
        return true;
    }
    // A resolved ReadConst loads a fixed slot in the dispatch-wide flat
    // buffer. Unflattened runtime-addressed reads are not proven uniform.
    if (inst.GetOpcode() == IR::Opcode::ReadConst && inst.Flags<u32>() != 0) {
        return true;
    }
    return inst.GetOpcode() == IR::Opcode::GetAttributeU32 &&
           (inst.Arg(0).Attribute() == IR::Attribute::WorkgroupId ||
            inst.Arg(0).Attribute() == IR::Attribute::WorkgroupIndex);
}

// A phi is uniform if its inputs are uniform AND the control flow choosing
// its incoming edge is uniform. Prove all control conditions together when
// admitting loop-carried phi cycles; otherwise use the strict acyclic proof.
static bool IsWorkgroupUniform(const IR::Value& value, u32 depth = 0) {
    if (value.IsImmediate()) {
        return !value.IsEmpty();
    }
    if (depth >= 32) {
        return false;
    }
    const auto* inst = value.TryInst();
    if (!inst) {
        return false;
    }
    if (IsUniformLeaf(*inst)) {
        return true;
    }
    if (!IsPureArithmetic(inst->GetOpcode()) &&
        inst->GetOpcode() != IR::Opcode::ConditionRef) {
        return false;
    }
    for (size_t i = 0; i < inst->NumArgs(); ++i) {
        if (!IsWorkgroupUniform(inst->Arg(i), depth + 1)) {
            return false;
        }
    }
    return true;
}

static bool IsEntireProgramUniform(const IR::Program& program, bool single_guest_wave) {
    using Type = IR::AbstractSyntaxNode::Type;
    std::vector<IR::Value> pending;
    for (const auto& node : program.syntax_list) {
        switch (node.type) {
        case Type::If:
            pending.push_back(node.data.if_node.cond);
            break;
        case Type::Break:
            pending.push_back(node.data.break_node.cond);
            break;
        case Type::Repeat:
            pending.push_back(node.data.repeat.cond);
            break;
        case Type::Unreachable:
            return false;
        default:
            break;
        }
    }
    // This checks the entire dependency graph, including loop-carried cycles.
    // Inductively, each phi selects the same incoming edge at each iteration.
    std::unordered_set<const IR::Inst*> visited;
    while (!pending.empty()) {
        const auto value = pending.back();
        pending.pop_back();
        if (value.IsEmpty()) {
            return false;
        }
        if (value.IsImmediate()) {
            continue;
        }
        const auto* inst = value.TryInst();
        if (!inst) {
            return false;
        }
        if (!visited.insert(inst).second || IsUniformLeaf(*inst)) {
            continue;
        }
        const auto op = inst->GetOpcode();
        // These produce one value per logical wave. Only a single-wave
        // workgroup can treat the result as workgroup-uniform.
        if (single_guest_wave) {
            switch (op) {
            case IR::Opcode::Ballot:
            case IR::Opcode::GroupAny:
            case IR::Opcode::ReadFirstLane:
            case IR::Opcode::WaveId:
                // These collectives are explicitly lowered across the entire
                // logical wave; native subgroup reductions are not admitted
                // by this proof when the host width is smaller than 64.
                continue;
            case IR::Opcode::ReadLane:
                // The data may differ by lane; the selected lane must not.
                pending.push_back(inst->Arg(1));
                continue;
            default:
                break;
            }
        }
        if (!IsPureArithmetic(op) && op != IR::Opcode::ConditionRef &&
            op != IR::Opcode::Phi) {
            return false;
        }
        for (size_t i = 0; i < inst->NumArgs(); ++i) {
            pending.push_back(inst->Arg(i));
        }
    }
    return true;
}

// The clone map is local to a header/body pair. Definitions dominating
// the header are already available there; clone only pure immediate-body arithmetic.
static std::optional<IR::Value> SpeculateValue(
    const IR::Value& value, IR::Block& header, const IR::Block& body,
    std::unordered_map<IR::Inst*, IR::Value>& clones, u32 depth = 0) {
    if (value.IsEmpty()) {
        return std::nullopt;
    }
    if (value.IsImmediate()) {
        return value;
    }
    auto* inst = value.TryInst();
    if (!inst || depth >= 32) {
        return std::nullopt;
    }
    if (inst->GetParent() && IR::Dominates(inst->GetParent(), &header)) {
        return value;
    }
    if (inst->GetParent() != &body || !IsPureArithmetic(inst->GetOpcode())) {
        return std::nullopt;
    }
    if (const auto it = clones.find(inst); it != clones.end()) {
        return it->second;
    }
    std::vector<IR::Value> args;
    for (size_t i = 0; i < inst->NumArgs(); ++i) {
        auto arg = SpeculateValue(inst->Arg(i), header, body, clones, depth + 1);
        if (!arg) {
            return std::nullopt;
        }
        args.push_back(*arg);
    }
    auto* clone = &*header.PrependNewInst(header.end(), *inst);
    for (size_t i = 0; i < args.size(); ++i) {
        clone->SetArg(i, args[i]);
    }
    return clones.emplace(inst, IR::Value{clone}).first->second;
}

// A loop header is also reached on the backedge. It must not be treated as
// uniform just because it appears before the Loop node in the ASL. Prove every
// loop exit and internal branch uniform before enabling workgroup barriers.
static std::vector<IR::Block*> FindUniformBlocks(const IR::Program& program,
                                                 bool single_guest_wave = false) {
    using Type = IR::AbstractSyntaxNode::Type;
    if (IsEntireProgramUniform(program, single_guest_wave)) {
        return {program.blocks.begin(), program.blocks.end()};
    }
    const auto& syntax = program.syntax_list;
    std::vector<bool> uniform_loops(syntax.size(), true);
    std::vector<size_t> active_loops;
    for (size_t i = 0; i < syntax.size(); ++i) {
        const auto& node = syntax[i];
        bool uniform = true;
        switch (node.type) {
        case Type::Loop:
            active_loops.push_back(i);
            break;
        case Type::If:
            uniform = IsWorkgroupUniform(node.data.if_node.cond);
            break;
        case Type::Break:
            uniform = IsWorkgroupUniform(node.data.break_node.cond);
            break;
        case Type::Repeat:
            uniform = IsWorkgroupUniform(node.data.repeat.cond);
            if (active_loops.empty()) {
                return {};
            }
            if (!uniform) {
                uniform_loops[active_loops.back()] = false;
            }
            active_loops.pop_back();
            break;
        case Type::Return:
        case Type::Unreachable:
            uniform = false;
            break;
        default:
            break;
        }
        if (!uniform) {
            for (auto loop : active_loops) {
                uniform_loops[loop] = false;
            }
        }
    }
    if (!active_loops.empty()) {
        return {};
    }

    std::vector<IR::Block*> blocks;
    std::vector<bool> uniform{true};
    for (size_t i = 0; i < syntax.size(); ++i) {
        const auto& node = syntax[i];
        switch (node.type) {
        case Type::If:
            uniform.push_back(uniform.back() && IsWorkgroupUniform(node.data.if_node.cond));
            break;
        case Type::Loop:
            uniform.push_back(uniform.back() && uniform_loops[i]);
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
        case Type::Block: {
            const bool nonuniform_header = i + 1 < syntax.size() &&
                syntax[i + 1].type == Type::Loop && !uniform_loops[i + 1];
            if (uniform.back() && !nonuniform_header) {
                blocks.push_back(node.data.block);
            }
            break;
        }
        default:
            break;
        }
    }
    return blocks;
}

// Hoist exchanges from the first block of a divergent if into its uniform
// header when every operand is already available there. Ballot and GroupAny
// must explicitly mask lanes that do not enter the branch. No guest memory
// reads or side effects are speculated, and the original branch stays intact.
static void HoistDivergentExchanges(IR::Program& program,
                                    const std::vector<IR::Block*>& uniform_blocks) {
    using Type = IR::AbstractSyntaxNode::Type;
    const auto& syntax = program.syntax_list;
    for (size_t i = 1; i + 1 < syntax.size(); ++i) {
        const auto& node = syntax[i];
        if (node.type != Type::If || syntax[i - 1].type != Type::Block ||
            syntax[i + 1].type != Type::Block) {
            continue;
        }
        auto* header = syntax[i - 1].data.block;
        auto* body = node.data.if_node.body;
        if (syntax[i + 1].data.block != body ||
            !std::ranges::contains(uniform_blocks, header) ||
            std::ranges::contains(uniform_blocks, body)) {
            continue;
        }
        std::unordered_map<IR::Inst*, IR::Value> clones;
        const auto condition = SpeculateValue(node.data.if_node.cond, *header, *body, clones);
        if (!condition) {
            continue;
        }
        IR::IREmitter ir{*header};
        for (auto& inst : body->Instructions()) {
            const auto op = inst.GetOpcode();
            if (op == IR::Opcode::Discard || op == IR::Opcode::DiscardCond) {
                break;
            }
            if (op != IR::Opcode::Ballot && op != IR::Opcode::GroupAny &&
                op != IR::Opcode::ReadLane && op != IR::Opcode::ReadFirstLane &&
                op != IR::Opcode::Shuffle && op != IR::Opcode::ShuffleXor &&
                op != IR::Opcode::QuadBroadcast) {
                continue;
            }
            const auto value_arg = SpeculateValue(inst.Arg(0), *header, *body, clones);
            if (!value_arg) {
                continue;
            }
            IR::Value replacement;
            if (op == IR::Opcode::Ballot || op == IR::Opcode::GroupAny) {
                const auto predicate = ir.LogicalAnd(IR::U1{*condition}, IR::U1{*value_arg});
                replacement = op == IR::Opcode::Ballot ? IR::Value{ir.Ballot(predicate)}
                                                     : IR::Value{ir.GroupAny(predicate)};
            } else if (op == IR::Opcode::ReadFirstLane) {
                const auto exec = SpeculateValue(inst.Arg(1), *header, *body, clones);
                if (!exec) {
                    continue;
                }
                replacement = ir.ReadFirstLane(IR::U32{*value_arg},
                    ir.LogicalAnd(IR::U1{*condition}, IR::U1{*exec}));
            } else {
                const auto index_arg = SpeculateValue(inst.Arg(1), *header, *body, clones);
                if (!index_arg) {
                    continue;
                }
                const IR::U32 value{*value_arg};
                const IR::U32 index{*index_arg};
                switch (op) {
                case IR::Opcode::ReadLane:
                    replacement = ir.ReadLane(value, index);
                    break;
                case IR::Opcode::Shuffle:
                    replacement = ir.Shuffle(value, index);
                    break;
                case IR::Opcode::ShuffleXor:
                    replacement = ir.ShuffleXor(value, index);
                    break;
                case IR::Opcode::QuadBroadcast:
                    replacement = ir.QuadBroadcast(value, index);
                    break;
                default:
                    UNREACHABLE();
                }
            }
            inst.ReplaceUsesWithAndRemove(replacement);
        }
    }
}

// Private mirrored LDS stores must execute in converged quad control flow.
// Hoist stores from a divergent first body block only if their data, address
// and EXEC are already available at the header, and no earlier LDS operation
// in the body would observe a changed order.
static void LowerFragmentQuadLds(IR::Program& program) {
    using Type = IR::AbstractSyntaxNode::Type;
    const auto uniform_blocks = FindUniformBlocks(program);
    // Preserve the original instruction order, including loads and side
    // effects that produce a store's address/data. A divergent LDS write
    // cannot in general be moved to a dominating block. Instead keep the
    // quad physically converged in the backend and predicate guest effects.
    bool has_store = false;
    bool divergent_quad_operation = false;
    for (auto* block : program.blocks) {
        const bool uniform = std::ranges::contains(uniform_blocks, block);
        for (const auto& inst : block->Instructions()) {
            const auto op = inst.GetOpcode();
            has_store |= op == IR::Opcode::FragmentLdsStore;
            divergent_quad_operation |= !uniform &&
                (op == IR::Opcode::FragmentLdsStore || op == IR::Opcode::QuadBroadcast);
        }
    }
    if (has_store && divergent_quad_operation) {
        program.masked_fragment_lds = true;
        program.info.uses_group_quad = true;
        return;
    }
    const auto& syntax = program.syntax_list;
    for (size_t i = 1; i + 1 < syntax.size(); ++i) {
        const auto& node = syntax[i];
        if (node.type != Type::If || syntax[i - 1].type != Type::Block ||
            syntax[i + 1].type != Type::Block) {
            continue;
        }
        auto* header = syntax[i - 1].data.block;
        auto* body = node.data.if_node.body;
        if (syntax[i + 1].data.block != body ||
            !std::ranges::contains(uniform_blocks, header) ||
            std::ranges::contains(uniform_blocks, body)) {
            continue;
        }
        std::unordered_map<IR::Inst*, IR::Value> clones;
        const auto condition = SpeculateValue(node.data.if_node.cond, *header, *body, clones);
        if (!condition) {
            continue;
        }
        IR::IREmitter ir{*header};
        for (auto& inst : body->Instructions()) {
            const auto op = inst.GetOpcode();
            if (op == IR::Opcode::FragmentLdsLoad || op == IR::Opcode::Discard ||
                op == IR::Opcode::DiscardCond) {
                break;
            }
            // QuadBroadcast must execute where all participating lanes can
            // provide their values. Adapt the intent of upstream PR #5804,
            // but do not move an instruction solely to its operand's defining
            // block: both convergence and operand availability matter.
            if (op == IR::Opcode::QuadBroadcast) {
                const auto index = inst.Arg(1);
                if (!index.IsImmediate() || index.IsEmpty() || index.U32() >= 4) {
                    continue;
                }
                const auto value = SpeculateValue(inst.Arg(0), *header, *body, clones);
                if (value) {
                    inst.ReplaceUsesWithAndRemove(
                        ir.QuadBroadcast(IR::U32{*value}, IR::U32{index}));
                }
                continue;
            }
            if (op != IR::Opcode::FragmentLdsStore) {
                continue;
            }
            const auto addr = SpeculateValue(inst.Arg(0), *header, *body, clones);
            const auto value = SpeculateValue(inst.Arg(1), *header, *body, clones);
            const auto exec = SpeculateValue(inst.Arg(2), *header, *body, clones);
            if (!addr || !value || !exec) {
                break;
            }
            const auto active = ir.LogicalAnd(IR::U1{*condition}, IR::U1{*exec});
            ir.FragmentLdsStore(IR::U32{*addr}, IR::U32{*value}, active);
            inst.Invalidate();
        }
    }

}

void LowerWave64BallotPass(IR::Program& program, const RuntimeInfo& runtime_info,
                           const Profile& profile) {
    if (program.info.hw_stage == HwStage::Fragment) {
        LowerFragmentQuadLds(program);
        return;
    }
    if (program.info.hw_stage != HwStage::Compute || profile.subgroup_size == 0) {
        return;
    }

    const auto [size_x, size_y, size_z] = runtime_info.hw.cs.workgroup_size;
    const u32 num_threads = size_x * size_y * size_z;
    if (num_threads == 0) {
        return;
    }

    const bool emulate_wave = profile.subgroup_size != 64;
    const u32 ordered_scratch = ((num_threads + 63) / 64) * 2 * sizeof(u32);
    const u32 scratch_size = num_threads * sizeof(u32);
    const u32 guest_size = CalculateSharedMemoryTypes(program, profile) == IR::Type::Void
        ? 0 : runtime_info.hw.cs.shared_memory_size;
    const u64 total_size = u64{Common::AlignUp(guest_size, 4)} + scratch_size;
    const bool can_use_scratch = total_size <= profile.max_shared_memory_size;
    const u32 masked_scratch = std::max(scratch_size, ordered_scratch);
    std::vector<IR::Inst*> worklist;
    const auto uniform_blocks = FindUniformBlocks(program, num_threads <= 64 && (!emulate_wave || can_use_scratch));
    // A barrier-based exchange cannot run inside a divergent host branch.
    // Select the structured, predicated backend before lowering any exchanges,
    // so it can keep every physical invocation participating in synchronization.
    if (emulate_wave && can_use_scratch) {
        bool divergent_exchange = false;
        bool unsupported_barrier = false;
        bool ordered_count = false;
        for (auto* block : program.blocks) {
            const bool uniform = std::ranges::contains(uniform_blocks, block);
            for (const auto& inst : block->Instructions()) {
                switch (inst.GetOpcode()) {
                case IR::Opcode::ReadLane:
                case IR::Opcode::ReadFirstLane:
                case IR::Opcode::Shuffle:
                case IR::Opcode::ShuffleXor:
                case IR::Opcode::QuadBroadcast:
                case IR::Opcode::Ballot:
                case IR::Opcode::GroupAny:
                case IR::Opcode::GroupIAdd32:
                case IR::Opcode::GroupSMin32:
                case IR::Opcode::GroupUMin32:
                case IR::Opcode::GroupSMax32:
                case IR::Opcode::GroupUMax32:
                case IR::Opcode::GroupBitwiseAnd32:
                case IR::Opcode::GroupBitwiseOr32:
                case IR::Opcode::GroupBitwiseXor32:
                case IR::Opcode::SubgroupBarrier:
                    divergent_exchange |= !uniform;
                    break;
                case IR::Opcode::SerialOrderedCount:
                    ordered_count = true;
                    divergent_exchange |= !uniform;
                    break;
                case IR::Opcode::Barrier:
                    // Guest workgroup barriers in nonuniform flow need a
                    // separate dynamic barrier rendezvous, not unconditional
                    // execution of distinct static barrier sites.
                    unsupported_barrier |= !uniform && !inst.Flags<bool>();
                    divergent_exchange |= !uniform && inst.Flags<bool>();
                    break;
                default:
                    break;
                }
            }
        }
        // A guest barrier may be reached by different waves at different
        // static sites. A resumable schedule is valid when control decisions
        // are uniform inside each logical wave (not necessarily across the
        // workgroup). Otherwise the original structured lowering cannot
        // safely emulate the rendezvous.
        const bool schedule_barriers = unsupported_barrier &&
                                      IsEntireProgramUniform(program, true);
        if ((divergent_exchange || schedule_barriers) &&
            (!unsupported_barrier || schedule_barriers) &&
            u64{Common::AlignUp(guest_size, 4)} +
                (ordered_count ? masked_scratch : scratch_size) <= profile.max_shared_memory_size) {
            program.masked_wave64 = true;
            program.scheduled_wave64 = schedule_barriers;
            auto& scratch = program.info.shared_scratch_segment;
            scratch.SetMinSize(ordered_count ? masked_scratch : scratch_size);
            scratch.SetMinAlignment(4);
            scratch.UseType(IR::Type::U32);
            program.info.loads.Set(IR::Attribute::LocalInvocationIndex);
        } else {
            HoistDivergentExchanges(program, uniform_blocks);
        }
    }
    for (IR::Block* block : program.blocks) {
        const bool is_uniform = std::ranges::contains(uniform_blocks, block);
        const auto push_worklist = [&](IR::Inst& inst) {
            if (is_uniform && can_use_scratch) {
                worklist.push_back(&inst);
            } else {
                LOG_WARNING(Render_Recompiler, "{} cannot preserve logical wave64 without converged LDS exchange",
                            inst.GetOpcode());
                program.info.translation_failed = true;
            }
        };
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::SerialOrderedCount) {
                if (!program.masked_wave64 && (emulate_wave || num_threads > 64)) {
                    const u32 needed = emulate_wave ? std::max(scratch_size, ordered_scratch)
                                                     : ordered_scratch;
                    if (!is_uniform || u64{Common::AlignUp(guest_size, 4)} + needed >
                                           profile.max_shared_memory_size) {
                        LOG_ERROR(Render_Recompiler, "Ordered count requires converged LDS exchange");
                        program.info.translation_failed = true;
                        continue;
                    }
                    program.info.shared_scratch_segment.SetMinSize(ordered_scratch);
                    program.info.shared_scratch_segment.SetMinAlignment(4);
                    program.info.shared_scratch_segment.UseType(IR::Type::U32);
                    program.info.loads.Set(IR::Attribute::LocalInvocationIndex);
                }
            } else if (!emulate_wave) {
                continue;
            } else if (inst.GetOpcode() == IR::Opcode::Barrier &&
                       !is_uniform && !program.masked_wave64) {
                LOG_ERROR(Render_Recompiler, "Unresolved divergent workgroup barrier");
                program.info.translation_failed = true;
            } else if (inst.GetOpcode() == IR::Opcode::SubgroupBarrier) {
                if (!program.masked_wave64 && is_uniform) {
                    inst.ReplaceOpcode(IR::Opcode::Barrier);
                } else if (!program.masked_wave64) {
                    LOG_ERROR(Render_Recompiler, "Unresolved divergent logical-wave barrier");
                    program.info.translation_failed = true;
                }
            } else if (inst.GetOpcode() == IR::Opcode::ReadLane ||
                inst.GetOpcode() == IR::Opcode::ReadFirstLane ||
                inst.GetOpcode() == IR::Opcode::Shuffle ||
                inst.GetOpcode() == IR::Opcode::ShuffleXor ||
                inst.GetOpcode() == IR::Opcode::QuadBroadcast ||
                inst.GetOpcode() == IR::Opcode::Ballot ||
                inst.GetOpcode() == IR::Opcode::GroupAny ||
                IsWaveReduction(inst.GetOpcode())) {
                if (!program.masked_wave64) {
                    push_worklist(inst);
                }
            } else if (inst.GetOpcode() == IR::Opcode::WaveId ||
                       inst.GetOpcode() == IR::Opcode::LaneId ||
                       inst.GetOpcode() == IR::Opcode::WriteLane ||
                       inst.GetOpcode() == IR::Opcode::InverseBallot ||
                       inst.GetOpcode() == IR::Opcode::BallotFindLsb) {
                worklist.push_back(&inst);
            } else if (inst.GetOpcode() == IR::Opcode::MaskedBitCount32) {
                // MBCNT is local arithmetic over the guest lane index. It
                // requires neither a uniform block nor exchange scratch.
                worklist.push_back(&inst);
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
        const auto lower_ballot = [&](const IR::U1& predicate) {
            // Initialize one distinct slot per invocation, then atomically OR
            // each half-wave's bits into its first slot. No subgroup layout
            // assumptions and no 64-load gather per invocation.
            ir.WriteSharedU32Scratch(ir.Imm32(0), byte_offset(invocation_index));
            ir.Barrier();
            const auto half_base = ir.BitwiseAnd(invocation_index, ir.Imm32(~31u));
            const IR::U32 bit{ir.Select(predicate, ir.Imm32(1), ir.Imm32(0))};
            const auto shifted = ir.ShiftLeftLogical(bit, ir.BitwiseAnd(lane, ir.Imm32(31)));
            ir.AtomicOrSharedU32Scratch(byte_offset(half_base), shifted);
            ir.Barrier();
            const auto lo = load_lane(ir.Imm32(0));
            const auto hi = load_lane(ir.Imm32(32));
            const auto mask = ir.PackUint2x32(ir.CompositeConstruct(lo, hi));
            ir.Barrier();
            shared_scratch_segment.SetMinSize(scratch_size);
            return mask;
        };
        if (IsWaveReduction(inst->GetOpcode())) {
            const auto op = inst->GetOpcode();
            const auto identity = ir.Imm32(WaveReductionIdentity(op));
            IR::U32 value{inst->Arg(0)};
            // Upward tree, then broadcast lane zero. An XOR butterfly is
            // incorrect for partial final waves, since missing physical
            // partners cannot carry partial sums back to the other lanes.
            for (u32 step = 1; step < 64; step <<= 1) {
                ir.WriteSharedU32Scratch(value, byte_offset(invocation_index));
                ir.Barrier();
                const auto target_lane = ir.IAdd(lane, ir.Imm32(step));
                const auto target = ir.IAdd(wave_base, target_lane);
                const auto valid = ir.LogicalAnd(ir.ILessThan(target_lane, ir.Imm32(64), false),
                                                  ir.ILessThan(target, ir.Imm32(num_threads), false));
                const IR::U32 safe{ir.Select(valid, target, invocation_index)};
                const auto loaded = ir.LoadSharedU32Scratch(byte_offset(safe));
                const IR::U32 partner{ir.Select(valid, loaded, identity)};
                ir.Barrier();
                value = CombineWaveReduction(ir, op, value, partner);
            }
            ir.WriteSharedU32Scratch(value, byte_offset(invocation_index));
            ir.Barrier();
            const auto result = load_lane(ir.Imm32(0));
            ir.Barrier();
            inst->ReplaceUsesWithAndRemove(result);
            shared_scratch_segment.SetMinSize(scratch_size);
        } else if (inst->GetOpcode() == IR::Opcode::Ballot ||
            inst->GetOpcode() == IR::Opcode::GroupAny) {
            const auto mask = lower_ballot(IR::U1{inst->Arg(0)});
            if (inst->GetOpcode() == IR::Opcode::GroupAny) {
                inst->ReplaceUsesWithAndRemove(ir.INotEqual(mask, ir.Imm64(u64{0})));
            } else {
                inst->ReplaceUsesWithAndRemove(mask);
            }
            shared_scratch_segment.SetMinSize(scratch_size);
        } else if (inst->GetOpcode() == IR::Opcode::ReadLane ||
                   inst->GetOpcode() == IR::Opcode::ReadFirstLane ||
                   inst->GetOpcode() == IR::Opcode::Shuffle ||
                   inst->GetOpcode() == IR::Opcode::ShuffleXor ||
                   inst->GetOpcode() == IR::Opcode::QuadBroadcast) {
            IR::U32 index;
            if (inst->GetOpcode() == IR::Opcode::ReadFirstLane) {
                const auto mask = lower_ballot(IR::U1{inst->Arg(1)});
                index = IR::U32{ir.Select(ir.IEqual(mask, ir.Imm64(u64{0})), ir.Imm32(0),
                                          ir.FindILsb(mask))};
            } else {
                index = IR::U32{inst->Arg(1)};
            }
            if (inst->GetOpcode() == IR::Opcode::ShuffleXor) {
                index = ir.BitwiseXor(lane, index);
            } else if (inst->GetOpcode() == IR::Opcode::QuadBroadcast) {
                // Select the guest's four-lane quad, not the host's subgroup
                // lane layout, which need not follow local invocation indices.
                index = ir.BitwiseOr(ir.BitwiseAnd(lane, ir.Imm32(~3u)),
                                    ir.BitwiseAnd(index, ir.Imm32(3)));
            }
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
