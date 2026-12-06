// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// GCN code reduces a value across the wave by enabling every lane (exec = ~exec | exec), feeding
// the reduction identity to the previously inactive lanes, combining lanes with xor swizzles and
// reading the partial results back with v_readlane. In SPIR-V, invocations that already left the
// enclosing control flow cannot be re-enabled, so those cross-lane reads return undefined values.
// This pass recognizes such reductions and replaces them with a subgroup reduction over the
// invocations that are active, which is equivalent because the inactive lanes only contribute the
// identity.

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <optional>
#include <unordered_map>
#include <vector>
#include <boost/container/small_vector.hpp>

#include "common/logging/log.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"

namespace Shader::Optimization {

namespace {

constexpr u32 WaveSize = 64;

struct Reduction {
    IR::Opcode group_op;
    u32 identity;
    bool idempotent;
};

std::optional<Reduction> GetReduction(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::IAdd32:
        return Reduction{IR::Opcode::GroupIAdd32, 0u, false};
    case IR::Opcode::SMin32:
        return Reduction{IR::Opcode::GroupSMin32, 0x7fffffffu, true};
    case IR::Opcode::UMin32:
        return Reduction{IR::Opcode::GroupUMin32, 0xffffffffu, true};
    case IR::Opcode::SMax32:
        return Reduction{IR::Opcode::GroupSMax32, 0x80000000u, true};
    case IR::Opcode::UMax32:
        return Reduction{IR::Opcode::GroupUMax32, 0u, true};
    case IR::Opcode::BitwiseAnd32:
        return Reduction{IR::Opcode::GroupBitwiseAnd32, 0xffffffffu, true};
    case IR::Opcode::BitwiseOr32:
        return Reduction{IR::Opcode::GroupBitwiseOr32, 0u, true};
    case IR::Opcode::BitwiseXor32:
        return Reduction{IR::Opcode::GroupBitwiseXor32, 0u, false};
    default:
        return std::nullopt;
    }
}

IR::Inst* Producer(const IR::Value& value, IR::Opcode opcode) {
    if (value.IsImmediate()) {
        return nullptr;
    }
    IR::Inst* const inst = value.Inst();
    return inst->GetOpcode() == opcode ? inst : nullptr;
}

bool IsImmediateBits(const IR::Value& value, u32 bits) {
    if (!value.IsImmediate()) {
        return false;
    }
    switch (value.Type()) {
    case IR::Type::U32:
        return value.U32() == bits;
    case IR::Type::F32:
        return std::bit_cast<u32>(value.F32()) == bits;
    default:
        return false;
    }
}

bool IsAllLanesImmediate(const IR::Value& exec) {
    if (exec.IsImmediate()) {
        return exec.Type() == IR::Type::U1 && exec.U1();
    }
    const IR::Inst* const inverse = Producer(exec, IR::Opcode::InverseBallot);
    return inverse && inverse->Arg(0).IsImmediate() &&
           inverse->Arg(0).U64() == std::numeric_limits<u64>::max();
}

// Returns the exec mask that was active before an exec write which enables every lane.
std::optional<IR::Value> MatchWholeWaveExec(const IR::Value& exec,
                                            const std::optional<IR::Value>& prev_exec) {
    if (IsAllLanesImmediate(exec)) {
        return prev_exec;
    }
    const IR::Inst* const inverse = Producer(exec, IR::Opcode::InverseBallot);
    if (!inverse) {
        return std::nullopt;
    }
    const IR::Inst* const mask = Producer(inverse->Arg(0), IR::Opcode::BitwiseOr64);
    if (!mask) {
        return std::nullopt;
    }
    for (u32 i = 0; i < 2; ++i) {
        const IR::Inst* const inverted = Producer(mask->Arg(i), IR::Opcode::BitwiseNot64);
        const IR::Inst* const ballot = Producer(mask->Arg(1 - i), IR::Opcode::Ballot);
        if (!inverted || !ballot) {
            continue;
        }
        const IR::Inst* const inverted_ballot = Producer(inverted->Arg(0), IR::Opcode::Ballot);
        if (inverted_ballot && inverted_ballot->Arg(0) == ballot->Arg(0)) {
            return ballot->Arg(0);
        }
    }
    return std::nullopt;
}

struct WholeWaveRegions {
    std::unordered_map<const IR::Inst*, u32> region_of;
    std::vector<IR::Value> saved_exec;
};

WholeWaveRegions FindWholeWaveRegions(IR::Program& program) {
    WholeWaveRegions regions;
    for (IR::Block* const block : program.blocks) {
        std::optional<IR::Value> exec;
        std::optional<u32> region;
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::SetExec) {
                const IR::Value new_exec = inst.Arg(0);
                region.reset();
                if (const auto saved = MatchWholeWaveExec(new_exec, exec)) {
                    region = static_cast<u32>(regions.saved_exec.size());
                    regions.saved_exec.push_back(*saved);
                }
                exec = new_exec;
                continue;
            }
            if (region) {
                regions.region_of.emplace(&inst, *region);
            }
        }
    }
    return regions;
}

class SubgroupMask {
public:
    bool Add(u32 mask) {
        if (mask >= WaveSize) {
            return false;
        }
        const bool independent = (offsets & (u64{1} << mask)) == 0;
        u64 extended = offsets;
        for (u32 offset = 0; offset < WaveSize; ++offset) {
            if (offsets & (u64{1} << offset)) {
                extended |= u64{1} << (offset ^ mask);
            }
        }
        offsets = extended;
        return independent;
    }

    bool Contains(u32 offset) const {
        return (offsets & (u64{1} << offset)) != 0;
    }

private:
    u64 offsets{1};
};

bool CollectReadLanes(IR::Inst* inst, IR::Opcode op, IR::Value& source,
                      boost::container::small_vector<IR::Inst*, 4>& read_lanes) {
    if (read_lanes.size() >= WaveSize) {
        return false;
    }
    for (u32 i = 0; i < 2; ++i) {
        const IR::Value arg = inst->Arg(i);
        if (arg.IsImmediate()) {
            return false;
        }
        IR::Inst* const arg_inst = arg.Inst();
        if (arg_inst->GetOpcode() == op) {
            if (!CollectReadLanes(arg_inst, op, source, read_lanes)) {
                return false;
            }
            continue;
        }
        if (arg_inst->GetOpcode() != IR::Opcode::ReadLane || !arg_inst->Arg(1).IsImmediate() ||
            arg_inst->Arg(1).U32() >= WaveSize) {
            return false;
        }
        if (source.IsEmpty()) {
            source = arg_inst->Arg(0);
        } else if (source != arg_inst->Arg(0)) {
            return false;
        }
        read_lanes.push_back(arg_inst);
    }
    return true;
}

bool TryLowerReduction(IR::Inst& root, const Reduction& reduction,
                       const WholeWaveRegions& regions) {
    const IR::Opcode op = root.GetOpcode();

    IR::Value source{};
    boost::container::small_vector<IR::Inst*, 4> read_lanes;
    if (!CollectReadLanes(&root, op, source, read_lanes)) {
        return false;
    }

    const auto region_it = regions.region_of.find(read_lanes.front());
    if (region_it == regions.region_of.end()) {
        return false;
    }
    const u32 region = region_it->second;
    if (read_lanes.front()->GetParent() != root.GetParent()) {
        return false;
    }
    const auto in_region = [&](const IR::Inst* inst) {
        const auto it = regions.region_of.find(inst);
        return it != regions.region_of.end() && it->second == region;
    };
    if (!in_region(&root) || !std::ranges::all_of(read_lanes, in_region)) {
        return false;
    }

    SubgroupMask butterfly;
    IR::Value value = source;
    while (IR::Inst* const step = Producer(value, op)) {
        IR::Value next{};
        for (u32 i = 0; i < 2; ++i) {
            IR::Inst* const shuffle = Producer(step->Arg(i), IR::Opcode::ShuffleXor);
            if (shuffle && shuffle->Arg(0) == step->Arg(1 - i) && shuffle->Arg(1).IsImmediate() &&
                in_region(shuffle)) {
                if (!in_region(step) || shuffle->Arg(1).U32() >= WaveSize ||
                    (!butterfly.Add(shuffle->Arg(1).U32()) && !reduction.idempotent)) {
                    return false;
                }
                next = step->Arg(1 - i);
                break;
            }
        }
        if (next.IsEmpty()) {
            break;
        }
        value = next;
    }
    if (value.IsImmediate()) {
        return false;
    }

    IR::Inst* const input = value.Inst();
    IR::Value select_value = value;
    if (input->GetOpcode() == IR::Opcode::BitCastU32F32) {
        select_value = input->Arg(0);
    }
    IR::Inst* const select = select_value.IsImmediate() ? nullptr : select_value.Inst();
    if (!select || input->GetParent() != root.GetParent() || !in_region(input) ||
        (select->GetOpcode() != IR::Opcode::SelectU32 &&
         select->GetOpcode() != IR::Opcode::SelectF32) ||
        !IsImmediateBits(select->Arg(2), reduction.identity) || !in_region(select) ||
        select->Arg(0) != regions.saved_exec[region]) {
        return false;
    }

    std::array<u32, WaveSize> coverage{};
    for (const IR::Inst* const read_lane : read_lanes) {
        const u32 lane = read_lane->Arg(1).U32();
        for (u32 offset = 0; offset < WaveSize; ++offset) {
            if (butterfly.Contains(offset)) {
                ++coverage[lane ^ offset];
            }
        }
    }
    const bool covers_wave = std::ranges::all_of(
        coverage, [&](u32 count) { return reduction.idempotent ? count >= 1 : count == 1; });
    if (!covers_wave) {
        return false;
    }

    IR::Block* const block = input->GetParent();
    const auto insertion_point = ++IR::Block::InstructionList::s_iterator_to(*input);
    const auto result = block->PrependNewInst(insertion_point, reduction.group_op, {value});
    LOG_INFO(Render_Recompiler, "Lowering whole wave {} reduction to {}", op, reduction.group_op);
    root.ReplaceUsesWithAndRemove(IR::Value{&*result});
    return true;
}

// The two half-wave minima of a fragment worklist are combined by
// min(readlane(31), readlane(63)). On wave32 the second read is undefined.
// Recognize the entire five-step xor butterfly, not arbitrary lane reads.
// Partitioning the worklist per native subgroup is a compatibility path,
// not general cross-subgroup wave64 communication.
bool TryLowerGraphicsWorklistReduction(IR::Inst& root) {
    const auto op = root.GetOpcode();
    if (op != IR::Opcode::UMin32 && op != IR::Opcode::BitwiseOr32) {
        return false;
    }
    auto* left = Producer(root.Arg(0), IR::Opcode::ReadLane);
    auto* right = Producer(root.Arg(1), IR::Opcode::ReadLane);
    if (!left || !right || left->Arg(0) != right->Arg(0) ||
        !left->Arg(1).IsImmediate() || !right->Arg(1).IsImmediate() ||
        left->GetParent() != root.GetParent() || right->GetParent() != root.GetParent()) {
        return false;
    }
    const u32 a = left->Arg(1).U32();
    const u32 b = right->Arg(1).U32();
    if (!((a == 31 && b == 63) || (a == 63 && b == 31) ||
          (a == 0 && b == 32) || (a == 32 && b == 0))) {
        return false;
    }
    IR::Value source = left->Arg(0);
    u32 masks = 0;
    for (u32 step = 0; step < 5; ++step) {
        const auto* min = Producer(source, op);
        if (!min || min->GetParent() != root.GetParent()) {
            return false;
        }
        const IR::Inst* shuffle = nullptr;
        IR::Value previous{};
        for (u32 arg = 0; arg < 2; ++arg) {
            const auto* candidate = Producer(min->Arg(arg), IR::Opcode::ShuffleXor);
            if (candidate && candidate->Arg(0) == min->Arg(1 - arg)) {
                shuffle = candidate;
                previous = min->Arg(1 - arg);
                break;
            }
        }
        if (!shuffle || shuffle->GetParent() != root.GetParent() ||
            !shuffle->Arg(1).IsImmediate()) {
            return false;
        }
        const u32 mask = shuffle->Arg(1).U32();
        if (mask == 0 || mask >= 32 || !std::has_single_bit(mask) || (masks & mask)) {
            return false;
        }
        masks |= mask;
        source = previous;
    }
    if (masks != 31) {
        return false;
    }
    // The original reads precede restoration of the guest EXEC mask.
    // Insert the replacement at the first read rather than at the scalar
    // combine after EXEC restoration. Limit substitution to this recognized
    // worklist, including the winning-half comparison of a minimum.
    auto* block = root.GetParent();
    const auto allowed_user = [&](IR::Inst* read, bool low_half) {
        return std::ranges::all_of(read->Uses(), [&](const auto& use) {
            const auto* user = use.user;
            if (user == &root || user->GetOpcode() == IR::Opcode::SetScalarRegister) {
                return user->GetParent() == block;
            }
            return low_half && op == IR::Opcode::UMin32 &&
                   user->GetParent() == block && user->GetOpcode() == IR::Opcode::IEqual32 &&
                   ((user->Arg(0) == IR::Value{&root} && user->Arg(1) == IR::Value{read}) ||
                    (user->Arg(1) == IR::Value{&root} && user->Arg(0) == IR::Value{read}));
        });
    };
    if (!allowed_user(left, a < 32) || !allowed_user(right, b < 32)) {
        return false;
    }
    auto point = block->Instructions().begin();
    for (; point != block->Instructions().end(); ++point) {
        if (&*point == left || &*point == right) {
            break;
        }
    }
    if (point == block->Instructions().end()) {
        return false;
    }
    const auto group_op = op == IR::Opcode::UMin32 ? IR::Opcode::GroupUMin32
                                                 : IR::Opcode::GroupBitwiseOr32;
    const auto result = block->PrependNewInst(point, group_op, {source});
    const IR::Value local{&*result};
    left->ReplaceUsesWithAndRemove(local);
    right->ReplaceUsesWithAndRemove(local);
    root.ReplaceUsesWithAndRemove(local);
    LOG_INFO(Render_Recompiler, "Partitioning graphics worklist {} on wave32", op);
    return true;
}

} // Anonymous namespace

void WaveReductionPass(IR::Program& program, const Profile& profile) {
    // The hardware vertex stage may be emitted as a tessellation evaluation
    // shader. Query the actual SPIR-V execution stage, not the GCN stage.
    const bool graphics_arithmetic = [&] {
        switch (program.info.sw_stage) {
        case SwStage::Fragment: return profile.supports_fragment_subgroup_arithmetic;
        case SwStage::Vertex: return profile.supports_vertex_subgroup_arithmetic;
        case SwStage::TessellationControl: return profile.supports_tess_control_subgroup_arithmetic;
        case SwStage::TessellationEval: return profile.supports_tess_eval_subgroup_arithmetic;
        case SwStage::Geometry: return profile.supports_geometry_subgroup_arithmetic;
        default: return false;
        }
    }();
    if (profile.subgroup_size == 32 && graphics_arithmetic) {
        for (auto* block : program.blocks) {
            for (auto& inst : block->Instructions()) {
                TryLowerGraphicsWorklistReduction(inst);
            }
        }
        return;
    }
    // Other reductions require the original full wave and its EXEC proof.
    if (program.info.hw_stage != HwStage::Compute || profile.subgroup_size == 0 ||
        (profile.subgroup_size == WaveSize && !profile.supports_compute_subgroup_arithmetic)) {
        return;
    }
    const WholeWaveRegions regions = FindWholeWaveRegions(program);
    if (regions.saved_exec.empty()) {
        return;
    }
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (const auto reduction = GetReduction(inst.GetOpcode())) {
                TryLowerReduction(inst, *reduction, regions);
            }
        }
    }
}

} // namespace Shader::Optimization
