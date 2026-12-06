// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>
#include <magic_enum/magic_enum.hpp>

#include "common/assert.h"
#include "common/func_traits.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"
#include "shader_recompiler/frontend/translate/translate.h"
#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/runtime_info.h"

namespace Shader::Backend::SPIRV {
namespace {

static constexpr spv::ExecutionMode GetInputPrimitiveType(AmdGpu::PrimitiveType type) {
    switch (type) {
    case AmdGpu::PrimitiveType::PointList:
        return spv::ExecutionMode::InputPoints;
    case AmdGpu::PrimitiveType::LineList:
    case AmdGpu::PrimitiveType::LineStrip:
        return spv::ExecutionMode::InputLines;
    case AmdGpu::PrimitiveType::TriangleList:
    case AmdGpu::PrimitiveType::TriangleStrip:
    case AmdGpu::PrimitiveType::RectList:
        return spv::ExecutionMode::Triangles;
    case AmdGpu::PrimitiveType::AdjTriangleList:
        return spv::ExecutionMode::InputTrianglesAdjacency;
    case AmdGpu::PrimitiveType::AdjLineList:
        return spv::ExecutionMode::InputLinesAdjacency;
    default:
        UNREACHABLE_MSG("Unknown input primitive type {}", u32(type));
    }
}

static constexpr spv::ExecutionMode GetOutputPrimitiveType(AmdGpu::GsOutputPrimitiveType type) {
    switch (type) {
    case AmdGpu::GsOutputPrimitiveType::PointList:
        return spv::ExecutionMode::OutputVertices;
    case AmdGpu::GsOutputPrimitiveType::LineStrip:
        return spv::ExecutionMode::OutputLineStrip;
    case AmdGpu::GsOutputPrimitiveType::TriangleStrip:
        return spv::ExecutionMode::OutputTriangleStrip;
    default:
        UNREACHABLE_MSG("Unknown output primitive type {}", u32(type));
    }
}

template <auto func, typename... Args>
void SetDefinition(EmitContext& ctx, IR::Inst* inst, Args... args) {
    inst->SetDefinition<Id>(func(ctx, std::forward<Args>(args)...));
}

template <typename ArgType>
ArgType Arg(EmitContext& ctx, const IR::Value& arg) {
    if constexpr (std::is_same_v<ArgType, Id>) {
        return ctx.Def(arg);
    } else if constexpr (std::is_same_v<ArgType, const IR::Value&>) {
        return arg;
    } else if constexpr (std::is_same_v<ArgType, u32>) {
        return arg.U32();
    } else if constexpr (std::is_same_v<ArgType, u64>) {
        return arg.U64();
    } else if constexpr (std::is_same_v<ArgType, bool>) {
        return arg.U1();
    } else if constexpr (std::is_same_v<ArgType, IR::Attribute>) {
        return arg.Attribute();
    } else if constexpr (std::is_same_v<ArgType, IR::ScalarReg>) {
        return arg.ScalarReg();
    } else if constexpr (std::is_same_v<ArgType, IR::VectorReg>) {
        return arg.VectorReg();
    } else if constexpr (std::is_same_v<ArgType, const char*>) {
        return arg.StringLiteral();
    } else if constexpr (std::is_same_v<ArgType, IR::Patch>) {
        return arg.Patch();
    }
    UNREACHABLE();
}

template <auto func, bool is_first_arg_inst, size_t... I>
void Invoke(EmitContext& ctx, IR::Inst* inst, std::index_sequence<I...>) {
    using Traits = Common::FuncTraits<decltype(func)>;
    if constexpr (std::is_same_v<typename Traits::ReturnType, Id>) {
        if constexpr (is_first_arg_inst) {
            SetDefinition<func>(
                ctx, inst, inst,
                Arg<typename Traits::template ArgType<I + 2>>(ctx, inst->Arg(I))...);
        } else {
            SetDefinition<func>(
                ctx, inst, Arg<typename Traits::template ArgType<I + 1>>(ctx, inst->Arg(I))...);
        }
    } else {
        if constexpr (is_first_arg_inst) {
            func(ctx, inst, Arg<typename Traits::template ArgType<I + 2>>(ctx, inst->Arg(I))...);
        } else {
            func(ctx, Arg<typename Traits::template ArgType<I + 1>>(ctx, inst->Arg(I))...);
        }
    }
}

template <auto func>
void Invoke(EmitContext& ctx, IR::Inst* inst) {
    using Traits = Common::FuncTraits<decltype(func)>;
    static_assert(Traits::NUM_ARGS >= 1, "Insufficient arguments");
    if constexpr (Traits::NUM_ARGS == 1) {
        Invoke<func, false>(ctx, inst, std::make_index_sequence<0>{});
    } else {
        using FirstArgType = typename Traits::template ArgType<1>;
        static constexpr bool is_first_arg_inst = std::is_same_v<FirstArgType, IR::Inst*>;
        using Indices = std::make_index_sequence<Traits::NUM_ARGS - (is_first_arg_inst ? 2 : 1)>;
        Invoke<func, is_first_arg_inst>(ctx, inst, Indices{});
    }
}

void EmitInstUnconditional(EmitContext& ctx, IR::Inst* inst) {
    switch (inst->GetOpcode()) {
#define OPCODE(name, result_type, ...)                                                             \
    case IR::Opcode::name:                                                                         \
        return Invoke<&Emit##name>(ctx, inst);
#include "shader_recompiler/ir/opcodes.inc"
#undef OPCODE
    }
    UNREACHABLE_MSG("Invalid opcode {}", inst->GetOpcode());
}

Id TypeId(const EmitContext& ctx, IR::Type type);

void EmitInst(EmitContext& ctx, IR::Inst* inst) {
    if (!IR::HasResourcePredicate(inst->GetOpcode())) {
        EmitInstUnconditional(ctx, inst);
        return;
    }
    const auto predicate = inst->Arg(inst->NumArgs() - 1);
    if (predicate.IsImmediate() && predicate.U1()) {
        EmitInstUnconditional(ctx, inst);
        return;
    }
    // The backend functions still receive their original arguments. The
    // trailing IR predicate is consumed here, not by individual emitters.
    // Atomic results from inactive alternatives are defined as zero so
    // subsequent SSA selection never references an out-of-scope definition.
    const auto type = inst->Type();
    if (predicate.IsImmediate() && !predicate.U1()) {
        if (type != IR::Type::Void) {
            inst->SetDefinition(ctx.ConstantNull(TypeId(ctx, type)));
        }
        return;
    }
    const auto before = ctx.last_label;
    const auto taken = ctx.OpLabel();
    const auto merge = ctx.OpLabel();
    ctx.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
    ctx.OpBranchConditional(ctx.Def(predicate), taken, merge);
    ctx.AddLabel(taken);
    EmitInstUnconditional(ctx, inst);
    const auto taken_end = ctx.last_label;
    ctx.OpBranch(merge);
    ctx.AddLabel(merge);
    if (type != IR::Type::Void) {
        const auto id = TypeId(ctx, type);
        const auto value = inst->Definition<Id>();
        inst->SetDefinition(ctx.OpPhi(id, value, taken_end, ctx.ConstantNull(id), before));
    }
}

Id TypeId(const EmitContext& ctx, IR::Type type) {
    switch (type) {
    case IR::Type::U1:
        return ctx.U1[1];
    case IR::Type::U8:
        return ctx.U8;
    case IR::Type::U16:
        return ctx.U16;
    case IR::Type::F16:
        return ctx.F16[1];
    case IR::Type::F16x2:
        return ctx.F16[2];
    case IR::Type::F16x3:
        return ctx.F16[3];
    case IR::Type::F16x4:
        return ctx.F16[4];
    case IR::Type::F64:
        return ctx.F64[1];
    case IR::Type::F64x2:
        return ctx.F64[2];
    case IR::Type::F64x3:
        return ctx.F64[3];
    case IR::Type::F64x4:
        return ctx.F64[4];
    case IR::Type::F32x3:
        return ctx.F32[3];
    case IR::Type::F32x4:
        return ctx.F32[4];
    case IR::Type::U32:
        return ctx.U32[1];
    case IR::Type::U32x2:
        return ctx.U32[2];
    case IR::Type::U32x3:
        return ctx.U32[3];
    case IR::Type::U32x4:
        return ctx.U32[4];
    case IR::Type::F32:
        return ctx.F32[1];
    case IR::Type::F32x2:
        return ctx.F32[2];
    case IR::Type::U64:
        return ctx.U64;
    default:
        UNREACHABLE_MSG("Phi node type {}", type);
    }
}

void Traverse(EmitContext& ctx, const IR::Program& program) {
    IR::Block* current_block{};
    for (const IR::AbstractSyntaxNode& node : program.syntax_list) {
        switch (node.type) {
        case IR::AbstractSyntaxNode::Type::Block: {
            const Id label{node.data.block->Definition<Id>()};
            if (current_block) {
                ctx.OpBranch(label);
            }
            current_block = node.data.block;
            ctx.AddLabel(label);
            for (IR::Inst& inst : node.data.block->Instructions()) {
                EmitInst(ctx, &inst);
            }
            ctx.first_to_last_label_map[label.value] = ctx.last_label;
            break;
        }
        case IR::AbstractSyntaxNode::Type::If: {
            const Id if_label{node.data.if_node.body->Definition<Id>()};
            const Id endif_label{node.data.if_node.merge->Definition<Id>()};
            ctx.OpSelectionMerge(endif_label, spv::SelectionControlMask::MaskNone);
            ctx.OpBranchConditional(ctx.Def(node.data.if_node.cond), if_label, endif_label);
            break;
        }
        case IR::AbstractSyntaxNode::Type::Loop: {
            const Id body_label{node.data.loop.body->Definition<Id>()};
            const Id continue_label{node.data.loop.continue_block->Definition<Id>()};
            const Id endloop_label{node.data.loop.merge->Definition<Id>()};

            ctx.OpLoopMerge(endloop_label, continue_label, spv::LoopControlMask::MaskNone);
            ctx.OpBranch(body_label);
            break;
        }
        case IR::AbstractSyntaxNode::Type::Break: {
            const Id break_label{node.data.break_node.merge->Definition<Id>()};
            const Id skip_label{node.data.break_node.skip->Definition<Id>()};
            ctx.OpBranchConditional(ctx.Def(node.data.break_node.cond), break_label, skip_label);
            break;
        }
        case IR::AbstractSyntaxNode::Type::EndIf:
            if (current_block) {
                ctx.OpBranch(node.data.end_if.merge->Definition<Id>());
            }
            break;
        case IR::AbstractSyntaxNode::Type::Repeat: {
            Id cond{ctx.Def(node.data.repeat.cond)};
            const Id loop_header_label{node.data.repeat.loop_header->Definition<Id>()};
            const Id merge_label{node.data.repeat.merge->Definition<Id>()};
            ctx.OpBranchConditional(cond, loop_header_label, merge_label);
            break;
        }
        case IR::AbstractSyntaxNode::Type::Return:
            ctx.OpReturn();
            break;
        case IR::AbstractSyntaxNode::Type::Unreachable:
            ctx.OpUnreachable();
            break;
        }
        if (node.type != IR::AbstractSyntaxNode::Type::Block) {
            current_block = nullptr;
        }
    }
}

// Physical invocations in a compute workgroup or a fragment quad traverse
// the same structured schedule. Per-lane masks carry guest control flow.
// Exchanges and loop termination votes run after physical reconvergence.
// Fragment mode never allocates or accesses Workgroup storage.
class MaskedTraversal {
public:
    MaskedTraversal(EmitContext& ctx_, const IR::Program& program_)
        : ctx{ctx_}, program{program_}, fragment{program.masked_fragment_lds} {
        if (!fragment) {
            const auto [x, y, z] = ctx.runtime_info.hw.cs.workgroup_size;
            num_threads = x * y * z;
            ASSERT(num_threads != 0);
        }
        for (u32 i = 0; i < program.blocks.size(); ++i) {
            auto* block = program.blocks[i];
            block_ids.emplace(block, i + 1);
            for (const auto& inst : block->Instructions()) {
                if (inst.Type() != IR::Type::Void) {
                    const auto type = TypeId(ctx, inst.Type());
                    ctx.masked_values.emplace(&inst, std::pair{type, Private(type)});
                }
            }
        }
        if (fragment) {
            // Only values which feed an implicit derivative need helper
            // evaluation. Other guest ALU keeps the normal masked path.
            std::vector<const IR::Inst*> work;
            for (const auto* block : program.blocks) {
                for (const auto& inst : block->Instructions()) {
                    if (IsDerivativeRead(inst.GetOpcode())) {
                        work.push_back(&inst);
                    }
                }
            }
            while (!work.empty()) {
                const auto* inst = work.back();
                work.pop_back();
                if (!IsDerivativeRead(inst->GetOpcode()) && !IsHelperValue(inst->GetOpcode())) {
                    continue;
                }
                if (!helper_required.insert(inst).second) {
                    continue;
                }
                for (size_t i = 0; i < inst->NumArgs(); ++i) {
                    if (const auto* arg = inst->Arg(i).TryInst()) {
                        work.push_back(arg);
                    }
                }
            }
        }
        live = Private(ctx.U1[1], ctx.true_value);
        predecessor = Private(ctx.U32[1]);
    }

    void Run() {
        using Type = IR::AbstractSyntaxNode::Type;
        ctx.AddLabel();
        // Prologue defines SPIR-V SSA resource offsets used by all blocks.
        // It must dominate the masked control flow, not run inside a guard.
        for (auto* block : program.blocks) {
            for (auto& inst : block->Instructions()) {
                if (inst.GetOpcode() == IR::Opcode::Prologue) {
                    EmitInst(ctx, &inst);
                }
            }
        }
        if (!fragment) {
            invocation = ctx.OpLoad(ctx.U32[1], ctx.local_invocation_index);
            lane = ctx.OpBitwiseAnd(ctx.U32[1], invocation, ctx.ConstU32(63u));
            wave_base = ctx.OpBitwiseAnd(ctx.U32[1], invocation, ctx.ConstU32(~63u));
        }

        if (program.scheduled_wave64) {
            RunScheduled();
            return;
        }

        const auto& syntax = program.syntax_list;
        for (size_t i = 0; i < syntax.size(); ++i) {
            const auto& node = syntax[i];
            switch (node.type) {
            case Type::Block:
                if (i + 1 < syntax.size() && syntax[i + 1].type == Type::Loop) {
                    BeginLoop();
                }
                EmitBlock(*node.data.block);
                break;
            case Type::If:
                scopes.push_back({false, And(Active(), ctx.Def(node.data.if_node.cond))});
                break;
            case Type::EndIf:
                ASSERT(!scopes.empty() && !scopes.back().loop);
                scopes.pop_back();
                break;
            case Type::Loop:
                // The preceding guest header belongs to the loop and is
                // emitted inside the physical loop, including its phis.
                ASSERT(!scopes.empty() && scopes.back().loop);
                break;
            case Type::Break: {
                const auto exit = And(Active(), ctx.Def(node.data.break_node.cond));
                const auto it = std::find_if(scopes.rbegin(), scopes.rend(),
                                             [](const Scope& s) { return s.loop; });
                ASSERT(it != scopes.rend());
                ctx.OpStore(it->mask, And(ctx.OpLoad(ctx.U1[1], it->mask), Not(exit)));
                break;
            }
            case Type::Repeat:
                EndLoop(ctx.Def(node.data.repeat.cond));
                break;
            case Type::Return:
            case Type::Unreachable:
                // A returned invocation remains physically present for later
                // exchanges of other waves, but cannot execute guest effects.
                ctx.OpStore(live, And(ctx.OpLoad(ctx.U1[1], live), Not(Active())));
                break;
            }
        }
        ASSERT(scopes.empty());
        ctx.OpReturn();
    }

private:
    struct Scope {
        bool loop;
        Id mask;
        Id header{};
        Id continue_label{};
        Id merge{};
    };

    Id Private(Id type, std::optional<Id> init = std::nullopt) {
        return ctx.DefineVariable(type, std::nullopt, spv::StorageClass::Private,
                                  init.value_or(ctx.ConstantNull(type)));
    }

    Id And(Id a, Id b) { return ctx.OpLogicalAnd(ctx.U1[1], a, b); }
    Id Not(Id a) { return ctx.OpLogicalNot(ctx.U1[1], a); }
    Id Active() {
        auto active = ctx.OpLoad(ctx.U1[1], live);
        for (const auto& scope : scopes) {
            active = And(active, scope.loop ? ctx.OpLoad(ctx.U1[1], scope.mask) : scope.mask);
        }
        return active;
    }

    template <typename Func>
    void Guard(Id active, Func&& func) {
        const auto body = ctx.OpLabel();
        const auto merge = ctx.OpLabel();
        ctx.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        ctx.OpBranchConditional(active, body, merge);
        ctx.AddLabel(body);
        func();
        ctx.OpBranch(merge);
        ctx.AddLabel(merge);
    }

    Id Scratch(Id index) {
        const auto offset = ctx.OpShiftLeftLogical(ctx.U32[1], index, ctx.ConstU32(2u));
        return ctx.EmitSharedMemoryAccess(offset, EmitContext::PointerType::U32, true);
    }

    void AtomicOr(Id ptr, Id bits) {
        const auto scope = ctx.ConstU32(static_cast<u32>(spv::Scope::Workgroup));
        const auto semantics = ctx.ConstU32(static_cast<u32>(
            spv::MemorySemanticsMask::AcquireRelease | spv::MemorySemanticsMask::WorkgroupMemory));
        ctx.OpAtomicOr(ctx.U32[1], ptr, scope, semantics, bits);
    }

    void ClearScratch() {
        ctx.OpStore(Scratch(invocation), ctx.u32_zero_value);
        EmitBarrier(ctx);
    }

    Id QuadAny(Id predicate) {
        // Quad operations include helper invocations. All four lanes of a
        // quad take the same physical loop backedge even if some have
        // logically broken, returned, or never entered the guest loop.
        const auto bit = ctx.OpSelect(ctx.U32[1], predicate, ctx.u32_one_value, ctx.u32_zero_value);
        auto mask = ctx.u32_zero_value;
        for (u32 i = 0; i < 4; ++i) {
            mask = ctx.OpBitwiseOr(ctx.U32[1], mask, EmitQuadBroadcast(ctx, bit, ctx.ConstU32(i)));
        }
        return ctx.OpINotEqual(ctx.U1[1], mask, ctx.u32_zero_value);
    }

    Id WorkgroupAny(Id predicate) {
        ClearScratch();
        const auto ptr = Scratch(ctx.u32_zero_value);
        AtomicOr(ptr, ctx.OpSelect(ctx.U32[1], predicate, ctx.u32_one_value, ctx.u32_zero_value));
        EmitBarrier(ctx);
        const auto any = ctx.OpINotEqual(ctx.U1[1], ctx.OpLoad(ctx.U32[1], ptr), ctx.u32_zero_value);
        EmitBarrier(ctx);
        return any;
    }

    Id LoadLane(Id index) {
        const auto target = ctx.OpIAdd(ctx.U32[1], wave_base, index);
        const auto valid = And(ctx.OpULessThan(ctx.U1[1], index, ctx.ConstU32(64u)),
                               ctx.OpULessThan(ctx.U1[1], target, ctx.ConstU32(num_threads)));
        const auto safe = ctx.OpSelect(ctx.U32[1], valid, target, wave_base);
        const auto value = ctx.OpLoad(ctx.U32[1], Scratch(safe));
        return ctx.OpSelect(ctx.U32[1], valid, value, ctx.u32_zero_value);
    }

    Id Ballot(Id predicate) {
        ClearScratch();
        const auto half_base = ctx.OpBitwiseAnd(ctx.U32[1], invocation, ctx.ConstU32(~31u));
        const auto bit = ctx.OpSelect(ctx.U32[1], predicate, ctx.u32_one_value, ctx.u32_zero_value);
        const auto shift = ctx.OpBitwiseAnd(ctx.U32[1], lane, ctx.ConstU32(31u));
        AtomicOr(Scratch(half_base), ctx.OpShiftLeftLogical(ctx.U32[1], bit, shift));
        EmitBarrier(ctx);
        const auto lo = LoadLane(ctx.u32_zero_value);
        const auto hi = LoadLane(ctx.ConstU32(32u));
        const std::array words{lo, hi};
        const auto mask = ctx.OpBitcast(ctx.U64, ctx.OpCompositeConstruct(ctx.U32[2], words));
        EmitBarrier(ctx);
        return mask;
    }

    bool IsReduction(IR::Opcode op) const {
        using Op = IR::Opcode;
        switch (op) {
        case Op::GroupIAdd32:
        case Op::GroupSMin32:
        case Op::GroupUMin32:
        case Op::GroupSMax32:
        case Op::GroupUMax32:
        case Op::GroupBitwiseAnd32:
        case Op::GroupBitwiseOr32:
        case Op::GroupBitwiseXor32:
            return true;
        default:
            return false;
        }
    }

    Id Reduce(IR::Inst& inst, Id active) {
        using Op = IR::Opcode;
        const auto op = inst.GetOpcode();
        u32 identity_bits = 0;
        switch (op) {
        case Op::GroupSMin32: identity_bits = 0x7fffffffu; break;
        case Op::GroupUMin32: identity_bits = 0xffffffffu; break;
        case Op::GroupSMax32: identity_bits = 0x80000000u; break;
        case Op::GroupBitwiseAnd32: identity_bits = 0xffffffffu; break;
        default: break;
        }
        const auto identity = ctx.ConstU32(identity_bits);
        const auto combine = [&](Id a, Id b) -> Id {
            switch (op) {
            case Op::GroupIAdd32: return ctx.OpIAdd(ctx.U32[1], a, b);
            case Op::GroupBitwiseAnd32: return ctx.OpBitwiseAnd(ctx.U32[1], a, b);
            case Op::GroupBitwiseOr32: return ctx.OpBitwiseOr(ctx.U32[1], a, b);
            case Op::GroupBitwiseXor32: return ctx.OpBitwiseXor(ctx.U32[1], a, b);
            case Op::GroupSMin32:
                return ctx.OpSelect(ctx.U32[1], ctx.OpSLessThan(ctx.U1[1], a, b), a, b);
            case Op::GroupUMin32:
                return ctx.OpSelect(ctx.U32[1], ctx.OpULessThan(ctx.U1[1], a, b), a, b);
            case Op::GroupSMax32:
                return ctx.OpSelect(ctx.U32[1], ctx.OpSGreaterThan(ctx.U1[1], a, b), a, b);
            case Op::GroupUMax32:
                return ctx.OpSelect(ctx.U32[1], ctx.OpUGreaterThan(ctx.U1[1], a, b), a, b);
            default: UNREACHABLE();
            }
        };
        auto value = ctx.OpSelect(ctx.U32[1], active, ctx.Def(inst.Arg(0)), identity);
        for (u32 step = 1; step < 64; step <<= 1) {
            ctx.OpStore(Scratch(invocation), value);
            EmitBarrier(ctx);
            const auto index = ctx.OpIAdd(ctx.U32[1], lane, ctx.ConstU32(step));
            const auto target = ctx.OpIAdd(ctx.U32[1], wave_base, index);
            const auto valid = And(ctx.OpULessThan(ctx.U1[1], index, ctx.ConstU32(64)),
                                   ctx.OpULessThan(ctx.U1[1], target, ctx.ConstU32(num_threads)));
            const auto safe = ctx.OpSelect(ctx.U32[1], valid, target, invocation);
            const auto partner = ctx.OpSelect(ctx.U32[1], valid,
                ctx.OpLoad(ctx.U32[1], Scratch(safe)), identity);
            EmitBarrier(ctx);
            value = combine(value, partner);
        }
        ctx.OpStore(Scratch(invocation), value);
        EmitBarrier(ctx);
        const auto result = LoadLane(ctx.u32_zero_value);
        EmitBarrier(ctx);
        return result;
    }

    Id Exchange(IR::Inst& inst, Id active) {
        using Op = IR::Opcode;
        const auto op = inst.GetOpcode();
        if (fragment) {
            if (op == Op::FragmentLdsStore) {
                // The write mask combines structured control-flow membership
                // with guest EXEC. Every physical quad lane mirrors precisely
                // the participating writes in the same order.
                EmitFragmentLdsStore(ctx, ctx.Def(inst.Arg(0)), ctx.Def(inst.Arg(1)),
                                     And(active, ctx.Def(inst.Arg(2))));
                return {};
            }
            ASSERT(op == Op::QuadBroadcast);
            const auto value = ctx.Def(inst.Arg(0));
            const auto index = ctx.Def(inst.Arg(1));
            if (inst.Arg(1).IsImmediate() && inst.Arg(1).U32() < 4) {
                return EmitQuadBroadcast(ctx, value, index);
            }
            // Constant selectors avoid any dependence on a dynamically
            // uniform broadcast index.
            auto result = ctx.u32_zero_value;
            for (u32 i = 0; i < 4; ++i) {
                result = ctx.OpSelect(ctx.U32[1],
                    ctx.OpIEqual(ctx.U1[1], index, ctx.ConstU32(i)),
                    EmitQuadBroadcast(ctx, value, ctx.ConstU32(i)), result);
            }
            return result;
        }
        if (IsReduction(op)) {
            return Reduce(inst, active);
        }
        if (op == Op::Ballot || op == Op::GroupAny) {
            const auto mask = Ballot(And(active, ctx.Def(inst.Arg(0))));
            return op == Op::Ballot ? mask : ctx.OpINotEqual(ctx.U1[1], mask, ctx.u64_zero_value);
        }
        if (op == Op::SerialOrderedCount) {
            return EmitSerialOrderedCount(ctx, &inst, inst.Arg(0).U32(), ctx.Def(inst.Arg(1)),
                                          ctx.Def(inst.Arg(2)), And(active, ctx.Def(inst.Arg(3))));
        }
        Id index{};
        if (op == Op::ReadFirstLane) {
            const auto mask = Ballot(And(active, ctx.Def(inst.Arg(1))));
            const auto empty = ctx.OpIEqual(ctx.U1[1], mask, ctx.u64_zero_value);
            index = ctx.OpSelect(ctx.U32[1], empty, ctx.u32_zero_value,
                                 EmitFindILsb64(ctx, mask));
        } else {
            index = ctx.Def(inst.Arg(1));
            if (op == Op::ShuffleXor) {
                index = ctx.OpBitwiseXor(ctx.U32[1], lane, index);
            } else if (op == Op::QuadBroadcast) {
                index = ctx.OpBitwiseOr(ctx.U32[1],
                    ctx.OpBitwiseAnd(ctx.U32[1], lane, ctx.ConstU32(~3u)),
                    ctx.OpBitwiseAnd(ctx.U32[1], index, ctx.ConstU32(3u)));
            }
            index = ctx.OpBitwiseAnd(ctx.U32[1], index, ctx.ConstU32(63u));
        }
        // A source defined before the branch remains available even when its
        // lane is not executing this path. Branch-local inactive values are
        // undefined in guest control flow; private slots start at zero.
        ctx.OpStore(Scratch(invocation), ctx.Def(inst.Arg(0)));
        EmitBarrier(ctx);
        const auto value = LoadLane(index);
        EmitBarrier(ctx);
        return value;
    }

    bool IsExchange(IR::Opcode op) const {
        using Op = IR::Opcode;
        if (fragment) {
            return op == Op::FragmentLdsStore || op == Op::QuadBroadcast;
        }
        switch (op) {
        case Op::Ballot:
        case Op::GroupAny:
        case Op::GroupIAdd32:
        case Op::GroupSMin32:
        case Op::GroupUMin32:
        case Op::GroupSMax32:
        case Op::GroupUMax32:
        case Op::GroupBitwiseAnd32:
        case Op::GroupBitwiseOr32:
        case Op::GroupBitwiseXor32:
        case Op::ReadLane:
        case Op::ReadFirstLane:
        case Op::Shuffle:
        case Op::ShuffleXor:
        case Op::QuadBroadcast:
        case Op::SerialOrderedCount:
            return true;
        default:
            return false;
        }
    }

    bool IsDerivativeRead(IR::Opcode op) const {
        if (!fragment) {
            return false;
        }
        using Op = IR::Opcode;
        switch (op) {
        case Op::ImageSampleImplicitLod:
        case Op::ImageSampleDrefImplicitLod:
        case Op::ImageGather:
        case Op::ImageGatherDref:
        case Op::ImageQueryLod:
            return true;
        default:
            return false;
        }
    }

    // Only side-effect-free arithmetic, fragment inputs and mirrored private
    // LDS reads may execute for inactive helper lanes. Never speculate guest
    // buffer/image stores, atomics, discards, or control-flow phis.
    bool IsHelperValue(IR::Opcode op) const {
        if (!fragment) {
            return false;
        }
        using Op = IR::Opcode;
        switch (op) {
        case Op::FragmentLdsLoad:
        case Op::GetUserData:
        case Op::GetAttribute:
        case Op::GetAttributeU1:
        case Op::GetAttributeU32:
        case Op::CompositeConstructU32x2:
        case Op::CompositeConstructU32x3:
        case Op::CompositeConstructU32x4:
        case Op::CompositeConstructU32x2x2:
        case Op::CompositeExtractU32x2:
        case Op::CompositeExtractU32x3:
        case Op::CompositeExtractU32x4:
        case Op::CompositeInsertU32x2:
        case Op::CompositeInsertU32x3:
        case Op::CompositeInsertU32x4:
        case Op::CompositeShuffleU32x2:
        case Op::CompositeShuffleU32x3:
        case Op::CompositeShuffleU32x4:
        case Op::CompositeConstructF32x2:
        case Op::CompositeConstructF32x3:
        case Op::CompositeConstructF32x4:
        case Op::CompositeConstructF32x2x2:
        case Op::CompositeExtractF32x2:
        case Op::CompositeExtractF32x3:
        case Op::CompositeExtractF32x4:
        case Op::CompositeInsertF32x2:
        case Op::CompositeInsertF32x3:
        case Op::CompositeInsertF32x4:
        case Op::CompositeShuffleF32x2:
        case Op::CompositeShuffleF32x3:
        case Op::CompositeShuffleF32x4:
        case Op::SelectU1:
        case Op::SelectU32:
        case Op::SelectF32:
        case Op::SelectU64:
        case Op::BitCastU32F32:
        case Op::BitCastF32U32:
        case Op::FPAbs32:
        case Op::FPAdd32:
        case Op::FPSub32:
        case Op::FPFma32:
        case Op::FPMax32:
        case Op::FPMin32:
        case Op::FPMul32:
        case Op::FPDiv32:
        case Op::FPNeg32:
        case Op::FPRecip32:
        case Op::FPRecipSqrt32:
        case Op::FPSaturate32:
        case Op::FPClamp32:
        case Op::FPRoundEven32:
        case Op::FPFloor32:
        case Op::FPCeil32:
        case Op::FPTrunc32:
        case Op::FPFract32:
        case Op::FPOrdEqual32:
        case Op::FPUnordEqual32:
        case Op::FPOrdNotEqual32:
        case Op::FPUnordNotEqual32:
        case Op::FPOrdLessThan32:
        case Op::FPUnordLessThan32:
        case Op::FPOrdGreaterThan32:
        case Op::FPUnordGreaterThan32:
        case Op::FPOrdLessThanEqual32:
        case Op::FPUnordLessThanEqual32:
        case Op::FPOrdGreaterThanEqual32:
        case Op::FPUnordGreaterThanEqual32:
        case Op::FPIsNan32:
        case Op::FPIsInf32:
        case Op::IAdd32:
        case Op::ISub32:
        case Op::IMul32:
        case Op::ShiftLeftLogical32:
        case Op::ShiftRightLogical32:
        case Op::ShiftRightArithmetic32:
        case Op::BitwiseAnd32:
        case Op::BitwiseOr32:
        case Op::BitwiseXor32:
        case Op::BitwiseNot32:
        case Op::SLessThan32:
        case Op::ULessThan32:
        case Op::IEqual32:
        case Op::SLessThanEqual32:
        case Op::ULessThanEqual32:
        case Op::SGreaterThan32:
        case Op::UGreaterThan32:
        case Op::INotEqual32:
        case Op::SGreaterThanEqual32:
        case Op::UGreaterThanEqual32:
        case Op::LogicalOr:
        case Op::LogicalAnd:
        case Op::LogicalXor:
        case Op::LogicalNot:
        case Op::ConvertS32F32:
        case Op::ConvertU32F32:
        case Op::ConvertF32S32:
        case Op::ConvertF32U32:
            return true;
        default:
            return false;
        }
    }

    Id HelperSelect(const IR::Inst& inst, Id active, Id guest, Id helper) {
        const auto type = TypeId(ctx, inst.Type());
        // SPIR-V before 1.4 requires a boolean vector condition for vector
        // selects. Use that form for all versions.
        u32 components = 1;
        switch (inst.Type()) {
        case IR::Type::U32x2: case IR::Type::F32x2: components = 2; break;
        case IR::Type::U32x3: case IR::Type::F32x3: components = 3; break;
        case IR::Type::U32x4: case IR::Type::F32x4: components = 4; break;
        default: break;
        }
        if (components != 1) {
            const std::array<Id, 4> lanes{active, active, active, active};
            active = ctx.OpCompositeConstruct(ctx.U1[components],
                                              std::span{lanes}.first(components));
        }
        return ctx.OpSelect(type, active, guest, helper);
    }

    void EmitHelperValue(IR::Inst& inst, Id active) {
        // The guest SSA slots retain values across divergent branches/loops.
        // Helper slots separately retain coordinate arithmetic for the full
        // physical quad, without modifying guest state in inactive lanes.
        for (size_t i = 0; i < inst.NumArgs(); ++i) {
            const auto arg = inst.Arg(i);
            auto* producer = arg.TryInst();
            if (!producer || ctx.fragment_helper_operands.contains(producer)) {
                continue;
            }
            if (const auto it = helper_values.find(producer); it != helper_values.end()) {
                const auto guest = ctx.Def(arg);
                const auto helper = ctx.OpLoad(TypeId(ctx, producer->Type()), it->second);
                ctx.fragment_helper_operands.emplace(
                    producer, HelperSelect(*producer, active, guest, helper));
            }
        }
        EmitInst(ctx, &inst);
        ctx.fragment_helper_operands.clear();
        const auto result = inst.Definition<Id>();
        const auto type = TypeId(ctx, inst.Type());
        auto [it, inserted] = helper_values.try_emplace(&inst);
        if (inserted) {
            it->second = Private(type);
        }
        ctx.OpStore(it->second, result);
        Guard(active, [&] { Save(inst, result); });
    }

    bool IsSynchronization(IR::Opcode op) const {
        return !fragment && (op == IR::Opcode::Barrier || op == IR::Opcode::SubgroupBarrier);
    }

    void Save(const IR::Inst& inst, Id value) {
        if (const auto it = ctx.masked_values.find(&inst); it != ctx.masked_values.end()) {
            ASSERT(Sirit::ValidId(value));
            ctx.OpStore(it->second.second, value);
        }
    }

    void EmitPhis(IR::Block& block, Id active) {
        using Op = IR::Opcode;
        // Select phi inputs from the last logically executed predecessor.
        // Compute every phi before storing any of them (parallel edge copies).
        Guard(active, [&] {
            const auto prev = ctx.OpLoad(ctx.U32[1], predecessor);
            std::vector<std::pair<const IR::Inst*, Id>> values;
            for (const auto& phi : block.Instructions()) {
                if (phi.GetOpcode() != Op::Phi) {
                    continue;
                }
                const auto type = TypeId(ctx, phi.Type());
                auto result = ctx.ConstantNull(type);
                for (size_t i = 0; i < phi.NumArgs(); ++i) {
                    const auto match = ctx.OpIEqual(ctx.U1[1], prev,
                        ctx.ConstU32(block_ids.at(phi.PhiBlock(i))));
                    result = ctx.OpSelect(type, match, ctx.Def(phi.Arg(i)), result);
                }
                values.emplace_back(&phi, result);
            }
            for (const auto& [phi, value] : values) {
                Save(*phi, value);
            }
        });

    }

    void EmitRange(IR::Block::iterator it, IR::Block::iterator end, Id active) {
        using Op = IR::Opcode;
        while (it != end) {
            const auto op = it->GetOpcode();
            if (IsExchange(op)) {
                const auto value = Exchange(*it, active);
                if (it->Type() != IR::Type::Void) {
                    Guard(active, [&] { Save(*it, value); });
                }
                ++it;
            } else if (helper_required.contains(&*it)) {
                EmitHelperValue(*it, active);
                ++it;
            } else if (IsSynchronization(op)) {
                // Logical wave memory ordering also spans native subgroups.
                EmitBarrier(ctx);
                ++it;
            } else {
                const auto first = it;
                do {
                    ++it;
                } while (it != end && !IsExchange(it->GetOpcode()) &&
                         !helper_required.contains(&*it) &&
                         !IsSynchronization(it->GetOpcode()));
                Guard(active, [&] {
                    for (auto cur = first; cur != it; ++cur) {
                        if (cur->GetOpcode() == Op::Phi || cur->GetOpcode() == Op::Prologue) {
                            continue;
                        }
                        EmitInst(ctx, &*cur);
                        if (cur->Type() != IR::Type::Void) {
                            Save(*cur, cur->Definition<Id>());
                        }
                    }
                });
            }
        }
    }

    void EmitBlock(IR::Block& block) {
        const auto active = Active();
        EmitPhis(block, active);
        EmitRange(block.begin(), block.end(), active);
        Guard(active, [&] { ctx.OpStore(predecessor, ctx.ConstU32(block_ids.at(&block))); });
    }

    // Resumable compute schedule for workgroups containing waves that reach
    // S_BARRIER through different paths. The physical workgroup executes one
    // round of all static states, but each guest wave executes exactly its
    // current state. Barrier arrival suspends that wave until all remaining
    // waves have arrived at the current dynamic barrier generation.
    //
    // The admission pass proves control-flow decisions uniform within a
    // logical wave. This is essential: an exchange must never observe half
    // of a guest wave at a different program counter. Each state ends at a
    // guest barrier or at a basic-block edge. SSA phi edges are committed
    // only when leaving the original block, never at a suspended barrier.
    void RunScheduled() {
        using Type = IR::AbstractSyntaxNode::Type;
        using Op = IR::Opcode;
        struct Edge {
            IR::Value condition{};
            IR::Block* yes{};
            IR::Block* no{};
        };
        struct State {
            IR::Block* block;
            IR::Block::iterator begin;
            IR::Block::iterator end;
            bool first;
            bool barrier;
            u32 continuation;
        };

        std::unordered_map<IR::Block*, Edge> edges;
        IR::Block* current{};
        const auto set_edge = [&](Edge edge) {
            ASSERT(current);
            ASSERT(edges.emplace(current, edge).second);
            current = nullptr;
        };
        for (const auto& node : program.syntax_list) {
            switch (node.type) {
            case Type::Block:
                if (current) {
                    set_edge({{}, node.data.block, nullptr});
                }
                current = node.data.block;
                break;
            case Type::If:
                set_edge({node.data.if_node.cond, node.data.if_node.body,
                          node.data.if_node.merge});
                break;
            case Type::Loop:
                set_edge({{}, node.data.loop.body, nullptr});
                break;
            case Type::Break:
                set_edge({node.data.break_node.cond, node.data.break_node.merge,
                          node.data.break_node.skip});
                break;
            case Type::Repeat:
                set_edge({node.data.repeat.cond, node.data.repeat.loop_header,
                          node.data.repeat.merge});
                break;
            case Type::EndIf:
                if (current) {
                    set_edge({{}, node.data.end_if.merge, nullptr});
                }
                break;
            case Type::Return:
            case Type::Unreachable:
                if (current) {
                    set_edge({});
                }
                break;
            }
        }
        if (current) {
            set_edge({});
        }

        std::vector<State> states;
        std::unordered_map<const IR::Block*, u32> entries;
        for (auto* block : program.blocks) {
            entries.emplace(block, static_cast<u32>(states.size() + 1));
            auto begin = block->begin();
            bool first = true;
            for (auto it = begin; it != block->end(); ++it) {
                if (it->GetOpcode() != Op::Barrier || it->Flags<bool>()) {
                    continue;
                }
                // Leave the guest barrier out of the emitted instruction
                // range. It is represented by the state transition instead.
                states.push_back({block, begin, it, first, true,
                                  static_cast<u32>(states.size() + 2)});
                begin = std::next(it);
                first = false;
            }
            states.push_back({block, begin, block->end(), first, false, 0});
        }
        const auto state_id = [&](const IR::Block* block) -> Id {
            return ctx.ConstU32(block ? entries.at(block) : 0u);
        };
        const auto pc = Private(ctx.U32[1]);
        const auto waiting = Private(ctx.U1[1]);
        ctx.OpStore(pc, state_id(program.syntax_list.front().data.block));

        const auto header = ctx.OpLabel();
        const auto body = ctx.OpLabel();
        const auto next_round = ctx.OpLabel();
        const auto merge = ctx.OpLabel();
        ctx.OpBranch(header);
        ctx.AddLabel(header);
        ctx.OpLoopMerge(merge, next_round, spv::LoopControlMask::MaskNone);
        ctx.OpBranch(body);
        ctx.AddLabel(body);

        // Snapshot the current PC once per round. State transitions never
        // cause an invocation to execute a second state in the same round.
        const auto round_pc = ctx.OpLoad(ctx.U32[1], pc);
        const auto runnable = Not(ctx.OpLoad(ctx.U1[1], waiting));
        for (u32 i = 0; i < states.size(); ++i) {
            const auto& state = states[i];
            const auto active = And(runnable, ctx.OpIEqual(ctx.U1[1], round_pc,
                                                            ctx.ConstU32(i + 1)));
            if (state.first) {
                EmitPhis(*state.block, active);
            }
            EmitRange(state.begin, state.end, active);
            Guard(active, [&] {
                if (state.barrier) {
                    // Publish the successor before suspending. All physical
                    // invocations remain available for other waves' exchanges.
                    ctx.OpStore(pc, ctx.ConstU32(state.continuation));
                    ctx.OpStore(waiting, ctx.true_value);
                    return;
                }
                const auto& edge = edges.at(state.block);
                auto successor = state_id(edge.yes);
                if (!edge.condition.IsEmpty()) {
                    successor = ctx.OpSelect(ctx.U32[1], ctx.Def(edge.condition),
                                             successor, state_id(edge.no));
                }
                ctx.OpStore(predecessor, ctx.ConstU32(block_ids.at(state.block)));
                ctx.OpStore(pc, successor);
            });
        }

        const auto unfinished = ctx.OpINotEqual(ctx.U1[1], ctx.OpLoad(ctx.U32[1], pc),
                                                 ctx.u32_zero_value);
        const auto suspended = ctx.OpLoad(ctx.U1[1], waiting);
        const auto any_runnable = WorkgroupAny(And(unfinished, Not(suspended)));
        const auto any_waiting = WorkgroupAny(suspended);
        const auto release = And(Not(any_runnable), any_waiting);
        // The vote is workgroup-uniform. Synchronize all guest LDS (including
        // spilled LDS) before allowing a new barrier generation to begin.
        Guard(release, [&] {
            EmitBarrier(ctx);
            ctx.OpStore(waiting, ctx.false_value);
        });
        const auto any_unfinished = WorkgroupAny(unfinished);
        ctx.OpBranch(next_round);
        ctx.AddLabel(next_round);
        ctx.OpBranchConditional(any_unfinished, header, merge);
        ctx.AddLabel(merge);
        ctx.OpReturn();
    }

    void BeginLoop() {
        const auto mask = Private(ctx.U1[1]);
        ctx.OpStore(mask, Active());
        const auto header = ctx.OpLabel();
        const auto body = ctx.OpLabel();
        const auto continue_label = ctx.OpLabel();
        const auto merge = ctx.OpLabel();
        ctx.OpBranch(header);
        ctx.AddLabel(header);
        ctx.OpLoopMerge(merge, continue_label, spv::LoopControlMask::MaskNone);
        ctx.OpBranch(body);
        ctx.AddLabel(body);
        scopes.push_back({true, mask, header, continue_label, merge});
    }

    void EndLoop(Id condition) {
        ASSERT(!scopes.empty() && scopes.back().loop);
        const auto scope = scopes.back();
        const auto repeat = And(Active(), condition);
        ctx.OpStore(scope.mask, repeat);
        ctx.OpBranch(scope.continue_label);
        ctx.AddLabel(scope.continue_label);
        const auto any = fragment ? QuadAny(repeat) : WorkgroupAny(repeat);
        ctx.OpBranchConditional(any, scope.header, scope.merge);
        ctx.AddLabel(scope.merge);
        scopes.pop_back();
    }

    EmitContext& ctx;
    const IR::Program& program;
    const bool fragment;
    std::unordered_map<const IR::Block*, u32> block_ids;
    std::unordered_set<const IR::Inst*> helper_required;
    std::unordered_map<const IR::Inst*, Id> helper_values;
    std::vector<Scope> scopes;
    u32 num_threads{};
    Id live{}, predecessor{}, invocation{}, lane{}, wave_base{};
};

Id DefineMain(EmitContext& ctx, const IR::Program& program) {
    const Id void_function{ctx.TypeFunction(ctx.void_id)};
    const Id main{ctx.OpFunction(ctx.void_id, spv::FunctionControlMask::MaskNone, void_function)};
    if (program.masked_wave64 || program.masked_fragment_lds) {
        MaskedTraversal{ctx, program}.Run();
    } else {
        for (IR::Block* const block : program.blocks) {
            block->SetDefinition(ctx.OpLabel());
        }
        Traverse(ctx, program);
    }
    ctx.OpFunctionEnd();
    return main;
}

spv::ExecutionMode ExecutionMode(AmdGpu::TessellationType primitive) {
    switch (primitive) {
    case AmdGpu::TessellationType::Isoline:
        return spv::ExecutionMode::Isolines;
    case AmdGpu::TessellationType::Triangle:
        return spv::ExecutionMode::Triangles;
    case AmdGpu::TessellationType::Quad:
        return spv::ExecutionMode::Quads;
    }
    UNREACHABLE_MSG("Tessellation primitive {}", magic_enum::enum_name(primitive));
}

spv::ExecutionMode ExecutionMode(AmdGpu::TessellationPartitioning spacing) {
    switch (spacing) {
    case AmdGpu::TessellationPartitioning::Integer:
        return spv::ExecutionMode::SpacingEqual;
    case AmdGpu::TessellationPartitioning::FracOdd:
        return spv::ExecutionMode::SpacingFractionalOdd;
    case AmdGpu::TessellationPartitioning::FracEven:
        return spv::ExecutionMode::SpacingFractionalEven;
    case AmdGpu::TessellationPartitioning::Pow2:
        // Pow2 rounds tessellation factors to the nearest power of 2, which has no
        // direct Vulkan equivalent. SpacingEqual (integer) is the closest match.
        LOG_WARNING(Render_Vulkan, "Tessellation partitioning Pow2 has no Vulkan equivalent, "
                                   "falling back to SpacingEqual");
        return spv::ExecutionMode::SpacingEqual;
    default:
        break;
    }
    UNREACHABLE_MSG("Tessellation spacing {}", magic_enum::enum_name(spacing));
}

void SetupCapabilities(const Info& info, const Profile& profile, const RuntimeInfo& runtime_info,
                       EmitContext& ctx) {
    ctx.AddCapability(spv::Capability::Image1D);
    ctx.AddCapability(spv::Capability::Sampled1D);
    ctx.AddCapability(spv::Capability::ImageQuery);
    ctx.AddCapability(spv::Capability::Int8);
    ctx.AddCapability(spv::Capability::Int16);
    ctx.AddCapability(spv::Capability::Int64);
    ctx.AddCapability(spv::Capability::StorageBuffer8BitAccess);
    ctx.AddCapability(spv::Capability::StorageBuffer16BitAccess);
    if (info.uses_fp16) {
        ctx.AddCapability(spv::Capability::Float16);
    }
    if (info.uses_fp64) {
        ctx.AddCapability(spv::Capability::Float64);
    }
    if (info.has_storage_images) {
        ctx.AddCapability(spv::Capability::StorageImageExtendedFormats);
        ctx.AddCapability(spv::Capability::StorageImageReadWithoutFormat);
        ctx.AddCapability(spv::Capability::StorageImageWriteWithoutFormat);
        if (profile.supports_image_load_store_lod) {
            ctx.AddExtension("SPV_AMD_shader_image_load_store_lod");
            ctx.AddCapability(spv::Capability::ImageReadWriteLodAMD);
        }
    }
    if (info.has_image_gather) {
        ctx.AddCapability(spv::Capability::ImageGatherExtended);
    }
    if (info.has_image_query) {
        ctx.AddCapability(spv::Capability::ImageQuery);
    }
    if ((info.uses_image_atomic_float_min_max && profile.supports_image_fp32_atomic_min_max) ||
        (info.uses_buffer_atomic_float_min_max && profile.supports_buffer_fp32_atomic_min_max) ||
        (info.uses_shared_atomic_float_min_max && profile.supports_shared_fp32_atomic_min_max)) {
        ctx.AddExtension("SPV_EXT_shader_atomic_float_min_max");
        ctx.AddCapability(spv::Capability::AtomicFloat32MinMaxEXT);
    }
    if (info.uses_lane_id) {
        ctx.AddCapability(spv::Capability::GroupNonUniform);
    }
    if (info.uses_group_quad) {
        ctx.AddCapability(spv::Capability::GroupNonUniformQuad);
    }
    if (info.uses_group_shuffle) {
        ctx.AddCapability(spv::Capability::GroupNonUniformShuffle);
    }
    if (info.uses_group_ballot || info.loads.Get(IR::Attribute::SubgroupLtMask)) {
        ctx.AddCapability(spv::Capability::GroupNonUniformBallot);
    }
    if (info.uses_group_vote) {
        ctx.AddCapability(spv::Capability::GroupNonUniformVote);
    }
    if (info.uses_group_arithmetic) {
        ctx.AddCapability(spv::Capability::GroupNonUniformArithmetic);
    }
    if (info.uses_shader_clock) {
        if (ctx.profile.supports_shader_subgroup_clock) {
            ctx.AddExtension("SPV_KHR_shader_clock");
            ctx.AddCapability(spv::Capability::ShaderClockKHR);
        } else {
            LOG_WARNING(Render_Recompiler,
                        "Shader requires support for ShaderClockKHR capability"
                        " that your Vulkan instance does not advertise. Results may vary");
        }
    }
    const auto stage = info.sw_stage;
    if (stage == SwStage::Vertex) {
        ctx.AddExtension("SPV_KHR_shader_draw_parameters");
        ctx.AddCapability(spv::Capability::DrawParameters);
    }
    if (stage == SwStage::Geometry) {
        ctx.AddCapability(spv::Capability::Geometry);
    }
    if (info.hw_stage == HwStage::Fragment) {
        if (profile.supports_amd_shader_explicit_vertex_parameter) {
            ctx.AddExtension("SPV_AMD_shader_explicit_vertex_parameter");
        } else if (profile.supports_fragment_shader_barycentric) {
            ctx.AddExtension("SPV_KHR_fragment_shader_barycentric");
            ctx.AddCapability(spv::Capability::FragmentBarycentricKHR);
            ctx.AddCapability(spv::Capability::InterpolationFunction);
        }
        if (info.loads.Get(IR::Attribute::SampleIndex) ||
            runtime_info.hw.fs.addr_flags.linear_sample_ena ||
            runtime_info.hw.fs.addr_flags.persp_sample_ena ||
            (!profile.supports_amd_shader_explicit_vertex_parameter &&
             profile.supports_fragment_shader_barycentric &&
             info.loads.Get(IR::Attribute::BaryCoordSmoothSample))) {
            ctx.AddCapability(spv::Capability::SampleRateShading);
        }
        if (info.loads.GetAny(IR::Attribute::RenderTargetIndex)) {
            ctx.AddCapability(spv::Capability::Geometry);
        }
        if (info.stores.Get(IR::Attribute::StencilRef) && profile.supports_shader_stencil_export) {
            ctx.AddExtension("SPV_EXT_shader_stencil_export");
            ctx.AddCapability(spv::Capability::StencilExportEXT);
        }
    }
    if (stage == SwStage::TessellationControl || stage == SwStage::TessellationEval) {
        ctx.AddCapability(spv::Capability::Tessellation);
    }
    if (stage == SwStage::Vertex || stage == SwStage::TessellationControl ||
        stage == SwStage::TessellationEval) {
        if (info.stores.GetAny(IR::Attribute::RenderTargetIndex)) {
            ctx.AddCapability(spv::Capability::ShaderLayer);
        }
        if (info.stores.GetAny(IR::Attribute::ViewportIndex)) {
            ctx.AddCapability(spv::Capability::ShaderViewportIndex);
        }
    } else if (stage == SwStage::Geometry && info.stores.GetAny(IR::Attribute::ViewportIndex)) {
        ctx.AddCapability(spv::Capability::MultiViewport);
    }
    if (info.uses_dma) {
        ctx.AddCapability(spv::Capability::PhysicalStorageBufferAddresses);
        ctx.AddExtension("SPV_KHR_physical_storage_buffer");
    }
    if (info.uses_aliased_shared_memory && profile.supports_workgroup_explicit_memory_layout) {
        ctx.AddExtension("SPV_KHR_workgroup_memory_explicit_layout");
        ctx.AddCapability(spv::Capability::WorkgroupMemoryExplicitLayoutKHR);
        ctx.AddCapability(spv::Capability::WorkgroupMemoryExplicitLayout16BitAccessKHR);
    }
    if (info.uses_buffer_int64_atomics || info.uses_shared_int64_atomics) {
        if (info.uses_buffer_int64_atomics) {
            ASSERT_MSG(ctx.profile.supports_buffer_int64_atomics,
                       "Shader requires support for atomic Int64 buffer operations that your "
                       "Vulkan instance does not advertise");
        }
        if (info.uses_shared_int64_atomics) {
            ASSERT_MSG(ctx.profile.supports_shared_int64_atomics,
                       "Shader requires support for atomic Int64 shared memory operations that "
                       "your Vulkan instance does not advertise");
        }
        ctx.AddCapability(spv::Capability::Int64Atomics);
    }
}

void DefineEntryPoint(const Info& info, const RuntimeInfo& runtime_info, EmitContext& ctx,
                      Id main) {
    const std::span interfaces(ctx.interfaces.data(), ctx.interfaces.size());
    spv::ExecutionModel execution_model{};
    switch (info.sw_stage) {
    case SwStage::Compute: {
        const std::array<u32, 3> workgroup_size{ctx.runtime_info.hw.cs.workgroup_size};
        execution_model = spv::ExecutionModel::GLCompute;
        ctx.AddExecutionMode(main, spv::ExecutionMode::LocalSize, workgroup_size[0],
                             workgroup_size[1], workgroup_size[2]);
        break;
    }
    case SwStage::Vertex:
        execution_model = spv::ExecutionModel::Vertex;
        break;
    case SwStage::TessellationControl:
        execution_model = spv::ExecutionModel::TessellationControl;
        ctx.AddCapability(spv::Capability::Tessellation);
        ctx.AddExecutionMode(main, spv::ExecutionMode::OutputVertices,
                             ctx.runtime_info.sw.tcs.NumOutputControlPoints());
        break;
    case SwStage::TessellationEval: {
        execution_model = spv::ExecutionModel::TessellationEvaluation;
        ctx.AddExecutionMode(main, ExecutionMode(ctx.runtime_info.sw.tes.tess_type));
        ctx.AddExecutionMode(main, ExecutionMode(ctx.runtime_info.sw.tes.tess_partitioning));
        ctx.AddExecutionMode(main, ctx.runtime_info.sw.tes.tess_topology ==
                                           AmdGpu::TessellationTopology::TriangleCcw
                                       ? spv::ExecutionMode::VertexOrderCcw
                                       : spv::ExecutionMode::VertexOrderCw);
        break;
    }
    case SwStage::Fragment: {
        execution_model = spv::ExecutionModel::Fragment;
        if (ctx.profile.lower_left_origin_mode) {
            ctx.AddExecutionMode(main, spv::ExecutionMode::OriginLowerLeft);
        } else {
            ctx.AddExecutionMode(main, spv::ExecutionMode::OriginUpperLeft);
        }
        if (info.has_discard) {
            ctx.AddCapability(spv::Capability::DemoteToHelperInvocation);
        }
        const bool stores_depth = info.stores.Get(IR::Attribute::Depth);
        if (stores_depth) {
            ctx.AddExecutionMode(main, spv::ExecutionMode::DepthReplacing);
        }
        if (runtime_info.hw.fs.depth_before_shader) {
            ctx.AddExecutionMode(main, spv::ExecutionMode::EarlyFragmentTests);
            ASSERT_MSG(!stores_depth, "DEPTH_BEFORE_SHADER enabled with depth exporting shader");
        }
        break;
    }
    case SwStage::Geometry:
        execution_model = spv::ExecutionModel::Geometry;
        ctx.AddExecutionMode(main, GetInputPrimitiveType(ctx.runtime_info.hw.gs.in_primitive));
        ctx.AddExecutionMode(main, GetOutputPrimitiveType(ctx.runtime_info.hw.gs.out_primitive[0]));
        ctx.AddExecutionMode(main, spv::ExecutionMode::OutputVertices,
                             ctx.runtime_info.hw.gs.output_vertices);
        ctx.AddExecutionMode(main, spv::ExecutionMode::Invocations,
                             ctx.runtime_info.hw.gs.num_invocations);
        break;
    default:
        UNREACHABLE_MSG("Stage {}", u32(info.hw_stage));
    }
    ctx.AddEntryPoint(execution_model, main, "main", interfaces);
}

void SetupDenormFlushMode(EmitContext& ctx, const Profile& profile, const RuntimeInfo& runtime_info,
                          Id main_func) {
    const auto fp32_denorm_mode = runtime_info.props.fp_denorm_mode32;
    if (fp32_denorm_mode == AmdGpu::FpDenormMode::InOutFlush) {
        if (profile.support_fp32_denorm_flush) {
            ctx.AddCapability(spv::Capability::DenormFlushToZero);
            ctx.AddExecutionMode(main_func, spv::ExecutionMode::DenormFlushToZero, 32U);
        } else {
            static std::once_flag logged;
            std::call_once(logged, [] {
                LOG_WARNING(Render_Vulkan, "Float32 denorm flushing is not supported by the GPU");
            });
        }
    } else {
        LOG_WARNING(Render_Vulkan, "Unknown FP denorm mode {}", u32(fp32_denorm_mode));
    }

    if (!ctx.info.uses_fp16 && !ctx.info.uses_fp64) {
        return;
    }

    const auto fp16_64_denorm_mode = runtime_info.props.fp_denorm_mode16_64;
    const auto same_denorm_mode = fp16_64_denorm_mode == fp32_denorm_mode;
    if (!same_denorm_mode && !profile.supports_denorm_behavior_independence) {
        static std::once_flag logged;
        std::call_once(logged, [] {
            LOG_WARNING(Render_Vulkan, "Float32 and Float16/64 denorm modes are different but the "
                                       "GPU does not support that");
        });
        return;
    }

    if (fp16_64_denorm_mode == AmdGpu::FpDenormMode::InOutFlush) {
        if (profile.support_fp16_denorm_flush) {
            ctx.AddCapability(spv::Capability::DenormFlushToZero);
            ctx.AddExecutionMode(main_func, spv::ExecutionMode::DenormFlushToZero, 16U);
        } else {
            static std::once_flag logged;
            std::call_once(logged, [] {
                LOG_WARNING(Render_Vulkan, "Float16 denorm flushing is not supported by the GPU");
            });
        }
        if (profile.support_fp64_denorm_flush) {
            ctx.AddCapability(spv::Capability::DenormFlushToZero);
            ctx.AddExecutionMode(main_func, spv::ExecutionMode::DenormFlushToZero, 64U);
        } else {
            static std::once_flag logged;
            std::call_once(logged, [] {
                LOG_WARNING(Render_Vulkan, "Float64 denorm flushing is not supported by the GPU");
            });
        }
    } else if (fp16_64_denorm_mode == AmdGpu::FpDenormMode::InOutAllow) {
        if (profile.support_fp16_denorm_preserve) {
            ctx.AddCapability(spv::Capability::DenormPreserve);
            ctx.AddExecutionMode(main_func, spv::ExecutionMode::DenormPreserve, 16U);
        } else {
            static std::once_flag logged;
            std::call_once(logged, [] {
                LOG_WARNING(Render_Vulkan, "Float16 denorm preserving is not supported by the GPU");
            });
        }
        if (profile.support_fp64_denorm_preserve) {
            ctx.AddCapability(spv::Capability::DenormPreserve);
            ctx.AddExecutionMode(main_func, spv::ExecutionMode::DenormPreserve, 64U);
        } else {
            static std::once_flag logged;
            std::call_once(logged, [] {
                LOG_WARNING(Render_Vulkan, "Float64 denorm preserving is not supported by the GPU");
            });
        }
    } else {
        LOG_WARNING(Render_Vulkan, "Unknown Float16/64 denorm mode {}", u32(fp16_64_denorm_mode));
    }
}

void SetupRoundingMode(EmitContext& ctx, const Profile& profile, const RuntimeInfo& runtime_info,
                       Id main_func) {
    const auto fp_round_mode = runtime_info.props.fp_round_mode32;
    if (fp_round_mode == AmdGpu::FpRoundMode::ToZero) {
        if (profile.support_fp32_round_to_zero) {
            ctx.AddCapability(spv::Capability::RoundingModeRTZ);
            ctx.AddExecutionMode(main_func, spv::ExecutionMode::RoundingModeRTZ, 32U);
        } else {
            static std::once_flag logged;
            std::call_once(logged, [] {
                LOG_WARNING(Render_Vulkan, "Float32 rounding to zero is not supported by the GPU");
            });
        }
    } else if (fp_round_mode != AmdGpu::FpRoundMode::NearestEven) {
        LOG_WARNING(Render_Vulkan, "Unimplemented FP rounding mode {}",
                    magic_enum::enum_name(fp_round_mode));
    }

    if (ctx.info.uses_fp16 || ctx.info.uses_fp64) {
        const auto fp16_64_round_mode = runtime_info.props.fp_round_mode16_64;
        const auto same_round_mode = fp16_64_round_mode == fp_round_mode;
        if (!same_round_mode && !profile.supports_rounding_mode_independence) {
            static std::once_flag logged;
            std::call_once(logged, [] {
                LOG_WARNING(Render_Vulkan, "Float32 and Float16/64 rounding modes are different "
                                           "but the GPU does not support that");
            });
            return;
        }

        if (fp16_64_round_mode == AmdGpu::FpRoundMode::ToZero) {
            if (ctx.info.uses_fp16) {
                if (profile.support_fp16_round_to_zero) {
                    ctx.AddCapability(spv::Capability::RoundingModeRTZ);
                    ctx.AddExecutionMode(main_func, spv::ExecutionMode::RoundingModeRTZ, 16U);
                } else {
                    static std::once_flag logged;
                    std::call_once(logged, [] {
                        LOG_WARNING(Render_Vulkan,
                                    "Float16 rounding to zero is not supported by the GPU");
                    });
                }
            }
            if (ctx.info.uses_fp64) {
                if (profile.support_fp64_round_to_zero) {
                    ctx.AddCapability(spv::Capability::RoundingModeRTZ);
                    ctx.AddExecutionMode(main_func, spv::ExecutionMode::RoundingModeRTZ, 64U);
                } else {
                    static std::once_flag logged;
                    std::call_once(logged, [] {
                        LOG_WARNING(Render_Vulkan,
                                    "Float64 rounding to zero is not supported by the GPU");
                    });
                }
            }
        } else if (fp16_64_round_mode != AmdGpu::FpRoundMode::NearestEven) {
            LOG_WARNING(Render_Vulkan, "Unknown Float16/64 rounding mode {}",
                        u32(fp16_64_round_mode));
        }
    }
}

void SetupInfNanPreserveMode(EmitContext& ctx, const Profile& profile,
                             const RuntimeInfo& runtime_info, Id main_func) {
    if (profile.fast_shader_math) {
        return;
    }
    if (profile.support_fp16_signed_zero_inf_nan_preserve ||
        profile.support_fp32_signed_zero_inf_nan_preserve ||
        profile.support_fp64_signed_zero_inf_nan_preserve) {
        ctx.AddCapability(spv::Capability::SignedZeroInfNanPreserve);
    }

    if (profile.support_fp32_signed_zero_inf_nan_preserve) {
        ctx.AddExecutionMode(main_func, spv::ExecutionMode::SignedZeroInfNanPreserve, 32U);
    } else {
        static std::once_flag logged;
        std::call_once(logged, [] {
            LOG_WARNING(Render_Vulkan,
                        "Float32 signed zero/inf/nan preserve mode is not supported by the GPU");
        });
    }
    if (ctx.info.uses_fp16) {
        if (profile.support_fp16_signed_zero_inf_nan_preserve) {
            ctx.AddExecutionMode(main_func, spv::ExecutionMode::SignedZeroInfNanPreserve, 16U);
        } else {
            static std::once_flag logged;
            std::call_once(logged, [] {
                LOG_WARNING(
                    Render_Vulkan,
                    "Float16 signed zero/inf/nan preserve mode is not supported by the GPU");
            });
        }
    }
    if (ctx.info.uses_fp64) {
        if (profile.support_fp64_signed_zero_inf_nan_preserve) {
            ctx.AddExecutionMode(main_func, spv::ExecutionMode::SignedZeroInfNanPreserve, 64U);
        } else {
            static std::once_flag logged;
            std::call_once(logged, [] {
                LOG_WARNING(
                    Render_Vulkan,
                    "Float64 signed zero/inf/nan preserve mode is not supported by the GPU");
            });
        }
    }
}

void SetupFloatMode(EmitContext& ctx, const Profile& profile, const RuntimeInfo& runtime_info,
                    Id main_func) {
    ctx.AddExtension("SPV_KHR_float_controls");
    SetupDenormFlushMode(ctx, profile, runtime_info, main_func);
    SetupRoundingMode(ctx, profile, runtime_info, main_func);
    SetupInfNanPreserveMode(ctx, profile, runtime_info, main_func);
}

void PatchPhiNodes(const IR::Program& program, EmitContext& ctx) {
    auto inst{program.blocks.front()->begin()};
    size_t block_index{0};
    ctx.PatchDeferredPhi([&](u32 phi_arg, Id first_parent) {
        if (phi_arg == 0) {
            ++inst;
            while (inst == program.blocks[block_index]->end() ||
                   inst->GetOpcode() != IR::Opcode::Phi) {
                ++block_index;
                inst = program.blocks[block_index]->begin();
            }
        }
        ASSERT(inst != program.blocks[block_index]->end());
        const Id arg = ctx.Def(inst->Arg(phi_arg));
        const Id parent = ctx.first_to_last_label_map[first_parent.value];
        return std::make_pair(arg, parent);
    });
}
} // Anonymous namespace

std::vector<u32> EmitSPIRV(const Profile& profile, const RuntimeInfo& runtime_info,
                           const IR::Program& program, Bindings& binding) {
    EmitContext ctx{profile, runtime_info, program.info, binding};
    const Id main{DefineMain(ctx, program)};
    DefineEntryPoint(program.info, runtime_info, ctx, main);
    SetupCapabilities(program.info, profile, runtime_info, ctx);
    if (program.masked_fragment_lds && profile.supports_fragment_quad_control &&
        profile.supported_spirv >= 0x00010300) {
        // Registry enumerants are stable; keep building with older bundled
        // SPIR-V headers that may not yet define the KHR enum names.
        constexpr auto quad_control = static_cast<spv::Capability>(5087);
        constexpr auto quad_derivatives = static_cast<spv::ExecutionMode>(5088);
        constexpr auto full_quads = static_cast<spv::ExecutionMode>(5089);
        constexpr auto maximal_reconvergence = static_cast<spv::ExecutionMode>(6023);
        ctx.AddExtension("SPV_KHR_maximal_reconvergence");
        ctx.AddExtension("SPV_KHR_quad_control");
        ctx.AddCapability(quad_control);
        ctx.AddExecutionMode(main, maximal_reconvergence);
        ctx.AddExecutionMode(main, quad_derivatives);
        ctx.AddExecutionMode(main, full_quads);
    }
    SetupFloatMode(ctx, profile, runtime_info, main);
    if (!program.masked_wave64 && !program.masked_fragment_lds) {
        PatchPhiNodes(program, ctx);
    }
    return ctx.Assemble();
}

Id EmitPhi(EmitContext& ctx, IR::Inst* inst) {
    const size_t num_args{inst->NumArgs()};
    boost::container::small_vector<Id, 32> blocks;
    blocks.reserve(num_args);
    for (size_t index = 0; index < num_args; ++index) {
        blocks.push_back(inst->PhiBlock(index)->Definition<Id>());
    }
    // The type of a phi instruction is stored in its flags
    const Id result_type{TypeId(ctx, inst->Flags<IR::Type>())};
    return ctx.DeferredOpPhi(result_type, std::span(blocks.data(), blocks.size()));
}

void EmitVoid(EmitContext&) {}

void EmitKeepAlive(EmitContext&) {}

Id EmitConditionRef(EmitContext& ctx, const IR::Value& value) {
    const Id id{ctx.Def(value)};
    ASSERT_MSG(Sirit::ValidId(id), "Forward identity declaration");
    return id;
}

Id EmitGetPcLo(EmitContext& ctx, const IR::Value& value) {
    const Id id{ctx.Def(value)};
    ASSERT_MSG(Sirit::ValidId(id), "Forward identity declaration");
    return id;
}

void EmitGetScc(EmitContext& ctx) {
    UNREACHABLE_MSG("Unreachable instruction");
}

void EmitGetExec(EmitContext& ctx) {
    UNREACHABLE_MSG("Unreachable instruction");
}

void EmitGetVcc(EmitContext& ctx) {
    UNREACHABLE_MSG("Unreachable instruction");
}

void EmitGetVccLo(EmitContext& ctx) {
    UNREACHABLE_MSG("Unreachable instruction");
}

void EmitGetVccHi(EmitContext& ctx) {
    UNREACHABLE_MSG("Unreachable instruction");
}

void EmitGetM0(EmitContext& ctx) {
    UNREACHABLE_MSG("Unreachable instruction");
}

void EmitSetScc(EmitContext& ctx) {
    UNREACHABLE_MSG("Unreachable instruction");
}

void EmitSetExec(EmitContext& ctx) {
    UNREACHABLE_MSG("Unreachable instruction");
}

void EmitSetVcc(EmitContext& ctx) {
    UNREACHABLE_MSG("Unreachable instruction");
}

void EmitSetVccLo(EmitContext& ctx) {
    UNREACHABLE_MSG("Unreachable instruction");
}

void EmitSetVccHi(EmitContext& ctx) {
    UNREACHABLE_MSG("Unreachable instruction");
}

void EmitSetM0(EmitContext& ctx) {
    UNREACHABLE_MSG("Unreachable instruction");
}

} // namespace Shader::Backend::SPIRV
