// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <unordered_map>

#include "common/logging/classes.h"
#include "shader_recompiler/frontend/control_flow_graph.h"
#include "shader_recompiler/frontend/decode.h"
#include "shader_recompiler/frontend/structured_control_flow.h"
#include "shader_recompiler/frontend/translate/translate.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
#include "shader_recompiler/ir/post_order.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"

namespace Shader {

IR::BlockList GenerateBlocks(const IR::AbstractSyntaxList& syntax_list) {
    size_t num_syntax_blocks{};
    for (const auto& [_, type] : syntax_list) {
        if (type == IR::AbstractSyntaxNode::Type::Block) {
            ++num_syntax_blocks;
        }
    }
    IR::BlockList blocks{};
    blocks.reserve(num_syntax_blocks);
    for (const auto& [data, type] : syntax_list) {
        if (type == IR::AbstractSyntaxNode::Type::Block) {
            blocks.push_back(data.block);
        }
    }
    return blocks;
}

void EmitControlFlowGraph(IR::Program& program, Pools& pools, Gcn::CFG& cfg,
                          RuntimeInfo& runtime_info, const Profile& profile) {
    Gcn::Translator translator{program.info, runtime_info, profile};
    for (auto& block : cfg) {
        const u32 start = block.begin_index;
        const u32 size = block.end_index - start + 1;
        auto* ir_block = pools.block_pool.Create(pools.inst_pool);
        ir_block->cfg_block = &block;
        block.ir_block = ir_block;
        translator.Translate(ir_block, block.begin, block.cond,
                             std::span{program.ins_list}.subspan(start, size));
        if (program.info.translation_failed) {
            return;
        }
        program.blocks.push_back(ir_block);
    }
    translator.EmitPrologue(program.blocks.front());
    if (program.info.translation_failed) {
        return;
    }
    for (auto& block : cfg) {
        auto* ir_block = block.ir_block;
        if (block.branch_true) {
            auto* true_block = block.branch_true->ir_block;
            ir_block->AddBranch(true_block);
        }
        if (block.branch_false) {
            auto* false_block = block.branch_false->ir_block;
            ir_block->AddBranch(false_block);
        }
    }
    translator.ValidateLdsAccesses(program.blocks);
    if (program.info.translation_failed) {
        return;
    }
    program.post_order_blocks = Shader::IR::PostOrder(program.blocks.front());
}

IR::Program CloneProgram(const IR::Program& program, Pools& pools) {
    IR::Program new_program{program.info};
    new_program.ins_list = program.ins_list;
    new_program.next_reg_index = program.next_reg_index;

    std::unordered_map<const IR::Block*, IR::Block*> block_map;
    new_program.blocks.reserve(program.blocks.size());
    for (const auto* block : program.blocks) {
        auto* new_block = pools.block_pool.Create(pools.inst_pool);
        new_block->cfg_block = block->cfg_block;
        new_block->SetDefinition(block->Definition<u32>());
        new_block->po_index = block->po_index;
        block_map[block] = new_block;
        new_program.blocks.push_back(new_block);
    }

    for (const auto* block : program.blocks) {
        auto* new_block = block_map[block];
        new_block->imm_predecessors.reserve(block->imm_predecessors.size());
        for (const auto* pred : block->imm_predecessors) {
            new_block->imm_predecessors.push_back(block_map[pred]);
        }
        new_block->imm_successors.reserve(block->imm_successors.size());
        for (const auto* succ : block->imm_successors) {
            new_block->imm_successors.push_back(block_map[succ]);
        }
    }

    new_program.post_order_blocks.reserve(program.post_order_blocks.size());
    for (const auto* block : program.post_order_blocks) {
        new_program.post_order_blocks.push_back(block_map[block]);
    }

    std::unordered_map<const IR::Inst*, IR::Inst*> inst_map;
    for (const auto* block : program.blocks) {
        auto* new_block = block_map[block];
        for (const auto& inst : block->Instructions()) {
            ASSERT_MSG(inst.GetOpcode() != IR::Opcode::Phi, "Cloning phi node");
            auto* new_inst = pools.inst_pool.Create(inst.GetOpcode(), inst.Flags<u32>());
            new_inst->SetFlags(inst.Flags<u64>());
            new_inst->SetParent(new_block);
            new_inst->SetDefinition(inst.Definition<u32>());
            new_inst->SetRegTag(inst.GetRegTag());
            inst_map[&inst] = new_inst;
            new_block->Instructions().push_back(*new_inst);
        }
    }

    for (const auto* block : program.blocks) {
        auto* new_block = block_map[block];
        for (const auto& inst : block->Instructions()) {
            auto* new_inst = inst_map[&inst];
            const size_t num_args = inst.NumArgs();
            for (size_t i = 0; i < num_args; ++i) {
                const auto& arg = inst.Arg(i);
                if (const auto* arg_inst = arg.TryInst()) {
                    auto it = inst_map.find(arg_inst);
                    ASSERT_MSG(it != inst_map.end(), "Argument instruction not found in clone map");
                    new_inst->SetArg(i, IR::Value{it->second});
                } else {
                    new_inst->SetArg(i, arg);
                }
            }
        }
        if (const auto* cond_inst = block->branch_cond.TryInst()) {
            auto it = inst_map.find(cond_inst);
            ASSERT_MSG(it != inst_map.end(), "Branch condition instruction not found in clone map");
            new_block->branch_cond = IR::U1{IR::Value{it->second}};
        } else {
            new_block->branch_cond = block->branch_cond;
        }
    }

    return new_program;
}

static bool IsUniformExpression(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::IAdd32:
    case IR::Opcode::ISub32:
    case IR::Opcode::IMul32:
    case IR::Opcode::IAdd64:
    case IR::Opcode::ISub64:
    case IR::Opcode::IMul64:
    case IR::Opcode::BitwiseAnd32:
    case IR::Opcode::BitwiseOr32:
    case IR::Opcode::BitwiseXor32:
    case IR::Opcode::BitwiseNot32:
    case IR::Opcode::ShiftLeftLogical32:
    case IR::Opcode::ShiftRightLogical32:
    case IR::Opcode::ShiftRightArithmetic32:
    case IR::Opcode::BitFieldInsert32:
    case IR::Opcode::BitFieldUExtract:
    case IR::Opcode::BitFieldSExtract:
    case IR::Opcode::BitCastU32F32:
    case IR::Opcode::BitCastF32U32:
    case IR::Opcode::CompositeConstructU32x2:
    case IR::Opcode::CompositeConstructU32x3:
    case IR::Opcode::CompositeConstructU32x4:
    case IR::Opcode::CompositeExtractU32x2:
    case IR::Opcode::CompositeExtractU32x3:
    case IR::Opcode::CompositeExtractU32x4:
    case IR::Opcode::ConvertU32U16:
    case IR::Opcode::ConvertU16U32:
    case IR::Opcode::ConvertU64U32:
    case IR::Opcode::IEqual32:
    case IR::Opcode::INotEqual32:
    case IR::Opcode::LogicalAnd:
    case IR::Opcode::LogicalOr:
    case IR::Opcode::LogicalNot:
    case IR::Opcode::SelectU32:
    case IR::Opcode::ReadFirstLane:
        return true;
    default:
        return false;
    }
}

static void LowerUniformLaneReads(IR::Program& program) {
    std::unordered_map<const IR::Inst*, bool> uniform;
    const auto prove = [&](auto&& self, IR::Value value, u32 budget) -> bool {
        const auto* inst = value.TryInst();
        if (!inst)
            return !value.IsEmpty();
        if (const auto found = uniform.find(inst); found != uniform.end())
            return found->second;
        if (!budget)
            return false;

        const auto op = inst->GetOpcode();
        bool result = op == IR::Opcode::GetUserData;
        if (op == IR::Opcode::GetAttributeU32) {
            const auto attr = inst->Arg(0).Attribute();
            result = (attr == IR::Attribute::BaseVertex || attr == IR::Attribute::BaseInstance ||
                      (program.info.hw_stage == HwStage::Compute &&
                       (attr == IR::Attribute::WorkgroupId || attr == IR::Attribute::WorkgroupIndex))) &&
                     self(self, inst->Arg(1), budget - 1);
        } else if (IsUniformExpression(op)) {
            result = true;
            for (std::size_t arg = 0; arg < inst->NumArgs(); ++arg)
                result = result && self(self, inst->Arg(arg), budget - 1);
        }
        uniform.emplace(inst, result);
        return result;
    };

    for (auto* block : program.blocks) {
        for (auto& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::ReadFirstLane && prove(prove, inst.Arg(0), 128))
                inst.ReplaceUsesWith(inst.Arg(0));
        }
    }
}

static bool CheckNativeWaveOperations(const IR::Program& program, const Profile& profile) {
    if (profile.subgroup_size == 64) {
        return true;
    }
    for (const auto* block : program.blocks) {
        for (const auto& inst : block->Instructions()) {
            switch (const auto opcode = inst.GetOpcode()) {
            case IR::Opcode::Ballot:
            case IR::Opcode::BallotFindLsb:
            case IR::Opcode::InverseBallot:
            case IR::Opcode::GroupAny:
            case IR::Opcode::QuadBroadcast:
                if (program.info.hw_stage != HwStage::Compute) {
                    LOG_ERROR(Render_Recompiler,
                              "{} shader {:#x}: {} requires guest Wave64 execution",
                              program.info.hw_stage, program.info.pgm_hash, opcode);
                    return false;
                }
                [[fallthrough]];
            case IR::Opcode::GetAttributeU32:
                if (opcode == IR::Opcode::GetAttributeU32 &&
                    inst.Arg(0).Attribute() != IR::Attribute::SubgroupLtMask) {
                    break;
                }
                [[fallthrough]];
            case IR::Opcode::ReadFirstLane:
            case IR::Opcode::ReadLane:
            case IR::Opcode::WriteLane:
            case IR::Opcode::Shuffle:
            case IR::Opcode::ShuffleXor:
            case IR::Opcode::LaneId:
            case IR::Opcode::WaveId:
            case IR::Opcode::SubgroupId:
            case IR::Opcode::MaskedBitCount32:
                LOG_ERROR(Render_Recompiler, "{} shader {:#x}: {} requires guest Wave64 lowering",
                          program.info.hw_stage, program.info.pgm_hash, opcode);
                return false;
            default:
                break;
            }
        }
    }
    return true;
}

IR::Program TranslateProgram(const std::span<const u32>& code, Pools& pools, Info& info,
                             RuntimeInfo& runtime_info, const Profile& profile) {
    if (code.empty()) {
        LOG_ERROR(Render_Recompiler, "Cannot translate an empty shader program");
        info.translation_failed = true;
        info.requires_virtual_execution = true;
        return IR::Program{info};
    }

    // Ensure first instruction is expected.
    constexpr u32 token_mov_vcchi = 0xBEEB03FF;
    if (code[0] != token_mov_vcchi) {
        LOG_WARNING(Render_Recompiler, "First instruction is not s_mov_b32 vcc_hi, #imm");
    }

    Gcn::GcnCodeSlice slice(code.data(), code.data() + code.size());
    Gcn::GcnDecodeContext decoder;

    // Decode and save instructions
    IR::Program program{info};
    program.ins_list.reserve(code.size());
    while (!slice.atEnd()) {
        program.ins_list.emplace_back(decoder.decodeInstruction(slice));
    }

    // Clear any previous pooled data.
    pools.ReleaseContents();

    // Create control flow graph
    Common::ObjectPool<Gcn::Block> gcn_block_pool{64};
    Gcn::CFG cfg{gcn_block_pool, program.ins_list};
    if (!cfg.Valid()) {
        LOG_ERROR(Render_Recompiler,
                  "Shader {:#x}: invalid control-flow graph; using virtual execution", info.pgm_hash);
        info.translation_failed = true;
        info.requires_virtual_execution = true;
        return program;
    }
    EmitControlFlowGraph(program, pools, cfg, runtime_info, profile);
    if (info.translation_failed) {
        return program;
    }

    // On NVIDIA GPUs HW interpolation of clip distance values seems broken, and we need to emulate
    // it with expensive discard in PS.
    Shader::InjectClipDistanceAttributes(program, runtime_info);

    // Run optimization passes on unstructured graph
    if (!profile.support_float64 && profile.fast_shader_math) {
        Shader::Optimization::LowerFp64ToFp32(program);
    }
    if (info.has_movrel) {
        Pools temp_pools;
        IR::Program temp_program = CloneProgram(program, temp_pools);
        Shader::Optimization::SsaRewritePass(temp_program);
        Shader::Optimization::ConstantPropagationPass(temp_program.post_order_blocks);

        const auto movrel_bounds =
            Shader::Optimization::AnalyzeMovRelBounds(temp_program, runtime_info);

        Shader::Optimization::LowerMovRelPass(program, runtime_info, movrel_bounds);
    }
    Shader::Optimization::SsaRewritePass(program);
    Shader::Optimization::ConstantPropagationPass(program.post_order_blocks);
    Shader::Optimization::ReadLaneEliminationPass(program);
    if (info.sw_stage == SwStage::TessellationControl) {
        Shader::Optimization::TessellationPreprocess(program, runtime_info);
        Shader::Optimization::HullShaderTransform(program, runtime_info);
    } else if (info.sw_stage == SwStage::TessellationEval) {
        Shader::Optimization::TessellationPreprocess(program, runtime_info);
        Shader::Optimization::DomainShaderTransform(program, runtime_info);
    }
    Shader::Optimization::RingAccessElimination(program, runtime_info);
    Shader::IR::DumpProgram(program, info, "pre-res-discover.");
    auto resources = Shader::Optimization::ResourceDiscoverPass(program, profile);
    Shader::Optimization::FlattenExtendedUserdataPass(program);
    Shader::IR::DumpProgram(program, info, "pre-res-patch.");
    Shader::Optimization::ResourcePatchingPass(program.info, resources, profile);
    if (info.translation_failed)
        return program;
    Shader::Optimization::LowerBufferFormatToRaw(program);
    Shader::Optimization::SharedMemorySimplifyPass(program, profile);
    Shader::Optimization::SharedMemoryToStoragePass(program, runtime_info, profile);
    Shader::Optimization::LowerUserClipPlanes(program, runtime_info);
    Shader::Optimization::PhiSimplificationPass(program);
    Shader::Optimization::InverseBallotEliminationPass(program);
    Shader::IR::DumpProgram(program, info, "pre-lower-phi.");

    // Prepare for structurization by clearing flow graph and lowering phis
    for (auto* ir_block : program.blocks) {
        ir_block->imm_predecessors.clear();
        ir_block->imm_successors.clear();
        ir_block->ssa_state.Reset();
    }
    Shader::Optimization::LowerPhisToRegsPass(program);

    // Structurize control flow graph and create program.
    program.syntax_list = Shader::Gcn::BuildASL(pools, cfg, info);
    program.blocks = GenerateBlocks(program.syntax_list);
    program.post_order_blocks = Shader::IR::PostOrder(program.syntax_list.front().data.block);

    // Run optimization passes on structured graph
    Shader::Optimization::SsaRepairPass(program);
    Shader::Optimization::SsaRewritePass(program);
    Shader::Optimization::SharedMemoryBarrierPass(program, runtime_info, profile);
    Shader::Optimization::DeadCodeEliminationPass(program);
    Shader::Optimization::LowerWave64BallotPass(program, runtime_info, profile);
    Shader::Optimization::LowerHardwareIntrinsics(program);
    Shader::Optimization::ConstantPropagationPass(program.post_order_blocks);
    if (profile.subgroup_size != 64)
        LowerUniformLaneReads(program);
    Shader::Optimization::DeadCodeEliminationPass(program);
    if (!CheckNativeWaveOperations(program, profile)) {
        info.translation_failed = true;
        info.requires_virtual_execution = true;
        return program;
    }
    Shader::Optimization::CollectShaderInfoPass(program, profile);
    if (info.uses_buffer_int64_atomics && !profile.supports_buffer_int64_atomics) {
        LOG_ERROR(Render_Recompiler,
                  "{} shader {:#x} requires unsupported 64-bit buffer atomics",
                  info.hw_stage, info.pgm_hash);
        info.translation_failed = true;
        info.requires_virtual_execution = true;
        return program;
    }
    if (info.uses_shared_int64_atomics && !profile.supports_shared_int64_atomics) {
        LOG_ERROR(Render_Recompiler,
                  "{} shader {:#x} requires unsupported 64-bit shared atomics",
                  info.hw_stage, info.pgm_hash);
        info.translation_failed = true;
        info.requires_virtual_execution = true;
        return program;
    }
    if (info.stores.Get(IR::Attribute::StencilRef) &&
        !profile.supports_shader_stencil_export) {
        LOG_ERROR(Render_Recompiler,
                  "{} shader {:#x} requires unsupported stencil export", info.hw_stage,
                  info.pgm_hash);
        info.translation_failed = true;
        info.requires_virtual_execution = true;
        return program;
    }
    if ((info.sw_stage == SwStage::TessellationControl ||
         info.sw_stage == SwStage::TessellationEval) &&
        runtime_info.sw.tes.tess_partitioning == AmdGpu::TessellationPartitioning::Pow2) {
        LOG_ERROR(Render_Recompiler,
                  "{} shader {:#x} requires virtual Pow2 tessellation partitioning",
                  info.hw_stage, info.pgm_hash);
        info.translation_failed = true;
        info.requires_virtual_execution = true;
        return program;
    }
    if (info.uses_fp64 && !profile.support_float64) {
        LOG_ERROR(Render_Recompiler, "{} shader {:#x} requires native binary64 support",
                  info.hw_stage, info.pgm_hash);
        info.translation_failed = true;
        info.requires_virtual_execution = true;
        return program;
    }
    Shader::IR::DumpProgram(program, info);

    return program;
}

} // namespace Shader
