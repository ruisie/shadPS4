// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <unordered_map>
#include <vector>

#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/passes/expression_elimination.h"
#include "shader_recompiler/ir/program.h"

namespace Shader::Optimization {

static void FoldCompositeConstruct(IR::Inst& inst, IR::Opcode extract) {
    IR::Value result{};
    for (size_t i = 0; i < inst.NumArgs(); ++i) {
        const IR::Value value{inst.Arg(i)};
        if (value.IsImmediate()) {
            return;
        }
        IR::Inst* const inst = value.Inst();
        if (inst->GetOpcode() != extract || inst->Arg(1).U32() != i) {
            return;
        }

        if (result.IsEmpty()) {
            result = inst->Arg(0);
        } else if (result != inst->Arg(0)) {
            return;
        }
    }
    inst.ReplaceUsesWithAndRemove(result);
}

static void FoldInverseFunc(IR::Inst& inst, IR::Opcode reverse) {
    const IR::Value value{inst.Arg(0)};
    if (value.IsImmediate()) {
        return;
    }
    IR::Inst* const arg_inst{value.Inst()};
    if (arg_inst->GetOpcode() == reverse) {
        inst.ReplaceUsesWithAndRemove(arg_inst->Arg(0));
        return;
    }
}

static void TrySimplifyInst(IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::PackUint2x32:
        return FoldInverseFunc(inst, IR::Opcode::UnpackUint2x32);
    case IR::Opcode::CompositeConstructU32x2:
        return FoldCompositeConstruct(inst, IR::Opcode::CompositeExtractU32x2);
    case IR::Opcode::CompositeConstructU32x3:
        return FoldCompositeConstruct(inst, IR::Opcode::CompositeExtractU32x3);
    case IR::Opcode::CompositeConstructU32x4:
        return FoldCompositeConstruct(inst, IR::Opcode::CompositeExtractU32x4);
    default:
        break;
    }
}

// Recognize the exact nibble expansion emitted by S_WQM_B64. WQM of a
// ballot, followed by extraction of the current lane, depends on only
// four lanes. Keeping this in predicate form avoids a wave-wide ballot
// on graphics devices which expose only 32 physical lanes.
static bool MatchFourShifts(IR::Value value, IR::Opcode shift, IR::Value& base,
                            u32& seen, u32 depth = 0) {
    if (value.IsEmpty() || depth > 4) {
        return false;
    }
    const auto* inst = value.TryInst();
    if (inst && inst->GetOpcode() == IR::Opcode::BitwiseOr64) {
        return MatchFourShifts(inst->Arg(0), shift, base, seen, depth + 1) &&
               MatchFourShifts(inst->Arg(1), shift, base, seen, depth + 1);
    }
    u32 amount = 0;
    if (inst && inst->GetOpcode() == shift) {
        const auto index = inst->Arg(1);
        if (!index.IsImmediate()) {
            return false;
        }
        if (index.Type() == IR::Type::U32) {
            amount = index.U32();
        } else if (index.Type() == IR::Type::U64 && index.U64() <= 3) {
            amount = static_cast<u32>(index.U64());
        } else {
            return false;
        }
        value = inst->Arg(0);
    }
    if (amount >= 4 || (seen & (1u << amount)) != 0) {
        return false;
    }
    if (base.IsEmpty()) {
        base = value;
    } else if (base != value) {
        return false;
    }
    seen |= 1u << amount;
    return true;
}

static IR::Value MatchWholeQuadBallot(IR::Value expanded) {
    IR::Value low{};
    u32 seen = 0;
    if (!MatchFourShifts(expanded, IR::Opcode::ShiftLeftLogical64, low, seen) || seen != 15) {
        return {};
    }
    const auto* masked = low.TryInst();
    if (!masked || masked->GetOpcode() != IR::Opcode::BitwiseAnd64) {
        return {};
    }
    IR::Value collapsed{};
    for (u32 i = 0; i < 2; ++i) {
        const auto arg = masked->Arg(i);
        if (arg.IsImmediate() && arg.Type() == IR::Type::U64 &&
            arg.U64() == 0x1111111111111111ULL) {
            collapsed = masked->Arg(1 - i);
            break;
        }
    }
    IR::Value ballot{};
    seen = 0;
    if (!MatchFourShifts(collapsed, IR::Opcode::ShiftRightLogical64, ballot, seen) || seen != 15) {
        return {};
    }
    const auto* source = ballot.TryInst();
    if (!source || source->GetOpcode() != IR::Opcode::Ballot) {
        return {};
    }
    return source->Arg(0);
}

static IR::Value EmitWholeQuadPredicate(IR::Inst& expanded, const IR::U1& predicate) {
    auto* block = expanded.GetParent();
    auto point = IR::Block::InstructionList::s_iterator_to(expanded);
    IR::IREmitter ir{*block, point};
    const IR::U32 bit{ir.Select(predicate, ir.Imm32(1), ir.Imm32(0))};
    IR::U32 mask = ir.Imm32(0);
    for (u32 lane = 0; lane < 4; ++lane) {
        mask = ir.BitwiseOr(mask, ir.QuadBroadcast(bit, ir.Imm32(lane)));
    }
    return ir.INotEqual(mask, ir.Imm32(0));
}

void InverseBallotEliminationPass(IR::Program& program) {
    std::vector<IR::Inst*> worklist;
    for (IR::Block* const block : program.blocks) {
        RunLocalCSE(block);
        for (IR::Inst& inst : block->Instructions()) {
            TrySimplifyInst(inst);
            if (inst.GetOpcode() != IR::Opcode::InverseBallot) {
                continue;
            }
            worklist.push_back(&inst);
        }
    }
    std::unordered_map<IR::Inst*, IR::Value> inst_map;
    while (!worklist.empty()) {
        IR::Inst* const inst = worklist.back();
        worklist.pop_back();

        if (inst->GetOpcode() == IR::Opcode::Void) {
            continue;
        }

        IR::Value value{inst->Arg(0)};
        if (value.IsImmediate()) {
            if (value.U64() == 0ull) {
                inst->ReplaceUsesWithAndRemove(IR::Value{false});
            } else if (value.U64() == std::numeric_limits<u64>::max()) {
                inst->ReplaceUsesWithAndRemove(IR::Value{true});
            } else {
                LOG_WARNING(Render_Recompiler,
                            "Unhandled immediate argument {:#x} for InverseBallot", value.U64());
            }
            continue;
        }

        IR::Inst* const prod = value.Inst();
        if (prod->GetOpcode() == IR::Opcode::Ballot) {
            inst->ReplaceUsesWithAndRemove(prod->Arg(0));
            continue;
        }

        if (program.info.hw_stage == HwStage::Fragment) {
            const auto predicate = MatchWholeQuadBallot(value);
            if (!predicate.IsEmpty()) {
                const auto [it, inserted] = inst_map.try_emplace(prod);
                if (inserted) {
                    it->second = EmitWholeQuadPredicate(*prod, IR::U1{predicate});
                }
                inst->ReplaceUsesWithAndRemove(it->second);
                continue;
            }
        }

        IR::Block* const block = prod->GetParent();
        if (prod->GetOpcode() == IR::Opcode::UndefU64) {
            auto insert_point = IR::Block::InstructionList::s_iterator_to(*prod);
            IR::Value const undef{&*block->PrependNewInst(insert_point, IR::Opcode::UndefU1)};
            inst->ReplaceUsesWithAndRemove(undef);
            continue;
        }

        if (prod->GetOpcode() != IR::Opcode::BitwiseAnd64 &&
            prod->GetOpcode() != IR::Opcode::BitwiseNot64 &&
            prod->GetOpcode() != IR::Opcode::BitwiseOr64 &&
            prod->GetOpcode() != IR::Opcode::BitwiseXor64 &&
            prod->GetOpcode() != IR::Opcode::SelectU64 && prod->GetOpcode() != IR::Opcode::Phi) {
            continue;
        }

        auto [it, is_new] = inst_map.try_emplace(prod);
        if (is_new) {
            auto insert_point = IR::Block::InstructionList::s_iterator_to(*prod);
            IR::IREmitter ir{*block, insert_point};

            if (prod->GetOpcode() == IR::Opcode::Phi) {
                IR::Inst* const new_phi{&*block->PrependNewInst(insert_point, IR::Opcode::Phi)};
                new_phi->SetFlags(IR::Type::U1);
                for (size_t arg_index = 0; arg_index < prod->NumArgs(); ++arg_index) {
                    IR::Block* const phi_block = prod->PhiBlock(arg_index);
                    IR::IREmitter ir{*phi_block};
                    const IR::U1 new_arg = ir.InverseBallot(IR::U64{prod->Arg(arg_index)});
                    worklist.push_back(new_arg.Inst());
                    new_phi->AddPhiOperand(phi_block, new_arg);
                }
                it->second = IR::Value{new_phi};
            } else if (prod->GetOpcode() == IR::Opcode::SelectU64) {
                const IR::U1 a = ir.InverseBallot(IR::U64{prod->Arg(1)});
                worklist.push_back(a.Inst());
                const IR::U1 b = ir.InverseBallot(IR::U64{prod->Arg(2)});
                worklist.push_back(b.Inst());
                it->second = ir.Select(IR::U1{prod->Arg(0)}, a, b);
            } else {
                const IR::U1 a = ir.InverseBallot(IR::U64{prod->Arg(0)});
                worklist.push_back(a.Inst());

                if (prod->GetOpcode() == IR::Opcode::BitwiseNot64) {
                    it->second = ir.LogicalNot(a);
                } else {
                    const IR::U1 b = ir.InverseBallot(IR::U64{prod->Arg(1)});
                    worklist.push_back(b.Inst());
                    switch (prod->GetOpcode()) {
                    case IR::Opcode::BitwiseAnd64:
                        it->second = ir.LogicalAnd(a, b);
                        break;
                    case IR::Opcode::BitwiseOr64:
                        it->second = ir.LogicalOr(a, b);
                        break;
                    case IR::Opcode::BitwiseXor64:
                        it->second = ir.LogicalXor(a, b);
                        break;
                    default:
                        break;
                    }
                }
            }
        }

        auto uses = prod->Uses();
        for (auto [user, operand] : uses) {
            if (user->GetOpcode() == IR::Opcode::InverseBallot) {
                user->ReplaceUsesWithAndRemove(it->second);
            }
        }
    }
}

} // namespace Shader::Optimization
