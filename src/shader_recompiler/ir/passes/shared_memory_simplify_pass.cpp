// SPDX-FileCopyrightText: Copyright 2025 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"

namespace Shader::Optimization {

static bool Requires16BitSharedAtomic(const IR::Inst& inst) {
    // Nothing yet
    return false;
}

static bool Requires64BitSharedAtomic(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::SharedAtomicIAdd64:
    case IR::Opcode::SharedAtomicISub64:
    case IR::Opcode::SharedAtomicSMin64:
    case IR::Opcode::SharedAtomicUMin64:
    case IR::Opcode::SharedAtomicSMax64:
    case IR::Opcode::SharedAtomicUMax64:
    case IR::Opcode::SharedAtomicInc64:
    case IR::Opcode::SharedAtomicDec64:
    case IR::Opcode::SharedAtomicAnd64:
    case IR::Opcode::SharedAtomicOr64:
    case IR::Opcode::SharedAtomicXor64:
    case IR::Opcode::SharedAtomicRSub64:
    case IR::Opcode::SharedAtomicMaskOr64:
    case IR::Opcode::SharedAtomicSwap64:
    case IR::Opcode::SharedAtomicCmpSwap64:
        return true;
    default:
        return false;
    }
}

static bool IsNon32BitSharedLoadStore(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadSharedU16:
    case IR::Opcode::LoadSharedU64:
    case IR::Opcode::WriteSharedU16:
    case IR::Opcode::WriteSharedU64:
        return true;
    default:
        return false;
    }
}

IR::Type CalculateSpecialSharedAtomicTypes(IR::Program& program) {
    IR::Type extra_atomic_types{IR::Type::Void};
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (Requires16BitSharedAtomic(inst)) {
                extra_atomic_types |= IR::Type::U16;
            }
            if (Requires64BitSharedAtomic(inst)) {
                extra_atomic_types |= IR::Type::U64;
            }
        }
    }
    return extra_atomic_types;
}

// Simplifies down U16 and U64 shared memory operations to U32 when aliasing is not supported and
// atomics of the same type are not used.
void SharedMemorySimplifyPass(IR::Program& program, const Profile& profile) {
    if (program.info.hw_stage != HwStage::Compute ||
        profile.supports_workgroup_explicit_memory_layout) {
        return;
    }

    const auto atomic_types = CalculateSpecialSharedAtomicTypes(program);
    if (True(atomic_types & IR::Type::U16) && True(atomic_types & IR::Type::U64)) {
        // If both other atomic types are used, there is nothing to do.
        return;
    }

    // Iterate through shared load/store U16/U64 instructions, replacing with
    // equivalent U32 ops when the types are not needed for atomics.
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (!IsNon32BitSharedLoadStore(inst)) {
                continue;
            }
            IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
            const IR::U32 offset{inst.Arg(0)};
            // Preserve subword memory operations. A dword load/modify/store
            // can lose a neighboring halfword written by another invocation.
            // The storage pass keeps the original access width when native
            // shared-memory aliasing is unavailable.
            if (False(atomic_types & IR::Type::U64)) {
                switch (inst.GetOpcode()) {
                case IR::Opcode::LoadSharedU64: {
                    const IR::U32 value0{ir.LoadShared(32, false, offset)};
                    const IR::U32 value1{ir.LoadShared(32, false, ir.IAdd(offset, ir.Imm32(4U)))};
                    const IR::Value value{ir.PackUint2x32(ir.CompositeConstruct(value0, value1))};
                    inst.ReplaceUsesWithAndRemove(value);
                    continue;
                }
                case IR::Opcode::WriteSharedU64: {
                    const IR::Value value{ir.UnpackUint2x32(IR::U64{inst.Arg(1)})};
                    const IR::U32 value0{ir.CompositeExtract(value, 0)};
                    const IR::U32 value1{ir.CompositeExtract(value, 1)};
                    ir.WriteShared(32, value0, offset);
                    ir.WriteShared(32, value1, ir.IAdd(offset, ir.Imm32(4U)));
                    inst.Invalidate();
                    continue;
                }
                default:
                    break;
                }
            }
        }
    }
}

} // namespace Shader::Optimization
