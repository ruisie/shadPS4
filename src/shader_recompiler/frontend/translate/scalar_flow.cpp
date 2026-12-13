// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/frontend/opcodes.h"
#include "shader_recompiler/frontend/translate/translate.h"

namespace Shader::Gcn {

void Translator::EmitFlowControl(const GcnInst& inst) {
    switch (inst.opcode) {
    case Opcode::S_BARRIER:
        // OpControlBarrier is valid for compute and tessellation-control
        // entry points.  A GCN barrier in a graphics stage with no matching
        // Vulkan execution scope cannot be represented by the native ABI.
        if (info.hw_stage != HwStage::Compute && info.hw_stage != HwStage::Hull)
            return LogMissingOpcode(inst);
        return S_BARRIER();
    case Opcode::DS_GWS_BARRIER:
        // A cross-workgroup rendezvous is not a Vulkan workgroup barrier.
        return LogMissingOpcode(inst);
    case Opcode::S_TTRACEDATA:
        // Trace-buffer side effects are not represented by the native SSA
        // ABI. A warning followed by a successful no-op changes observables.
        return LogMissingOpcode(inst);
    case Opcode::S_SETPRIO:
        return LogMissingOpcode(inst);
    case Opcode::S_INCPERFLEVEL:
    case Opcode::S_DECPERFLEVEL:
        // Performance-level controls affect guest scheduler state that the
        // native Vulkan path does not carry.
        return LogMissingOpcode(inst);
    case Opcode::S_TRAP:
        return LogMissingOpcode(inst);
    case Opcode::S_SLEEP:
        return LogMissingOpcode(inst);
    case Opcode::S_GETREG_B32:
        return S_GETREG_B32(inst);
    case Opcode::S_GETPC_B64:
        return S_GETPC_B64(inst);
    case Opcode::S_SETPC_B64:
        // The native CFG has no dynamic program-counter state.  Treating a
        // computed jump as a no-op can execute the wrong guest instructions.
        return LogMissingOpcode(inst);
    case Opcode::S_WAITCNT:
        // Memory operations are not exposed through the guest wait-counter
        // ABI in native SSA.  Preserve the completion point in the virtual
        // wave executor instead of assuming host scheduling is equivalent.
        return LogMissingOpcode(inst);
    case Opcode::S_NOP:
    case Opcode::S_CBRANCH_EXECZ:
    case Opcode::S_CBRANCH_SCC0:
    case Opcode::S_CBRANCH_SCC1:
    case Opcode::S_CBRANCH_VCCNZ:
    case Opcode::S_CBRANCH_VCCZ:
    case Opcode::S_CBRANCH_EXECNZ:
    case Opcode::S_BRANCH:
        return;
    case Opcode::S_ICACHE_INV:
        // The guest instruction stream is already decoded, but preserve the
        // cache-invalidation ordering point for subsequent memory operations.
        ir.DeviceMemoryBarrier();
        return;
    case Opcode::S_ENDPGM:
        if (info.hw_stage == HwStage::Fragment && valid_mask_exported) {
            ir.Discard(ir.LogicalNot(ir.GetExec()));
        }
        return;
    case Opcode::S_SETKILL:
        // Native fragment execution can represent the only admitted form:
        // an unconditional kill.  Clearing the wave kill bit is a virtual
        // wave operation and must remain on the fallback path.
        if (info.hw_stage != HwStage::Fragment ||
            (inst.control.sopp.simm & ~1u) != 0 || inst.control.sopp.simm == 0) {
            return LogMissingOpcode(inst);
        }
        ir.Discard(ir.Imm1(true));
        return;
    case Opcode::S_SENDMSG:
        S_SENDMSG(inst);
        return;
    case Opcode::S_SENDMSGHALT:
        // S_SENDMSGHALT must stop the guest wave after the message. Native
        // geometry emission has no equivalent termination state.
        return LogMissingOpcode(inst);
    default:
        UNREACHABLE();
    }
}

void Translator::S_BARRIER() {
    ir.Barrier();
}

void Translator::S_GETREG_B32(const GcnInst& inst) {
    const u32 selector = static_cast<u16>(inst.control.sopk.simm);
    const u32 register_id = selector & 0x3f;
    const u32 offset = (selector >> 6) & 0x1f;
    const u32 width = ((selector >> 11) & 0x1f) + 1;
    if (register_id != 4 || offset < 13 || offset + width > 15) {
        // A guest register outside the admitted virtual HW_ID fields is
        // an unsupported shader, not an emulator invariant violation.
        // Leave the result untouched and let plan selection reject it or
        // choose a virtual path with a matching register contract.
        return LogMissingOpcode(inst);
    }
    // Vulkan exposes no shader-engine placement; use one virtual shader engine.
    SetDst(inst.dst[0], ir.Imm32(0));
}

void Translator::S_GETPC_B64(const GcnInst& inst) {
    const IR::ScalarReg dst{inst.dst[0].code};
    ir.SetScalarReg(dst, ir.GetPcLo(ir.Imm32(pc)));
    ir.SetScalarReg(dst + 1, ir.Imm32(0));
}

void Translator::S_SENDMSG(const GcnInst& inst) {
    const auto& simm = reinterpret_cast<const SendMsgSimm&>(inst.control.sopp.simm);
    if (info.hw_stage != HwStage::Geometry || simm.stream != 0) {
        // Native EmitVertex/EmitPrimitive has no stream selector and is only
        // legal in a geometry-stage entry point.
        return LogMissingOpcode(inst);
    }
    switch (simm.msg) {
    case SendMsgSimm::Message::Gs: {
        switch (simm.op) {
        case SendMsgSimm::GsOp::Nop:
            break;
        case SendMsgSimm::GsOp::Cut:
            ir.EmitPrimitive();
            break;
        case SendMsgSimm::GsOp::Emit:
            ir.EmitVertex();
            break;
        case SendMsgSimm::GsOp::EmitCut:
            ir.EmitVertex();
            ir.EmitPrimitive();
            break;
        default:
            return LogMissingOpcode(inst);
        }
        break;
    }
    case SendMsgSimm::Message::GsDone: {
        // GS_DONE is a completion message, not an ordinary geometry
        // emission.  Native Vulkan geometry has no guest-wave completion
        // state that can observe this message, so do not turn it into a
        // successful no-op.
        return LogMissingOpcode(inst);
    }
    default:
        return LogMissingOpcode(inst);
    }
}

} // namespace Shader::Gcn
