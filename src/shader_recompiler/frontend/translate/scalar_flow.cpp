// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/frontend/opcodes.h"
#include "shader_recompiler/frontend/translate/translate.h"
#include "shader_recompiler/gcn_wave_registers.h"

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
        // The retail profile has STATUS.TTRACE_EN clear, so the ISA ignores
        // shader-generated trace data.
        if (inst.encoding != InstEncoding::SOPP || inst.control.sopp.simm != 0)
            return LogMissingOpcode(inst);
        return;
    case Opcode::S_SETPRIO:
        return LogMissingOpcode(inst);
    case Opcode::S_INCPERFLEVEL:
    case Opcode::S_DECPERFLEVEL:
        // Performance-level controls affect guest scheduler state that the
        // native Vulkan path does not carry.
        return LogMissingOpcode(inst);
    case Opcode::S_TRAP:
        // Native guest shaders run without a trap handler. Sea Islands
        // converts S_TRAP to a NOP when STATUS.TRAP_EN is clear.
        if (inst.encoding != InstEncoding::SOPP || inst.control.sopp.simm == 0 ||
            (inst.control.sopp.simm & 0xff00u))
            return LogMissingOpcode(inst);
        return;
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
        // The native shader path cannot observe the guest's three queue
        // depths. Use a conservative full device-memory wait for every
        // nonempty threshold; this may serialize more than the guest asked.
        if (!IsGcnWaitcntEncodingValid(inst))
            return LogMissingOpcode(inst);
        if (IsGcnWaitcntNoWait(inst))
            return;
        ir.DeviceMemoryBarrier();
        return;
    case Opcode::S_NOP:
    case Opcode::S_CBRANCH_EXECZ:
    case Opcode::S_CBRANCH_SCC0:
    case Opcode::S_CBRANCH_SCC1:
    case Opcode::S_CBRANCH_VCCNZ:
    case Opcode::S_CBRANCH_VCCZ:
    case Opcode::S_CBRANCH_EXECNZ:
    case Opcode::S_BRANCH:
        return;
    case Opcode::S_CBRANCH_CDBGSYS:
    case Opcode::S_CBRANCH_CDBGUSER:
    case Opcode::S_CBRANCH_CDBGSYS_OR_USER:
    case Opcode::S_CBRANCH_CDBGSYS_AND_USER:
        // Normal game queues do not expose debugger condition flags. Keep
        // these SOPP instructions as fallthrough, matching the virtual queue
        // profile; a debugger-enabled native ABI must carry the flags first.
        if (inst.encoding != InstEncoding::SOPP)
            return LogMissingOpcode(inst);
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
        // SETKILL mutates guest wave state; a native discard is irreversible
        // and cannot model a later SETKILL 0 before export.  Keep every form
        // on the virtual path, including the apparently unconditional one.
        return LogMissingOpcode(inst);
    case Opcode::S_SENDMSG:
        S_SENDMSG(inst);
        return;
    case Opcode::S_SENDMSGHALT:
        // S_SENDMSGHALT must stop the guest wave after the message. Native
        // geometry emission has no equivalent termination state.
        return LogMissingOpcode(inst);
    default:
        // Keep unknown/privileged flow opcodes on the explicit fallback path.
        // They must not become a successful no-op or abort the emulator.
        return LogMissingOpcode(inst);
    }
}

void Translator::S_BARRIER() {
    ir.Barrier();
}

void Translator::S_GETREG_B32(const GcnInst& inst) {
    const auto field = DecodeHardwareRegisterField(static_cast<u16>(inst.control.sopk.simm));
    if (inst.dst[0].field != OperandField::ScalarGPR || inst.dst[0].code > ScalarGPRMax) {
        return LogMissingOpcode(inst);
    }

    const u32 fp32_mode = static_cast<u32>(runtime_info.props.fp_round_mode32) |
                          (static_cast<u32>(runtime_info.props.fp_denorm_mode32) << 2);
    const u32 fp64_mode = static_cast<u32>(runtime_info.props.fp_round_mode16_64) |
                          (static_cast<u32>(runtime_info.props.fp_denorm_mode16_64) << 2);
    if (const auto mode = ReadInitialFloatMode(field, fp32_mode, fp64_mode)) {
        SetDst(inst.dst[0], ir.Imm32(*mode));
        return;
    }
    if (IsLodClampedModeField(field)) {
        // The bit is sticky state produced by virtual texture sampling.
        return LogMissingOpcode(inst);
    }
    if (IsKnownZeroModeField(field)) {
        SetDst(inst.dst[0], ir.Imm32(0u));
        return;
    }
    if (field.reg == StatusRegister &&
        ((field.Mask() << field.offset) & (StatusInThreadGroup | StatusWavePriority)) != 0u) {
        // Guest workgroup size and shader-selected wave priority are not
        // represented by the native ABI. Keep their reads in Virtual Wave.
        return LogMissingOpcode(inst);
    }

    if (!IsLogicalWaveStatusField(field)) {
        // A hardware register outside the explicitly modeled initial modes and
        // logical wave status has no Vulkan ABI. Keep it on the virtual path.
        return LogMissingOpcode(inst);
    }

    IR::U32 status = ir.Imm32(StatusValid);
    status = ir.BitwiseOr(status,
                          IR::U32{ir.Select(ir.GetScc(), ir.Imm32(StatusScc), ir.Imm32(0u))});
    status = ir.BitwiseOr(
        status, IR::U32{ir.Select(ir.LogicalNot(ir.GetExec()), ir.Imm32(StatusExecZero),
                                  ir.Imm32(0u))});
    const IR::U1 vcc_zero = ir.IEqual(ir.BitwiseOr(ir.GetVccLo(), ir.GetVccHi()), ir.Imm32(0u));
    status = ir.BitwiseOr(
        status, IR::U32{ir.Select(vcc_zero, ir.Imm32(StatusVccZero), ir.Imm32(0u))});
    SetDst(inst.dst[0],
           IR::U32{ir.BitFieldExtract(status, ir.Imm32(field.offset), ir.Imm32(field.width))});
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
