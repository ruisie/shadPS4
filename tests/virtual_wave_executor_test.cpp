// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <iostream>
#include "shader_recompiler/virtual_wave_executor.h"

int main() {
    using namespace Shader::Virtual;
    std::size_t checked = 0;
    for (unsigned n = 1; n <= Width; ++n) {
        for (unsigned lane = 0; lane < n; ++lane) {
            WaveState s(n);
            const Instruction code[] = {
                {Op::LaneId, 0}, {Op::VImm, 1, 0, 0, lane}, {Op::SaveExec, 0},
                {Op::VCmpEq, 0, 0, 1}, {Op::AndExecVcc}, {Op::VAdd, 0, 0, 1},
                {Op::ReadFirstLane, 2, 0}, {Op::RestoreExec, 0, 0},
                {Op::SImm, 3, 0, 0, 99}, {Op::SImm, 4, 0, 0, lane},
                {Op::SetExec, 0, 0, 0, 0}, {Op::WriteLane, 0, 3, 4},
                {Op::ReadLane, 5, 0, 4}, {Op::RestoreExec, 0, 0}, {Op::Halt},
            };
            assert(Run(s, code, 100) == Status::Halted);
            assert(s.sgpr[2] == lane * 2 && s.sgpr[5] == 99);
            assert(s.exec == ValidMask(n) && s.vcc == LaneBit(lane));
            for (unsigned l = 0; l < n; ++l) {
                assert(s.vgpr[0][l] == (l == lane ? 99u : l));
                ++checked;
            }
        }
    }
    for (unsigned n = 1; n <= Width; ++n) {
        WaveState empty(n);
        empty.SetVector(0, 0, 0x12345678u);
        const Instruction code[] = {
            {Op::SetExec, 0, 0, 0, 0}, {Op::ReadFirstLane, 0, 0}, {Op::Halt}};
        assert(Run(empty, code, 3) == Status::Halted);
        assert(empty.sgpr[0] == 0x12345678u && empty.scalar_defined[0]);
        WaveState missing(n);
        assert(Run(missing, code, 3) == Status::UndefinedInput);
        assert(!missing.scalar_defined[0]);
        checked += 2;
    }
    WaveState loop(64);
    const Instruction loop_code[] = {{Op::Branch, 0, 0, 0, 0}};
    assert(Run(loop, loop_code, 100) == Status::BudgetExhausted && loop.pc == 0);
    WaveState undefined(33);
    const Instruction bad_read[] = {{Op::VAdd, 0, 1, 2}};
    assert(Step(undefined, bad_read) == Status::UndefinedInput && undefined.pc == 0);
    assert(undefined.vector_defined[0] == 0);
    const Instruction bad_reg[] = {{Op::SaveExec, ScalarRegisters - 1}};
    assert(Step(undefined, bad_reg) == Status::InvalidProgram);
    const Instruction bad_branch[] = {{Op::Branch, 0, 0, 0, 1}};
    assert(Step(undefined, bad_branch) == Status::InvalidProgram);
    WaveState scalar(64);
    const Instruction scalar_code[] = {{Op::SImm, 0, 0, 0, 0xffffffffu}, {Op::SImm, 1, 0, 0, 1},
        {Op::SAdd, 0, 0, 1}, {Op::BranchScc, 0, 0, 0, 5}, {Op::SImm, 0, 0, 0, 9}, {Op::Halt}};
    assert(Run(scalar, scalar_code, 10) == Status::Halted && scalar.sgpr[0] == 0 && scalar.scc);
    std::cout << "virtual wave lane-state checks: " << checked << '\n';
}
