// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <iostream>
#include "shader_recompiler/virtual_workgroup_executor.h"

int main() {
    using namespace Shader::Virtual;
    std::size_t checks = 0;
    for (unsigned n = 1; n <= 1024; ++n) {
        WorkgroupState group(n, 4);
        assert(group.InitializeLds(0, 0));
        auto waves = group.Waves();
        const Instruction code[] = {
            {Op::VImm, 0, 0, 0, 0},
            {Op::VImm, 1, 0, 0, 1},
            {Op::LdsAtomicAdd32, 1, 0, 1},
            {Op::Barrier},
            {Op::LdsRead32, 2, 0},
            {Op::Barrier},
            {Op::Halt},
        };
        assert(group.Run(code, waves.size() * 7) == Status::Halted);
        assert(group.BarrierGeneration() == 2);
        std::vector<bool> seen(n);
        for (auto& wave : waves) {
            for (unsigned lane = 0; lane < Width; ++lane) {
                if (!(wave.valid & LaneBit(lane))) {
                    continue;
                }
                assert(wave.vgpr[2][lane] == n);
                const auto old = wave.vgpr[1][lane];
                assert(old < n && !seen[old]);
                seen[old] = true;
                ++checks;
            }
        }
        assert(std::ranges::all_of(seen, [](bool value) { return value; }));
    }
    // A wave with EXEC zero still reaches scalar S_BARRIER.
    WorkgroupState exchange(65, 4);
    exchange.Waves()[1].exec = 0;
    const Instruction barrier[] = {{Op::Barrier}, {Op::Halt}};
    assert(exchange.Run(barrier, 4) == Status::Halted);
    assert(exchange.BarrierGeneration() == 1);

    WorkgroupState mismatch(65, 4);
    mismatch.Waves()[1].pc = 1;
    const Instruction different[] = {{Op::Barrier}, {Op::Barrier}, {Op::Halt}};
    assert(mismatch.Run(different, 2) == Status::BarrierMismatch);
    WorkgroupState early(65, 4);
    early.Waves()[1].pc = 1;
    assert(early.Run(barrier, 3) == Status::Halted);
    assert(early.BarrierGeneration() == 1);
    assert(early.Waves()[1].pc == 1);

    WorkgroupState bad(2, 4);
    auto& wave = bad.Waves()[0];
    wave.SetVector(0, 0, 0);
    wave.SetVector(0, 1, 4);
    wave.SetVector(1, 0, 10);
    wave.SetVector(1, 1, 20);
    const Instruction store[] = {{Op::LdsWrite32, 0, 0, 1}};
    assert(bad.Run(store, 1) == Status::MemoryFault && wave.pc == 0);
    wave.SetVector(0, 1, 0);
    assert(bad.Run(store, 1) == Status::ConflictingWrites && wave.pc == 0);
    const Instruction read[] = {{Op::LdsRead32, 2, 0}};
    assert(bad.Run(read, 1) == Status::UndefinedInput && wave.vector_defined[2] == 0);
    WorkgroupState invalid(0, 4);
    assert(invalid.Run(barrier, 2) == Status::InvalidProgram);
    std::cout << "virtual workgroup lane checks: " << checks << '\n';
}
