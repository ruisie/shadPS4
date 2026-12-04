// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <iostream>
#include "shader_recompiler/virtual_wave_gpu_abi.h"

int main() {
    using namespace Shader::Virtual;
    using namespace Shader::Virtual::Gpu;
    assert(GroupWords(0, 0) == 0);
    assert(GroupWords(1025, 0) == 0);
    assert(GroupWords(1, 16385) == 0);
    const Instruction op{Op::WriteLane, 5, 6, 7, 0x0123456789abcdefull};
    const auto packed = PackInstruction(op);
    assert(packed[0] == 12 && packed[1] == 5 && packed[2] == 6 && packed[3] == 7);
    assert(packed[4] == 0x89abcdefu && packed[5] == 0x01234567u);
    WorkgroupState group(65, 4);
    auto waves = group.Waves();
    waves[0].SetScalar(127, 77);
    waves[0].SetVector(255, 63, 99);
    waves[0].exec = LaneBit(63);
    waves[1].SetVector(1, 0, 123);
    const LdsWord lds[] = {{456, true}};
    auto state = PackInitialGroup(65, waves, lds);
    assert(state.size() == GroupWords(65, 1));
    assert(state[HeaderWords + Exec] == 0 && state[HeaderWords + Exec + 1] == 0x80000000u);
    assert(state[HeaderWords + Sgpr + 127] == 77);
    assert(state[HeaderWords + SgprDefined + 127] == 1);
    assert(state[HeaderWords + Vgpr + 255 * Width + 63] == 99);
    assert(state[HeaderWords + VgprDefined + 255 * 2 + 1] == 0x80000000u);
    assert(state[HeaderWords + WaveWords + Exec] == 1);
    assert(state[HeaderWords + WaveWords + Vgpr + Width] == 123);
    assert(state[state.size() - 2] == 456 && state.back() == 1);
    assert(PackInitialGroup(64, waves, lds).empty());
    std::cout << "virtual GPU ABI checks passed\n";
}
