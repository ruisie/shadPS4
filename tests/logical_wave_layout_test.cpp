// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
// Standalone: c++ -std=c++20 -Wall -Wextra -Werror -Isrc tests/logical_wave_layout_test.cpp -o /tmp/logical-wave-test
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include "shader_recompiler/logical_wave_layout.h"

int main() {
    using Shader::LogicalWaveLayout;
    assert(!LogicalWaveLayout::Make(0, 1, 1));
    assert(!LogicalWaveLayout::Make(1, 0, 1));
    assert(!LogicalWaveLayout::Make(1, 1, 0));
    assert(!LogicalWaveLayout::Make(std::numeric_limits<std::uint32_t>::max(), 2, 2));
    assert(!LogicalWaveLayout::Make(65536, 65536, 65536));
    std::uint64_t checked = 0;
    for (std::uint32_t n = 1; n <= 1024; ++n) {
        const auto layout = LogicalWaveLayout::Make(n, 1, 1);
        assert(layout && layout->ScratchBytes() == n * 4);
        assert(layout->FitsScratch(3, n * 4 + 4));
        assert(!layout->FitsScratch(3, n * 4 + 3));
        for (std::uint32_t i = 0; i < n; ++i) {
            assert(layout->Wave(i) * 64 + layout->Lane(i) == i);
            assert(layout->Base(i) == i - i % 64);
            for (std::uint32_t lane = 0; lane < 64; ++lane) {
                const auto src = layout->Base(i) + lane;
                assert(layout->Valid(src) == (src < n));
                assert(layout->SafeIndex(src) < n);
                if (src < n) assert(layout->SafeIndex(src) == src);
                ++checked;
            }
        }
    }
    assert(LogicalWaveLayout::Make(8, 8, 4)->invocations == 256);
    std::cout << "logical wave layout checks: " << checked << '\n';
}
