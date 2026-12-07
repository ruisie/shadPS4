// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <gtest/gtest.h>
#include "shader_recompiler/profile.h"

TEST(ShaderProfile, ComputeUsesRequiredWaveSize) {
    const Shader::Profile profile{.subgroup_size = 32, .force_compute_wave64 = true};
    EXPECT_EQ(profile.ForCompute().subgroup_size, 64u);
    EXPECT_EQ(profile.subgroup_size, 32u);
}

TEST(ShaderProfile, ComputePreservesNativeWaveSizeWithoutRequirement) {
    for (const u32 native_size : {16u, 32u, 64u}) {
        const Shader::Profile profile{.subgroup_size = native_size};
        EXPECT_EQ(profile.ForCompute(), profile);
    }
}

TEST(ShaderProfile, WaveRequirementChangesCacheCompatibility) {
    const Shader::Profile native{.subgroup_size = 32};
    auto required = native;
    required.force_compute_wave64 = true;
    EXPECT_NE(native, required);
}
