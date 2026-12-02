// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <gtest/gtest.h>
#include "video_core/amdgpu/pm4_type0.h"

TEST(Pm4Type0, SequentialWriteAndPacketLength) {
    std::array<std::uint32_t, 8> regs{};
    const std::array<std::uint32_t, 5> packet{0x00020002, 11, 22, 33, 0x80000000};
    const auto result = AmdGpu::ApplyPm4Type0(packet, regs.size(),
        [&](std::size_t reg, std::uint32_t value) { regs[reg] = value; });
    EXPECT_EQ(result.status, AmdGpu::Type0Status::Applied);
    EXPECT_EQ(result.packet_dwords, 4u);
    EXPECT_EQ(regs, (std::array<std::uint32_t, 8>{0, 0, 11, 22, 33, 0, 0, 0}));
}

TEST(Pm4Type0, MalformedPacketDoesNotWrite) {
    std::size_t writes = 0;
    const auto write = [&](std::size_t, std::uint32_t) { ++writes; };
    const std::array<std::uint32_t, 2> truncated{0x00010000, 1};
    const std::array<std::uint32_t, 3> overflow{0x00010007, 1, 2};
    const std::array<std::uint32_t, 1> other{0x80000000};
    EXPECT_EQ(AmdGpu::ApplyPm4Type0(truncated, 8, write).status,
              AmdGpu::Type0Status::Truncated);
    EXPECT_EQ(AmdGpu::ApplyPm4Type0(overflow, 8, write).status,
              AmdGpu::Type0Status::InvalidRegisterRange);
    EXPECT_EQ(AmdGpu::ApplyPm4Type0(other, 8, write).status,
              AmdGpu::Type0Status::NotType0);
    EXPECT_EQ(writes, 0u);
}
