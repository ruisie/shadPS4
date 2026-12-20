// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <gtest/gtest.h>

#include "video_core/amdgpu/regs.h"

namespace AmdGpu {

TEST(StreamOutRegisters, ReadsTheFourGfx6RegisterQuartets) {
    Regs regs{};
    constexpr std::array<StreamOutBufferRegisters, StreamOutBufferRegisters::BufferCount> expected{{
        {0x1234, 4, 0x1000, 0x20},
        {0x2345, 8, 0x2000, 0x40},
        {0x3456, 12, 0x3000, 0x60},
        {0x4567, 16, 0x4000, 0x80},
    }};
    for (u32 buffer = 0; buffer < expected.size(); ++buffer) {
        const u32 first = StreamOutBufferRegisters::RegisterIndex(buffer, 0);
        regs.reg_array[first] = expected[buffer].size_dwords;
        regs.reg_array[first + 1] = expected[buffer].vertex_stride_dwords;
        regs.reg_array[first + 2] = expected[buffer].base_address_256b;
        regs.reg_array[first + 3] = expected[buffer].offset_raw;
    }

    for (u32 buffer = 0; buffer < expected.size(); ++buffer) {
        const auto actual = regs.GetStreamOutBuffer(buffer);
        EXPECT_EQ(actual.size_dwords, expected[buffer].size_dwords);
        EXPECT_EQ(actual.vertex_stride_dwords, expected[buffer].vertex_stride_dwords);
        EXPECT_EQ(actual.base_address_256b, expected[buffer].base_address_256b);
        EXPECT_EQ(actual.offset_raw, expected[buffer].offset_raw);
    }
    const auto invalid = regs.GetStreamOutBuffer(StreamOutBufferRegisters::BufferCount);
    EXPECT_EQ(invalid.size_dwords, 0u);
    EXPECT_EQ(invalid.vertex_stride_dwords, 0u);
    EXPECT_EQ(invalid.base_address_256b, 0u);
    EXPECT_EQ(invalid.offset_raw, 0u);
}

TEST(StreamOutRegisters, ConvertsDwordSizesAndShiftedBaseWithoutNarrowing) {
    constexpr StreamOutBufferRegisters buffer{
        .size_dwords = 0x40000000,
        .vertex_stride_dwords = 0x20000000,
        .base_address_256b = 0xFFFFFFFF,
        .offset_raw = 0,
    };
    EXPECT_EQ(buffer.BaseAddress(), 0xFFFFFFFF00ull);
    EXPECT_EQ(buffer.CapacityBytes(), 0x100000000ull);
    EXPECT_EQ(buffer.VertexStrideBytes(), 0x80000000ull);
}

TEST(StreamOutRegisters, DecodesFourStreamEnableAndBufferMasks) {
    StreamOutConfig streams{};
    streams.raw = (1u << 0) | (1u << 2) | (5u << 8) | (1u << 31);
    EXPECT_TRUE(streams.StreamEnabled(0));
    EXPECT_FALSE(streams.StreamEnabled(1));
    EXPECT_TRUE(streams.StreamEnabled(2));
    EXPECT_FALSE(streams.StreamEnabled(3));
    EXPECT_FALSE(streams.StreamEnabled(4));

    StreamOutBufferConfig buffers{};
    buffers.raw = 0x8421u;
    EXPECT_EQ(buffers.BufferMaskForStream(0), 1u);
    EXPECT_EQ(buffers.BufferMaskForStream(1), 2u);
    EXPECT_EQ(buffers.BufferMaskForStream(2), 4u);
    EXPECT_EQ(buffers.BufferMaskForStream(3), 8u);
    EXPECT_EQ(buffers.BufferMaskForStream(4), 0u);
}

} // namespace AmdGpu
