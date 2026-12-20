// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <gtest/gtest.h>

#include "shader_recompiler/virtual_streamout.h"

namespace Shader::Replay {

TEST(VirtualStreamOut, SerializesOnlyEnabledStreamsIntoMappedBuffers) {
    StreamOutState state{};
    state.enabled_stream_mask = 0b0101;
    state.stream_buffer_masks = {0b0001, 0b0010, 0b0100, 0b1000};
    state.buffers = {StreamOutBufferState{0x1000, 256, 16, 32},
                     StreamOutBufferState{0x2000, 256, 20, 40},
                     StreamOutBufferState{0x3000, 256, 24, 64},
                     StreamOutBufferState{0x4000, 256, 28, 80}};
    constexpr std::array values{0x11u, 0x22u, 0x33u};
    const std::array records{StreamOutPayload{0, std::span{values}.first(1)},
                             StreamOutPayload{1, std::span{values}.subspan(1, 1)},
                             StreamOutPayload{2, std::span{values}.subspan(2, 1)},
                             StreamOutPayload{0, std::span{values}.first(1)},
                             StreamOutPayload{2, std::span{values}.subspan(2, 1)},
                             StreamOutPayload{3, std::span{values}.first(1)}};

    const auto plan = PlanStreamOutCounters(state, records);
    ASSERT_TRUE(plan);
    EXPECT_EQ(plan->filled_sizes[0], 64u);
    EXPECT_EQ(plan->filled_sizes[1], 40u);
    EXPECT_EQ(plan->filled_sizes[2], 112u);
    EXPECT_EQ(plan->filled_sizes[3], 80u);
    EXPECT_EQ(plan->bytes_written[0], 32u);
    EXPECT_EQ(plan->bytes_written[1], 0u);
    EXPECT_EQ(plan->bytes_written[2], 48u);
    EXPECT_EQ(plan->bytes_written[3], 0u);
    ASSERT_EQ(plan->writes.size(), 2u);
    EXPECT_EQ(plan->writes[0].address, 0x1020u);
    ASSERT_EQ(plan->writes[0].words.size(), 8u);
    EXPECT_EQ(plan->writes[0].words[0], 0x11u);
    EXPECT_EQ(plan->writes[0].words[1], 0u);
    EXPECT_EQ(plan->writes[0].words[4], 0x11u);
    EXPECT_EQ(plan->writes[1].address, 0x3040u);
    EXPECT_EQ(plan->writes[1].words[0], 0x33u);
}

TEST(VirtualStreamOut, AcceptsExactBufferEndAndRejectsCapacityOverflow) {
    StreamOutState state{};
    state.enabled_stream_mask = 1;
    state.stream_buffer_masks[0] = 1;
    state.buffers[0] = {0x8000, 128, 16, 96};
    constexpr std::array values{1u, 2u};
    const std::array records{StreamOutPayload{0, values}};
    const auto exact = PlanStreamOutCounters(state, records);
    ASSERT_TRUE(exact);
    EXPECT_EQ(exact->filled_sizes[0], 128u);
    EXPECT_EQ(exact->bytes_written[0], 32u);

    state.buffers[0].filled_size = 112;
    EXPECT_FALSE(PlanStreamOutCounters(state, records));
}

TEST(VirtualStreamOut, RequiresOneStreamPerBufferAndRejectsAliasing) {
    StreamOutState state{};
    state.enabled_stream_mask = 3;
    state.stream_buffer_masks = {1, 2, 0, 0};
    state.buffers[0] = {0x10000, 256, 16, 0};
    state.buffers[1] = {0x10100, 256, 16, 0};
    constexpr std::array values{1u};
    const std::array records{StreamOutPayload{0, values}, StreamOutPayload{1, values}};
    const auto separate = PlanStreamOutCounters(state, records);
    ASSERT_TRUE(separate);
    ASSERT_EQ(separate->writes.size(), 2u);

    state.buffers[1].base = 0x10008;
    EXPECT_FALSE(PlanStreamOutCounters(state, records));

    state.buffers[1].base = 0x10100;
    state.stream_buffer_masks[1] = 1;
    EXPECT_FALSE(PlanStreamOutCounters(state, records));
}

TEST(VirtualStreamOut, ProtectsShaderWritesAndRejectsTooManyExportComponents) {
    StreamOutState state{};
    state.enabled_stream_mask = 1;
    state.stream_buffer_masks[0] = 1;
    state.buffers[0] = {0x20000, 256, 16, 0};
    constexpr std::array values{1u, 2u, 3u, 4u, 5u};
    const std::array records{StreamOutPayload{0, values}};
    constexpr std::array shader_write{StreamOutWritebackRange{0x20008, 8}};
    EXPECT_FALSE(PlanStreamOutCounters(state, records, shader_write));

    state.buffers[0].stride = 16;
    EXPECT_FALSE(PlanStreamOutCounters(state, records));
}

TEST(VirtualStreamOut, EmptyDrawPreservesCountersWithoutBufferBindings) {
    StreamOutState state{};
    state.enabled_stream_mask = 1;
    state.stream_buffer_masks[0] = 1;
    state.buffers[0].filled_size = 0x1234;
    constexpr std::array<StreamOutPayload, 0> no_records{};
    const auto plan = PlanStreamOutCounters(state, no_records);
    ASSERT_TRUE(plan);
    EXPECT_EQ(plan->filled_sizes[0], 0x1234u);
    EXPECT_EQ(plan->bytes_written[0], 0u);
}

} // namespace Shader::Replay
