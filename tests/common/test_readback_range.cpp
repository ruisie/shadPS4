// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <limits>
#include <random>
#include <gtest/gtest.h>
#include "video_core/buffer_cache/readback_range.h"

namespace {
using VideoCore::GetReadbackRange;
constexpr uint64_t Page = 4096;
constexpr uint64_t Window = 512 * 1024;
constexpr uint64_t Arena = 4ULL << 30;
constexpr uint64_t End = Arena + 2 * Window;

TEST(ReadbackRange, AsyncDoesNotExpandToWindow) {
    const auto r = GetReadbackRange(Arena + 17, 64, Arena, End, true);
    EXPECT_EQ(r.start, Arena);
    EXPECT_EQ(r.end, Arena + Page);
}
TEST(ReadbackRange, SyncUsesWindow) {
    const auto r = GetReadbackRange(Arena + 17, 64, Arena, End, false);
    EXPECT_EQ(r.start, Arena);
    EXPECT_EQ(r.end, Arena + Window);
}
TEST(ReadbackRange, CrossPageAndArenaEdge) {
    auto r = GetReadbackRange(Arena + Page - 2, 4, Arena, End, true);
    EXPECT_EQ(r.start, Arena);
    EXPECT_EQ(r.end, Arena + 2 * Page);
    r = GetReadbackRange(End - 1, 1, Arena, End, false);
    EXPECT_EQ(r.end, End);
}
TEST(ReadbackRange, InvalidRequests) {
    for (bool async : {false, true}) {
        EXPECT_EQ(GetReadbackRange(Arena, 0, Arena, End, async).end, 0u);
        EXPECT_EQ(GetReadbackRange(Arena - 1, 1, Arena, End, async).end, 0u);
        EXPECT_EQ(GetReadbackRange(End - 1, 2, Arena, End, async).end, 0u);
        EXPECT_EQ(GetReadbackRange(Arena + 1, std::numeric_limits<uint64_t>::max(),
                                   Arena, End, async).end, 0u);
    }
}
TEST(ReadbackRange, RandomizedCoverageAndAlignment) {
    std::mt19937_64 rng(42);
    for (int i = 0; i < 10000; ++i) {
        const auto address = Arena + rng() % (End - Arena);
        const auto size = 1 + rng() % (End - address);
        for (bool async : {false, true}) {
            const auto r = GetReadbackRange(address, size, Arena, End, async);
            ASSERT_LE(r.start, address);
            ASSERT_GE(r.end, address + size);
            ASSERT_GE(r.start, Arena);
            ASSERT_LE(r.end, End);
            ASSERT_EQ(r.start % Page, 0u);
            ASSERT_EQ(r.end % Page, 0u);
            if (async) {
                ASSERT_LT(address - r.start, Page);
                ASSERT_LT(r.end - (address + size), Page);
            }
        }
    }
}
} // namespace
