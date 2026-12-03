// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <limits>
#include <random>
#include <vector>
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

TEST(ReadbackChunk, CrossesMultipleArenasWithoutMerging) {
    constexpr uint64_t arena = 1ULL << 32;
    constexpr uint64_t limit = 1ULL << 40;
    std::vector<std::pair<uint64_t, uint64_t>> chunks;
    const auto add = [&](uint64_t a, uint64_t s) { chunks.emplace_back(a, s); };
    VideoCore::ForEachReadbackChunk(arena - 1, 2 * arena + 2, arena, limit, add);
    EXPECT_EQ(chunks, (std::vector<std::pair<uint64_t, uint64_t>>{
                         {arena - 1, 1}, {arena, arena}, {2 * arena, arena}, {3 * arena, 1}}));
    chunks.clear();
    VideoCore::ForEachReadbackChunk(limit - 1, 1, arena, limit, add);
    EXPECT_EQ(chunks, (std::vector<std::pair<uint64_t, uint64_t>>{{limit - 1, 1}}));
    chunks.clear();
    VideoCore::ForEachReadbackChunk(limit - 1, 2, arena, limit, add);
    VideoCore::ForEachReadbackChunk(0, 1, 0, limit, add);
    VideoCore::ForEachReadbackChunk(0, 0, arena, limit, add);
    VideoCore::ForEachReadbackChunk(limit, 1, arena, limit, add);
    VideoCore::ForEachReadbackChunk(1, std::numeric_limits<uint64_t>::max(), arena, limit, add);
    EXPECT_TRUE(chunks.empty());
}

TEST(ReadbackChunk, RandomizedCoverage) {
    constexpr uint64_t arena = 1ULL << 32;
    constexpr uint64_t limit = 1ULL << 40;
    std::mt19937_64 rng(274);
    for (int i = 0; i < 100000; ++i) {
        const auto address = rng() % limit;
        const auto size = 1 + rng() % (limit - address);
        auto pos = address;
        VideoCore::ForEachReadbackChunk(address, size, arena, limit,
            [&](uint64_t a, uint64_t s) {
                ASSERT_EQ(a, pos);
                ASSERT_GT(s, 0u);
                ASSERT_EQ(a / arena, (a + s - 1) / arena);
                pos += s;
                ASSERT_LE(pos, address + size);
            });
        ASSERT_EQ(pos, address + size);
    }
}
