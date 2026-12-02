// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <limits>
#include <random>
#include <gtest/gtest.h>
#include "video_core/buffer_cache/range_set.h"

TEST(RangeGeneration, RetireOnlyCompletedWrites) {
    VideoCore::RangeMap<u64> writes;
    writes.Set(0, 64, 1);
    writes.Set(16, 16, 2);
    writes.SubtractIf(8, 48, [](u64 tick) { return tick <= 1; });
    std::array<u64, 64> observed{};
    writes.ForEachInRange(0, observed.size(), [&](VAddr start, VAddr end, u64 tick) {
        for (auto i = start; i < end; ++i) {
            observed[i] = tick;
        }
    });
    for (size_t i = 0; i < observed.size(); ++i) {
        EXPECT_EQ(observed[i], i < 8 || i >= 56 ? 1u : i >= 16 && i < 32 ? 2u : 0u);
    }
}

TEST(RangeGeneration, RandomizedReference) {
    VideoCore::RangeMap<u64> writes;
    std::array<u64, 256> reference{};
    std::mt19937 rng(274);
    for (u64 tick = 1; tick <= 10000; ++tick) {
        const auto start = rng() % reference.size();
        const auto end = start + rng() % (reference.size() + 1 - start);
        if (rng() % 2) {
            writes.Set(start, end - start, tick);
            for (auto i = start; i < end; ++i) {
                reference[i] = tick;
            }
        } else {
            const auto completed = rng() % (tick + 1);
            writes.SubtractIf(start, end - start, [&](u64 value) { return value <= completed; });
            for (auto i = start; i < end; ++i) {
                if (reference[i] <= completed) {
                    reference[i] = 0;
                }
            }
        }
        std::array<u64, 256> observed{};
        writes.ForEachInRange(0, observed.size(), [&](VAddr a, VAddr b, u64 value) {
            ASSERT_LT(a, b);
            ASSERT_LE(b, observed.size());
            for (auto i = a; i < b; ++i) {
                EXPECT_EQ(observed[i], 0u);
                observed[i] = value;
            }
        });
        ASSERT_EQ(observed, reference);
    }
}

TEST(RangeGeneration, InvalidAndEmptyRanges) {
    VideoCore::RangeMap<u64> writes;
    writes.Set(0, 16, 1);
    writes.Set(0, 0, 2);
    writes.Set(std::numeric_limits<VAddr>::max() - 2, 4, 3);
    writes.SubtractIf(0, 0, [](u64) { return true; });
    writes.SubtractIf(std::numeric_limits<VAddr>::max() - 2, 4, [](u64) { return true; });
    size_t count{};
    writes.ForEach([&](VAddr a, VAddr b, u64 value) {
        ++count;
        EXPECT_EQ(a, 0u);
        EXPECT_EQ(b, 16u);
        EXPECT_EQ(value, 1u);
    });
    EXPECT_EQ(count, 1u);
}
