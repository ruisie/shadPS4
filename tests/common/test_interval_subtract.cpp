// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <random>
#include <gtest/gtest.h>
#include "common/interval_set.h"

namespace {

struct Backing : Interval {
    u64 memory;
    u64 offset;

    bool CanMergeWith(const Backing& other) const {
        return memory == other.memory && offset + end - start == other.offset;
    }

    Backing SubRange(u64 a, u64 b) const {
        return {{a, b}, memory, offset + a - start};
    }
};

TEST(IntervalSubtract, SplitsAndPreservesOffsets) {
    IntervalList<Backing> list;
    list.Add({{10, 20}, 1, 100});
    list.Subtract(13, 17);
    ASSERT_EQ(list.Size(), 2);
    const auto left = list.Find(12);
    const auto right = list.Find(17);
    ASSERT_NE(left, list.end());
    ASSERT_NE(right, list.end());
    EXPECT_EQ(left->offset, 100);
    EXPECT_EQ(right->offset, 107);
    EXPECT_EQ(left->end, 13);
    EXPECT_FALSE(list.Contains(13));
    EXPECT_FALSE(list.Contains(16));
}

TEST(IntervalSubtract, RandomizedAgainstPerAddressModel) {
    constexpr u32 n = 128;
    std::mt19937 rng(0x42);
    for (u32 iteration = 0; iteration < 4096; ++iteration) {
        IntervalList<Backing> list;
        std::array<u64, n> memory{};
        std::array<u64, n> offset{};
        for (u32 i = 0; i < n;) {
            const u32 count = std::min<u32>(1 + rng() % 8, n - i);
            if (rng() % 2) {
                const u64 id = 1 + rng() % 100;
                const u64 base = rng() % 1000;
                list.Add({{i, i + count}, id, base});
                for (u32 j = i; j < i + count; ++j) {
                    memory[j] = id;
                    offset[j] = base + j - i;
                }
            }
            i += count;
        }
        u32 a = rng() % (n + 1);
        u32 b = rng() % (n + 1);
        if (a > b) {
            std::swap(a, b);
        }
        list.Subtract(a, b);
        for (u32 i = a; i < b; ++i) {
            memory[i] = 0;
        }
        for (u32 i = 0; i < n; ++i) {
            const auto entry = list.Find(i);
            if (!memory[i]) {
                ASSERT_EQ(entry, list.end());
            } else {
                ASSERT_NE(entry, list.end());
                ASSERT_EQ(entry->memory, memory[i]);
                ASSERT_EQ(entry->offset + i - entry->start, offset[i]);
            }
        }
    }
}

} // namespace
