// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <limits>
#include <random>
#include <gtest/gtest.h>
#include "video_core/buffer_cache/gpu_write_ranges.h"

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

TEST(GpuWriteRanges, OlderReadbackDoesNotRetireNewerWrites) {
    VideoCore::GpuWriteRanges writes;
    writes.Stamp(0, 8192);
    const auto old = writes.Capture();
    writes.Stamp(4096 + 16, 16);
    std::vector<std::pair<VAddr, VAddr>> copied;
    writes.Consume(0, 8192, old, [&](VAddr start, VAddr end) {
        copied.emplace_back(start, end);
    });
    ASSERT_EQ(copied.size(), 2u);
    EXPECT_EQ(copied[0], (std::pair<VAddr, VAddr>{0, 4112}));
    EXPECT_EQ(copied[1], (std::pair<VAddr, VAddr>{4128, 8192}));
    copied.clear();
    writes.ForEachCleanPage(0, 8192, 4096, [&](VAddr start, u64 size) {
        copied.emplace_back(start, start + size);
    });
    ASSERT_EQ(copied.size(), 1u);
    EXPECT_EQ(copied[0], (std::pair<VAddr, VAddr>{0, 4096}));
    copied.clear();
    writes.Consume(0, 8192, old, [&](VAddr start, VAddr end) {
        copied.emplace_back(start, end);
    });
    EXPECT_TRUE(copied.empty());
    writes.Consume(0, 8192, writes.Capture(), [&](VAddr start, VAddr end) {
        copied.emplace_back(start, end);
    });
    ASSERT_EQ(copied.size(), 1u);
    EXPECT_EQ(copied[0], (std::pair<VAddr, VAddr>{4112, 4128}));
}

TEST(GpuWriteRanges, AdjacentPendingBytesKeepPageDirty) {
    VideoCore::GpuWriteRanges writes;
    writes.Stamp(1, 1);
    writes.Stamp(4095, 2);
    writes.Stamp(8192, 1);
    writes.Discard(1, 1);
    size_t clean_bytes = 0;
    writes.ForEachCleanPage(0, 12288, 4096, [&](VAddr, u64 size) {
        clean_bytes += size;
    });
    EXPECT_EQ(clean_bytes, 0u);
    writes.Discard(4095, 2);
    writes.ForEachCleanPage(0, 12288, 4096, [&](VAddr start, u64 size) {
        EXPECT_EQ(start, 0u);
        clean_bytes += size;
    });
    EXPECT_EQ(clean_bytes, 8192u);
}

TEST(GpuWriteRanges, PartialCpuUploadPreservesPendingGpuBytes) {
    VideoCore::GpuWriteRanges writes;
    writes.Stamp(0, 4096);
    writes.Discard(16, 32);
    writes.Stamp(4096, 8);
    std::vector<std::pair<VAddr, VAddr>> uploads;
    writes.ForEachCpuOwnedRange(0, 8192, [&](VAddr start, u64 size) {
        uploads.emplace_back(start, start + size);
    });
    EXPECT_EQ(uploads, (std::vector<std::pair<VAddr, VAddr>>{{16, 48}, {4104, 8192}}));
    size_t clean_bytes = 0;
    writes.ForEachCleanPage(0, 8192, 4096, [&](VAddr, u64 size) { clean_bytes += size; });
    EXPECT_EQ(clean_bytes, 0u);
}

TEST(PendingImageReadbacks, LaterWriteInvalidatesOnlyOverlappingBytes) {
    VideoCore::PendingImageReadbacks pending;
    auto ticket = pending.Begin(100, 100);
    pending.Invalidate(125, 25);
    std::vector<std::pair<VAddr, VAddr>> copied;
    pending.Complete(ticket, [&](VAddr first, VAddr last) {
        copied.emplace_back(first, last);
        return true;
    });
    EXPECT_EQ(copied, (std::vector<std::pair<VAddr, VAddr>>{{100, 125}, {150, 200}}));
}

TEST(PendingImageReadbacks, PriorityCompletionCannotBeOverwrittenByOlderTransfer) {
    VideoCore::PendingImageReadbacks pending;
    auto old = pending.Begin(0, 64);
    auto newer = pending.Begin(16, 16);
    pending.Complete(newer, [](VAddr, VAddr) { return true; });
    newer.reset();
    std::vector<std::pair<VAddr, VAddr>> copied;
    pending.Complete(old, [&](VAddr first, VAddr last) {
        copied.emplace_back(first, last);
        return true;
    });
    EXPECT_EQ(copied, (std::vector<std::pair<VAddr, VAddr>>{{0, 16}, {32, 64}}));
}

TEST(PendingImageReadbacks, FailedTransferDoesNotInvalidateOlderTransfer) {
    VideoCore::PendingImageReadbacks pending;
    auto old = pending.Begin(0, 64);
    auto newer = pending.Begin(0, 64);
    pending.Complete(newer, [](VAddr, VAddr) { return false; });
    size_t bytes = 0;
    pending.Complete(old, [&](VAddr first, VAddr last) {
        bytes += last - first;
        return true;
    });
    EXPECT_EQ(bytes, 64u);
}

TEST(PendingImageReadbacks, PartialMappedCompletionRetiresOnlySuccessfulPages) {
    VideoCore::PendingImageReadbacks pending;
    auto old = pending.Begin(0, 8192);
    auto newer = pending.Begin(0, 8192);
    pending.Complete(newer, [](VAddr start, VAddr end) {
        EXPECT_EQ(end - start, 4096u);
        return start == 4096;
    }, 4096);
    std::vector<std::pair<VAddr, VAddr>> copied;
    pending.Complete(old, [&](VAddr first, VAddr last) {
        copied.emplace_back(first, last);
        return true;
    });
    EXPECT_EQ(copied, (std::vector<std::pair<VAddr, VAddr>>{{0, 4096}}));
}
