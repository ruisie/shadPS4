// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <limits>
#include <random>
#include <gtest/gtest.h>
#include "core/libraries/ajm/ajm_aac_pcm_range.h"

using Libraries::Ajm::GetAacPcmRange;

TEST(AacPcmRange, DecodedFrameSizeAndGaplessLimit) {
    auto range = GetAacPcmRange(2048, 8, 0, std::nullopt, 16384);
    ASSERT_TRUE(range);
    EXPECT_EQ(range->count, 16384u);
    range = GetAacPcmRange(2048, 2, 1024, 10, 4096);
    ASSERT_TRUE(range);
    EXPECT_EQ(range->offset, 2048u);
    EXPECT_EQ(range->count, 20u);
    range = GetAacPcmRange(1024, 2, 65536, std::nullopt, 4096);
    ASSERT_TRUE(range);
    EXPECT_EQ(range->count, 0u);
    EXPECT_EQ(range->offset, 2048u);
    range = GetAacPcmRange(1024, 2, 0, 0, 4096);
    ASSERT_TRUE(range);
    EXPECT_EQ(range->count, 0u);
}

TEST(AacPcmRange, RejectInvalidDecoderMetadata) {
    EXPECT_FALSE(GetAacPcmRange(0, 2, 0, std::nullopt, 4096));
    EXPECT_FALSE(GetAacPcmRange(-1, 2, 0, std::nullopt, 4096));
    EXPECT_FALSE(GetAacPcmRange(1024, 0, 0, std::nullopt, 4096));
    EXPECT_FALSE(GetAacPcmRange(1024, 9, 0, std::nullopt, 16384));
    EXPECT_FALSE(GetAacPcmRange(std::numeric_limits<int>::max(), 8, 0, std::nullopt, 16384));
    EXPECT_FALSE(GetAacPcmRange(2048, 8, 0, std::nullopt, 8192));
}

TEST(AacPcmRange, RandomizedBounds) {
    std::mt19937 rng(274);
    for (unsigned i = 0; i < 100000; ++i) {
        const int frames = 1 + rng() % 4096;
        const int channels = 1 + rng() % 8;
        const uint32_t skip = rng() % 8192;
        const uint32_t remaining = rng() % 8192;
        const size_t capacity = rng() % 32769;
        const auto range = GetAacPcmRange(frames, channels, skip, remaining, capacity);
        ASSERT_EQ(bool(range), size_t(frames) * channels <= capacity);
        if (range) {
            EXPECT_EQ(range->offset, std::min<unsigned>(frames, skip) * channels);
            EXPECT_EQ(range->count,
                      std::min<unsigned>(frames - range->skipped_frames, remaining) * channels);
            EXPECT_LE(range->offset + range->count, capacity);
        }
    }
}
