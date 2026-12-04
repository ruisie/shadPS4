// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <gtest/gtest.h>
#include "core/libraries/ajm/ajm_instance.h"

namespace Libraries::Ajm {
namespace {

TEST(SparseOutputBuffer, SamplesSpanUnalignedChunks) {
    const std::array<u16, 3> pcm{0x1234, 0x5678, 0x9abc};
    const auto bytes = std::as_bytes(std::span{pcm});
    std::array<u8, 7> output{};
    std::array<std::span<u8>, 4> chunks{
        std::span{output}.first(1), std::span<u8>{},
        std::span{output}.subspan(1, 2), std::span{output}.subspan(3)};
    SparseOutputBuffer buffer{chunks};
    EXPECT_EQ(buffer.Write(std::span<const u16>{pcm}), pcm.size());
    EXPECT_EQ(buffer.Size(), 1u);
    EXPECT_EQ(std::memcmp(output.data(), bytes.data(), bytes.size()), 0);
    EXPECT_EQ(output.back(), 0u);
    EXPECT_EQ(buffer.Write(std::span<const u16>{pcm}), 0u);
    EXPECT_EQ(buffer.Size(), 1u);
}

TEST(SparseOutputBuffer, SequentialWritesPreserveByteOrder) {
    std::array<u8, 8> output{};
    std::array<std::span<u8>, 3> chunks{
        std::span{output}.first(3), std::span{output}.subspan(3, 1),
        std::span{output}.subspan(4)};
    const std::array<u32, 2> pcm{0x12345678, 0x9abcdef0};
    SparseOutputBuffer buffer{chunks};
    EXPECT_EQ(buffer.Write(std::span<const u32>{pcm}.first(1)), 1u);
    EXPECT_EQ(buffer.Write(std::span<const u32>{pcm}.last(1)), 1u);
    EXPECT_TRUE(buffer.IsEmpty());
    EXPECT_EQ(std::memcmp(output.data(), pcm.data(), sizeof(pcm)), 0);
}

} // namespace
} // namespace Libraries::Ajm
