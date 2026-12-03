// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <random>
#include <gtest/gtest.h>
#include "video_core/amdgpu/pm4_ring_packet.h"

using namespace AmdGpu;

TEST(Pm4RingPacket, ReassemblesAcrossThreeSubmissions) {
    Pm4RingAssembler assembler;
    const std::array<std::uint32_t, 7> packet{0xc0040000, 1, 2, 3, 4, 5, 0xbfffffff};
    const std::span<const std::uint32_t> stream{packet};
    auto r = assembler.Read(stream.first(2));
    EXPECT_EQ(r.consumed, 2u);
    EXPECT_TRUE(r.words.empty());
    r = assembler.Read(stream.subspan(2, 1));
    EXPECT_EQ(r.consumed, 1u);
    EXPECT_TRUE(r.words.empty());
    r = assembler.Read(stream.subspan(3));
    EXPECT_EQ(r.consumed, 3u);
    EXPECT_TRUE(std::ranges::equal(r.words, stream.first(6)));
    r = assembler.Read(stream.last(1));
    EXPECT_EQ(r.consumed, 1u);
    EXPECT_TRUE(std::ranges::equal(r.words, stream.last(1)));
}

TEST(Pm4RingPacket, MaximumPacketAndRandomSplits) {
    std::mt19937 rng(274);
    for (unsigned trial = 0; trial < 1000; ++trial) {
        const auto count = trial % 100 == 0 ? 16385u : 2u + rng() % 128u;
        std::vector<std::uint32_t> packet(count);
        packet[0] = static_cast<std::uint32_t>((count - 2) << 16);
        for (size_t i = 1; i < count; ++i) {
            packet[i] = rng();
        }
        Pm4RingAssembler assembler;
        size_t cursor = 0;
        while (cursor < count) {
            const auto n = std::min<size_t>(1 + rng() % 73, count - cursor);
            const auto r = assembler.Read(std::span<const std::uint32_t>{packet}.subspan(cursor, n));
            ASSERT_FALSE(r.invalid);
            ASSERT_EQ(r.consumed, n);
            cursor += n;
            if (cursor == count) {
                EXPECT_TRUE(std::ranges::equal(r.words, packet));
            } else {
                EXPECT_TRUE(r.words.empty());
            }
        }
    }
}

TEST(Pm4RingPacket, ReservedTypeDoesNotPoisonNextSubmission) {
    Pm4RingAssembler assembler;
    const std::array<std::uint32_t, 2> reserved{0x40000000, 0};
    auto r = assembler.Read(reserved);
    EXPECT_TRUE(r.invalid);
    EXPECT_EQ(r.consumed, reserved.size());
    const std::array<std::uint32_t, 1> padding{0xbfffffff};
    r = assembler.Read(padding);
    EXPECT_FALSE(r.invalid);
    EXPECT_TRUE(std::ranges::equal(r.words, padding));
}

TEST(Pm4RingPacket, SingleDwordType3NopAndMaximumLength) {
    EXPECT_EQ(Pm4PacketDwords(0xffff1000u), 1u);
    EXPECT_EQ(Pm4PacketDwords(0xffff1500u), 16385u);
    EXPECT_EQ(Pm4PacketDwords(0x3fff1000u), 16385u);
    Pm4RingAssembler assembler;
    const std::array<std::uint32_t, 3> stream{0xffff1000u, 0xc0001000u, 0u};
    auto packet = assembler.Read(stream);
    EXPECT_EQ(packet.consumed, 1u);
    EXPECT_EQ(packet.words.size(), 1u);
    packet = assembler.Read(std::span<const std::uint32_t>{stream}.subspan(1));
    EXPECT_EQ(packet.consumed, 2u);
    EXPECT_EQ(packet.words.size(), 2u);
}

TEST(Pm4RingPacket, DmaDispatchPatchRequiresCompleteFuturePacket) {
    std::array<std::uint32_t, 9> words{0x80000000, 0xc0031500, 1, 2, 3, 1,
                                       0x80000000, 0x80000000, 0x80000000};
    const auto base = reinterpret_cast<std::uintptr_t>(words.data());
    const std::span<const std::uint32_t> stream{words};
    EXPECT_EQ(Pm4DispatchPatchTarget(stream, base + 8, 12), words.data() + 1);
    EXPECT_EQ(Pm4DispatchPatchTarget(stream, base + 8, 8), nullptr);
    EXPECT_EQ(Pm4DispatchPatchTarget(stream, base + 9, 12), nullptr);
    EXPECT_EQ(Pm4DispatchPatchTarget(stream, base, 12), nullptr);
    EXPECT_EQ(Pm4DispatchPatchTarget(stream, base - 4, 12), nullptr);
    EXPECT_EQ(Pm4DispatchPatchTarget(stream, base + 100, 12), nullptr);
    EXPECT_EQ(Pm4DispatchPatchTarget(stream.first(5), base + 8, 12), nullptr);
    EXPECT_EQ(Pm4DispatchPatchTarget(stream.subspan(2), base + 8, 12), nullptr);
    for (auto invalid : {0xc0021500u, 0xc0081500u, 0xc0031600u}) {
        words[1] = invalid;
        EXPECT_EQ(Pm4DispatchPatchTarget(stream, base + 8, 12), nullptr);
    }
}

TEST(Pm4RingPacket, DmaDispatchPatchRejectsOpcodeInsidePayload) {
    std::array<std::uint32_t, 6> words{0xc0001000, 0xc0031500, 1, 2, 3, 1};
    const auto base = reinterpret_cast<std::uintptr_t>(words.data());
    EXPECT_EQ(Pm4DispatchPatchTarget(words, base + 8, 12), nullptr);
    words[0] = 0x40000000;
    EXPECT_EQ(Pm4DispatchPatchTarget(words, base + 8, 12), nullptr);
    words[0] = 0x80000000;
    EXPECT_EQ(Pm4DispatchPatchTarget(words, base + 8, 12), words.data() + 1);
}
