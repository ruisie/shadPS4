// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <limits>
#include <gtest/gtest.h>
#include "common/serdes.h"

TEST(Serdes, ValidRoundTrip) {
    Serialization::Archive ar;
    Serialization::Writer writer{ar};
    const std::vector<u32> expected{1, 2, 3};
    writer.Write(expected);
    writer.Write(std::string{"hello"});
    Serialization::Archive input{ar.TakeOff()};
    Serialization::Reader reader{input};
    std::vector<u32> values;
    std::string str;
    reader.Read(values);
    reader.Read(str);
    EXPECT_FALSE(input.Failed());
    EXPECT_EQ(values, expected);
    EXPECT_EQ(str, "hello");
}

TEST(Serdes, TruncatedScalarDoesNotOverwrite) {
    Serialization::Archive ar{std::vector<u8>{1}};
    Serialization::Reader reader{ar};
    u32 value = 42;
    reader.Read(value);
    EXPECT_TRUE(ar.Failed());
    EXPECT_EQ(value, 42u);
}

TEST(Serdes, OversizedVectorAndStringAreRejected) {
    Serialization::Archive ar;
    Serialization::Writer writer{ar};
    writer.Write(std::numeric_limits<size_t>::max());
    auto bytes = ar.TakeOff();
    Serialization::Archive vector_ar{std::vector<u8>{bytes}};
    Serialization::Reader vector_reader{vector_ar};
    std::vector<u32> values;
    vector_reader.Read(values);
    EXPECT_TRUE(vector_ar.Failed());
    EXPECT_TRUE(values.empty());
    Serialization::Archive string_ar{std::move(bytes)};
    Serialization::Reader string_reader{string_ar};
    std::string str;
    string_reader.Read(str);
    EXPECT_TRUE(string_ar.Failed());
    EXPECT_TRUE(str.empty());
}

TEST(Serdes, FailureIsSticky) {
    Serialization::Archive ar{std::vector<u8>{1}};
    Serialization::Reader reader{ar};
    u32 value{};
    reader.Read(value);
    u8 byte = 42;
    reader.Read(byte);
    EXPECT_TRUE(ar.Failed());
    EXPECT_EQ(byte, 42u);
}
