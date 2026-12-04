// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <gtest/gtest.h>
#include "video_core/renderer_vulkan/ordered_dispatch.h"

using namespace Vulkan;

TEST(OrderedDispatch, EnumeratesLinearGuestOrder) {
    const OrderedDispatchDimensions dims{7, 3, 5};
    std::uint32_t count = 0;
    ForEachOrderedWorkgroup(dims, [&](auto x, auto y, auto z, bool first) {
        EXPECT_EQ(count, x + y * dims[0] + z * dims[0] * dims[1]);
        EXPECT_EQ(first, count == 0);
        ++count;
    });
    EXPECT_EQ(count, 105u);
}

TEST(OrderedDispatch, RejectsInvalidDimensionsAndOverflow) {
    constexpr OrderedDispatchDimensions limits{65535, 65535, 65535};
    EXPECT_EQ(ValidateOrderedDispatch({65535, 65535, 1}, limits), OrderedDispatchStatus::Valid);
    EXPECT_EQ(ValidateOrderedDispatch({65535, 65535, 2}, limits), OrderedDispatchStatus::Invalid);
    EXPECT_EQ(ValidateOrderedDispatch({65536, 1, 1}, limits), OrderedDispatchStatus::Invalid);
    EXPECT_EQ(ValidateOrderedDispatch({0, 1, 1}, limits), OrderedDispatchStatus::Empty);
    ForEachOrderedWorkgroup({0, 1, 1}, [](auto...) { FAIL() << "Empty dispatch executed"; });
}
