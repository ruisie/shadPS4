// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <cstdint>
#include <limits>

namespace Vulkan {

using OrderedDispatchDimensions = std::array<std::uint32_t, 3>;

enum class OrderedDispatchStatus { Valid, Empty, Invalid };

// The guest's linear workgroup index is 32-bit. Check multiplication before
// recording any dispatch and respect the device's per-axis dispatch limits.
constexpr OrderedDispatchStatus ValidateOrderedDispatch(const OrderedDispatchDimensions& dims,
                                                        const OrderedDispatchDimensions& limits) {
    for (auto dim : dims) {
        if (dim == 0) {
            return OrderedDispatchStatus::Empty;
        }
    }
    std::uint32_t count = 1;
    for (std::size_t i = 0; i < dims.size(); ++i) {
        if (dims[i] > limits[i] || count > std::numeric_limits<std::uint32_t>::max() / dims[i]) {
            return OrderedDispatchStatus::Invalid;
        }
        count *= dims[i];
    }
    return OrderedDispatchStatus::Valid;
}

template <typename Dispatch>
constexpr void ForEachOrderedWorkgroup(const OrderedDispatchDimensions& dims, Dispatch&& dispatch) {
    if (dims[0] == 0 || dims[1] == 0 || dims[2] == 0) {
        return;
    }
    bool first = true;
    for (std::uint32_t z = 0; z < dims[2]; ++z) {
        for (std::uint32_t y = 0; y < dims[1]; ++y) {
            for (std::uint32_t x = 0; x < dims[0]; ++x) {
                dispatch(x, y, z, first);
                first = false;
            }
        }
    }
}

} // namespace Vulkan
