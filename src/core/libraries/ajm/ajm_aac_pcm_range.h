// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace Libraries::Ajm {

struct AacPcmRange {
    std::uint32_t skipped_frames;
    std::size_t offset;
    std::size_t count;
};

// FDK reports frameSize after SBR processing; aacSamplesPerFrame refers to
// the AAC core and is not the number of decoded output samples.
constexpr std::optional<AacPcmRange> GetAacPcmRange(
    int frame_size, int channels, std::uint32_t skip_frames,
    std::optional<std::uint32_t> remaining_frames, std::size_t capacity) {
    if (frame_size <= 0 || channels <= 0 || channels > 8 ||
        std::size_t(frame_size) > capacity / std::size_t(channels)) {
        return std::nullopt;
    }
    const auto frames = static_cast<std::uint32_t>(frame_size);
    const auto skip = std::min(skip_frames, frames);
    const auto count = std::min(remaining_frames.value_or(frames), frames - skip);
    return AacPcmRange{skip, std::size_t(skip) * channels, std::size_t(count) * channels};
}

} // namespace Libraries::Ajm
