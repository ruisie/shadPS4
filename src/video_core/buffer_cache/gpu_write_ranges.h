// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include "video_core/buffer_cache/range_set.h"

namespace VideoCore {

// Tracks exact byte ranges and the order of GPU writes, independently of scheduler ticks.
// The caller serializes all operations, including the corresponding page-state changes.
class GpuWriteRanges {
public:
    void Stamp(VAddr addr, u64 size) {
        if (size != 0) {
            ranges.Set(addr, size, ++generation);
        }
    }

    [[nodiscard]] u64 Capture() const noexcept {
        return generation;
    }

    template <typename Func>
    void ForEachInRange(VAddr addr, u64 size, Func&& func) const {
        ranges.ForEachInRange(addr, size, [&](VAddr start, VAddr end, u64) {
            func(start, end);
        });
    }

    // Do not write an old staging copy over newer GPU writes or ranges already retired
    // by another readback. Only consume bytes represented by this snapshot.
    template <typename Func>
    void Consume(VAddr addr, u64 size, u64 snapshot, Func&& func) {
        ranges.ForEachInRange(addr, size, [&](VAddr start, VAddr end, u64 value) {
            if (value <= snapshot) {
                func(start, end);
            }
        });
        ranges.SubtractIf(addr, size, [&](u64 value) { return value <= snapshot; });
    }

    void Discard(VAddr addr, u64 size) {
        ranges.Subtract(addr, size);
    }

    // CPU uploads can coexist with GPU-owned bytes within a logical page,
    // e.g. after a partial image download. Do not overwrite pending GPU data.
    template <typename Func>
    void ForEachCpuOwnedRange(VAddr addr, u64 size, Func&& func) const {
        ranges.ForEachNotInRange(addr, size, std::forward<Func>(func));
    }

    // addr and size are page aligned. Keep an entire page dirty if even one byte
    // still belongs to an outstanding GPU write.
    template <typename Func>
    void ForEachCleanPage(VAddr addr, u64 size, u64 page_size, Func&& func) const {
        RangeSet dirty_pages;
        ranges.ForEachInRange(addr, size, [&](VAddr start, VAddr end, u64) {
            const auto first = start - start % page_size;
            const auto last = end + (page_size - end % page_size) % page_size;
            dirty_pages.Add(first, last - first);
        });
        dirty_pages.ForEachNotInRange(addr, size, std::forward<Func>(func));
    }

private:
    RangeMap<u64> ranges;
    u64 generation{};
};

} // namespace VideoCore
