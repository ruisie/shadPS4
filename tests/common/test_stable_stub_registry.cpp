// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <atomic>
#include <thread>
#include <vector>
#include <gtest/gtest.h>
#include "core/aerolib/stable_stub_registry.h"

namespace {

struct Entry {
    std::string id;
    const Entry* self{};
};

TEST(StableStubRegistry, ConcurrentRegistrationKeepsPublishedEntriesStable) {
    Core::AeroLib::StableStubRegistry<Entry> registry;
    std::atomic<unsigned> initializations{};
    std::atomic<bool> valid{true};
    const auto get = [&](std::string_view key) {
        return registry.GetOrCreate(key, [&](Entry& entry) {
            ++initializations;
            entry.id = key;
            entry.self = &entry;
        });
    };

    const auto* anchor = get("anchor");
    std::array<const Entry*, 10000> pointers{};
    for (size_t i = 0; i < pointers.size(); ++i) {
        pointers[i] = get(std::to_string(i));
    }

    std::vector<std::jthread> workers;
    for (unsigned t = 0; t < 8; ++t) {
        workers.emplace_back([&] {
            for (size_t i = 0; i < pointers.size(); ++i) {
                const auto key = std::to_string(i);
                const auto* entry = get(key);
                if (entry != pointers[i] || entry->self != entry || entry->id != key) {
                    valid = false;
                }
            }
            for (unsigned i = 0; i < 1000; ++i) {
                const auto key = "new-" + std::to_string(i);
                const auto* entry = get(key);
                if (entry->self != entry || entry->id != key ||
                    get("anchor") != anchor || anchor->id != "anchor") {
                    valid = false;
                }
            }
        });
    }
    workers.clear();
    EXPECT_TRUE(valid.load());
    EXPECT_EQ(initializations.load(), 11001u);
    EXPECT_EQ(anchor->self, anchor);
}

} // namespace
