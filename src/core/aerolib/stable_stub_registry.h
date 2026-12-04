// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace Core::AeroLib {

// Entries are initialized under the registry lock and are never moved, changed
// or removed afterwards. A generated trampoline can retain its entry pointer
// without looking up a shared container while another thread registers a stub.
template <typename Entry>
class StableStubRegistry {
public:
    template <typename Init>
    const Entry* GetOrCreate(std::string_view key, Init&& init) {
        std::scoped_lock lock{mutex};
        auto it = entries.lower_bound(key);
        if (it != entries.end() && it->first == key) {
            return it->second.get();
        }
        auto entry = std::make_unique<Entry>();
        std::invoke(std::forward<Init>(init), *entry);
        const auto* result = entry.get();
        entries.emplace_hint(it, std::string{key}, std::move(entry));
        return result;
    }

private:
    std::mutex mutex;
    std::map<std::string, std::unique_ptr<Entry>, std::less<>> entries;
};

} // namespace Core::AeroLib
