// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <vector>

#include <gtest/gtest.h>

#include "common/lru_cache.h"

namespace {

struct Item : Common::LRUNode<> {
    explicit Item(int value_) : value(value_) {}
    int value;
};

using Cache = Common::LRUCache<Item>;

std::vector<int> Values(Cache& cache) {
    std::vector<int> values;
    cache.ForEachItemBelow(100, [&](Item& item) {
        values.push_back(item.value);
        return values.size() > 8; // Bound iteration even if a regression creates a cycle.
    });
    return values;
}

TEST(LruCache, NormalTouchMovesNodeToBack) {
    Cache cache;
    Item a{1}, b{2};
    cache.Insert(a, 0);
    cache.Insert(b, 0);
    cache.Touch(a, 1);
    EXPECT_EQ(Values(cache), (std::vector<int>{2, 1}));
}

TEST(LruCache, DetachedTouchDoesNotCorruptList) {
    Cache cache;
    Item a{1}, b{2};
    cache.Insert(a, 0);
    cache.Insert(b, 0);
    cache.Free(a);
    cache.Touch(a, 5);
    EXPECT_FALSE(a.linked);
    EXPECT_EQ(Values(cache), (std::vector<int>{2}));
}

TEST(LruCache, DoubleFreeIsHarmless) {
    Cache cache;
    Item a{1}, b{2};
    cache.Insert(a, 0);
    cache.Insert(b, 0);
    cache.Free(a);
    cache.Free(a);
    EXPECT_EQ(Values(cache), (std::vector<int>{2}));
}

TEST(LruCache, FreedNodeCanBeExplicitlyReinserted) {
    Cache cache;
    Item a{1}, b{2};
    cache.Insert(a, 0);
    cache.Insert(b, 0);
    cache.Free(a);
    cache.Insert(a, 1);
    cache.Touch(b, 2);
    EXPECT_EQ(Values(cache), (std::vector<int>{1, 2}));
}

} // namespace
