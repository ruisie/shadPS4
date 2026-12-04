// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <memory>
#include <string>

#include <xbyak/xbyak.h>

#include "common/logging/log.h"
#include "core/aerolib/aerolib.h"
#include "core/aerolib/stable_stub_registry.h"
#include "core/aerolib/stubs.h"

namespace Core::AeroLib {

// Helper to provide stub implementations for missing functions
//
// This works by constructing a minimal trampoline for each new stub which then jumps to a common
// handler with its immutable entry pointer as a parameter so nid info can be found

struct StubEntry {
    const NidEntry* nid = nullptr;
    std::string nid_unknown;
    std::unique_ptr<Xbyak::CodeGenerator> code;
};

static StableStubRegistry<StubEntry> g_stub_entries;

static u64 PS4_SYSV_ABI CommonStub(const StubEntry* entry) {
    const auto& e = *entry;
    if (e.nid) {
        LOG_ERROR(Core, "Stub: {} (nid: {}) called, returning zero to {}", e.nid->name, e.nid->nid,
                  __builtin_return_address(0));
    } else {
        LOG_ERROR(Core, "Stub: Unknown (nid: {}) called, returning zero to {}", e.nid_unknown,
                  __builtin_return_address(0));
    }
    return 0;
}

u64 GetStub(const char* nid) {
    const auto* entry = g_stub_entries.GetOrCreate(nid, [&](StubEntry& e) {
        e.nid = FindByNid(nid);
        if (!e.nid) {
            e.nid_unknown = nid;
        }

        e.code = std::make_unique<Xbyak::CodeGenerator>(32, Xbyak::AutoGrow);
        e.code->mov(e.code->rdi, reinterpret_cast<u64>(&e));
        e.code->mov(e.code->rax, reinterpret_cast<u64>(&CommonStub));
        e.code->jmp(e.code->rax);
        e.code->ready();
    });
    return reinterpret_cast<u64>(entry->code->getCode());
}

} // namespace Core::AeroLib
