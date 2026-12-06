// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/arch.h"
#include "common/signal_context.h"

#ifdef _WIN32
#include <windows.h>
#elif defined(__FreeBSD__)
#include <machine/npx.h>
#include <sys/ucontext.h>
#else
#include <sys/ucontext.h>
#endif

namespace Common {

void* GetRip(void* ctx) {
#if defined(_WIN32)
    return (void*)((EXCEPTION_POINTERS*)ctx)->ContextRecord->Rip;
#elif defined(__APPLE__) && defined(ARCH_X86_64)
    return (void*)((ucontext_t*)ctx)->uc_mcontext->__ss.__rip;
#elif defined(__APPLE__) && defined(ARCH_ARM64)
    return (void*)((ucontext_t*)ctx)->uc_mcontext->__ss.__pc;
#elif defined(__FreeBSD__)
    return (void*)((ucontext_t*)ctx)->uc_mcontext.mc_rip;
#elif defined(ARCH_X86_64)
    return (void*)((ucontext_t*)ctx)->uc_mcontext.gregs[REG_RIP];
#else
#error "Unsupported architecture"
#endif
}

bool SkipWalkerRead(void* ctx, WalkerReadRegister reg, u8 length) {
    if (!ctx || length == 0 || length > 15) {
        return false;
    }
#if defined(_WIN32) && defined(ARCH_X86_64)
    auto* state = static_cast<EXCEPTION_POINTERS*>(ctx)->ContextRecord;
    if (reg == WalkerReadRegister::Rdi) {
        state->Rdi = 0;
    } else {
        state->R10 = 0;
    }
    state->Rip += length;
    return true;
#elif defined(__APPLE__) && defined(ARCH_X86_64)
    auto& state = static_cast<ucontext_t*>(ctx)->uc_mcontext->__ss;
    if (reg == WalkerReadRegister::Rdi) {
        state.__rdi = 0;
    } else {
        state.__r10 = 0;
    }
    state.__rip += length;
    return true;
#elif defined(__FreeBSD__) && defined(ARCH_X86_64)
    auto& state = static_cast<ucontext_t*>(ctx)->uc_mcontext;
    if (reg == WalkerReadRegister::Rdi) {
        state.mc_rdi = 0;
    } else {
        state.mc_r10 = 0;
    }
    state.mc_rip += length;
    return true;
#elif defined(ARCH_X86_64)
    auto& state = static_cast<ucontext_t*>(ctx)->uc_mcontext;
    state.gregs[reg == WalkerReadRegister::Rdi ? REG_RDI : REG_R10] = 0;
    state.gregs[REG_RIP] += length;
    return true;
#else
    return false;
#endif
}

bool IsWriteError(void* ctx) {
#if defined(_WIN32)
    return ((EXCEPTION_POINTERS*)ctx)->ExceptionRecord->ExceptionInformation[0] == 1;
#elif defined(__APPLE__) && defined(ARCH_X86_64)
    return ((ucontext_t*)ctx)->uc_mcontext->__es.__err & 0x2;
#elif defined(__APPLE__) && defined(ARCH_ARM64)
    return ((ucontext_t*)ctx)->uc_mcontext->__es.__esr & 0x40;
#elif defined(__FreeBSD__) && defined(ARCH_X86_64)
    return ((ucontext_t*)ctx)->uc_mcontext.mc_err & 0x2;
#elif defined(ARCH_X86_64)
    return ((ucontext_t*)ctx)->uc_mcontext.gregs[REG_ERR] & 0x2;
#else
#error "Unsupported architecture"
#endif
}

bool IsExecuteError(void* ctx) {
#if defined(_WIN32)
    return ((EXCEPTION_POINTERS*)ctx)->ExceptionRecord->ExceptionInformation[0] == 0xf;
#elif defined(__APPLE__) && defined(ARCH_X86_64)
    return ((ucontext_t*)ctx)->uc_mcontext->__es.__err & 0x10;
#elif defined(__FreeBSD__) && defined(ARCH_X86_64)
    return ((ucontext_t*)ctx)->uc_mcontext.mc_err & 0x10;
#elif defined(ARCH_X86_64)
    return ((ucontext_t*)ctx)->uc_mcontext.gregs[REG_ERR] & 0x10;
#else
#error "Unsupported architecture"
#endif
}

} // namespace Common
