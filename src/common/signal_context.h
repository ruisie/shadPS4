// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "common/types.h"

namespace Common {

void* GetXmmPointer(void* ctx, u8 index);

void* GetRip(void* ctx);

void IncrementRip(void* ctx, u64 length);

// Recover a faulting read in an x64 JIT without altering executable code.
// Only the two explicitly supported SRT walker destinations are admitted.
enum class WalkerReadRegister : u8 { Rdi, R10 };
bool SkipWalkerRead(void* ctx, WalkerReadRegister reg, u8 length);

bool IsWriteError(void* ctx);
bool IsExecuteError(void* ctx);

} // namespace Common