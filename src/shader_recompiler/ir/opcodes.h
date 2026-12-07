// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <fmt/format.h>
#include <magic_enum/magic_enum.hpp>
#include "common/types.h"
#include "shader_recompiler/ir/type.h"

namespace Shader::IR {

enum class Opcode {
#define OPCODE(name, ...) name,
#include "opcodes.inc"
#undef OPCODE
};

namespace Detail {
struct OpcodeMeta {
    std::string_view name;
    Type type;
    std::array<Type, 6> arg_types;
};

// using enum Type;
constexpr Type Void{Type::Void};
constexpr Type Opaque{Type::Opaque};
constexpr Type ScalarReg{Type::ScalarReg};
constexpr Type VectorReg{Type::VectorReg};
constexpr Type VirtualReg{Type::VirtualReg};
constexpr Type Attribute{Type::Attribute};
constexpr Type Patch{Type::Patch};
constexpr Type U1{Type::U1};
constexpr Type U8{Type::U8};
constexpr Type U16{Type::U16};
constexpr Type U32{Type::U32};
constexpr Type U64{Type::U64};
constexpr Type F16{Type::F16};
constexpr Type F32{Type::F32};
constexpr Type F64{Type::F64};
constexpr Type U32x2{Type::U32x2};
constexpr Type U32x3{Type::U32x3};
constexpr Type U32x4{Type::U32x4};
constexpr Type F16x2{Type::F16x2};
constexpr Type F16x3{Type::F16x3};
constexpr Type F16x4{Type::F16x4};
constexpr Type F32x2{Type::F32x2};
constexpr Type F32x3{Type::F32x3};
constexpr Type F32x4{Type::F32x4};
constexpr Type F64x2{Type::F64x2};
constexpr Type F64x3{Type::F64x3};
constexpr Type F64x4{Type::F64x4};
constexpr Type StringLiteral{Type::StringLiteral};

constexpr OpcodeMeta META_TABLE[]{
#define OPCODE(name_token, type_token, ...)                                                        \
    {                                                                                              \
        .name{#name_token},                                                                        \
        .type = type_token,                                                                        \
        .arg_types{__VA_ARGS__},                                                                   \
    },
#include "opcodes.inc"
#undef OPCODE
};
constexpr size_t CalculateNumArgsOf(Opcode op) {
    const auto& arg_types{META_TABLE[static_cast<size_t>(op)].arg_types};
    return static_cast<size_t>(
        std::distance(arg_types.begin(), std::ranges::find(arg_types, Type::Void)));
}

constexpr u8 NUM_ARGS[]{
#define OPCODE(name_token, type_token, ...) static_cast<u8>(CalculateNumArgsOf(Opcode::name_token)),
#include "opcodes.inc"
#undef OPCODE
};
} // namespace Detail

/// Get return type of an opcode
[[nodiscard]] inline Type TypeOf(Opcode op) noexcept {
    return Detail::META_TABLE[static_cast<size_t>(op)].type;
}

/// Get the number of arguments an opcode accepts
[[nodiscard]] constexpr inline size_t NumArgsOf(Opcode op) noexcept {
    return static_cast<size_t>(Detail::NUM_ARGS[static_cast<size_t>(op)]);
}

/// Get the required type of an argument of an opcode
[[nodiscard]] inline Type ArgTypeOf(Opcode op, size_t arg_index) noexcept {
    return Detail::META_TABLE[static_cast<size_t>(op)].arg_types[arg_index];
}

// The last operand is an explicit per-invocation side-effect predicate.
 // Keeping it in the normal operand list preserves SSA uses and cloning.
[[nodiscard]] constexpr bool HasResourcePredicate(Opcode op) noexcept {
    switch (op) {
    case Opcode::StoreBufferU8:
    case Opcode::StoreBufferU16:
    case Opcode::StoreBufferU32:
    case Opcode::StoreBufferU32x2:
    case Opcode::StoreBufferU32x3:
    case Opcode::StoreBufferU32x4:
    case Opcode::StoreBufferU64:
    case Opcode::StoreBufferF32:
    case Opcode::StoreBufferF32x2:
    case Opcode::StoreBufferF32x3:
    case Opcode::StoreBufferF32x4:
    case Opcode::StoreBufferFormatF32:
    case Opcode::BufferAtomicIAdd32:
    case Opcode::BufferAtomicIAdd64:
    case Opcode::BufferAtomicISub32:
    case Opcode::BufferAtomicISub64:
    case Opcode::BufferAtomicSMin32:
    case Opcode::BufferAtomicSMin64:
    case Opcode::BufferAtomicUMin32:
    case Opcode::BufferAtomicUMin64:
    case Opcode::BufferAtomicFMin32:
    case Opcode::BufferAtomicSMax32:
    case Opcode::BufferAtomicSMax64:
    case Opcode::BufferAtomicUMax32:
    case Opcode::BufferAtomicUMax64:
    case Opcode::BufferAtomicFMax32:
    case Opcode::BufferAtomicInc32:
    case Opcode::BufferAtomicInc64:
    case Opcode::BufferAtomicDec32:
    case Opcode::BufferAtomicDec64:
    case Opcode::BufferAtomicAnd32:
    case Opcode::BufferAtomicAnd64:
    case Opcode::BufferAtomicOr32:
    case Opcode::BufferAtomicOr64:
    case Opcode::BufferAtomicXor32:
    case Opcode::BufferAtomicXor64:
    case Opcode::BufferAtomicRSub32:
    case Opcode::BufferAtomicMaskOr32:
    case Opcode::BufferAtomicSwap32:
    case Opcode::BufferAtomicRSub64:
    case Opcode::BufferAtomicMaskOr64:
    case Opcode::BufferAtomicSwap64:
    case Opcode::BufferAtomicCmpSwap32:
    case Opcode::BufferAtomicCmpSwap64:
    case Opcode::BufferAtomicFCmpSwap32:
    case Opcode::ImageWrite:
    case Opcode::ImageAtomicIAdd32:
    case Opcode::ImageAtomicSMin32:
    case Opcode::ImageAtomicUMin32:
    case Opcode::ImageAtomicSMax32:
    case Opcode::ImageAtomicUMax32:
    case Opcode::ImageAtomicFMax32:
    case Opcode::ImageAtomicFMin32:
    case Opcode::ImageAtomicInc32:
    case Opcode::ImageAtomicDec32:
    case Opcode::ImageAtomicAnd32:
    case Opcode::ImageAtomicOr32:
    case Opcode::ImageAtomicXor32:
    case Opcode::ImageAtomicExchange32:
    case Opcode::ImageAtomicCmpSwap32:
        return true;
    default:
        return false;
    }
}

/// Get the name of an opcode
[[nodiscard]] std::string_view NameOf(Opcode op);

} // namespace Shader::IR

template <>
struct fmt::formatter<Shader::IR::Opcode> {
    constexpr auto parse(format_parse_context& ctx) {
        return ctx.begin();
    }
    template <typename FormatContext>
    auto format(const Shader::IR::Opcode op, FormatContext& ctx) const {
        return fmt::format_to(ctx.out(), "{}", Shader::IR::NameOf(op));
    }
};

template <>
struct magic_enum::customize::enum_range<Shader::IR::Opcode> {
    static constexpr int min = static_cast<int>(Shader::IR::Opcode::Phi);
    static constexpr int max = static_cast<int>(Shader::IR::Opcode::GroupBitwiseXor32);
};