// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
// Partition and BC6H endpoint layout tables derived from bcdec v0.985,
// Copyright (c) 2022 Sergii Kudlai, under the MIT license (see below).
// https://github.com/iOrange/bcdec/blob/80859ed3b7afb1c527a2a99d70c61457bea72d0c/bcdec.h
#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <utility>

namespace Shader::Virtual::Texture::Bptc {
using Block = std::array<std::array<float, 4>, 16>;
using Bytes = std::span<const std::uint8_t, 16>;

// Byte-addressed little-endian reader: no alignment or native endian dependency.
struct Reader {
    Bytes bytes;
    unsigned pos = 0;
    constexpr unsigned Read(unsigned n, bool reverse = false) {
        if (pos > 128 || n > 128 - pos || n > 16) {
            pos = 129;
            return 0;
        }
        unsigned v = 0;
        for (unsigned i = 0; i < n; ++i, ++pos) {
            const unsigned bit = (bytes[pos / 8] >> (pos % 8)) & 1u;
            v |= bit << (reverse ? n - 1 - i : i);
        }
        return v;
    }
};
struct Partition {
    std::uint32_t labels;
    std::uint16_t anchors;
    constexpr unsigned Subset(unsigned i) const {
        return (labels >> (2 * i)) & 3u;
    }
    constexpr unsigned Anchor(unsigned i) const {
        return (anchors >> i) & 1u;
    }
};
inline constexpr Partition Single{0, 1};
// Two-subset partitions 0..63 (BC6H uses 0..31), then three-subset partitions.
inline constexpr std::array<Partition, 128> Partitions{{
    {0x50505050, 0x8001}, {0x40404040, 0x8001}, {0x54545454, 0x8001}, {0x54505040, 0x8001},
    {0x50404000, 0x8001}, {0x55545450, 0x8001}, {0x55545040, 0x8001}, {0x54504000, 0x8001},
    {0x50400000, 0x8001}, {0x55555450, 0x8001}, {0x55544000, 0x8001}, {0x54400000, 0x8001},
    {0x55555440, 0x8001}, {0x55550000, 0x8001}, {0x55555500, 0x8001}, {0x55000000, 0x8001},
    {0x55150100, 0x8001}, {0x00004054, 0x0005}, {0x15010000, 0x0101}, {0x00405054, 0x0005},
    {0x00004050, 0x0005}, {0x15050100, 0x0101}, {0x05010000, 0x0101}, {0x40505054, 0x8001},
    {0x00404050, 0x0005}, {0x05010100, 0x0101}, {0x14141414, 0x0005}, {0x05141450, 0x0005},
    {0x01155440, 0x0101}, {0x00555500, 0x0101}, {0x15014054, 0x0005}, {0x05414150, 0x0005},
    {0x44444444, 0x8001}, {0x55005500, 0x8001}, {0x11441144, 0x0041}, {0x05055050, 0x0101},
    {0x05500550, 0x0005}, {0x11114444, 0x0101}, {0x41144114, 0x8001}, {0x44111144, 0x8001},
    {0x15055054, 0x0005}, {0x01055040, 0x0101}, {0x05041050, 0x0005}, {0x05455150, 0x0005},
    {0x14414114, 0x0005}, {0x50050550, 0x8001}, {0x41411414, 0x8001}, {0x00141400, 0x0041},
    {0x00041504, 0x0041}, {0x00105410, 0x0005}, {0x10541000, 0x0041}, {0x04150400, 0x0101},
    {0x50410514, 0x8001}, {0x41051450, 0x8001}, {0x05415014, 0x0005}, {0x14054150, 0x0005},
    {0x41050514, 0x8001}, {0x41505014, 0x8001}, {0x40011554, 0x8001}, {0x54150140, 0x8001},
    {0x50505500, 0x8001}, {0x00555050, 0x0005}, {0x15151010, 0x0005}, {0x54540404, 0x8001},
    {0xaa685050, 0x8009}, {0x6a5a5040, 0x0109}, {0x5a5a4200, 0x8101}, {0x5450a0a8, 0x8009},
    {0xa5a50000, 0x8101}, {0xa0a05050, 0x8009}, {0x5555a0a0, 0x8009}, {0x5a5a5050, 0x8101},
    {0xaa550000, 0x8101}, {0xaa555500, 0x8101}, {0xaaaa5500, 0x8041}, {0x90909090, 0x8041},
    {0x94949494, 0x8041}, {0xa4a4a4a4, 0x8021}, {0xa9a59450, 0x8009}, {0x2a0a4250, 0x0109},
    {0xa5945040, 0x8009}, {0x0a425054, 0x0109}, {0xa5a5a500, 0x8101}, {0x55a0a0a0, 0x8009},
    {0xa8a85454, 0x8009}, {0x6a6a4040, 0x0109}, {0xa4a45000, 0x8041}, {0x1a1a0500, 0x0501},
    {0x0050a4a4, 0x0029}, {0xaaa59090, 0x8101}, {0x14696914, 0x0141}, {0x69691400, 0x0441},
    {0xa08585a0, 0x8101}, {0xaa821414, 0x8021}, {0x50a4a450, 0x8401}, {0x6a5a0200, 0x8101},
    {0xa9a58000, 0x8101}, {0x5090a0a8, 0x8009}, {0xa8a09050, 0x8009}, {0x24242424, 0x0421},
    {0x00aa5500, 0x0441}, {0x24924924, 0x0501}, {0x24499224, 0x0301}, {0x50a50a50, 0x8401},
    {0x500aa550, 0x8041}, {0xaaaa4444, 0x8009}, {0x66660000, 0x8101}, {0xa5a0a5a0, 0x8021},
    {0x50a050a0, 0x8009}, {0x69286928, 0x8041}, {0x44aaaa44, 0x8041}, {0x66666600, 0x8101},
    {0xaa444444, 0x8009}, {0x54a854a8, 0x8009}, {0x95809580, 0x8021}, {0x96969600, 0x8021},
    {0xa85454a8, 0x8021}, {0x80959580, 0x8101}, {0xaa141414, 0x8021}, {0x96960000, 0x8401},
    {0xaaaa1414, 0x8021}, {0xa05050a0, 0x8401}, {0xa0a5a5a0, 0x8101}, {0x96000000, 0xa001},
    {0x40804080, 0x8009}, {0xa9a8a9a8, 0x9001}, {0xaaaaaa44, 0x8009}, {0x2a4a5254, 0x0109},
}};
inline constexpr std::array<unsigned, 4> W2{0, 21, 43, 64};
inline constexpr std::array<unsigned, 8> W3{0, 9, 18, 27, 37, 46, 55, 64};
inline constexpr std::array<unsigned, 16> W4{0,  4,  9,  13, 17, 21, 26, 30,
                                             34, 38, 43, 47, 51, 55, 60, 64};
constexpr int Weight(unsigned bits, unsigned index) {
    return static_cast<int>(bits == 2 ? W2[index] : bits == 3 ? W3[index] : W4[index]);
}
constexpr int Interpolate(int a, int b, int w) {
    // C++20 defines signed right shift as arithmetic, including negative HDR values.
    return (a * (64 - w) + b * w + 32) >> 6;
}
constexpr unsigned Expand8(unsigned v, unsigned n) {
    const unsigned hi = v << (8 - n);
    return hi | (hi >> n);
}

inline bool DecodeBC7(Bytes bytes, Block& out) {
    Reader r{bytes};
    unsigned mode = 0;
    while (mode < 8 && r.Read(1) == 0)
        ++mode;
    if (mode == 8) {
        out.fill({0, 0, 0, 0}); // Reserved encoding: transparent black.
        return true;
    }
    constexpr unsigned rgb_bits[]{4, 6, 5, 7, 5, 7, 7, 5};
    constexpr unsigned alpha_bits[]{0, 0, 0, 0, 6, 8, 7, 5};
    constexpr unsigned subset_count[]{3, 2, 3, 2, 1, 1, 1, 2};
    constexpr unsigned primary_bits[]{3, 3, 2, 2, 2, 2, 4, 2};
    constexpr unsigned secondary_bits[]{0, 0, 0, 0, 3, 2, 0, 0};
    const unsigned subsets = subset_count[mode], count = subsets * 2;
    const Partition part =
        subsets == 1 ? Single : Partitions[(subsets == 3 ? 64 : 0) + r.Read(mode == 0 ? 4 : 6)];
    const unsigned rotation = mode == 4 || mode == 5 ? r.Read(2) : 0;
    const bool select = mode == 4 && r.Read(1);
    const bool pbits = (0xcbu >> mode) & 1u;
    std::array<std::array<unsigned, 4>, 6> ep{};
    for (unsigned c = 0; c < 4; ++c) {
        const unsigned n = c == 3 ? alpha_bits[mode] : rgb_bits[mode];
        if (n)
            for (unsigned e = 0; e < count; ++e)
                ep[e][c] = r.Read(n);
    }
    if (pbits) {
        unsigned p = 0;
        for (unsigned e = 0; e < count; ++e) {
            if (mode != 1 || e % 2 == 0)
                p = r.Read(1);
            for (auto& v : ep[e])
                v = (v << 1) | p;
        }
    }
    for (unsigned e = 0; e < count; ++e) {
        for (unsigned c = 0; c < 3; ++c)
            ep[e][c] = Expand8(ep[e][c], rgb_bits[mode] + pbits);
        ep[e][3] = alpha_bits[mode] ? Expand8(ep[e][3], alpha_bits[mode] + pbits) : 255;
    }
    const unsigned n1 = primary_bits[mode], n2 = secondary_bits[mode];
    std::array<unsigned, 16> primary{};
    for (unsigned i = 0; i < 16; ++i)
        primary[i] = r.Read(n1 - part.Anchor(i));
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned secondary = n2 ? r.Read(n2 - (i == 0)) : 0;
        const unsigned e = part.Subset(i) * 2;
        std::array<unsigned, 4> rgba{};
        for (unsigned c = 0; c < 4; ++c) {
            const bool second = n2 && (c == 3 ? !select : select);
            rgba[c] = Interpolate(ep[e][c], ep[e + 1][c],
                                  Weight(second ? n2 : n1, second ? secondary : primary[i]));
        }
        if (rotation)
            std::swap(rgba[3], rgba[rotation - 1]);
        for (unsigned c = 0; c < 4; ++c)
            out[i][c] = static_cast<float>(rgba[c]) / 255.f;
    }
    return r.pos == 128;
}

// BC6H endpoint bit fields. Each descriptor encodes channel*4+endpoint,
// reverse flag, destination shift and field length; zero terminates a row.
inline constexpr std::array<std::array<std::uint16_t, 24>, 14> Layout{{
    {0x6081, 0xa081, 0xb081, 0x000a, 0x400a, 0x800a, 0x1005, 0x7081, 0x6004, 0x5005, 0xb001, 0x7004,
     0x9005, 0xb021, 0xa004, 0x2005, 0xb041, 0x3005, 0xb061},
    {0x60a1, 0x7081, 0x70a1, 0x0007, 0xb001, 0xb021, 0xa081, 0x4007, 0xa0a1, 0xb041, 0x6081, 0x8007,
     0xb061, 0xb0a1, 0xb081, 0x1006, 0x6004, 0x5006, 0x7004, 0x9006, 0xa004, 0x2006, 0x3006},
    {0x000a, 0x400a, 0x800a, 0x1005, 0x0141, 0x6004, 0x5004, 0x4141, 0xb001, 0x7004, 0x9004, 0x8141,
     0xb021, 0xa004, 0x2005, 0xb041, 0x3005, 0xb061},
    {0x000a, 0x400a, 0x800a, 0x1004, 0x0141, 0x7081, 0x6004, 0x5005, 0x4141, 0x7004,
     0x9004, 0x8141, 0xb021, 0xa004, 0x2004, 0xb001, 0xb041, 0x3004, 0x6081, 0xb061},
    {0x000a, 0x400a, 0x800a, 0x1004, 0x0141, 0xa081, 0x6004, 0x5004, 0x4141, 0xb001,
     0x7004, 0x9005, 0x8141, 0xa004, 0x2004, 0xb021, 0xb041, 0x3004, 0xb081, 0xb061},
    {0x0009, 0xa081, 0x4009, 0x6081, 0x8009, 0xb081, 0x1005, 0x7081, 0x6004, 0x5005, 0xb001, 0x7004,
     0x9005, 0xb021, 0xa004, 0x2005, 0xb041, 0x3005, 0xb061},
    {0x0008, 0x7081, 0xa081, 0x4008, 0xb041, 0x6081, 0x8008, 0xb061, 0xb081, 0x1006, 0x6004, 0x5005,
     0xb001, 0x7004, 0x9005, 0xb021, 0xa004, 0x2006, 0x3006},
    {0x0008, 0xb001, 0xa081, 0x4008, 0x60a1, 0x6081, 0x8008, 0x70a1, 0xb081, 0x1005, 0x7081,
     0x6004, 0x5006, 0x7004, 0x9005, 0xb021, 0xa004, 0x2005, 0xb041, 0x3005, 0xb061},
    {0x0008, 0xb021, 0xa081, 0x4008, 0xa0a1, 0x6081, 0x8008, 0xb0a1, 0xb081, 0x1005, 0x7081,
     0x6004, 0x5005, 0xb001, 0x7004, 0x9006, 0xa004, 0x2005, 0xb041, 0x3005, 0xb061},
    {0x0006, 0x7081, 0xb001, 0xb021, 0xa081, 0x4006, 0x60a1, 0xa0a1, 0xb041, 0x6081, 0x8006, 0x70a1,
     0xb061, 0xb0a1, 0xb081, 0x1006, 0x6004, 0x5006, 0x7004, 0x9006, 0xa004, 0x2006, 0x3006},
    {0x000a, 0x400a, 0x800a, 0x100a, 0x500a, 0x900a},
    {0x000a, 0x400a, 0x800a, 0x1009, 0x0141, 0x5009, 0x4141, 0x9009, 0x8141},
    {0x000a, 0x400a, 0x800a, 0x1008, 0x0942, 0x5008, 0x4942, 0x9008, 0x8942},
    {0x000a, 0x400a, 0x800a, 0x1004, 0x0946, 0x5004, 0x4946, 0x9004, 0x8946},
}};
inline constexpr std::array<unsigned, 14> ModeCode{0,  1,  2,  6, 10, 14, 18,
                                                   22, 26, 30, 3, 7,  11, 15};
static_assert([] {
    for (unsigned i = 0; i < Partitions.size(); ++i) {
        const unsigned count = i < 64 ? 2 : 3;
        unsigned anchors = 0;
        for (unsigned p = 0; p < 16; ++p) {
            const auto part = Partitions[i];
            if (part.Subset(p) >= count)
                return false;
            if (part.Anchor(p)) {
                if (anchors & (1u << part.Subset(p)))
                    return false;
                anchors |= 1u << part.Subset(p);
            }
        }
        if (anchors != (1u << count) - 1)
            return false;
    }
    for (unsigned m = 0; m < Layout.size(); ++m) {
        unsigned bits = 0;
        for (unsigned field : Layout[m]) {
            if (!field)
                break;
            const unsigned n = field & 31u, shift = (field >> 5) & 63u;
            if (!n || n + shift > 16 || (field >> 12) >= 12)
                return false;
            bits += n;
        }
        if (bits != (m < 2 ? 75u : m < 10 ? 72u : 60u))
            return false;
    }
    return true;
}());
inline constexpr unsigned BaseBits[]{10, 7, 11, 11, 11, 9, 8, 8, 8, 6, 10, 11, 12, 16};
inline constexpr unsigned DeltaBits[3][14]{
    {5, 6, 5, 4, 4, 5, 6, 5, 5, 6, 10, 9, 8, 4},
    {5, 6, 4, 5, 4, 5, 5, 6, 5, 6, 10, 9, 8, 4},
    {5, 6, 4, 4, 5, 5, 5, 5, 6, 6, 10, 9, 8, 4},
};
constexpr int SignExtend(unsigned v, unsigned bits) {
    const unsigned sign = 1u << (bits - 1);
    return static_cast<int>(v ^ sign) - static_cast<int>(sign);
}
constexpr int Unquantize(int v, unsigned bits, bool snorm) {
    if (!snorm) {
        if (bits >= 15 || v == 0)
            return v;
        if (v == (1 << bits) - 1)
            return 65535;
        return ((v * 65536) + 32768) >> bits;
    }
    if (bits >= 16 || v == 0)
        return v;
    const int mag = v < 0 ? -v : v;
    const int q = mag >= (1 << (bits - 1)) - 1 ? 32767 : ((mag * 32768) + 16384) >> (bits - 1);
    return v < 0 ? -q : q;
}
constexpr unsigned Finish(int v, bool snorm) {
    if (!snorm)
        return static_cast<unsigned>(v * 31 >> 6);
    const unsigned mag = static_cast<unsigned>(v < 0 ? -v : v) * 31 >> 5;
    return (v < 0 && mag ? 0x8000u : 0u) | mag;
}
constexpr float HalfToFloat(unsigned h) {
    const unsigned sign = (h & 0x8000u) << 16;
    const unsigned exp = (h >> 10) & 31u, mant = h & 1023u;
    if (exp == 0) {
        if (!mant)
            return std::bit_cast<float>(sign);
        const unsigned top = std::bit_width(mant) - 1;
        return std::bit_cast<float>(sign | ((top + 103) << 23) |
                                    ((mant << (23 - top)) & 0x7fffffu));
    }
    return std::bit_cast<float>(sign | ((exp == 31 ? 255u : exp + 112) << 23) | (mant << 13));
}
inline bool DecodeBC6H(Bytes bytes, Block& out, bool signed_format) {
    Reader r{bytes};
    unsigned code = r.Read(2);
    if (code > 1)
        code |= r.Read(3) << 2;
    unsigned mode = 0;
    while (mode < ModeCode.size() && ModeCode[mode] != code)
        ++mode;
    if (mode == ModeCode.size()) {
        out.fill({0, 0, 0, 1}); // Reserved HDR mode: opaque black.
        return true;
    }
    std::array<std::array<int, 4>, 3> ep{};
    for (unsigned field : Layout[mode]) {
        if (!field)
            break;
        const unsigned slot = field >> 12;
        ep[slot / 4][slot % 4] |= r.Read(field & 31u, field & 0x800u) << ((field >> 5) & 63u);
    }
    const unsigned count = mode < 10 ? 4 : 2;
    const Partition part = mode < 10 ? Partitions[r.Read(5)] : Single;
    const unsigned n = mode < 10 ? 3 : 4;
    const bool delta = mode != 9 && mode != 10;
    const unsigned bits = BaseBits[mode];
    for (unsigned c = 0; c < 3; ++c) {
        if (signed_format)
            ep[c][0] = SignExtend(ep[c][0], bits);
        for (unsigned e = 1; e < count; ++e) {
            int v = ep[c][e];
            if (delta || signed_format)
                v = SignExtend(v, DeltaBits[c][mode]);
            if (delta) {
                const unsigned wrapped = static_cast<unsigned>(v + ep[c][0]) & ((1u << bits) - 1);
                v = signed_format ? SignExtend(wrapped, bits) : static_cast<int>(wrapped);
            }
            ep[c][e] = v;
        }
        for (unsigned e = 0; e < count; ++e)
            ep[c][e] = Unquantize(ep[c][e], bits, signed_format);
    }
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned e = part.Subset(i) * 2;
        const int w = Weight(n, r.Read(n - part.Anchor(i)));
        for (unsigned c = 0; c < 3; ++c)
            out[i][c] = HalfToFloat(Finish(Interpolate(ep[c][e], ep[c][e + 1], w), signed_format));
        out[i][3] = 1.f;
    }
    return r.pos == 128;
}
} // namespace Shader::Virtual::Texture::Bptc

/*
MIT License
Copyright (c) 2022 Sergii Kudlai
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
