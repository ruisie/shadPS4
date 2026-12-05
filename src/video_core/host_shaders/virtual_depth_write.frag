// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#version 450

layout(set = 0, binding = 0, std430) readonly buffer DepthSamples {
    uint values[];
};
layout(push_constant) uniform Parameters {
    uint width;
    uint samples;
} params;

void main() {
    uvec2 pixel = uvec2(gl_FragCoord.xy);
    uint depth = values[(pixel.y * params.width + pixel.x) * params.samples + uint(gl_SampleID)];
    if (depth == 0xffffffffu)
        discard;
    gl_FragDepth = uintBitsToFloat(depth);
}
