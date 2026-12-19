// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#version 450

#extension GL_ARB_shader_viewport_layer_array : require

layout(set = 0, binding = 0, std430) readonly buffer DepthSamples {
    uint values[];
};
layout(push_constant) uniform Parameters {
    uint width;
    uint samples;
    uint bit;
    uint origin_x;
    uint origin_y;
    uint height;
    uint layers;
} params;

void main() {
    uvec2 pixel = uvec2(gl_FragCoord.xy) - uvec2(params.origin_x, params.origin_y);
    if (pixel.x >= params.width || pixel.y >= params.height)
        discard;
    uint layer = uint(gl_Layer);
    if (layer >= params.layers)
        discard;
    uint depth = values[((layer * params.height + pixel.y) * params.width + pixel.x) *
                        params.samples + uint(gl_SampleID)];
#ifdef STENCIL_WRITEBACK
    // The attachment pass inverts only this bit; unchanged samples are discarded.
    if ((depth & params.bit) == 0u)
        discard;
#else
    if (depth == 0xffffffffu)
        discard;
#ifdef DEPTH_UNORM16
    gl_FragDepth = float(depth) / 65535.0;
#elif defined(DEPTH_UNORM24)
    gl_FragDepth = float(depth) / 16777215.0;
#else
    gl_FragDepth = uintBitsToFloat(depth);
#endif
#endif
}
