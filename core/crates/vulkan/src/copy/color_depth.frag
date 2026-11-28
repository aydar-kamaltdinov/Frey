// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

// 8:8:8:8 colour read as depth (crates/vulkan/src/depth_color.rs, `ColorDepthPipeline`): the
// reverse of depth_color.frag. EDRAM is one memory, so colour drawn at a depth buffer's place
// is that buffer's D24S8 bits: depth in the top 24 (A, R, G from the top, as RB_COLOR_CLEAR
// orders the bytes), stencil in the low 8 (B, not written here). Within each EDRAM tile
// (80 pixels wide at one sample) the depth surface keeps its two 40-pixel halves the other
// way round from a colour surface: Fallout: New Vegas's depth restored through colour came
// out in 40-pixel strips, each its neighbour's (seams 20 times the steps inside the strips;
// with the halves swapped they matched them).
#version 450

layout(set = 0, binding = 0) uniform sampler2D color;
// EDRAM tile width in pixels at one sample
const int TILE_WIDTH = 80;
layout(push_constant) uniform Push {
    uint floating_depth;
} push;

// AMD R6xx NUMBER_FLOAT: unsigned E4M20, exponent bias 15 (as depth_color.rs `clear_depth`)
float from_float24(uint bits) {
    uint exponent = bits >> 20u;
    uint mantissa = bits & 0xFFFFFu;
    if (exponent == 0u) return float(mantissa) * exp2(-34.0);
    return min(uintBitsToFloat(((exponent + 112u) << 23u) | (mantissa << 3u)), 1.0);
}

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    at.x = (at.x / TILE_WIDTH) * TILE_WIDTH + (at.x % TILE_WIDTH + TILE_WIDTH / 2) % TILE_WIDTH;
    vec4 value = texelFetch(color, at, 0);
    uvec4 bytes = uvec4(round(clamp(value, 0.0, 1.0) * 255.0));
    uint depth = (bytes.a << 16u) | (bytes.r << 8u) | bytes.g;
    gl_FragDepth = push.floating_depth != 0u ? from_float24(depth) : float(depth) / 16777215.0;
}
