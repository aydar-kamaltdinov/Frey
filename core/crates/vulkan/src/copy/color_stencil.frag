// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

// 8:8:8:8 colour read as stencil (crates/vulkan/src/depth_color.rs, `ColorDepthPipeline`): the
// stencil byte of the D24S8 bits colour drawn at a depth buffer's place holds (B, as
// color_depth.frag reads the depth from A, R, G), written one bit a pass without shader stencil
// export: the pass for bit `bit` keeps only the pixels whose stencil byte has it, and the
// pipeline writes the reference (all ones) through the write mask of that bit; `bit` 8 is the
// pass before them that writes zero everywhere. Pixels are found as color_depth.frag finds
// them (the 40-pixel halves of each EDRAM tile swapped).
#version 450

layout(set = 0, binding = 0) uniform sampler2D color;
// EDRAM tile width in pixels at one sample
const int TILE_WIDTH = 80;
// The pass that clears the area's stencil (no pixel left out)
const uint CLEAR_PASS = 8u;
layout(push_constant) uniform Push {
    uint floating_depth;
    uint bit;
} push;

void main() {
    if (push.bit >= CLEAR_PASS) {
        return;
    }
    ivec2 at = ivec2(gl_FragCoord.xy);
    at.x = (at.x / TILE_WIDTH) * TILE_WIDTH + (at.x % TILE_WIDTH + TILE_WIDTH / 2) % TILE_WIDTH;
    vec4 value = texelFetch(color, at, 0);
    uint stencil = uint(round(clamp(value.b, 0.0, 1.0) * 255.0));
    if (((stencil >> push.bit) & 1u) == 0u) {
        discard;
    }
}
