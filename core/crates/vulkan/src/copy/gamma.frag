// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

// Display gamma ramp at scanout (crates/vulkan/src/gamma.rs): each pixel of the front buffer
// through the display controller's lookup table, a 1024 x 1 image whose texel i holds the
// output of 10-bit input i per channel (frey_gpu::display::GammaLut).
// Screen coordinates and 10-bit LUT index rounding stay in 32-bit highp; the 8-bit UNORM
// scanout output and LUT fetch results use mediump (RelaxedPrecision) for FP16 export on mobile.
#version 450
#extension GL_GOOGLE_include_directive : require
precision highp float;
precision highp int;

#include "../edram_transfer/edram.glsl"

layout(push_constant) uniform Push {
    uint float10_alias;
} push;
layout(set = 0, binding = 0) uniform sampler2D source;
layout(set = 0, binding = 1) uniform mediump sampler2D ramp;
layout(location = 0) out mediump vec4 color;

const float INPUT_MAX = 1023.0;

mediump float through(float value, int channel) {
    // Scanout indexes the LUT with the ten stored bits. A 7e3 resolve keeps the
    // numeric value in FP16, so e.g. 1.0 must select entry 384, not 1023.
    int index = push.float10_alias != 0u
        ? int(float7e3(value))
        : int(clamp(value, 0.0, 1.0) * INPUT_MAX + 0.5);
    return texelFetch(ramp, ivec2(index, 0), 0)[channel];
}

void main() {
    vec4 texel = texelFetch(source, ivec2(gl_FragCoord.xy), 0);
    color = vec4(through(texel.r, 0), through(texel.g, 1), through(texel.b, 2), 1.0);
}
