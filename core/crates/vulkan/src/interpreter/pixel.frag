// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

#version 450
// Xenos pixel shader interpreter (see common.glsl). Inputs: interpolant n in register n;
// exports 0-3 colours, 61 depth (`shader.rs`). Target masks and RGB exponents use
// the translated pixel shader's uniform layout.

#define PIXEL_STAGE 1
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

// Debugging (FREY_PS_SHOW, as the translator's `show_register`): register shown as colour 0
layout(constant_id = 0) const int SHOW_REGISTER = -1;
layout(constant_id = 1) const int SHOW_COMPONENT = -1;
layout(constant_id = 2) const float SHOW_SCALE = 0.0625;
// Colour export 0 (`interpreter::show_constants`), past every register file
const int SHOW_COLOR_EXPORT = 64;
// Vulkan validates the index after specialization, even in an unreachable branch.
const uint SHOW_REGISTER_INDEX = uint(SHOW_REGISTER) % uint(r.length());
const uint PARAM_GEN_OPENGL_CENTER = 1u << 16u;
// WRITES_DEPTH (a separate module): gl_FragDepth anywhere turns early depth tests off

layout(location = 0) in vec4 i0;
layout(location = 1) in vec4 i1;
layout(location = 2) in vec4 i2;
layout(location = 3) in vec4 i3;
layout(location = 4) in vec4 i4;
layout(location = 5) in vec4 i5;
layout(location = 6) in vec4 i6;
layout(location = 7) in vec4 i7;
layout(location = 8) in vec4 i8;
layout(location = 9) in vec4 i9;
layout(location = 10) in vec4 i10;
layout(location = 11) in vec4 i11;
layout(location = 12) in vec4 i12;
layout(location = 13) in vec4 i13;
layout(location = 14) in vec4 i14;
layout(location = 15) in vec4 i15;
// Separate outputs: Metal (MoltenVK) refuses an output array as colour attachments
layout(location = 0) out vec4 color0;
layout(location = 1) out vec4 color1;
layout(location = 2) out vec4 color2;
layout(location = 3) out vec4 color3;

vec4 color[4];
uint colorsWritten = 0u;
float depth = 0.0;
bool killed = false;

void writeExport(uint index, uint mask, vec4 value, bool live) {
    if (!live) return;
    if (index < 4u) {
        color[index] = mergeMask(color[index], mask, value);
        colorsWritten |= 1u << index;
    } else if (index == 61u && (mask & 1u) != 0u) {
        depth = value.x;
    }
}

// Deferred to the end: every lane keeps running for its quad's derivatives
void killIf(bool condition) { killed = killed || condition; }

void vertexFetchEntry(uint entry, bool live) {}

void main() {
    for (uint i = 16u; i < uint(REGISTER_COUNT); i++) r[i] = vec4(0.0);
    r[0] = i0;
    r[1] = i1;
    r[2] = i2;
    r[3] = i3;
    r[4] = i4;
    r[5] = i5;
    r[6] = i6;
    r[7] = i7;
    r[8] = i8;
    r[9] = i9;
    r[10] = i10;
    r[11] = i11;
    r[12] = i12;
    r[13] = i13;
    r[14] = i14;
    r[15] = i15;
    // The first entry is the header written by interpreter::lower. Match param_gen_value
    // in the translator, including the D3D pixel centre and back-facing X sign.
    uint paramGen = programs.words[push.program.y * ENTRY_WORDS];
    if (paramGen != 0u) {
        float shift = (paramGen & PARAM_GEN_OPENGL_CENTER) != 0u ? 0.0 : 0.5;
        vec2 position = gl_FragCoord.xy - vec2(shift);
        float x = gl_FrontFacing ? position.x : -position.x;
        r[reg((paramGen & 0xFFu) - 1u)] = vec4(x, position.y, 0.0, 0.0);
    }
    for (uint i = 0u; i < 4u; i++) color[i] = vec4(0.0);
    run(push.program.y + 1u, true);
    if (SHOW_REGISTER >= 0 && SHOW_REGISTER <= SHOW_COLOR_EXPORT
            && SHOW_COMPONENT >= -1 && SHOW_COMPONENT < 4 && (colorsWritten & 1u) != 0u) {
        vec4 v = SHOW_REGISTER == SHOW_COLOR_EXPORT ? color[0] : r[SHOW_REGISTER_INDEX];
        if (SHOW_COMPONENT == 0) v = v.xxxx;
        else if (SHOW_COMPONENT == 1) v = v.yyyy;
        else if (SHOW_COMPONENT == 2) v = v.zzzz;
        else if (SHOW_COMPONENT == 3) v = v.wwww;
        color[0] = vec4(v.xyz * SHOW_SCALE, 1.0);
    }
    // Alpha test (`alpha_test`): ALWAYS bypasses comparison, including a NaN alpha.
    vec4 test = constants.c[ALPHA_TEST_VECTOR];
    uint function = uint(test.x);
    if ((colorsWritten & 1u) != 0u && function != 7u) {
        float reference = test.y, alpha = color[0].w;
        bool pass = ((function & 1u) != 0u && reference > alpha) || ((function & 2u) != 0u && alpha == reference)
            || ((function & 4u) != 0u && alpha > reference);
        killed = killed || !pass;
    }
    if (killed) discard;
    uint float10Targets = uint(test.z);
    uint unormTargets = uint(test.w);
    vec4 colorBias = constants.c[COLOR_BIAS_VECTOR];
    for (uint t = 0u; t < 4u; t++) {
        uint target = 1u << t;
        if ((colorsWritten & target) != 0u) {
            color[t] *= vec4(vec3(colorBias[t]), 1.0);
            if ((float10Targets & target) != 0u) color[t] = clamp(color[t], vec4(0.0), vec4(31.875, 31.875, 31.875, 1.0));
            else if ((unormTargets & target) != 0u) color[t] = clamp(color[t], vec4(0.0), vec4(1.0));
        }
    }
    color0 = color[0];
    color1 = color[1];
    color2 = color[2];
    color3 = color[3];
#ifdef WRITES_DEPTH
    gl_FragDepth = depth;
#endif
}
