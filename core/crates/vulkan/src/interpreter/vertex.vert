// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

#version 450
// Xenos vertex shader interpreter (see common.glsl). Exports: 62 position, 63 point size,
// 0-15 interpolants (`shader.rs`); position goes through the same viewport transform.

#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(set = 0, binding = 1) readonly buffer Vertices { uint words[]; } vertices;
layout(set = 0, binding = 2) readonly buffer Cache { uint words[]; } cache;

// Separate outputs: a translated pixel shader declares separate inputs (an array here made
// Adreno refuse the pipeline)
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
layout(location = 4) out vec4 o4;
layout(location = 5) out vec4 o5;
layout(location = 6) out vec4 o6;
layout(location = 7) out vec4 o7;
layout(location = 8) out vec4 o8;
layout(location = 9) out vec4 o9;
layout(location = 10) out vec4 o10;
layout(location = 11) out vec4 o11;
layout(location = 12) out vec4 o12;
layout(location = 13) out vec4 o13;
layout(location = 14) out vec4 o14;
layout(location = 15) out vec4 o15;

vec4 rawPosition = vec4(0.0, 0.0, 0.0, 1.0);
vec4 rawPointSize = vec4(0.0);
vec4 written[16];

void writeExport(uint index, uint mask, vec4 value, bool live) {
    if (!live) return;
    if (index == 62u) rawPosition = mergeMask(rawPosition, mask, value);
    else if (index == 63u) rawPointSize = mergeMask(rawPointSize, mask, value);
    else if (index < 16u) written[index] = mergeMask(written[index], mask, value);
}

void killIf(bool condition) {}

uint vertexWord(uint base, bool inCache, uint at) {
    return inCache ? cache.words[at] : vertices.words[at];
}

// Mini fetches can overwrite the source register before fetching the next field.
const uint VERTEX_REUSE_INDEX = 1u << 22u;
uint vertexFetchIndex = 0u;

// VFETCH (`vertex_fetch`): slot, stride and field layout resolved by `interpreter.rs`
void vertexFetchEntry(uint entry, bool live) {
    if (!live) return;
    uint at = entry * ENTRY_WORDS;
    uint slot = programs.words[at + 4u];
    uint layout_ = programs.words[at + 5u];
    uint stride = layout_ & 0xFFFFu;
    uint count = (layout_ >> 16u) & 7u;
    bool half_ = ((layout_ >> 20u) & 1u) != 0u;
    bool float32 = ((layout_ >> 21u) & 1u) != 0u;
    if ((layout_ & VERTEX_REUSE_INDEX) == 0u) {
        vec4 source = r[reg(bits(5u, 6u))];
        vertexFetchIndex = uint(floor(source[bits(30u, 2u)]));
    }
    uint base = push.slots[slot / 4u][slot % 4u];
    bool inCache = ((push.program.w >> (SLOTS_IN_CACHE_SHIFT + slot)) & 1u) != 0u;
    uint first = base + vertexFetchIndex * stride + bits(72u, 22u);
    bool signed_ = bit(44u);
    bool integer = bit(45u);
    vec4 components = vec4(0.0);
    for (uint k = 0u; k < count; k++) {
        if (float32) {
            components[k] = uintBitsToFloat(vertexWord(base, inCache, first + k));
            continue;
        }
        uint field = (programs.words[at + 6u + k / 2u] >> (16u * (k & 1u))) & 0xFFFFu;
        uint word = field & 3u, offset = (field >> 2u) & 31u, width = (field >> 7u) & 63u;
        uint raw = vertexWord(base, inCache, first + word);
        if (half_) {
            components[k] = unpackHalf2x16(raw)[offset / 16u];
            continue;
        }
        float value;
        if (signed_) {
            int f = width == 32u ? int(raw) : bitfieldExtract(int(raw), int(offset), int(width));
            value = float(f);
        } else {
            uint f = width == 32u ? raw : bitfieldExtract(raw, int(offset), int(width));
            value = float(f);
        }
        if (!integer) {
            float range = signed_ ? float((1u << (width - 1u)) - 1u) : (width >= 32u ? 4294967295.0 : float((1u << width) - 1u));
            value = clamp(value / range, -1.0, 1.0);
        }
        components[k] = value;
    }
    writeFetched(components, count, live);
}

void main() {
    for (uint i = 0u; i < uint(REGISTER_COUNT); i++) r[i] = vec4(0.0);
    for (uint i = 0u; i < 16u; i++) written[i] = vec4(0.0);
    r[0] = vec4(float(gl_VertexIndex), 0.0, 0.0, 0.0);
    run(push.program.x, false);
    o0 = written[0];
    o1 = written[1];
    o2 = written[2];
    o3 = written[3];
    o4 = written[4];
    o5 = written[5];
    o6 = written[6];
    o7 = written[7];
    o8 = written[8];
    o9 = written[9];
    o10 = written[10];
    o11 = written[11];
    o12 = written[12];
    o13 = written[13];
    o14 = written[14];
    o15 = written[15];
    // The viewport transform of `epilogue`
    float w = rawPosition.w;
    vec3 raw = rawPosition.xyz;
    vec3 chosen = vec3(
        mix(raw.x / w, raw.x, push.zt.z),
        mix(raw.y / w, raw.y, push.zt.z),
        mix(raw.z / w, raw.z, push.zt.w));
    vec3 ndc = chosen * vec3(push.xy.x, push.xy.z, push.zt.x) + vec3(push.xy.y, push.xy.w, push.zt.y);
    vec4 clip = vec4(ndc * w, w);
    clip.z += push.point.y * w;
    gl_Position = clip;
    gl_PointSize = push.point.x;
}
