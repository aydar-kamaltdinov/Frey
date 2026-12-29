// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

// An EDRAM load (crates/vulkan/src/edram_transfer.rs): a destination image's pixels take the
// bits another image holds for the same EDRAM words, both read as the surfaces they are.
// For each destination pixel: its first sample's word address (the destination surface), the
// source pixel holding that word (the source surface), the source's value as EDRAM bits (its
// format), the planes not taken from the image replaced by the fill word, and the result as
// the destination's format.
//
// Images hold one value a pixel (the renderer draws MSAA surfaces at pixel size): every
// sample of a source pixel is its value, and a destination pixel takes its first sample.
//
// Compiled once per source kind (SRC_COLOUR, SRC_DEPTH) and output (OUT_COLOUR, OUT_DEPTH,
// OUT_STENCIL_BIT, OUT_STENCIL, OUT_DEPTH_STENCIL): build.sh.
#version 450
#extension GL_GOOGLE_include_directive : require

#if defined(OUT_STENCIL) || defined(OUT_DEPTH_STENCIL)
#extension GL_ARB_shader_stencil_export : require
#endif

#include "edram.glsl"

layout(push_constant) uniform Push {
    // The destination surface, then the source one (edram.glsl Surface), each with its format:
    // RB_COLOR_INFO COLOR_FORMAT, or for depth RB_DEPTH_INFO DEPTH_FORMAT
    uint to_base;
    uint to_pitch;
    uint to_across;
    uint to_down;
    uint to_words;
    uint to_depth;
    uint to_format;
    uint from_base;
    uint from_pitch;
    uint from_across;
    uint from_down;
    uint from_words;
    uint from_depth;
    uint from_format;
    // The planes of each word taken from the image (edram.glsl PLANE_*)
    uint image_planes;
    // The bits of the other planes
    uint fill;
    // OUT_STENCIL_BIT: the stencil bit this draw writes, or ZERO_PASS
    uint bit;
} push;

// OUT_STENCIL_BIT's first draw zeroes the byte (no fragment discarded)
const uint ZERO_PASS = 8u;

#ifdef SRC_COLOUR
layout(set = 0, binding = 0) uniform sampler2D source_colour;
#endif
#ifdef SRC_DEPTH
layout(set = 0, binding = 0) uniform sampler2D source_depth;
layout(set = 0, binding = 1) uniform usampler2D source_stencil;
#endif

#ifdef OUT_COLOUR
layout(location = 0) out vec4 colour;
#endif

Surface to_surface() {
    return Surface(push.to_base, push.to_pitch, push.to_across, push.to_down, push.to_words,
        push.to_depth != 0u);
}

Surface from_surface() {
    return Surface(push.from_base, push.from_pitch, push.from_across, push.from_down,
        push.from_words, push.from_depth != 0u);
}

// EDRAM word `word` as the source image holds it
uint source_word(uint word) {
    uvec3 place = surface_pixel(from_surface(), word);
    ivec2 pixel = ivec2(place.xy);
#ifdef SRC_COLOUR
    uvec2 words = encode_colour(push.from_format, texelFetch(source_colour, pixel, 0));
    return place.z == 0u ? words.x : words.y;
#endif
#ifdef SRC_DEPTH
    return encode_depth(push.from_format != 0u, texelFetch(source_depth, pixel, 0).r,
        texelFetch(source_stencil, pixel, 0).r);
#endif
}

// EDRAM word `word` as the load gives it: the image's planes, the fill's bits in the others
uint loaded_word(uint word) {
    return (source_word(word) & plane_bits(push.image_planes)) | push.fill;
}

void main() {
    Surface to = to_surface();
    uint first = surface_word(to, uvec2(gl_FragCoord.xy), 0u);
    uint low = loaded_word(first);
#ifdef OUT_COLOUR
    uint high = push.to_words == 2u ? loaded_word(first + 1u) : 0u;
    colour = decode_colour(push.to_format, uvec2(low, high));
#endif
#if defined(OUT_DEPTH) || defined(OUT_DEPTH_STENCIL)
    gl_FragDepth = attachment_depth(push.to_format != 0u, low);
#endif
#if defined(OUT_STENCIL) || defined(OUT_DEPTH_STENCIL)
    gl_FragStencilRefARB = int(low & 0xFFu);
#endif
#ifdef OUT_STENCIL_BIT
    if (push.bit != ZERO_PASS && ((low >> push.bit) & 1u) == 0u) {
        discard;
    }
#endif
}
