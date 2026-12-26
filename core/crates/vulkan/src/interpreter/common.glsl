// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

// Xenos shader interpreter: the part shared by the vertex and pixel stages.
//
// Runs a program the renderer prepared from a shader's microcode (`interpreter.rs`): one
// entry of ENTRY_WORDS words per instruction, the raw 96-bit Xenos instruction plus what was
// resolved on the CPU (clause guards, texture binding, vertex slot and format layout).
// Semantics follow the translator (`shader.rs`) instruction for instruction; a difference
// between the two is a bug in one of them.
//
// Invariants:
// - Every lane runs every instruction: predicates, jumps and clause conditions only decide
//   which lanes keep the results (`live`), so implicit-LOD samples always have their quad.
// - Registers, exports and the predicate change only where `live` holds.

#extension GL_EXT_control_flow_attributes : enable

// --- Interface (matches `shader.rs`) -------------------------------------------------------

const uint STAGE_CONSTANTS = 256u;
const uint TEXTURE_CONSTANTS = 32u;
// Bit SLOTS_IN_CACHE_SHIFT + slot of push.program.w (the vertex flags): the slot reads the
// vertex cache; the top VERTEX_SLOTS (8) bits of the word
const uint SLOTS_IN_CACHE_SHIFT = 24u;

#ifdef PIXEL_STAGE
const uint ALPHA_TEST_VECTOR = 0u;
const uint COLOR_BIAS_VECTOR = 1u;
// 2, 3: bool constants and loop counts of translated shaders (`PIXEL_FLAGS_VECTOR`,
// `PIXEL_LOOPS_VECTOR`); programs have theirs resolved
const uint TEXTURE_GAIN_FIRST = 4u;
const uint STAGE_CONSTANT_FIRST = TEXTURE_GAIN_FIRST + TEXTURE_CONSTANTS;
const uint UNIFORM_VECTORS = STAGE_CONSTANT_FIRST + STAGE_CONSTANTS;
layout(set = 0, binding = 5) uniform Constants { vec4 c[UNIFORM_VECTORS]; } constants;
#else
const uint STAGE_CONSTANT_FIRST = 0u;
const uint TEXTURE_GAIN_FIRST = 2u * STAGE_CONSTANTS + 2u;
const uint UNIFORM_VECTORS = TEXTURE_GAIN_FIRST + TEXTURE_CONSTANTS;
layout(set = 0, binding = 0) uniform Constants { vec4 c[UNIFORM_VECTORS]; } constants;
#endif
layout(set = 0, binding = 4) readonly buffer Programs { uint words[]; } programs;

layout(push_constant) uniform Push {
    vec4 xy;          // (Ax, Bx, Ay, By)
    vec4 zt;          // (Az, Bz, xy as is, z as is)
    uvec4 slots[2];   // vertex buffer bases
    vec4 point;       // (point size, polygon offset, -, -)
    uvec4 program;    // interpreter: (vertex entry, pixel entry, round mode, vertex flags); compute interpreter: (first output vec4, first vertex, vertex entry, -)
} push;

// Keep each descriptor statically indexed. Slot n is binding 2 + n.
#ifdef PIXEL_STAGE
#define FOR_EACH_TEXTURE(F) \
    F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) \
    F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15)
#else
#define FOR_EACH_TEXTURE(F) F(16) F(17) F(18) F(19)
#endif

// All three image types alias the same combined descriptor. Declare its
// sampler once so Metal has a single sampler argument for the binding.
#ifdef PIXEL_STAGE
#define TEXTURE_SLOT(n) \
    layout(set = 1, binding = 2 + n) uniform sampler s##n; \
    layout(set = 1, binding = 2 + n) uniform texture2D t##n; \
    layout(set = 1, binding = 2 + n) uniform texture3D v##n; \
    layout(set = 1, binding = 2 + n) uniform textureCube c##n;
#define TEX_2D(n) sampler2D(t##n, s##n)
#define TEX_3D(n) sampler3D(v##n, s##n)
#define TEX_CUBE(n) samplerCube(c##n, s##n)
#else
#define TEXTURE_SLOT(n) layout(set = 1, binding = 2 + n) uniform sampler2D t##n;
#define TEX_2D(n) t##n
#endif
FOR_EACH_TEXTURE(TEXTURE_SLOT)
#undef TEXTURE_SLOT

// --- Program entries (`interpreter.rs`) ------------------------------------------------------

const uint ENTRY_WORDS = 8u;
const uint KIND_ALU = 0u;
const uint KIND_VERTEX_FETCH = 1u;
const uint KIND_TEXTURE_FETCH = 2u;
const uint KIND_SET_LOD = 3u;
const uint KIND_GRADIENTS = 4u;
const uint KIND_WEIGHTS = 5u;
const uint KIND_JUMP = 6u;
const uint KIND_END_CLAUSE = 7u;
const uint KIND_STOP = 8u;
const uint GUARD_PREDICATE = 1u << 8;
const uint GUARD_WANTED = 1u << 9;
const uint GUARD_SKIP = 1u << 10;
const int SKIP_ALL = 0x7fffffff;

// --- State ---------------------------------------------------------------------------------

// The register file: REGISTER_COUNT (16, 32 or 64; a module per size, `interpreter.rs`)
// registers, as many as the draw's shaders use. Adreno keeps a dynamically indexed array in
// registers only while it fits the thread's register file (48 vec4): 64 lands in scratch
// memory, several times slower (FC3 menu, all draws interpreted: 543 ms a frame with 64,
// 195 with 16)
#ifndef REGISTER_COUNT
#define REGISTER_COUNT 64
#endif
vec4 r[REGISTER_COUNT];
// Register numbers wrapped to the file: fields of operands an instruction does not use may
// name any register; those it uses are below REGISTER_COUNT (`interpreter::lower`)
uint reg(uint index) { return index & uint(REGISTER_COUNT - 1); }
float previous = 0.0;
bool predicate = false;
int address = 0;
int skip = 0;
float registerLod = 0.0;
uint word0, word1, word2;

uint bits(uint start, uint width) {
    uint value;
    if (start >= 64u) value = word2 >> (start - 64u);
    else if (start >= 32u) value = word1 >> (start - 32u);
    else value = word0 >> start;
    return width >= 32u ? value : value & ((1u << width) - 1u);
}
bool bit(uint start) { return bits(start, 1u) != 0u; }

vec4 sel(bool condition, vec4 a, vec4 b) { return condition ? a : b; }

// Legacy multiply: 0 times anything (infinity, NaN) is 0
float lmul1(float a, float b) { return (a == 0.0 || b == 0.0) ? 0.0 : a * b; }

bvec4 or4(bvec4 a, bvec4 b) { return bvec4(a.x || b.x, a.y || b.y, a.z || b.z, a.w || b.w); }

vec4 lmulv(vec4 a, vec4 b) {
    bvec4 zero = or4(equal(a, vec4(0.0)), equal(b, vec4(0.0)));
    vec4 p = a * b;
    return vec4(zero.x ? 0.0 : p.x, zero.y ? 0.0 : p.y, zero.z ? 0.0 : p.z, zero.w ? 0.0 : p.w);
}

vec4 constantAt(uint index, bool relative) {
    if (relative) {
        int i = clamp(address + int(index), 0, int(STAGE_CONSTANTS) - 1);
        return constants.c[uint(i) + STAGE_CONSTANT_FIRST];
    }
    return constants.c[index + STAGE_CONSTANT_FIRST];
}

vec4 swizzled(vec4 v, uint swizzle) {
    vec4 out_;
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        uint channel = ((swizzle >> (2u * i)) + i) & 3u;
        out_[i] = v[channel];
    }
    return out_;
}

// Source 1, 2 or 3 of an ALU instruction (`Alu::source`, relative constants as `source`)
vec4 aluSource(uint number) {
    uint swizzleBit = number == 1u ? 48u : number == 2u ? 40u : 32u;
    uint negateBit = number == 1u ? 58u : number == 2u ? 57u : 56u;
    uint registerBit = number == 1u ? 80u : number == 2u ? 72u : 64u;
    uint selectBit = number == 1u ? 95u : number == 2u ? 94u : 93u;
    bool temporary = bit(selectBit);
    vec4 value;
    if (temporary) {
        value = r[reg(bits(registerBit, 6u))];
        value = swizzled(value, bits(swizzleBit, 8u));
        if (bit(registerBit + 7u)) value = abs(value);
    } else {
        bool relative = false;
        if (bit(61u)) {
            uint earlier = 0u;
            for (uint n = 1u; n < number; n++) {
                uint s = n == 1u ? 95u : 94u;
                if (!bit(s)) earlier++;
            }
            // RELATIVE_FIRST_CONSTANT 63, RELATIVE_SECOND_CONSTANT 62 (`shader.rs`)
            relative = earlier == 0u ? bit(63u) : earlier == 1u ? bit(62u) : false;
        }
        value = swizzled(constantAt(bits(registerBit, 8u), relative), bits(swizzleBit, 8u));
    }
    if (bit(negateBit)) value = -value;
    return value;
}

vec4 cubeOf(vec4 source) {
    float z = source.x, x = source.z, y = source.w;
    float ax = abs(x), ay = abs(y), az = abs(z);
    bool zMajor = az >= ax && az >= ay;
    bool yOverX = ay >= ax;
    float tc = zMajor ? -y : (yOverX ? (y >= 0.0 ? z : -z) : -y);
    float sc = zMajor ? (z >= 0.0 ? x : -x) : (yOverX ? x : (x >= 0.0 ? -z : z));
    float major = zMajor ? z : (yOverX ? y : x);
    float face = zMajor ? (z >= 0.0 ? 4.0 : 5.0) : (yOverX ? (y >= 0.0 ? 2.0 : 3.0) : (x >= 0.0 ? 0.0 : 1.0));
    return vec4(tc, sc, major * 2.0, face);
}

vec4 sampleBinding(uint binding, vec2 uv, bool explicitLod, float lod) {
    switch (binding) {
#ifdef COMPUTE_STAGE
    // No implicit LOD in compute: vertex shaders sample the top level (or the register LOD)
#define FETCH(n) case uint(n): return textureLod(TEX_2D(n), uv, lod);
#else
#define FETCH(n) case uint(n): return \
    explicitLod ? textureLod(TEX_2D(n), uv, lod) : texture(TEX_2D(n), uv);
#endif
        FOR_EACH_TEXTURE(FETCH)
#undef FETCH
    }
    return vec4(0.0);
}

ivec2 sizeOf(uint binding) {
    switch (binding) {
#define FETCH(n) case uint(n): return textureSize(TEX_2D(n), 0);
        FOR_EACH_TEXTURE(FETCH)
#undef FETCH
    }
    return ivec2(1);
}

#ifdef PIXEL_STAGE
vec4 sampleVolume(uint binding, vec3 uvw, bool explicitLod, float lod) {
    switch (binding) {
#define FETCH(n) case uint(n): return \
    explicitLod ? textureLod(TEX_3D(n), uvw, lod) : texture(TEX_3D(n), uvw);
        FOR_EACH_TEXTURE(FETCH)
#undef FETCH
    }
    return vec4(0.0);
}

vec4 sampleCube(uint binding, vec3 direction, bool explicitLod, float lod) {
    switch (binding) {
#define FETCH(n) case uint(n): return \
    explicitLod ? textureLod(TEX_CUBE(n), direction, lod) : texture(TEX_CUBE(n), direction);
        FOR_EACH_TEXTURE(FETCH)
#undef FETCH
    }
    return vec4(0.0);
}

ivec3 volumeSize(uint binding) {
    switch (binding) {
#define FETCH(n) case uint(n): return textureSize(TEX_3D(n), 0);
        FOR_EACH_TEXTURE(FETCH)
#undef FETCH
    }
    return ivec3(1);
}

ivec2 cubeSize(uint binding) {
    switch (binding) {
#define FETCH(n) case uint(n): return textureSize(TEX_CUBE(n), 0);
        FOR_EACH_TEXTURE(FETCH)
#undef FETCH
    }
    return ivec2(1);
}

// The direction a cube fetch's (s, t, face) stands for (`cube_direction`): s and t in [1, 2]
// after CUBEv's scale and bias, faces in CUBEv's order
vec3 cubeDirection(float s, float t, float face) {
    float sc = (s - 1.5) * 2.0, tc = (t - 1.5) * 2.0;
    float id = roundEven(face);
    if (id == 1.0) return vec3(-1.0, -tc, sc);
    if (id == 2.0) return vec3(sc, 1.0, tc);
    if (id == 3.0) return vec3(sc, -1.0, -tc);
    if (id == 4.0) return vec3(sc, -tc, 1.0);
    if (id == 5.0) return vec3(-sc, -tc, -1.0);
    return vec3(1.0, -tc, -sc);
}
#endif

// A fetch's result to its destination by its destination swizzle (`write_fetched`)
void writeFetched(vec4 components, uint componentCount, bool live) {
    uint destination = bits(12u, 6u);
    uint swizzle = bits(32u, 12u);
    vec4 old = r[reg(destination)];
    vec4 value = old;
    const vec4 defaults = vec4(0.0, 0.0, 0.0, 1.0);
    [[unroll]] for (uint channel = 0u; channel < 4u; channel++) {
        uint s = (swizzle >> (3u * channel)) & 7u;
        if (s <= 3u) value[channel] = s < componentCount ? components[s] : defaults[s];
        else if (s == 4u) value[channel] = 0.0;
        else if (s == 5u) value[channel] = 1.0;
    }
    r[reg(destination)] = live ? value : old;
}

const uint DIM_2D = 0u;
const uint DIM_3D = 1u;
const uint DIM_CUBE = 2u;

#ifdef PIXEL_STAGE
// TEX_FETCH / TEX_GET_WEIGHTS of a 3D or cube texture (`texture_fetch`; pixel shaders only)
void volumeOrCubeFetch(uint binding, uint dimension, bool weights, bool live) {
    vec4 source = r[reg(bits(5u, 6u))];
    uint swizzle = bits(26u, 6u);
    float s = source[swizzle & 3u], t = source[(swizzle >> 2u) & 3u];
    float q = source[(swizzle >> 4u) & 3u];
    vec3 offset = vec3(float(int(bits(80u, 5u) << 27) >> 27),
                       float(int(bits(85u, 5u) << 27) >> 27),
                       float(int(bits(90u, 5u) << 27) >> 27)) / 2.0;
    bool unnormalized = bit(25u);
    bool moved = offset != vec3(0.0) || unnormalized;
    uint mag = bits(44u, 2u), min_ = bits(46u, 2u);
    bool useRegisterLod = bit(61u);
    vec4 texel;
    if (dimension == DIM_CUBE) {
        vec2 size = vec2(cubeSize(binding));
        if (weights) {
            vec2 uv = vec2(s - 1.0, t - 1.0);
            if (moved) uv = unnormalized ? (uv + offset.xy) / size : uv + offset.xy / size;
            writeFetched(vec4(fract(uv * size - 0.5), 0.0, 0.0), 4u, live);
            return;
        }
        texel = sampleCube(binding, cubeDirection(s, t, q), useRegisterLod, registerLod);
    } else {
        vec3 size = vec3(volumeSize(binding));
        vec3 uvw = vec3(s, t, q);
        if (moved) uvw = unnormalized ? (uvw + offset) / size : uvw + offset / size;
        if (weights) {
            writeFetched(vec4(fract(uvw * size - 0.5), 0.0), 4u, live);
            return;
        }
        if (mag == 0u && min_ == 0u) uvw = (floor(uvw * size) + 0.5) / size;
        texel = sampleVolume(binding, uvw, useRegisterLod, registerLod);
    }
    uint constant = bits(20u, 5u);
    texel *= constants.c[TEXTURE_GAIN_FIRST + constant];
    writeFetched(texel, 4u, live);
}
#endif

// TEX_FETCH (and TEX_GET_WEIGHTS with `weights`); 3D and cube textures in `volumeOrCubeFetch`
void textureFetch(uint binding, uint dimension, bool vertexStage, bool weights, bool live) {
#ifdef PIXEL_STAGE
    if (dimension != DIM_2D) {
        volumeOrCubeFetch(binding, dimension, weights, live);
        return;
    }
#endif
    vec4 source = r[reg(bits(5u, 6u))];
    uint swizzle = bits(26u, 6u);
    vec2 uv = vec2(source[swizzle & 3u], source[(swizzle >> 2u) & 3u]);
    vec2 size = vec2(sizeOf(binding));
    int ox = int(bits(80u, 5u) << 27) >> 27;
    int oy = int(bits(85u, 5u) << 27) >> 27;
    bool unnormalized = bit(25u);
    if (ox != 0 || oy != 0 || unnormalized) {
        vec2 offset = vec2(float(ox), float(oy)) / 2.0;
        uv = unnormalized ? (uv + offset) / size : uv + offset / size;
    }
    if (weights) {
        vec2 f = fract(uv * size - 0.5);
        writeFetched(vec4(f, 0.0, 0.0), 4u, live);
        return;
    }
    uint mag = bits(44u, 2u), min_ = bits(46u, 2u);
    if (mag == 0u && min_ == 0u) uv = (floor(uv * size) + 0.5) / size;
    bool useRegisterLod = bit(61u);
    vec4 texel = sampleBinding(binding, uv, useRegisterLod || vertexStage, useRegisterLod ? registerLod : 0.0);
    uint constant = bits(20u, 5u);
    texel *= constants.c[TEXTURE_GAIN_FIRST + constant];
    writeFetched(texel, 4u, live);
}

// Write `value` to the channels of `mask` of register `index` where live
void writeRegister(uint index, uint mask, vec4 value, bool live) {
    vec4 old = r[reg(index)];
    vec4 merged = vec4(
        (mask & 1u) != 0u ? value.x : old.x,
        (mask & 2u) != 0u ? value.y : old.y,
        (mask & 4u) != 0u ? value.z : old.z,
        (mask & 8u) != 0u ? value.w : old.w);
    r[reg(index)] = live ? merged : old;
}

vec4 mergeMask(vec4 old, uint mask, vec4 value) {
    return vec4(
        (mask & 1u) != 0u ? value.x : old.x,
        (mask & 2u) != 0u ? value.y : old.y,
        (mask & 4u) != 0u ? value.z : old.z,
        (mask & 8u) != 0u ? value.w : old.w);
}

// Implemented per stage: an export write (index, mask, value) where live
void writeExport(uint index, uint mask, vec4 value, bool live);
// Implemented per stage: discard the lane at the end where `condition` (pixel only)
void killIf(bool condition);

float select1(bool condition) { return condition ? 1.0 : 0.0; }

// One ALU instruction (`alu_body`)
void alu(bool live) {
    uint vectorDest = bits(0u, 6u);
    uint scalarDest = bits(8u, 6u);
    bool export_ = bit(15u);
    uint vectorMask = bits(16u, 4u);
    uint scalarMask = bits(20u, 4u);
    uint scalarOpcode = bits(26u, 6u);
    uint vectorOpcode = bits(88u, 5u);
    // Per-instruction predicate: 2 executes where false, 3 where true
    uint predicateSelect = bits(59u, 2u);
    if (predicateSelect >= 2u) live = live && (predicate == (predicateSelect == 3u));

    bool vectorActive = vectorMask != 0u || (vectorOpcode >= 24u && vectorOpcode <= 27u)
        || (vectorOpcode >= 20u && vectorOpcode <= 23u);
    bool scalarActive = scalarOpcode != 63u;
    vec4 a = aluSource(1u);
    vec4 b = aluSource(2u);
    vec4 c = aluSource(3u);

    vec4 vector = vec4(0.0);
    if (vectorActive) {
        switch (vectorOpcode) {
        case 0u: vector = a + b; break;
        case 1u: vector = lmulv(a, b); break;
        case 2u: vector = max(a, b); break;
        case 3u: vector = min(a, b); break;
        case 4u: vector = vec4(equal(a, b)); break;
        case 5u: vector = vec4(greaterThan(a, b)); break;
        case 6u: vector = vec4(greaterThanEqual(a, b)); break;
        case 7u: vector = vec4(notEqual(a, b)); break;
        case 8u: vector = fract(a); break;
        case 9u: vector = trunc(a); break;
        case 10u: vector = floor(a); break;
        case 11u: vector = lmulv(a, b) + c; break;
        case 12u: vector = mix(c, b, vec4(equal(a, vec4(0.0)))); break;
        case 13u: vector = mix(c, b, vec4(greaterThanEqual(a, vec4(0.0)))); break;
        case 14u: vector = mix(c, b, vec4(greaterThan(a, vec4(0.0)))); break;
        case 15u: { vec4 p = lmulv(a, b); vector = vec4(p.x + p.y + p.z + p.w); break; }
        case 16u: { vec4 p = lmulv(a, b); vector = vec4(p.x + p.y + p.z); break; }
        case 17u: { vec4 p = lmulv(a, b); vector = vec4(p.x + p.y + c.x); break; }
        case 18u: vector = cubeOf(a); break;
        case 19u: vector = vec4(max(max(a.x, a.y), max(a.z, a.w))); break;
        case 20u: case 21u: case 22u: case 23u: {
            float counter = a.x, condition = b.x;
            bool holds = vectorOpcode == 20u ? condition == 0.0 : vectorOpcode == 21u ? condition != 0.0
                : vectorOpcode == 22u ? condition > 0.0 : condition >= 0.0;
            bool execute = holds && counter == 0.0;
            if (live) predicate = execute;
            vector = vec4(execute ? 0.0 : counter + 1.0);
            break;
        }
        case 24u: case 25u: case 26u: case 27u: {
            bvec4 condition = vectorOpcode == 24u ? equal(a, b) : vectorOpcode == 25u ? greaterThan(a, b)
                : vectorOpcode == 26u ? greaterThanEqual(a, b) : notEqual(a, b);
            if (live) killIf(any(condition));
            vector = vec4(condition);
            break;
        }
        // DSTv: Direct3D's dst, (1, a.y * b.y, a.z, b.w)
        case 28u: vector = vec4(1.0, lmulv(a, b).y, a.z, b.w); break;
        default: break;
        }
    }

    float scalar = 0.0;
    bool keepPrevious = false;
    if (scalarActive) {
        float sa = c.w, sz = c.x, sw = c.w;
        if (scalarOpcode >= 42u && scalarOpcode <= 47u) {
            // MUL/ADD/SUB_CONST_0/1 (`Alu::constant_scalar_operands`, `constant_scalar`)
            uint swizzle = bits(32u, 8u);
            uint constantIndex = bits(64u, 8u);
            uint constantChannel = ((swizzle >> 6u) + 3u) & 3u;
            bool negate = bit(56u);
            uint register_ = (scalarOpcode & 1u) | (bits(93u, 1u) << 1u) | (((swizzle >> 2u) & 3u) << 2u)
                | (((swizzle >> 4u) & 3u) << 4u);
            float ca = constantAt(constantIndex, false)[constantChannel];
            float rb = r[reg(register_)][swizzle & 3u];
            if (scalarOpcode >= 46u) scalar = negate ? rb - ca : ca - rb;
            else {
                // The negate bit negates the result (`constant_scalar`)
                scalar = scalarOpcode <= 43u ? lmul1(ca, rb) : ca + rb;
                if (negate) scalar = -scalar;
            }
        } else {
            switch (scalarOpcode) {
            case 0u: scalar = sz + sw; break;
            case 1u: scalar = sa + previous; break;
            case 2u: scalar = lmul1(sz, sw); break;
            case 3u: scalar = lmul1(sa, previous); break;
            case 5u: scalar = max(sz, sw); break;
            case 6u: scalar = min(sz, sw); break;
            case 7u: scalar = select1(sa == 0.0); break;
            case 8u: scalar = select1(sa > 0.0); break;
            case 9u: scalar = select1(sa >= 0.0); break;
            case 10u: scalar = select1(sa != 0.0); break;
            case 11u: scalar = fract(sa); break;
            case 12u: scalar = trunc(sa); break;
            case 13u: scalar = floor(sa); break;
            case 14u: scalar = exp2(sa); break;
            case 15u: case 16u: scalar = log2(sa); break;
            // _FF: a zero operand gives 0 (`fixed_function_zero`)
            case 17u: case 19u: scalar = 1.0 / sa; break;
            case 18u: scalar = sa == 0.0 ? 0.0 : 1.0 / sa; break;
            case 20u: case 22u: scalar = inversesqrt(sa); break;
            case 21u: scalar = sa == 0.0 ? 0.0 : inversesqrt(sa); break;
            case 23u: case 24u: {
                float rounded = scalarOpcode == 23u ? floor(sa + 0.5) : floor(sa);
                int value = clamp(int(rounded), -256, 255);
                if (live) address = value;
                scalar = float(value);
                break;
            }
            case 25u: scalar = sw - sz; break;
            case 26u: scalar = sa - previous; break;
            case 27u: case 28u: case 29u: case 30u: {
                bool condition = scalarOpcode == 27u ? sa == 0.0 : scalarOpcode == 28u ? sa != 0.0
                    : scalarOpcode == 29u ? sa > 0.0 : sa >= 0.0;
                if (live) predicate = condition;
                scalar = condition ? 0.0 : 1.0;
                break;
            }
            case 31u: {
                bool condition = sa == 1.0;
                if (live) predicate = condition;
                scalar = condition ? 0.0 : (sa == 0.0 ? 1.0 : sa);
                break;
            }
            case 32u: {
                bool condition = sa <= 1.0;
                if (live) predicate = condition;
                scalar = condition ? 0.0 : sa - 1.0;
                break;
            }
            case 33u: if (live) predicate = false; scalar = 3.402823466e38; break;
            case 34u: {
                bool condition = sa == 0.0;
                if (live) predicate = condition;
                scalar = condition ? 0.0 : sa;
                break;
            }
            case 35u: case 36u: case 37u: case 38u: case 39u: {
                bool condition = scalarOpcode == 35u ? sa == 0.0 : scalarOpcode == 36u ? sa > 0.0
                    : scalarOpcode == 37u ? sa >= 0.0 : scalarOpcode == 38u ? sa != 0.0 : sa == 1.0;
                if (live) killIf(condition);
                scalar = select1(condition);
                break;
            }
            case 40u: scalar = sqrt(sa); break;
            case 48u: scalar = sin(sa); break;
            case 49u: scalar = cos(sa); break;
            case 50u: scalar = sa; keepPrevious = true; break;
            default: break;
            }
        }
    }

    // Both units writing one export channel give 1.0 there (`alu_body`)
    uint bothWrite = (export_ && vectorActive && scalarActive) ? (vectorMask & scalarMask) : 0u;
    if (bothWrite != 0u) writeExport(vectorDest, bothWrite, vec4(1.0), live);
    if (vectorActive) {
        if (bit(24u)) vector = clamp(vector, 0.0, 1.0);
        uint mask = vectorMask & ~bothWrite;
        if (mask != 0u) {
            if (export_) writeExport(vectorDest, mask, vector, live);
            else writeRegister(vectorDest, mask, vector, live);
        }
    }
    if (scalarActive) {
        if (bit(25u)) scalar = clamp(scalar, 0.0, 1.0);
        if (!keepPrevious && live) previous = scalar;
        uint mask = scalarMask & ~bothWrite;
        if (mask != 0u) {
            if (export_) writeExport(vectorDest, mask, vec4(scalar), live);
            else writeRegister(scalarDest, mask, vec4(scalar), live);
        }
    }
}

// TEX_SET_TEX_LOD (`set_texture_lod`)
void setTextureLod(bool live) {
    float lod = r[reg(bits(5u, 6u))][bits(26u, 6u) & 3u];
    if (live) registerLod = lod;
}

// Runs the program from entry `first`; `vertexFetch` per stage (empty in the pixel stage)
void vertexFetchEntry(uint entry, bool live);

void run(uint first, bool pixel) {
    for (uint entry = first;; entry++) {
        uint at = entry * ENTRY_WORDS;
        uint head = programs.words[at];
        uint kind = head & 15u;
        if (kind == KIND_STOP) break;
        word0 = programs.words[at + 1u];
        word1 = programs.words[at + 2u];
        word2 = programs.words[at + 3u];
        bool live = true;
        if ((head & GUARD_SKIP) != 0u) live = skip <= int(head >> 16u);
        if ((head & GUARD_PREDICATE) != 0u) live = live && (predicate == ((head & GUARD_WANTED) != 0u));
        // Fetches have their own predicate bit
        if (kind != KIND_ALU && kind != KIND_JUMP && kind != KIND_END_CLAUSE && bit(63u))
            live = live && (predicate == bit(95u));
        switch (kind) {
        case KIND_ALU: alu(live); break;
        case KIND_VERTEX_FETCH: vertexFetchEntry(entry, live); break;
        case KIND_TEXTURE_FETCH: textureFetch(programs.words[at + 4u], programs.words[at + 5u], !pixel, false, live); break;
        case KIND_WEIGHTS: textureFetch(programs.words[at + 4u], programs.words[at + 5u], !pixel, true, live); break;
        case KIND_SET_LOD: setTextureLod(live); break;
        case KIND_GRADIENTS: {
            vec4 source = r[reg(bits(5u, 6u))];
            uint swizzle = bits(26u, 6u);
            float s = source[swizzle & 3u], t = source[(swizzle >> 2u) & 3u];
#ifdef PIXEL_STAGE
            writeFetched(vec4(dFdx(s), dFdy(s), dFdx(t), dFdy(t)), 4u, live);
#endif
            break;
        }
        case KIND_JUMP: if (live) skip = int(programs.words[at + 4u]); break;
        case KIND_END_CLAUSE: if (live) skip = SKIP_ALL; break;
        default: break;
        }
    }
}
