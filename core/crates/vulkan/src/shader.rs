// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Xenos shader microcode → SPIR-V (Obsidian "Frey/10 GPU Xenos").
//!
//! Semantics, by source:
//! - Layout: Mesa freedreno `instr-a2xx.h` (`frey_gpu::shader::ucode`).
//! - ALU: a vector and a scalar operation per instruction, both reading their sources before
//!   either writes. 3-source vector ops: `src1 * src2 + src3` (MULADD; Mesa's listings of NFS
//!   blur shaders accumulate this way), conditionals compare src1 with 0: CNDE/CNDGTE/CNDGT =
//!   (src1 cmp 0) ? src2 : src3 (Mesa `ir2_nir.c` lays fcsel and fsign out so). Scalar
//!   operations read the swizzled src3: one operand from W, two from Z and W (Mesa
//!   `ir2_assemble.c`: "hardware seems to take from W" / "from ZW"); `PREV` is the previous
//!   scalar result.
//! - Swizzles: per channel, (source channel - destination channel) mod 4.
//! - Exports: VS 62 = position, 63 = point size, 0-15 = interpolants; PS 0-3 = colors. The pixel
//!   shader receives interpolant n in register n (Mesa `fd2_program.c` links that way).
//! - Vertex fetch: index from a register (R0.x holds the vertex index, as a float), stride and
//!   offset in words from the instruction, the buffer from a fetch constant. The renderer uploads
//!   each fetch constant's buffer with its endianness applied; the shader reads native words.
//!
//! Interface with the renderer:
//! - set 0, binding 0: uniform block, 512 vec4 float constants (VS 0-255, PS 256-511)
//!   followed by alpha-test state and one texture exponent gain per fetch constant (VS/PS shared)
//! - set 0, binding 1: storage buffer of vertex words (VS)
//! - set 0, binding 2: storage buffer of the vertex cache (slots named by [`SLOTS_IN_CACHE_SHIFT`])
//! - set 0, binding 2 + n: sampler2D of the n-th texture the shader uses ([`Translated::textures`])
//! - push constants (VS, [`PUSH_BYTES`]): vec4 (Ax, Bx, Ay, By), vec4 (Az, Bz, xy as is, z as is),
//!   uvec4 slots[2], vec4 (point size in pixels, polygon offset added to the depth, unused ×2). Vulkan clip x = ndc * w with ndc = (x / w or x) * Ax + Bx (same for y, z).
//!
//! What is not translated yet fails with a reason (the draw is dropped and reported once).

use frey_gpu::fast_hash::FastMap;
use frey_gpu::shader::disasm::{slots, Stage};
use frey_gpu::shader::questions;
use frey_gpu::shader::ucode::*;

use crate::sampler_cache::{self, SamplerOverride, TextureBinding};
pub use crate::shader_analysis::{
    control_constants_used, texture_constants_used, ControlConstants, TEXTURE_CONSTANTS,
};
use crate::shader_analysis::{control_flow, FETCH_GET_WEIGHTS};
use crate::spirv::{glsl, op, value, Id, Module};
use interface::StageInterface;
use optimize::{remove_unused, BlockValues, Instruction};

mod dot4;
mod inspect;
mod interface;
mod optimize;
mod predicate_runs;

pub(crate) use inspect::inspect_interface;
#[cfg(test)]
mod predication_tests;
#[cfg(test)]
mod vertex_test;

pub const BINDING_CONSTANTS: u32 = 0;
pub const BINDING_VERTICES: u32 = 1;
/// Set 0: the renderer's vertex buffer cache, words kept across submissions
pub const BINDING_VERTEX_CACHE: u32 = 2;
/// Debugging (`FREY_PS_TRACE`, `FREY_VS_TRACE`): the trace buffer, { uint count; uint words[] },
/// set 0
pub const BINDING_TRACE: u32 = 3;
/// Trace records: header (instruction address << 8 | register, `TRACE_EXPORT` + n for export
/// n), the invocation (vertex index; 0 for the pixel), then the value's 4 floats
pub const TRACE_RECORD_WORDS: u32 = 6;
/// Trace header register of an export (`TRACE_RECORD_WORDS`)
pub const TRACE_EXPORT: u32 = 0x80;
/// Words of the trace buffer (records stop before its end)
pub const TRACE_WORDS: u32 = 1 << 20;
/// Vertex flag bit `SLOTS_IN_CACHE_SHIFT + slot` (`VERTEX_FLAGS_PUSH_OFFSET`): vertex slot
/// `slot` reads the vertex cache buffer, without it the upload buffer. The slot's base is
/// apart from it, a word offset in that buffer taken modulo 2^32: a copy that leaves out the
/// first words of a vertex buffer has its base that many words before the copy, below zero
/// when the copy lies near the buffer's start (`VulkanRenderer::upload_vertex_words`). The
/// top `VERTEX_SLOTS` bits of the word.
pub const SLOTS_IN_CACHE_SHIFT: u32 = u32::BITS - VERTEX_SLOTS as u32;
pub const BINDING_FIRST_TEXTURE: u32 = 2;
/// Descriptor sets: 0 holds the constants and vertices, 1 the textures (bound separately:
/// textures change less often than the constant block's offset)
pub const TEXTURE_SET: u32 = 1;
/// Texture slots of the set: the pixel shader's from 0, the vertex shader's from here
pub const VERTEX_TEXTURE_FIRST: u32 = 12;
pub const VERTEX_TEXTURES: u32 = 4;
pub(crate) const TEXTURE_BINDINGS: u32 = VERTEX_TEXTURE_FIRST + VERTEX_TEXTURES;
/// Float constants of one stage; pixel shader constants follow the vertex shader's
pub const STAGE_CONSTANTS: u32 = 256;
pub const CONSTANT_VECTORS: u32 = 2 * STAGE_CONSTANTS;
/// After the constants: the alpha test (x = RB_COLORCONTROL ALPHA_FUNC, 7 when disabled;
/// y = RB_ALPHA_REF), set by the renderer per draw
pub const ALPHA_TEST_VECTOR: u32 = CONSTANT_VECTORS;
/// Texture fetch constants shared by both stages. The runtime gains follow alpha-test state:
/// each sampled component is multiplied by 2^EXP_ADJUST, except descriptor-swizzled 0/1.
pub const TEXTURE_GAIN_FIRST: u32 = ALPHA_TEST_VECTOR + 1;
/// Vectors of the vertex / interpreter uniform block (set 0, binding 0)
pub const UNIFORM_VECTORS: u32 = TEXTURE_GAIN_FIRST + TEXTURE_CONSTANTS;
/// Set 0, binding 5: pixel stage uniform block (alpha test, texture gains, pixel float constants)
/// bound at its own dynamic offset so vertex-only and pixel-only constant updates stay separate.
pub const BINDING_PIXEL_CONSTANTS: u32 = 5;
/// The transform feedback buffer positions are captured into (`ControlConstants::capture_position`)
pub const POSITION_CAPTURE_BUFFER: u32 = 0;
/// Bytes a captured vertex takes: its position, a vec4
pub const POSITION_CAPTURE_STRIDE: u32 = 16;
pub const PIXEL_ALPHA_TEST_VECTOR: u32 = 0;
/// Per-target `RB_COLOR_INFO.COLOR_EXP_BIAS` RGB write scales (`2^bias` for targets 0..3)
pub const PIXEL_COLOR_BIAS_VECTOR: u32 = 1;
pub const PIXEL_TEXTURE_GAIN_FIRST: u32 = 2;
pub const PIXEL_STAGE_FIRST: u32 = PIXEL_TEXTURE_GAIN_FIRST + TEXTURE_CONSTANTS;
pub const PIXEL_UNIFORM_VECTORS: u32 = PIXEL_STAGE_FIRST + STAGE_CONSTANTS;
/// Minimal no-op Xenos pixel shader (`EXECEND ADDR(0) CNT(0); NOP`) used when a depth-only draw
/// has `SQ_PROGRAM_CNTL.PS_EXPORT_MODE == 0` (`SetPixelShader(NULL)`), preventing a stale
/// previous pixel shader's `KILL` instructions from discarding depth/stencil fragments.
pub const NULL_PIXEL_SHADER: [u32; 3] = [0x0000_0000, 0x0000_2000, 0x0000_0000];
/// Vertex buffers (fetch constants) one shader may use
pub const VERTEX_SLOTS: usize = 8;
/// Memory export (eA = export 32, eM0-eM4 = exports 33-37, after ALLOC Memory): a vertex
/// shader that exports to memory writes records of `MEMEXPORT_RECORD_WORDS` words (eA's x, y
/// and z as they were at that write, n of eMn in place of eA.w, then the four data words, as
/// bits; eMn goes to element index + n) into the upload buffer
/// from the word offset in push-constant slot `MEMEXPORT_SLOT`: record (vertex × records per
/// vertex + k) for the shader's k-th eM write in program order (`Translated::memexport_records`).
/// A shader may set eA again and write eM0-eM3 once more (Gears of War 3's GPU memory copy:
/// two groups of four 8-byte elements a vertex); numbered by eM index the second group took
/// the first one's records and half of every copy was lost. The renderer writes the records
/// into memory after the draw (`Translated::memexport`)
pub const MEMEXPORT_SLOT: usize = VERTEX_SLOTS - 1;
pub const MEMEXPORT_RECORD_WORDS: u32 = 8;
/// eM exports there are (eM0-eM4)
pub const MEMEXPORT_DATA: u32 = 5;
/// eM writes one vertex shader may make (in program order, after unrolling)
pub const MEMEXPORT_RECORDS_MAX: u32 = 64;
const EXPORT_ADDRESS: u32 = 32;
const EXPORT_DATA_FIRST: u32 = 33;
pub const PUSH_BYTES: u32 = 80;
/// Byte offset of the vertex flags (member 4's last word): the top bits name the vertex
/// slots read from the vertex cache (`SLOTS_IN_CACHE_SHIFT`).
pub const VERTEX_FLAGS_PUSH_OFFSET: usize = PUSH_BYTES as usize + 12;
/// Member and component of the vertex flags in the push constant block
const VERTEX_FLAGS_MEMBER: i32 = 4;
const VERTEX_FLAGS_COMPONENT: i32 = 3;
/// Byte offset in push constants of the unshifted Xenos viewport (`vport`, member 5) and
/// `PA_SU_VTX_CNTL` subpixel quantization parameters (`su_vtx`, member 6).
pub const VPORT_PUSH_OFFSET: usize = 96;
/// Guard-band coordinate bound for pre-window-offset fixed-point X/Y quantization (AMD Radeon
/// R6xx 3D Register Reference Guide, PA_SC_WINDOW_OFFSET / PA_SU_VTX_CNTL; Vulkan 1.0 §27.6
/// guaranteed `viewportBoundsRange` [-8192, 8191]).
const GUARD_BAND_LIMIT: f32 = 8192.0;
/// Registers a shader addresses (6-bit fields)
const REGISTERS: u32 = 64;
pub const INTERPOLANTS: u32 = 16;
pub const COLOR_TARGETS: u32 = 4;

const EXPORT_POSITION: u32 = 62;
const EXPORT_POINT_SIZE: u32 = 63;
/// Pixel shader export of the fragment's depth (its X; the vertex shader's 62 and 63 are
/// position and point size). Gears of War writes it in ~250k draws a minute.
const EXPORT_DEPTH: u32 = 61;
/// Mini vertex fetches reuse the previous fetch's constant and stride (gpu-005 `is_mini`)
pub(crate) const VERTEX_FETCH_MINI_BIT: u32 = 32 + 30;

/// a2xx_sq_surfaceformat values the vertex fetch converts
pub mod format {
    pub const K_8_8_8_8: u32 = 6;
    pub const K_2_10_10_10: u32 = 7;
    pub const K_10_11_11: u32 = 16;
    pub const K_11_11_10: u32 = 17;
    pub const K_16_16: u32 = 25;
    pub const K_16_16_16_16: u32 = 26;
    pub const K_16_16_FLOAT: u32 = 31;
    pub const K_16_16_16_16_FLOAT: u32 = 32;
    pub const K_32: u32 = 33;
    pub const K_32_32: u32 = 34;
    pub const K_32_32_32_32: u32 = 35;
    pub const K_32_FLOAT: u32 = 36;
    pub const K_32_32_FLOAT: u32 = 37;
    pub const K_32_32_32_32_FLOAT: u32 = 38;
    pub const K_32_32_32_FLOAT: u32 = 57;
}

/// How a packed vertex format lays out its components: (word, bit offset, bits) each, from
/// the least significant bits (component 0 lowest, as FMT_8_8_8_8 reads), and whether the
/// fields are half floats.
pub(crate) fn packed_layout(format: u32) -> Option<(Vec<(u32, u32, u32)>, bool)> {
    use format::*;
    let fields = |words: &[&[u32]]| -> Vec<(u32, u32, u32)> {
        let mut out = Vec::new();
        for (word, widths) in words.iter().enumerate() {
            let mut offset = 0;
            for &bits in widths.iter() {
                out.push((word as u32, offset, bits));
                offset += bits;
            }
        }
        out
    };
    Some(match format {
        K_8_8_8_8 => (fields(&[&[8, 8, 8, 8]]), false),
        K_2_10_10_10 => (fields(&[&[10, 10, 10, 2]]), false),
        // Named from the most significant field, as 2:10:10:10 (W in the top two bits):
        // 10:11:11 holds X and Y in 11 bits from the bottom, Z in the top 10; 11:11:10 the
        // reverse (Fable II's normals; the order is assumed from 2:10:10:10's)
        K_10_11_11 => (fields(&[&[11, 11, 10]]), false),
        K_11_11_10 => (fields(&[&[10, 11, 11]]), false),
        K_16_16 => (fields(&[&[16, 16]]), false),
        K_16_16_16_16 => (fields(&[&[16, 16], &[16, 16]]), false),
        K_16_16_FLOAT => (fields(&[&[16, 16]]), true),
        K_16_16_16_16_FLOAT => (fields(&[&[16, 16], &[16, 16]]), true),
        K_32 => (fields(&[&[32]]), false),
        K_32_32 => (fields(&[&[32], &[32]]), false),
        K_32_32_32_32 => (fields(&[&[32], &[32], &[32], &[32]]), false),
        _ => return None,
    })
}

/// The scalar opcode of ALU instructions without a scalar operation
const SCALAR_NONE: u32 = 63;
/// TEX_SET_TEX_LOD (instr_fetch_opc_t)
const FETCH_SET_TEXTURE_LOD: u32 = 24;
/// TEX_GET_GRADIENTS (instr_fetch_opc_t)
const FETCH_GET_GRADIENTS: u32 = 18;
/// PRED_SETEs .. PRED_SETGTEs: compare the operand with 0
const PREDICATE_SET_FIRST: u32 = 27;
const PREDICATE_SET_LAST: u32 = 30;
/// MUL_CONST_0 .. SUB_CONST_1 (`constant_scalar`)
/// RETAIN_PREV: writes its operand, leaves PS unchanged
const RETAIN_PREVIOUS: u32 = 50;
/// MOVAs / MOVA_FLOORs: the operand rounded (to nearest / down) into the address register a0
const MOVE_ADDRESS: u32 = 23;
const MOVE_ADDRESS_FLOOR: u32 = 24;
/// a0's range (AMD R600 ISA, MOVA)
const ADDRESS_MIN: i32 = -256;
const ADDRESS_MAX: i32 = 255;
/// PRED_SET_INVs, PRED_SET_CLRs, PRED_SET_RESTOREs (AMD R600 ISA, same family)
const PREDICATE_INVERT: u32 = 31;
const PREDICATE_POP: u32 = 32;
const PREDICATE_CLEAR: u32 = 33;
const PREDICATE_RESTORE: u32 = 34;
/// PRED_SETE_PUSHv .. PRED_SETGTE_PUSHv
const PREDICATE_PUSH_FIRST: u32 = 20;
const PREDICATE_PUSH_LAST: u32 = 23;
/// KILLEv .. KILLNEv
const VECTOR_KILL_FIRST: u32 = 24;
const VECTOR_KILL_LAST: u32 = 27;
/// KILLEs .. KILLONEs
const SCALAR_KILL_FIRST: u32 = 35;
const SCALAR_KILL_LAST: u32 = 39;
/// ADDs, MULs, MAXs, MINs, SUBs: the scalar operations of two operands (src3's z and w)
const SCALAR_ADD: u32 = 0;
const SCALAR_MULTIPLY: u32 = 2;
const SCALAR_MAX: u32 = 5;
const SCALAR_MIN: u32 = 6;
const SCALAR_SUBTRACT: u32 = 25;
/// SETGTs: 1.0 when the operand is greater than 0.0
const SCALAR_SET_GREATER: u32 = 8;
/// MUL_PREV2s: not translated
const SCALAR_MULTIPLY_PREVIOUS_TWICE: u32 = 4;
/// SQRT_IEEE: the last of the scalar operations numbered from 0 the translator handles
const SCALAR_SQUARE_ROOT: u32 = 40;
/// SIN: SIN, COS and RETAIN_PREV follow
const SCALAR_SINE: u32 = 48;

/// Whether `scalar_operation` translates scalar `opcode` (the constant operations, 42-47, are
/// translated apart: `CONSTANT_SCALAR_FIRST`). Kept next to that match: inspection asks this
pub(super) fn scalar_operation_translated(opcode: u32) -> bool {
    opcode != SCALAR_MULTIPLY_PREVIOUS_TWICE
        && (opcode <= SCALAR_SQUARE_ROOT || (SCALAR_SINE..=RETAIN_PREVIOUS).contains(&opcode))
}

/// Whether `vector_operation` translates vector `opcode`: all up to the kills
pub(super) fn vector_operation_translated(opcode: u32) -> bool {
    opcode <= VECTOR_KILL_LAST
}

/// Whether scalar `opcode` reads two channels of its source (z and w) rather than w alone
pub(super) fn scalar_reads_two_channels(opcode: u32) -> bool {
    matches!(
        opcode,
        SCALAR_ADD | SCALAR_MULTIPLY | SCALAR_MAX | SCALAR_MIN | SCALAR_SUBTRACT
    )
}

/// Whether vector `opcode` is a kill (it acts with no channel written)
pub(super) fn is_vector_kill(opcode: u32) -> bool {
    (VECTOR_KILL_FIRST..=VECTOR_KILL_LAST).contains(&opcode)
}

/// Whether scalar `opcode` is a kill
pub(super) fn is_scalar_kill(opcode: u32) -> bool {
    (SCALAR_KILL_FIRST..=SCALAR_KILL_LAST).contains(&opcode)
}
/// Relative constant addressing (ALU bit 61): bit 63 makes the instruction's first constant
/// operand c[index + a0], bit 62 its second. Derived from NFS MW's pixel shaders (ps
/// 120d0132): after `MOVAs R1.z`, `ADD C7.x, C254.z` sets 61 and 63 (C7 is a table, C254
/// fixed numbers), `MAX C13.x, C13.x` sets 61, 62 and 63, `MUL C13.x, C0.x` 61 and 63.
const RELATIVE_FIRST_CONSTANT: u32 = 63;
const RELATIVE_SECOND_CONSTANT: u32 = 62;

/// A fetch instruction's filter field that leaves the fetch constant's filter in force
/// (`instr_tex_filter_t` TEX_FILTER_USE_FETCH_CONST), and the same for its anisotropy
/// (`instr_aniso_filter_t` ANISO_FILTER_USE_FETCH_CONST)
const FILTER_FROM_CONSTANT: u32 = 3;
const ANISOTROPY_FROM_CONSTANT: u32 = 7;
/// Fetch destination selects
const SELECT_ZERO: u32 = 4;
const SELECT_ONE: u32 = 5;
const SELECT_KEEP: u32 = 7;

thread_local! {
    /// Whether the shader being translated is the one FREY_PS_SHOW_HASH names (set by the
    /// renderer around `translate`)
    pub static SHOW_THIS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether the vertex shader being translated is the one FREY_VS_CAPTURE names (set by the
    /// renderer around `translate`)
    pub static CAPTURE_THIS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Debugging (env FREY_VS_CAPTURE=<vertex shader hash prefix>): eA.x of the memory-export
/// records that carry a vertex's raw position (eM0) and its clip position (eM1) instead of
/// memory data; the renderer prints them (`VS_CAPTURE_MARKER`, eA.y = the vertex index)
pub const VS_CAPTURE_MARKER: u32 = 0xCAFE;

/// A translated shader and what the renderer must bind for it.
#[derive(Clone, Debug)]
pub struct Translated {
    pub spirv: Vec<u32>,
    /// Vertex fetch constant numbers, in slot order (push constant slot bases)
    pub vertex_slots: Vec<u32>,
    /// Per slot: words read per vertex (largest stride, and offset + size of any fetch);
    /// `WHOLE_BUFFER` when the shader computes the index (the whole fetch constant's buffer)
    pub vertex_words: Vec<u32>,
    /// Per slot: the stride in words the shader indexes with
    pub vertex_strides: Vec<u32>,
    /// Per slot: that stride when every fetch of the slot indexes with it by the vertex's own
    /// index, else 0. A draw then reads no word below its lowest index times the stride, and
    /// a copy made for the draw alone may start there (`VulkanRenderer::upload_vertex_words`)
    pub vertex_range_strides: Vec<u32>,
    /// Per slot: the index the shader computes for its fetches of the slot, when they all use
    /// one that can be bounded for a draw (`crate::vertex_index_reach`); such a slot's
    /// `vertex_words` is `WHOLE_BUFFER`
    pub vertex_computed: Vec<Option<ComputedFetch>>,
    /// The first non-colour vertex fetch (usually the position): slot and word offset
    pub position_fetch: Option<(usize, u32)>,
    /// That fetch's vertex format (`format`)
    pub position_format: u32,
    /// Whether that fetch's integer components are signed (rectangle completion)
    pub position_signed: bool,
    /// Whether that fetch's index is one the shader computed, not the vertex index itself: the
    /// draw's vertices then say nothing about which buffer elements it reads (Gears of War 3's
    /// quads fetch at C252.x + index × C253.x)
    pub position_index_computed: bool,
    /// Texture fetch constant numbers, in binding order
    pub textures: Vec<u32>,
    /// Actual descriptor bindings, ordered within this shader stage.
    pub(crate) texture_bindings: Vec<TextureBinding>,
    /// Bitmask of texture fetch constants (`0..32`) sampled by this shader
    pub texture_mask: u32,
    /// VS: interpolants written (bit n = export n)
    pub interpolants: u32,
    /// PS: color targets written
    pub colors: u32,
    /// Constants the shader reads: its stage's highest index + 1 (indices are static)
    pub constants: u32,
    /// Bitmask of constant vectors (`0..256`) read by this stage (all ones with relative addressing)
    pub constants_used: [u64; 4],
    /// The constant vectors it reads, as runs (first, count): all of the stage's with
    /// relative addressing. Only these are written into a draw's constant block, at their
    /// own places (the shader reads no other): a shader reading c0-c3 and c220 had all 221
    /// written, ~865 words a stage in Fable II's crowd
    pub constant_runs: Vec<(u32, u32)>,
    /// VS: exports to memory (`MEMEXPORT_SLOT`)
    pub memexport: bool,
    /// VS: memory export records each vertex writes (its eM writes, `MEMEXPORT_SLOT`)
    pub memexport_records: u32,
    /// VS: a hardware tessellated patch's evaluation stage (`PATCH_HARDWARE`)
    pub tessellated: bool,
    /// What the translation leaves out or approximates (instructions, instruction fields), for
    /// the renderer's report
    pub notes: Vec<&'static str>,
}

impl Translated {
    /// The first field of what the renderer binds and reports for a shader (all but its
    /// SPIR-V) in which `self` and `other` differ, by name; None when they agree. Notes count:
    /// the GPU thread reports the inspected ones, so a translation approximating more would
    /// otherwise go unreported
    pub fn interface_difference(&self, other: &Translated) -> Option<&'static str> {
        let fields = [
            ("vertex slots", self.vertex_slots == other.vertex_slots),
            ("vertex words", self.vertex_words == other.vertex_words),
            (
                "vertex strides",
                self.vertex_strides == other.vertex_strides,
            ),
            (
                "vertex range strides",
                self.vertex_range_strides == other.vertex_range_strides,
            ),
            (
                "vertex computed",
                self.vertex_computed == other.vertex_computed,
            ),
            (
                "position fetch",
                self.position_fetch == other.position_fetch,
            ),
            (
                "position format",
                self.position_format == other.position_format,
            ),
            (
                "position signed",
                self.position_signed == other.position_signed,
            ),
            (
                "position index computed",
                self.position_index_computed == other.position_index_computed,
            ),
            ("textures", self.textures == other.textures),
            (
                "texture bindings",
                self.texture_bindings == other.texture_bindings,
            ),
            ("texture mask", self.texture_mask == other.texture_mask),
            ("interpolants", self.interpolants == other.interpolants),
            ("colors", self.colors == other.colors),
            ("constants", self.constants == other.constants),
            (
                "constants used",
                self.constants_used == other.constants_used,
            ),
            ("constant runs", self.constant_runs == other.constant_runs),
            ("memexport", self.memexport == other.memexport),
            (
                "memexport records",
                self.memexport_records == other.memexport_records,
            ),
            ("tessellated", self.tessellated == other.tessellated),
            ("notes", self.notes == other.notes),
        ];
        fields
            .into_iter()
            .find(|&(_, same)| !same)
            .map(|(name, _)| name)
    }
}

/// `Translated::vertex_words` of a slot read at indices the shader computed
pub const WHOLE_BUFFER: u32 = u32::MAX;

/// A vertex fetch's index as translated: the float value floored for the fetch
struct FetchIndex {
    slot: usize,
    value: Id,
    stride: u32,
    /// Not the vertex's own index (`Translated::position_index_computed`)
    computed: bool,
}

/// A slot's fetch index the shader computes, as an expression a draw can bound
/// (`Translated::vertex_computed`)
#[derive(Clone, Debug, PartialEq)]
pub struct ComputedFetch {
    /// The index of every fetch of the slot, each once
    pub indices: Vec<crate::vertex_index_reach::Expr>,
    /// The fetched fields the indices are made from, each once (`Expr::fields`)
    pub fields: Vec<crate::vertex_index_reach::FetchedField>,
    /// Words per element, and words of an element any fetch of the slot reads
    pub stride: u32,
    pub words: u32,
}

/// Debugging: a traced shader's buffer, gl_FragCoord (pixel shaders) and the traced pixel or
/// vertex range (`Builder::declare_trace`)
#[derive(Clone, Copy)]
struct Trace {
    buffer: Id,
    coord: Option<Id>,
    wanted: [u32; 2],
}

/// Texture fetch instruction filter: point sampling (`Fetch::texture_filters`)
const FILTER_POINT: u32 = 0;

/// `ControlConstants::param_gen`: pixel centres at +0.5 (PA_SU_VTX_CNTL PIX_CENTER 1)
pub const PARAM_GEN_OPENGL_CENTER: u32 = 1 << 16;
/// `ControlConstants::param_gen`: a point primitive generates the S/T coordinates in Z/W.
pub const PARAM_GEN_POINT_COORD: u32 = 1 << 17;

/// `ControlConstants::patch` bits. The inputs a patch's vertex shader gets are not documented
/// here: R0.x = the patch index, R0.yzw = the corner's barycentric coordinates and R1.x = the
/// corner number is the working assumption (Fable II's terrain compares R1.x with 0, 1, 3, 2
/// and reads R0.y, R0.z); the other bits select alternatives while the convention is settled
pub const PATCH_ON: u32 = 1;
/// R1.x = 0 instead of the corner number
pub const PATCH_R1_ZERO: u32 = 2;
/// Quad patches, tessellated: each is a grid of (S + 1)² vertices, S its segments a side, and
/// a vertex index is `quad_patch_vertex` (patch, S, j, i): (u, v) = (i, j) / S in R0.y, R0.z;
/// the renderer draws two triangles a grid square
pub const PATCH_QUAD: u32 = 8;
/// With `PATCH_QUAD`: the shader is the tessellation evaluation stage of a hardware
/// tessellated patch (`crate::tessellation`): R0 = (patch number, u, v, 0) from the patch's
/// cell (number << 5 | segments - 1, a per-patch input at location 0) and the tessellation
/// coordinate; no point size, no vertex index (memory exports are not tessellated so)
pub const PATCH_HARDWARE: u32 = 1 << 8;
/// Bits of the grid column, row and S - 1 in a quad patch vertex index (S at most 32)
const PATCH_GRID_BITS: u32 = 6;
const PATCH_SEGMENT_BITS: u32 = 5;

/// The vertex index of grid vertex (`i`, `j`) of quad patch `patch` with `segments` a side
pub fn quad_patch_vertex(patch: u32, segments: u32, j: u32, i: u32) -> u32 {
    let at = (patch << PATCH_SEGMENT_BITS | (segments - 1)) << PATCH_GRID_BITS | j;
    at << PATCH_GRID_BITS | i
}
/// Bits 4-6: which permutation of the barycentric axes the corners take (0: corner k = axis k)
pub const PATCH_ORDER_SHIFT: u32 = 4;
const PATCH_ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// Instructions clauses `start..end` emit once unrolled (nested loops times their counts)
fn unrolled_size(cfs: &[Cf], start: usize, end: usize, control: &ControlConstants) -> u64 {
    let mut size = 0u64;
    let mut index = start;
    while index < end {
        let clause = cfs[index];
        match clause.opcode() {
            CfOpcode::LoopStart => {
                let mut depth = 0;
                let close = (index + 1..end).find(|&i| match cfs[i].opcode() {
                    CfOpcode::LoopStart => {
                        depth += 1;
                        false
                    }
                    CfOpcode::LoopEnd if depth == 0 => true,
                    CfOpcode::LoopEnd => {
                        depth -= 1;
                        false
                    }
                    _ => false,
                });
                let Some(close) = close else { return size };
                let count = u64::from(
                    control
                        .loop_count(clause.loop_id())
                        .min(MAX_UNROLLED_ITERATIONS),
                );
                size = size.saturating_add(count.saturating_mul(unrolled_size(
                    cfs,
                    index + 1,
                    close,
                    control,
                )));
                index = close + 1;
                continue;
            }
            CfOpcode::Exec
            | CfOpcode::ExecEnd
            | CfOpcode::CondExec
            | CfOpcode::CondExecEnd
            | CfOpcode::CondPredExec
            | CfOpcode::CondPredExecEnd
            | CfOpcode::CondExecPredClean
            | CfOpcode::CondExecPredCleanEnd => size += u64::from(clause.exec_count()),
            _ => {}
        }
        index += 1;
    }
    size
}

/// Loops are unrolled up to this many iterations
pub(crate) const MAX_UNROLLED_ITERATIONS: u32 = 64;
/// Loops with at least this many iterations (or >= 2 iterations with a large body of
/// >= SPIRV_LOOP_MIN_BODY instructions) are emitted as real SPIR-V OpLoopMerge loops
/// instead of unrolled, shrinking cold-start SPIR-V size and driver compile time.
const SPIRV_LOOP_MIN_ITERATIONS: u32 = 3;
const SPIRV_LOOP_MIN_BODY: u64 = 8;

#[derive(Clone, Copy)]
enum LoopAl {
    Static(i32),
    Dynamic {
        counter: Id,
        start: i32,
        step: i32,
        count: u32,
    },
}

#[derive(Clone, Copy)]
pub(super) enum DestTarget {
    Fixed(u32),
    Relative {
        base: u32,
        counter: Id,
        start: i32,
        step: i32,
        count: u32,
    },
}

#[derive(Clone, Copy)]
pub(super) enum ScalarOperands {
    Inactive,
    Folded(f32),
    ConstantOp,
    ClearPredicate,
    Channels { z: Id, w: Id },
}

/// Whether `LOOP_START..LOOP_END` at `loop_index..=close` can be emitted as a structured
/// SPIR-V `OpLoopMerge` loop (including intra-body forward `CondJmp`s and early-exit breaks).
fn loop_can_use_spirv(
    cfs: &[Cf],
    slots: &[Slot],
    loop_index: usize,
    close: usize,
    traced: bool,
) -> bool {
    for (i, cf) in cfs.iter().enumerate() {
        if !(loop_index..=close).contains(&i) && cf.opcode() == CfOpcode::CondJmp {
            let target = cf.jump_address() as usize;
            if (loop_index + 1..=close).contains(&target) {
                return false;
            }
        }
    }
    for j in (loop_index + 1)..close {
        let clause = cfs[j];
        let opcode = clause.opcode();
        if opcode.is_end() {
            return false;
        }
        match opcode {
            CfOpcode::Nop
            | CfOpcode::Alloc
            | CfOpcode::MarkVsFetchDone
            | CfOpcode::LoopStart
            | CfOpcode::LoopEnd => {}
            CfOpcode::CondJmp => {
                if (clause.jump_address() as usize) <= j {
                    return false;
                }
            }
            CfOpcode::Exec
            | CfOpcode::CondExec
            | CfOpcode::CondPredExec
            | CfOpcode::CondExecPredClean => {
                let mut sequence = clause.exec_sequence();
                for i in 0..clause.exec_count() {
                    let address = (clause.exec_address() + i) as usize;
                    if sequence & 1 == 0 {
                        if let Some(&slot) = slots.get(address) {
                            let alu = Alu(slot);
                            if alu.export()
                                && (EXPORT_DATA_FIRST..EXPORT_DATA_FIRST + MEMEXPORT_DATA)
                                    .contains(&alu.vector_dest())
                            {
                                return false;
                            }
                            if traced
                                && !alu.export()
                                && (alu.vector_dest_relative() || alu.scalar_dest_relative())
                            {
                                return false;
                            }
                        }
                    }
                    sequence >>= 2;
                }
            }
            _ => return false,
        }
    }
    true
}
/// Instructions emitted for one shader at most, unrolled copies counted: the limit per loop
/// alone let three nested loops of 32 make 32768 copies of the body (29 ms, 4 MB of SPIR-V)
pub(crate) const MAX_EMITTED_INSTRUCTIONS: u32 = 16384;
/// `skip` once an EXEC_END ran: every clause after is skipped
const SKIP_ALL: i32 = i32::MAX;

/// The `skip` value(s) translation can prove at a point of the code: its stores are constants,
/// so it is exactly one value until a jump is taken in some lanes only (a predicated jump or
/// end), after which it is one of several, none above a known clause
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SkipKnown {
    /// Every lane holds this value
    Exactly(i32),
    /// Lanes may differ; no lane holds more than this
    AtMost(i32),
}

/// `volumes` / `cubes` have bit n set when texture fetch constant n is a 3D / cube texture:
/// the fetch instruction does not say, the constant does, so a shader is translated per kind
/// of texture it is drawn with (2D otherwise).
pub fn translate(
    words: &[u32],
    stage: Stage,
    interpolants: u32,
    volumes: u32,
    cubes: u32,
    control: &ControlConstants,
) -> Result<Translated, String> {
    translate_with_sampler_lod_bias(words, stage, interpolants, volumes, cubes, control, None)
}

pub(crate) fn translate_with_sampler_lod_bias(
    words: &[u32],
    stage: Stage,
    interpolants: u32,
    volumes: u32,
    cubes: u32,
    control: &ControlConstants,
    sampler_lod_bias_limit: Option<f32>,
) -> Result<Translated, String> {
    translate_with_sampler_options(
        words,
        stage,
        interpolants,
        volumes,
        cubes,
        control,
        SamplerOptions {
            instruction_overrides: true,
            lod_bias_limit: sampler_lod_bias_limit,
        },
    )
}

#[derive(Default)]
struct SamplerOptions {
    instruction_overrides: bool,
    lod_bias_limit: Option<f32>,
}

fn translate_with_sampler_options(
    words: &[u32],
    stage: Stage,
    interpolants: u32,
    volumes: u32,
    cubes: u32,
    control: &ControlConstants,
    sampler: SamplerOptions,
) -> Result<Translated, String> {
    if stage == Stage::Pixel
        && control.param_gen != 0
        && !(1..=REGISTERS).contains(&(control.param_gen & 0xFF))
    {
        return Err("PARAM_GEN position register outside the pixel register file".into());
    }
    let slots = slots(words);
    let cfs = control_flow(&slots);
    if !cfs.iter().any(|clause| clause.opcode().is_end()) {
        return Err("no EXEC_END".into());
    }
    let translate = |overrides, exhausted| {
        let mut builder = Builder::new(stage, interpolants, control);
        builder.volumes = volumes;
        builder.cubes = cubes;
        builder.jumps = cfs
            .iter()
            .any(|clause| clause.opcode() == CfOpcode::CondJmp);
        let mut jump_targets: Vec<i32> = cfs
            .iter()
            .filter(|clause| clause.opcode() == CfOpcode::CondJmp)
            .map(|clause| clause.jump_address() as i32)
            .collect();
        jump_targets.push(0);
        jump_targets.sort_unstable();
        jump_targets.dedup();
        builder.jump_targets = jump_targets;
        builder.float10_targets = control.float10_targets;
        builder.unorm_targets = control.unorm_targets;
        builder.patch = control.patch;
        builder.param_gen = control.param_gen;
        builder.depth_export = control.depth_export;
        builder.skip_fixed_alpha_test = control.skip_fixed_alpha_test;
        builder.sampler_overrides = overrides;
        builder.sampler_lod_bias_limit = sampler.lod_bias_limit;
        if exhausted {
            builder.note(
                "sampler overrides exceed this stage's descriptor slots; using fetch constants",
            );
        }
        let emitted = emit_clauses(&mut builder, &cfs, &slots, 0, cfs.len(), control);
        let full = builder.sampler_bindings_full;
        (emitted.map(|()| builder.finish()), full)
    };
    let (result, full) = translate(sampler.instruction_overrides, false);
    if sampler.instruction_overrides && full {
        translate(false, true).0
    } else {
        result
    }
}

/// Translates control flow clauses `start..end` in order. Jumps go forward only: a taken
/// jump sets `skip` to its target and every clause runs only where `skip` is not past it
/// (any nesting and crossing of jumps works so); an EXEC_END skips all that follows. Loops
/// (LOOP_START..LOOP_END) are unrolled by their constant's count; bool-conditioned clauses
/// and jumps are decided by their constant at translation.
fn emit_clauses(
    builder: &mut Builder,
    cfs: &[Cf],
    slots: &[Slot],
    start: usize,
    end: usize,
    control: &ControlConstants,
) -> Result<(), String> {
    let mut index = start;
    let combine_predicates =
        builder.stage == Stage::Vertex && builder.trace.is_none() && builder.active.is_none();
    let mut next_region = if combine_predicates { start } else { end };
    while index < end {
        // A jump back to this clause from a later one (inside this range) closes a loop
        if let Some(back) = backward_jump_to(cfs, index, end) {
            emit_jump_loop(builder, cfs, slots, index, back, control)?;
            index = back + 1;
            continue;
        }
        if builder.jumps {
            if let SkipKnown::Exactly(skip) = builder.skip_known {
                if cfs[index].opcode() != CfOpcode::LoopStart && skip > index as i32 {
                    index += 1;
                    continue;
                }
            }
        }
        if combine_predicates
            && builder.jumps
            && !predicate_branches()
            && builder.needs_runtime_skip_check(index)
        {
            let mut span_end = index;
            let mut has_exec = false;
            while span_end < end {
                if span_end > index
                    && (builder.is_jump_target(span_end)
                        || backward_jump_to(cfs, span_end, end).is_some())
                {
                    break;
                }
                match cfs[span_end].opcode() {
                    CfOpcode::Nop | CfOpcode::Alloc | CfOpcode::MarkVsFetchDone => {
                        span_end += 1;
                    }
                    CfOpcode::Exec
                    | CfOpcode::CondExec
                    | CfOpcode::CondPredExec
                    | CfOpcode::CondExecPredClean => {
                        has_exec = true;
                        span_end += 1;
                    }
                    _ => break,
                }
            }
            if has_exec {
                let condition = builder.skip_condition(index);
                let saved_skip_known = builder.skip_known;
                builder.branch_merging(condition, |b| {
                    b.skip_known = SkipKnown::AtMost(index as i32);
                    emit_clauses(b, cfs, slots, index, span_end, control)
                })?;
                builder.skip_known = saved_skip_known;
                index = span_end;
                continue;
            }
        }
        if combine_predicates && !builder.needs_runtime_skip_check(index) && index >= next_region {
            let (examined, emitted) =
                predicate_runs::emit(builder, cfs, index, end, slots, control)?;
            next_region = index + examined;
            if emitted {
                index = next_region;
                continue;
            }
        }
        let clause = cfs[index];
        let opcode = clause.opcode();
        let notes = &mut builder.notes;
        questions::control_flow(clause, |question| note_once(notes, question));
        match opcode {
            CfOpcode::Nop | CfOpcode::Alloc | CfOpcode::MarkVsFetchDone => {}
            CfOpcode::Exec
            | CfOpcode::ExecEnd
            | CfOpcode::CondExec
            | CfOpcode::CondExecEnd
            | CfOpcode::CondPredExec
            | CfOpcode::CondPredExecEnd
            | CfOpcode::CondExecPredClean
            | CfOpcode::CondExecPredCleanEnd => {
                let run = |builder: &mut Builder| -> Result<(), String> {
                    builder.emitted_instructions += clause.exec_count();
                    if builder.emitted_instructions > MAX_EMITTED_INSTRUCTIONS {
                        return Err(format!(
                            "unrolled loops past {MAX_EMITTED_INSTRUCTIONS} instructions"
                        ));
                    }
                    let sequence = clause.exec_sequence();
                    let batch_vertex = builder.stage == Stage::Vertex
                        && builder.active.is_none()
                        && builder.trace.is_none();
                    let mut i = 0;
                    while i < clause.exec_count() {
                        let address = (clause.exec_address() + i) as usize;
                        let slot = *slots
                            .get(address)
                            .ok_or_else(|| format!("instruction {address} past the end"))?;
                        let is_fetch = (sequence >> (2 * i)) & 1 != 0;
                        if batch_vertex && !is_fetch && i + 1 < clause.exec_count() {
                            let end = (clause.exec_address() + clause.exec_count()) as usize;
                            if let Some(remaining) = slots.get(address..end) {
                                let sequence = sequence >> (2 * i);
                                let count = builder.try_dot4_batch(remaining, sequence)?;
                                if count != 0 {
                                    i += count;
                                    continue;
                                }
                            }
                        }
                        if is_fetch && batch_vertex {
                            let first = Fetch(slot);
                            if first.opcode() == FETCH_VERTEX && !first.predicate_select() {
                                let first_const = if first.0.bit(VERTEX_FETCH_MINI_BIT) {
                                    builder.last_fetch.map(|(c, _)| c)
                                } else {
                                    Some(first.vertex_constant())
                                };
                                if let Some(target_const) = first_const {
                                    let mut batch = vec![first];
                                    let mut written_regs = 1u64 << first.dest_register();
                                    let mut j = i + 1;
                                    while j < clause.exec_count() {
                                        if (sequence >> (2 * j)) & 1 == 0 {
                                            break;
                                        }
                                        let next_addr = (clause.exec_address() + j) as usize;
                                        let Some(&next_slot) = slots.get(next_addr) else {
                                            break;
                                        };
                                        let next = Fetch(next_slot);
                                        if next.opcode() != FETCH_VERTEX || next.predicate_select()
                                        {
                                            break;
                                        }
                                        let next_const = if next.0.bit(VERTEX_FETCH_MINI_BIT) {
                                            target_const
                                        } else {
                                            next.vertex_constant()
                                        };
                                        if next_const != target_const {
                                            break;
                                        }
                                        if written_regs & (1u64 << next.source_register()) != 0 {
                                            break;
                                        }
                                        written_regs |= 1u64 << next.dest_register();
                                        batch.push(next);
                                        j += 1;
                                    }
                                    if batch.len() >= 2 {
                                        builder.vertex_fetch_batch(&batch)?;
                                        i = j;
                                        continue;
                                    }
                                }
                            }
                        }
                        if is_fetch {
                            builder.fetch(Fetch(slot))?;
                        } else {
                            builder.alu(Alu(slot))?;
                        }
                        builder.show_snapshot_after(address as u32);
                        builder.trace_after(address as u32, slot, is_fetch);
                        i += 1;
                    }
                    Ok(())
                };
                let is_end = opcode.is_end();
                builder.unless_skipped(index, |builder| {
                    match opcode {
                        CfOpcode::Exec | CfOpcode::ExecEnd => run(builder)?,
                        // Bool-conditioned: run where the constant equals the condition.
                        // COND_EXEC_PRED_CLEAN is bool-conditioned too (see `CfOpcode`)
                        CfOpcode::CondExec
                        | CfOpcode::CondExecEnd
                        | CfOpcode::CondExecPredClean
                        | CfOpcode::CondExecPredCleanEnd => {
                            if control.bool(clause.bool_address()) == clause.condition() {
                                run(builder)?;
                            }
                        }
                        // Predicated clauses run where the predicate equals the condition
                        _ if builder.stage == Stage::Vertex && builder.trace.is_none() => {
                            // Sample the predicate once for the whole EXEC clause. Vertex
                            // invocations do not need neighbouring lanes for derivatives.
                            let condition = builder.predicate_condition(clause.condition());
                            builder.branch_merging(condition, run)?;
                        }
                        _ => builder.when_predicate(clause.condition(), run)?,
                    }
                    if is_end {
                        builder.set_skip(SKIP_ALL);
                    }
                    Ok(())
                })?;
            }
            CfOpcode::CondJmp => {
                let target = clause.jump_address() as usize;
                // The target alone tells a backward jump: the direction bit is set on forward
                // jumps too (Mesa's a2xx compiler sets it when the target lies ahead). Backward
                // jumps are loops (`emit_jump_loop`); one reaching here crosses another loop's
                // bounds or jumps to itself
                if target <= index {
                    return Err(format!(
                        "jump {index} -> {target} (backward, not a nested loop)"
                    ));
                }
                builder.unless_skipped(index, |builder| {
                    if clause.force_call() {
                        builder.set_skip(target as i32);
                    } else if clause.predicated_jump() {
                        builder.when_predicate(clause.condition(), |builder| {
                            builder.set_skip(target as i32);
                            Ok(())
                        })?;
                    } else if control.bool(clause.bool_address()) == clause.condition() {
                        builder.set_skip(target as i32);
                    }
                    Ok(())
                })?;
            }
            CfOpcode::LoopStart => {
                // The matching LOOP_END (loops nest)
                let mut depth = 0;
                let close = (index + 1..end)
                    .find(|&i| match cfs[i].opcode() {
                        CfOpcode::LoopStart => {
                            depth += 1;
                            false
                        }
                        CfOpcode::LoopEnd if depth == 0 => true,
                        CfOpcode::LoopEnd => {
                            depth -= 1;
                            false
                        }
                        _ => false,
                    })
                    .ok_or("LOOP_START without its LOOP_END")?;
                let count = control.loop_count(clause.loop_id());
                if count > MAX_UNROLLED_ITERATIONS {
                    return Err(format!("loop of {count} iterations"));
                }
                if builder.jumps {
                    if let SkipKnown::Exactly(skip) = builder.skip_known {
                        if skip > close as i32 {
                            index = close + 1;
                            continue;
                        }
                    }
                }
                let body_size = unrolled_size(cfs, index + 1, close, control);
                if (count >= SPIRV_LOOP_MIN_ITERATIONS
                    || (count >= 2 && body_size >= SPIRV_LOOP_MIN_BODY))
                    && loop_can_use_spirv(cfs, slots, index, close, builder.trace.is_some())
                {
                    if u64::from(builder.emitted_instructions) + body_size
                        > u64::from(MAX_EMITTED_INSTRUCTIONS)
                    {
                        return Err(format!(
                            "unrolled loops past {MAX_EMITTED_INSTRUCTIONS} instructions"
                        ));
                    }
                    let outer_skip_known = builder.skip_known;
                    let outer_max = match outer_skip_known {
                        SkipKnown::Exactly(s) | SkipKnown::AtMost(s) => s,
                    };
                    let needs_outer_skip = builder.needs_runtime_skip_check(index);
                    let mut has_inner_jumps = false;
                    let mut max_inner_target = 0i32;
                    for j in (index + 1)..close {
                        if cfs[j].opcode() == CfOpcode::CondJmp {
                            has_inner_jumps = true;
                            max_inner_target = max_inner_target.max(cfs[j].jump_address() as i32);
                        }
                    }
                    let vertex_skip_exit =
                        builder.stage == Stage::Vertex && builder.active.is_none();
                    if builder.loop_depth == 0 {
                        builder.flush_registers_to_array();
                        builder.written_in_loop = 0;
                    }
                    builder.loop_depth += 1;
                    let counter = builder.m.id();
                    builder.loop_counters.push(counter);
                    let (loop_start, loop_step) = control.loop_start_step(clause.loop_id());
                    let zero = builder.m.int_constant(0);
                    let one = builder.m.int_constant(1);
                    let limit = builder.m.int_constant(count as i32);
                    let (int, boolean) = (builder.int, builder.boolean);
                    let (header, body_label, cont, merge) = (
                        builder.m.id(),
                        builder.m.id(),
                        builder.m.id(),
                        builder.m.id(),
                    );
                    builder.code(op::STORE, &[counter, zero]);
                    builder.code(op::BRANCH, &[header]);
                    builder.label(header);
                    let current = builder.compute(op::LOAD, int, &[counter]);
                    let mut keep_going =
                        builder.compute(op::S_LESS_THAN, boolean, &[current, limit]);
                    if builder.jumps
                        && vertex_skip_exit
                        && (needs_outer_skip || max_inner_target > close as i32)
                    {
                        let skip_cur = builder.load_skip();
                        let close_const = builder.m.int_constant(close as i32);
                        let active_in_loop = builder.compute(
                            op::S_LESS_THAN_EQUAL,
                            boolean,
                            &[skip_cur, close_const],
                        );
                        keep_going = builder.compute(
                            op::LOGICAL_AND,
                            boolean,
                            &[keep_going, active_in_loop],
                        );
                    }
                    builder.code(
                        op::LOOP_MERGE,
                        &[merge, cont, value::LOOP_CONTROL_DONT_UNROLL],
                    );
                    builder.code(op::BRANCH_CONDITIONAL, &[keep_going, body_label, merge]);
                    builder.label(body_label);
                    if builder.jumps {
                        builder.skip_known = if vertex_skip_exit {
                            SkipKnown::AtMost(index as i32)
                        } else if needs_outer_skip || has_inner_jumps {
                            SkipKnown::AtMost(outer_max.max(max_inner_target))
                        } else {
                            outer_skip_known
                        };
                    }
                    builder.loop_al.push(LoopAl::Dynamic {
                        counter,
                        start: loop_start,
                        step: loop_step,
                        count,
                    });
                    let body_res = emit_clauses(builder, cfs, slots, index + 1, close, control);
                    builder.loop_al.pop();
                    body_res?;
                    builder.code(op::BRANCH, &[cont]);
                    builder.label(cont);
                    if builder.jumps && has_inner_jumps {
                        let skip_cur = builder.load_skip();
                        let close_const = builder.m.int_constant(close as i32);
                        let in_loop = builder.compute(
                            op::S_LESS_THAN_EQUAL,
                            boolean,
                            &[skip_cur, close_const],
                        );
                        let next_skip =
                            builder.compute(op::SELECT, int, &[in_loop, zero, skip_cur]);
                        builder.store_skip(next_skip);
                    }
                    let current = builder.compute(op::LOAD, int, &[counter]);
                    let next = builder.compute(op::I_ADD, int, &[current, one]);
                    builder.code(op::STORE, &[counter, next]);
                    builder.code(op::BRANCH, &[header]);
                    builder.label(merge);
                    builder.loop_depth -= 1;
                    if builder.loop_depth == 0 {
                        builder.reload_written_registers();
                    }
                    if builder.jumps {
                        let post_max = if max_inner_target > close as i32 {
                            outer_max.max(max_inner_target)
                        } else {
                            outer_max
                        };
                        builder.skip_known = if !has_inner_jumps
                            && matches!(outer_skip_known, SkipKnown::Exactly(_))
                        {
                            outer_skip_known
                        } else {
                            SkipKnown::AtMost(post_max)
                        };
                    }
                    index = close + 1;
                    continue;
                }
                // The whole unrolled loop measured first: refused before any copy is made
                let size = u64::from(count) * unrolled_size(cfs, index + 1, close, control);
                if u64::from(builder.emitted_instructions) + size
                    > u64::from(MAX_EMITTED_INSTRUCTIONS)
                {
                    return Err(format!(
                        "unrolled loops past {MAX_EMITTED_INSTRUCTIONS} instructions"
                    ));
                }
                let (start, step) = control.loop_start_step(clause.loop_id());
                builder.loop_al.push(LoopAl::Static(start));
                for iteration in 0..count as i32 {
                    if let Some(slot) = builder.loop_al.last_mut() {
                        *slot = LoopAl::Static(start + iteration * step);
                    }
                    if let Err(err) = emit_clauses(builder, cfs, slots, index + 1, close, control) {
                        builder.loop_al.pop();
                        return Err(err);
                    }
                }
                builder.loop_al.pop();
                index = close + 1;
                continue;
            }
            other => return Err(format!("control flow {other:?}")),
        }
        index += 1;
    }
    Ok(())
}

/// The last clause in `start + 1..end` that jumps back to clause `start`: the end of the loop
/// `start..=back` (the outermost one when several jump there)
fn backward_jump_to(cfs: &[Cf], start: usize, end: usize) -> Option<usize> {
    (start + 1..end).rev().find(|&index| {
        cfs[index].opcode() == CfOpcode::CondJmp && cfs[index].jump_address() as usize == start
    })
}

/// A loop made of a jump back: clauses `start..back` are its body and clause `back` jumps to
/// `start` while its condition holds. Fallout: New Vegas's lighting shaders loop over the
/// lights so: a forward jump past the loop when there is none, then the body, which counts
/// the lights in a register, and a predicated jump back (`PRED_SETE` of "more lights" against
/// the count, jump where the predicate is false). Emitted as a SPIR-V loop.
///
/// Each lane keeps a flag "this lane goes round again" and the body runs under it as a lane
/// mask (`when_active`): a lane done with the loop writes nothing more. In a pixel shader the
/// loop goes round while any lane of the 2×2 quad wants to, so the four lanes always run it
/// together, as the console's quads do: the body samples textures at implicit LODs, whose
/// derivatives Vulkan leaves undefined where lanes of a quad part ways. Per lane, the same
/// replayed frame came out different every time (Fallout's lighting pass on a face showed the
/// back of the head through it, see-through trousers). The quad's "any" comes from fine
/// derivatives of the 0/1 flag, taken where all four lanes are: the body has no branches (its
/// predicates and jumps are lane masks too).
///
/// `skip` carries the rest, as for forward jumps: a lane that jumped past the loop's end skips
/// every clause of the body and the jump back, so it leaves the loop; a lane that jumped into
/// the body starts there; taking the jump back resumes at `start` (a forward jump inside the
/// body would otherwise go on skipping the clauses before its target).
fn emit_jump_loop(
    builder: &mut Builder,
    cfs: &[Cf],
    slots: &[Slot],
    start: usize,
    back: usize,
    control: &ControlConstants,
) -> Result<(), String> {
    if builder.active.is_some() || builder.branch_depth > 0 {
        return Err(format!("jump loop {start}..={back} inside a selection"));
    }
    if predicate_branches() {
        return Err(format!(
            "jump loop {start}..={back} with FREY_PREDICATE_BRANCHES"
        ));
    }
    let jump = cfs[back];
    if builder.loop_depth == 0 {
        builder.flush_registers_to_array();
        builder.written_in_loop = 0;
    }
    builder.loop_depth += 1;
    // Lanes come in with any `skip` and leave with any: no clause of the body or after it is
    // known to run without the check
    builder.skip_known = SkipKnown::AtMost(SKIP_ALL);
    let boolean = builder.boolean;
    let lane = builder.m.id();
    builder.jump_loop_lanes.push(lane);
    let all = builder.m.bool_constant(true);
    builder.code(op::STORE, &[lane, all]);
    let (header, body, cont, merge) = (
        builder.m.id(),
        builder.m.id(),
        builder.m.id(),
        builder.m.id(),
    );
    builder.code(op::BRANCH, &[header]);
    builder.label(header);
    builder.code(
        op::LOOP_MERGE,
        &[merge, cont, value::LOOP_CONTROL_DONT_UNROLL],
    );
    builder.code(op::BRANCH, &[body]);
    builder.label(body);
    let running = builder.compute(op::LOAD, boolean, &[lane]);
    builder.when_active(running, |builder| {
        emit_clauses(builder, cfs, slots, start, back, control)
    })?;
    builder.skip_known = SkipKnown::AtMost(SKIP_ALL);
    // The jump back, per lane: where the lane still runs, clause `back` is not skipped and
    // its condition holds
    let skip = builder.load_skip();
    let here = builder.m.int_constant(back as i32);
    let reached = builder.compute(op::S_LESS_THAN_EQUAL, boolean, &[skip, here]);
    let reached = builder.compute(op::LOGICAL_AND, boolean, &[reached, running]);
    let again = if jump.force_call() {
        reached
    } else if jump.predicated_jump() {
        let predicate = builder.load_predicate();
        let wanted = if jump.condition() {
            predicate
        } else {
            builder.compute(op::LOGICAL_NOT, boolean, &[predicate])
        };
        builder.compute(op::LOGICAL_AND, boolean, &[reached, wanted])
    } else if control.bool(jump.bool_address()) == jump.condition() {
        reached
    } else {
        builder.m.bool_constant(false)
    };
    let int = builder.int;
    let resume = builder.m.int_constant(start as i32);
    let next_skip = builder.compute(op::SELECT, int, &[again, resume, skip]);
    builder.store_skip(next_skip);
    builder.code(op::STORE, &[lane, again]);
    // Round again while any lane of the quad does (pixel shaders), or this lane does
    let repeat = if builder.stage == Stage::Pixel {
        builder.m.enable_derivative_control();
        let float = builder.float;
        let (one, zero) = (builder.fconst(1.0), builder.fconst(0.0));
        let flag = builder.compute(op::SELECT, float, &[again, one, zero]);
        let across = builder.compute(op::DPDX_FINE, float, &[flag]);
        let across = builder.glsl(float, glsl::F_ABS, &[across]);
        let row = builder.compute(op::F_ADD, float, &[flag, across]);
        let down = builder.compute(op::DPDY_FINE, float, &[row]);
        let down = builder.glsl(float, glsl::F_ABS, &[down]);
        let quad = builder.compute(op::F_ADD, float, &[row, down]);
        builder.compute(op::F_ORD_GREATER_THAN, boolean, &[quad, zero])
    } else {
        again
    };
    builder.code(op::BRANCH, &[cont]);
    builder.label(cont);
    builder.code(op::BRANCH_CONDITIONAL, &[repeat, header, merge]);
    builder.label(merge);
    builder.loop_depth -= 1;
    if builder.loop_depth == 0 {
        builder.reload_written_registers();
    }
    Ok(())
}

struct Builder {
    m: Module,
    stage: Stage,
    void: Id,
    boolean: Id,
    float: Id,
    vec4: Id,
    bvec4: Id,
    int: Id,
    uint: Id,
    /// Function variables: register file (vec4[64]), previous scalar, raw position
    registers: Id,
    previous: Id,
    /// The LOD TEX_SET_TEX_LOD set, read by fetches with USE_REG_LOD (float, function scope)
    texture_lod: Id,
    /// The predicate register (PRED_SET*, predicated instructions and clauses)
    predicate: Id,
    /// Active loop-index (`aL`) stack for unrolled and structured SPIR-V loops
    loop_al: Vec<LoopAl>,
    /// Instructions emitted so far, unrolled copies included (`MAX_EMITTED_INSTRUCTIONS`)
    emitted_instructions: u32,
    /// `Translated::notes`
    notes: Vec<&'static str>,
    /// The address register a0 (MOVA*, relative constant addressing)
    address: Id,
    /// The control flow clause execution resumes at (`emit_clauses`); used when the shader
    /// has jumps
    skip: Id,
    jumps: bool,
    /// Sorted unique clause indices that `skip` can hold (`0` plus all `CondJmp` targets)
    jump_targets: Vec<i32>,
    /// What translation knows of `skip` where code is being emitted (`SkipKnown`): clauses
    /// no jump can have skipped are emitted without the runtime check and its lane mask
    skip_known: SkipKnown,
    /// Structured selections being emitted (`branch_merging`): a jump inside one is taken
    /// in some lanes only, as under a lane mask
    branch_depth: u32,
    /// Cached SSA values whose definitions dominate only within the current block
    block_values: BlockValues,
    /// Top-level `(size, 1.0 / size)` of the sampled images as float vectors, by image and
    /// component count, queried once in `entry` (`texture_size`)
    texture_sizes: FastMap<(Id, u32), (Id, Id)>,
    /// Where the instructions being emitted take effect (predicates and jumps
    /// as a lane mask, `when_active`), None: everywhere. Branches would leave lanes of a quad
    /// behind, and implicit-LOD samples need all four (Vulkan leaves derivatives undefined
    /// in non-uniform control flow: GoW's armour textures flickered on small triangles)
    active: Option<Id>,
    /// `ControlConstants::float10_targets`
    float10_targets: u32,
    /// `ControlConstants::unorm_targets`
    unorm_targets: u32,
    /// `ControlConstants::patch`
    patch: u32,
    /// `ControlConstants::param_gen`
    param_gen: u32,
    /// `ControlConstants::capture_position` (vertex shaders)
    capture_position: bool,
    /// Texture fetch constants that are 3D / cube textures (bit per constant)
    volumes: u32,
    cubes: u32,
    raw_position: Id,
    raw_point_size: Id,
    /// The vertex shader writes its point size export (63, oPts)
    writes_point_size: bool,
    /// Debugging (`FREY_PS_SHOW_AT`): the shown register as it was after that instruction
    show_snapshot: Id,
    show_snapshot_taken: bool,
    /// Its export 61 is the pixel's depth (`ControlConstants::depth_export`)
    depth_export: bool,
    skip_fixed_alpha_test: bool,
    /// It writes export 61 while that is not the depth: the write goes to the point size's
    /// register, declared for it, and nowhere else
    depth_export_dropped: bool,
    constants: Id,
    vertices: Id,
    /// The vertex cache buffer (`BINDING_VERTEX_CACHE`)
    vertex_cache: Id,
    /// Debugging (`FREY_PS_TRACE`, `FREY_VS_TRACE`): what is traced (`declare_trace`)
    trace: Option<Trace>,
    /// eA (a Private vec4; 0 until a memory export is seen)
    memexport_address: Id,
    /// A memory export was written
    memexport: bool,
    /// eM writes so far (the next one's record number within its vertex)
    memexport_records: u32,
    /// The records each vertex writes, a constant defined at `finish` (0 until needed)
    memexport_per_vertex: Id,
    push: Id,
    stage_interface: StageInterface,
    /// (guest texture and sampler settings, global, type, entry-loaded sampled image).
    samplers: Vec<(TextureBinding, Id, Id, Id)>,
    sampler_overrides: bool,
    sampler_bindings_full: bool,
    sampler_lod_bias_limit: Option<f32>,
    // The restored gain and clamped bias dominate the shader body like uniform loads.
    texture_uniforms: [Option<(Id, Id)>; TEXTURE_CONSTANTS as usize],
    vertex_slots: Vec<u32>,
    vertex_words: Vec<u32>,
    /// R0.x (the vertex index a vertex shader starts with) written: later fetches indexed by
    /// it may reach past the draw's indices
    index_written: bool,
    vertex_strides: Vec<u32>,
    vertex_range_strides: Vec<u32>,
    /// Per slot: words of an element its fetches read (offset + format words, at least the
    /// stride), for slots read at computed indices too
    vertex_element_words: Vec<u32>,
    fetch_indices: Vec<FetchIndex>,
    /// Values that are a field fetched with the vertex's own index
    /// (`vertex_index_reach::Definitions::fetched`)
    fetched_fields: frey_gpu::fast_hash::FastMap<Id, crate::vertex_index_reach::FetchedField>,
    position_fetch: Option<(usize, u32)>,
    position_format: u32,
    position_signed: bool,
    position_index_computed: bool,
    last_fetch: Option<(u32, u32)>,
    interpolants_written: u32,
    colors_written: u32,
    /// Constants read: the highest index of the stage + 1
    constants_read: u32,
    /// Constant vectors read (bit n: vector n of the stage)
    constants_used: [u64; 4],
    main: Id,
    /// Code of `main` after its variables (SPIR-V wants these first): (opcode, operands)
    body: Vec<Instruction>,
    /// Per-channel scalar SSA values of the 64 guest registers (`None`: still `initial_channels`).
    /// Keeping channels scalar avoids `vec4` shuffle/insert/extract churn and dead-lane math.
    regs: [[Option<Id>; 4]; REGISTERS as usize],
    /// The prologue's `vec4` value of each register, loaded once in `entry` when first read
    initial: [Option<Id>; REGISTERS as usize],
    /// Per-channel scalar values extracted from `initial` once in `entry` when first read
    initial_channels: [[Option<Id>; 4]; REGISTERS as usize],
    /// Active lane-mask condition factors currently nested in `when_active`
    active_factors: Vec<Id>,
    /// Cached SSA ids of static uniform buffer vectors loaded once in `entry`
    loaded_constants: Vec<Option<Id>>,
    /// Cached scalar channel SSA ids extracted once in `entry` from `loaded_constants`
    loaded_constant_channels: Vec<[Option<Id>; 4]>,
    /// Instructions after the prologue, before the body: initial register and constant loads
    entry: Vec<Instruction>,
    /// The function's first block, and the block being emitted (phis name their predecessors)
    entry_label: Id,
    block: Id,
    /// Nesting depth of real SPIR-V `OpLoopMerge` loops (while > 0, registers use the array)
    loop_depth: u32,
    /// Bitmask of registers written inside the current outermost SPIR-V loop
    written_in_loop: u64,
    /// Function-scope `int` loop counter variables declared at the top of `main`
    loop_counters: Vec<Id>,
    /// Per-lane "goes round again" flags of the loops made of jumps back (`emit_jump_loop`),
    /// function variables declared at the top of `main`; with any, the state registers live in
    /// variables, as with `loop_counters`
    jump_loop_lanes: Vec<Id>,
    /// SSA values of the 5 scalar state registers when `loop_depth == 0`
    predicate_val: Id,
    previous_val: Id,
    address_val: Id,
    skip_val: Id,
    texture_lod_val: Id,
    /// Entry-hoisted `(in_cache, base)` per vertex slot
    slot_bases: [Option<(Id, Id)>; VERTEX_SLOTS],
    /// Result IDs requiring a deduplicated `NoContraction` decoration if kept by DCE
    no_contraction: frey_gpu::fast_hash::FastSet<Id>,
}

impl Builder {
    fn new(stage: Stage, interpolants: u32, control: &ControlConstants) -> Self {
        let mut m = Module::new();
        let void = m.void();
        let boolean = m.boolean();
        let float = m.float();
        let vec4 = m.vector(float, 4);
        let bvec4 = m.vector(boolean, 4);
        let int = m.int();
        let uint = m.uint();
        let main = m.id();
        let registers = m.id();
        let entry_label = m.id();
        let previous = m.id();
        let texture_lod = m.id();
        let predicate = m.id();
        let address = m.id();
        let skip = m.id();
        let raw_position = m.id();
        let raw_point_size = m.id();
        let show_snapshot = m.id();
        let predicate_val = m.bool_constant(false);
        let previous_val = m.float_constant(0.0);
        let address_val = m.int_constant(0);
        let skip_val = address_val;
        let texture_lod_val = previous_val;
        // Constants: vertex shaders bind set 0 binding 0 (`UNIFORM_VECTORS`), pixel shaders bind
        // set 0 binding 5 (`PIXEL_UNIFORM_VECTORS`) at an independent dynamic offset.
        let (uniform_vectors, constants_binding) = if stage == Stage::Pixel {
            (PIXEL_UNIFORM_VECTORS, BINDING_PIXEL_CONSTANTS)
        } else {
            (UNIFORM_VECTORS, BINDING_CONSTANTS)
        };
        let array = m.array(vec4, uniform_vectors);
        m.decorate(array, value::DECORATION_ARRAY_STRIDE, &[16]);
        let block = m.structure(&[array]);
        m.decorate(block, value::DECORATION_BLOCK, &[]);
        m.member_decorate(block, 0, value::DECORATION_OFFSET, &[0]);
        let pointer = m.pointer(value::STORAGE_UNIFORM, block);
        let constants = m.global(pointer, value::STORAGE_UNIFORM);
        m.decorate(constants, value::DECORATION_DESCRIPTOR_SET, &[0]);
        m.decorate(constants, value::DECORATION_BINDING, &[constants_binding]);
        let mut builder = Self {
            m,
            stage,
            void,
            boolean,
            float,
            vec4,
            bvec4,
            int,
            uint,
            registers,
            previous,
            texture_lod,
            address,
            skip,
            jumps: false,
            jump_targets: Vec::new(),
            skip_known: SkipKnown::Exactly(0),
            branch_depth: 0,
            block_values: BlockValues::default(),
            texture_sizes: FastMap::default(),
            active: None,
            float10_targets: 0,
            unorm_targets: 0,
            patch: 0,
            param_gen: 0,
            capture_position: false,
            predicate,
            volumes: 0,
            cubes: 0,
            raw_position,
            raw_point_size,
            writes_point_size: false,
            show_snapshot,
            show_snapshot_taken: false,
            depth_export: false,
            skip_fixed_alpha_test: false,
            depth_export_dropped: false,
            constants,
            vertices: 0,
            vertex_cache: 0,
            push: 0,
            stage_interface: StageInterface::default(),
            trace: None,
            samplers: Vec::new(),
            sampler_overrides: true,
            sampler_bindings_full: false,
            sampler_lod_bias_limit: None,
            texture_uniforms: [None; TEXTURE_CONSTANTS as usize],
            loop_al: Vec::new(),
            emitted_instructions: 0,
            notes: Vec::new(),
            memexport_address: 0,
            memexport: false,
            memexport_records: 0,
            memexport_per_vertex: 0,
            vertex_slots: Vec::new(),
            vertex_words: Vec::new(),
            index_written: false,
            vertex_strides: Vec::new(),
            vertex_range_strides: Vec::new(),
            vertex_element_words: Vec::new(),
            fetch_indices: Vec::new(),
            fetched_fields: Default::default(),
            position_fetch: None,
            position_format: 0,
            position_signed: false,
            position_index_computed: false,
            last_fetch: None,
            interpolants_written: 0,
            colors_written: 0,
            constants_read: 0,
            constants_used: [0; 4],
            main,
            body: Vec::new(),
            regs: [[None; 4]; REGISTERS as usize],
            initial: [None; REGISTERS as usize],
            initial_channels: [[None; 4]; REGISTERS as usize],
            active_factors: Vec::new(),
            loaded_constants: vec![None; uniform_vectors as usize],
            loaded_constant_channels: vec![[None; 4]; uniform_vectors as usize],
            entry: Vec::new(),
            entry_label,
            block: entry_label,
            loop_depth: 0,
            written_in_loop: 0,
            loop_counters: Vec::new(),
            jump_loop_lanes: Vec::new(),
            predicate_val,
            previous_val,
            address_val,
            skip_val,
            texture_lod_val,
            slot_bases: [None; VERTEX_SLOTS],
            no_contraction: frey_gpu::fast_hash::FastSet::default(),
        };
        builder.patch = control.patch;
        builder.capture_position = control.capture_position && stage == Stage::Vertex;
        builder.declare_interface(interpolants, control.clip_unbiased_depth);
        builder
    }

    // Code buffering

    fn code(&mut self, opcode: u16, operands: &[u32]) {
        self.body.push((opcode, operands.to_vec()));
    }

    fn compute(&mut self, opcode: u16, result_type: Id, operands: &[u32]) -> Id {
        // A value cached in the body would not dominate code emitted into the prologue.
        // The prologue buffer is temporarily taken out of `entry` while writing to it.
        self.block_values.emit_result(
            &mut self.m,
            &mut self.body,
            !self.entry.is_empty(),
            opcode,
            result_type,
            operands,
        )
    }

    fn glsl(&mut self, result_type: Id, instruction: u32, operands: &[Id]) -> Id {
        let import = self.m.glsl();
        let mut words = vec![import, instruction];
        words.extend_from_slice(operands);
        self.compute(op::EXT_INST, result_type, &words)
    }

    fn label(&mut self, id: Id) {
        self.code(op::LABEL, &[id]);
        self.block = id;
        self.block_values.clear();
    }

    /// Runs `body` where `condition` holds, in a structured selection; registers it changed
    /// get phis at the merge
    fn branch_merging(
        &mut self,
        condition: Id,
        body: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        let header = self.block;
        let before = self.regs;
        let before_pred = self.predicate_val;
        let before_prev = self.previous_val;
        let before_addr = self.address_val;
        let before_skip = self.skip_val;
        let before_lod = self.texture_lod_val;
        let (then, merge) = (self.m.id(), self.m.id());
        self.code(op::SELECTION_MERGE, &[merge, value::SELECTION_CONTROL_NONE]);
        self.code(op::BRANCH_CONDITIONAL, &[condition, then, merge]);
        self.label(then);
        self.branch_depth += 1;
        let result = body(self);
        self.branch_depth -= 1;
        result?;
        let then_end = self.block;
        self.code(op::BRANCH, &[merge]);
        self.label(merge);
        let float = self.float;
        for index in 0..REGISTERS as usize {
            for channel in 0..4 {
                let (old, new) = (before[index][channel], self.regs[index][channel]);
                if old == new
                    || (old.is_none()
                        && new.is_some()
                        && new == self.initial_channels[index][channel])
                {
                    continue;
                }
                let Some(new) = new else { continue };
                let old = match old {
                    Some(old) => old,
                    None => self.initial_channel(index as u32, channel as u32),
                };
                if old == new {
                    self.regs[index][channel] = Some(old);
                    continue;
                }
                let phi = self.compute(op::PHI, float, &[new, then_end, old, header]);
                self.regs[index][channel] = Some(phi);
            }
        }
        if self.loop_depth == 0 {
            let (boolean, float, int) = (self.boolean, self.float, self.int);
            if self.predicate_val != before_pred {
                let new = self.predicate_val;
                self.predicate_val =
                    self.compute(op::PHI, boolean, &[new, then_end, before_pred, header]);
            }
            if self.previous_val != before_prev {
                let new = self.previous_val;
                self.previous_val =
                    self.compute(op::PHI, float, &[new, then_end, before_prev, header]);
            }
            if self.address_val != before_addr {
                let new = self.address_val;
                self.address_val =
                    self.compute(op::PHI, int, &[new, then_end, before_addr, header]);
            }
            if self.skip_val != before_skip {
                let new = self.skip_val;
                self.skip_val = self.compute(op::PHI, int, &[new, then_end, before_skip, header]);
            }
            if self.texture_lod_val != before_lod {
                let new = self.texture_lod_val;
                self.texture_lod_val =
                    self.compute(op::PHI, float, &[new, then_end, before_lod, header]);
            }
        }
        Ok(())
    }

    // Values

    fn fconst(&mut self, value: f32) -> Id {
        self.m.float_constant(value)
    }

    fn vconst(&mut self, values: [f32; 4]) -> Id {
        let ids = values.map(|v| self.fconst(v));
        let vec4 = self.vec4;
        self.m.constant_composite(vec4, &ids)
    }

    fn splat(&mut self, scalar: Id) -> Id {
        let vec4 = self.vec4;
        self.compute(
            op::COMPOSITE_CONSTRUCT,
            vec4,
            &[scalar, scalar, scalar, scalar],
        )
    }

    fn component(&mut self, vector: Id, index: u32) -> Id {
        if let Some(&value) = self.block_values.components.get(&(vector, index)) {
            return value;
        }
        let float = self.float;
        let value = self.compute(op::COMPOSITE_EXTRACT, float, &[vector, index]);
        self.block_values.components.insert((vector, index), value);
        value
    }

    fn binary(&mut self, opcode: u16, a: Id, b: Id) -> Id {
        let vec4 = self.vec4;
        self.compute(opcode, vec4, &[a, b])
    }

    /// The shader multiply: 0 times anything (infinity, NaN) is 0. AMD's R600 ISA (the next
    /// family) documents MUL, MULADD and DOT4 so ("0*anything = 0") and adds *_IEEE variants
    /// for the IEEE rule; Xenos has no IEEE variants of its multiplies, so its MUL, MULADD and
    /// dot products are taken as the 0-rule ones. The IEEE product turned a black loading
    /// frame's log(0) = -inf into NaN in Forza Horizon 2's exposure, which the next frames
    /// carried on: the level stayed black. `vector`: vec4 operands, else floats.
    /// Finite multiply: `OpFMul` directly because Inf/NaN-producing scalar ops (`LOG2`, `EXP2`,
    /// `RECIP`, `RECIPSQ`, `SQRT`) are `NClamp`-bounded to IEEE `±f32::MAX` (AMD R600 `*_CLAMP`
    /// convention) at their source, so `0 * x` stays `0` without expanding every multiply into
    /// a 6-op `min(|a|, |b|) == 0` sequence.
    fn legacy_mul(&mut self, a: Id, b: Id, vector: bool) -> Id {
        let kind = if vector { self.vec4 } else { self.float };
        self.compute(op::F_MUL, kind, &[a, b])
    }

    fn legacy_dot(&mut self, a: Id, b: Id, count: u32) -> Id {
        let float = self.float;
        if count == 4 {
            if self.stage == Stage::Vertex {
                // Xenos DOT4 accumulates all four products with extended internal precision
                // before rounding once to f32. Lowering OpDot to left-to-right f32 FMAs loses
                // low bits when large world coordinates cancel (e.g. reversed-Z clip.z and
                // clip.w differing only by near = 0.01), inverting depth order on thin offsets.
                return self.compensated_dot4(a, b);
            }
            return self.compute(op::DOT, float, &[a, b]);
        }
        let products = self.legacy_mul(a, b, true);
        let mut sum = self.component(products, 0);
        for index in 1..count {
            let part = self.component(products, index);
            sum = self.compute(op::F_ADD, float, &[sum, part]);
        }
        sum
    }

    fn legacy_dot_vec3(&mut self, a: Id, b: Id) -> Id {
        let float = self.float;
        self.compute(op::DOT, float, &[a, b])
    }

    /// Per component: 1.0 where `condition` holds, else 0.0.
    fn select_one(&mut self, condition: Id, vector: bool) -> Id {
        if vector {
            let (one, zero) = (self.vconst([1.0; 4]), self.vconst([0.0; 4]));
            let vec4 = self.vec4;
            self.compute(op::SELECT, vec4, &[condition, one, zero])
        } else {
            let (one, zero) = (self.fconst(1.0), self.fconst(0.0));
            let float = self.float;
            self.compute(op::SELECT, float, &[condition, one, zero])
        }
    }

    fn compare(&mut self, opcode: u16, a: Id, b: Id, vector: bool) -> Id {
        let result = if vector { self.bvec4 } else { self.boolean };
        self.compute(opcode, result, &[a, b])
    }

    /// The alpha test on color 0's alpha: the function's bits pass when alpha is less (1),
    /// equal (2) or greater (4) than the reference (adreno_compare_func: LEQUAL 3, NOTEQUAL
    /// 5, GEQUAL 6, ALWAYS 7, NEVER 0); a failing pixel is discarded.
    /// Clamps colour outputs dynamically based on `PIXEL_ALPHA_TEST_VECTOR.zw`
    /// (`z` = 2:10:10:10 float target bitmask, `w` = 2:10:10:10 unorm target bitmask), so
    /// pixel shaders never need to recompile when bound to different render-target formats.
    fn clamp_float10_outputs(&mut self) {
        const FLOAT10_MAX: f32 = 31.875;
        if self.colors_written == 0 {
            return;
        }
        let (vec4, uint, boolean) = (self.vec4, self.uint, self.boolean);
        let pointer = self.m.pointer(value::STORAGE_UNIFORM, vec4);
        let (zero_i, index, bias_index) = (
            self.m.int_constant(0),
            self.m.int_constant(PIXEL_ALPHA_TEST_VECTOR as i32),
            self.m.int_constant(PIXEL_COLOR_BIAS_VECTOR as i32),
        );
        let constants = self.constants;
        let element = self.compute(op::ACCESS_CHAIN, pointer, &[constants, zero_i, index]);
        let test = self.compute(op::LOAD, vec4, &[element]);
        let bias_element =
            self.compute(op::ACCESS_CHAIN, pointer, &[constants, zero_i, bias_index]);
        let biases = self.compute(op::LOAD, vec4, &[bias_element]);
        let float10_f = self.component(test, 2);
        let unorm_f = self.component(test, 3);
        let float10_mask = self.compute(op::CONVERT_F_TO_U, uint, &[float10_f]);
        let unorm_mask = self.compute(op::CONVERT_F_TO_U, uint, &[unorm_f]);
        let uint_zero = self.m.uint_constant(0);
        let one = self.fconst(1.0);
        let low = self.vconst([0.0; 4]);
        let high_float10 = self.vconst([FLOAT10_MAX, FLOAT10_MAX, FLOAT10_MAX, 1.0]);
        let high_unorm = self.vconst([1.0; 4]);
        for target in 0..COLOR_TARGETS {
            if self.colors_written & (1 << target) == 0 {
                continue;
            }
            let Some(output) = self.stage_interface.outputs[target as usize] else {
                continue;
            };
            let raw = self.compute(op::LOAD, vec4, &[output]);
            // RB_COLOR_INFO.COLOR_EXP_BIAS scales RGB by 2^bias on EDRAM write, leaving alpha unchanged.
            let bias = self.component(biases, target);
            let scale_vec = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[bias, bias, bias, one]);
            let color = self.compute(op::F_MUL, vec4, &[raw, scale_vec]);
            let bit = self.m.uint_constant(1u32 << target);
            let f10_bits = self.compute(op::BITWISE_AND, uint, &[float10_mask, bit]);
            let is_float10 = self.compute(op::I_NOT_EQUAL, boolean, &[f10_bits, uint_zero]);
            let unorm_bits = self.compute(op::BITWISE_AND, uint, &[unorm_mask, bit]);
            let is_unorm = self.compute(op::I_NOT_EQUAL, boolean, &[unorm_bits, uint_zero]);
            let needs_clamp = self.compute(op::LOGICAL_OR, boolean, &[is_float10, is_unorm]);
            let high = self.select(vec4, is_float10, high_float10, high_unorm);
            let clamped = self.glsl(vec4, glsl::F_CLAMP, &[color, low, high]);
            let final_color = self.select(vec4, needs_clamp, clamped, color);
            self.store(output, vec4, final_color);
        }
    }

    fn alpha_test(&mut self) {
        if self.colors_written & 1 == 0 {
            return;
        }
        let (float, uint, vec4, boolean) = (self.float, self.uint, self.vec4, self.boolean);
        let Some(output0) = self.stage_interface.outputs[0] else {
            return;
        };
        let color = self.compute(op::LOAD, vec4, &[output0]);
        let alpha = self.component(color, 3);
        let pointer = self.m.pointer(value::STORAGE_UNIFORM, vec4);
        let (zero, index) = (
            self.m.int_constant(0),
            self.m.int_constant(PIXEL_ALPHA_TEST_VECTOR as i32),
        );
        let constants = self.constants;
        let element = self.compute(op::ACCESS_CHAIN, pointer, &[constants, zero, index]);
        let test = self.compute(op::LOAD, vec4, &[element]);
        let function = self.component(test, 0);
        let function = self.compute(op::CONVERT_F_TO_U, uint, &[function]);
        let reference = self.component(test, 1);
        let less = self.compute(op::F_ORD_GREATER_THAN, boolean, &[reference, alpha]);
        let equal = self.compute(op::F_ORD_EQUAL, boolean, &[alpha, reference]);
        let greater = self.compute(op::F_ORD_GREATER_THAN, boolean, &[alpha, reference]);
        let uint_zero = self.m.uint_constant(0);
        let mut pass = self.m.bool_constant(false);
        for (bit, holds) in [(1u32, less), (2, equal), (4, greater)] {
            let mask = self.m.uint_constant(bit);
            let masked = self.compute(op::BITWISE_AND, uint, &[function, mask]);
            let selected = self.compute(op::I_NOT_EQUAL, boolean, &[masked, uint_zero]);
            let both = self.compute(op::LOGICAL_AND, boolean, &[selected, holds]);
            pass = self.compute(op::LOGICAL_OR, boolean, &[pass, both]);
        }
        let _ = float;
        let fail = self.compute(op::LOGICAL_NOT, boolean, &[pass]);
        self.kill_if(fail);
    }

    /// Stores `value` (of type `ty`) to `pointer` where the lanes are active (`active`): the
    /// old value elsewhere, without a branch
    fn store(&mut self, pointer: Id, ty: Id, value: Id) {
        let value = match self.active {
            Some(active) => {
                let old = self.compute(op::LOAD, ty, &[pointer]);
                self.select(ty, active, value, old)
            }
            None => value,
        };
        self.code(op::STORE, &[pointer, value]);
    }

    /// `condition ? a : b` for a scalar or a vec4 of type `ty` (SPIR-V 1.3: a vector select
    /// takes a vector of booleans)
    fn select(&mut self, ty: Id, condition: Id, a: Id, b: Id) -> Id {
        if a == b {
            return a;
        }
        let condition = if ty == self.vec4 {
            if self.active == Some(condition) {
                match self.block_values.active_bvec4 {
                    Some(v) => v,
                    None => {
                        let bvec4 = self.bvec4;
                        let v = self.compute(op::COMPOSITE_CONSTRUCT, bvec4, &[condition; 4]);
                        self.block_values.active_bvec4 = Some(v);
                        v
                    }
                }
            } else {
                let bvec4 = self.bvec4;
                self.compute(op::COMPOSITE_CONSTRUCT, bvec4, &[condition; 4])
            }
        } else {
            condition
        };
        self.compute(op::SELECT, ty, &[condition, a, b])
    }

    /// Runs `body` with the lanes where `condition` holds (and that were active) active: no
    /// branch, its stores keep the old values elsewhere (`store`)
    fn when_active(
        &mut self,
        condition: Id,
        body: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.active_factors.contains(&condition) {
            return body(self);
        }
        let boolean = self.boolean;
        let outer = self.active;
        let outer_bvec4 = self.block_values.active_bvec4;
        let active = match outer {
            Some(outer) => self.compute(op::LOGICAL_AND, boolean, &[outer, condition]),
            None => condition,
        };
        self.active = Some(active);
        self.block_values.active_bvec4 = None;
        self.active_factors.push(condition);
        let result = body(self);
        self.active_factors.pop();
        self.active = outer;
        self.block_values.active_bvec4 = outer_bvec4;
        result
    }

    fn load_predicate(&mut self) -> Id {
        if self.loop_depth > 0 {
            let boolean = self.boolean;
            self.compute(op::LOAD, boolean, &[self.predicate])
        } else {
            self.predicate_val
        }
    }

    fn store_predicate(&mut self, value: Id) {
        if self.loop_depth > 0 {
            let (predicate, boolean) = (self.predicate, self.boolean);
            self.store(predicate, boolean, value);
        } else {
            self.predicate_val = match self.active {
                Some(active) => self.select(self.boolean, active, value, self.predicate_val),
                None => value,
            };
        }
    }

    fn load_previous(&mut self) -> Id {
        if self.loop_depth > 0 {
            let float = self.float;
            self.compute(op::LOAD, float, &[self.previous])
        } else {
            self.previous_val
        }
    }

    fn store_previous(&mut self, value: Id) {
        if self.loop_depth > 0 {
            let (previous, float) = (self.previous, self.float);
            self.store(previous, float, value);
        } else {
            self.previous_val = match self.active {
                Some(active) => self.select(self.float, active, value, self.previous_val),
                None => value,
            };
        }
    }

    fn load_address(&mut self) -> Id {
        if self.loop_depth > 0 {
            let int = self.int;
            self.compute(op::LOAD, int, &[self.address])
        } else {
            self.address_val
        }
    }

    fn store_address(&mut self, value: Id) {
        if self.loop_depth > 0 {
            let (address, int) = (self.address, self.int);
            self.store(address, int, value);
        } else {
            self.address_val = match self.active {
                Some(active) => self.select(self.int, active, value, self.address_val),
                None => value,
            };
        }
    }

    fn load_skip(&mut self) -> Id {
        if self.loop_depth > 0 {
            let int = self.int;
            self.compute(op::LOAD, int, &[self.skip])
        } else {
            self.skip_val
        }
    }

    fn store_skip(&mut self, value: Id) {
        if self.loop_depth > 0 {
            let (skip, int) = (self.skip, self.int);
            self.store(skip, int, value);
        } else {
            self.skip_val = match self.active {
                Some(active) => self.select(self.int, active, value, self.skip_val),
                None => value,
            };
        }
    }

    fn load_texture_lod(&mut self) -> Id {
        if self.loop_depth > 0 {
            let float = self.float;
            self.compute(op::LOAD, float, &[self.texture_lod])
        } else {
            self.texture_lod_val
        }
    }

    fn store_texture_lod(&mut self, value: Id) {
        if self.loop_depth > 0 {
            let (texture_lod, float) = (self.texture_lod, self.float);
            self.store(texture_lod, float, value);
        } else {
            self.texture_lod_val = match self.active {
                Some(active) => self.select(self.float, active, value, self.texture_lod_val),
                None => value,
            };
        }
    }

    /// Discards the pixel when `condition` (bool) holds.
    fn kill_if(&mut self, condition: Id) {
        let condition = match self.active {
            Some(active) => {
                let boolean = self.boolean;
                self.compute(op::LOGICAL_AND, boolean, &[active, condition])
            }
            None => condition,
        };
        let (kill, merge) = (self.m.id(), self.m.id());
        self.code(op::SELECTION_MERGE, &[merge, value::SELECTION_CONTROL_NONE]);
        self.code(op::BRANCH_CONDITIONAL, &[condition, kill, merge]);
        self.label(kill);
        self.code(op::KILL, &[]);
        self.label(merge);
    }

    // Registers and constants

    fn register_pointer(&mut self, index: u32) -> Id {
        let pointer = self.m.pointer(value::STORAGE_FUNCTION, self.vec4);
        let index = self.m.int_constant(index as i32);
        let registers = self.registers;
        self.compute(op::ACCESS_CHAIN, pointer, &[registers, index])
    }

    fn register_channel_pointer(&mut self, index: u32, channel: u32) -> Id {
        let pointer = self.m.pointer(value::STORAGE_FUNCTION, self.float);
        let index = self.m.int_constant(index as i32);
        let channel = self.m.int_constant(channel as i32);
        let registers = self.registers;
        self.compute(op::ACCESS_CHAIN, pointer, &[registers, index, channel])
    }

    fn ssa_registers(&self) -> bool {
        !register_array() && self.loop_depth == 0
    }

    fn clamped_relative_register_index(
        &mut self,
        base: u32,
        counter: Id,
        start: i32,
        step: i32,
    ) -> Id {
        let int = self.int;
        let offset = base as i32 + start;
        let sum = if step == 0 {
            self.m.int_constant(offset)
        } else {
            let iter = self.compute(op::LOAD, int, &[counter]);
            let scaled = if step == 1 {
                iter
            } else {
                let step_const = self.m.int_constant(step);
                self.compute(op::I_MUL, int, &[iter, step_const])
            };
            if offset == 0 {
                scaled
            } else {
                let offset_const = self.m.int_constant(offset);
                self.compute(op::I_ADD, int, &[scaled, offset_const])
            }
        };
        let (low, high) = (
            self.m.int_constant(0),
            self.m.int_constant(REGISTERS as i32 - 1),
        );
        self.glsl(int, glsl::S_CLAMP, &[sum, low, high])
    }

    fn relative_register_pointer(&mut self, base: u32, counter: Id, start: i32, step: i32) -> Id {
        let clamped = self.clamped_relative_register_index(base, counter, start, step);
        let pointer = self.m.pointer(value::STORAGE_FUNCTION, self.vec4);
        let registers = self.registers;
        self.compute(op::ACCESS_CHAIN, pointer, &[registers, clamped])
    }

    fn load_register_channel(&mut self, index: u32, channel: u32) -> Id {
        if !self.ssa_registers() {
            let pointer = self.register_channel_pointer(index, channel);
            let float = self.float;
            return self.compute(op::LOAD, float, &[pointer]);
        }
        match self.regs[index as usize][channel as usize] {
            Some(value) => value,
            None => self.initial_channel(index, channel),
        }
    }

    fn load_register(&mut self, index: u32) -> Id {
        if !self.ssa_registers() {
            let pointer = self.register_pointer(index);
            let vec4 = self.vec4;
            return self.compute(op::LOAD, vec4, &[pointer]);
        }
        if self.regs[index as usize].iter().all(Option::is_none) {
            return self.initial_register(index);
        }
        let channels = [0, 1, 2, 3].map(|c| self.load_register_channel(index, c));
        let vec4 = self.vec4;
        let vector = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &channels);
        for (c, &val) in channels.iter().enumerate() {
            self.block_values.components.insert((vector, c as u32), val);
        }
        vector
    }

    /// Materializes SSA register values into `self.registers` before entering a SPIR-V loop.
    fn flush_registers_to_array(&mut self) {
        for index in 0..REGISTERS as usize {
            if self.regs[index].iter().any(Option::is_some) {
                let value = self.load_register(index as u32);
                let pointer = self.register_pointer(index as u32);
                self.code(op::STORE, &[pointer, value]);
            }
        }
        self.code(op::STORE, &[self.predicate, self.predicate_val]);
        self.code(op::STORE, &[self.previous, self.previous_val]);
        self.code(op::STORE, &[self.address, self.address_val]);
        self.code(op::STORE, &[self.skip, self.skip_val]);
        self.code(op::STORE, &[self.texture_lod, self.texture_lod_val]);
    }

    /// Reloads registers written inside a SPIR-V loop back into SSA `self.regs` at the merge.
    fn reload_written_registers(&mut self) {
        let written = self.written_in_loop;
        self.written_in_loop = 0;
        for index in 0..REGISTERS {
            if written & (1u64 << index) != 0 {
                let pointer = self.register_pointer(index);
                let vec4 = self.vec4;
                let value = self.compute(op::LOAD, vec4, &[pointer]);
                for channel in 0..4 {
                    self.regs[index as usize][channel as usize] =
                        Some(self.component(value, channel));
                }
            }
        }
        let (boolean, float, int) = (self.boolean, self.float, self.int);
        self.predicate_val = self.compute(op::LOAD, boolean, &[self.predicate]);
        self.previous_val = self.compute(op::LOAD, float, &[self.previous]);
        self.address_val = self.compute(op::LOAD, int, &[self.address]);
        self.skip_val = self.compute(op::LOAD, int, &[self.skip]);
        self.texture_lod_val = self.compute(op::LOAD, float, &[self.texture_lod]);
    }

    /// Whether `prologue` writes a non-zero initial value into register `index`.
    fn prologue_initializes(&self, index: u32) -> bool {
        match self.stage {
            Stage::Vertex => {
                index == 0
                    || (index == 1
                        && (self.tessellated() || self.patch & (PATCH_QUAD | PATCH_ON) != 0))
            }
            Stage::Pixel => {
                SHOW_THIS.with(|show| show.get())
                    || self
                        .stage_interface
                        .inputs
                        .iter()
                        .any(|&(loc, _)| loc == index)
                    || (self.param_gen != 0 && index == (self.param_gen & 0xFF) - 1)
            }
        }
    }

    /// Per-channel prologue scalar value of register `index`, extracted once in `entry`.
    fn initial_channel(&mut self, index: u32, channel: u32) -> Id {
        if let Some(value) = self.initial_channels[index as usize][channel as usize] {
            return value;
        }
        let value = if !self.prologue_initializes(index) {
            self.fconst(0.0)
        } else {
            let vector = self.initial_register(index);
            let body = std::mem::replace(&mut self.body, std::mem::take(&mut self.entry));
            let float = self.float;
            let extracted = self.compute(op::COMPOSITE_EXTRACT, float, &[vector, channel]);
            self.entry = std::mem::replace(&mut self.body, body);
            extracted
        };
        self.initial_channels[index as usize][channel as usize] = Some(value);
        value
    }

    /// The prologue's value of register `index`, loaded in `entry` (dominates the body)
    fn initial_register(&mut self, index: u32) -> Id {
        if let Some(value) = self.initial[index as usize] {
            return value;
        }
        if !self.prologue_initializes(index) {
            let zeros = self.vconst([0.0; 4]);
            self.initial[index as usize] = Some(zeros);
            return zeros;
        }
        let body = std::mem::replace(&mut self.body, std::mem::take(&mut self.entry));
        let pointer = self.register_pointer(index);
        let vec4 = self.vec4;
        let value = self.compute(op::LOAD, vec4, &[pointer]);
        self.entry = std::mem::replace(&mut self.body, body);
        self.initial[index as usize] = Some(value);
        value
    }

    fn load_constant(&mut self, index: u32) -> Id {
        self.load_constant_at(index, false)
    }

    /// Loads read-only uniform vector `uniform_index` once in `entry` (which dominates the
    /// whole function body) and reuses its SSA id across all subsequent reads.
    fn load_uniform_cached(&mut self, uniform_index: u32) -> Id {
        if let Some(Some(id)) = self.loaded_constants.get(uniform_index as usize) {
            return *id;
        }
        let body = std::mem::replace(&mut self.body, std::mem::take(&mut self.entry));
        let pointer = self.m.pointer(value::STORAGE_UNIFORM, self.vec4);
        let zero = self.m.int_constant(0);
        let index = self.m.int_constant(uniform_index as i32);
        let constants = self.constants;
        let element = self.compute(op::ACCESS_CHAIN, pointer, &[constants, zero, index]);
        let vec4 = self.vec4;
        let value = self.compute(op::LOAD, vec4, &[element]);
        self.entry = std::mem::replace(&mut self.body, body);
        if let Some(slot) = self.loaded_constants.get_mut(uniform_index as usize) {
            *slot = Some(value);
        }
        value
    }

    /// Extracts component `channel` of read-only uniform vector `uniform_index` once in `entry`.
    fn load_uniform_channel(&mut self, uniform_index: u32, channel: u32) -> Id {
        if let Some(Some(id)) = self
            .loaded_constant_channels
            .get(uniform_index as usize)
            .map(|ch| ch[channel as usize])
        {
            return id;
        }
        let vector = self.load_uniform_cached(uniform_index);
        let body = std::mem::replace(&mut self.body, std::mem::take(&mut self.entry));
        let float = self.float;
        let value = self.compute(op::COMPOSITE_EXTRACT, float, &[vector, channel]);
        self.entry = std::mem::replace(&mut self.body, body);
        if let Some(slots) = self
            .loaded_constant_channels
            .get_mut(uniform_index as usize)
        {
            slots[channel as usize] = Some(value);
        }
        value
    }

    fn texture_uniform_index(&self, constant: u32) -> u32 {
        constant
            + if self.stage == Stage::Pixel {
                PIXEL_TEXTURE_GAIN_FIRST
            } else {
                TEXTURE_GAIN_FIRST
            }
    }

    fn texture_gain_and_lod_bias(&mut self, constant: u32, limit: f32) -> (Id, Id) {
        use sampler_cache::{
            LOD_BIAS_BITS, LOD_BIAS_FRACTION_BITS, LOD_BIAS_GAIN_BITS, LOD_BIAS_GAIN_MASK,
        };

        if let Some(uniform) = self.texture_uniforms[constant as usize] {
            return uniform;
        }
        let packed_gain = self.load_uniform_cached(self.texture_uniform_index(constant));
        let body = std::mem::replace(&mut self.body, std::mem::take(&mut self.entry));
        let (uint, int, float) = (self.uint, self.int, self.float);
        let uvec4 = self.m.vector(uint, 4);
        let packed = self.compute(op::BITCAST, uvec4, &[packed_gain]);

        let selected = self.m.uint_constant(LOD_BIAS_GAIN_MASK);
        let a = self.compute(op::COMPOSITE_EXTRACT, uint, &[packed, 0]);
        let b = self.compute(op::COMPOSITE_EXTRACT, uint, &[packed, 1]);
        let low = self.compute(op::BITWISE_AND, uint, &[a, selected]);
        let high = self.compute(op::BITWISE_AND, uint, &[b, selected]);
        let shift = self.m.uint_constant(LOD_BIAS_GAIN_BITS);
        let high = self.compute(op::SHIFT_LEFT_LOGICAL, uint, &[high, shift]);
        let bits = self.compute(op::BITWISE_OR, uint, &[low, high]);
        let bits = self.compute(op::BITCAST, int, &[bits]);
        let zero = self.m.int_constant(0);
        let width = self.m.int_constant(LOD_BIAS_BITS as i32);
        let signed = self.compute(op::BIT_FIELD_S_EXTRACT, int, &[bits, zero, width]);
        let levels = self.compute(op::CONVERT_S_TO_F, float, &[signed]);
        let step = self.fconst(1.0 / (1 << LOD_BIAS_FRACTION_BITS) as f32);
        let levels = self.compute(op::F_MUL, float, &[levels, step]);
        let bounds = [self.fconst(-limit), self.fconst(limit)];
        let bias = self.glsl(float, glsl::F_CLAMP, &[levels, bounds[0], bounds[1]]);

        let clear = self.m.uint_constant(!LOD_BIAS_GAIN_MASK);
        let keep = self.m.uint_constant(u32::MAX);
        let mask = self
            .m
            .constant_composite(uvec4, &[clear, clear, keep, keep]);
        let words = self.compute(op::BITWISE_AND, uvec4, &[packed, mask]);
        let gain = self.compute(op::BITCAST, self.vec4, &[words]);
        self.entry = std::mem::replace(&mut self.body, body);
        self.texture_uniforms[constant as usize] = Some((gain, bias));
        (gain, bias)
    }

    /// Constant `index` of the stage, plus a0 when `relative` (then any constant of the stage
    /// may be read: all are uploaded, and the index is kept inside the stage's constants).
    fn load_constant_at(&mut self, index: u32, relative: bool) -> Id {
        let base = if self.stage == Stage::Pixel {
            PIXEL_STAGE_FIRST
        } else {
            0
        };
        if !relative {
            self.constants_read = self.constants_read.max(index + 1);
            if index < STAGE_CONSTANTS {
                self.constants_used[index as usize / 64] |= 1 << (index % 64);
            }
            return self.load_uniform_cached(index + base);
        }
        self.constants_read = STAGE_CONSTANTS;
        self.constants_used = [u64::MAX; 4];
        let address = self.load_address();
        if let Some(&cached) = self.block_values.relative_constants.get(&(address, index)) {
            return cached;
        }
        let pointer = self.m.pointer(value::STORAGE_UNIFORM, self.vec4);
        let zero = self.m.int_constant(0);
        let int = self.int;
        let sum = if index == 0 {
            address
        } else {
            let offset = self.m.int_constant(index as i32);
            self.compute(op::I_ADD, int, &[address, offset])
        };
        let (low, high) = (
            self.m.int_constant(0),
            self.m.int_constant(STAGE_CONSTANTS as i32 - 1),
        );
        let clamped = self.glsl(int, glsl::S_CLAMP, &[sum, low, high]);
        let uniform_index = if base == 0 {
            clamped
        } else {
            let base = self.m.int_constant(base as i32);
            self.compute(op::I_ADD, int, &[clamped, base])
        };
        let constants = self.constants;
        let element = self.compute(op::ACCESS_CHAIN, pointer, &[constants, zero, uniform_index]);
        let vec4 = self.vec4;
        let value = self.compute(op::LOAD, vec4, &[element]);
        self.block_values
            .relative_constants
            .insert((address, index), value);
        value
    }

    fn shuffle(&mut self, vector: Id, channels: [u32; 4]) -> Id {
        if channels == [0, 1, 2, 3] {
            return vector;
        }
        if let Some(&value) = self.block_values.shuffles.get(&(vector, channels)) {
            return value;
        }
        let vec4 = self.vec4;
        let mut operands = vec![vector, vector];
        operands.extend_from_slice(&channels);
        let value = self.compute(op::VECTOR_SHUFFLE, vec4, &operands);
        self.block_values.shuffles.insert((vector, channels), value);
        value
    }

    fn load_constant_channel(&mut self, index: u32, relative: bool, channel: u32) -> Id {
        if !relative {
            let base = if self.stage == Stage::Pixel {
                PIXEL_STAGE_FIRST
            } else {
                0
            };
            self.constants_read = self.constants_read.max(index + 1);
            if index < STAGE_CONSTANTS {
                self.constants_used[index as usize / 64] |= 1 << (index % 64);
            }
            return self.load_uniform_channel(index + base, channel);
        }
        let vector = self.load_constant_at(index, true);
        self.component(vector, channel)
    }

    fn source_is_relative(&self, alu: Alu, number: u32) -> bool {
        alu.relative_address() && {
            // The constant's place among the instruction's constant operands
            let earlier = (1..number).filter(|&n| !alu.source(n).temporary).count();
            match earlier {
                0 => alu.0.bit(RELATIVE_FIRST_CONSTANT),
                1 => alu.0.bit(RELATIVE_SECOND_CONSTANT),
                // A third constant is read by a scalar op that writes nothing
                // (RETAIN_PREV after a two-constant vector op): no bit for it
                _ => false,
            }
        }
    }

    fn source_unmodified_channel(
        &mut self,
        alu: Alu,
        number: u32,
        channel: u32,
    ) -> (Id, AluSource) {
        let source = alu.source(number);
        let ch = source.channels()[channel as usize];
        let value = if source.temporary {
            self.load_register_channel(source.index, ch)
        } else {
            let relative = self.source_is_relative(alu, number);
            self.load_constant_channel(source.index, relative, ch)
        };
        (value, source)
    }

    fn source_raw(&mut self, alu: Alu, number: u32) -> (Id, AluSource) {
        let source = alu.source(number);
        let raw = if source.temporary {
            self.load_register(source.index)
        } else {
            let relative = self.source_is_relative(alu, number);
            self.load_constant_at(source.index, relative)
        };
        (raw, source)
    }

    fn source(&mut self, alu: Alu, number: u32) -> Result<Id, String> {
        let source = alu.source(number);
        let vec4 = self.vec4;
        let mut value = if source.temporary && self.ssa_registers() {
            if self.regs[source.index as usize].iter().all(Option::is_none) {
                let raw = self.initial_register(source.index);
                self.shuffle(raw, source.channels())
            } else {
                let channels =
                    [0, 1, 2, 3].map(|c| self.source_unmodified_channel(alu, number, c).0);
                self.compute(op::COMPOSITE_CONSTRUCT, vec4, &channels)
            }
        } else {
            let (raw, _) = self.source_raw(alu, number);
            self.shuffle(raw, source.channels())
        };
        if source.absolute {
            value = self.glsl(vec4, glsl::F_ABS, &[value]);
        }
        if source.negate {
            value = self.compute(op::F_NEGATE, vec4, &[value]);
        }
        Ok(value)
    }

    /// Reads a single swizzled channel of ALU operand `number`, avoiding 4-wide shuffles.
    fn source_channel(&mut self, alu: Alu, number: u32, channel: u32) -> Id {
        let (mut value, source) = self.source_unmodified_channel(alu, number, channel);
        let float = self.float;
        if source.absolute {
            value = self.glsl(float, glsl::F_ABS, &[value]);
        }
        if source.negate {
            value = self.compute(op::F_NEGATE, float, &[value]);
        }
        value
    }

    /// Reads the first 3 swizzled channels of ALU operand `number` as a `vec3` (for DOT3).
    fn source_vec3(&mut self, alu: Alu, number: u32) -> Id {
        let source = alu.source(number);
        let vec3 = self.m.vector(self.float, 3);
        let mut value = if source.temporary && self.ssa_registers() {
            let parts = [0, 1, 2].map(|c| self.source_unmodified_channel(alu, number, c).0);
            self.compute(op::COMPOSITE_CONSTRUCT, vec3, &parts)
        } else {
            let (raw, _) = self.source_raw(alu, number);
            let ch = source.channels();
            self.compute(op::VECTOR_SHUFFLE, vec3, &[raw, raw, ch[0], ch[1], ch[2]])
        };
        if source.absolute {
            value = self.glsl(vec3, glsl::F_ABS, &[value]);
        }
        if source.negate {
            value = self.compute(op::F_NEGATE, vec3, &[value]);
        }
        value
    }

    /// Writes a single scalar `value` (float) into `channel` of register `index` in SSA mode.
    fn write_channel(&mut self, index: u32, channel: u32, value: Id) {
        if index == 0 && channel == 0 {
            self.index_written = true;
        }
        let float = self.float;
        let val = match self.active {
            Some(active) => {
                let old = self.load_register_channel(index, channel);
                self.select(float, active, value, old)
            }
            None => value,
        };
        self.regs[index as usize][channel as usize] = Some(val);
    }

    /// Writes scalar `value` (float) into the channels of `mask` of a register or export.
    fn write_scalar(
        &mut self,
        index: u32,
        mask: u32,
        export: bool,
        value: Id,
    ) -> Result<(), String> {
        if mask == 0 {
            return Ok(());
        }
        if !export && self.ssa_registers() {
            for channel in 0..4 {
                if mask & (1 << channel) != 0 {
                    self.write_channel(index, channel, value);
                }
            }
            return Ok(());
        }
        if !export && mask.count_ones() == 1 {
            if index == 0 && mask & 1 != 0 {
                self.index_written = true;
            }
            if self.loop_depth > 0 && index < REGISTERS {
                self.written_in_loop |= 1u64 << index;
            }
            let target = self.register_channel_pointer(index, mask.trailing_zeros());
            let float = self.float;
            self.store(target, float, value);
            return Ok(());
        }
        let splat = self.splat(value);
        self.write(index, mask, export, splat)
    }

    fn record_relative_write(&mut self, base: u32, start: i32, step: i32, count: u32, mask: u32) {
        for it in 0..count as i32 {
            let reg = base as i32 + start + it * step;
            if (0..REGISTERS as i32).contains(&reg) {
                self.written_in_loop |= 1u64 << (reg as u32);
                if reg == 0 && mask & 1 != 0 {
                    self.index_written = true;
                }
            }
        }
    }

    fn write_scalar_target(
        &mut self,
        dest: DestTarget,
        mask: u32,
        export: bool,
        value: Id,
    ) -> Result<(), String> {
        match dest {
            DestTarget::Fixed(index) => self.write_scalar(index, mask, export, value),
            DestTarget::Relative {
                base,
                counter,
                start,
                step,
                count,
            } => {
                if mask == 0 {
                    return Ok(());
                }
                self.record_relative_write(base, start, step, count, mask);
                if mask.count_ones() == 1 {
                    let channel = self.m.int_constant(mask.trailing_zeros() as i32);
                    let clamped = self.clamped_relative_register_index(base, counter, start, step);
                    let pointer = self.m.pointer(value::STORAGE_FUNCTION, self.float);
                    let registers = self.registers;
                    let target =
                        self.compute(op::ACCESS_CHAIN, pointer, &[registers, clamped, channel]);
                    let float = self.float;
                    self.store(target, float, value);
                    return Ok(());
                }
                let splat = self.splat(value);
                self.write_target(dest, mask, false, splat)
            }
        }
    }

    /// Writes `value` (vec4) to the channels of `mask` of a register or export.
    fn write(&mut self, index: u32, mask: u32, export: bool, value: Id) -> Result<(), String> {
        if mask == 0 {
            return Ok(());
        }
        if !export && index == 0 && mask & 1 != 0 {
            self.index_written = true;
        }
        if export && (EXPORT_ADDRESS..EXPORT_DATA_FIRST + MEMEXPORT_DATA).contains(&index) {
            return self.memory_export(index, mask, value);
        }
        if !export && self.ssa_registers() {
            for channel in 0..4 {
                if mask & (1 << channel) != 0 {
                    let ch_val = self.component(value, channel);
                    self.write_channel(index, channel, ch_val);
                }
            }
            return Ok(());
        }
        if !export && self.loop_depth > 0 && index < REGISTERS {
            self.written_in_loop |= 1u64 << index;
        }
        let target = if export {
            self.export_target(index)?
        } else {
            self.register_pointer(index)
        };
        self.store_masked_vec4(target, mask, value);
        Ok(())
    }

    fn write_target(
        &mut self,
        dest: DestTarget,
        mask: u32,
        export: bool,
        value: Id,
    ) -> Result<(), String> {
        match dest {
            DestTarget::Fixed(index) => self.write(index, mask, export, value),
            DestTarget::Relative {
                base,
                counter,
                start,
                step,
                count,
            } => {
                if mask == 0 {
                    return Ok(());
                }
                self.record_relative_write(base, start, step, count, mask);
                let target = self.relative_register_pointer(base, counter, start, step);
                self.store_masked_vec4(target, mask, value);
                Ok(())
            }
        }
    }

    fn store_masked_vec4(&mut self, target: Id, mask: u32, value: Id) {
        let vec4 = self.vec4;
        let merged = if mask == 0xF {
            value
        } else {
            let old = self.compute(op::LOAD, vec4, &[target]);
            // channel i from the new value (4 + i) where masked, else the old one
            let mut operands = vec![old, value];
            operands.extend((0..4).map(|i| if mask & (1 << i) != 0 { 4 + i } else { i }));
            self.compute(op::VECTOR_SHUFFLE, vec4, &operands)
        };
        self.store(target, vec4, merged);
    }

    /// eA (kept) or eMn (a record written, see `MEMEXPORT_SLOT`)
    fn memory_export(&mut self, index: u32, mask: u32, value: Id) -> Result<(), String> {
        if self.stage != Stage::Vertex {
            return Err(format!("{:?} memory export", self.stage));
        }
        if self.vertex_slots.len() > MEMEXPORT_SLOT {
            return Err("memory export with every vertex slot used".into());
        }
        let vec4 = self.vec4;
        if self.memexport_address == 0 {
            let pointer = self.m.pointer(value::STORAGE_PRIVATE, vec4);
            self.memexport_address = self.m.global(pointer, value::STORAGE_PRIVATE);
        }
        let address = self.memexport_address;
        if index == EXPORT_ADDRESS {
            let merged = if mask == 0xF {
                value
            } else {
                let old = self.compute(op::LOAD, vec4, &[address]);
                let mut operands = vec![old, value];
                operands.extend((0..4).map(|i| if mask & (1 << i) != 0 { 4 + i } else { i }));
                self.compute(op::VECTOR_SHUFFLE, vec4, &operands)
            };
            let vec4 = self.vec4;
            self.store(address, vec4, merged);
            return Ok(());
        }
        self.memexport = true;
        let (int, uint) = (self.int, self.uint);
        // Record (vertex × records per vertex + k, the k-th eM write) from the slot's word offset
        let pointer = self.m.pointer(value::STORAGE_PUSH_CONSTANT, uint);
        let (member, row, column) = (
            self.m.int_constant(2),
            self.m.int_constant(MEMEXPORT_SLOT as i32 / 4),
            self.m.int_constant(MEMEXPORT_SLOT as i32 % 4),
        );
        let push = self.push;
        let base_pointer = self.compute(op::ACCESS_CHAIN, pointer, &[push, member, row, column]);
        let base = self.compute(op::LOAD, uint, &[base_pointer]);
        let vertex = self.compute(op::LOAD, int, &[self.stage_interface.vertex_index]);
        let vertex = self.compute(op::BITCAST, uint, &[vertex]);
        if self.memexport_records >= MEMEXPORT_RECORDS_MAX {
            return Err(format!(
                "memory export of more than {MEMEXPORT_RECORDS_MAX} records a vertex"
            ));
        }
        if self.memexport_per_vertex == 0 {
            self.memexport_per_vertex = self.m.later_uint_constant();
        }
        let per_vertex = self.memexport_per_vertex;
        let record = self.compute(op::I_MUL, uint, &[vertex, per_vertex]);
        let n = self.m.uint_constant(self.memexport_records);
        self.memexport_records += 1;
        let record = self.compute(op::I_ADD, uint, &[record, n]);
        let words = self.m.uint_constant(MEMEXPORT_RECORD_WORDS);
        let record = self.compute(op::I_MUL, uint, &[record, words]);
        let first = self.compute(op::I_ADD, uint, &[base, record]);
        let ea = self.compute(op::LOAD, vec4, &[address]);
        let uvec4 = self.m.vector(uint, 4);
        let ea_bits = self.compute(op::BITCAST, uvec4, &[ea]);
        let data_bits = self.compute(op::BITCAST, uvec4, &[value]);
        let element_pointer = self.m.pointer(value::STORAGE_UNIFORM, uint);
        let zero = self.m.int_constant(0);
        let vertices = self.vertices;
        // eMn writes element n after eA's index: n goes in the record in place of eA.w (the
        // count, which the renderer does not use)
        let element_number = self.m.uint_constant(index - EXPORT_DATA_FIRST);
        for k in 0..8u32 {
            // As uint: extracted as float the module was invalid (MoltenVK took it, a stricter
            // driver need not)
            let (vector, element) = if k < 4 {
                (ea_bits, k)
            } else {
                (data_bits, k - 4)
            };
            let word = if k == 3 {
                element_number
            } else {
                self.compute(op::COMPOSITE_EXTRACT, uint, &[vector, element])
            };
            let offset = self.m.uint_constant(k);
            let at = self.compute(op::I_ADD, uint, &[first, offset]);
            let element = self.compute(op::ACCESS_CHAIN, element_pointer, &[vertices, zero, at]);
            // Memory has no old value to keep: inactive lanes branch around the store
            match self.active {
                Some(active) => {
                    let (then, merge) = (self.m.id(), self.m.id());
                    self.code(op::SELECTION_MERGE, &[merge, value::SELECTION_CONTROL_NONE]);
                    self.code(op::BRANCH_CONDITIONAL, &[active, then, merge]);
                    self.label(then);
                    self.code(op::STORE, &[element, word]);
                    self.code(op::BRANCH, &[merge]);
                    self.label(merge);
                }
                None => self.code(op::STORE, &[element, word]),
            }
        }
        Ok(())
    }

    // ALU

    fn alu(&mut self, alu: Alu) -> Result<(), String> {
        let source_count = VECTOR_OPCODES[alu.vector_opcode() as usize].1;
        let notes = &mut self.notes;
        questions::alu(alu, source_count, |question| note_once(notes, question));
        if alu.predicate_select() & 2 != 0 {
            let wanted = alu.predicate_select() & 1 != 0;
            return self.when_predicate(wanted, |builder| builder.alu_body(alu));
        }
        self.alu_body(alu)
    }

    /// Runs `body` only where the predicate register equals `wanted` (a structured selection).
    pub(super) fn is_jump_target(&self, index: usize) -> bool {
        self.jumps && self.jump_targets.binary_search(&(index as i32)).is_ok()
    }

    pub(super) fn needs_runtime_skip_check(&self, index: usize) -> bool {
        if !self.jumps {
            return false;
        }
        let clause = index as i32;
        match self.skip_known {
            SkipKnown::Exactly(skip) if skip > clause => false,
            SkipKnown::Exactly(skip) | SkipKnown::AtMost(skip) if skip <= clause => false,
            SkipKnown::Exactly(_) | SkipKnown::AtMost(_) => true,
        }
    }

    fn skip_condition(&mut self, index: usize) -> Id {
        let clause = index as i32;
        let boolean = self.boolean;
        let skip = self.load_skip();
        // `skip` only ever holds `0`, a `CondJmp` target, or `SKIP_ALL`, so `skip <= clause`
        // is identical to `skip <= max_target_le_clause`, letting consecutive clauses between
        // jump targets share one comparison and one `bvec4` lane mask via CSE.
        let canonical = self
            .jump_targets
            .iter()
            .copied()
            .take_while(|&t| t <= clause)
            .last()
            .unwrap_or(0);
        let here = self.m.int_constant(canonical);
        self.compute(op::S_LESS_THAN_EQUAL, boolean, &[skip, here])
    }

    /// Runs `body` where clause `index` is not skipped by a jump (always when there are none)
    fn unless_skipped(
        &mut self,
        index: usize,
        body: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        if !self.jumps {
            return body(self);
        }
        let clause = index as i32;
        match self.skip_known {
            // Skipped in every lane: nothing it does takes effect
            SkipKnown::Exactly(skip) if skip > clause => return Ok(()),
            // No lane can be skipped here: no check, no lane mask
            SkipKnown::Exactly(skip) | SkipKnown::AtMost(skip) if skip <= clause => {
                return body(self);
            }
            SkipKnown::Exactly(_) | SkipKnown::AtMost(_) => {}
        }
        let condition = self.skip_condition(index);
        if !predicate_branches() {
            return self.when_active(condition, body);
        }
        self.branch_merging(condition, body)
    }

    fn set_skip(&mut self, clause: i32) {
        // A store in every lane makes the value exact; one under a lane mask or inside a
        // selection adds a possible value
        self.skip_known = if self.active.is_none() && self.branch_depth == 0 {
            SkipKnown::Exactly(clause)
        } else {
            match self.skip_known {
                SkipKnown::Exactly(skip) | SkipKnown::AtMost(skip) => {
                    SkipKnown::AtMost(skip.max(clause))
                }
            }
        };
        let value = self.m.int_constant(clause);
        self.store_skip(value);
    }

    fn predicate_condition(&mut self, wanted: bool) -> Id {
        let predicate = self.load_predicate();
        if wanted {
            predicate
        } else {
            self.compute(op::LOGICAL_NOT, self.boolean, &[predicate])
        }
    }

    fn when_predicate(
        &mut self,
        wanted: bool,
        body: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        let condition = self.predicate_condition(wanted);
        if !predicate_branches() {
            return self.when_active(condition, body);
        }
        self.branch_merging(condition, body)
    }

    fn current_loop_al(&self) -> LoopAl {
        self.loop_al.last().copied().unwrap_or(LoopAl::Static(0))
    }

    fn resolve_dest(&self, dest: u32, relative: bool, export: bool) -> Result<DestTarget, String> {
        if export || !relative {
            return Ok(DestTarget::Fixed(dest));
        }
        match self.current_loop_al() {
            LoopAl::Static(loop_index) => {
                let index = dest as i32 + loop_index;
                if !(0..REGISTERS as i32).contains(&index) {
                    return Err(format!("relative destination r{dest} + aL {loop_index}"));
                }
                Ok(DestTarget::Fixed(index as u32))
            }
            LoopAl::Dynamic {
                counter,
                start,
                step,
                count,
            } => {
                for it in 0..count as i32 {
                    let al = start + it * step;
                    let index = dest as i32 + al;
                    if !(0..REGISTERS as i32).contains(&index) {
                        return Err(format!("relative destination r{dest} + aL {al}"));
                    }
                }
                Ok(DestTarget::Relative {
                    base: dest,
                    counter,
                    start,
                    step,
                    count,
                })
            }
        }
    }

    pub(super) fn read_scalar_operands(&mut self, alu: Alu) -> ScalarOperands {
        let scalar_opcode = alu.scalar_opcode();
        let scalar_active = scalar_opcode != SCALAR_NONE
            && !(scalar_opcode == RETAIN_PREVIOUS && alu.scalar_write_mask() == 0);
        if !scalar_active {
            return ScalarOperands::Inactive;
        }
        if (CONSTANT_SCALAR_FIRST..=CONSTANT_SCALAR_LAST).contains(&scalar_opcode) {
            return ScalarOperands::ConstantOp;
        }
        if scalar_opcode == PREDICATE_CLEAR {
            return ScalarOperands::ClearPredicate;
        }
        let src3 = alu.source(3);
        // `SETGTs -|x|` (`OpFOrdGreaterThan(-|x|, 0.0)`) is `false` for all IEEE-754 floats
        // (`±0.0`, finite, `±Inf`, `NaN`) — `fxc`'s standard scalar `0.0` load idiom.
        if scalar_opcode == SCALAR_SET_GREATER && src3.absolute && src3.negate {
            return ScalarOperands::Folded(0.0);
        }
        let w = self.source_channel(alu, 3, 3);
        let z = if scalar_reads_two_channels(scalar_opcode) {
            self.source_channel(alu, 3, 0)
        } else {
            0
        };
        ScalarOperands::Channels { z, w }
    }

    pub(super) fn emit_coissued_scalar(
        &mut self,
        alu: Alu,
        both_write: u32,
        vector_dest: DestTarget,
        scalar_dest: DestTarget,
        operands: ScalarOperands,
    ) -> Result<(), String> {
        let scalar_opcode = alu.scalar_opcode();
        let is_folded = matches!(operands, ScalarOperands::Folded(_));
        let scalar = match operands {
            ScalarOperands::Inactive => None,
            ScalarOperands::Folded(value) => Some(self.fconst(value)),
            ScalarOperands::ConstantOp => Some(self.constant_scalar(alu, scalar_opcode)),
            ScalarOperands::ClearPredicate => self.scalar_operation(scalar_opcode, 0, 0)?,
            ScalarOperands::Channels { z, w } => self.scalar_operation(scalar_opcode, z, w)?,
        };
        if let Some(mut result) = scalar {
            if alu.scalar_clamp() && !is_folded {
                let (zero, one) = (self.fconst(0.0), self.fconst(1.0));
                let float = self.float;
                result = self.glsl(float, glsl::F_CLAMP, &[result, zero, one]);
            }
            if scalar_opcode != RETAIN_PREVIOUS {
                self.store_previous(result);
            }
            let scalar_mask = alu.scalar_write_mask() & !both_write;
            if scalar_mask != 0 {
                // An export's scalar result goes to the vector's export: D3D splits a colour as
                // vector .xyz + scalar .w of one export with scalar_dest 0 (Beyond Good & Evil HD's
                // white title text came out green from export1's unset channels)
                let dest = if alu.export() {
                    vector_dest
                } else {
                    scalar_dest
                };
                self.write_scalar_target(dest, scalar_mask, alu.export(), result)?;
            }
        }
        Ok(())
    }

    fn alu_body(&mut self, alu: Alu) -> Result<(), String> {
        // Relative addressing applies to registers; NFS sets the scalar bit on an export
        // (RETAIN_PREV export0.w), where no register is addressed — ignored there.
        // Relative register destinations are r[n + aL] (static in unrolled loops, dynamic in
        // structured SPIR-V OpLoopMerge loops).
        let vector_dest =
            self.resolve_dest(alu.vector_dest(), alu.vector_dest_relative(), alu.export())?;
        let scalar_dest =
            self.resolve_dest(alu.scalar_dest(), alu.scalar_dest_relative(), alu.export())?;
        let vector_opcode = alu.vector_opcode();
        let scalar_opcode = alu.scalar_opcode();
        let (_, source_count) = VECTOR_OPCODES[vector_opcode as usize];
        // Kills and predicate pushes act without writing a register
        let vector_active = alu.vector_write_mask() != 0
            || is_vector_kill(vector_opcode)
            || (PREDICATE_PUSH_FIRST..=PREDICATE_PUSH_LAST).contains(&vector_opcode);
        // RETAIN_PREV writing no channel does nothing: PS keeps its value, its operand unread
        let scalar_active = scalar_opcode != SCALAR_NONE
            && !(scalar_opcode == RETAIN_PREVIOUS && alu.scalar_write_mask() == 0);
        // An export's channels both units write get 1.0: D3D's full-screen passes write position
        // w this way (vector .x_w, scalar .y_w). Gears of War restores its scene depth with such
        // a rectangle; as either result, w was ±1 and the rectangle clipped away, so its lights
        // shone through characters onto the floor behind
        let both_write = if alu.export() && vector_active && scalar_active {
            alu.vector_write_mask() & alu.scalar_write_mask()
        } else {
            0
        };
        let vector_mask = alu.vector_write_mask() & !both_write;
        let vector_needs_compute = vector_mask != 0
            || is_vector_kill(vector_opcode)
            || (PREDICATE_PUSH_FIRST..=PREDICATE_PUSH_LAST).contains(&vector_opcode);
        // Read every source first (before either unit writes), evaluating component-wise
        // vector opcodes per active write-mask lane so dead channels and vec4 shuffles vanish.
        let scalar_ops = self.read_scalar_operands(alu);
        let use_per_channel = vector_needs_compute
            && vector_opcode <= 14
            && (self.ssa_registers() || vector_mask.count_ones() == 1);
        let mut channel_results = [0 as Id; 4];
        let vector_result: Option<(Id, bool)> = if !vector_needs_compute {
            None
        } else if use_per_channel {
            for ch in 0..4 {
                if vector_mask & (1 << ch) == 0 {
                    continue;
                }
                let a = if source_count >= 1 {
                    self.source_channel(alu, 1, ch)
                } else {
                    0
                };
                let b = if source_count >= 2 {
                    self.source_channel(alu, 2, ch)
                } else {
                    0
                };
                let c = if source_count == 3 {
                    self.source_channel(alu, 3, ch)
                } else {
                    0
                };
                let mut val = self.vector_operation_scalar(vector_opcode, a, b, c);
                if alu.vector_clamp() {
                    let (zero, one) = (self.fconst(0.0), self.fconst(1.0));
                    let float = self.float;
                    val = self.glsl(float, glsl::F_CLAMP, &[val, zero, one]);
                }
                channel_results[ch as usize] = val;
            }
            None
        } else if vector_opcode == dot4::DOT4 && self.stage == Stage::Vertex {
            Some((self.compensated_dot4_alu(alu), true))
        } else if vector_opcode == 16 {
            let a = self.source_vec3(alu, 1);
            let b = self.source_vec3(alu, 2);
            Some((self.legacy_dot_vec3(a, b), true))
        } else if vector_opcode == 17 {
            let a0 = self.source_channel(alu, 1, 0);
            let a1 = self.source_channel(alu, 1, 1);
            let b0 = self.source_channel(alu, 2, 0);
            let b1 = self.source_channel(alu, 2, 1);
            let c0 = self.source_channel(alu, 3, 0);
            let p0 = self.legacy_mul(a0, b0, false);
            let p1 = self.legacy_mul(a1, b1, false);
            let float = self.float;
            let dot = self.compute(op::F_ADD, float, &[p0, p1]);
            Some((self.compute(op::F_ADD, float, &[dot, c0]), true))
        } else if (PREDICATE_PUSH_FIRST..=PREDICATE_PUSH_LAST).contains(&vector_opcode) {
            let counter = self.source_channel(alu, 1, 0);
            let cond = self.source_channel(alu, 2, 0);
            Some((
                self.vector_predicate_push(vector_opcode, counter, cond),
                true,
            ))
        } else {
            let src1 = if source_count >= 1 {
                Some(self.source(alu, 1)?)
            } else {
                None
            };
            let src2 = if source_count >= 2 {
                Some(self.source(alu, 2)?)
            } else {
                None
            };
            let src3 = if source_count == 3 {
                Some(self.source(alu, 3)?)
            } else {
                None
            };
            self.vector_operation(vector_opcode, src1, src2, src3)?
        };
        if both_write != 0 {
            let one = self.vconst([1.0; 4]);
            self.write_target(vector_dest, both_write, true, one)?;
        }
        if use_per_channel && vector_mask != 0 {
            if !alu.export() && self.ssa_registers() {
                // Registers are SSA values only outside loops, where no destination is
                // relative to aL
                let DestTarget::Fixed(index) = vector_dest else {
                    return Err("a relative destination outside a loop".into());
                };
                for ch in 0..4 {
                    if vector_mask & (1 << ch) != 0 {
                        self.write_channel(index, ch, channel_results[ch as usize]);
                    }
                }
            } else if vector_mask.count_ones() == 1 {
                let ch = vector_mask.trailing_zeros() as usize;
                self.write_scalar_target(
                    vector_dest,
                    vector_mask,
                    alu.export(),
                    channel_results[ch],
                )?;
            } else {
                let zero = self.fconst(0.0);
                for ch in 0..4 {
                    if vector_mask & (1 << ch) == 0 {
                        channel_results[ch] = zero;
                    }
                }
                let vec4 = self.vec4;
                let vector = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &channel_results);
                self.write_target(vector_dest, vector_mask, alu.export(), vector)?;
            }
        } else if let Some((mut result, is_scalar)) = vector_result {
            if is_scalar {
                if alu.vector_clamp() {
                    let (zero, one) = (self.fconst(0.0), self.fconst(1.0));
                    let float = self.float;
                    result = self.glsl(float, glsl::F_CLAMP, &[result, zero, one]);
                }
                self.write_scalar_target(vector_dest, vector_mask, alu.export(), result)?;
            } else {
                if alu.vector_clamp() {
                    let (zero, one) = (self.vconst([0.0; 4]), self.vconst([1.0; 4]));
                    let vec4 = self.vec4;
                    result = self.glsl(vec4, glsl::F_CLAMP, &[result, zero, one]);
                }
                self.write_target(vector_dest, vector_mask, alu.export(), result)?;
            }
        }
        self.emit_coissued_scalar(alu, both_write, vector_dest, scalar_dest, scalar_ops)
    }

    /// Scalar path for component-wise vector opcodes `0..=14` writing a single channel.
    fn vector_operation_scalar(&mut self, opcode: u32, a: Id, b: Id, c: Id) -> Id {
        let float = self.float;
        match opcode {
            0 => self.compute(op::F_ADD, float, &[a, b]),
            1 => self.legacy_mul(a, b, false),
            2 if a == b => a,
            2 => self.glsl(float, glsl::F_MAX, &[a, b]),
            3 if a == b => a,
            3 => self.glsl(float, glsl::F_MIN, &[a, b]),
            5 | 7 if a == b => self.fconst(0.0),
            4..=7 => {
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_GREATER_THAN,
                    op::F_ORD_GREATER_THAN_EQUAL,
                    op::F_ORD_NOT_EQUAL,
                ][opcode as usize - 4];
                let condition = self.compare(compare, a, b, false);
                self.select_one(condition, false)
            }
            8 => self.glsl(float, glsl::FRACT, &[a]),
            9 => self.glsl(float, glsl::TRUNC, &[a]),
            10 => self.glsl(float, glsl::FLOOR, &[a]),
            11 => {
                let product = self.legacy_mul(a, b, false);
                self.compute(op::F_ADD, float, &[product, c])
            }
            12..=14 => {
                let zero = self.fconst(0.0);
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_GREATER_THAN_EQUAL,
                    op::F_ORD_GREATER_THAN,
                ][opcode as usize - 12];
                let condition = self.compare(compare, a, zero, false);
                self.compute(op::SELECT, float, &[condition, b, c])
            }
            _ => unreachable!(),
        }
    }

    fn vector_predicate_push(&mut self, opcode: u32, counter: Id, condition: Id) -> Id {
        if CAPTURE_THIS.with(|capture| capture.get()) {
            eprintln!("FREY_VS_CAPTURE: vector predicate push, opcode {opcode}");
        }
        // A nested condition (AMD R600 ISA, PRED_SET*_PUSH; mesa's ir2 emits it for a
        // nested if with the counter in src1 and the condition in src2, as NFS MW's
        // ps 3742ffc4 does): execute where the condition holds and the counter is 0,
        // result 0; else skip, result counter + 1. X of each source.
        let float = self.float;
        let compare = [
            op::F_ORD_EQUAL,
            op::F_ORD_NOT_EQUAL,
            op::F_ORD_GREATER_THAN,
            op::F_ORD_GREATER_THAN_EQUAL,
        ][(opcode - PREDICATE_PUSH_FIRST) as usize];
        let zero = self.fconst(0.0);
        let one = self.fconst(1.0);
        let holds = self.compare(compare, condition, zero, false);
        let outermost = self.compare(op::F_ORD_EQUAL, counter, zero, false);
        let boolean = self.boolean;
        let execute = self.compute(op::LOGICAL_AND, boolean, &[holds, outermost]);
        self.store_predicate(execute);
        let deeper = self.compute(op::F_ADD, float, &[counter, one]);
        self.compute(op::SELECT, float, &[execute, zero, deeper])
    }

    fn vector_operation(
        &mut self,
        opcode: u32,
        a: Option<Id>,
        b: Option<Id>,
        c: Option<Id>,
    ) -> Result<Option<(Id, bool)>, String> {
        let vec4 = self.vec4;
        let float = self.float;
        let (a, b, c) = (a.unwrap_or(0), b.unwrap_or(0), c.unwrap_or(0));
        let result = match opcode {
            0 => (self.binary(op::F_ADD, a, b), false),
            1 => (self.legacy_mul(a, b, true), false),
            2 if a == b => (a, false),
            2 => (self.glsl(vec4, glsl::F_MAX, &[a, b]), false),
            3 if a == b => (a, false),
            3 => (self.glsl(vec4, glsl::F_MIN, &[a, b]), false),
            4..=7 => {
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_GREATER_THAN,
                    op::F_ORD_GREATER_THAN_EQUAL,
                    op::F_ORD_NOT_EQUAL,
                ][opcode as usize - 4];
                let condition = self.compare(compare, a, b, true);
                (self.select_one(condition, true), false)
            }
            8 => (self.glsl(vec4, glsl::FRACT, &[a]), false),
            9 => (self.glsl(vec4, glsl::TRUNC, &[a]), false),
            10 => (self.glsl(vec4, glsl::FLOOR, &[a]), false),
            11 => {
                let product = self.legacy_mul(a, b, true);
                (self.binary(op::F_ADD, product, c), false)
            }
            12..=14 => {
                // dst = (src1 cmp 0) ? src2 : src3
                let zero = self.vconst([0.0; 4]);
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_GREATER_THAN_EQUAL,
                    op::F_ORD_GREATER_THAN,
                ][opcode as usize - 12];
                let condition = self.compare(compare, a, zero, true);
                (self.compute(op::SELECT, vec4, &[condition, b, c]), false)
            }
            15 => (self.legacy_dot(a, b, 4), true),
            18 => (self.cube(a), false),
            19 => {
                let parts: Vec<Id> = (0..4).map(|i| self.component(a, i)).collect();
                let xy = self.glsl(float, glsl::F_MAX, &[parts[0], parts[1]]);
                let zw = self.glsl(float, glsl::F_MAX, &[parts[2], parts[3]]);
                let maximum = self.glsl(float, glsl::F_MAX, &[xy, zw]);
                (maximum, true)
            }
            VECTOR_KILL_FIRST..=VECTOR_KILL_LAST => {
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_GREATER_THAN,
                    op::F_ORD_GREATER_THAN_EQUAL,
                    op::F_ORD_NOT_EQUAL,
                ][opcode as usize - 24];
                let condition = self.compare(compare, a, b, true);
                let boolean = self.boolean;
                let any = self.compute(op::ANY, boolean, &[condition]);
                // Only pixel shaders kill; other stages just take the comparison's result
                // (AMD R600 ISA, KILL: "ignored in other program types")
                if !no_kill() && self.stage == Stage::Pixel {
                    self.kill_if(any);
                }
                (self.select_one(condition, true), false)
            }
            other => {
                return Err(format!(
                    "vector {}",
                    VECTOR_OPCODES.get(other as usize).map_or("?", |o| o.0)
                ))
            }
        };
        Ok(Some(result))
    }

    /// RECIP_FF and RECIPSQ_FF: an infinite result (a zero operand) is 0, not the largest float
    /// of the _CLAMP variants (AMD R600 ISA, RECIP_FF / RECIPSQRT_FF: "+-INFINITY becomes
    /// +-ZERO"). `value` is the clamped result of the other variants, taken unless `applies`.
    fn fixed_function_zero(&mut self, applies: bool, operand: Id, value: Id) -> Id {
        if !applies {
            return value;
        }
        let (float, zero) = (self.float, self.fconst(0.0));
        let divides_by_zero = self.compare(op::F_ORD_EQUAL, operand, zero, false);
        self.compute(op::SELECT, float, &[divides_by_zero, zero, value])
    }

    /// MUL/ADD/SUB_CONST_0/1: a constant channel with a register channel, decoded by
    /// `Alu::constant_scalar_operands`. Read this way the game's shaders make sense: R7 =
    /// C5.yxz * R1.y next to R10 = C6.yxz * R1.y (vs 0fa57320), pow() as exp(C12.x * log x),
    /// Schlick's Fresnel C5.x + R7.y next to C5.y + R1.x and C5.z + R1.y (car paint ps
    /// b8b2790c), clamp(C254.y * R7.x) with R7.x = N.L (ps 1ff73a4e). SUB is constant -
    /// register, and src3's negate bit negates its result (register - constant) rather than the
    /// constant: in Fable II, 1 - fog in its terrain's alpha (ps 57738d98, no negate; register -
    /// constant left the ground black), C78.y - depth and, negated, depth - C78.z for depth of
    /// field's near and far ranges (ps 40c30db0; -C - R left its fog out).
    /// ADD takes the same rule, -(constant + register): Forza Horizon 2's far shadow cascades
    /// (ps 793cd355, 6fd21975) size their filter by `0.25 * (next row's depth + ADD_CONST)`
    /// with the negated ADD_CONST of 0.5 and this row's depth, a depth slope minus 0.5 only
    /// when the sum is negated; -C + R gave depth sums, always the widest filter, and washed
    /// the far shadows out. The compiler's choice of forms agrees: of that title's 2500 such
    /// operations no MUL is negated (the sign folds into the constant), 413 SUBs are (register -
    /// constant: its alpha tests are `SUB_CONST -C255.x, alpha` then KILLGT 0 > result) and only
    /// 4 ADDs, the one form no other spelling gives; -C + R or C - R would be SUBs.
    fn constant_scalar(&mut self, alu: Alu, opcode: u32) -> Id {
        let float = self.float;
        let operands = alu.constant_scalar_operands();
        let mut a = self.load_constant_channel(operands.constant, false, operands.constant_channel);
        let b = self.load_register_channel(operands.register, operands.register_channel);
        let subtract = opcode - CONSTANT_SCALAR_FIRST >= 4;
        if subtract {
            return match operands.negate {
                false => self.compute(op::F_SUB, float, &[a, b]),
                true => self.compute(op::F_SUB, float, &[b, a]),
            };
        }
        if opcode - CONSTANT_SCALAR_FIRST >= 2 {
            let sum = self.compute(op::F_ADD, float, &[a, b]);
            return match operands.negate {
                false => sum,
                true => self.compute(op::F_NEGATE, float, &[sum]),
            };
        }
        if operands.negate {
            a = self.compute(op::F_NEGATE, float, &[a]);
        }
        self.legacy_mul(a, b, false)
    }

    /// CUBEv: cube map face coordinates of a direction, as AMD's R600 ISA defines CUBE (the
    /// same family): the vector comes in as src1 = (z, z, x, y) (src2 = (y, x, z, z) repeats
    /// it); the result is (tc, sc, 2 * major axis, face id 0..5 for +x -x +y -y +z -z).
    fn cube(&mut self, source: Id) -> Id {
        let (float, boolean, vec4) = (self.float, self.boolean, self.vec4);
        let (z, x, y) = (
            self.component(source, 0),
            self.component(source, 2),
            self.component(source, 3),
        );
        let absolute = |builder: &mut Self, v: Id| builder.glsl(float, glsl::F_ABS, &[v]);
        let (ax, ay, az) = (absolute(self, x), absolute(self, y), absolute(self, z));
        let zero = self.fconst(0.0);
        let ge = |builder: &mut Self, a: Id, b: Id| {
            builder.compute(op::F_ORD_GREATER_THAN_EQUAL, boolean, &[a, b])
        };
        let (z_over_x, z_over_y, y_over_x) = (ge(self, az, ax), ge(self, az, ay), ge(self, ay, ax));
        let z_major = self.compute(op::LOGICAL_AND, boolean, &[z_over_x, z_over_y]);
        let (x_positive, y_positive, z_positive) =
            (ge(self, x, zero), ge(self, y, zero), ge(self, z, zero));
        let negate = |builder: &mut Self, v: Id| builder.compute(op::F_NEGATE, float, &[v]);
        let (nx, ny, nz) = (negate(self, x), negate(self, y), negate(self, z));
        let select = |builder: &mut Self, c: Id, a: Id, b: Id| {
            builder.compute(op::SELECT, float, &[c, a, b])
        };
        // Y major unless Z major; X major otherwise
        let tc_y = select(self, y_positive, z, nz);
        let tc_xy = select(self, y_over_x, tc_y, ny);
        let tc = select(self, z_major, ny, tc_xy);
        let sc_z = select(self, z_positive, x, nx);
        let sc_x = select(self, x_positive, nz, z);
        let sc_xy = select(self, y_over_x, x, sc_x);
        let sc = select(self, z_major, sc_z, sc_xy);
        let major_xy = select(self, y_over_x, y, x);
        let major = select(self, z_major, z, major_xy);
        let two = self.fconst(2.0);
        let ma = self.compute(op::F_MUL, float, &[major, two]);
        let face = |builder: &mut Self, positive: Id, plus: f32, minus: f32| {
            let (p, m) = (builder.fconst(plus), builder.fconst(minus));
            builder.compute(op::SELECT, float, &[positive, p, m])
        };
        let (face_x, face_y, face_z) = (
            face(self, x_positive, 0.0, 1.0),
            face(self, y_positive, 2.0, 3.0),
            face(self, z_positive, 4.0, 5.0),
        );
        let face_xy = select(self, y_over_x, face_y, face_x);
        let face_id = select(self, z_major, face_z, face_xy);
        self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[tc, sc, ma, face_id])
    }

    fn scalar_operation(&mut self, opcode: u32, z: Id, w: Id) -> Result<Option<Id>, String> {
        let float = self.float;
        // One operand from W; two from X and W. Mesa's ir2 lays two operands out A, B, A, B
        // ("hardware seems to take from ZW"), which X and W read the same way; NFS MW's
        // shaders (Microsoft's compiler) lay them out A, A, B, B: `MULs C44.xxww`,
        // `C44.yyww`, `C44.zzww` in vs 370481 are the tint C44.xyz * C44.w only when read
        // from X and W (from Z and W all three were C44.w * C44.w, and lighting came out
        // several times too bright: white trees and signs)
        let a = w;
        let previous = if matches!(opcode, 1 | 3 | 26) {
            self.load_previous()
        } else {
            0
        };
        let zero = self.fconst(0.0);
        let one = self.fconst(1.0);
        let result = match opcode {
            0 => self.compute(op::F_ADD, float, &[z, w]),
            1 => self.compute(op::F_ADD, float, &[a, previous]),
            2 => self.legacy_mul(z, w, false),
            3 => self.legacy_mul(a, previous, false),
            5 if z == w => z,
            5 => self.glsl(float, glsl::F_MAX, &[z, w]),
            6 if z == w => z,
            6 => self.glsl(float, glsl::F_MIN, &[z, w]),
            7..=10 => {
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_GREATER_THAN,
                    op::F_ORD_GREATER_THAN_EQUAL,
                    op::F_ORD_NOT_EQUAL,
                ][opcode as usize - 7];
                let condition = self.compare(compare, a, zero, false);
                self.select_one(condition, false)
            }
            PREDICATE_SET_FIRST..=PREDICATE_SET_LAST => {
                if CAPTURE_THIS.with(|capture| capture.get()) {
                    eprintln!("FREY_VS_CAPTURE: scalar predicate set, opcode {opcode}");
                }
                // The predicate takes the comparison; the result is 0 where it holds, else 1
                // (AMD R600 ISA, PRED_SET*: same family, single operand against 0 here)
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_NOT_EQUAL,
                    op::F_ORD_GREATER_THAN,
                    op::F_ORD_GREATER_THAN_EQUAL,
                ][(opcode - PREDICATE_SET_FIRST) as usize];
                let condition = self.compare(compare, a, zero, false);
                self.store_predicate(condition);
                self.compute(op::SELECT, float, &[condition, zero, one])
            }
            MOVE_ADDRESS | MOVE_ADDRESS_FLOOR => {
                // MOVA rounds as floor(x + 0.5) (AMD R600 ISA, MOVA), MOVA_FLOOR as floor(x)
                let operand = if opcode == MOVE_ADDRESS {
                    let half = self.fconst(0.5);
                    self.compute(op::F_ADD, float, &[a, half])
                } else {
                    a
                };
                let rounded = self.glsl(float, glsl::FLOOR, &[operand]);
                let int = self.int;
                let whole = self.compute(op::CONVERT_F_TO_S, int, &[rounded]);
                let (low, high) = (
                    self.m.int_constant(ADDRESS_MIN),
                    self.m.int_constant(ADDRESS_MAX),
                );
                let address = self.glsl(int, glsl::S_CLAMP, &[whole, low, high]);
                self.store_address(address);
                self.compute(op::CONVERT_S_TO_F, float, &[address])
            }
            PREDICATE_INVERT => {
                // 1 → 0 and execute; else skip, 0 → 1, other values kept
                let condition = self.compare(op::F_ORD_EQUAL, a, one, false);
                self.store_predicate(condition);
                let boolean = self.boolean;
                let was_zero = self.compute(op::F_ORD_EQUAL, boolean, &[a, zero]);
                let skipped = self.compute(op::SELECT, float, &[was_zero, one, a]);
                self.compute(op::SELECT, float, &[condition, zero, skipped])
            }
            PREDICATE_POP => {
                // Leaves one nesting level (R600's POP with one level; NFS MW's ps 3742ffc4
                // closes PUSH / INV with it): a counter <= 1 executes with 0, a deeper one
                // skips with counter - 1
                let condition = self.compare(op::F_ORD_LESS_THAN_EQUAL, a, one, false);
                self.store_predicate(condition);
                let outer = self.compute(op::F_SUB, float, &[a, one]);
                self.compute(op::SELECT, float, &[condition, zero, outer])
            }
            PREDICATE_CLEAR => {
                let false_value = self.m.bool_constant(false);
                self.store_predicate(false_value);
                self.fconst(f32::MAX)
            }
            PREDICATE_RESTORE => {
                let condition = self.compare(op::F_ORD_EQUAL, a, zero, false);
                self.store_predicate(condition);
                self.compute(op::SELECT, float, &[condition, zero, a])
            }
            11 => self.glsl(float, glsl::FRACT, &[a]),
            12 => self.glsl(float, glsl::TRUNC, &[a]),
            13 => self.glsl(float, glsl::FLOOR, &[a]),
            14 => {
                let val = self.glsl(float, glsl::EXP2, &[a]);
                let hi = self.fconst(f32::MAX);
                self.glsl(float, glsl::N_CLAMP, &[val, zero, hi])
            }
            15 | 16 => {
                // Clamp -Inf (log2(0)) and NaN to ±FLT_MAX (AMD R600 LOG_CLAMP) so `0 * x` stays 0.
                let val = self.glsl(float, glsl::LOG2, &[a]);
                let (lo, hi) = (self.fconst(-f32::MAX), self.fconst(f32::MAX));
                self.glsl(float, glsl::N_CLAMP, &[val, lo, hi])
            }
            17 | 18 | 19 => {
                // Clamp ±Inf (1/0) and NaN to ±FLT_MAX (AMD R600 RECIP_CLAMP).
                let val = self.compute(op::F_DIV, float, &[one, a]);
                let (lo, hi) = (self.fconst(-f32::MAX), self.fconst(f32::MAX));
                let clamped = self.glsl(float, glsl::N_CLAMP, &[val, lo, hi]);
                self.fixed_function_zero(opcode == 18, a, clamped)
            }
            20 | 21 | 22 => {
                // Clamp +Inf (rsqrt(0)) and NaN to [0, FLT_MAX] (AMD R600 RECIPSQ_CLAMP).
                let val = self.glsl(float, glsl::INVERSE_SQRT, &[a]);
                let hi = self.fconst(f32::MAX);
                let clamped = self.glsl(float, glsl::N_CLAMP, &[val, zero, hi]);
                self.fixed_function_zero(opcode == 21, a, clamped)
            }
            // The operand from W minus the one from X: Beyond Good & Evil HD's linear fog
            // takes 1 / (end - start) from `SUBs C4.xxyy` with C4 = (start 0, end 5000); X - W
            // gave a negative factor and every surface came out the fog colour
            25 => self.compute(op::F_SUB, float, &[w, z]),
            26 => self.compute(op::F_SUB, float, &[a, previous]),
            SCALAR_KILL_FIRST..=SCALAR_KILL_LAST => {
                let (compare, reference) = match opcode {
                    35 => (op::F_ORD_EQUAL, zero),
                    36 => (op::F_ORD_GREATER_THAN, zero),
                    37 => (op::F_ORD_GREATER_THAN_EQUAL, zero),
                    38 => (op::F_ORD_NOT_EQUAL, zero),
                    _ => (op::F_ORD_EQUAL, one),
                };
                let condition = self.compare(compare, a, reference, false);
                if self.stage == Stage::Pixel {
                    self.kill_if(condition);
                }
                self.select_one(condition, false)
            }
            40 => {
                // Clamp NaN (sqrt(neg)) to [0, FLT_MAX]; every finite non-negative sqrt is exact.
                let val = self.glsl(float, glsl::SQRT, &[a]);
                let hi = self.fconst(f32::MAX);
                self.glsl(float, glsl::N_CLAMP, &[val, zero, hi])
            }
            48 => self.glsl(float, glsl::SIN, &[a]),
            49 => self.glsl(float, glsl::COS, &[a]),
            // RETAIN_PREV: the operand passes through and PS keeps its value (see `alu`). As
            // "the previous scalar" it squared NFS MW's movies: their pixel shader writes
            // export0.w with it from C0 (a fade, 1.0) and blends by source alpha, while PS
            // still held luma
            50 => a,
            other => return Err(format!("scalar {}", SCALAR_OPCODES[other as usize])),
        };
        Ok(Some(result))
    }

    // Fetch

    fn fetch(&mut self, fetch: Fetch) -> Result<(), String> {
        if fetch.predicate_select() {
            let wanted = fetch.predicate_condition();
            return self.when_predicate(wanted, |builder| builder.fetch_body(fetch));
        }
        self.fetch_body(fetch)
    }

    fn fetch_body(&mut self, fetch: Fetch) -> Result<(), String> {
        match fetch.opcode() {
            FETCH_SET_TEXTURE_LOD => self.set_texture_lod(fetch),
            // Under a lane mask, memory is read only by the active lanes (a branch around the
            // read; its register store keeps the old value elsewhere too)
            FETCH_VERTEX => match self.active {
                Some(active) => self.branch_merging(active, |builder| builder.vertex_fetch(fetch)),
                None => self.vertex_fetch(fetch),
            },
            FETCH_TEXTURE => self.texture_fetch(fetch, false),
            FETCH_GET_WEIGHTS => self.texture_fetch(fetch, true),
            FETCH_GET_GRADIENTS => self.gradients(fetch),
            other => Err(format!("fetch opcode {other}")),
        }
    }

    /// Writes fetched `components` (up to 4 floats, missing as 0, 0, 0, 1) through the
    /// destination swizzle.
    fn write_fetched(&mut self, fetch: Fetch, components: &[Id]) -> Result<(), String> {
        let defaults = [0.0, 0.0, 0.0, 1.0];
        let mut values = [0 as Id; 4];
        let mut mask = 0u32;
        let mut swizzle = fetch.dest_swizzle();
        for channel in 0..4 {
            let select = swizzle & 7;
            swizzle >>= 3;
            let value = match select {
                0..=3 => match components.get(select as usize) {
                    Some(&id) => id,
                    None => self.fconst(defaults[select as usize]),
                },
                SELECT_ZERO => self.fconst(0.0),
                SELECT_ONE => self.fconst(1.0),
                SELECT_KEEP => {
                    values[channel] = self.fconst(0.0);
                    continue;
                }
                other => return Err(format!("fetch destination select {other}")),
            };
            mask |= 1 << channel;
            values[channel] = value;
        }
        if self.ssa_registers() {
            let dest = fetch.dest_register();
            for channel in 0..4 {
                if mask & (1 << channel) != 0 {
                    self.write_channel(dest, channel, values[channel as usize]);
                }
            }
            return Ok(());
        }
        let vec4 = self.vec4;
        let vector = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &values);
        for (c, &v) in values.iter().enumerate() {
            self.block_values.components.insert((vector, c as u32), v);
        }
        self.write(fetch.dest_register(), mask, false, vector)
    }

    /// Loads `push.slots[slot]` once in `entry`, returning `(in_cache, base_word_offset)`.
    fn vertex_slot_base(&mut self, slot: usize) -> (Id, Id) {
        if let Some(pair) = self.slot_bases[slot] {
            return pair;
        }
        let (uint, boolean) = (self.uint, self.boolean);
        let body = std::mem::replace(&mut self.body, std::mem::take(&mut self.entry));
        let pointer = self.m.pointer(value::STORAGE_PUSH_CONSTANT, uint);
        let (member, row, column) = (
            self.m.int_constant(2),
            self.m.int_constant(slot as i32 / 4),
            self.m.int_constant(slot as i32 % 4),
        );
        let push = self.push;
        let base_pointer = self.compute(op::ACCESS_CHAIN, pointer, &[push, member, row, column]);
        let base = self.compute(op::LOAD, uint, &[base_pointer]);
        let (member, component) = (
            self.m.int_constant(VERTEX_FLAGS_MEMBER),
            self.m.int_constant(VERTEX_FLAGS_COMPONENT),
        );
        let flags_pointer = self.compute(op::ACCESS_CHAIN, pointer, &[push, member, component]);
        let flags = self.compute(op::LOAD, uint, &[flags_pointer]);
        let cache_bit = self
            .m
            .uint_constant(1 << (SLOTS_IN_CACHE_SHIFT + slot as u32));
        let flag = self.compute(op::BITWISE_AND, uint, &[flags, cache_bit]);
        let zero_word = self.m.uint_constant(0);
        let in_cache = self.compute(op::I_NOT_EQUAL, boolean, &[flag, zero_word]);
        self.entry = std::mem::replace(&mut self.body, body);
        self.slot_bases[slot] = Some((in_cache, base));
        (in_cache, base)
    }

    fn vertex_fetch(&mut self, fetch: Fetch) -> Result<(), String> {
        self.vertex_fetch_batch(&[fetch])
    }

    /// Emits one or more consecutive vertex fetches sharing the same vertex slot under a
    /// single coherent `in_cache` branch, deduplicating index calculation and cutting CFG blocks.
    fn vertex_fetch_batch(&mut self, fetches: &[Fetch]) -> Result<(), String> {
        for &fetch in fetches {
            let notes = &mut self.notes;
            questions::vertex_fetch(fetch, |question| note_once(notes, question));
        }
        if self.stage != Stage::Vertex {
            return Err("vertex fetch in a pixel shader".into());
        }
        let (int, uint, float) = (self.int, self.uint, self.float);
        let zero_word = self.m.uint_constant(0);
        let mut slot_id = None;
        let mut slot_pair = (0, 0);
        // With each: its slot and stride when it takes the vertex's own index
        type Own = Option<(usize, u32)>;
        let mut planned: Vec<(Fetch, usize, [Id; 4], Own)> = Vec::with_capacity(fetches.len());
        for &fetch in fetches {
            if fetch.vertex_exponent_adjust() != 0 {
                return Err("vertex fetch exponent adjust".into());
            }
            let mini = fetch.0.bit(VERTEX_FETCH_MINI_BIT);
            let (constant, stride) = match (mini, self.last_fetch) {
                (true, Some(previous)) => previous,
                _ => (fetch.vertex_constant(), fetch.vertex_stride()),
            };
            self.last_fetch = Some((constant, stride));
            let slot = match self.vertex_slots.iter().position(|&c| c == constant) {
                Some(slot) => slot,
                None if self.vertex_slots.len() < VERTEX_SLOTS => {
                    self.vertex_slots.push(constant);
                    self.vertex_words.push(0);
                    self.vertex_strides.push(stride);
                    self.vertex_range_strides.push(stride);
                    self.vertex_element_words.push(0);
                    self.vertex_slots.len() - 1
                }
                None => return Err("too many vertex buffers".into()),
            };
            let (in_cache, base) = if slot_id == Some(slot) {
                slot_pair
            } else {
                let pair = self.vertex_slot_base(slot);
                slot_id = Some(slot);
                slot_pair = pair;
                pair
            };
            let _ = in_cache;
            // index = floor(R[src].swizzle): the fetch truncates. Fable II's occlusion boxes fetch
            // their bounds at (vertex + 0.5) / 48 before truncating it themselves; rounded, the
            // second half of every box took the next box's bounds and the box folded into its
            // house, which hid it (sectors drawn every other frame pair)
            let index =
                self.load_register_channel(fetch.source_register(), fetch.vertex_source_swizzle());
            let index_value = index;
            let truncated = self.glsl(float, glsl::FLOOR, &[index]);
            let index = self.compute(op::CONVERT_F_TO_U, uint, &[truncated]);
            let stride_const = self.m.uint_constant(stride);
            let scaled = self.compute(op::I_MUL, uint, &[index, stride_const]);
            let offset = self.m.uint_constant(fetch.vertex_offset());
            let first = self.compute(op::I_ADD, uint, &[base, scaled]);
            let first = self.compute(op::I_ADD, uint, &[first, offset]);
            let format_words = match fetch.vertex_format() {
                format::K_32_32_FLOAT => 2,
                format::K_32_32_32_FLOAT => 3,
                format::K_32_32_32_32_FLOAT => 4,
                other => packed_layout(other)
                    .map(|(fields, _)| fields.iter().map(|f| f.0 + 1).max().unwrap_or(1))
                    .unwrap_or(1),
            };
            let used = stride.max(fetch.vertex_offset() + format_words);
            // An index the shader computed (Fable II's roofs add C20.x to the vertex index to read
            // their vertex colours) reaches past the draw's highest index: the whole buffer
            let computed = fetch.source_register() != 0
                || fetch.vertex_source_swizzle() != 0
                || self.index_written;
            if self.position_fetch.is_none() && fetch.vertex_format() != format::K_8_8_8_8 {
                self.position_fetch = Some((slot, fetch.vertex_offset()));
                self.position_format = fetch.vertex_format();
                self.position_signed = fetch.vertex_signed();
                self.position_index_computed = computed;
            }
            if computed || self.vertex_range_strides[slot] != stride {
                self.vertex_range_strides[slot] = 0;
            }
            self.vertex_element_words[slot] = self.vertex_element_words[slot].max(used);
            self.fetch_indices.push(FetchIndex {
                slot,
                value: index_value,
                stride,
                computed,
            });
            let used = if computed { WHOLE_BUFFER } else { used };
            self.vertex_words[slot] = self.vertex_words[slot].max(used);
            let word_count = (format_words as usize).min(4);
            let mut addresses = [zero_word; 4];
            for k in 0..word_count {
                addresses[k] = if k == 0 {
                    first
                } else {
                    let k_const = self.m.uint_constant(k as u32);
                    self.compute(op::I_ADD, uint, &[first, k_const])
                };
            }
            planned.push((
                fetch,
                word_count,
                addresses,
                (!computed).then_some((slot, stride)),
            ));
        }
        // Coherent uniform branch on `in_cache`: loads all words in the batch from only the
        // active SSBO (`vertex_cache` or `vertices`), halving vertex memory bandwidth vs dual loads.
        let in_cache = slot_pair.0;
        let pointer = self.m.pointer(value::STORAGE_UNIFORM, uint);
        let zero = self.m.int_constant(0);
        let (vertices, cache) = (self.vertices, self.vertex_cache);
        let (cache_label, upload_label, merge_label) = (self.m.id(), self.m.id(), self.m.id());
        self.code(
            op::SELECTION_MERGE,
            &[merge_label, value::SELECTION_CONTROL_NONE],
        );
        self.code(
            op::BRANCH_CONDITIONAL,
            &[in_cache, cache_label, upload_label],
        );
        self.label(cache_label);
        let mut cached_all: Vec<[Id; 4]> = Vec::with_capacity(planned.len());
        for &(_, word_count, addresses, _) in &planned {
            let mut words = [zero_word; 4];
            for k in 0..word_count {
                let element = self.compute(op::ACCESS_CHAIN, pointer, &[cache, zero, addresses[k]]);
                words[k] = self.compute(op::LOAD, uint, &[element]);
            }
            cached_all.push(words);
        }
        self.code(op::BRANCH, &[merge_label]);
        self.label(upload_label);
        let mut uploaded_all: Vec<[Id; 4]> = Vec::with_capacity(planned.len());
        for &(_, word_count, addresses, _) in &planned {
            let mut words = [zero_word; 4];
            for k in 0..word_count {
                let element =
                    self.compute(op::ACCESS_CHAIN, pointer, &[vertices, zero, addresses[k]]);
                words[k] = self.compute(op::LOAD, uint, &[element]);
            }
            uploaded_all.push(words);
        }
        self.code(op::BRANCH, &[merge_label]);
        self.label(merge_label);
        let mut fetched_all: Vec<[Id; 4]> = Vec::with_capacity(planned.len());
        for idx in 0..planned.len() {
            let word_count = planned[idx].1;
            let mut words = [zero_word; 4];
            for k in 0..word_count {
                words[k] = self.compute(
                    op::PHI,
                    uint,
                    &[
                        cached_all[idx][k],
                        cache_label,
                        uploaded_all[idx][k],
                        upload_label,
                    ],
                );
            }
            fetched_all.push(words);
        }
        for (idx, &(fetch, _, _, own)) in planned.iter().enumerate() {
            let fetched_words = fetched_all[idx];
            let components: Vec<Id> = match fetch.vertex_format() {
                format::K_32_FLOAT
                | format::K_32_32_FLOAT
                | format::K_32_32_32_FLOAT
                | format::K_32_32_32_32_FLOAT => {
                    let count = match fetch.vertex_format() {
                        format::K_32_FLOAT => 1,
                        format::K_32_32_FLOAT => 2,
                        format::K_32_32_32_FLOAT => 3,
                        _ => 4,
                    };
                    (0..count)
                        .map(|k| {
                            let bits = fetched_words[k as usize];
                            self.compute(op::BITCAST, float, &[bits])
                        })
                        .collect()
                }
                other => {
                    let Some((fields, half)) = packed_layout(other) else {
                        return Err(format!("vertex format {other}"));
                    };
                    let signed = fetch.vertex_signed();
                    let integer = fetch.vertex_integer();
                    let vec2 = self.m.vector(float, 2);
                    let mut unpacked_halves: [Option<Id>; 2] = [None; 2];
                    fields
                        .iter()
                        .map(|&(index, offset, bits)| {
                            let raw = fetched_words[index as usize];
                            if half {
                                // Two half floats per word, component 0 in the low half
                                let pair =
                                    *unpacked_halves[index as usize].get_or_insert_with(|| {
                                        self.glsl(vec2, glsl::UNPACK_HALF_2X16, &[raw])
                                    });
                                return self.component(pair, offset / 16);
                            }
                            let (at, count) = (
                                self.m.int_constant(offset as i32),
                                self.m.int_constant(bits as i32),
                            );
                            let value = if signed {
                                let raw = self.compute(op::BITCAST, int, &[raw]);
                                let field = if bits == 32 {
                                    raw
                                } else {
                                    self.compute(op::BIT_FIELD_S_EXTRACT, int, &[raw, at, count])
                                };
                                self.compute(op::CONVERT_S_TO_F, float, &[field])
                            } else {
                                let field = if bits == 32 {
                                    raw
                                } else {
                                    self.compute(op::BIT_FIELD_U_EXTRACT, uint, &[raw, at, count])
                                };
                                self.compute(op::CONVERT_U_TO_F, float, &[field])
                            };
                            let decoded = if integer {
                                value
                            } else {
                                // Normalized: signed to [-1, 1] by 2^(bits-1) - 1, unsigned to
                                // [0, 1] by 2^bits - 1
                                let range = if signed {
                                    ((1u64 << (bits - 1)) - 1) as f32
                                } else {
                                    ((1u64 << bits) - 1) as f32
                                };
                                let scale = self.fconst(1.0 / range);
                                let scaled = self.compute(op::F_MUL, float, &[value, scale]);
                                let (low, high) = (self.fconst(-1.0), self.fconst(1.0));
                                self.glsl(float, glsl::F_CLAMP, &[scaled, low, high])
                            };
                            if let Some((slot, stride)) = own {
                                self.fetched_fields.insert(
                                    decoded,
                                    crate::vertex_index_reach::FetchedField {
                                        slot,
                                        stride,
                                        word: fetch.vertex_offset() + index,
                                        bit: offset,
                                        bits,
                                        signed,
                                        integer,
                                    },
                                );
                            }
                            decoded
                        })
                        .collect()
                }
            };
            self.write_fetched(fetch, &components)?;
        }
        Ok(())
    }

    /// A texture sample, or with `weights` the bilinear weights of the sample (TEX_GET_WEIGHTS:
    /// fract(coordinate * size - 0.5) in x and y, 0 in z and w)
    /// TEX_GET_GRADIENTS: the screen-space derivatives of the source's first two components,
    /// (d/dx s, d/dy s, d/dx t, d/dy t). Forza Horizon 2's curve shader (ps 7d6239dc) takes
    /// the gradient of its implicit function f from x and y (`R0._xy_ = R0.www`) and divides
    /// f by its length, which fixes x and y; z and w by analogy (unconfirmed)
    fn gradients(&mut self, fetch: Fetch) -> Result<(), String> {
        if self.stage != Stage::Pixel {
            return Err("TEX_GET_GRADIENTS outside a pixel shader".into());
        }
        let reg = fetch.source_register();
        let swizzle = fetch.texture_source_swizzle();
        let (s, t) = (
            self.load_register_channel(reg, swizzle & 3),
            self.load_register_channel(reg, (swizzle >> 2) & 3),
        );
        let float = self.float;
        let components = [
            self.compute(op::DPDX, float, &[s]),
            self.compute(op::DPDY, float, &[s]),
            self.compute(op::DPDX, float, &[t]),
            self.compute(op::DPDY, float, &[t]),
        ];
        self.write_fetched(fetch, &components)
    }

    /// TEX_SET_TEX_LOD: the LOD later fetches with USE_REG_LOD sample at, from the first
    /// selected component of the source register (GoW's soft shadows set it before their
    /// samples inside a predicated clause, where no derivatives exist on the console either)
    fn set_texture_lod(&mut self, fetch: Fetch) -> Result<(), String> {
        let lod =
            self.load_register_channel(fetch.source_register(), fetch.texture_source_swizzle() & 3);
        self.store_texture_lod(lod);
        Ok(())
    }

    fn texture_fetch(&mut self, fetch: Fetch, weights: bool) -> Result<(), String> {
        let notes = &mut self.notes;
        questions::texture_fetch(fetch, |question| note_once(notes, question));
        let vertex = self.stage == Stage::Vertex;
        let constant = fetch.texture_constant();
        if fetch.texture_register_gradients() {
            self.note("texture fetch with USE_REG_GRADIENTS: the set gradients ignored");
        }
        let [mag, min, mip] = fetch.texture_filters();
        // Vulkan does not filter volume slices separately from the other coordinates.
        let exact_sampler = self.sampler_overrides && self.volumes & (1 << constant) == 0;
        let sampler = if exact_sampler && !weights {
            SamplerOverride::from_fetch(fetch)
        } else {
            SamplerOverride::default()
        };
        if !weights {
            if mag == 2 || min == 2 {
                self.note("texture fetch with reserved magnification or minification filter");
            }
            if !exact_sampler && mip != FILTER_FROM_CONSTANT {
                self.note("texture fetch MIP filter override ignored (the fetch constant's used)");
            }
            let anisotropy = fetch.texture_anisotropy();
            if anisotropy == 6 || !exact_sampler && anisotropy != ANISOTROPY_FROM_CONSTANT {
                self.note("texture fetch anisotropy override ignored (the fetch constant's used)");
            }
            if fetch.texture_volume_filters() != [FILTER_FROM_CONSTANT; 2] {
                self.note(
                    "texture fetch volume filter override ignored (the fetch constant's used)",
                );
            }
        }
        let texture = TextureBinding { constant, sampler };
        if vertex && (self.cubes | self.volumes) & (1 << constant) != 0 {
            return Err("cube or 3D texture fetch in a vertex shader".into());
        }
        let unnormalized = fetch.texture_unnormalized();
        if unnormalized && self.cubes & (1 << constant) != 0 {
            return Err("unnormalized cube texture coordinates".into());
        }
        let (sampled_type, image) = match self.samplers.iter().find(|s| s.0 == texture) {
            Some(&(_, _, sampled, image)) => (sampled, image),
            None => {
                // Vertex shaders' textures after the pixel shader's (one set for both)
                let first = if vertex { VERTEX_TEXTURE_FIRST } else { 0 };
                let limit = if vertex {
                    VERTEX_TEXTURES
                } else if self.sampler_overrides {
                    VERTEX_TEXTURE_FIRST
                } else {
                    TEXTURE_BINDINGS
                };
                if self.samplers.len() as u32 >= limit {
                    self.sampler_bindings_full = true;
                    return Err("too many shader texture bindings".into());
                }
                let binding = BINDING_FIRST_TEXTURE + first + self.samplers.len() as u32;
                let dimension = if self.volumes & (1 << constant) != 0 {
                    value::DIM_3D
                } else if self.cubes & (1 << constant) != 0 {
                    value::DIM_CUBE
                } else {
                    value::DIM_2D
                };
                let sampled = self.m.sampled_image(dimension, false);
                let pointer = self.m.pointer(value::STORAGE_UNIFORM_CONSTANT, sampled);
                let variable = self.m.global(pointer, value::STORAGE_UNIFORM_CONSTANT);
                self.m
                    .decorate(variable, value::DECORATION_DESCRIPTOR_SET, &[TEXTURE_SET]);
                self.m
                    .decorate(variable, value::DECORATION_BINDING, &[binding]);
                // Load the read-only UniformConstant sampler once in `entry`.
                let body = std::mem::replace(&mut self.body, std::mem::take(&mut self.entry));
                let image = self.compute(op::LOAD, sampled, &[variable]);
                self.entry = std::mem::replace(&mut self.body, body);
                self.samplers.push((texture, variable, sampled, image));
                (sampled, image)
            }
        };
        let reg = fetch.source_register();
        let swizzle = fetch.texture_source_swizzle();
        let (s, t) = (
            self.load_register_channel(reg, swizzle & 3),
            self.load_register_channel(reg, (swizzle >> 2) & 3),
        );
        let coordinates = if self.cubes & (1 << constant) != 0 {
            let face = self.load_register_channel(reg, (swizzle >> 4) & 3);
            self.cube_direction(s, t, face)
        } else if self.volumes & (1 << constant) != 0 {
            let r = self.load_register_channel(reg, (swizzle >> 4) & 3);
            let vec3 = self.m.vector(self.float, 3);
            self.compute(op::COMPOSITE_CONSTRUCT, vec3, &[s, t, r])
        } else {
            let vec2 = self.m.vector(self.float, 2);
            self.compute(op::COMPOSITE_CONSTRUCT, vec2, &[s, t])
        };
        // Texel offsets (half texels) move the coordinates by offset / size: downsampling
        // and blur filters take their neighbours so (Gears of War's 16-sample downsample).
        // Unnormalized coordinates (in texels; Fable II's 32-bit float luminance reads) are
        // divided by the size, after the offset in texels
        let offsets = fetch.texture_offsets();
        let is_cube = self.cubes & (1 << constant) != 0;
        let coordinates = if (offsets != [0; 3] || unnormalized) && !is_cube {
            let count = if self.volumes & (1 << constant) != 0 {
                3
            } else {
                2
            };
            let fvec = self.m.vector(self.float, count);
            let (_size, inv_size) = self.texture_size(sampled_type, image, count);
            let parts: Vec<Id> = offsets[..count as usize]
                .iter()
                .map(|&o| self.fconst(o as f32 / 2.0))
                .collect();
            let offset = self.m.constant_composite(fvec, &parts);
            if unnormalized {
                let moved = self.compute(op::F_ADD, fvec, &[coordinates, offset]);
                self.compute(op::F_MUL, fvec, &[moved, inv_size])
            } else {
                let delta = self.compute(op::F_MUL, fvec, &[offset, inv_size]);
                self.compute(op::F_ADD, fvec, &[coordinates, delta])
            }
        } else {
            coordinates
        };
        // Legacy point approximation when the descriptor slots cannot hold all samplers
        // or the fetch requires independent 3D slice filters.
        let coordinates =
            if !exact_sampler && mag == FILTER_POINT && min == FILTER_POINT && !is_cube && !weights
            {
                let count = if self.volumes & (1 << constant) != 0 {
                    3
                } else {
                    2
                };
                let fvec = self.m.vector(self.float, count);
                let (size, inv_size) = self.texture_size(sampled_type, image, count);
                let texels = self.compute(op::F_MUL, fvec, &[coordinates, size]);
                let floor = self.glsl(fvec, glsl::FLOOR, &[texels]);
                let halves: Vec<Id> = (0..count).map(|_| self.fconst(0.5)).collect();
                let half = self.m.constant_composite(fvec, &halves);
                let centre = self.compute(op::F_ADD, fvec, &[floor, half]);
                self.compute(op::F_MUL, fvec, &[centre, inv_size])
            } else {
                coordinates
            };
        let vec4 = self.vec4;
        if weights {
            if self.cubes & (1 << constant) != 0 {
                return Err("bilinear weights of a cube texture".into());
            }
            let count = if self.volumes & (1 << constant) != 0 {
                3
            } else {
                2
            };
            let fvec = self.m.vector(self.float, count);
            let (size, _) = self.texture_size(sampled_type, image, count);
            let texels = self.compute(op::F_MUL, fvec, &[coordinates, size]);
            let halves: Vec<Id> = (0..count).map(|_| self.fconst(0.5)).collect();
            let half = self.m.constant_composite(fvec, &halves);
            let centred = self.compute(op::F_SUB, fvec, &[texels, half]);
            let fraction = self.glsl(fvec, glsl::FRACT, &[centred]);
            let zero = self.fconst(0.0);
            let components: Vec<Id> = (0..4)
                .map(|i| {
                    if i < count {
                        self.component(fraction, i)
                    } else {
                        zero
                    }
                })
                .collect();
            return self.write_fetched(fetch, &components);
        }
        // The LOD is the sum of its enabled parts (`instr_fetch_tex_t`): the one computed from
        // the coordinates' derivatives (USE_COMP_LOD; pixel shaders only, vertex shaders have
        // no derivatives: Fable II's vertex textures read the top level), the register's
        // (USE_REG_LOD, set by TEX_SET_TEX_LOD) and the instruction's LOD_BIAS. The shader
        // compiler's output shows the sum: Forza Horizon 2 samples with both the computed and
        // the register LOD where the register holds a literal constant (ps 1920a01a: a
        // tex2Dbias), and with the register alone for explicit levels (ps 0b2292ca).
        let register = fetch.texture_register_lod() && !ignore_register_lod();
        let computed = fetch.texture_computed_lod() && !vertex;
        let float = self.float;
        let mut added = register.then(|| self.load_texture_lod());
        if fetch.texture_lod_bias() != 0 {
            // Units assumed: 4 fraction bits, as D3D9's sampler bias range of +-4 would fit
            // 7 signed bits; the references name the field without its radix
            self.note("texture fetch LOD_BIAS: 1/16 level units assumed");
            let bias = self.fconst(fetch.texture_lod_bias() as f32 / 16.0);
            added = Some(match added {
                Some(lod) => self.compute(op::F_ADD, float, &[lod, bias]),
                None => bias,
            });
        }
        let shader_gain = self.sampler_lod_bias_limit.map(|limit| {
            let (gain, bias) = self.texture_gain_and_lod_bias(constant, limit);
            // Vulkan adds sampler bias to implicit Bias before the combined clamp.
            // An explicit Lod has no Bias operand, so add the clamped sampler bias to Lod.
            added = Some(match added {
                Some(lod) => self.compute(op::F_ADD, float, &[lod, bias]),
                None => bias,
            });
            gain
        });
        let texel = if computed {
            // Under a predicate or jump: all lanes still sample (`when_active`), so the
            // derivatives are defined (with FREY_PREDICATE_BRANCHES they are not)
            if self.active.is_some() {
                self.note("implicit-LOD sample under a predicate: taken by every lane (lane mask)");
            }
            match added {
                Some(bias) => self.compute(
                    op::IMAGE_SAMPLE_IMPLICIT_LOD,
                    vec4,
                    &[image, coordinates, value::IMAGE_OPERANDS_BIAS, bias],
                ),
                None => self.compute(op::IMAGE_SAMPLE_IMPLICIT_LOD, vec4, &[image, coordinates]),
            }
        } else {
            let lod = added.unwrap_or_else(|| self.fconst(0.0));
            self.compute(
                op::IMAGE_SAMPLE_EXPLICIT_LOD,
                vec4,
                &[image, coordinates, value::IMAGE_OPERANDS_LOD, lod],
            )
        };
        // SQ_TEX_3 EXP_ADJUST applies to sampled values, in both stages, before this
        // instruction's destination selects. Descriptor-injected 0 and 1 have identity
        // gains, preserving the swizzle applied by the texture binding paths.
        // TEX_GET_WEIGHTS returned above: coordinate weights are not sampled texels.
        let gain = shader_gain
            .unwrap_or_else(|| self.load_uniform_cached(self.texture_uniform_index(constant)));
        let texel = self.compute(op::F_MUL, vec4, &[texel, gain]);
        // Fast path: identity destination swizzle [0, 1, 2, 3] avoids 4x extract + construct.
        if fetch.dest_swizzle() == 0o3210 {
            return self.write(fetch.dest_register(), 0xF, false, texel);
        }
        // Extract only the channels actually referenced by dest_swizzle.
        let mut extracted: [Option<Id>; 4] = [None; 4];
        let mut values = [0 as Id; 4];
        let mut mask = 0u32;
        let mut swizzle = fetch.dest_swizzle();
        for channel in 0..4 {
            let select = swizzle & 7;
            swizzle >>= 3;
            let value = match select {
                0..=3 => {
                    *extracted[select as usize].get_or_insert_with(|| self.component(texel, select))
                }
                SELECT_ZERO => self.fconst(0.0),
                SELECT_ONE => self.fconst(1.0),
                SELECT_KEEP => {
                    values[channel] = self.fconst(0.0);
                    continue;
                }
                other => return Err(format!("fetch destination select {other}")),
            };
            mask |= 1 << channel;
            values[channel] = value;
        }
        if self.ssa_registers() {
            let dest = fetch.dest_register();
            for channel in 0..4 {
                if mask & (1 << channel) != 0 {
                    self.write_channel(dest, channel, values[channel as usize]);
                }
            }
            return Ok(());
        }
        let vector = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &values);
        self.write(fetch.dest_register(), mask, false, vector)
    }

    /// The top level's size of the sampled image `image` (entry-loaded, of type `sampled_type`)
    /// in its first `count` components as floats: queried once in `entry`, which dominates
    /// every fetch (a shadow filter's 24 offset fetches of one map queried it 24 times)
    fn texture_size(&mut self, sampled_type: Id, image: Id, count: u32) -> (Id, Id) {
        if let Some(&pair) = self.texture_sizes.get(&(image, count)) {
            return pair;
        }
        self.m.enable_image_query();
        let body = std::mem::replace(&mut self.body, std::mem::take(&mut self.entry));
        let image_type = self.m.image_of(sampled_type);
        let plain = self.compute(op::IMAGE, image_type, &[image]);
        let (int, float) = (self.int, self.float);
        let ivec = self.m.vector(int, count);
        let fvec = self.m.vector(float, count);
        let lod = self.m.int_constant(0);
        let size = self.compute(op::IMAGE_QUERY_SIZE_LOD, ivec, &[plain, lod]);
        let size = self.compute(op::CONVERT_S_TO_F, fvec, &[size]);
        let ones: Vec<Id> = (0..count).map(|_| self.fconst(1.0)).collect();
        let one = self.m.constant_composite(fvec, &ones);
        let inv_size = self.compute(op::F_DIV, fvec, &[one, size]);
        self.entry = std::mem::replace(&mut self.body, body);
        self.texture_sizes.insert((image, count), (size, inv_size));
        (size, inv_size)
    }

    /// The direction a cube fetch's (s, t, face) stands for. After CUBEv, shaders scale the
    /// face coordinates by 1 / |2 * major axis| and add 1.5 (NFS MW ps 55b8a730), so s and t
    /// lie in [1, 2]; faces follow CUBEv's ids with the usual cube map orientation (+X: sc =
    /// -z, tc = -y, ...), which Vulkan's cube sampling shares.
    fn cube_direction(&mut self, s: Id, t: Id, face: Id) -> Id {
        let float = self.float;
        let (centre, two) = (self.fconst(1.5), self.fconst(2.0));
        let unit = |builder: &mut Self, v: Id| {
            let centred = builder.compute(op::F_SUB, float, &[v, centre]);
            builder.compute(op::F_MUL, float, &[centred, two])
        };
        let (sc, tc) = (unit(self, s), unit(self, t));
        let negate = |builder: &mut Self, v: Id| builder.compute(op::F_NEGATE, float, &[v]);
        let (nsc, ntc) = (negate(self, sc), negate(self, tc));
        let (one, minus_one) = (self.fconst(1.0), self.fconst(-1.0));
        // Per face id 0..5: (x, y, z)
        let directions = [
            [one, ntc, nsc],
            [minus_one, ntc, sc],
            [sc, one, tc],
            [sc, minus_one, ntc],
            [sc, ntc, one],
            [nsc, ntc, minus_one],
        ];
        let rounded = self.glsl(float, glsl::ROUND_EVEN, &[face]);
        let boolean = self.boolean;
        let mut axes = directions[0];
        for (id, direction) in directions.iter().enumerate().skip(1) {
            let id_value = self.fconst(id as f32);
            let is_face = self.compute(op::F_ORD_EQUAL, boolean, &[rounded, id_value]);
            for axis in 0..3 {
                axes[axis] =
                    self.compute(op::SELECT, float, &[is_face, direction[axis], axes[axis]]);
            }
        }
        let vec3 = self.m.vector(float, 3);
        self.compute(op::COMPOSITE_CONSTRUCT, vec3, &axes)
    }

    // Assembly

    /// Per slot: the computed fetch index read back from the instructions
    /// (`Translated::vertex_computed`), when every fetch of the slot computes its index and
    /// has the same stride (the fetches of a slot may differ in index: Doom 3 reads four
    /// bones' matrices from one buffer). Plain vertex shaders only: patch and tessellated draws start with
    /// other values in R0.
    fn computed_indices(&self) -> Vec<Option<ComputedFetch>> {
        use crate::vertex_index_reach::Definitions;
        let mut found = vec![None; self.vertex_slots.len()];
        let plain = self.stage == Stage::Vertex
            && !self.tessellated()
            && self.patch & (PATCH_QUAD | PATCH_ON) == 0;
        if !plain || !self.fetch_indices.iter().any(|fetch| fetch.computed) {
            return found;
        }
        let mut definitions = Definitions {
            index_register: self.initial[0],
            glsl: self.m.glsl_import(),
            fetched: self.fetched_fields.clone(),
            ..Definitions::default()
        };
        for (opcode, words) in self.entry.iter().chain(&self.body) {
            if crate::vertex_index_reach::READ_OPCODES.contains(opcode) && words.len() >= 2 {
                definitions.instructions.insert(words[1], (*opcode, words));
            }
        }
        definitions.literals.extend(self.m.float_constants());
        for (id, constituents) in self.m.composite_constants() {
            definitions.composites.insert(id, constituents.to_vec());
        }
        for (vector, id) in self.loaded_constants.iter().enumerate() {
            if let (Some(id), true) = (id, (vector as u32) < STAGE_CONSTANTS) {
                definitions.constants.insert(*id, vector as u32);
            }
        }
        for (slot, place) in found.iter_mut().enumerate() {
            let mut fetches = self.fetch_indices.iter().filter(|fetch| fetch.slot == slot);
            let Some(first) = fetches.next() else {
                continue;
            };
            let mut values = vec![first.value];
            let mut alike = true;
            for other in fetches {
                alike &= other.stride == first.stride && other.computed;
                if !values.contains(&other.value) {
                    values.push(other.value);
                }
            }
            if !first.computed || !alike || first.stride == 0 {
                continue;
            }
            let indices: Option<Vec<_>> = values
                .iter()
                .map(|&value| definitions.scalar(value))
                .collect();
            *place = indices.map(|indices| ComputedFetch {
                fields: {
                    let mut fields = Vec::new();
                    for index in &indices {
                        index.fields(&mut fields);
                    }
                    fields
                },
                indices,
                stride: first.stride,
                words: self.vertex_element_words[slot],
            });
        }
        found
    }

    fn finish(mut self) -> Translated {
        let tessellated = self.tessellated();
        let vertex_computed = self.computed_indices();
        let (void, vec4, float) = (self.void, self.vec4, self.float);
        let function_type = self.m.function_type(void);
        let register_array = self.m.array(vec4, REGISTERS);
        let registers_pointer = self.m.pointer(value::STORAGE_FUNCTION, register_array);
        let vec4_pointer = self.m.pointer(value::STORAGE_FUNCTION, vec4);
        let float_pointer = self.m.pointer(value::STORAGE_FUNCTION, float);
        let boolean = self.boolean;
        let bool_pointer = self.m.pointer(value::STORAGE_FUNCTION, boolean);
        let main = self.main;
        self.declare_entry_point();
        // Constants used by the prologue and epilogue must exist before the function
        let zero4 = [0.0f32; 4].map(|v| self.m.float_constant(v));
        let one = self.m.float_constant(1.0);
        let zero = zero4[0];
        let body = std::mem::take(&mut self.body);
        self.block_values.clear();
        // Emit epilogue before prologue so `self.initial` also records any debug register
        // reads (FREY_PS_SHOW / FREY_VS_CAPTURE) before prologue prunes unused register zeros.
        self.epilogue();
        let epilogue = std::mem::take(&mut self.body);
        // Every eM write is made now (the epilogue's position capture among them): the records
        // each vertex writes are known
        if self.memexport_per_vertex != 0 {
            self.m
                .define_uint_constant(self.memexport_per_vertex, self.memexport_records);
        }
        self.prologue(zero, one);
        let prologue = std::mem::take(&mut self.body);
        let predicate = self.predicate;
        let (address, skip, int) = (self.address, self.skip, self.int);
        let int_pointer = self.m.pointer(value::STORAGE_FUNCTION, int);
        let texture_lod = self.texture_lod;
        let (registers, previous, raw_position, raw_point_size) = (
            self.registers,
            self.previous,
            self.raw_position,
            self.raw_point_size,
        );
        let show_snapshot = self.show_snapshot;
        let entry = std::mem::take(&mut self.entry);
        let entry_label = self.entry_label;
        let loop_counters = std::mem::take(&mut self.loop_counters);
        let jump_loop_lanes = std::mem::take(&mut self.jump_loop_lanes);
        let has_loops = !loop_counters.is_empty() || !jump_loop_lanes.is_empty();
        let needs_raw_position = self.stage == Stage::Vertex;
        let needs_raw_point_size = self.writes_point_size
            || self.stage_interface.frag_depth.is_some()
            || self.depth_export_dropped;
        let needs_show_snapshot = self.show_snapshot_taken;
        let mut m = self.m;
        m.code(
            op::FUNCTION,
            &[void, main, value::FUNCTION_CONTROL_NONE, function_type],
        );
        m.code(op::LABEL, &[entry_label]);
        m.code(
            op::VARIABLE,
            &[registers_pointer, registers, value::STORAGE_FUNCTION],
        );
        if has_loops {
            m.code(
                op::VARIABLE,
                &[float_pointer, previous, value::STORAGE_FUNCTION],
            );
            m.code(
                op::VARIABLE,
                &[float_pointer, texture_lod, value::STORAGE_FUNCTION],
            );
            m.code(
                op::VARIABLE,
                &[bool_pointer, predicate, value::STORAGE_FUNCTION],
            );
            m.code(
                op::VARIABLE,
                &[int_pointer, address, value::STORAGE_FUNCTION],
            );
            m.code(op::VARIABLE, &[int_pointer, skip, value::STORAGE_FUNCTION]);
        }
        if needs_raw_position {
            m.code(
                op::VARIABLE,
                &[vec4_pointer, raw_position, value::STORAGE_FUNCTION],
            );
        }
        if needs_raw_point_size {
            m.code(
                op::VARIABLE,
                &[vec4_pointer, raw_point_size, value::STORAGE_FUNCTION],
            );
        }
        if needs_show_snapshot {
            m.code(
                op::VARIABLE,
                &[vec4_pointer, show_snapshot, value::STORAGE_FUNCTION],
            );
        }
        for counter in loop_counters {
            m.code(
                op::VARIABLE,
                &[int_pointer, counter, value::STORAGE_FUNCTION],
            );
        }
        for lane in jump_loop_lanes {
            m.code(op::VARIABLE, &[bool_pointer, lane, value::STORAGE_FUNCTION]);
        }
        let mut function = prologue;
        function.extend(entry);
        function.extend(body);
        function.extend(epilogue);
        let mut no_contraction = std::mem::take(&mut self.no_contraction);
        for (opcode, operands) in remove_unused(function) {
            if operands.len() >= 2 && no_contraction.remove(&operands[1]) {
                m.decorate(operands[1], value::DECORATION_NO_CONTRACTION, &[]);
            }
            m.code(opcode, &operands);
        }
        m.code(op::RETURN, &[]);
        m.code(op::FUNCTION_END, &[]);
        let mut texture_mask = 0;
        let texture_bindings: Vec<_> = self.samplers.iter().map(|s| s.0).collect();
        let textures = texture_bindings
            .iter()
            .map(|texture| texture.constant)
            .filter(|&constant| {
                let bit = 1 << constant;
                let first = texture_mask & bit == 0;
                texture_mask |= bit;
                first
            })
            .collect();
        Translated {
            spirv: m.finish(),
            vertex_slots: self.vertex_slots,
            vertex_words: self.vertex_words,
            vertex_strides: self.vertex_strides,
            vertex_range_strides: self.vertex_range_strides,
            vertex_computed,
            position_fetch: self.position_fetch,
            position_format: self.position_format,
            position_signed: self.position_signed,
            position_index_computed: self.position_index_computed,
            textures,
            texture_bindings,
            texture_mask,
            memexport: self.memexport,
            memexport_records: self.memexport_records,
            tessellated,
            interpolants: self.interpolants_written,
            colors: self.colors_written,
            constants: self.constants_read,
            constants_used: self.constants_used,
            constant_runs: constant_runs(&self.constants_used),
            notes: self.notes,
        }
    }

    /// Notes something the translation leaves out (`Translated::notes`), once a shader
    fn note(&mut self, what: &'static str) {
        note_once(&mut self.notes, what);
    }

    /// Registers start at 0; VS R0.x = vertex index, PS R(n) = interpolant n; position (0,0,0,1).
    fn prologue(&mut self, zero: Id, one: Id) {
        let has_loops = !self.loop_counters.is_empty() || !self.jump_loop_lanes.is_empty();
        if has_loops {
            let false_value = self.m.bool_constant(false);
            self.code(op::STORE, &[self.predicate, false_value]);
            let zero_address = self.m.int_constant(0);
            self.code(op::STORE, &[self.address, zero_address]);
            self.code(op::STORE, &[self.skip, zero_address]);
            self.code(op::STORE, &[self.previous, zero]);
            self.code(op::STORE, &[self.texture_lod, zero]);
        }
        let vec4 = self.vec4;
        let zeros = self.vconst([0.0; 4]);
        let init_all = register_array() || has_loops;
        for register in 0..REGISTERS {
            if init_all
                || (self.initial[register as usize].is_some()
                    && self.prologue_initializes(register))
            {
                let pointer = self.register_pointer(register);
                self.code(op::STORE, &[pointer, zeros]);
            }
        }
        // Outputs start at 0: exports may write only some components (GoW's depth pass vertex
        // shader c71c98ec writes export0.xy__, its pixel shader reads all four), and an output
        // component never written is undefined in Vulkan — 0 on Qualcomm's driver and
        // MoltenVK, other varyings' data on Turnip (the alpha test then discarded every pixel:
        // no depth, black frames)
        for output in self
            .stage_interface
            .outputs
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>()
        {
            self.code(op::STORE, &[output, zeros]);
        }
        if self.stage == Stage::Vertex {
            let origin = self.vconst([0.0, 0.0, 0.0, 1.0]);
            self.code(op::STORE, &[self.raw_position, origin]);
        }
        match self.stage {
            Stage::Vertex => {
                let int = self.int;
                let float = self.float;
                let index = self.compute(op::LOAD, int, &[self.stage_interface.vertex_index]);
                if self.tessellated() {
                    // R0 = (patch number, u, v, 0): the cell's number and the tessellation
                    // coordinate (`crate::tessellation`)
                    let uint = self.uint;
                    let cell = self.compute(op::LOAD, uint, &[self.stage_interface.patch_cell]);
                    let shift = self.m.uint_constant(crate::tessellation::CELL_SEGMENT_BITS);
                    let patch = self.compute(op::SHIFT_RIGHT_LOGICAL, uint, &[cell, shift]);
                    let patch = self.compute(op::CONVERT_U_TO_F, float, &[patch]);
                    let vec3 = self.m.vector(float, 3);
                    let coord = self.compute(op::LOAD, vec3, &[self.stage_interface.tess_coord]);
                    let u = self.component(coord, 0);
                    let v = self.component(coord, 1);
                    let r0 = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[patch, u, v, zero]);
                    let pointer = self.register_pointer(0);
                    self.code(op::STORE, &[pointer, r0]);
                    let r1 = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[zero, zero, zero, zero]);
                    let pointer = self.register_pointer(1);
                    self.code(op::STORE, &[pointer, r1]);
                } else if self.patch & PATCH_QUAD != 0 {
                    // `quad_patch_vertex`: (u, v) = (i, j) / S
                    let field = |builder: &mut Self, shift: u32, bits: u32| {
                        let shift = builder.m.int_constant(shift as i32);
                        let mask = builder.m.int_constant((1 << bits) - 1);
                        let shifted =
                            builder.compute(op::SHIFT_RIGHT_LOGICAL, int, &[index, shift]);
                        builder.compute(op::BITWISE_AND, int, &[shifted, mask])
                    };
                    let i = field(self, 0, PATCH_GRID_BITS);
                    let j = field(self, PATCH_GRID_BITS, PATCH_GRID_BITS);
                    let segments = field(self, 2 * PATCH_GRID_BITS, PATCH_SEGMENT_BITS);
                    let shift = self
                        .m
                        .int_constant((2 * PATCH_GRID_BITS + PATCH_SEGMENT_BITS) as i32);
                    let patch = self.compute(op::SHIFT_RIGHT_LOGICAL, int, &[index, shift]);
                    let patch = self.compute(op::CONVERT_S_TO_F, float, &[patch]);
                    let segments = self.compute(op::CONVERT_S_TO_F, float, &[segments]);
                    let segments = self.compute(op::F_ADD, float, &[segments, one]);
                    let i = self.compute(op::CONVERT_S_TO_F, float, &[i]);
                    let j = self.compute(op::CONVERT_S_TO_F, float, &[j]);
                    let u = self.compute(op::F_DIV, float, &[i, segments]);
                    let v = self.compute(op::F_DIV, float, &[j, segments]);
                    let r0 = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[patch, u, v, zero]);
                    let pointer = self.register_pointer(0);
                    self.code(op::STORE, &[pointer, r0]);
                    let r1 = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[zero, zero, zero, zero]);
                    let pointer = self.register_pointer(1);
                    self.code(op::STORE, &[pointer, r1]);
                } else if self.patch & PATCH_ON != 0 {
                    // Corner k of patch p (vertex 3p + k): see `ControlConstants::patch`
                    let three = self.m.int_constant(3);
                    let patch = self.compute(op::S_DIV, int, &[index, three]);
                    let corner = self.compute(op::S_MOD, int, &[index, three]);
                    let patch = self.compute(op::CONVERT_S_TO_F, float, &[patch]);
                    let corner_f = self.compute(op::CONVERT_S_TO_F, float, &[corner]);
                    let order = PATCH_ORDERS[((self.patch >> PATCH_ORDER_SHIFT) & 7) as usize % 6];
                    let boolean = self.boolean;
                    // Axis a is 1 for the corner k with order[k] == a
                    let axes: Vec<Id> = (0..3)
                        .map(|axis| {
                            let k = order.iter().position(|&a| a == axis).unwrap_or(0) as i32;
                            let k = self.m.int_constant(k);
                            let is = self.compute(op::I_EQUAL, boolean, &[corner, k]);
                            self.compute(op::SELECT, float, &[is, one, zero])
                        })
                        .collect();
                    let r0 = self.compute(
                        op::COMPOSITE_CONSTRUCT,
                        vec4,
                        &[patch, axes[0], axes[1], axes[2]],
                    );
                    let pointer = self.register_pointer(0);
                    self.code(op::STORE, &[pointer, r0]);
                    let r1x = if self.patch & PATCH_R1_ZERO != 0 {
                        zero
                    } else {
                        corner_f
                    };
                    let r1 = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[r1x, zero, zero, zero]);
                    let pointer = self.register_pointer(1);
                    self.code(op::STORE, &[pointer, r1]);
                } else {
                    let index = self.compute(op::CONVERT_S_TO_F, float, &[index]);
                    let r0 =
                        self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[index, zero, zero, zero]);
                    let pointer = self.register_pointer(0);
                    self.code(op::STORE, &[pointer, r0]);
                }
            }
            Stage::Pixel => {
                // Debugging (env FREY_PS_SWAP=a,b with FREY_PS_SHOW_HASH): swap two inputs
                static PS_SWAP: std::sync::OnceLock<Option<(u32, u32)>> =
                    std::sync::OnceLock::new();
                let swap = (*PS_SWAP.get_or_init(|| {
                    let text = std::env::var("FREY_PS_SWAP").ok()?;
                    let (a, b) = text.split_once(',')?;
                    Some((a.parse().ok()?, b.parse().ok()?))
                }))
                .filter(|_| SHOW_THIS.with(|show| show.get()));
                for i in 0..self.stage_interface.inputs.len() {
                    let (location, variable) = self.stage_interface.inputs[i];
                    let value = self.compute(op::LOAD, vec4, &[variable]);
                    let location = match swap {
                        Some((a, b)) if location == a => b,
                        Some((a, b)) if location == b => a,
                        _ => location,
                    };
                    let pointer = self.register_pointer(location);
                    self.code(op::STORE, &[pointer, value]);
                }
                if self.param_gen != 0 {
                    let value = self.param_gen_value();
                    let pointer = self.register_pointer((self.param_gen & 0xFF) - 1);
                    self.code(op::STORE, &[pointer, value]);
                }
            }
        }
    }

    /// PARAM_GEN packs the window position and point sprite coordinates into a pixel
    /// register. X is negative for back faces. On point primitives Z/W are normalized
    /// S/T across the point, as in ATI R400 Sequencer Specification §19.2. Vulkan's
    /// PointCoord is defined only for points, so only the point variant declares it.
    fn param_gen_value(&mut self) -> Id {
        let (float, boolean, vec4) = (self.float, self.boolean, self.vec4);
        let inputs = self
            .stage_interface
            .param_gen_inputs
            .expect("declared before the entry point");
        let position = self.compute(op::LOAD, vec4, &[inputs.position]);
        let front = self.compute(op::LOAD, boolean, &[inputs.facing]);
        // Vulkan's fragment coordinates are pixel centres at +0.5; Direct3D's at whole numbers
        let shift = if self.param_gen & PARAM_GEN_OPENGL_CENTER != 0 {
            0.0
        } else {
            0.5
        };
        let shift = self.fconst(shift);
        let x = self.component(position, 0);
        let y = self.component(position, 1);
        let x = self.compute(op::F_SUB, float, &[x, shift]);
        let y = self.compute(op::F_SUB, float, &[y, shift]);
        let negative = self.compute(op::F_NEGATE, float, &[x]);
        let x = self.compute(op::SELECT, float, &[front, x, negative]);
        let [s, t] = if let Some(point) = inputs.point {
            let vec2 = self.m.vector(float, 2);
            let point = self.compute(op::LOAD, vec2, &[point]);
            [self.component(point, 0), self.component(point, 1)]
        } else {
            [self.fconst(0.0); 2]
        };
        self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[x, y, s, t])
    }

    /// Debugging (env FREY_PS_SHOW=r<n> or c<n>, FREY_PS_SHOW_SCALE, default 1/16,
    /// FREY_PS_SHOW_HASH=<hash prefix>): that pixel shader writes that register or constant, scaled, as color 0 (alpha 1), to see
    /// which term of a shader's result is off.
    /// Debugging (`FREY_PS_SHOW_AT=<instruction address>`): keeps the shown register or
    /// constant as it is after that instruction (where it runs), for `show_register`
    fn show_snapshot_after(&mut self, address: u32) {
        let at = ps_show_at();
        if self.stage != Stage::Pixel || at != Some(address) || !SHOW_THIS.with(|show| show.get()) {
            return;
        }
        let Some(value) = self.shown_value() else {
            return;
        };
        self.code(op::STORE, &[self.show_snapshot, value]);
        self.show_snapshot_taken = true;
    }

    /// Debugging (`FREY_PS_TRACE`): the trace buffer and gl_FragCoord, in the shader FREY_PS_SHOW_HASH
    /// names
    /// Pixel shaders (`input_vec4` the input vec4 pointer type): FREY_PS_TRACE=<x>,<y> traces
    /// that pixel; vertex shaders: FREY_VS_TRACE=<first vertex>,<count> those vertices. Only the
    /// shader FREY_PS_SHOW_HASH names
    fn declare_trace(&mut self, input_vec4: Id) {
        static PS_TRACE: std::sync::OnceLock<Option<[u32; 2]>> = std::sync::OnceLock::new();
        static VS_TRACE: std::sync::OnceLock<Option<[u32; 2]>> = std::sync::OnceLock::new();
        let parse_pair = |name: &str| {
            let text = std::env::var(name).ok()?;
            let (a, b) = text.split_once(',')?;
            Some([a.trim().parse::<u32>().ok()?, b.trim().parse::<u32>().ok()?])
        };
        let wanted = match self.stage {
            Stage::Pixel => *PS_TRACE.get_or_init(|| parse_pair("FREY_PS_TRACE")),
            Stage::Vertex => *VS_TRACE.get_or_init(|| parse_pair("FREY_VS_TRACE")),
        };
        let Some(wanted) = wanted.filter(|_| SHOW_THIS.with(|show| show.get())) else {
            return;
        };
        let runtime = self.m.runtime_array(self.uint);
        self.m
            .decorate(runtime, value::DECORATION_ARRAY_STRIDE, &[4]);
        let block = self.m.structure(&[runtime]);
        self.m.decorate(block, value::DECORATION_BUFFER_BLOCK, &[]);
        self.m
            .member_decorate(block, 0, value::DECORATION_OFFSET, &[0]);
        let pointer = self.m.pointer(value::STORAGE_UNIFORM, block);
        let buffer = self.m.global(pointer, value::STORAGE_UNIFORM);
        self.m
            .decorate(buffer, value::DECORATION_DESCRIPTOR_SET, &[0]);
        self.m
            .decorate(buffer, value::DECORATION_BINDING, &[BINDING_TRACE]);
        let coord = (self.stage == Stage::Pixel).then(|| {
            let coord = self.m.global(input_vec4, value::STORAGE_INPUT);
            self.m.decorate(
                coord,
                value::DECORATION_BUILT_IN,
                &[value::BUILT_IN_FRAG_COORD],
            );
            self.stage_interface.record_variable(coord);
            coord
        });
        self.trace = Some(Trace {
            buffer,
            coord,
            wanted,
        });
    }

    /// Whether this invocation is traced (`declare_trace`), and its invocation word
    fn traced_here(&mut self, trace: Trace) -> (Id, Id) {
        let (uint, int, boolean, vec4) = (self.uint, self.int, self.boolean, self.vec4);
        let [a, b] = trace.wanted;
        match trace.coord {
            Some(coord) => {
                let position = self.compute(op::LOAD, vec4, &[coord]);
                let (px, py) = (self.component(position, 0), self.component(position, 1));
                let (wx, wy) = (self.fconst(a as f32 + 0.5), self.fconst(b as f32 + 0.5));
                let at_x = self.compute(op::F_ORD_EQUAL, boolean, &[px, wx]);
                let at_y = self.compute(op::F_ORD_EQUAL, boolean, &[py, wy]);
                (
                    self.compute(op::LOGICAL_AND, boolean, &[at_x, at_y]),
                    self.m.uint_constant(0),
                )
            }
            None => {
                let vertex = self.compute(op::LOAD, int, &[self.stage_interface.vertex_index]);
                let (first, end) = (
                    self.m.int_constant(a as i32),
                    self.m.int_constant(a.saturating_add(b) as i32),
                );
                let above = self.compute(op::S_GREATER_THAN_EQUAL, boolean, &[vertex, first]);
                let below = self.compute(op::S_LESS_THAN, boolean, &[vertex, end]);
                let inside = self.compute(op::LOGICAL_AND, boolean, &[above, below]);
                (inside, self.compute(op::BITCAST, uint, &[vertex]))
            }
        }
    }

    /// Debugging (`FREY_PS_TRACE`): at the traced pixel, records the registers the instruction in
    /// `slot` (a fetch or an ALU instruction at `address`) wrote
    fn trace_after(&mut self, address: u32, slot: Slot, fetch: bool) {
        let Some(trace) = self.trace else { return };
        // (header register, value variable or register)
        let mut written: Vec<(u32, Option<Id>, u32)> = Vec::new();
        // FREY_VS_TRACE_EXPORTS: only the exports (position, interpolants) of each vertex
        static VS_TRACE_EXPORTS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let exports_only = self.stage == Stage::Vertex
            && *VS_TRACE_EXPORTS
                .get_or_init(|| std::env::var_os("FREY_VS_TRACE_EXPORTS").is_some());
        if exports_only && (fetch || !Alu(slot).export()) {
            return;
        }
        if fetch {
            written.push((
                Fetch(slot).dest_register(),
                None,
                Fetch(slot).dest_register(),
            ));
        } else {
            let alu = Alu(slot);
            if alu.export() {
                // Vertex exports: the position (62) and interpolants as written
                let dest = alu.vector_dest();
                let variable = match dest {
                    62 => Some(self.raw_position),
                    n if (n as usize) < self.stage_interface.outputs.len()
                        && self.stage == Stage::Vertex =>
                    {
                        self.stage_interface.outputs[n as usize]
                    }
                    _ => None,
                };
                if let Some(variable) = variable {
                    written.push((TRACE_EXPORT + dest, Some(variable), 0));
                }
            } else {
                if alu.vector_write_mask() != 0 {
                    written.push((alu.vector_dest(), None, alu.vector_dest()));
                }
                if alu.scalar_write_mask() != 0 && alu.scalar_dest() != alu.vector_dest()
                    || (alu.scalar_write_mask() != 0 && alu.vector_write_mask() == 0)
                {
                    written.push((alu.scalar_dest(), None, alu.scalar_dest()));
                }
            }
        }
        if written.is_empty() {
            return;
        }
        let (uint, vec4) = (self.uint, self.vec4);
        let (here, invocation) = self.traced_here(trace);
        let (then, merge) = (self.m.id(), self.m.id());
        self.code(op::SELECTION_MERGE, &[merge, value::SELECTION_CONTROL_NONE]);
        self.code(op::BRANCH_CONDITIONAL, &[here, then, merge]);
        self.label(then);
        let element = self.m.pointer(value::STORAGE_UNIFORM, uint);
        let zero = self.m.int_constant(0);
        let words = self
            .m
            .uint_constant(TRACE_RECORD_WORDS * written.len() as u32);
        let count = self.compute(op::ACCESS_CHAIN, element, &[trace.buffer, zero, zero]);
        let (device_scope, relaxed) = (self.m.uint_constant(1), self.m.uint_constant(0));
        let first = self.compute(
            op::ATOMIC_I_ADD,
            uint,
            &[count, device_scope, relaxed, words],
        );
        let uvec4 = self.m.vector(uint, 4);
        for (index, &(header, variable, register)) in written.iter().enumerate() {
            let value = match variable {
                Some(variable) => self.compute(op::LOAD, vec4, &[variable]),
                None => self.load_register(register),
            };
            let bits = self.compute(op::BITCAST, uvec4, &[value]);
            let header = self.m.uint_constant(address << 8 | header);
            let record: Vec<Id> = [header, invocation]
                .into_iter()
                .chain((0..4).map(|k| self.compute(op::COMPOSITE_EXTRACT, uint, &[bits, k])))
                .collect();
            for (k, word) in record.into_iter().enumerate() {
                // Word 0 is the count: records from 1, within the buffer
                let offset = self
                    .m
                    .uint_constant(1 + index as u32 * TRACE_RECORD_WORDS + k as u32);
                let at = self.compute(op::I_ADD, uint, &[first, offset]);
                let limit = self.m.uint_constant(TRACE_WORDS - 1);
                let at = self.glsl(uint, glsl::U_MIN, &[at, limit]);
                let pointer = self.compute(op::ACCESS_CHAIN, element, &[trace.buffer, zero, at]);
                self.code(op::STORE, &[pointer, word]);
            }
        }
        self.code(op::BRANCH, &[merge]);
        self.label(merge);
    }

    /// The register (r<n>), constant (c<n>) or interpolant (i<n>) FREY_PS_SHOW names, now
    fn shown_value(&mut self) -> Option<Id> {
        static PS_SHOW: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let what = PS_SHOW
            .get_or_init(|| std::env::var("FREY_PS_SHOW").ok())
            .as_deref()?;
        let name = what.split_once('.').map_or(what, |(name, _)| name);
        let index = name.get(1..)?.parse::<u32>().ok()?;
        Some(if what.starts_with('c') {
            self.load_constant(index)
        } else if what.starts_with('i') {
            let variable = self
                .stage_interface
                .inputs
                .iter()
                .find(|(location, _)| *location == index)
                .map(|i| i.1)?;
            let vec4 = self.vec4;
            self.compute(op::LOAD, vec4, &[variable])
        } else {
            self.load_register(index)
        })
    }

    fn show_register(&mut self) {
        static PS_SHOW: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let Some(what) = PS_SHOW
            .get_or_init(|| std::env::var("FREY_PS_SHOW").ok())
            .as_deref()
        else {
            return;
        };
        if !SHOW_THIS.with(|show| show.get()) {
            return;
        }
        if self.colors_written & 1 == 0 {
            return;
        }
        // r<n>.<x|y|z|w> shows one component in all three channels
        let (name, component) = match what.split_once('.') {
            Some((name, c)) => (name, "xyzw".find(c).map(|i| i as u32)),
            None => (what, None),
        };
        let _ = name;
        static PS_SHOW_SCALE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let scale: f32 = *PS_SHOW_SCALE.get_or_init(|| {
            std::env::var("FREY_PS_SHOW_SCALE")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(1.0 / 16.0)
        });
        // As it was after FREY_PS_SHOW_AT's instruction, or at the end
        let value = if self.show_snapshot_taken {
            let vec4 = self.vec4;
            self.compute(op::LOAD, vec4, &[self.show_snapshot])
        } else {
            let Some(value) = self.shown_value() else {
                return;
            };
            value
        };
        let (vec4, float, uint) = (self.vec4, self.float, self.uint);
        let one = self.fconst(1.0);
        // FREY_PS_SHOW_BITS=1: one component's 32 bits, a byte a channel from the top (exact
        // where the 8-bit target rounds values): bits = round(r·255) << 24 | g … | a
        static PS_SHOW_BITS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *PS_SHOW_BITS.get_or_init(|| std::env::var("FREY_PS_SHOW_BITS").is_ok_and(|v| v == "1"))
        {
            let single = self.component(value, component.unwrap_or(0));
            let bits = self.compute(op::BITCAST, uint, &[single]);
            let mask = self.m.uint_constant(0xFF);
            let to_255 = self.fconst(1.0 / 255.0);
            let bytes: Vec<Id> = [24u32, 16, 8, 0]
                .iter()
                .map(|&shift| {
                    let shift = self.m.uint_constant(shift);
                    let shifted = self.compute(op::SHIFT_RIGHT_LOGICAL, uint, &[bits, shift]);
                    let byte = self.compute(op::BITWISE_AND, uint, &[shifted, mask]);
                    let byte = self.compute(op::CONVERT_U_TO_F, float, &[byte]);
                    self.compute(op::F_MUL, float, &[byte, to_255])
                })
                .collect();
            let color = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &bytes);
            if let Some(output0) = self.stage_interface.outputs[0] {
                self.code(op::STORE, &[output0, color]);
            }
            return;
        }
        let factor = self.fconst(scale);
        let value = match component {
            Some(c) => {
                let one = self.component(value, c);
                self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[one, one, one, one])
            }
            None => value,
        };
        let scaled = self.compute(op::VECTOR_TIMES_SCALAR, vec4, &[value, factor]);
        let (x, y, z) = (
            self.component(scaled, 0),
            self.component(scaled, 1),
            self.component(scaled, 2),
        );
        let color = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[x, y, z, one]);
        if let Some(output0) = self.stage_interface.outputs[0] {
            self.code(op::STORE, &[output0, color]);
        }
    }

    /// Debugging (`VS_CAPTURE_MARKER`): the raw and clip position as memory-export records
    fn capture_position(&mut self, raw: Id, position: Id) {
        let (int, float, vec4) = (self.int, self.float, self.vec4);
        let marker = self.m.uint_constant(VS_CAPTURE_MARKER);
        let marker = self.compute(op::BITCAST, float, &[marker]);
        let vertex = self.compute(op::LOAD, int, &[self.stage_interface.vertex_index]);
        let vertex = self.compute(op::CONVERT_S_TO_F, float, &[vertex]);
        let zero = self.fconst(0.0);
        let ea = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[marker, vertex, zero, zero]);
        let exported = self
            .memory_export(EXPORT_ADDRESS, 0xF, ea)
            .and_then(|()| self.memory_export(EXPORT_DATA_FIRST, 0xF, raw))
            .and_then(|()| self.memory_export(EXPORT_DATA_FIRST + 1, 0xF, position))
            .and_then(|()| {
                // eM2: the predicate, eM3: R9 (FREY_VS_CAPTURE_REGISTER=<n>)
                let predicate = self.load_predicate();
                let one = self.fconst(1.0);
                let predicate = self.compute(op::SELECT, float, &[predicate, one, zero]);
                let flags = self.compute(
                    op::COMPOSITE_CONSTRUCT,
                    vec4,
                    &[predicate, zero, zero, zero],
                );
                self.memory_export(EXPORT_DATA_FIRST + 2, 0xF, flags)?;
                static VS_CAPTURE_REGISTER: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
                let n = *VS_CAPTURE_REGISTER.get_or_init(|| {
                    std::env::var("FREY_VS_CAPTURE_REGISTER")
                        .ok()
                        .and_then(|t| t.parse().ok())
                        .unwrap_or(9)
                });
                let register = self.load_register(n);
                self.memory_export(EXPORT_DATA_FIRST + 3, 0xF, register)
            });
        if let Err(reason) = exported {
            eprintln!("FREY_VS_CAPTURE: {reason}");
        }
    }

    /// Rounds a screen coordinate in guest subpixels before the window offset is applied.
    fn round_subpixel(&mut self, sub: Id, modes: [Id; 3]) -> Id {
        let (float, boolean) = (self.float, self.boolean);
        let [is_trunc, is_round, is_even] = modes;
        let half = self.fconst(0.5);
        let q_trunc = self.glsl(float, glsl::FLOOR, &[sub]);
        let sub_half = self.compute(op::F_ADD, float, &[sub, half]);
        let q_round = self.glsl(float, glsl::FLOOR, &[sub_half]);
        let q_even = self.glsl(float, glsl::ROUND_EVEN, &[sub]);
        let diff = self.compute(op::F_SUB, float, &[sub, q_even]);
        let abs_diff = self.glsl(float, glsl::F_ABS, &[diff]);
        let is_tie = self.compute(op::F_ORD_EQUAL, boolean, &[abs_diff, half]);
        let odd_tie = self.compute(op::F_ADD, float, &[sub, diff]);
        let q_odd = self.compute(op::SELECT, float, &[is_tie, odd_tie, q_even]);
        let q = self.compute(op::SELECT, float, &[is_even, q_even, q_odd]);
        let q = self.compute(op::SELECT, float, &[is_round, q_round, q]);
        self.compute(op::SELECT, float, &[is_trunc, q_trunc, q])
    }

    /// VS: gl_Position from the raw position and the push-constant transform.
    fn epilogue(&mut self) {
        if self.stage == Stage::Pixel {
            self.show_register();
            // A redundant discard would prevent early depth testing on some GPUs.
            if !self.skip_fixed_alpha_test {
                self.alpha_test();
            }
            self.clamp_float10_outputs();
            if let Some(depth) = self.stage_interface.frag_depth {
                let raw = self.compute(op::LOAD, self.vec4, &[self.raw_point_size]);
                let mut x = self.component(raw, 0);
                // Debugging (env FREY_DEPTH_EXPORT_ONE): every exported depth 1.0
                if depth_export_one() {
                    x = self.fconst(1.0);
                }
                self.code(op::STORE, &[depth, x]);
            }
            return;
        }
        let (float, vec4) = (self.float, self.vec4);
        let raw = self.compute(op::LOAD, vec4, &[self.raw_position]);
        let pointer = self.m.pointer(value::STORAGE_PUSH_CONSTANT, vec4);
        let (member0, member1) = (self.m.int_constant(0), self.m.int_constant(1));
        let push = self.push;
        let xy_pointer = self.compute(op::ACCESS_CHAIN, pointer, &[push, member0]);
        let z_pointer = self.compute(op::ACCESS_CHAIN, pointer, &[push, member1]);
        let xy = self.compute(op::LOAD, vec4, &[xy_pointer]);
        let zt = self.compute(op::LOAD, vec4, &[z_pointer]);
        let w = self.component(raw, 3);
        let zero = self.fconst(0.0);
        let boolean = self.boolean;
        let mut clip = Vec::new();
        for (axis, (scale, offset, as_is)) in [
            ((xy, 0), (xy, 1), (zt, 2)),
            ((xy, 2), (xy, 3), (zt, 2)),
            ((zt, 0), (zt, 1), (zt, 3)),
        ]
        .into_iter()
        .enumerate()
        {
            let value = self.component(raw, axis as u32);
            let scale = self.component(scale.0, scale.1);
            let offset = self.component(offset.0, offset.1);
            // Projected vertices (as_is == 0): clip = value * scale + offset * w directly,
            // avoiding the (value / w) * w round-trip that loses ULP precision on Z (critical
            // for GEQUAL lighting passes against a depth prepass) and NaN/Inf when w is near 0.
            let scaled = self.compute(op::F_MUL, float, &[value, scale]);
            let offset_w = self.compute(op::F_MUL, float, &[offset, w]);
            let projected = self.compute(op::F_ADD, float, &[scaled, offset_w]);
            let as_is = self.component(as_is.0, as_is.1);
            let window_ndc = self.compute(op::F_ADD, float, &[scaled, offset]);
            let window = self.compute(op::F_MUL, float, &[window_ndc, w]);
            let is_window = self.compute(op::F_ORD_NOT_EQUAL, boolean, &[as_is, zero]);
            clip.push(self.compute(op::SELECT, float, &[is_window, window, projected]));
        }
        // Xenos PA_SU_VTX_CNTL converts projected screen X/Y from IEEE float to fixed-point
        // subpixels BEFORE adding PA_SC_WINDOW_OFFSET (AMD Radeon R6xx 3D Register Reference
        // Guide, pp. 47 & 51). Without snapping in unshifted window space first, tiled EDRAM
        // passes with different PA_SC_WINDOW_OFFSET (e.g. wy = 0 vs -256 / -512) land at
        // different float32 exponents in vk::Viewport and round 1/256 px apart, shifting
        // interpolated triangle depth past tight GEQUAL multipass biases (Gears of War armor).
        let uint = self.uint;
        let uvec4 = self.m.vector(uint, 4);
        let uvec4_pointer = self.m.pointer(value::STORAGE_PUSH_CONSTANT, uvec4);
        let (member4, member5, member6) = (
            self.m.int_constant(4),
            self.m.int_constant(5),
            self.m.int_constant(6),
        );
        let prog_pointer = self.compute(op::ACCESS_CHAIN, uvec4_pointer, &[push, member4]);
        let vport_pointer = self.compute(op::ACCESS_CHAIN, pointer, &[push, member5]);
        let su_pointer = self.compute(op::ACCESS_CHAIN, pointer, &[push, member6]);
        let prog = self.compute(op::LOAD, uvec4, &[prog_pointer]);
        let vport = self.compute(op::LOAD, vec4, &[vport_pointer]);
        let su_vtx = self.compute(op::LOAD, vec4, &[su_pointer]);
        let round_mode = self.compute(op::COMPOSITE_EXTRACT, uint, &[prog, 2]);
        let sx_full = self.component(vport, 0);
        let ox_full = self.component(vport, 1);
        let sy_full = self.component(vport, 2);
        let oy_full = self.component(vport, 3);
        let quant_scale = self.component(su_vtx, 0);
        let inv_quant = self.component(su_vtx, 1);
        let inv_sx_abs = self.component(su_vtx, 2);
        let inv_sy = self.component(su_vtx, 3);
        let vport_on = self.compute(op::F_ORD_NOT_EQUAL, boolean, &[sx_full, zero]);
        let w_pos = self.compute(op::F_ORD_GREATER_THAN, boolean, &[w, zero]);
        let one = self.fconst(1.0);
        let guard_limit = self.fconst(GUARD_BAND_LIMIT);
        let safe_w = self.compute(op::SELECT, float, &[w_pos, w, one]);
        let modes = [0, 1, 2].map(|mode| {
            let mode = self.m.uint_constant(mode);
            self.compute(op::I_EQUAL, boolean, &[round_mode, mode])
        });
        let mut snapped_xy = [zero; 2];
        let mut in_guard = self.compute(op::LOGICAL_AND, boolean, &[vport_on, w_pos]);
        for (axis, (scale_full, offset_full, inv_scale)) in
            [(sx_full, ox_full, inv_sx_abs), (sy_full, oy_full, inv_sy)]
                .into_iter()
                .enumerate()
        {
            let val = self.component(raw, axis as u32);
            let ndc_raw = self.compute(op::F_DIV, float, &[val, safe_w]);
            let win_scaled = self.compute(op::F_MUL, float, &[ndc_raw, scale_full]);
            let win = self.compute(op::F_ADD, float, &[win_scaled, offset_full]);
            let abs_win = self.glsl(float, glsl::F_ABS, &[win]);
            let axis_in_guard =
                self.compute(op::F_ORD_LESS_THAN_EQUAL, boolean, &[abs_win, guard_limit]);
            in_guard = self.compute(op::LOGICAL_AND, boolean, &[in_guard, axis_in_guard]);
            let sub = self.compute(op::F_MUL, float, &[win, quant_scale]);
            let q = self.round_subpixel(sub, modes);
            let win_q = self.compute(op::F_MUL, float, &[q, inv_quant]);
            let centered = self.compute(op::F_SUB, float, &[win_q, offset_full]);
            let ndc_q = self.compute(op::F_MUL, float, &[centered, inv_scale]);
            snapped_xy[axis] = self.compute(op::F_MUL, float, &[ndc_q, w]);
        }
        clip[0] = self.compute(op::SELECT, float, &[in_guard, snapped_xy[0], clip[0]]);
        clip[1] = self.compute(op::SELECT, float, &[in_guard, snapped_xy[1], clip[1]]);
        // Polygon offset: the depth moved by the push constant's offset (point vector's Y)
        let member3 = self.m.int_constant(3);
        let offset_pointer = self.compute(op::ACCESS_CHAIN, pointer, &[push, member3]);
        let offset = self.compute(op::LOAD, vec4, &[offset_pointer]);
        let offset = self.component(offset, 1);
        let moved = self.compute(op::F_MUL, float, &[offset, w]);
        let unbiased_z = clip[2];
        clip[2] = self.compute(op::F_ADD, float, &[clip[2], moved]);
        // The guest clips against 0 <= Z <= W before applying polygon offset.
        if let Some(distances) = self.stage_interface.clip_distance {
            let far = self.compute(op::F_SUB, float, &[w, unbiased_z]);
            let float_output = self.m.pointer(value::STORAGE_OUTPUT, float);
            for (index, distance) in [unbiased_z, far].into_iter().enumerate() {
                let index = self.m.int_constant(index as i32);
                let element = self.compute(op::ACCESS_CHAIN, float_output, &[distances, index]);
                self.code(op::STORE, &[element, distance]);
            }
        }
        clip.push(w);
        let position = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &clip);
        self.code(op::STORE, &[self.stage_interface.position, position]);
        if CAPTURE_THIS.with(|capture| capture.get()) {
            self.capture_position(raw, position);
        }
        // Point size (push constant's last vec4: register size, -, min, max): the register's
        // (PA_SU_POINT_SIZE) unless the shader exports its own (oPts, export 63) and the
        // export mode is a sprite one (the renderer then sends max > 0); the export clamped to
        // PA_SU_POINT_MINMAX as diameters. Fable II's occlusion points, drawn at the register's
        // 64 pixels each, took 10 ms of GPU a frame (23 draws of 4096 points).
        let point_pointer = self.compute(op::ACCESS_CHAIN, pointer, &[push, member3]);
        let point = self.compute(op::LOAD, vec4, &[point_pointer]);
        // A sprite mode with no size exported (Fable II's occlusion points: ALLOC Position
        // SIZE 0) clamps a zero size: the smallest point PA_SU_POINT_MINMAX allows
        let register_size = self.component(point, 0);
        let (min, max) = (self.component(point, 2), self.component(point, 3));
        let exported = if self.writes_point_size {
            let raw = self.compute(op::LOAD, vec4, &[self.raw_point_size]);
            self.component(raw, 0)
        } else {
            zero
        };
        let clamped = self.glsl(float, glsl::F_CLAMP, &[exported, min, max]);
        let sprite = self.compute(op::F_ORD_GREATER_THAN, boolean, &[max, zero]);
        let size = self.compute(op::SELECT, float, &[sprite, clamped, register_size]);
        self.code(op::STORE, &[self.stage_interface.point_size, size]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NFS's position + color vertex shader and pass-through pixel shader (FREY_DUMP_SHADERS)
    pub(super) const VERTEX: [u32; 24] = [
        0x30052003, 0x00001200, 0xc4000000, 0x00001005, 0x00001200, 0xc2000000, 0x00001006,
        0x10071200, 0x22000000, 0x30081000, 0x00393a88, 0x00000007, 0x00080000, 0x40263688,
        0x00000300, 0xc80f8000, 0x00000000, 0xc2000000, 0xc80f803e, 0x00000000, 0xc2010100,
        0xc8000000, 0x00000000, 0x02000000,
    ];

    #[test]
    fn vertex_library_reuse_preserves_guest_streams_and_distinguishes_offsets() {
        // Two float4 attributes in one stream, each consumed by an export.
        let mut packed = VERTEX;
        packed[9] &= !(7 << 27);
        packed[10] = (format::K_32_32_32_32_FLOAT << 16) | 0x688;
        packed[11] = 8;
        packed[13] = packed[10];
        packed[14] = (4 << 8) | 8;
        let compile = |words: &[u32]| {
            translate(words, Stage::Vertex, 0, 0, 0, &ControlConstants::default()).unwrap()
        };
        let reference = compile(&packed);
        let mut bound = packed;
        bound[9] |= (7 << 27) | (1 << 20); // prefetch hint, different guest stream
        bound[10] |= 3 << 12; // signed/integer flags do not change float decoding
        bound[13] |= (1 << 30) | (3 << 12); // mini fetch inherits stream and stride
        let actual = compile(&bound);
        assert_eq!(reference.spirv, actual.spirv);
        assert_eq!(reference.vertex_slots, [0]);
        assert_eq!(actual.vertex_slots, [3]);
        bound[14] += 1 << 8;
        assert_ne!(reference.spirv, compile(&bound).spirv);
    }

    pub(super) fn validate(words: &[u32]) {
        let directory = std::env::temp_dir().join(format!("frey-spirv-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        // One file per call: tests validating at once wrote the same file over each other
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let number = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = directory.join(format!("shader-{number}.spv"));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        let Ok(output) = std::process::Command::new("spirv-val").arg(&path).output() else {
            return;
        };
        assert!(
            output.status.success(),
            "spirv-val: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    /// Fable II's downsampling pass (ps d13768d5): no interpolants, R0 from PARAM_GEN, its
    /// |R0.yx| × 4 the unnormalized coordinates of four samples
    pub(super) const FABLE_DOWNSAMPLE: [u32; 36] = [
        0x01545002, 0x00001200, 0xc4000000, 0x00004007, 0x00002200, 0x00000000, 0xc8030002,
        0x006db100, 0xa180ff00, 0x46080041, 0x1f1f5688, 0x00a54000, 0x46081041, 0x1f1f5688,
        0x00254000, 0x46083041, 0x1f1f5688, 0x00214000, 0x46082041, 0x1f1f5688, 0x00a14000,
        0xc80f0002, 0x00000000, 0xe0030200, 0xc80f0001, 0x00000000, 0xe0020100, 0xc80f0000,
        0x00000000, 0xe0010000, 0xc80f8000, 0x00006c00, 0xa100ff00, 0x00000000, 0x00000000,
        0x00000000,
    ];

    /// Whether the module decorates a variable as built-in `built_in` (OpDecorate _ BuiltIn _)
    fn declares_built_in(spirv: &[u32], built_in: u32) -> bool {
        const DECORATE: u32 = 4 << 16 | 71;
        spirv
            .windows(4)
            .any(|w| w[0] == DECORATE && w[2] == value::DECORATION_BUILT_IN && w[3] == built_in)
    }

    #[test]
    fn param_gen_loads_the_pixel_position_into_its_register() {
        let with = ControlConstants {
            param_gen: 1,
            ..ControlConstants::default()
        };
        let translated = translate(&FABLE_DOWNSAMPLE, Stage::Pixel, 0, 0, 0, &with).unwrap();
        validate(&translated.spirv);
        assert!(declares_built_in(
            &translated.spirv,
            value::BUILT_IN_FRAG_COORD
        ));
        assert!(declares_built_in(
            &translated.spirv,
            value::BUILT_IN_FRONT_FACING
        ));
        assert!(!declares_built_in(
            &translated.spirv,
            value::BUILT_IN_POINT_COORD
        ));
        let point = ControlConstants {
            param_gen: with.param_gen | PARAM_GEN_POINT_COORD,
            ..with
        };
        let point = translate(&FABLE_DOWNSAMPLE, Stage::Pixel, 0, 0, 0, &point).unwrap();
        validate(&point.spirv);
        assert!(declares_built_in(&point.spirv, value::BUILT_IN_POINT_COORD));
        let without = translate(
            &FABLE_DOWNSAMPLE,
            Stage::Pixel,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        assert!(!declares_built_in(
            &without.spirv,
            value::BUILT_IN_FRAG_COORD
        ));
    }

    #[test]
    fn param_gen_rejects_registers_outside_the_pixel_register_file() {
        for param_gen in [REGISTERS + 1, 256 | PARAM_GEN_POINT_COORD] {
            let control = ControlConstants {
                param_gen,
                ..ControlConstants::default()
            };
            assert!(matches!(
                translate(&FABLE_DOWNSAMPLE, Stage::Pixel, 0, 0, 0, &control),
                Err(error) if error.contains("PARAM_GEN position register"),
            ));
        }
    }

    fn translate_with_sampler_overrides(
        words: &[u32],
        stage: Stage,
        interpolants: u32,
        volumes: u32,
        cubes: u32,
        control: &ControlConstants,
        instruction_overrides: bool,
    ) -> Result<Translated, String> {
        translate_with_sampler_options(
            words,
            stage,
            interpolants,
            volumes,
            cubes,
            control,
            SamplerOptions {
                instruction_overrides,
                ..SamplerOptions::default()
            },
        )
    }

    // Each executable clause carries at most six sample instructions.
    pub(super) fn sample_program(samples: &[(u32, [u32; 3])]) -> Vec<u32> {
        let clauses = samples.len().div_ceil(6);
        let start = clauses.div_ceil(2);
        let mut words = vec![0; (start + samples.len()) * 3];
        for (i, block) in samples.chunks(6).enumerate() {
            let opcode = if i + 1 == clauses { 2u128 } else { 1 };
            let n = block.len();
            let sequence = (0..n).fold(0u128, |v, i| v | 1 << (i * 2));
            let cf = opcode << 44 | sequence << 16 | (n as u128) << 12 | (start + i * 6) as u128;
            let (i0, i1, i2) = (i / 2 * 3, i / 2 * 3 + 1, i / 2 * 3 + 2);
            if i % 2 == 0 {
                words[i0] |= cf as u32;
                words[i1] |= (cf >> 32) as u32;
            } else {
                words[i1] |= (cf << 16) as u32;
                words[i2] |= (cf >> 16) as u32;
            }
        }
        for (i, &(constant, [mag, min, mip])) in samples.iter().enumerate() {
            let at = (start + i) * 3;
            words[at] = FETCH_TEXTURE | constant << 20;
            // Identity result swizzle, TEX uses the constant's anisotropy and volume filters.
            words[at + 1] =
                0x688 | mag << 12 | min << 14 | mip << 16 | 7 << 18 | 7 << 21 | 3 << 24 | 3 << 26;
        }
        words
    }

    #[test]
    fn shader_sampler_bias_uses_each_sampling_ops_lod_operand() {
        use crate::spirv::value::{IMAGE_OPERANDS_BIAS, IMAGE_OPERANDS_LOD};

        let mut words = sample_program(&[(4, [3, 3, 3])]);
        words[0] += 1 << 12; // Include the following ALU instruction in EXEC_END.
        words.extend([0xc80f8000, 0, 0xc2000000]); // Export R0 to color 0.
        let control = ControlConstants::default();
        for implicit in [false, true] {
            if implicit {
                words[4] |= 1 << 28; // USE_COMP_LOD.
            }
            for limit in [None, Some(4.0)] {
                let module =
                    translate_with_sampler_lod_bias(&words, Stage::Pixel, 1, 0, 0, &control, limit)
                        .unwrap();
                validate(&module.spirv);
                let mut instructions = module.spirv[5..].iter().as_slice();
                let mut sampling = Vec::new();
                let mut decoded_bias = 0;
                while !instructions.is_empty() {
                    let size = (instructions[0] >> 16) as usize;
                    let opcode = instructions[0] as u16;
                    match opcode {
                        op::IMAGE_SAMPLE_IMPLICIT_LOD | op::IMAGE_SAMPLE_EXPLICIT_LOD => {
                            sampling.push((opcode, instructions[..size].get(5).copied()));
                        }
                        op::BIT_FIELD_S_EXTRACT => decoded_bias += 1,
                        _ => {}
                    }
                    instructions = &instructions[size..];
                }
                let expected = if implicit {
                    (
                        op::IMAGE_SAMPLE_IMPLICIT_LOD,
                        limit.map(|_| IMAGE_OPERANDS_BIAS),
                    )
                } else {
                    (op::IMAGE_SAMPLE_EXPLICIT_LOD, Some(IMAGE_OPERANDS_LOD))
                };
                assert_eq!(sampling, [expected]);
                assert_eq!(decoded_bias, usize::from(limit.is_some()));
            }
        }
    }

    #[test]
    fn shader_sampler_bindings_deduplicate_the_same_use_but_split_overrides() {
        let words = sample_program(&[
            (4, [0, 0, 3]),
            (4, [1, 1, 3]),
            (4, [0, 0, 3]),
            (5, [3, 3, 3]),
        ]);
        let control = ControlConstants::default();
        let translated =
            translate_with_sampler_overrides(&words, Stage::Pixel, 0, 0, 0, &control, true)
                .unwrap();
        assert_eq!(translated.textures, [4, 5]);
        let bindings = &translated.texture_bindings;
        assert_eq!(bindings.len(), 3);
        assert_eq!(bindings[0].constant, 4);
        assert_eq!(bindings[1].constant, 4);
        assert_ne!(bindings[0].sampler, bindings[1].sampler);
        assert!(bindings[2].sampler.is_empty());
    }

    #[test]
    fn sampler_override_overflow_keeps_the_legacy_texture_layout() {
        let words = sample_program(&[
            (2, [0, 0, 0]),
            (2, [0, 0, 1]),
            (2, [0, 0, 2]),
            (2, [0, 1, 0]),
            (2, [1, 0, 0]),
        ]);
        let control = ControlConstants::default();
        let translated =
            translate_with_sampler_overrides(&words, Stage::Vertex, 0, 0, 0, &control, true)
                .unwrap();
        assert_eq!(
            translated.texture_bindings,
            [TextureBinding {
                constant: 2,
                sampler: SamplerOverride::default()
            }]
        );
    }

    #[test]
    fn sampler_overflow_retries_all_sixteen_legacy_fragment_slots() {
        let samples: Vec<_> = (0..TEXTURE_BINDINGS)
            .map(|slot| (slot, [0, 0, 0]))
            .collect();
        let words = sample_program(&samples);
        let control = ControlConstants::default();
        let translate = |overrides| {
            translate_with_sampler_overrides(&words, Stage::Pixel, 0, 0, 0, &control, overrides)
                .unwrap()
        };
        let fallback = translate(true);
        let legacy = translate(false);
        assert_eq!(fallback.texture_bindings, legacy.texture_bindings);
        assert_eq!(fallback.texture_bindings.len(), TEXTURE_BINDINGS as usize);
        assert_eq!(fallback.spirv, legacy.spirv);
    }

    #[test]
    fn texture_constants_used_matches_translated_textures() {
        let translated = translate(
            &FABLE_DOWNSAMPLE,
            Stage::Pixel,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        let used: Vec<u32> = texture_constants_used(&FABLE_DOWNSAMPLE)
            .into_iter()
            .map(|(constant, cond)| {
                assert_eq!(cond, None);
                constant
            })
            .collect();
        assert_eq!(used, translated.textures);
        assert!(texture_constants_used(&VERTEX).is_empty());
    }

    #[test]
    fn repeated_texture_gain_and_uniform_loads_are_cached() {
        let translated = translate(
            &FABLE_DOWNSAMPLE,
            Stage::Pixel,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        validate(&translated.spirv);
        let uniform_loads = translated
            .spirv
            .windows(4)
            .filter(|w| (w[0] & 0xFFFF) == u32::from(op::LOAD) && (w[0] >> 16) == 4)
            .count();
        assert!(
            uniform_loads < 16,
            "unexpectedly many loads: {uniform_loads}"
        );
    }

    #[test]
    fn extended_exec_translates_vertex_exports_above_slot_511() {
        const FIRST_EXPORT: usize = 0x201;
        let mut words = vec![0; 3 * (FIRST_EXPORT + 2)];
        let exec = 1u128 << 44 | 1 << 12 | 2;
        let end = 2u128 << 44 | 2 << 12 | FIRST_EXPORT as u128;
        let clauses = exec | end << 48;
        words[0] = clauses as u32;
        words[1] = (clauses >> 32) as u32;
        words[2] = (clauses >> 64) as u32;
        // The final clause writes position (62) and the first interpolant (0).
        words[3 * FIRST_EXPORT..][..6]
            .copy_from_slice(&[0xc80f803e, 0, 0xc2000000, 0xc80f8000, 0, 0xc2000000]);
        let translated =
            translate(&words, Stage::Vertex, 0, 0, 0, &ControlConstants::default()).unwrap();
        assert_eq!(translated.interpolants, 1);
        validate(&translated.spirv);
    }

    #[test]
    fn only_unbiased_depth_variants_export_clip_distances() {
        for enabled in [false, true] {
            let control = ControlConstants {
                clip_unbiased_depth: enabled,
                ..ControlConstants::default()
            };
            let translated = translate(&VERTEX, Stage::Vertex, 0, 0, 0, &control).unwrap();
            validate(&translated.spirv);
            let mut instructions = &translated.spirv[5..];
            let mut clip_output = false;
            while !instructions.is_empty() {
                let size = (instructions[0] >> 16) as usize;
                let instruction = &instructions[..size];
                if instruction[0] as u16 == op::DECORATE
                    && instruction[2..]
                        == [value::DECORATION_BUILT_IN, value::BUILT_IN_CLIP_DISTANCE]
                {
                    clip_output = true;
                }
                instructions = &instructions[size..];
            }
            assert_eq!(clip_output, enabled);
        }
    }

    #[test]
    fn nfs_vertex_shader_translates_and_validates() {
        let translated = translate(
            &VERTEX,
            Stage::Vertex,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        assert_eq!(translated.vertex_slots, vec![0]);
        assert_eq!(translated.interpolants, 1);
        validate(&translated.spirv);
    }

    /// Positions captured for `EVENT_WRITE_EXT` (`capture_position`): the vertex shader stays
    /// valid, declares transform feedback (capability 53, execution mode Xfb 11) and puts the
    /// position in buffer `POSITION_CAPTURE_BUFFER` at offset 0 with a vec4 stride; a pixel
    /// shader is left alone
    #[test]
    fn captured_position_is_a_transform_feedback_output() {
        let control = ControlConstants {
            capture_position: true,
            ..ControlConstants::default()
        };
        let translated = translate(&VERTEX, Stage::Vertex, 0, 0, 0, &control).unwrap();
        validate(&translated.spirv);
        let words = &translated.spirv;
        let has = |opcode: u32, operands: &[u32]| {
            (0..words.len()).any(|i| {
                words[i] & 0xFFFF == opcode
                    && words.get(i + 1..i + 1 + operands.len()).is_some_and(|w| {
                        w.iter()
                            .zip(operands)
                            .all(|(a, b)| b == &u32::MAX || a == b)
                    })
            })
        };
        const OP_CAPABILITY: u32 = 17;
        const OP_EXECUTION_MODE: u32 = 16;
        const OP_DECORATE: u32 = 71;
        assert!(has(OP_CAPABILITY, &[value::CAPABILITY_TRANSFORM_FEEDBACK]));
        assert!(has(
            OP_EXECUTION_MODE,
            &[u32::MAX, value::EXECUTION_MODE_XFB]
        ));
        assert!(has(
            OP_DECORATE,
            &[
                u32::MAX,
                value::DECORATION_XFB_BUFFER,
                POSITION_CAPTURE_BUFFER
            ]
        ));
        assert!(has(
            OP_DECORATE,
            &[
                u32::MAX,
                value::DECORATION_XFB_STRIDE,
                POSITION_CAPTURE_STRIDE
            ]
        ));
        let plain = translate(
            &VERTEX,
            Stage::Vertex,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        assert!(!plain.spirv.windows(2).any(
            |w| w[0] & 0xFFFF == OP_CAPABILITY && w[1] == value::CAPABILITY_TRANSFORM_FEEDBACK
        ));
    }

    #[test]
    fn hardware_patch_vertex_shader_is_a_valid_evaluation_stage() {
        let control = ControlConstants {
            patch: PATCH_ON | PATCH_QUAD | PATCH_HARDWARE,
            ..ControlConstants::default()
        };
        let translated = translate(&VERTEX, Stage::Vertex, 0, 0, 0, &control).unwrap();
        assert!(translated.tessellated);
        // OpEntryPoint TessellationEvaluation
        assert!(translated.spirv.windows(2).any(
            |w| (w[0] & 0xFFFF) == 15 && w[1] == value::EXECUTION_MODEL_TESSELLATION_EVALUATION
        ));
        validate(&translated.spirv);
        let grid = ControlConstants {
            patch: PATCH_ON | PATCH_QUAD,
            ..ControlConstants::default()
        };
        assert!(
            !translate(&VERTEX, Stage::Vertex, 0, 0, 0, &grid)
                .unwrap()
                .tessellated
        );
    }

    #[test]
    fn null_pixel_shader_is_empty_and_has_no_kill() {
        let translated = translate(
            &NULL_PIXEL_SHADER,
            Stage::Pixel,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        validate(&translated.spirv);
        assert!(translated.textures.is_empty());
        assert_eq!(translated.colors, 0);
        assert_eq!(translated.constants, 0);
        assert!(!translated
            .spirv
            .iter()
            .any(|&w| (w & 0xFFFF) == u32::from(op::KILL)));
    }

    #[test]
    fn position_metadata_preserves_the_fetch_number_sign() {
        let signed = translate(
            &VERTEX,
            Stage::Vertex,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        assert!(signed.position_signed);
        let mut unsigned_words = VERTEX;
        unsigned_words[10] &= !(1 << 12);
        let unsigned = translate(
            &unsigned_words,
            Stage::Vertex,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        assert!(!unsigned.position_signed);
        assert_eq!(signed.position_format, unsigned.position_format);
        assert_eq!(signed.position_fetch, unsigned.position_fetch);
    }

    /// Every shader listing in `FREY_SHADER_DIR` (frey-run FREY_DUMP_SHADERS; private data,
    /// so not in the repository): translate, validate, report what is missing.
    #[test]
    fn dumped_shaders_translate() {
        let Ok(directory) = std::env::var("FREY_SHADER_DIR") else {
            return;
        };
        let mut failures = Vec::new();
        let mut entries: Vec<_> = std::fs::read_dir(&directory).unwrap().flatten().collect();
        entries.sort_by_key(|entry| entry.file_name());
        // Vertex shaders first: pixel shaders are built against all interpolants
        for entry in entries {
            let name = entry.file_name().to_string_lossy().into_owned();
            let text = std::fs::read_to_string(entry.path()).unwrap();
            let words: Vec<u32> = text
                .split("-- raw slots")
                .nth(1)
                .unwrap_or("")
                .lines()
                .filter_map(|line| line.split_once(": "))
                .flat_map(|(_, rest)| {
                    rest.split_whitespace()
                        .map(|word| u32::from_str_radix(word, 16).unwrap())
                        .collect::<Vec<_>>()
                })
                .collect();
            let stage = if name.starts_with("ps") {
                Stage::Pixel
            } else {
                Stage::Vertex
            };
            match translate(&words, stage, 0, 0, 0, &ControlConstants::default()) {
                Ok(translated) => {
                    validate(&translated.spirv);
                    eprintln!(
                        "ok   {name}: textures {:?} vertex slots {:?}",
                        translated.textures, translated.vertex_slots
                    );
                    for note in &translated.notes {
                        eprintln!("note {name}: {note}");
                    }
                }
                Err(reason) => failures.push(format!("fail {name}: {reason}")),
            }
        }
        for failure in &failures {
            eprintln!("{failure}");
        }
    }

    /// Fallout: New Vegas's lighting pixel shader (ps 4ab4214e): a loop over the lights made
    /// of jumps — clause 5 jumps past it to 10, clause 9 back to 6 while the predicate is false
    const NEW_VEGAS_LIGHT_LOOP: [u32; 210] = [
        0x00096009, 0x600f1200, 0x12000000, 0x00003015, 0x60181000, 0x56000000, 0x0000501e,
        0x400a1000, 0xb0000000, 0x00006023, 0x60291200, 0x12000000, 0x0000402f, 0x40061000,
        0xb0000000, 0x00011033, 0x00001200, 0xc4000000, 0x00006034, 0x603a1200, 0x10000000,
        0x00001040, 0x40111200, 0xb0000000, 0x00002041, 0x20431200, 0x22000000, 0x10187001,
        0x1f1fffc8, 0x00004000, 0xc80f000d, 0x046c6c00, 0xa580fe00, 0xc8080000, 0x00bebe00,
        0xf0030300, 0xc8080001, 0x00bebe00, 0xf0010100, 0xc8060009, 0x00bc1bb1, 0x8b07fefe,
        0x58840100, 0x00bebe1b, 0xf0020281, 0x58470008, 0x001bc0c6, 0xa1011680, 0x5887000e,
        0x00c6c01b, 0xa1001680, 0xa847070c, 0x001bc0c3, 0xc1010116, 0xa827070b, 0x00c6c083,
        0xc1000216, 0xc8040000, 0x00c5c56c, 0xd10909fe, 0xa8180701, 0x04c6c643, 0x8000fe16,
        0xa0840900, 0x001bc61b, 0xe0010081, 0x5817090a, 0x001bc0c6, 0xe1000380, 0x74070009,
        0x00651c6c, 0xc1090914, 0xc8010001, 0x18bebe00, 0xf0080100, 0xc8020001, 0x18bebe00,
        0xf00e0200, 0xc8040001, 0x18bebe00, 0xf0070300, 0xc8040000, 0x18bebe00, 0xf0090100,
        0xc8040000, 0x18c66c00, 0xa200fe00, 0x14870d0d, 0x18c6c0c6, 0x810015fe, 0x00400000,
        0x00000061, 0xc2000014, 0xc8040000, 0x00c66c00, 0xa300ff00, 0x30400000, 0x000000c6,
        0xe2000000, 0xc8080000, 0x00c61b00, 0xe5000d00, 0x70000000, 0x0000001b, 0xe2000000,
        0x00800000, 0x0000001b, 0xe200000d, 0x5c08000d, 0x001bc61b, 0xa00dfe00, 0xc8070001,
        0xa4c0c000, 0xa0041600, 0xc8080000, 0x00bebe00, 0xf0010100, 0xc8010002, 0x00bebe00,
        0xf00a0100, 0xc8020002, 0x00bebe00, 0xf00b0100, 0x4c140102, 0xa0bebe1b, 0xd00c0116,
        0xa0820001, 0x00b4b41b, 0xf0020280, 0xc9080000, 0x006c1b00, 0xe1010000, 0xc8080000,
        0x041b1bc6, 0xcb0000fe, 0x58210101, 0x00c61bb1, 0xe5000d81, 0xc80e0001, 0x0076b100,
        0xe1020100, 0xc9020001, 0x00bec300, 0xf0090100, 0xc8080000, 0x00b11b00, 0xe1010000,
        0x6c080000, 0x001b6c6c, 0xa200fe01, 0xc807000d, 0xa01bc0c0, 0xab00150d, 0x10080001,
        0x1f1ff4c8, 0x00004000, 0xc8080006, 0x00c66c00, 0x25fe0300, 0xc8070001, 0x00c0c000,
        0xa00d0000, 0xc80b0000, 0x00b8b400, 0xe1000600, 0xc80b0000, 0x00696200, 0xe1000100,
        0xc8070001, 0x04b81bb8, 0xeb000500, 0xc8070006, 0x04b8c600, 0xa000fe00, 0xc8070002,
        0x04106200, 0xe0000500, 0xc8070006, 0x00c01bb8, 0xeb060500, 0xc80b0000, 0x00c01b10,
        0xeb020500, 0xc8070001, 0x02b41000, 0xe0010000, 0xc80b0000, 0x00c0c610, 0xab010300,
        0x70070006, 0x02b4101b, 0xe0060006, 0xc80b0000, 0x00621b63, 0xab060300, 0xb8100600,
        0x01000082, 0xc2000003, 0xc8000000, 0x006c6c00, 0x79fe0600, 0xa8400000, 0x00000042,
        0xc2000003, 0xc80f8000, 0x00d0d000, 0xe2000000, 0x00000000, 0x00000000, 0x00000000,
    ];

    #[test]
    fn a_jump_back_becomes_a_loop() {
        let translated = translate(
            &NEW_VEGAS_LIGHT_LOOP,
            Stage::Pixel,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        validate(&translated.spirv);
        const LOOP_MERGE: u32 = 4 << 16 | op::LOOP_MERGE as u32;
        assert!(translated.spirv.contains(&LOOP_MERGE));
    }
}

/// Adds `what` to a shader's notes unless it is there already
fn note_once(notes: &mut Vec<&'static str>, what: &'static str) {
    if !notes.contains(&what) {
        notes.push(what);
    }
}

/// Debugging (env FREY_PREDICATE_BRANCHES=1): pixel shaders' predicates and jumps as branches,
/// as before the lane mask (`Builder::when_active`), to compare frames
fn predicate_branches() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_PREDICATE_BRANCHES").is_some())
}

/// Debugging (env FREY_IGNORE_REG_LOD=1): USE_REG_LOD fetches at the computed LOD, as before
/// TEX_SET_TEX_LOD was applied, to compare frames
fn ignore_register_lod() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_IGNORE_REG_LOD").is_some())
}

/// Debugging (env FREY_REGISTER_ARRAY=1): registers in a function-scope array again (loads
/// and stores), as before SSA registers, to compare driver compile times
fn register_array() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_REGISTER_ARRAY").is_some())
}

fn no_kill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_NO_KILL").is_some())
}

fn ps_show_at() -> Option<u32> {
    static AT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        std::env::var("FREY_PS_SHOW_AT").ok().and_then(|text| {
            let text = text.trim_start_matches("0x");
            u32::from_str_radix(text, 16).ok()
        })
    })
}

fn depth_export_one() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_DEPTH_EXPORT_ONE").is_some())
}

/// Runs (first, count) of the set bits of `used` (bit n: constant vector n)
fn constant_runs(used: &[u64; 4]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for vector in 0..STAGE_CONSTANTS {
        if used[vector as usize / 64] >> (vector % 64) & 1 == 0 {
            continue;
        }
        match runs.last_mut() {
            Some((first, count)) if *first + *count == vector => *count += 1,
            _ => runs.push((vector, 1)),
        }
    }
    runs
}

#[cfg(test)]
mod constant_run_tests {
    use super::constant_runs;

    #[test]
    fn runs_cover_exactly_the_used_vectors() {
        let mut used = [0u64; 4];
        for vector in [0u32, 1, 2, 3, 63, 64, 220] {
            used[vector as usize / 64] |= 1 << (vector % 64);
        }
        assert_eq!(constant_runs(&used), vec![(0, 4), (63, 2), (220, 1)]);
        assert_eq!(constant_runs(&[u64::MAX; 4]), vec![(0, 256)]);
        assert_eq!(constant_runs(&[0; 4]), vec![]);
    }
}
