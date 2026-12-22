// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! A small SPIR-V module builder (SPIR-V 1.0, Khronos specification): just what the shader
//! translator emits. Instructions are words; each section is kept apart and joined in the
//! order the specification fixes. Types and constants are made once and shared.

use frey_gpu::fast_hash::FastMap as HashMap;

pub type Id = u32;

const MAGIC: u32 = 0x0723_0203;
const VERSION_1_0: u32 = 0x0001_0000;
/// The version with the group operations of Vulkan 1.1 (used when a module needs them).
const VERSION_1_3: u32 = 0x0001_0300;

// Initial section capacities in SPIR-V words. The shader translator appends
// the body separately, leaving only the function header and local declarations.
const INITIAL_ANNOTATION_WORDS: usize = 64;
const INITIAL_GLOBAL_WORDS: usize = 128;
const INITIAL_FUNCTION_WORDS: usize = 64;
// Most profiled shaders declare around twenty types and at least as many scalars.
const INITIAL_TYPE_ENTRIES: usize = 20;
const INITIAL_SCALAR_ENTRIES: usize = 20;

/// Opcodes used.
pub mod op {
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_IMAGE: u16 = 25;
    pub const TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const SPEC_CONSTANT_FALSE: u16 = 49;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const FUNCTION_CALL: u16 = 57;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const VECTOR_EXTRACT_DYNAMIC: u16 = 77;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COMPOSITE_INSERT: u16 = 82;
    pub const COPY_OBJECT: u16 = 83;
    pub const IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    pub const IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
    pub const IMAGE_QUERY_LOD: u16 = 105;
    pub const IMAGE_FETCH: u16 = 95;
    pub const IMAGE: u16 = 100;
    pub const IMAGE_QUERY_SIZE_LOD: u16 = 103;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const BITCAST: u16 = 124;
    pub const S_NEGATE: u16 = 126;
    pub const F_NEGATE: u16 = 127;
    pub const I_ADD: u16 = 128;
    pub const VECTOR_TIMES_SCALAR: u16 = 142;
    pub const I_SUB: u16 = 130;
    pub const I_MUL: u16 = 132;
    pub const F_ADD: u16 = 129;
    pub const F_SUB: u16 = 131;
    pub const F_MUL: u16 = 133;
    pub const DOT: u16 = 148;
    pub const F_DIV: u16 = 136;
    pub const IS_NAN: u16 = 156;
    pub const LOGICAL_NOT_EQUAL: u16 = 165;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const S_DIV: u16 = 135;
    pub const S_MOD: u16 = 139;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const S_GREATER_THAN: u16 = 173;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    pub const U_LESS_THAN: u16 = 176;
    pub const S_LESS_THAN: u16 = 177;
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    pub const S_LESS_THAN_EQUAL: u16 = 179;
    /// FOrdEqual; the comparisons follow in pairs (ordered, unordered): equal, not equal,
    /// less, greater, less or equal, greater or equal.
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const ANY: u16 = 154;
    pub const ALL: u16 = 155;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const BIT_FIELD_INSERT: u16 = 201;
    pub const BIT_FIELD_S_EXTRACT: u16 = 202;
    pub const BIT_FIELD_U_EXTRACT: u16 = 203;
    pub const GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
    pub const GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const KILL: u16 = 252;
    /// Screen-space derivatives (fragment shaders)
    pub const DPDX: u16 = 207;
    pub const DPDY: u16 = 208;
    /// Derivatives within a quad's row and column alone (`DerivativeControl`)
    pub const DPDX_FINE: u16 = 210;
    pub const DPDY_FINE: u16 = 211;
    pub const RETURN: u16 = 253;
    pub const RETURN_VALUE: u16 = 254;
}

/// Enumerants used.
pub mod value {
    pub const CAPABILITY_SHADER: u32 = 1;
    pub const CAPABILITY_TESSELLATION: u32 = 3;
    pub const CAPABILITY_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 30;
    pub const CAPABILITY_CLIP_DISTANCE: u32 = 32;
    pub const CAPABILITY_IMAGE_QUERY: u32 = 50;
    pub const CAPABILITY_DERIVATIVE_CONTROL: u32 = 51;
    pub const CAPABILITY_TRANSFORM_FEEDBACK: u32 = 53;
    pub const EXECUTION_MODE_XFB: u32 = 11;
    pub const DECORATION_XFB_BUFFER: u32 = 36;
    pub const DECORATION_XFB_STRIDE: u32 = 37;
    pub const CAPABILITY_GROUP_NON_UNIFORM: u32 = 61;
    pub const CAPABILITY_GROUP_NON_UNIFORM_QUAD: u32 = 68;
    pub const SCOPE_SUBGROUP: u32 = 3;
    pub const BUILT_IN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
    pub const ADDRESSING_LOGICAL: u32 = 0;
    pub const MEMORY_MODEL_GLSL450: u32 = 1;
    pub const EXECUTION_MODEL_VERTEX: u32 = 0;
    pub const EXECUTION_MODEL_TESSELLATION_EVALUATION: u32 = 2;
    pub const EXECUTION_MODE_SPACING_EQUAL: u32 = 1;
    pub const EXECUTION_MODE_VERTEX_ORDER_CW: u32 = 4;
    pub const EXECUTION_MODE_QUADS: u32 = 24;
    pub const BUILT_IN_TESS_COORD: u32 = 13;
    pub const DECORATION_PATCH: u32 = 15;
    pub const EXECUTION_MODEL_FRAGMENT: u32 = 4;
    pub const EXECUTION_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
    pub const EXECUTION_MODE_DEPTH_REPLACING: u32 = 12;
    pub const STORAGE_UNIFORM_CONSTANT: u32 = 0;
    pub const STORAGE_INPUT: u32 = 1;
    pub const STORAGE_UNIFORM: u32 = 2;
    pub const STORAGE_OUTPUT: u32 = 3;
    pub const STORAGE_PRIVATE: u32 = 6;
    pub const STORAGE_FUNCTION: u32 = 7;
    pub const STORAGE_PUSH_CONSTANT: u32 = 9;
    pub const DECORATION_SPEC_ID: u32 = 1;
    pub const DECORATION_BLOCK: u32 = 2;
    pub const DECORATION_BUFFER_BLOCK: u32 = 3;
    pub const DECORATION_ARRAY_STRIDE: u32 = 6;
    pub const DECORATION_BUILT_IN: u32 = 11;
    pub const DECORATION_INVARIANT: u32 = 18;
    pub const DECORATION_NO_PERSPECTIVE: u32 = 13;
    pub const DECORATION_FLAT: u32 = 14;
    pub const DECORATION_LOCATION: u32 = 30;
    pub const DECORATION_BINDING: u32 = 33;
    pub const DECORATION_DESCRIPTOR_SET: u32 = 34;
    pub const DECORATION_OFFSET: u32 = 35;
    pub const DECORATION_NO_CONTRACTION: u32 = 42;
    pub const BUILT_IN_POSITION: u32 = 0;
    pub const BUILT_IN_POINT_SIZE: u32 = 1;
    pub const BUILT_IN_CLIP_DISTANCE: u32 = 3;
    pub const BUILT_IN_FRAG_COORD: u32 = 15;
    pub const BUILT_IN_POINT_COORD: u32 = 16;
    pub const BUILT_IN_FRONT_FACING: u32 = 17;
    pub const BUILT_IN_FRAG_DEPTH: u32 = 22;
    pub const BUILT_IN_VERTEX_INDEX: u32 = 42;
    pub const DIM_2D: u32 = 1;
    pub const DIM_3D: u32 = 2;
    pub const DIM_CUBE: u32 = 3;
    pub const IMAGE_OPERANDS_BIAS: u32 = 0x1;
    pub const IMAGE_OPERANDS_LOD: u32 = 0x2;
    pub const IMAGE_OPERANDS_GRAD: u32 = 0x4;
    pub const FUNCTION_CONTROL_NONE: u32 = 0;
    pub const SELECTION_CONTROL_NONE: u32 = 0;
    pub const LOOP_CONTROL_NONE: u32 = 0;
    pub const LOOP_CONTROL_DONT_UNROLL: u32 = 2;
}

/// GLSL.std.450 extended instructions used.
pub mod glsl {
    pub const ROUND_EVEN: u32 = 2;
    pub const TRUNC: u32 = 3;
    pub const F_ABS: u32 = 4;
    pub const S_ABS: u32 = 5;
    pub const FLOOR: u32 = 8;
    pub const CEIL: u32 = 9;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const EXP2: u32 = 29;
    pub const LOG2: u32 = 30;
    pub const SQRT: u32 = 31;
    pub const INVERSE_SQRT: u32 = 32;
    pub const U_MIN: u32 = 38;
    pub const S_MIN: u32 = 39;
    pub const U_MAX: u32 = 41;
    pub const S_MAX: u32 = 42;
    pub const F_CLAMP: u32 = 43;
    pub const S_CLAMP: u32 = 45;
    pub const FRACT: u32 = 10;
    pub const F_MIN: u32 = 37;
    pub const F_MAX: u32 = 40;
    pub const F_MIX: u32 = 46;
    pub const FMA: u32 = 50;
    /// vec2 <-> two halves in a uint (low half the first component).
    pub const PACK_HALF_2X16: u32 = 58;
    pub const UNPACK_HALF_2X16: u32 = 62;
    /// Minimum and maximum giving the other operand for a NaN.
    pub const N_MIN: u32 = 79;
    pub const N_MAX: u32 = 80;
    /// Clamp giving the low bound for a NaN (NMax then NMin)
    pub const N_CLAMP: u32 = 81;
}

/// Words of a literal string: UTF-8, null terminated, padded to whole words.
fn string_words(text: &str) -> impl ExactSizeIterator<Item = u32> + '_ {
    let bytes = text.as_bytes();
    // Even an aligned string needs one more word for the terminator.
    (0..bytes.len() / 4 + 1).map(move |i| {
        let start = 4 * i;
        let chunk = &bytes[start..bytes.len().min(start + 4)];
        let mut word = [0; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        u32::from_le_bytes(word)
    })
}

/// Shader constants are usually four-component vectors. Keep their IDs
/// inline so a lookup does not allocate even when the value already exists.
#[derive(PartialEq, Eq, Hash)]
enum Constituents {
    Vector([Id; 4]),
    Other(Box<[Id]>),
}

impl Constituents {
    fn as_slice(&self) -> &[Id] {
        match self {
            Self::Vector(ids) => ids,
            Self::Other(ids) => ids,
        }
    }
}

/// Keep common vector and pointer lookups allocation-free.
#[derive(PartialEq, Eq, Hash)]
enum TypeKey {
    Unary(u16, Id),
    Binary(u16, Id, Id),
    Other(u16, Box<[u32]>),
}

#[derive(Default)]
pub struct Module {
    next_id: Id,
    capabilities: Vec<u32>,
    imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    execution_modes: Vec<u32>,
    annotations: Vec<u32>,
    /// Types, constants and global variables.
    globals: Vec<u32>,
    functions: Vec<u32>,
    types: HashMap<TypeKey, Id>,
    /// Primitive types have dedicated slots and bypass the type map.
    void_ty: Option<Id>,
    bool_ty: Option<Id>,
    float_ty: Option<Id>,
    int_ty: Option<Id>,
    uint_ty: Option<Id>,
    constants: HashMap<(Id, u32), Id>,
    composite_constants: HashMap<(Id, Constituents), Id>,
    glsl: Option<Id>,
    /// SPIR-V 1.3 (group operations) rather than 1.0.
    version_1_3: bool,
    /// The ImageQuery capability is declared
    image_query: bool,
    /// The DerivativeControl capability is declared
    derivative_control: bool,
    /// The image type of each sampled image type made.
    images: HashMap<Id, Id>,
}

#[inline]
fn instruction(section: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let count = 1 + operands.len() as u32;
    section.push((count << 16) | u32::from(opcode));
    section.extend_from_slice(operands);
}

#[inline]
fn result_instruction(
    section: &mut Vec<u32>,
    opcode: u16,
    result_type: Id,
    id: Id,
    operands: &[u32],
) {
    let count = 3 + operands.len() as u32;
    let header = (count << 16) | u32::from(opcode);
    section.extend_from_slice(&[header, result_type, id]);
    section.extend_from_slice(operands);
}

/// A sequence of internally generated SPIR-V instructions, before dead code removal.
/// Store operands together, then borrow them once all emission is complete.
#[derive(Default)]
pub(crate) struct Instructions {
    words: Vec<u32>,
}

impl Instructions {
    pub(crate) fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub(crate) fn push(&mut self, opcode: u16, operands: &[u32]) {
        instruction(&mut self.words, opcode, operands);
    }

    pub(crate) fn result(&mut self, opcode: u16, result_type: Id, id: Id, operands: &[u32]) {
        result_instruction(&mut self.words, opcode, result_type, id, operands);
    }

    /// Keep adjacent instructions together so assembly can copy their encoded words once.
    pub(crate) fn collect_runs<'a>(
        &'a self,
        runs: &mut Vec<&'a [u32]>,
        mut keep: impl FnMut(&[u32]) -> bool,
    ) {
        let mut start = 0;
        let mut end = 0;
        for (_, operands) in self.iter() {
            let next = end + 1 + operands.len();
            if !keep(operands) {
                if start < end {
                    runs.push(&self.words[start..end]);
                }
                start = next;
            }
            end = next;
        }
        if start < end {
            runs.push(&self.words[start..end]);
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (u16, &[u32])> {
        Self::decode(&self.words)
    }

    /// Keep the opcode with its operands in a single borrowed slice.
    fn encoded(mut words: &[u32]) -> impl Iterator<Item = &[u32]> {
        std::iter::from_fn(move || {
            let header = *words.first()?;
            let (current, rest) = words.split_at((header >> 16) as usize);
            words = rest;
            Some(current)
        })
    }

    pub(crate) fn records(&self) -> impl Iterator<Item = &[u32]> {
        Self::encoded(&self.words)
    }

    pub(crate) fn decode(words: &[u32]) -> impl Iterator<Item = (u16, &[u32])> {
        Self::encoded(words).map(|record| (record[0] as u16, &record[1..]))
    }
}

impl Module {
    pub fn new() -> Self {
        let mut module = Self {
            next_id: 1,
            annotations: Vec::with_capacity(INITIAL_ANNOTATION_WORDS),
            globals: Vec::with_capacity(INITIAL_GLOBAL_WORDS),
            functions: Vec::with_capacity(INITIAL_FUNCTION_WORDS),
            types: HashMap::with_capacity_and_hasher(INITIAL_TYPE_ENTRIES, Default::default()),
            constants: HashMap::with_capacity_and_hasher(
                INITIAL_SCALAR_ENTRIES,
                Default::default(),
            ),
            ..Self::default()
        };
        instruction(
            &mut module.capabilities,
            op::CAPABILITY,
            &[value::CAPABILITY_SHADER],
        );
        instruction(
            &mut module.memory_model,
            op::MEMORY_MODEL,
            &[value::ADDRESSING_LOGICAL, value::MEMORY_MODEL_GLSL450],
        );
        module
    }

    /// Exclusive upper bound of allocated SPIR-V IDs.
    pub fn id_bound(&self) -> Id {
        self.next_id
    }

    #[inline]
    pub fn id(&mut self) -> Id {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// A type made of `opcode` and `operands`, made once.
    fn type_of(&mut self, opcode: u16, operands: &[u32]) -> Id {
        let key = match operands {
            &[a] => TypeKey::Unary(opcode, a),
            &[a, b] => TypeKey::Binary(opcode, a, b),
            _ => TypeKey::Other(opcode, operands.into()),
        };
        if let Some(&id) = self.types.get(&key) {
            return id;
        }
        let id = self.declare_type(opcode, operands);
        self.types.insert(key, id);
        id
    }

    fn declare_type(&mut self, opcode: u16, operands: &[u32]) -> Id {
        let id = self.id();
        let count = 2 + operands.len() as u32;
        self.globals.push((count << 16) | u32::from(opcode));
        self.globals.push(id);
        self.globals.extend_from_slice(operands);
        id
    }

    #[inline]
    pub fn void(&mut self) -> Id {
        if let Some(id) = self.void_ty {
            return id;
        }
        let id = self.declare_type(op::TYPE_VOID, &[]);
        self.void_ty = Some(id);
        id
    }

    #[inline]
    pub fn float(&mut self) -> Id {
        if let Some(id) = self.float_ty {
            return id;
        }
        let id = self.declare_type(op::TYPE_FLOAT, &[32]);
        self.float_ty = Some(id);
        id
    }

    #[inline]
    pub fn boolean(&mut self) -> Id {
        if let Some(id) = self.bool_ty {
            return id;
        }
        let id = self.declare_type(op::TYPE_BOOL, &[]);
        self.bool_ty = Some(id);
        id
    }

    /// The constant true or false, made once each.
    pub fn bool_constant(&mut self, value: bool) -> Id {
        let boolean = self.boolean();
        let key = (boolean, u32::from(value));
        if let Some(&id) = self.constants.get(&key) {
            return id;
        }
        let id = self.id();
        let opcode = if value {
            op::CONSTANT_TRUE
        } else {
            op::CONSTANT_FALSE
        };
        instruction(&mut self.globals, opcode, &[boolean, id]);
        self.constants.insert(key, id);
        id
    }

    #[inline]
    pub fn int(&mut self) -> Id {
        if let Some(id) = self.int_ty {
            return id;
        }
        let id = self.declare_type(op::TYPE_INT, &[32, 1]);
        self.int_ty = Some(id);
        id
    }

    #[inline]
    pub fn uint(&mut self) -> Id {
        if let Some(id) = self.uint_ty {
            return id;
        }
        let id = self.declare_type(op::TYPE_INT, &[32, 0]);
        self.uint_ty = Some(id);
        id
    }

    pub fn vector(&mut self, component: Id, count: u32) -> Id {
        self.type_of(op::TYPE_VECTOR, &[component, count])
    }

    pub fn pointer(&mut self, storage: u32, pointee: Id) -> Id {
        self.type_of(op::TYPE_POINTER, &[storage, pointee])
    }

    pub fn function_type(&mut self, result: Id) -> Id {
        self.type_of(op::TYPE_FUNCTION, &[result])
    }

    pub fn function_type_with(&mut self, result: Id, params: &[Id]) -> Id {
        let mut operands = Vec::with_capacity(1 + params.len());
        operands.push(result);
        operands.extend_from_slice(params);
        self.type_of(op::TYPE_FUNCTION, &operands)
    }

    /// An array of `length` elements: not shared, since arrays carry their own stride
    /// decoration.
    pub fn array(&mut self, element: Id, length: u32) -> Id {
        let length = self.uint_constant(length);
        let id = self.id();
        instruction(&mut self.globals, op::TYPE_ARRAY, &[id, element, length]);
        id
    }

    /// A runtime array (not shared: it carries its own stride decoration).
    pub fn runtime_array(&mut self, element: Id) -> Id {
        let id = self.id();
        instruction(&mut self.globals, op::TYPE_RUNTIME_ARRAY, &[id, element]);
        id
    }

    /// A struct (not shared: blocks carry their own decorations).
    pub fn structure(&mut self, members: &[Id]) -> Id {
        self.declare_type(op::TYPE_STRUCT, members)
    }

    /// A 2D float image with a sampler.
    pub fn sampled_image_2d(&mut self) -> Id {
        self.sampled_image(value::DIM_2D, false)
    }

    /// A sampled float image of dimension `dim` (value::DIM_*), arrayed or not.
    pub fn sampled_image(&mut self, dim: u32, arrayed: bool) -> Id {
        let float = self.float();
        // Sampled type, Dim, Depth, Arrayed, MS, Sampled (1: with a sampler), Format
        let image = self.type_of(
            op::TYPE_IMAGE,
            &[float, dim, 0, u32::from(arrayed), 0, 1, 0],
        );
        let sampled = self.type_of(op::TYPE_SAMPLED_IMAGE, &[image]);
        self.images.insert(sampled, image);
        sampled
    }

    /// The image type of sampled image type `sampled` (made by `sampled_image`).
    pub fn image_of(&self, sampled: Id) -> Id {
        self.images[&sampled]
    }

    fn constant_of(&mut self, type_id: Id, bits: u32) -> Id {
        if let Some(&id) = self.constants.get(&(type_id, bits)) {
            return id;
        }
        let id = self.id();
        instruction(&mut self.globals, op::CONSTANT, &[type_id, id, bits]);
        self.constants.insert((type_id, bits), id);
        id
    }

    /// The float constants made so far: (id, value)
    pub fn float_constants(&self) -> impl Iterator<Item = (Id, f32)> + '_ {
        let float = self.float_ty;
        self.constants
            .iter()
            .filter(move |((type_id, _), _)| Some(*type_id) == float)
            .map(|(&(_, bits), &id)| (id, f32::from_bits(bits)))
    }

    /// The composite constants made so far: (id, constituents)
    pub fn composite_constants(&self) -> impl Iterator<Item = (Id, &[Id])> + '_ {
        self.composite_constants
            .iter()
            .map(|((_, constituents), &id)| (id, constituents.as_slice()))
    }

    /// The GLSL.std.450 import's id, when it was declared
    pub fn glsl_import(&self) -> Option<Id> {
        self.glsl
    }

    pub fn float_constant(&mut self, value: f32) -> Id {
        let float = self.float();
        self.constant_of(float, value.to_bits())
    }

    /// A uint constant whose value is given later (`define_uint_constant`), before `finish`:
    /// for counts only known once the whole program is translated
    pub fn later_uint_constant(&mut self) -> Id {
        self.id()
    }

    /// Gives the value of a `later_uint_constant` (constants are global, so defining it after
    /// its uses in functions is valid)
    pub fn define_uint_constant(&mut self, id: Id, value: u32) {
        let uint = self.uint();
        instruction(&mut self.globals, op::CONSTANT, &[uint, id, value]);
    }

    pub fn uint_constant(&mut self, value: u32) -> Id {
        let uint = self.uint();
        self.constant_of(uint, value)
    }

    pub fn int_constant(&mut self, value: i32) -> Id {
        let int = self.int();
        self.constant_of(int, value as u32)
    }

    /// An int constant under an id reserved earlier (`id`), for a value known only once the
    /// code using it is written; not shared with `int_constant`
    pub fn define_int_constant(&mut self, id: Id, value: i32) {
        let int = self.int();
        instruction(&mut self.globals, op::CONSTANT, &[int, id, value as u32]);
    }

    /// A composite constant (e.g. vec4 / uvec4), emitted once in the global section.
    pub fn constant_composite(&mut self, type_id: Id, constituents: &[Id]) -> Id {
        let ids = match constituents.try_into() {
            Ok(vector) => Constituents::Vector(vector),
            Err(_) => Constituents::Other(constituents.into()),
        };
        let key = (type_id, ids);
        if let Some(&id) = self.composite_constants.get(&key) {
            return id;
        }
        let id = self.id();
        result_instruction(
            &mut self.globals,
            op::CONSTANT_COMPOSITE,
            type_id,
            id,
            constituents,
        );
        self.composite_constants.insert(key, id);
        id
    }

    /// Declares the image size queries (OpImageQuerySizeLod), once
    pub fn enable_image_query(&mut self) {
        if !self.image_query {
            self.image_query = true;
            instruction(
                &mut self.capabilities,
                op::CAPABILITY,
                &[value::CAPABILITY_IMAGE_QUERY],
            );
        }
    }

    /// Declares the fine derivatives (`DPDX_FINE`, `DPDY_FINE`), once; Vulkan requires the
    /// capability of every implementation
    pub fn enable_derivative_control(&mut self) {
        if !self.derivative_control {
            self.derivative_control = true;
            instruction(
                &mut self.capabilities,
                op::CAPABILITY,
                &[value::CAPABILITY_DERIVATIVE_CONTROL],
            );
        }
    }

    /// Declares transform feedback (positions captured for `EVENT_WRITE_EXT`, `extents`)
    pub fn enable_transform_feedback(&mut self) {
        instruction(
            &mut self.capabilities,
            op::CAPABILITY,
            &[value::CAPABILITY_TRANSFORM_FEEDBACK],
        );
    }

    pub fn enable_storage_buffer_array_indexing(&mut self) {
        instruction(
            &mut self.capabilities,
            op::CAPABILITY,
            &[value::CAPABILITY_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING],
        );
    }

    /// Declares clip distance outputs (`BUILT_IN_CLIP_DISTANCE`)
    pub fn enable_clip_distance(&mut self) {
        instruction(
            &mut self.capabilities,
            op::CAPABILITY,
            &[value::CAPABILITY_CLIP_DISTANCE],
        );
    }

    /// Declares tessellation stages (an evaluation shader)
    pub fn enable_tessellation(&mut self) {
        instruction(
            &mut self.capabilities,
            op::CAPABILITY,
            &[value::CAPABILITY_TESSELLATION],
        );
    }

    /// Declares the quad group operations (SPIR-V 1.3).
    pub fn enable_quad_operations(&mut self) {
        if self.version_1_3 {
            return;
        }
        self.version_1_3 = true;
        for capability in [
            value::CAPABILITY_GROUP_NON_UNIFORM,
            value::CAPABILITY_GROUP_NON_UNIFORM_QUAD,
        ] {
            instruction(&mut self.capabilities, op::CAPABILITY, &[capability]);
        }
    }

    #[inline]
    pub fn decorate(&mut self, target: Id, decoration: u32, operands: &[u32]) {
        let count = 3 + operands.len() as u32;
        self.annotations
            .push((count << 16) | u32::from(op::DECORATE));
        self.annotations.push(target);
        self.annotations.push(decoration);
        self.annotations.extend_from_slice(operands);
    }

    #[inline]
    pub fn member_decorate(&mut self, target: Id, member: u32, decoration: u32, operands: &[u32]) {
        let count = 4 + operands.len() as u32;
        self.annotations
            .push((count << 16) | u32::from(op::MEMBER_DECORATE));
        self.annotations.push(target);
        self.annotations.push(member);
        self.annotations.push(decoration);
        self.annotations.extend_from_slice(operands);
    }

    /// A global variable of pointer type `pointer` in `storage`.
    pub fn global(&mut self, pointer: Id, storage: u32) -> Id {
        let id = self.id();
        instruction(&mut self.globals, op::VARIABLE, &[pointer, id, storage]);
        id
    }

    /// A global variable of pointer type `pointer` in `storage` starting as `initializer`
    pub fn global_with(&mut self, pointer: Id, storage: u32, initializer: Id) -> Id {
        let id = self.id();
        instruction(
            &mut self.globals,
            op::VARIABLE,
            &[pointer, id, storage, initializer],
        );
        id
    }

    /// The GLSL.std.450 import, made once.
    pub fn glsl(&mut self) -> Id {
        if let Some(id) = self.glsl {
            return id;
        }
        let id = self.id();
        let name = string_words("GLSL.std.450");
        let count = 2 + name.len() as u32;
        self.imports.reserve(count as usize);
        self.imports
            .push((count << 16) | u32::from(op::EXT_INST_IMPORT));
        self.imports.push(id);
        self.imports.extend(name);
        self.glsl = Some(id);
        id
    }

    pub fn entry_point(&mut self, model: u32, function: Id, name: &str, interface: &[Id]) {
        let name = string_words(name);
        let count = 3 + (name.len() + interface.len()) as u32;
        self.entry_points.reserve(count as usize);
        self.entry_points
            .push((count << 16) | u32::from(op::ENTRY_POINT));
        self.entry_points.push(model);
        self.entry_points.push(function);
        self.entry_points.extend(name);
        self.entry_points.extend_from_slice(interface);
    }

    pub fn execution_mode(&mut self, function: Id, mode: u32) {
        instruction(
            &mut self.execution_modes,
            op::EXECUTION_MODE,
            &[function, mode],
        );
    }

    /// An instruction in the current function.
    #[inline]
    pub fn code(&mut self, opcode: u16, operands: &[u32]) {
        instruction(&mut self.functions, opcode, operands);
    }

    /// An instruction with a result of type `result_type`; returns the result.
    #[inline]
    pub fn compute(&mut self, opcode: u16, result_type: Id, operands: &[u32]) -> Id {
        let id = self.id();
        result_instruction(&mut self.functions, opcode, result_type, id, operands);
        id
    }

    /// A GLSL.std.450 instruction with a result of type `result_type`.
    #[inline]
    pub fn glsl_typed(&mut self, result_type: Id, instruction: u32, operands: &[Id]) -> Id {
        let glsl = self.glsl();
        let id = self.id();
        let count = 5 + operands.len() as u32;
        self.functions.push((count << 16) | u32::from(op::EXT_INST));
        self.functions.push(result_type);
        self.functions.push(id);
        self.functions.push(glsl);
        self.functions.push(instruction);
        self.functions.extend_from_slice(operands);
        id
    }

    /// A GLSL.std.450 instruction on floats.
    #[inline]
    pub fn glsl_float(&mut self, instruction: u32, operands: &[Id]) -> Id {
        let float = self.float();
        self.glsl_typed(float, instruction, operands)
    }

    /// The module's words.
    pub fn finish(self) -> Vec<u32> {
        self.finish_with_body(&[])
    }

    /// Append the live body after the function header and local declarations.
    pub(crate) fn finish_with_body(self, body: &[&[u32]]) -> Vec<u32> {
        let version = if self.version_1_3 {
            VERSION_1_3
        } else {
            VERSION_1_0
        };
        let total = 5
            + self.capabilities.len()
            + self.imports.len()
            + self.memory_model.len()
            + self.entry_points.len()
            + self.execution_modes.len()
            + self.annotations.len()
            + self.globals.len()
            + self.functions.len()
            + body.iter().map(|run| run.len()).sum::<usize>();
        let mut words = Vec::with_capacity(total);
        words.extend_from_slice(&[MAGIC, version, 0, self.next_id, 0]);
        for section in [
            self.capabilities,
            self.imports,
            self.memory_model,
            self.entry_points,
            self.execution_modes,
            self.annotations,
            self.globals,
            self.functions,
        ] {
            words.extend_from_slice(&section);
        }
        for run in body {
            words.extend_from_slice(run);
        }
        words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_runs_split_at_gaps_and_keep_instruction_headers() {
        let mut code = Instructions::default();
        for id in [1, 2, 3, 4, 5, 6, 7] {
            code.push(op::LABEL, &[id]);
        }
        let mut runs = Vec::new();
        code.collect_runs(&mut runs, |args| matches!(args[0], 2 | 3 | 6));
        assert_eq!(runs, [&code.words[2..6], &code.words[10..12]]);
    }

    #[test]
    fn buffered_instructions_preserve_result_ids_and_empty_operands() {
        let mut code = Instructions::default();
        assert!(code.is_empty());
        code.push(op::LABEL, &[3]);
        code.result(op::F_ADD, 4, 5, &[6, 7]);
        code.push(op::RETURN, &[]);
        let mut iter = code.iter();
        assert!(!code.is_empty());
        assert_eq!(iter.next(), Some((op::LABEL, &[3][..])));
        assert_eq!(iter.next(), Some((op::F_ADD, &[4, 5, 6, 7][..])));
        assert_eq!(iter.next(), Some((op::RETURN, &[][..])));
        assert_eq!(iter.next(), None);
    }

    #[test]
    fn strings_are_null_terminated_words() {
        for text in ["", "a", "ab", "abc", "main", "GLSL.std.450", "путь!"] {
            let bytes: Vec<_> = string_words(text).flat_map(u32::to_le_bytes).collect();
            assert_eq!(bytes.len(), (text.len() / 4 + 1) * 4);
            assert_eq!(&bytes[..text.len()], text.as_bytes());
            assert!(bytes[text.len()..].iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn types_and_constants_are_shared() {
        let mut module = Module::new();
        assert_eq!(module.float(), module.float());
        assert_eq!(module.float_constant(1.0), module.float_constant(1.0));
        let words = module.finish();
        assert_eq!(words[0], MAGIC);
        // The bound is one past the highest id
        assert_eq!(words[3], 3);
    }

    #[test]
    fn type_keys_distinguish_opcodes_and_complete_signatures() {
        let mut module = Module::new();
        let float = module.float();
        let int = module.int();
        let vec2 = module.vector(float, 2);
        assert_eq!(module.vector(float, 2), vec2);
        assert_ne!(module.vector(int, 2), vec2);
        assert_ne!(module.vector(float, 3), vec2);
        assert_ne!(module.function_type_with(float, &[int]), vec2);
        assert_eq!(
            module.function_type_with(float, &[]),
            module.function_type(float)
        );
        let f = module.function_type_with(float, &[int, float]);
        assert_eq!(module.function_type_with(float, &[int, float]), f);
        assert_ne!(module.function_type_with(float, &[int, int]), f);
    }

    #[test]
    fn composite_constants_are_deduplicated() {
        let mut module = Module::new();
        let float = module.float();
        let zero = module.float_constant(0.0);
        let one = module.float_constant(1.0);
        for size in 2..=4 {
            let ty = module.vector(float, size);
            let mut ids = vec![zero; size as usize];
            let a = module.constant_composite(ty, &ids);
            assert_eq!(a, module.constant_composite(ty, &ids));
            ids[size as usize - 1] = one;
            let b = module.constant_composite(ty, &ids);
            assert_ne!(a, b);
            assert!(module
                .composite_constants()
                .any(|(id, parts)| id == b && parts == ids));
        }
    }
}
