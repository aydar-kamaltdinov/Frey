//! Xenos shader microcode → SPIR-V (Obsidian "Frey/10 GPU Xenos").
//!
//! Semantics, by source:
//! - Layout: Mesa freedreno `instr-a2xx.h` (`frey_gpu::shader::ucode`).
//! - ALU: a vector and a scalar operation per instruction, both reading their sources before
//!   either writes. 3-source vector ops: `src1 * src2 + src3` (MULADD; Mesa's listings of NFS
//!   blur shaders accumulate this way), conditionals compare src1 with 0 (assumption). Scalar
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
//! - set 0, binding 1: storage buffer of vertex words (VS)
//! - set 0, binding 2 + n: sampler2D of the n-th texture the shader uses ([`Translated::textures`])
//! - push constants (VS, [`PUSH_BYTES`]): vec4 (Ax, Bx, Ay, By), vec4 (Az, Bz, xy as is, z as is),
//!   uvec4 slots[2]. Vulkan clip x = ndc * w with ndc = (x / w or x) * Ax + Bx (same for y, z).
//!
//! What is not translated yet fails with a reason (the draw is dropped and reported once).

use frey_gpu::shader::disasm::{slots, Stage};
use frey_gpu::shader::ucode::*;

use crate::spirv::{glsl, op, value, Id, Module};

pub const BINDING_CONSTANTS: u32 = 0;
pub const BINDING_VERTICES: u32 = 1;
pub const BINDING_FIRST_TEXTURE: u32 = 2;
/// Float constants of one stage; pixel shader constants follow the vertex shader's
pub const STAGE_CONSTANTS: u32 = 256;
pub const CONSTANT_VECTORS: u32 = 2 * STAGE_CONSTANTS;
/// Vertex buffers (fetch constants) one shader may use
pub const VERTEX_SLOTS: usize = 8;
pub const PUSH_BYTES: u32 = 64;
/// Registers a shader addresses (6-bit fields)
const REGISTERS: u32 = 64;
pub const INTERPOLANTS: u32 = 16;
pub const COLOR_TARGETS: u32 = 4;

const EXPORT_POSITION: u32 = 62;
const EXPORT_POINT_SIZE: u32 = 63;
/// Mini vertex fetches reuse the previous fetch's constant and stride (gpu-005 `is_mini`)
const VERTEX_FETCH_MINI_BIT: u32 = 32 + 30;

/// a2xx_sq_surfaceformat values the vertex fetch converts
mod format {
    pub const K_8_8_8_8: u32 = 6;
    pub const K_32_FLOAT: u32 = 36;
    pub const K_32_32_FLOAT: u32 = 37;
    pub const K_32_32_32_32_FLOAT: u32 = 38;
    pub const K_32_32_32_FLOAT: u32 = 57;
}

/// The scalar opcode of ALU instructions without a scalar operation
const SCALAR_NONE: u32 = 63;

/// Fetch destination selects
const SELECT_ZERO: u32 = 4;
const SELECT_ONE: u32 = 5;
const SELECT_KEEP: u32 = 7;

/// A translated shader and what the renderer must bind for it.
#[derive(Clone, Debug)]
pub struct Translated {
    pub spirv: Vec<u32>,
    /// Vertex fetch constant numbers, in slot order (push constant slot bases)
    pub vertex_slots: Vec<u32>,
    /// Per slot: words read per vertex (largest stride, and offset + size of any fetch)
    pub vertex_words: Vec<u32>,
    /// Per slot: the stride in words the shader indexes with
    pub vertex_strides: Vec<u32>,
    /// The first vertex fetch (usually the position): slot and word offset, when it is floats
    pub position_fetch: Option<(usize, u32)>,
    /// Texture fetch constant numbers, in binding order
    pub textures: Vec<u32>,
    /// VS: interpolants written (bit n = export n)
    pub interpolants: u32,
    /// PS: color targets written
    pub colors: u32,
}

/// Translates `words` for `stage`. A pixel shader is built against the interpolants the
/// vertex shader writes (`interpolants`, from its [`Translated`]).
pub fn translate(words: &[u32], stage: Stage, interpolants: u32) -> Result<Translated, String> {
    let slots = slots(words);
    let cfs: Vec<Cf> = slots.iter().flat_map(|slot| cf_pair(*slot)).collect();
    let mut builder = Builder::new(stage, interpolants);
    let mut ended = false;
    for clause in cfs {
        let opcode = clause.opcode();
        match opcode {
            CfOpcode::Nop | CfOpcode::Alloc | CfOpcode::MarkVsFetchDone => {}
            CfOpcode::Exec | CfOpcode::ExecEnd => {
                let mut sequence = clause.exec_sequence();
                for i in 0..clause.exec_count() {
                    let address = (clause.exec_address() + i) as usize;
                    let slot = *slots
                        .get(address)
                        .ok_or_else(|| format!("instruction {address} past the end"))?;
                    if sequence & 1 != 0 {
                        builder.fetch(Fetch(slot))?;
                    } else {
                        builder.alu(Alu(slot))?;
                    }
                    sequence >>= 2;
                }
                if opcode.is_end() {
                    ended = true;
                    break;
                }
            }
            other => return Err(format!("control flow {other:?}")),
        }
    }
    if !ended {
        return Err("no EXEC_END".into());
    }
    Ok(builder.finish())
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
    raw_position: Id,
    raw_point_size: Id,
    constants: Id,
    vertices: Id,
    push: Id,
    vertex_index: Id,
    /// Outputs by location: VS interpolants, PS colors
    outputs: Vec<Id>,
    position: Id,
    /// PS inputs: (location, variable)
    inputs: Vec<(u32, Id)>,
    interface: Vec<Id>,
    /// Texture fetch constant → (binding index, variable, sampled image type)
    samplers: Vec<(u32, Id, Id)>,
    vertex_slots: Vec<u32>,
    vertex_words: Vec<u32>,
    vertex_strides: Vec<u32>,
    position_fetch: Option<(usize, u32)>,
    last_fetch: Option<(u32, u32)>,
    interpolants_written: u32,
    colors_written: u32,
    main: Id,
    /// Code of `main` after its variables (SPIR-V wants these first): (opcode, operands)
    body: Vec<(u16, Vec<u32>)>,
}

impl Builder {
    fn new(stage: Stage, interpolants: u32) -> Self {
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
        let previous = m.id();
        let raw_position = m.id();
        let raw_point_size = m.id();
        // Constants: uniform block { vec4 c[512] }
        let array = m.array(vec4, CONSTANT_VECTORS);
        m.decorate(array, value::DECORATION_ARRAY_STRIDE, &[16]);
        let block = m.structure(&[array]);
        m.decorate(block, value::DECORATION_BLOCK, &[]);
        m.member_decorate(block, 0, value::DECORATION_OFFSET, &[0]);
        let pointer = m.pointer(value::STORAGE_UNIFORM, block);
        let constants = m.global(pointer, value::STORAGE_UNIFORM);
        m.decorate(constants, value::DECORATION_DESCRIPTOR_SET, &[0]);
        m.decorate(constants, value::DECORATION_BINDING, &[BINDING_CONSTANTS]);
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
            raw_position,
            raw_point_size,
            constants,
            vertices: 0,
            push: 0,
            vertex_index: 0,
            outputs: Vec::new(),
            position: 0,
            inputs: Vec::new(),
            // SPIR-V 1.0: the entry point lists inputs and outputs only
            interface: Vec::new(),
            samplers: Vec::new(),
            vertex_slots: Vec::new(),
            vertex_words: Vec::new(),
            vertex_strides: Vec::new(),
            position_fetch: None,
            last_fetch: None,
            interpolants_written: 0,
            colors_written: 0,
            main,
            body: Vec::new(),
        };
        builder.declare_interface(interpolants);
        builder
    }

    fn declare_interface(&mut self, interpolants: u32) {
        let vec4 = self.vec4;
        let output = self.m.pointer(value::STORAGE_OUTPUT, vec4);
        match self.stage {
            Stage::Vertex => {
                self.position = self.m.global(output, value::STORAGE_OUTPUT);
                self.m.decorate(
                    self.position,
                    value::DECORATION_BUILT_IN,
                    &[value::BUILT_IN_POSITION],
                );
                self.interface.push(self.position);
                for location in 0..INTERPOLANTS {
                    let variable = self.m.global(output, value::STORAGE_OUTPUT);
                    self.m
                        .decorate(variable, value::DECORATION_LOCATION, &[location]);
                    self.outputs.push(variable);
                    self.interface.push(variable);
                }
                let input_int = self.m.pointer(value::STORAGE_INPUT, self.int);
                self.vertex_index = self.m.global(input_int, value::STORAGE_INPUT);
                self.m.decorate(
                    self.vertex_index,
                    value::DECORATION_BUILT_IN,
                    &[value::BUILT_IN_VERTEX_INDEX],
                );
                self.interface.push(self.vertex_index);
                // Vertex words: buffer block { uint words[] } (SPIR-V 1.0 storage buffer)
                let runtime = self.m.runtime_array(self.uint);
                self.m
                    .decorate(runtime, value::DECORATION_ARRAY_STRIDE, &[4]);
                let block = self.m.structure(&[runtime]);
                self.m.decorate(block, value::DECORATION_BUFFER_BLOCK, &[]);
                self.m
                    .member_decorate(block, 0, value::DECORATION_OFFSET, &[0]);
                let pointer = self.m.pointer(value::STORAGE_UNIFORM, block);
                self.vertices = self.m.global(pointer, value::STORAGE_UNIFORM);
                self.m
                    .decorate(self.vertices, value::DECORATION_DESCRIPTOR_SET, &[0]);
                self.m.decorate(
                    self.vertices,
                    value::DECORATION_BINDING,
                    &[BINDING_VERTICES],
                );
                // Push constants
                let uvec4 = self.m.vector(self.uint, 4);
                let slots = self.m.array(uvec4, 2);
                self.m
                    .decorate(slots, value::DECORATION_ARRAY_STRIDE, &[16]);
                let push = self.m.structure(&[vec4, vec4, slots]);
                self.m.decorate(push, value::DECORATION_BLOCK, &[]);
                for (member, offset) in [(0, 0), (1, 16), (2, 32)] {
                    self.m
                        .member_decorate(push, member, value::DECORATION_OFFSET, &[offset]);
                }
                let pointer = self.m.pointer(value::STORAGE_PUSH_CONSTANT, push);
                self.push = self.m.global(pointer, value::STORAGE_PUSH_CONSTANT);
            }
            Stage::Pixel => {
                for location in 0..COLOR_TARGETS {
                    let variable = self.m.global(output, value::STORAGE_OUTPUT);
                    self.m
                        .decorate(variable, value::DECORATION_LOCATION, &[location]);
                    self.outputs.push(variable);
                    self.interface.push(variable);
                }
                let input = self.m.pointer(value::STORAGE_INPUT, vec4);
                for location in 0..INTERPOLANTS {
                    if interpolants & (1 << location) == 0 {
                        continue;
                    }
                    let variable = self.m.global(input, value::STORAGE_INPUT);
                    self.m
                        .decorate(variable, value::DECORATION_LOCATION, &[location]);
                    self.inputs.push((location, variable));
                    self.interface.push(variable);
                }
            }
        }
    }

    // Code buffering

    fn code(&mut self, opcode: u16, operands: &[u32]) {
        self.body.push((opcode, operands.to_vec()));
    }

    fn compute(&mut self, opcode: u16, result_type: Id, operands: &[u32]) -> Id {
        let id = self.m.id();
        let mut words = vec![result_type, id];
        words.extend_from_slice(operands);
        self.body.push((opcode, words));
        id
    }

    fn glsl(&mut self, result_type: Id, instruction: u32, operands: &[Id]) -> Id {
        let import = self.m.glsl();
        let mut words = vec![import, instruction];
        words.extend_from_slice(operands);
        self.compute(op::EXT_INST, result_type, &words)
    }

    fn label(&mut self, id: Id) {
        self.code(op::LABEL, &[id]);
    }

    // Values

    fn fconst(&mut self, value: f32) -> Id {
        self.m.float_constant(value)
    }

    fn vconst(&mut self, values: [f32; 4]) -> Id {
        let ids: Vec<Id> = values.iter().map(|&v| self.fconst(v)).collect();
        let vec4 = self.vec4;
        self.compute(op::COMPOSITE_CONSTRUCT, vec4, &ids)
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
        let float = self.float;
        self.compute(op::COMPOSITE_EXTRACT, float, &[vector, index])
    }

    fn binary(&mut self, opcode: u16, a: Id, b: Id) -> Id {
        let vec4 = self.vec4;
        self.compute(opcode, vec4, &[a, b])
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

    /// Discards the pixel when `condition` (bool) holds.
    fn kill_if(&mut self, condition: Id) {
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

    fn load_register(&mut self, index: u32) -> Id {
        let pointer = self.register_pointer(index);
        let vec4 = self.vec4;
        self.compute(op::LOAD, vec4, &[pointer])
    }

    fn load_constant(&mut self, index: u32) -> Id {
        let index = index
            + if self.stage == Stage::Pixel {
                STAGE_CONSTANTS
            } else {
                0
            };
        let pointer = self.m.pointer(value::STORAGE_UNIFORM, self.vec4);
        let zero = self.m.int_constant(0);
        let index = self.m.int_constant(index as i32);
        let constants = self.constants;
        let element = self.compute(op::ACCESS_CHAIN, pointer, &[constants, zero, index]);
        let vec4 = self.vec4;
        self.compute(op::LOAD, vec4, &[element])
    }

    fn shuffle(&mut self, vector: Id, channels: [u32; 4]) -> Id {
        if channels == [0, 1, 2, 3] {
            return vector;
        }
        let vec4 = self.vec4;
        let mut operands = vec![vector, vector];
        operands.extend_from_slice(&channels);
        self.compute(op::VECTOR_SHUFFLE, vec4, &operands)
    }

    fn source(&mut self, alu: Alu, number: u32) -> Result<Id, String> {
        let source = alu.source(number);
        let raw = if source.temporary {
            self.load_register(source.index)
        } else {
            if alu.relative_address() {
                return Err("relative constant addressing".into());
            }
            self.load_constant(source.index)
        };
        let mut value = self.shuffle(raw, source.channels());
        let vec4 = self.vec4;
        if source.absolute {
            value = self.glsl(vec4, glsl::F_ABS, &[value]);
        }
        if source.negate {
            value = self.compute(op::F_NEGATE, vec4, &[value]);
        }
        Ok(value)
    }

    /// Writes `value` (vec4) to the channels of `mask` of a register or export.
    fn write(&mut self, index: u32, mask: u32, export: bool, value: Id) -> Result<(), String> {
        if mask == 0 {
            return Ok(());
        }
        let target = if export {
            self.export_target(index)?
        } else {
            self.register_pointer(index)
        };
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
        self.code(op::STORE, &[target, merged]);
        Ok(())
    }

    fn export_target(&mut self, index: u32) -> Result<Id, String> {
        match (self.stage, index) {
            (Stage::Vertex, EXPORT_POSITION) => Ok(self.raw_position),
            (Stage::Vertex, EXPORT_POINT_SIZE) => Ok(self.raw_point_size),
            (Stage::Vertex, n) if n < INTERPOLANTS => {
                self.interpolants_written |= 1 << n;
                Ok(self.outputs[n as usize])
            }
            (Stage::Pixel, n) if n < COLOR_TARGETS => {
                self.colors_written |= 1 << n;
                Ok(self.outputs[n as usize])
            }
            (stage, n) => Err(format!("{stage:?} export {n}")),
        }
    }

    // ALU

    fn alu(&mut self, alu: Alu) -> Result<(), String> {
        if alu.predicate_select() & 2 != 0 {
            return Err("predicated ALU".into());
        }
        // Relative addressing applies to registers; NFS sets the scalar bit on an export
        // (RETAIN_PREV export0.w), where no register is addressed — ignored there
        if !alu.export() && (alu.vector_dest_relative() || alu.scalar_dest_relative()) {
            return Err("relative destination".into());
        }
        let vector_opcode = alu.vector_opcode();
        let scalar_opcode = alu.scalar_opcode();
        let (_, source_count) = VECTOR_OPCODES[vector_opcode as usize];
        let vector_active = alu.vector_write_mask() != 0 || matches!(vector_opcode, 24..=27);
        let scalar_active = scalar_opcode != SCALAR_NONE;
        // Read every source first: vector and scalar results are written together
        let src1 = if vector_active && source_count >= 1 {
            Some(self.source(alu, 1)?)
        } else {
            None
        };
        let src2 = if vector_active && source_count >= 2 {
            Some(self.source(alu, 2)?)
        } else {
            None
        };
        let src3 = if (vector_active && source_count == 3) || scalar_active {
            Some(self.source(alu, 3)?)
        } else {
            None
        };
        let vector = if vector_active {
            self.vector_operation(vector_opcode, src1, src2, src3)?
        } else {
            None
        };
        let scalar = if scalar_active {
            self.scalar_operation(scalar_opcode, src3.expect("scalar source"))?
        } else {
            None
        };
        if let Some(mut result) = vector {
            if alu.vector_clamp() {
                let (zero, one) = (self.vconst([0.0; 4]), self.vconst([1.0; 4]));
                let vec4 = self.vec4;
                result = self.glsl(vec4, glsl::F_CLAMP, &[result, zero, one]);
            }
            self.write(
                alu.vector_dest(),
                alu.vector_write_mask(),
                alu.export(),
                result,
            )?;
        }
        if let Some(mut result) = scalar {
            if alu.scalar_clamp() {
                let (zero, one) = (self.fconst(0.0), self.fconst(1.0));
                let float = self.float;
                result = self.glsl(float, glsl::F_CLAMP, &[result, zero, one]);
            }
            self.code(op::STORE, &[self.previous, result]);
            let splat = self.splat(result);
            self.write(
                alu.scalar_dest(),
                alu.scalar_write_mask(),
                alu.export(),
                splat,
            )?;
        }
        Ok(())
    }

    fn vector_operation(
        &mut self,
        opcode: u32,
        a: Option<Id>,
        b: Option<Id>,
        c: Option<Id>,
    ) -> Result<Option<Id>, String> {
        let vec4 = self.vec4;
        let float = self.float;
        let (a, b, c) = (a.unwrap_or(0), b.unwrap_or(0), c.unwrap_or(0));
        let result = match opcode {
            0 => self.binary(op::F_ADD, a, b),
            1 => self.binary(op::F_MUL, a, b),
            2 => self.glsl(vec4, glsl::F_MAX, &[a, b]),
            3 => self.glsl(vec4, glsl::F_MIN, &[a, b]),
            4..=7 => {
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_GREATER_THAN,
                    op::F_ORD_GREATER_THAN_EQUAL,
                    op::F_ORD_NOT_EQUAL,
                ][opcode as usize - 4];
                let condition = self.compare(compare, a, b, true);
                self.select_one(condition, true)
            }
            8 => self.glsl(vec4, glsl::FRACT, &[a]),
            9 => self.glsl(vec4, glsl::TRUNC, &[a]),
            10 => self.glsl(vec4, glsl::FLOOR, &[a]),
            11 => {
                let product = self.binary(op::F_MUL, a, b);
                self.binary(op::F_ADD, product, c)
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
                self.compute(op::SELECT, vec4, &[condition, b, c])
            }
            15 => {
                let dot = self.compute(op::DOT, float, &[a, b]);
                self.splat(dot)
            }
            16 => {
                let mask = [1.0, 1.0, 1.0, 0.0];
                let mask = self.vconst(mask);
                let masked = self.binary(op::F_MUL, a, mask);
                let dot = self.compute(op::DOT, float, &[masked, b]);
                self.splat(dot)
            }
            17 => {
                let mask = self.vconst([1.0, 1.0, 0.0, 0.0]);
                let masked = self.binary(op::F_MUL, a, mask);
                let dot = self.compute(op::DOT, float, &[masked, b]);
                let addend = self.component(c, 0);
                let sum = self.compute(op::F_ADD, float, &[dot, addend]);
                self.splat(sum)
            }
            19 => {
                let parts: Vec<Id> = (0..4).map(|i| self.component(a, i)).collect();
                let xy = self.glsl(float, glsl::F_MAX, &[parts[0], parts[1]]);
                let zw = self.glsl(float, glsl::F_MAX, &[parts[2], parts[3]]);
                let maximum = self.glsl(float, glsl::F_MAX, &[xy, zw]);
                self.splat(maximum)
            }
            24..=27 => {
                if self.stage != Stage::Pixel {
                    return Err("vector kill outside a pixel shader".into());
                }
                let compare = [
                    op::F_ORD_EQUAL,
                    op::F_ORD_GREATER_THAN,
                    op::F_ORD_GREATER_THAN_EQUAL,
                    op::F_ORD_NOT_EQUAL,
                ][opcode as usize - 24];
                let condition = self.compare(compare, a, b, true);
                let boolean = self.boolean;
                let any = self.compute(op::ANY, boolean, &[condition]);
                self.kill_if(any);
                self.select_one(condition, true)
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

    fn scalar_operation(&mut self, opcode: u32, source: Id) -> Result<Option<Id>, String> {
        let float = self.float;
        // One operand from W, two from Z and W
        let a = self.component(source, 3);
        let (z, w) = (self.component(source, 2), a);
        let previous = self.compute(op::LOAD, float, &[self.previous]);
        let zero = self.fconst(0.0);
        let one = self.fconst(1.0);
        let result = match opcode {
            0 => self.compute(op::F_ADD, float, &[z, w]),
            1 => self.compute(op::F_ADD, float, &[a, previous]),
            2 => self.compute(op::F_MUL, float, &[z, w]),
            3 => self.compute(op::F_MUL, float, &[a, previous]),
            5 => self.glsl(float, glsl::F_MAX, &[z, w]),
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
            11 => self.glsl(float, glsl::FRACT, &[a]),
            12 => self.glsl(float, glsl::TRUNC, &[a]),
            13 => self.glsl(float, glsl::FLOOR, &[a]),
            14 => self.glsl(float, glsl::EXP2, &[a]),
            15 | 16 => self.glsl(float, glsl::LOG2, &[a]),
            17..=19 => self.compute(op::F_DIV, float, &[one, a]),
            20..=22 => self.glsl(float, glsl::INVERSE_SQRT, &[a]),
            25 => self.compute(op::F_SUB, float, &[z, w]),
            26 => self.compute(op::F_SUB, float, &[a, previous]),
            35..=39 => {
                if self.stage != Stage::Pixel {
                    return Err("scalar kill outside a pixel shader".into());
                }
                let (compare, reference) = match opcode {
                    35 => (op::F_ORD_EQUAL, zero),
                    36 => (op::F_ORD_GREATER_THAN, zero),
                    37 => (op::F_ORD_GREATER_THAN_EQUAL, zero),
                    38 => (op::F_ORD_NOT_EQUAL, zero),
                    _ => (op::F_ORD_EQUAL, one),
                };
                let condition = self.compare(compare, a, reference, false);
                self.kill_if(condition);
                self.select_one(condition, false)
            }
            40 => self.glsl(float, glsl::SQRT, &[a]),
            48 => self.glsl(float, glsl::SIN, &[a]),
            49 => self.glsl(float, glsl::COS, &[a]),
            50 => previous,
            other => return Err(format!("scalar {}", SCALAR_OPCODES[other as usize])),
        };
        Ok(Some(result))
    }

    // Fetch

    fn fetch(&mut self, fetch: Fetch) -> Result<(), String> {
        if fetch.predicate_select() {
            return Err("predicated fetch".into());
        }
        match fetch.opcode() {
            FETCH_VERTEX => self.vertex_fetch(fetch),
            FETCH_TEXTURE => self.texture_fetch(fetch),
            other => Err(format!("fetch opcode {other}")),
        }
    }

    /// Writes fetched `components` (up to 4 floats, missing as 0, 0, 0, 1) through the
    /// destination swizzle.
    fn write_fetched(&mut self, fetch: Fetch, components: &[Id]) -> Result<(), String> {
        let defaults = [0.0, 0.0, 0.0, 1.0];
        let mut values = Vec::with_capacity(4);
        let mut mask = 0;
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
                    values.push(self.fconst(0.0));
                    continue;
                }
                other => return Err(format!("fetch destination select {other}")),
            };
            mask |= 1 << channel;
            values.push(value);
        }
        let vec4 = self.vec4;
        let vector = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &values);
        self.write(fetch.dest_register(), mask, false, vector)
    }

    fn vertex_fetch(&mut self, fetch: Fetch) -> Result<(), String> {
        if self.stage != Stage::Vertex {
            return Err("vertex fetch in a pixel shader".into());
        }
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
                self.vertex_slots.len() - 1
            }
            None => return Err("too many vertex buffers".into()),
        };
        let (int, uint, float) = (self.int, self.uint, self.float);
        // index = round(R[src].swizzle)
        let source = self.load_register(fetch.source_register());
        let index = self.component(source, fetch.vertex_source_swizzle());
        let rounded = self.glsl(float, glsl::ROUND_EVEN, &[index]);
        let index = self.compute(op::CONVERT_F_TO_U, uint, &[rounded]);
        // base = push.slots[slot / 4][slot % 4]
        let pointer = self.m.pointer(value::STORAGE_PUSH_CONSTANT, uint);
        let (member, row, column) = (
            self.m.int_constant(2),
            self.m.int_constant(slot as i32 / 4),
            self.m.int_constant(slot as i32 % 4),
        );
        let push = self.push;
        let base_pointer = self.compute(op::ACCESS_CHAIN, pointer, &[push, member, row, column]);
        let base = self.compute(op::LOAD, uint, &[base_pointer]);
        let stride = self.m.uint_constant(stride);
        let scaled = self.compute(op::I_MUL, uint, &[index, stride]);
        let offset = self.m.uint_constant(fetch.vertex_offset());
        let first = self.compute(op::I_ADD, uint, &[base, scaled]);
        let first = self.compute(op::I_ADD, uint, &[first, offset]);
        let word = |builder: &mut Builder, k: u32| -> Id {
            let k = builder.m.uint_constant(k);
            let address = builder.compute(op::I_ADD, uint, &[first, k]);
            let pointer = builder.m.pointer(value::STORAGE_UNIFORM, uint);
            let zero = builder.m.int_constant(0);
            let vertices = builder.vertices;
            let element = builder.compute(op::ACCESS_CHAIN, pointer, &[vertices, zero, address]);
            builder.compute(op::LOAD, uint, &[element])
        };
        let format_words = match fetch.vertex_format() {
            format::K_32_32_FLOAT => 2,
            format::K_32_32_32_FLOAT => 3,
            format::K_32_32_32_32_FLOAT => 4,
            _ => 1,
        };
        let used = stride.max(fetch.vertex_offset() + format_words);
        if self.position_fetch.is_none() && fetch.vertex_format() != format::K_8_8_8_8 {
            self.position_fetch = Some((slot, fetch.vertex_offset()));
        }
        self.vertex_words[slot] = self.vertex_words[slot].max(used);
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
                        let bits = word(self, k);
                        self.compute(op::BITCAST, float, &[bits])
                    })
                    .collect()
            }
            format::K_8_8_8_8 => {
                let bits = word(self, 0);
                let signed = fetch.vertex_signed();
                (0..4)
                    .map(|k| {
                        let (offset, count) = (self.m.int_constant(8 * k), self.m.int_constant(8));
                        let value = if signed {
                            let bits = self.compute(op::BITCAST, int, &[bits]);
                            let field =
                                self.compute(op::BIT_FIELD_S_EXTRACT, int, &[bits, offset, count]);
                            self.compute(op::CONVERT_S_TO_F, float, &[field])
                        } else {
                            let field =
                                self.compute(op::BIT_FIELD_U_EXTRACT, uint, &[bits, offset, count]);
                            self.compute(op::CONVERT_U_TO_F, float, &[field])
                        };
                        if fetch.vertex_integer() {
                            value
                        } else {
                            let scale = self.fconst(if signed { 1.0 / 127.0 } else { 1.0 / 255.0 });
                            let scaled = self.compute(op::F_MUL, float, &[value, scale]);
                            let (low, high) = (self.fconst(-1.0), self.fconst(1.0));
                            self.glsl(float, glsl::F_CLAMP, &[scaled, low, high])
                        }
                    })
                    .collect()
            }
            other => return Err(format!("vertex format {other}")),
        };
        self.write_fetched(fetch, &components)
    }

    fn texture_fetch(&mut self, fetch: Fetch) -> Result<(), String> {
        if self.stage != Stage::Pixel {
            return Err("texture fetch in a vertex shader".into());
        }
        if fetch.texture_unnormalized() {
            return Err("unnormalized texture coordinates".into());
        }
        let constant = fetch.texture_constant();
        let (variable, sampled_type) = match self.samplers.iter().find(|s| s.0 == constant) {
            Some(&(_, variable, sampled)) => (variable, sampled),
            None => {
                let binding = BINDING_FIRST_TEXTURE + self.samplers.len() as u32;
                let sampled = self.m.sampled_image_2d();
                let pointer = self.m.pointer(value::STORAGE_UNIFORM_CONSTANT, sampled);
                let variable = self.m.global(pointer, value::STORAGE_UNIFORM_CONSTANT);
                self.m
                    .decorate(variable, value::DECORATION_DESCRIPTOR_SET, &[0]);
                self.m
                    .decorate(variable, value::DECORATION_BINDING, &[binding]);
                self.samplers.push((constant, variable, sampled));
                (variable, sampled)
            }
        };
        let source = self.load_register(fetch.source_register());
        let swizzle = fetch.texture_source_swizzle();
        let (s, t) = (
            self.component(source, swizzle & 3),
            self.component(source, (swizzle >> 2) & 3),
        );
        let vec2 = self.m.vector(self.float, 2);
        let coordinates = self.compute(op::COMPOSITE_CONSTRUCT, vec2, &[s, t]);
        let image = self.compute(op::LOAD, sampled_type, &[variable]);
        let vec4 = self.vec4;
        let texel = self.compute(op::IMAGE_SAMPLE_IMPLICIT_LOD, vec4, &[image, coordinates]);
        let components: Vec<Id> = (0..4).map(|i| self.component(texel, i)).collect();
        self.write_fetched(fetch, &components)
    }

    // Assembly

    fn finish(mut self) -> Translated {
        let (void, vec4, float) = (self.void, self.vec4, self.float);
        let function_type = self.m.function_type(void);
        let register_array = self.m.array(vec4, REGISTERS);
        let registers_pointer = self.m.pointer(value::STORAGE_FUNCTION, register_array);
        let vec4_pointer = self.m.pointer(value::STORAGE_FUNCTION, vec4);
        let float_pointer = self.m.pointer(value::STORAGE_FUNCTION, float);
        let model = match self.stage {
            Stage::Vertex => value::EXECUTION_MODEL_VERTEX,
            Stage::Pixel => value::EXECUTION_MODEL_FRAGMENT,
        };
        let main = self.main;
        let interface = self.interface.clone();
        self.m.entry_point(model, main, "main", &interface);
        if self.stage == Stage::Pixel {
            self.m
                .execution_mode(main, value::EXECUTION_MODE_ORIGIN_UPPER_LEFT);
        }
        // Constants used by the prologue and epilogue must exist before the function
        let zero4 = [0.0f32; 4].map(|v| self.m.float_constant(v));
        let one = self.m.float_constant(1.0);
        let zero = zero4[0];
        let body = std::mem::take(&mut self.body);
        let prologue_start = self.body.len();
        self.prologue(zero, one);
        let prologue: Vec<_> = self.body.drain(prologue_start..).collect();
        self.epilogue();
        let epilogue = std::mem::take(&mut self.body);
        let (registers, previous, raw_position, raw_point_size) = (
            self.registers,
            self.previous,
            self.raw_position,
            self.raw_point_size,
        );
        let mut m = self.m;
        m.code(
            op::FUNCTION,
            &[void, main, value::FUNCTION_CONTROL_NONE, function_type],
        );
        let label = m.id();
        m.code(op::LABEL, &[label]);
        m.code(
            op::VARIABLE,
            &[registers_pointer, registers, value::STORAGE_FUNCTION],
        );
        m.code(
            op::VARIABLE,
            &[float_pointer, previous, value::STORAGE_FUNCTION],
        );
        m.code(
            op::VARIABLE,
            &[vec4_pointer, raw_position, value::STORAGE_FUNCTION],
        );
        m.code(
            op::VARIABLE,
            &[vec4_pointer, raw_point_size, value::STORAGE_FUNCTION],
        );
        for (opcode, operands) in prologue.iter().chain(&body).chain(&epilogue) {
            m.code(*opcode, operands);
        }
        m.code(op::RETURN, &[]);
        m.code(op::FUNCTION_END, &[]);
        Translated {
            spirv: m.finish(),
            vertex_slots: self.vertex_slots,
            vertex_words: self.vertex_words,
            vertex_strides: self.vertex_strides,
            position_fetch: self.position_fetch,
            textures: self.samplers.iter().map(|s| s.0).collect(),
            interpolants: self.interpolants_written,
            colors: self.colors_written,
        }
    }

    /// Registers start at 0; VS R0.x = vertex index, PS R(n) = interpolant n; position (0,0,0,1).
    fn prologue(&mut self, zero: Id, one: Id) {
        let vec4 = self.vec4;
        let zeros = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[zero, zero, zero, zero]);
        for register in 0..REGISTERS {
            let pointer = self.register_pointer(register);
            self.code(op::STORE, &[pointer, zeros]);
        }
        self.code(op::STORE, &[self.previous, zero]);
        let origin = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[zero, zero, zero, one]);
        self.code(op::STORE, &[self.raw_position, origin]);
        match self.stage {
            Stage::Vertex => {
                let int = self.int;
                let float = self.float;
                let index = self.compute(op::LOAD, int, &[self.vertex_index]);
                let index = self.compute(op::CONVERT_S_TO_F, float, &[index]);
                let r0 = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[index, zero, zero, zero]);
                let pointer = self.register_pointer(0);
                self.code(op::STORE, &[pointer, r0]);
            }
            Stage::Pixel => {
                for (location, variable) in self.inputs.clone() {
                    let value = self.compute(op::LOAD, vec4, &[variable]);
                    let pointer = self.register_pointer(location);
                    self.code(op::STORE, &[pointer, value]);
                }
            }
        }
    }

    /// VS: gl_Position from the raw position and the push-constant transform.
    fn epilogue(&mut self) {
        if self.stage != Stage::Vertex {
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
            let divided = self.compute(op::F_DIV, float, &[value, w]);
            let as_is = self.component(as_is.0, as_is.1);
            let chosen = self.glsl(float, glsl::F_MIX, &[divided, value, as_is]);
            let scale = self.component(scale.0, scale.1);
            let offset = self.component(offset.0, offset.1);
            let scaled = self.compute(op::F_MUL, float, &[chosen, scale]);
            let ndc = self.compute(op::F_ADD, float, &[scaled, offset]);
            clip.push(self.compute(op::F_MUL, float, &[ndc, w]));
        }
        clip.push(w);
        let position = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &clip);
        self.code(op::STORE, &[self.position, position]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NFS's position + color vertex shader and pass-through pixel shader (FREY_DUMP_SHADERS)
    const VERTEX: [u32; 24] = [
        0x30052003, 0x00001200, 0xc4000000, 0x00001005, 0x00001200, 0xc2000000, 0x00001006,
        0x10071200, 0x22000000, 0x30081000, 0x00393a88, 0x00000007, 0x00080000, 0x40263688,
        0x00000300, 0xc80f8000, 0x00000000, 0xc2000000, 0xc80f803e, 0x00000000, 0xc2010100,
        0xc8000000, 0x00000000, 0x02000000,
    ];

    fn validate(words: &[u32]) {
        let directory = std::env::temp_dir().join(format!("frey-spirv-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("shader.spv");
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

    #[test]
    fn nfs_vertex_shader_translates_and_validates() {
        let translated = translate(&VERTEX, Stage::Vertex, 0).unwrap();
        assert_eq!(translated.vertex_slots, vec![0]);
        assert_eq!(translated.interpolants, 1);
        validate(&translated.spirv);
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
            match translate(&words, stage, 0xFFFF) {
                Ok(translated) => {
                    validate(&translated.spirv);
                    eprintln!(
                        "ok   {name}: textures {:?} vertex slots {:?}",
                        translated.textures, translated.vertex_slots
                    );
                }
                Err(reason) => failures.push(format!("fail {name}: {reason}")),
            }
        }
        for failure in &failures {
            eprintln!("{failure}");
        }
    }
}
