// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The Xenos shader interpreter: one vertex and one pixel shader that run any shader's
//! microcode from a program buffer (`interpreter/common.glsl`), so a draw with a new shader
//! pair can be drawn at once while its own pipeline is made (the driver takes 50–500 ms per
//! pipeline on Adreno; Dolphin's ubershaders and RPCS3's shader interpreter answer the same
//! problem).
//!
//! The modules are compiled from the GLSL beside this file by `interpreter/build.sh` and
//! embedded. Their interface is the translator's (`shader.rs`) plus set 0 binding
//! `BINDING_PROGRAMS` and push constants up to `PUSH_BYTES` (the program entries).

use ash::vk;

/// Set 0: the interpreter's programs, { uint words[] }
pub const BINDING_PROGRAMS: u32 = 4;
/// Push constants of graphics pipelines: the translator's `shader::PUSH_BYTES` (80), a
/// uvec4 (vertex program entry, pixel program entry, PA_SU_VTX_CNTL.ROUND_MODE, -), and
/// two vec4s (`vport`, `su_vtx`) for pre-window-offset subpixel quantization (128 bytes total)
pub const PUSH_BYTES: u32 = crate::shader::PUSH_BYTES + 48;

const VERTEX_SPIRV: &[u8] = include_bytes!("interpreter/vertex.spv");
const PIXEL_SPIRV: &[u8] = include_bytes!("interpreter/pixel.spv");
const PIXEL_DEPTH_SPIRV: &[u8] = include_bytes!("interpreter/pixel_depth.spv");

pub(crate) const SHOW_DISABLED: [i32; 3] = [-1, -1, 0.0625f32.to_bits() as i32];

/// The specialization constants used by the interpreter's pixel shader.
pub(crate) fn show_constants(selector: &str, scale: f32) -> Option<[i32; 3]> {
    let (name, component) = match selector.split_once('.') {
        Some((name, "x")) => (name, 0),
        Some((name, "y")) => (name, 1),
        Some((name, "z")) => (name, 2),
        Some((name, "w")) => (name, 3),
        Some(_) => return None,
        None => (selector, -1),
    };
    const COLOR_EXPORT: i32 = 64;
    let register = if name == "e0" {
        COLOR_EXPORT
    } else {
        let register: i32 = name.strip_prefix('r')?.parse().ok()?;
        (0..COLOR_EXPORT).contains(&register).then_some(register)?
    };
    Some([register, component, scale.to_bits() as i32])
}

/// The interpreter's shader modules
#[derive(Clone, Copy)]
pub(crate) struct Interpreter {
    pub vertex: vk::ShaderModule,
    pub pixel: vk::ShaderModule,
    /// The pixel shader that exports depth (gl_FragDepth: no early depth test)
    pub pixel_depth: vk::ShaderModule,
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

impl Interpreter {
    pub(crate) fn new(device: &ash::Device) -> Result<Self, String> {
        let module = |bytes: &[u8]| {
            let code = words(bytes);
            // SAFETY: SPIR-V validated by build.sh (spirv-val)
            unsafe {
                device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
            }
            .map_err(|e| format!("interpreter module: {e}"))
        };
        Ok(Self {
            vertex: module(VERTEX_SPIRV)?,
            pixel: module(PIXEL_SPIRV)?,
            pixel_depth: module(PIXEL_DEPTH_SPIRV)?,
        })
    }

    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: no pipeline is being made from them (the renderer finished its pool)
        unsafe {
            device.destroy_shader_module(self.vertex, None);
            device.destroy_shader_module(self.pixel, None);
            device.destroy_shader_module(self.pixel_depth, None);
        }
    }
}

// --- Programs -----------------------------------------------------------------------------

/// Words of one program entry (`ENTRY_WORDS` in common.glsl): head, the three instruction
/// words, four words resolved here
pub const ENTRY_WORDS: usize = 8;
const KIND_ALU: u32 = 0;
const KIND_VERTEX_FETCH: u32 = 1;
const KIND_TEXTURE_FETCH: u32 = 2;
const KIND_SET_LOD: u32 = 3;
const KIND_GRADIENTS: u32 = 4;
const KIND_WEIGHTS: u32 = 5;
const KIND_JUMP: u32 = 6;
const KIND_END_CLAUSE: u32 = 7;
const KIND_STOP: u32 = 8;
const GUARD_PREDICATE: u32 = 1 << 8;
const GUARD_WANTED: u32 = 1 << 9;
const GUARD_SKIP: u32 = 1 << 10;
const SKIP_ALL: u32 = i32::MAX as u32;

/// Xenos fetch opcodes the interpreter runs (`shader.rs`)
const FETCH_SET_TEXTURE_LOD: u32 = 24;
const FETCH_GET_WEIGHTS: u32 = 19;
const FETCH_GET_GRADIENTS: u32 = 18;
/// Exports the interpreter does not run (memory export) and the pixel shader's depth
const EXPORT_MEMORY_FIRST: u32 = 32;
const EXPORT_MEMORY_LAST: u32 = 37;
const EXPORT_DEPTH: u32 = 61;

/// A shader prepared for the interpreter
#[derive(Clone, Debug, Default)]
pub(crate) struct Program {
    /// Entries of `ENTRY_WORDS` words. Pixel programs have a PARAM_GEN header before
    /// their instructions. The last instruction is a stop in both stages.
    pub words: Vec<u32>,
    /// The pixel shader exports depth (`Interpreter::pixel_depth`)
    pub writes_depth: bool,
}

/// What `lower` needs from the shader's translation: the order of its vertex buffers and
/// textures (the interpreter binds the same descriptors as the translated pipeline)
pub(crate) struct Layout<'a> {
    pub vertex_slots: &'a [u32],
    pub textures: &'a [u32],
    /// Fetch constants drawn as 3D or cube textures (bit per constant)
    pub volumes: u32,
    pub cubes: u32,
}

struct Lowering<'a> {
    stage: frey_gpu::shader::disasm::Stage,
    layout: &'a Layout<'a>,
    control: &'a crate::shader::ControlConstants,
    slots: Vec<frey_gpu::shader::ucode::Slot>,
    jumps: bool,
    loop_index: i32,
    last_fetch: Option<(u32, u32)>,
    out: Program,
    entries: u32,
}

impl Lowering<'_> {
    fn push(&mut self, head: u32, instruction: [u32; 3], aux: [u32; 4]) -> Result<(), String> {
        self.entries += 1;
        if self.entries > crate::shader::MAX_EMITTED_INSTRUCTIONS {
            return Err("program too long".into());
        }
        self.out.words.push(head);
        self.out.words.extend_from_slice(&instruction);
        self.out.words.extend_from_slice(&aux);
        Ok(())
    }

    fn words(slot: frey_gpu::shader::ucode::Slot) -> [u32; 3] {
        [slot.0 as u32, (slot.0 >> 32) as u32, (slot.0 >> 64) as u32]
    }

    /// The head guard of clause `index` (`unless_skipped`) plus its predicate, if any
    fn guard(&self, index: usize, predicate: Option<bool>) -> u32 {
        let mut head = 0;
        if self.jumps {
            head |= GUARD_SKIP | (index as u32) << 16;
        }
        if let Some(wanted) = predicate {
            head |= GUARD_PREDICATE | if wanted { GUARD_WANTED } else { 0 };
        }
        head
    }

    fn alu(&mut self, head: u32, slot: frey_gpu::shader::ucode::Slot) -> Result<(), String> {
        use frey_gpu::shader::ucode::Alu;
        let alu = Alu(slot);
        let mut words = Self::words(slot);
        if alu.export() {
            let (vector, scalar) = (alu.vector_dest(), alu.scalar_dest());
            for (dest, mask) in [
                (vector, alu.vector_write_mask()),
                (scalar, alu.scalar_write_mask()),
            ] {
                if mask != 0 && (EXPORT_MEMORY_FIRST..=EXPORT_MEMORY_LAST).contains(&dest) {
                    return Err("memory export".into());
                }
            }
            // The scalar result goes to the vector's export too (`alu_body`): GoW's depth
            // restore writes depth with `MAXs export61.x` and an empty vector mask
            if vector == EXPORT_DEPTH && (alu.vector_write_mask() | alu.scalar_write_mask()) != 0 {
                self.out.writes_depth = true;
            }
        } else {
            // Relative destinations r[n + aL]: resolved here, as loops are unrolled (`alu_body`)
            for (bit_dest, bit_relative) in [(0u32, 6u32), (8, 14)] {
                if words[0] >> bit_relative & 1 != 0 {
                    let dest = (words[0] >> bit_dest & 63) as i32 + self.loop_index;
                    if !(0..64).contains(&dest) {
                        return Err(format!("relative destination {dest}"));
                    }
                    words[0] = (words[0] & !(63 << bit_dest) & !(1 << bit_relative))
                        | (dest as u32) << bit_dest;
                }
            }
        }
        self.push(head | KIND_ALU, words, [0; 4])
    }

    fn fetch(&mut self, head: u32, slot: frey_gpu::shader::ucode::Slot) -> Result<(), String> {
        use frey_gpu::shader::disasm::Stage;
        use frey_gpu::shader::ucode::{Fetch, FETCH_TEXTURE, FETCH_VERTEX};
        let fetch = Fetch(slot);
        let words = Self::words(slot);
        let vertex = self.stage == Stage::Vertex;
        match fetch.opcode() {
            FETCH_VERTEX => {
                if !vertex {
                    return Err("vertex fetch in a pixel shader".into());
                }
                if fetch.vertex_exponent_adjust() != 0 {
                    return Err("vertex fetch exponent adjust".into());
                }
                let mini = fetch.0.bit(crate::shader::VERTEX_FETCH_MINI_BIT);
                let (constant, stride) = match (mini, self.last_fetch) {
                    (true, Some(previous)) => previous,
                    _ => (fetch.vertex_constant(), fetch.vertex_stride()),
                };
                self.last_fetch = Some((constant, stride));
                let slot_index =
                    self.layout
                        .vertex_slots
                        .iter()
                        .position(|&c| c == constant)
                        .ok_or("vertex buffer not in the translation")? as u32;
                use crate::shader::format;
                let (count, half, float32, fields) = match fetch.vertex_format() {
                    format::K_32_FLOAT => (1, false, true, vec![]),
                    format::K_32_32_FLOAT => (2, false, true, vec![]),
                    format::K_32_32_32_FLOAT => (3, false, true, vec![]),
                    format::K_32_32_32_32_FLOAT => (4, false, true, vec![]),
                    other => {
                        let (fields, half) = crate::shader::packed_layout(other)
                            .ok_or_else(|| format!("vertex format {other}"))?;
                        (fields.len() as u32, half, false, fields)
                    }
                };
                let mut packed = [0u32; 2];
                for (k, &(word, offset, bits)) in fields.iter().enumerate() {
                    let field = word | offset << 2 | bits << 7;
                    packed[k / 2] |= field << (16 * (k % 2));
                }
                let layout = stride | count << 16 | (half as u32) << 20 | (float32 as u32) << 21;
                self.push(
                    head | KIND_VERTEX_FETCH,
                    words,
                    [slot_index, layout, packed[0], packed[1]],
                )
            }
            FETCH_TEXTURE | FETCH_GET_WEIGHTS => {
                let constant = fetch.texture_constant();
                if (self.layout.volumes | self.layout.cubes) & (1 << constant) != 0 {
                    return Err("3D or cube texture".into());
                }
                if fetch.texture_register_gradients() {
                    return Err("register gradients".into());
                }
                let position = self
                    .layout
                    .textures
                    .iter()
                    .position(|&c| c == constant)
                    .ok_or("texture not in the translation")? as u32;
                let binding = position
                    + if vertex {
                        crate::shader::VERTEX_TEXTURE_FIRST
                    } else {
                        0
                    };
                let kind = if fetch.opcode() == FETCH_TEXTURE {
                    KIND_TEXTURE_FETCH
                } else {
                    KIND_WEIGHTS
                };
                self.push(head | kind, words, [binding, 0, 0, 0])
            }
            FETCH_SET_TEXTURE_LOD => self.push(head | KIND_SET_LOD, words, [0; 4]),
            FETCH_GET_GRADIENTS if !vertex => self.push(head | KIND_GRADIENTS, words, [0; 4]),
            other => Err(format!("fetch opcode {other}")),
        }
    }

    /// Clauses `start..end` (`emit_clauses`)
    fn clauses(
        &mut self,
        cfs: &[frey_gpu::shader::ucode::Cf],
        start: usize,
        end: usize,
    ) -> Result<(), String> {
        use frey_gpu::shader::ucode::CfOpcode;
        let mut index = start;
        while index < end {
            let clause = cfs[index];
            let opcode = clause.opcode();
            match opcode {
                CfOpcode::Nop | CfOpcode::Alloc | CfOpcode::MarkVsFetchDone => {}
                _ if opcode.is_exec() => {
                    let predicate = match opcode {
                        CfOpcode::Exec | CfOpcode::ExecEnd => None,
                        CfOpcode::CondExec
                        | CfOpcode::CondExecEnd
                        | CfOpcode::CondExecPredClean
                        | CfOpcode::CondExecPredCleanEnd => {
                            if self.control.bool(clause.bool_address()) != clause.condition() {
                                if opcode.is_end() {
                                    self.push(
                                        self.guard(index, None) | KIND_END_CLAUSE,
                                        [0; 3],
                                        [0; 4],
                                    )?;
                                }
                                index += 1;
                                continue;
                            }
                            None
                        }
                        _ => Some(clause.condition()),
                    };
                    let head = self.guard(index, predicate);
                    let mut sequence = clause.exec_sequence();
                    for i in 0..clause.exec_count() {
                        let address = (clause.exec_address() + i) as usize;
                        let slot = *self
                            .slots
                            .get(address)
                            .ok_or_else(|| format!("instruction {address} past the end"))?;
                        if sequence & 1 != 0 {
                            self.fetch(head, slot)?;
                        } else {
                            self.alu(head, slot)?;
                        }
                        sequence >>= 2;
                    }
                    if opcode.is_end() {
                        self.push(self.guard(index, None) | KIND_END_CLAUSE, [0; 3], [0; 4])?;
                    }
                }
                CfOpcode::CondJmp => {
                    let target = clause.jump_address();
                    if target as usize <= index {
                        return Err(format!("jump {index} -> {target} (backward)"));
                    }
                    let predicate = if clause.force_call() {
                        None
                    } else if clause.predicated_jump() {
                        Some(clause.condition())
                    } else if self.control.bool(clause.bool_address()) == clause.condition() {
                        None
                    } else {
                        index += 1;
                        continue;
                    };
                    self.push(
                        self.guard(index, predicate) | KIND_JUMP,
                        [0; 3],
                        [target, 0, 0, 0],
                    )?;
                }
                CfOpcode::LoopStart => {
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
                    let count = self.control.loop_count(clause.loop_id());
                    if count > crate::shader::MAX_UNROLLED_ITERATIONS {
                        return Err(format!("loop of {count} iterations"));
                    }
                    let (first, step) = self.control.loop_start_step(clause.loop_id());
                    let outer = self.loop_index;
                    for iteration in 0..count as i32 {
                        self.loop_index = first + iteration * step;
                        self.clauses(cfs, index + 1, close)?;
                    }
                    self.loop_index = outer;
                    index = close + 1;
                    continue;
                }
                other => return Err(format!("control flow {other:?}")),
            }
            index += 1;
        }
        Ok(())
    }
}

/// Prepares a shader's microcode for the interpreter, or says why it cannot run there (then
/// its draws wait for their own pipeline, as before)
pub(crate) fn lower(
    words: &[u32],
    stage: frey_gpu::shader::disasm::Stage,
    layout: &Layout,
    control: &crate::shader::ControlConstants,
) -> Result<Program, String> {
    use frey_gpu::shader::{disasm::Stage, ucode::CfOpcode};
    if control.patch != 0 {
        return Err("patch draw".into());
    }
    let slots = frey_gpu::shader::disasm::slots(words);
    let cfs = crate::shader_analysis::control_flow(&slots);
    if !cfs.iter().any(|clause| clause.opcode().is_end()) {
        return Err("no EXEC_END".into());
    }
    let jumps = cfs
        .iter()
        .any(|clause| clause.opcode() == CfOpcode::CondJmp);
    let mut out = Program::default();
    if stage == Stage::Pixel {
        let param_gen = control.param_gen;
        if param_gen & crate::shader::PARAM_GEN_POINT_COORD != 0 {
            return Err("generated point coordinates".into());
        }
        if param_gen != 0 && !(1..=64).contains(&(param_gen & 0xFF)) {
            return Err("PARAM_GEN position register outside the interpreter register file".into());
        }
        // The fragment shader reads the draw's generated input before executing instructions.
        out.words.resize(ENTRY_WORDS, 0);
        out.words[0] = param_gen;
    }
    let mut lowering = Lowering {
        stage,
        layout,
        control,
        slots,
        jumps,
        loop_index: 0,
        last_fetch: None,
        out,
        entries: 0,
    };
    lowering.clauses(&cfs, 0, cfs.len())?;
    lowering.push(KIND_STOP, [0; 3], [0; 4])?;
    let _ = SKIP_ALL;
    Ok(lowering.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The translator test's NFS vertex shader (`shader.rs` VERTEX)
    const VERTEX: [u32; 24] = [
        0x30052003, 0x00001200, 0xc4000000, 0x00001005, 0x00001200, 0xc2000000, 0x00001006,
        0x10071200, 0x22000000, 0x30081000, 0x00393a88, 0x00000007, 0x00080000, 0x40263688,
        0x00000300, 0xc80f8000, 0x00000000, 0xc2000000, 0xc80f803e, 0x00000000, 0xc2010100,
        0xc8000000, 0x00000000, 0x02000000,
    ];

    #[test]
    fn a_vertex_shader_lowers_to_entries_ending_in_a_stop() {
        let stage = frey_gpu::shader::disasm::Stage::Vertex;
        let control = crate::shader::ControlConstants::default();
        let translated = crate::shader::translate(&VERTEX, stage, 0, 0, 0, &control).unwrap();
        let layout = Layout {
            vertex_slots: &translated.vertex_slots,
            textures: &translated.textures,
            volumes: 0,
            cubes: 0,
        };
        let program = lower(&VERTEX, stage, &layout, &control).unwrap();
        assert_eq!(program.words.len() % ENTRY_WORDS, 0);
        let entries: Vec<u32> = program
            .words
            .chunks(ENTRY_WORDS)
            .map(|e| e[0] & 15)
            .collect();
        assert_eq!(*entries.last().unwrap(), KIND_STOP);
        assert!(
            entries.contains(&KIND_VERTEX_FETCH) && entries.contains(&KIND_ALU),
            "{entries:?}"
        );
        assert!(!program.writes_depth);
    }

    #[test]
    fn pixel_program_keeps_param_gen_in_one_entry_before_its_instructions() {
        use crate::shader::{
            ControlConstants, NULL_PIXEL_SHADER, PARAM_GEN_OPENGL_CENTER, PARAM_GEN_POINT_COORD,
        };
        let stage = frey_gpu::shader::disasm::Stage::Pixel;
        let layout = Layout {
            vertex_slots: &[],
            textures: &[],
            volumes: 0,
            cubes: 0,
        };
        for param_gen in [0, 1, 4 | PARAM_GEN_OPENGL_CENTER, 64] {
            let control = ControlConstants {
                param_gen,
                ..ControlConstants::default()
            };
            let program = lower(&NULL_PIXEL_SHADER, stage, &layout, &control).unwrap();
            assert_eq!(program.words[0], param_gen);
            assert_eq!(program.words.len() % ENTRY_WORDS, 0);
            assert!(program.words.len() >= 2 * ENTRY_WORDS);
            assert_eq!(program.words[program.words.len() - ENTRY_WORDS], KIND_STOP);
        }
        for param_gen in [65, 4 | PARAM_GEN_POINT_COORD] {
            let control = ControlConstants {
                param_gen,
                ..ControlConstants::default()
            };
            assert!(lower(&NULL_PIXEL_SHADER, stage, &layout, &control).is_err());
        }
    }

    #[test]
    fn embedded_modules_are_spirv() {
        for bytes in [VERTEX_SPIRV, PIXEL_SPIRV, PIXEL_DEPTH_SPIRV] {
            assert_eq!(words(bytes)[0], 0x0723_0203, "SPIR-V magic");
        }
    }

    #[test]
    fn show_selector_accepts_registers_and_color_export_with_one_optional_component() {
        let scale = 2.0f32;
        for (selector, register, component) in [
            ("r0", 0, -1),
            ("r63.x", 63, 0),
            ("r1.y", 1, 1),
            ("e0.z", 64, 2),
            ("e0.w", 64, 3),
        ] {
            assert_eq!(
                show_constants(selector, scale),
                Some([register, component, scale.to_bits() as i32]),
                "{selector}"
            );
        }
        for selector in ["r-1", "r64", "r65", "r0.", "r0.xy", "r0.a", "e1"] {
            assert_eq!(show_constants(selector, scale), None, "{selector}");
        }
    }

    #[test]
    fn pixel_show_specializations_validate_without_eliminating_branches() {
        use std::process::Command;
        for tool in ["spirv-opt", "spirv-val"] {
            match Command::new(tool).arg("--version").output() {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
                result => assert!(result.unwrap().status.success(), "{tool} --version"),
            }
        }
        let directory =
            std::env::temp_dir().join(format!("frey-interpreter-show-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let input = directory.join("input.spv");
        let specialized = directory.join("specialized.spv");
        for (name, shader) in [("pixel", PIXEL_SPIRV), ("pixel_depth", PIXEL_DEPTH_SPIRV)] {
            std::fs::write(&input, shader).unwrap();
            for values in [
                "0:-1 1:-1",
                "0:0 1:-1",
                "0:63 1:3",
                "0:64 1:2",
                "0:65 1:4",
                "0:-2 1:-2",
            ] {
                let output = Command::new("spirv-opt")
                    .args([
                        "--target-env=vulkan1.1",
                        "--set-spec-const-default-value",
                        values,
                        "--freeze-spec-const",
                        "--fold-spec-const-op-composite",
                    ])
                    .arg(&input)
                    .arg("-o")
                    .arg(&specialized)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "spirv-opt {name} {values}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                let output = Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.1"])
                    .arg(&specialized)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "spirv-val {name} {values}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }
        }
        std::fs::remove_dir_all(directory).unwrap();
    }
}
