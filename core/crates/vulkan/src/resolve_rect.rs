// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The pixel rectangle submitted for an EDRAM copy draw.
//!
//! Source: gpu-005 `Xe_ResolveInto`: RECTLIST has three float2 vertices, fetched by a
//! pass-through vertex shader; reg::PA_SU_VTX_CNTL.PIX_CENTER follows the a2xx register XML.
//! Copy and clear affect this rectangle, intersected with the scissor by the caller.
//! Only the observed pass-through shader is decoded here; arbitrary shader execution must
//! not silently turn into a copy of the entire scissor.

use frey_gpu::bus::{physical_address, GpuBus};
use frey_gpu::renderer::Draw;
use frey_gpu::shader::disasm::slots;
use frey_gpu::shader::ucode::{cf_pair, Alu, CfOpcode, Fetch, Slot};

use crate::geometry_state::primitive::RECTANGLE_LIST;
use crate::geometry_state::{reg, SOURCE_AUTO};

const FLOAT2: u32 = 37;
const FLOAT3: u32 = 57;
const EXPORT_POSITION: u32 = 62;
const VECTOR_MAX: u32 = 2;
const RETAIN_PREVIOUS: u32 = 50;
const SCALAR_NONE: u32 = 63;
const PIX_CENTER_OPENGL: u32 = 1;
const XY_SCREEN_SPACE: u32 = 1 << 8;
const Z_SCALE_ENABLE: u32 = 1 << 4;
const Z_OFFSET_ENABLE: u32 = 1 << 5;
/// Write masks of the position's components
const XY: u32 = 3;
const XYZW: u32 = 15;
/// A fetch's destination swizzle: the fetched z, or a constant
const SWIZZLE_Z: u32 = 2;
const SWIZZLE_ZERO: u32 = 4;
const SWIZZLE_ONE: u32 = 5;
/// Bounds stay well within signed integer arithmetic, including the window offset.
const MAX_COPY_COORDINATE: f32 = 1_048_576.0;

/// Exclusive pixel bounds [left, top, right, bottom], before the window offset.
pub(crate) fn rectangle(bus: &mut dyn GpuBus, draw: &Draw<'_>) -> Result<[i32; 4], String> {
    if draw.primitive() != RECTANGLE_LIST
        || draw.count() != 3
        || draw.source_select() != SOURCE_AUTO
    {
        return Err("resolve rectangle: expected three auto-indexed RECTLIST vertices".into());
    }
    let fetch = pass_through_fetch(draw.vertex_shader)?;
    let r = bus.registers();
    if r.get(reg::PA_CL_VTE_CNTL) & XY_SCREEN_SPACE == 0 {
        return Err("resolve rectangle: viewport-transformed positions are unsupported".into());
    }
    let base = reg::FETCH_CONSTANTS + 2 * fetch.vertex_constant();
    let (first, second) = (r.get(base), r.get(base + 1));
    if first & 3 != 3 {
        return Err("resolve rectangle: invalid vertex fetch constant".into());
    }
    let start = r.get(reg::VGT_INDX_OFFSET);
    let center = if r.get(reg::PA_SU_VTX_CNTL) & PIX_CENTER_OPENGL == 0 {
        0.5
    } else {
        0.0
    };
    let address = physical_address(first & !3);
    let words = (second >> 2) & 0xFF_FFFF;
    let mut vertices = [[0.0; 2]; 3];
    for (vertex, xy) in vertices.iter_mut().enumerate() {
        let word = start
            .checked_add(vertex as u32)
            .and_then(|index| index.checked_mul(fetch.vertex_stride()))
            .and_then(|word| word.checked_add(fetch.vertex_offset()))
            .filter(|&word| word.checked_add(2).is_some_and(|end| end <= words))
            .ok_or("resolve rectangle: vertex fetch outside its buffer")?;
        let at = word
            .checked_mul(4)
            .and_then(|offset| address.checked_add(offset))
            .filter(|&at| at <= frey_gpu::bus::PHYSICAL_MASK - 7)
            .ok_or("resolve rectangle: vertex address overflow")?;
        let mut bytes = [0; 8];
        bus.read_bytes(at, &mut bytes);
        frey_gpu::compressed::swap_endian(&mut bytes, second & 3);
        for (axis, value) in xy.iter_mut().enumerate() {
            *value = f32::from_le_bytes(bytes[axis * 4..axis * 4 + 4].try_into().unwrap());
        }
    }
    bounds(vertices, center)
}

/// Screen-space rectangles a RECTLIST draw of any number of rectangles covers, exclusive
/// pixel bounds [left, top, right, bottom] before the window offset, when its vertex shader
/// exports a fetched float2 or float3 vertex unchanged as the position (other outputs may
/// follow it). Fable II marks the borders of its 280×180 and 560×360 passes with two such
/// rectangles in one depth-only draw (`VulkanRenderer::depth_as_color`).
pub(crate) fn rectangles(bus: &mut dyn GpuBus, draw: &Draw<'_>) -> Result<Vec<[i32; 4]>, String> {
    if draw.primitive() != RECTANGLE_LIST
        || draw.count() == 0
        || draw.count() % 3 != 0
        || draw.source_select() != SOURCE_AUTO
    {
        return Err("rectangles: expected auto-indexed RECTLIST vertices".into());
    }
    let fetch = position_fetch(draw.vertex_shader, XY)?;
    let r = bus.registers();
    if r.get(reg::PA_CL_VTE_CNTL) & XY_SCREEN_SPACE == 0 {
        return Err("rectangles: viewport-transformed positions are unsupported".into());
    }
    let base = reg::FETCH_CONSTANTS + 2 * fetch.vertex_constant();
    let (first, second) = (r.get(base), r.get(base + 1));
    if first & 3 != 3 {
        return Err("rectangles: invalid vertex fetch constant".into());
    }
    let start = r.get(reg::VGT_INDX_OFFSET);
    let center = if r.get(reg::PA_SU_VTX_CNTL) & PIX_CENTER_OPENGL == 0 {
        0.5
    } else {
        0.0
    };
    let address = physical_address(first & !3);
    let words = (second >> 2) & 0xFF_FFFF;
    let mut out = Vec::new();
    for rectangle in 0..draw.count() / 3 {
        let mut vertices = [[0.0; 2]; 3];
        for (corner, xy) in vertices.iter_mut().enumerate() {
            let vertex = rectangle * 3 + corner as u32;
            let word = start
                .checked_add(vertex)
                .and_then(|index| index.checked_mul(fetch.vertex_stride()))
                .and_then(|word| word.checked_add(fetch.vertex_offset()))
                .filter(|&word| word.checked_add(2).is_some_and(|end| end <= words))
                .ok_or("rectangles: vertex fetch outside its buffer")?;
            let at = word
                .checked_mul(4)
                .and_then(|offset| address.checked_add(offset))
                .filter(|&at| at <= frey_gpu::bus::PHYSICAL_MASK - 7)
                .ok_or("rectangles: vertex address overflow")?;
            let mut bytes = [0; 8];
            bus.read_bytes(at, &mut bytes);
            frey_gpu::compressed::swap_endian(&mut bytes, second & 3);
            for (axis, value) in xy.iter_mut().enumerate() {
                *value = f32::from_le_bytes(bytes[axis * 4..axis * 4 + 4].try_into().unwrap());
            }
        }
        out.push(bounds(vertices, center)?);
    }
    Ok(out)
}

/// The depth every pixel of the rectangles of `rectangles` gets: the one z its vertices carry,
/// when the shader exports the whole fetched position unchanged, w is one and no viewport
/// scale or offset applies to z. A title's clear of depth drawn as a rectangle
pub(crate) fn rectangles_depth(bus: &mut dyn GpuBus, draw: &Draw<'_>) -> Result<f32, String> {
    if draw.primitive() != RECTANGLE_LIST
        || draw.count() == 0
        || draw.count() % 3 != 0
        || draw.source_select() != SOURCE_AUTO
    {
        return Err("rectangles: expected auto-indexed RECTLIST vertices".into());
    }
    let fetch = position_fetch(draw.vertex_shader, XYZW)?;
    let r = bus.registers();
    let transform = r.get(reg::PA_CL_VTE_CNTL);
    if transform & XY_SCREEN_SPACE == 0 || transform & (Z_SCALE_ENABLE | Z_OFFSET_ENABLE) != 0 {
        return Err("rectangles: viewport-transformed positions are unsupported".into());
    }
    let swizzle = fetch.dest_swizzle();
    if (swizzle >> 9) & 7 != SWIZZLE_ONE {
        return Err("rectangles: w is not one".into());
    }
    let depth = match (swizzle >> 6) & 7 {
        SWIZZLE_ZERO => 0.0,
        SWIZZLE_ONE => 1.0,
        SWIZZLE_Z if fetch.vertex_format() == FLOAT3 && fetch.vertex_stride() >= 3 => {
            let base = reg::FETCH_CONSTANTS + 2 * fetch.vertex_constant();
            let (first, second) = (r.get(base), r.get(base + 1));
            if first & 3 != 3 {
                return Err("rectangles: invalid vertex fetch constant".into());
            }
            let start = r.get(reg::VGT_INDX_OFFSET);
            let address = physical_address(first & !3);
            let words = (second >> 2) & 0xFF_FFFF;
            let mut depth: Option<f32> = None;
            for vertex in 0..draw.count() {
                let word = start
                    .checked_add(vertex)
                    .and_then(|index| index.checked_mul(fetch.vertex_stride()))
                    .and_then(|word| word.checked_add(fetch.vertex_offset()))
                    .filter(|&word| word.checked_add(3).is_some_and(|end| end <= words))
                    .ok_or("rectangles: vertex fetch outside its buffer")?;
                let at = word
                    .checked_add(2)
                    .and_then(|word| word.checked_mul(4))
                    .and_then(|offset| address.checked_add(offset))
                    .filter(|&at| at <= frey_gpu::bus::PHYSICAL_MASK - 3)
                    .ok_or("rectangles: vertex address overflow")?;
                let mut bytes = [0; 4];
                bus.read_bytes(at, &mut bytes);
                frey_gpu::compressed::swap_endian(&mut bytes, second & 3);
                let z = f32::from_le_bytes(bytes);
                if depth.is_some_and(|d| d.to_bits() != z.to_bits()) {
                    return Err("rectangles: z differs between vertices".into());
                }
                depth = Some(z);
            }
            depth.ok_or("rectangles: no vertices")?
        }
        _ => return Err("rectangles: z is not the vertex's or a constant".into()),
    };
    if !depth.is_finite() {
        return Err("rectangles: z is not a number".into());
    }
    Ok(depth.clamp(0.0, 1.0))
}

/// The vertex fetch whose register the shader exports unchanged as the position: the
/// components `mask` (XY or XYZW) of a float2 or float3 vertex in the same ones of the register
fn position_fetch(words: &[u32], mask: u32) -> Result<Fetch, String> {
    let slots = slots(words);
    let mut first_instruction = slots.len();
    let mut instructions: Vec<(bool, Slot)> = Vec::new();
    'clauses: for (index, slot) in slots.iter().enumerate() {
        if index >= first_instruction {
            break;
        }
        for clause in cf_pair(*slot) {
            match clause.opcode() {
                CfOpcode::Exec | CfOpcode::ExecEnd => {
                    let address = clause.exec_address() as usize;
                    let count = clause.exec_count() as usize;
                    first_instruction = first_instruction.min(address);
                    let body = slots
                        .get(address..address + count)
                        .ok_or("rectangles: truncated vertex shader")?;
                    for (i, &instruction) in body.iter().enumerate() {
                        instructions
                            .push((clause.exec_sequence() & (1 << (2 * i)) != 0, instruction));
                    }
                    if clause.opcode().is_end() {
                        break 'clauses;
                    }
                }
                CfOpcode::Alloc | CfOpcode::Nop | CfOpcode::MarkVsFetchDone => {}
                _ => return Err("rectangles: vertex shader control flow is unsupported".into()),
            }
        }
    }
    // The position export: MAX of one temporary with itself, unchanged
    let register = instructions
        .iter()
        .filter(|(fetch, _)| !fetch)
        .map(|&(_, slot)| Alu(slot))
        .find(|alu| alu.export() && alu.vector_dest() == EXPORT_POSITION)
        .ok_or("rectangles: no position export")
        .and_then(|alu| {
            let (a, b) = (alu.source(1), alu.source(2));
            let unchanged = |o: &frey_gpu::shader::ucode::AluSource| {
                o.temporary && o.channels() == [0, 1, 2, 3] && !o.negate && !o.absolute
            };
            if alu.vector_opcode() == VECTOR_MAX
                && alu.vector_write_mask() & mask == mask
                && !alu.vector_clamp()
                && !alu.vector_dest_relative()
                && unchanged(&a)
                && unchanged(&b)
                && a.index == b.index
            {
                Ok(a.index)
            } else {
                Err("rectangles: position export transforms its register")
            }
        })?;
    // Its fetch, before any ALU instruction writes that register
    let mut found = None;
    for &(is_fetch, slot) in &instructions {
        if is_fetch {
            let fetch = Fetch(slot);
            if fetch.opcode() == 0 && fetch.dest_register() == register {
                found = Some(fetch);
            }
        } else {
            let alu = Alu(slot);
            if alu.vector_dest() == EXPORT_POSITION && alu.export() {
                break;
            }
            if !alu.export() && alu.vector_dest() == register && alu.vector_write_mask() & mask != 0
            {
                return Err("rectangles: the position register is computed".into());
            }
            // The scalar result has its own destination; x and y alone keep to what the
            // rectangles' bounds have always accepted
            if mask != XY
                && !alu.export()
                && alu.scalar_dest() == register
                && alu.scalar_write_mask() & mask != 0
            {
                return Err("rectangles: the position register is computed".into());
            }
        }
    }
    let fetch = found.ok_or("rectangles: no vertex fetch into the position register")?;
    let swizzle = fetch.dest_swizzle();
    if !matches!(fetch.vertex_format(), FLOAT2 | FLOAT3)
        || fetch.source_register() != 0
        || fetch.vertex_source_swizzle() != 0
        || fetch.vertex_exponent_adjust() != 0
        || fetch.vertex_stride() < 2
        || fetch.predicate_select()
        || swizzle & 7 != 0
        || (swizzle >> 3) & 7 != 1
    {
        return Err("rectangles: position fetch is not a plain float2/float3".into());
    }
    Ok(fetch)
}

fn pass_through_fetch(words: &[u32]) -> Result<Fetch, String> {
    let slots = slots(words);
    let mut first_instruction = slots.len();
    let mut instructions: Vec<(bool, Slot)> = Vec::new();
    let mut ended = false;
    'clauses: for (index, slot) in slots.iter().enumerate() {
        if index >= first_instruction {
            break;
        }
        for clause in cf_pair(*slot) {
            match clause.opcode() {
                CfOpcode::Exec | CfOpcode::ExecEnd => {
                    let address = clause.exec_address() as usize;
                    let count = clause.exec_count() as usize;
                    first_instruction = first_instruction.min(address);
                    let body = slots
                        .get(address..address + count)
                        .ok_or("resolve rectangle: truncated vertex shader")?;
                    for (i, &instruction) in body.iter().enumerate() {
                        instructions
                            .push((clause.exec_sequence() & (1 << (2 * i)) != 0, instruction));
                    }
                    if clause.opcode().is_end() {
                        ended = true;
                        break 'clauses;
                    }
                }
                CfOpcode::Alloc | CfOpcode::Nop | CfOpcode::MarkVsFetchDone => {}
                _ => {
                    return Err(
                        "resolve rectangle: vertex shader control flow is unsupported".into(),
                    )
                }
            }
        }
    }
    if !ended || instructions.len() != 2 || !instructions[0].0 || instructions[1].0 {
        return Err("resolve rectangle: expected a vertex fetch and position export".into());
    }
    let fetch = Fetch(instructions[0].1);
    let alu = Alu(instructions[1].1);
    let swizzle = fetch.dest_swizzle();
    if fetch.opcode() != 0
        || fetch.vertex_format() != FLOAT2
        || fetch.source_register() != 0
        || fetch.vertex_source_swizzle() != 0
        || fetch.vertex_exponent_adjust() != 0
        || fetch.vertex_stride() < 2
        || fetch.predicate_select()
        || fetch.0.bit(62)
        || swizzle & 7 != 0
        || (swizzle >> 3) & 7 != 1
        || (swizzle >> 9) & 7 != 5
        || !alu.export()
        || alu.vector_dest() != EXPORT_POSITION
        || alu.vector_write_mask() != 15
        || alu.scalar_write_mask() != 0
        || alu.vector_opcode() != VECTOR_MAX
        || alu.vector_clamp()
        || alu.vector_dest_relative()
        || alu.predicate_select() > 1
        || !matches!(alu.scalar_opcode(), RETAIN_PREVIOUS | SCALAR_NONE)
    {
        return Err("resolve rectangle: vertex shader is not a float2 pass-through".into());
    }
    for operand in [alu.source(1), alu.source(2)] {
        if !operand.temporary
            || operand.index != fetch.dest_register()
            || operand.channels() != [0, 1, 2, 3]
            || operand.negate
            || operand.absolute
        {
            return Err("resolve rectangle: position export transforms its vertex".into());
        }
    }
    Ok(fetch)
}

fn bounds(vertices: [[f32; 2]; 3], center: f32) -> Result<[i32; 4], String> {
    if vertices
        .iter()
        .flatten()
        .any(|v| !v.is_finite() || v.abs() > MAX_COPY_COORDINATE)
    {
        return Err("resolve rectangle: invalid vertex coordinates".into());
    }
    let mut out = [0; 4];
    for axis in 0..2 {
        let low = vertices
            .iter()
            .map(|v| v[axis])
            .fold(f32::INFINITY, f32::min)
            + center;
        let high = vertices
            .iter()
            .map(|v| v[axis])
            .fold(f32::NEG_INFINITY, f32::max)
            + center;
        // Vulkan pixel centres lie at n + 0.5: the first covered pixel is ceil(edge - 0.5).
        // Both D3D conventions observed in titles (0..width and -.5..width-.5) then
        // describe the same pixels. The third RECTLIST vertex supplies the opposite edge.
        out[axis] = (low - 0.5).ceil() as i32;
        out[axis + 2] = (high - 0.5).ceil() as i32;
    }
    if out[2] <= out[0] || out[3] <= out[1] {
        return Err("resolve rectangle: empty vertex bounds".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_gpu::registers::Registers;

    struct Bus {
        memory: [u8; 256],
        registers: Registers,
    }

    impl GpuBus for Bus {
        fn read_physical(&mut self, at: u32) -> u32 {
            u32::from_be_bytes(
                self.memory[at as usize..at as usize + 4]
                    .try_into()
                    .unwrap(),
            )
        }
        fn write_physical(&mut self, _: u32, _: u32) {
            unreachable!()
        }
        fn registers(&mut self) -> &mut Registers {
            &mut self.registers
        }
        fn read_bytes(&mut self, at: u32, out: &mut [u8]) {
            out.copy_from_slice(&self.memory[at as usize..at as usize + out.len()]);
        }
    }

    // The homebrew pass-through shader from gpu-005 Xe_ResolveInto, not game data.
    const SHADER: [u32; 15] = [
        0x10011002, 0x00001200, 0xc4000000, 0x00000000, 0x1003c200, 0x22000000, 0x00080000,
        0x00253b48, 0x00000002, 0xc80f803e, 0x00000000, 0xc2000000, 0, 0, 0,
    ];

    fn draw_of(shader: &[u32]) -> Draw<'_> {
        Draw {
            opcode: 0x22,
            initiator: (3 << 16) | (SOURCE_AUTO << 6) | RECTANGLE_LIST,
            payload: &[],
            vertex_shader: shader,
            pixel_shader: &[],
            vertex_hash: 0,
            pixel_hash: 0,
        }
    }

    /// A clear drawn as a rectangle carries the depth in its vertices, or the fetch gives a
    /// constant: the renderer notes such a draw as a fill of EDRAM tiles and does not draw it
    #[test]
    fn a_clear_rectangle_gives_its_depth() {
        let mut bus = Bus {
            memory: [0; 256],
            registers: Registers::default(),
        };
        bus.registers.set(reg::FETCH_CONSTANTS, 64 | 3);
        bus.registers.set(reg::FETCH_CONSTANTS + 1, 9 << 2);
        bus.registers.set(reg::PA_CL_VTE_CNTL, XY_SCREEN_SPACE);
        // The float2 pass-through: z is the fetch's constant one
        assert_eq!(rectangles_depth(&mut bus, &draw_of(&SHADER)), Ok(1.0));
        // A float3 vertex, three words apart, z from the vertex
        let mut float3 = SHADER;
        float3[7] = float3[7] & !(0x3F << 16) & !(7 << 6) | (FLOAT3 << 16) | (SWIZZLE_Z << 6);
        float3[8] = float3[8] & !0xFF | 3;
        for vertex in 0..3 {
            let at = 64 + vertex * 12 + 8;
            bus.memory[at..at + 4].copy_from_slice(&0.75f32.to_le_bytes());
        }
        assert_eq!(rectangles_depth(&mut bus, &draw_of(&float3)), Ok(0.75));
        // One vertex at another depth: no single value
        bus.memory[64 + 12 + 8..][..4].copy_from_slice(&0.5f32.to_le_bytes());
        assert!(rectangles_depth(&mut bus, &draw_of(&float3)).is_err());
        // A viewport scale on z: not the vertex's depth any more
        bus.registers
            .set(reg::PA_CL_VTE_CNTL, XY_SCREEN_SPACE | Z_SCALE_ENABLE);
        assert!(rectangles_depth(&mut bus, &draw_of(&SHADER)).is_err());
    }

    #[test]
    fn primary_pass_through_uses_its_fetch_constant() {
        assert_eq!(pass_through_fetch(&SHADER).unwrap().vertex_constant(), 0);
        let mut shader = SHADER;
        shader[6] |= (31 << 20) | (2 << 25);
        assert_eq!(pass_through_fetch(&shader).unwrap().vertex_constant(), 95);
    }

    #[test]
    fn separate_strips_keep_their_pixel_bounds() {
        assert_eq!(
            bounds([[-0.5, -0.5], [1279.5, 0.0], [1279.5, 255.5]], 0.5).unwrap(),
            [0, 0, 1280, 256]
        );
        assert_eq!(
            bounds([[-0.5, 255.5], [1279.5, 256.0], [1279.5, 511.5]], 0.5).unwrap(),
            [0, 256, 1280, 512]
        );
        assert_eq!(
            bounds([[0.0, 0.0], [1280.0, 0.0], [1280.0, 720.0]], 0.0).unwrap(),
            [0, 0, 1280, 720]
        );
        assert_eq!(
            bounds([[0.0, 0.0], [1280.0, 0.0], [1280.0, 720.0]], 0.5).unwrap(),
            [0, 0, 1280, 720]
        );
    }

    #[test]
    fn invalid_positions_and_transformed_shaders_are_rejected() {
        assert!(bounds([[f32::NAN, 0.0], [1280.0, 0.0], [1280.0, 720.0]], 0.0).is_err());
        assert!(bounds([[0.0; 2]; 3], 0.0).is_err());
        let mut shader = SHADER;
        shader[11] ^= 1 << 24; // MAX becomes MIN.
        assert!(pass_through_fetch(&shader).is_err());
    }

    #[test]
    fn rectangle_reads_endian_stride_offset_and_start_vertex() {
        let mut shader = SHADER;
        shader[6] |= (31 << 20) | (2 << 25); // Fetch constant 95.
        shader[8] = 4 | (1 << 8); // Four words per vertex, XY starts at word 1.
        let draw = Draw {
            opcode: 0x22,
            initiator: (3 << 16) | (SOURCE_AUTO << 6) | RECTANGLE_LIST,
            payload: &[],
            vertex_shader: &shader,
            pixel_shader: &[],
            vertex_hash: 0,
            pixel_hash: 0,
        };
        for endian in 0..4 {
            let mut bus = Bus {
                memory: [0; 256],
                registers: Registers::default(),
            };
            bus.registers.set(reg::FETCH_CONSTANTS + 190, 64 | 3);
            bus.registers
                .set(reg::FETCH_CONSTANTS + 191, (15 << 2) | endian);
            bus.registers.set(reg::PA_CL_VTE_CNTL, XY_SCREEN_SPACE);
            bus.registers.set(reg::VGT_INDX_OFFSET, 1);
            for (index, xy) in [[-0.5f32, 255.5], [1279.5, 256.0], [1279.5, 511.5]]
                .iter()
                .enumerate()
            {
                let mut bytes: Vec<_> = xy.iter().flat_map(|value| value.to_le_bytes()).collect();
                frey_gpu::compressed::swap_endian(&mut bytes, endian);
                let at = 64 + ((index + 1) * 4 + 1) * 4;
                bus.memory[at..at + 8].copy_from_slice(&bytes);
            }
            assert_eq!(rectangle(&mut bus, &draw).unwrap(), [0, 256, 1280, 512]);
            bus.registers
                .set(reg::FETCH_CONSTANTS + 191, (14 << 2) | endian);
            assert!(rectangle(&mut bus, &draw).is_err());
        }
    }

    #[test]
    fn rectangles_reads_every_rectangle_of_the_draw() {
        // Two border rectangles in one draw, as Fable II marks its passes' bottom and right
        // edges (its own coordinates; the shader is the homebrew pass-through above)
        let draw = Draw {
            opcode: 0x22,
            initiator: (6 << 16) | (SOURCE_AUTO << 6) | RECTANGLE_LIST,
            payload: &[],
            vertex_shader: &SHADER,
            pixel_shader: &[],
            vertex_hash: 0,
            pixel_hash: 0,
        };
        let mut bus = Bus {
            memory: [0; 256],
            registers: Registers::default(),
        };
        bus.registers.set(reg::FETCH_CONSTANTS, 64 | 3);
        bus.registers.set(reg::FETCH_CONSTANTS + 1, 12 << 2);
        bus.registers.set(reg::PA_CL_VTE_CNTL, XY_SCREEN_SPACE);
        let corners = [
            [239.5f32, -0.5],
            [279.5, -0.5],
            [279.5, 179.5],
            [-0.5, 175.5],
            [239.5, 175.5],
            [239.5, 179.5],
        ];
        for (index, xy) in corners.iter().enumerate() {
            let bytes: Vec<_> = xy.iter().flat_map(|value| value.to_le_bytes()).collect();
            let at = 64 + index * 8;
            bus.memory[at..at + 8].copy_from_slice(&bytes);
        }
        assert_eq!(
            rectangles(&mut bus, &draw).unwrap(),
            vec![[240, 0, 280, 180], [0, 176, 240, 180]]
        );
    }
}
