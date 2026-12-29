// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Vertex words and indices for one draw, and the cached copies of vertex-fetch constants.

use super::*;

/// Memory-export records of one draw: a pixel shader compressing a 2048×3072 texture to DXT5
/// (UFC Undisputed 3) takes 24 MiB.
const MEMEXPORT_BYTES_MAX: u64 = UPLOAD_BYTES / 2;

/// First vertex and number of slots covering the draw's final Vulkan indices.
/// Keep holes and repeated indices in place but omit the unused prefix.
fn export_span(indices: &[u32]) -> (u32, u64) {
    let Some((&first, rest)) = indices.split_first() else {
        return (0, 0);
    };
    let (low, high) = rest.iter().fold((first, first), |(low, high), &index| {
        (low.min(index), high.max(index))
    });
    (low, u64::from(high - low) + 1)
}

/// The shader adds the absolute invocation index in u32 words. Bias the base
/// by the same amount so the first invocation writes at the reserved offset.
fn export_base(offset: u64, first: u32, records: u32) -> u32 {
    let skipped = first.wrapping_mul(records * shader::MEMEXPORT_RECORD_WORDS);
    ((offset / 4) as u32).wrapping_sub(skipped)
}

/// The immutable part of preparing vertex fetches. Both screen bands of a
/// tiled draw use the same shader layout, even when the buffers have changed.
#[derive(Clone, Copy, Default)]
pub(super) struct VertexPlan {
    count: usize,
    slots: [u32; shader::VERTEX_SLOTS],
    strides: [u32; shader::VERTEX_SLOTS],
    // (stride for the lower bound, words per vertex for the upper bound).
    bounds: [(u32, u32); shader::VERTEX_SLOTS],
    computed: bool,
    field_indexed: [bool; shader::VERTEX_SLOTS],
}

type Reach = [(u32, u32); shader::VERTEX_SLOTS];

impl VertexPlan {
    pub(super) fn new(t: &Translated) -> Self {
        let count = t.vertex_slots.len().min(shader::VERTEX_SLOTS);
        let mut plan = Self {
            count,
            ..Self::default()
        };
        for i in 0..count {
            let stride = t.vertex_strides[i];
            plan.slots[i] = t.vertex_slots[i];
            plan.strides[i] = stride;
            plan.bounds[i] = (t.vertex_range_strides[i], t.vertex_words[i].max(stride));
            if let Some(fetch) = &t.vertex_computed[i] {
                plan.computed = true;
                plan.field_indexed[i] = !fetch.fields.is_empty();
            }
        }
        plan
    }

    /// The common case needs only the already prepared index list's limits.
    fn direct_reach(&self, indices: Option<(u32, u32)>, patch: bool) -> Reach {
        let mut reach = Reach::default();
        if let Some((low, high)) = indices {
            let first = if patch { 0 } else { low };
            let vertices = high.saturating_add(1);
            for (dst, &(stride, words)) in reach.iter_mut().zip(&self.bounds[..self.count]) {
                *dst = (first.saturating_mul(stride), vertices.saturating_mul(words));
            }
        }
        reach
    }

    /// Dependencies are the words the shader consumes. A cache fill can copy
    /// more, but publishing an export invalidates that copy before later use.
    pub(super) fn reads(
        &self,
        registers: &frey_gpu::registers::Registers,
        draw: &Draw,
        mut touches: impl FnMut(u32, u32) -> bool,
    ) -> bool {
        if self.count == 0 {
            return false;
        }
        // Only ordinary auto indices are known before reading the index buffer.
        // Their conversion to R0.x must be exact, including the last vertex.
        let first = registers.get(reg::VGT_INDX_OFFSET);
        let last = first.saturating_add(draw.count().saturating_sub(1));
        let reach = if draw.source_select() == SOURCE_AUTO
            && draw.count() != 0
            && last <= 1 << f32::MANTISSA_DIGITS
            && !primitive::is_patch(draw.primitive())
            && draw.primitive() != primitive::RECTANGLE_LIST
        {
            self.direct_reach(Some((first, last)), false)
        } else {
            Reach::default()
        };
        for (slot, &constant) in self.slots[..self.count].iter().enumerate() {
            let binding = VertexBinding::read(registers, constant);
            let (mut address, mut words) = (binding.address(), binding.words());
            let (start, end) = reach[slot];
            // Mixed strides, computed indices, short bindings and aliased or
            // wrapped addresses keep the full binding. Endian swaps stay in-word.
            if self.bounds[slot].0 != 0
                && start < end
                && end <= words
                && address.saturating_add(end * 4) <= frey_gpu::bus::PHYSICAL_MASK + 1
            {
                address += start * 4;
                words = end - start;
            }
            if touches(address, words * 4) {
                if env_once!("FREY_LOG_EXPORT_READERS").is_some() {
                    eprintln!("  vertex fetch {constant} {address:08X} {words} words");
                }
                return true;
            }
        }
        false
    }
}

/// Keep both raw words for the slot memo. The low address bits describe the
/// binding type, and the low size bits select the endian conversion.
#[derive(Clone, Copy, PartialEq, Eq)]
struct VertexBinding {
    address_word: u32,
    size_word: u32,
}

impl VertexBinding {
    fn read(registers: &frey_gpu::registers::Registers, constant: u32) -> Self {
        let base = reg::FETCH_CONSTANTS + 2 * constant;
        Self {
            address_word: registers.get(base),
            size_word: registers.get(base + 1),
        }
    }

    fn address(self) -> u32 {
        self.address_word & !3
    }

    fn endian(self) -> u32 {
        self.size_word & 3
    }

    fn words(self) -> u32 {
        (self.size_word >> 2) & 0xFF_FFFF
    }

    fn copy_into(self, bus: &mut dyn GpuBus, out: &mut [u32]) {
        let (source, padding) = out.split_at_mut(out.len().min(self.words() as usize));
        read_vertex_words(bus, self.address(), source, self.endian());
        padding.fill(0);
    }
}

/// A page watch protects the copy until the epoch changes. Submission and
/// eviction counters bound the lifetime of the cached offset.
#[derive(Clone, Copy, PartialEq, Eq)]
struct SlotKey {
    binding: VertexBinding,
    epoch: u64,
    submission: u64,
    evictions: u64,
}

#[derive(Clone, Copy)]
pub(super) struct SlotMemo {
    key: SlotKey,
    covered_words: u32,
    base: SlotBase,
}

/// Count short bindings, not vertices. The interval may include unused vertices
/// and a rounding margin, so padding alone does not prove a GPU read.
#[derive(Default)]
pub(super) struct PaddingStats {
    pub(super) bindings: u64,
    pub(super) frames: u64,
    last_frame: Option<u64>,
}

impl PaddingStats {
    /// Log the first affected binding per frame. Thin sustained bursts while
    /// retaining the totals and the first event after a quiet frame.
    fn should_log(&mut self, frame: u64) -> bool {
        self.bindings += 1;
        if self.last_frame == Some(frame) {
            return false;
        }
        let new_burst = self.last_frame != frame.checked_sub(1);
        self.last_frame = Some(frame);
        self.frames += 1;
        new_burst || self.frames.is_power_of_two()
    }
}

/// Keep the mesh range cache across draws, but evaluate the current fields
/// and constants again for each band of a tiled draw.
#[derive(Default)]
pub(super) struct VertexRanges {
    pub(super) fields: crate::vertex_index_reach::FieldRanges,
    pub(super) padding: PaddingStats,
}

impl VertexRanges {
    fn read_fields(&mut self, bus: &mut dyn GpuBus, shader: &Shader, indices: (u32, u32)) {
        self.fields.begin_draw();
        let plan = &shader.vertex_plan;
        let slots = &plan.slots[..plan.count];
        let groups = shader
            .interface()
            .vertex_computed
            .iter()
            .take(plan.count)
            .flatten()
            .flat_map(|fetch| fetch.fields.chunk_by(|a, b| a.slot == b.slot));
        for fields in groups {
            let Some(&constant) = slots.get(fields[0].slot) else {
                continue;
            };
            let binding = VertexBinding::read(bus.registers(), constant);
            self.fields.read_slot(
                bus,
                binding.address(),
                binding.endian(),
                binding.words(),
                indices,
                fields,
            );
        }
    }

    fn computed_reach(
        &mut self,
        bus: &mut dyn GpuBus,
        shader: &Shader,
        indices: (u32, u32),
        frame: u64,
        draw: u64,
        vs: u64,
    ) -> Reach {
        self.read_fields(bus, shader, indices);
        let plan = &shader.vertex_plan;
        let registers = bus.registers();
        let constant = |vector: u32, component: u32| {
            f32::from_bits(registers.get(reg::FLOAT_CONSTANTS + vector * 4 + component))
        };
        let mut result = Reach::default();
        for (slot, reach) in result[..plan.count].iter_mut().enumerate() {
            let (stride, words) = plan.bounds[slot];
            *reach = crate::vertex_index_reach::slot_words_with(
                shader.interface().vertex_computed[slot].as_ref(),
                stride,
                words,
                Some(indices),
                false,
                &constant,
                &|field| self.fields.get(field),
            );
            let (_, needed) = *reach;
            if !plan.field_indexed[slot] || needed == shader::WHOLE_BUFFER {
                continue;
            }
            let fetch = plan.slots[slot];
            let binding = VertexBinding::read(registers, fetch);
            let words = binding.words();
            if needed > words && self.padding.should_log(frame) {
                let address = binding.address();
                let stride = plan.strides[slot];
                eprintln!(
                    "vertex padding: frame={frame} draw={draw} vs={vs:016x} fetch={fetch} address={address:08x} words={words} needed={needed} stride={stride}"
                );
            }
        }
        result
    }
}

/// Indices, vertex words and fetch constants FREY_DUMP_DRAW may write for one draw.
struct DrawDump<'a> {
    draw: &'a Draw<'a>,
    indices: &'a [u32],
    vertex: u64,
    pixel: u64,
    plan: &'a VertexPlan,
    words: &'a [Vec<u32>],
}

impl DrawDump<'_> {
    /// FREY_DUMP_DRAW=<shader hash prefix>,<directory>[,<first>-<last>].
    fn path(&self, draw: u64) -> Option<String> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let mut parts = debug().dump_draw.as_deref()?.splitn(3, ',');
        let prefix = parts.next()?;
        let directory = parts.next()?;
        if let Some((first, last)) = parts.next().and_then(|range| range.split_once('-')) {
            let range = first.parse().unwrap_or(0)..=last.parse().unwrap_or(u64::MAX);
            if !range.contains(&draw) {
                return None;
            }
        }
        let matches = [self.draw.pixel_hash, self.draw.vertex_hash]
            .iter()
            .any(|hash| format!("{hash:016x}").starts_with(prefix));
        if !matches {
            return None;
        }
        // Keep only the most recent 400 matching draws.
        let number = NEXT.fetch_add(1, Ordering::Relaxed) % 400;
        Some(format!("{directory}/draw-{number:04}.txt"))
    }
}

/// A field in another stream can select a record beyond this binding.
/// Other reach estimates (e.g. arithmetic on an instance index) can cover
/// many times the actual buffer. WHOLE_BUFFER is a sentinel, never a size.
fn vertex_read_end(total: u32, needed: u32, field_indexed: bool) -> u32 {
    if field_indexed && needed != shader::WHOLE_BUFFER {
        needed
    } else {
        total.min(needed)
    }
}

fn check_vertex_size(count: u32) -> Result<(), String> {
    if u64::from(count) * 4 > UPLOAD_BYTES {
        return Err("vertex range larger than the upload buffer".into());
    }
    Ok(())
}

impl VulkanRenderer {
    /// Notes (in the report) a draw whose first vertices' float positions are not finite or
    /// beyond 1e6 in magnitude
    fn check_positions(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        positions: PositionStream,
    ) -> Result<(), String> {
        let PositionStream {
            constant,
            stride,
            offset,
            format,
            vertices,
        } = positions;
        const CHECKED_VERTICES: u32 = 64;
        const FAR: f32 = 1.0e6;
        let components = match format {
            shader::format::K_32_FLOAT => 1,
            shader::format::K_32_32_FLOAT => 2,
            shader::format::K_32_32_32_FLOAT => 3,
            shader::format::K_32_32_32_32_FLOAT => 4,
            _ => return Ok(()),
        };
        let count = vertices.min(CHECKED_VERTICES);
        let stride = stride.max(offset + components);
        let words = Self::vertex_words(bus, constant, count * stride, false)?;
        for vertex in 0..count {
            let at = (vertex * stride + offset) as usize;
            let Some(values) = words.get(at..at + components as usize) else {
                break;
            };
            let floats = values.iter().copied().map(f32::from_bits);
            if floats.clone().any(|v| !v.is_finite() || v.abs() > FAR) {
                let floats: Vec<_> = floats.collect();
                let note = format!(
                    "suspicious vertex positions: vs {:08x} format {format} stride {stride} vertex {vertex} {floats:?}",
                    draw.vertex_hash >> 32
                );
                self.ignored_note(&note);
                // Debugging (env FREY_LOG_SUSPICIOUS_VERTICES=1): where the buffer is and the
                // words of the vertices around the first bad one (stderr)
                if env_once!("FREY_LOG_SUSPICIOUS_VERTICES").is_some() {
                    let base = reg::FETCH_CONSTANTS + 2 * constant;
                    let (first, second) =
                        (bus.registers().get(base), bus.registers().get(base + 1));
                    eprintln!(
                        "{note}: buffer {:08X}, {} words, fetch words {first:08X} {second:08X}",
                        first & !3,
                        (second >> 2) & 0xFF_FFFF
                    );
                    for near in vertex.saturating_sub(2)..(vertex + 3).min(count) {
                        let at = (near * stride) as usize;
                        let row: Vec<String> = words
                            .get(at..at + stride as usize)
                            .unwrap_or(&[])
                            .iter()
                            .map(|w| format!("{w:08X}"))
                            .collect();
                        eprintln!("  vertex {near}: {}", row.join(" "));
                    }
                }
                break;
            }
        }
        Ok(())
    }

    /// Return the slot base in the vertex cache or the submission's upload buffer.
    /// Transient copies may omit the first `unread` words and adjust the base.
    pub(super) fn upload_vertex_words(
        &mut self,
        bus: &mut dyn GpuBus,
        constant: u32,
        needed: u32,
        unread: u32,
        field_indexed: bool,
    ) -> Result<SlotBase, String> {
        let binding = VertexBinding::read(bus.registers(), constant);
        let total = binding.words();
        let count = vertex_read_end(total, needed, field_indexed);
        if count > total {
            // A shorter palette must not expose the next guest allocation or a
            // longer cached copy. Write its zero tail directly into the upload.
            let (base, out) = self.reserve_vertex_words(count)?;
            binding.copy_into(bus, out);
            return Ok(SlotBase {
                base,
                in_cache: false,
            });
        }
        let slot = constant as usize;
        let key = bus.gpu_epoch().map(|epoch| SlotKey {
            binding,
            epoch,
            submission: self.submissions,
            evictions: self.vertex_cache.evicted,
        });
        if let Some(base) = self.cached_vertex_slot(slot, key, count) {
            self.vertex_slots_reused += 1;
            return Ok(base);
        }
        let (base, covered) = self.upload_vertex_words_looked_up(
            bus,
            binding.address(),
            binding.endian(),
            total,
            count,
            unread,
        )?;
        if let (Some(memo), Some(covered_words)) = (self.vertex_slot_memo.get_mut(slot), covered) {
            *memo = key.map(|key| SlotMemo {
                key,
                covered_words,
                base,
            });
        }
        Ok(base)
    }

    fn cached_vertex_slot(
        &self,
        slot: usize,
        key: Option<SlotKey>,
        count: u32,
    ) -> Option<SlotBase> {
        let memo = self.vertex_slot_memo.get(slot)?.as_ref()?;
        if memo.key != key? || count > memo.covered_words {
            return None;
        }
        VERTEX_SLOT_MEMO.with(|enabled| enabled.then_some(memo.base))
    }

    /// Base in words and writable storage for this reservation only.
    pub(super) fn reserve_vertex_words(&mut self, count: u32) -> Result<(u32, &mut [u32]), String> {
        check_vertex_size(count)?;
        let offset = self.reserve(u64::from(count) * 4)?;
        let mapped = self.slot.upload.mapped().expect("mapped upload");
        // SAFETY: the aligned reservation covers count words. The exclusive
        // borrow prevents another reservation or submission while filling it.
        let words = unsafe {
            std::slice::from_raw_parts_mut(
                mapped.add(offset as usize).cast::<u32>(),
                count as usize,
            )
        };
        Ok(((offset / 4) as u32, words))
    }

    pub(super) fn vertex_words(
        bus: &mut dyn GpuBus,
        constant: u32,
        needed: u32,
        field_indexed: bool,
    ) -> Result<Vec<u32>, String> {
        let binding = VertexBinding::read(bus.registers(), constant);
        let count = vertex_read_end(binding.words(), needed, field_indexed);
        check_vertex_size(count)?;
        let mut data = vec![0; count as usize];
        binding.copy_into(bus, &mut data);
        Ok(data)
    }

    /// Dump plain vertex words before a rectangle list modifies them.
    #[cold]
    fn dump_prepared_draw(&self, bus: &mut dyn GpuBus, dump: DrawDump<'_>) {
        use std::fmt::Write;
        let Some(path) = dump.path(self.draws) else {
            return;
        };
        let registers = bus.registers();
        let floats = |base: u32, i: usize| f32::from_bits(registers.get(base + i as u32));
        let viewport: [f32; 6] = std::array::from_fn(|i| floats(reg::PA_CL_VPORT_XSCALE, i));
        let mut text = format!(
            "indices {:?}\nvs {:016x} t0 {:08X} window {:08X} frame {}\nviewport {viewport:?} vte {:08X} surface {:08X} scissor {:08X} {:08X}\n",
            dump.indices,
            dump.draw.vertex_hash,
            registers.get(reg::FETCH_CONSTANTS + 1),
            registers.get(reg::PA_SC_WINDOW_OFFSET),
            self.draws,
            registers.get(reg::PA_CL_VTE_CNTL),
            registers.get(reg::RB_SURFACE_INFO),
            registers.get(reg::PA_SC_WINDOW_SCISSOR_TL),
            registers.get(reg::PA_SC_WINDOW_SCISSOR_BR),
        );
        for (slot, words) in dump.words.iter().enumerate() {
            let constant = dump.plan.slots[slot];
            let binding = VertexBinding::read(registers, constant);
            let _ = writeln!(
                text,
                "slot {slot} fetch {constant} [{:08X} {:08X}] stride {} words {words:?}",
                binding.address_word, binding.size_word, dump.plan.strides[slot],
            );
        }
        let _ = writeln!(
            text,
            "index offset {:08X}",
            registers.get(reg::VGT_INDX_OFFSET)
        );
        for (stage, key) in [("vs", dump.vertex), ("ps", dump.pixel)] {
            let Some(Ok(shader)) = self.shaders.get(&key) else {
                continue;
            };
            for &constant in &shader.interface().textures {
                let base = reg::FETCH_CONSTANTS + 6 * constant;
                let words = std::array::from_fn(|i| registers.get(base + i as u32));
                let f = FetchConstant::decode(&words);
                let _ = writeln!(
                    text,
                    "{stage} t{constant} fmt {} {}x{} at {:08X} words {words:08X?}",
                    f.format,
                    f.width,
                    f.height,
                    frey_gpu::bus::physical_address(f.base)
                );
            }
        }
        for constant in 0..shader::CONSTANT_VECTORS {
            let base = reg::FLOAT_CONSTANTS + 4 * constant;
            let value: [f32; 4] = std::array::from_fn(|i| floats(base, i));
            let _ = writeln!(text, "c{constant} {value:?}");
        }
        let _ = std::fs::write(path, text);
    }

    /// Each slot has its own lower bound. A computed index may read below
    /// the draw's lowest vertex index.
    fn upload_direct_slots(
        &mut self,
        bus: &mut dyn GpuBus,
        plan: &VertexPlan,
        reach: &Reach,
    ) -> Result<([u32; shader::VERTEX_SLOTS], u32), String> {
        let mut slots = [0; shader::VERTEX_SLOTS];
        let mut cached = 0;
        for (slot, &constant) in plan.slots[..plan.count].iter().enumerate() {
            let (unread, needed) = reach[slot];
            let binding =
                self.upload_vertex_words(bus, constant, needed, unread, plan.field_indexed[slot])?;
            slots[slot] = binding.base;
            cached |= u32::from(binding.in_cache) << slot;
        }
        Ok((slots, cached))
    }

    /// The index buffer a draw uses: a list kept in the index cache, or this draw's list
    /// uploaded as `u32` indices.
    fn place_draw_indices(
        &mut self,
        indices: &[u32],
        cached: Option<index_cache::Range>,
    ) -> Result<(vk::Buffer, vk::IndexType, crate::recorder::IndexedDraw, u32), String> {
        let (index_buffer, index_type, first, index_count, vertex_offset) = match cached {
            Some(range) => (
                self.index_cache_buffer.buffer,
                range.index_type,
                range.first_index,
                range.count,
                range.vertex_offset,
            ),
            None => {
                let offset = self.upload(word_bytes(indices))?;
                debug_assert_eq!(offset % 4, 0, "indices start at a word");
                (
                    self.slot.upload.handle(),
                    vk::IndexType::UINT32,
                    (offset / 4) as u32,
                    indices.len() as u32,
                    0,
                )
            }
        };
        Ok((
            index_buffer,
            index_type,
            crate::recorder::IndexedDraw {
                first,
                count: index_count,
                vertex_offset,
            },
            index_count,
        ))
    }

    /// Zeroed room for the draw's memory-export records, named to the shader in the export
    /// slots. `None` when neither shader exports.
    fn reserve_draw_memexport(
        &mut self,
        shaders: &DrawShaders,
        used_slots: usize,
        indices: &[u32],
        scissor: vk::Rect2D,
        slots: &mut [u32; shader::VERTEX_SLOTS],
        slots_in_cache: &mut u32,
    ) -> Result<Option<(u64, usize)>, String> {
        let vertex_records = shaders.vertex.export_records;
        let pixel_records = shaders.pixel.export_records;
        if vertex_records == 0 && pixel_records == 0 {
            return Ok(None);
        }
        if vertex_records != 0 && pixel_records != 0 {
            return Err("memory export from both shaders of a draw".into());
        }

        if vertex_records != 0 {
            let (first, count) = export_span(indices);
            let (offset, bytes) = self.reserve_export_records(count, vertex_records)?;
            slots[shader::MEMEXPORT_SLOT] = export_base(offset, first, vertex_records);
            // The records lie in the upload buffer
            *slots_in_cache &= !(1 << shader::MEMEXPORT_SLOT);
            return Ok(Some((offset, bytes)));
        }

        if used_slots > shader::MEMEXPORT_ROW_SLOT {
            return Err("pixel memory export with no free vertex slots".into());
        }
        let row = scissor.extent.width;
        let pixels = u64::from(row) * u64::from(scissor.extent.height);
        let (offset, bytes) = self.reserve_export_records(pixels, pixel_records)?;

        // The shader counts pixels from the target's corner, the records start at the scissor's
        let first_pixel = (scissor.offset.y as u32)
            .wrapping_mul(row)
            .wrapping_add(scissor.offset.x as u32);
        slots[shader::MEMEXPORT_SLOT] = export_base(offset, first_pixel, pixel_records);
        slots[shader::MEMEXPORT_ROW_SLOT] = row;
        Ok(Some((offset, bytes)))
    }

    /// Zeroed records (eA 0: not written) for `invocations` runs of a shader: offset and bytes.
    fn reserve_export_records(
        &mut self,
        invocations: u64,
        records: u32,
    ) -> Result<(u64, usize), String> {
        let bytes = invocations * u64::from(records * shader::MEMEXPORT_RECORD_WORDS * 4);
        if bytes > MEMEXPORT_BYTES_MAX {
            return Err(format!(
                "memory export of {invocations} vertices or pixels too large"
            ));
        }
        let offset = self.upload_zeroed(bytes as usize)?;
        Ok((offset, bytes as usize))
    }

    /// Uploads the vertex words and index list one draw reads, and reserves memory-export
    /// records when the vertex shader writes them.
    pub(super) fn prepare_draw_vertices<'a>(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        setup: &DrawSetup<'a>,
        raster: &DrawRasterPlan,
    ) -> Result<PreparedVertices<'a>, String> {
        let shaders = &setup.shaders;
        let indices = setup.indices;
        let PreparedList {
            maximum: maximum_index,
            lowest: lowest_index,
            range: cached_indices,
            ..
        } = setup.list;
        let DrawRasterPlan {
            rectangles,
            scissor,
            ..
        } = *raster;
        let vertex = shaders.vertex.key;
        let shader = self.shaders[&vertex].as_ref().expect("ok");
        let translated = shader.interface();
        let plan = shader.vertex_plan;
        let position = translated.position_fetch;
        let position_format = translated.position_format;
        let position_signed = translated.position_signed;
        let position_index_computed = translated.position_index_computed;
        let vertices = vertex_upload_count(maximum_index);
        // Settle the inputs before scanning fields or looking up cached copies.
        // Computed indices use WHOLE_BUFFER until their fields are readable.
        let submission = self.submissions;
        let vertex_slots = &plan.slots[..plan.count];
        for (slot, &constant) in vertex_slots.iter().enumerate() {
            let binding = VertexBinding::read(bus.registers(), constant);
            let needed = vertices.saturating_mul(plan.bounds[slot].1);
            self.prepare_ram_access(bus, binding.address(), binding.words().min(needed) * 4)?;
        }
        self.restart_if_submitted_since(submission)?;
        let patch_draw = shaders.vertex.tessellated || primitive::is_patch(draw.primitive());
        let index_range = maximum_index.map(|highest| (lowest_index.min(highest), highest));
        let slot_reach = match index_range {
            Some(indices) if plan.computed && !patch_draw => self.vertex_ranges.computed_reach(
                bus,
                self.shaders[&vertex].as_ref().expect("ok"),
                indices,
                self.frames + 1,
                self.draws,
                draw.vertex_hash,
            ),
            _ => plan.direct_reach(index_range, patch_draw),
        };
        let strides = &plan.strides[..plan.count];
        // A computed position index may not match the draw's vertex numbers.
        if let Some((slot, offset)) = position.filter(|_| !position_index_computed) {
            if slot < vertex_slots.len()
                && self
                    .positions_checked
                    .insert(draw.vertex_hash, ())
                    .is_none()
            {
                self.check_positions(
                    bus,
                    draw,
                    PositionStream {
                        constant: vertex_slots[slot],
                        stride: strides[slot],
                        offset,
                        format: position_format,
                        vertices,
                    },
                )?;
            }
        }
        let mut indices = std::borrow::Cow::Borrowed(indices);
        let (mut slots, mut slots_in_cache) = if !rectangles && debug().dump_draw.is_none() {
            self.upload_direct_slots(bus, &plan, &slot_reach)?
        } else {
            // Dumps see the original words, before rectangle expansion.
            let mut data = Vec::with_capacity(plan.count);
            for (slot, &constant) in vertex_slots.iter().enumerate() {
                let (_, needed) = slot_reach[slot];
                data.push(Self::vertex_words(
                    bus,
                    constant,
                    needed,
                    plan.field_indexed[slot],
                )?);
            }
            self.dump_prepared_draw(
                bus,
                DrawDump {
                    draw,
                    indices: &indices,
                    vertex,
                    pixel: shaders.pixel.key,
                    plan: &plan,
                    words: &data,
                },
            );
            if self.control.patch & shader::PATCH_RECTANGLE != 0 {
                indices = std::borrow::Cow::Owned(shader::rectangle_corners(&indices)?);
            } else if rectangles {
                indices = std::borrow::Cow::Owned(crate::geometry::expand_rectangles(
                    &indices,
                    &mut data,
                    strides,
                    position,
                    position_format,
                    position_signed,
                )?);
            }
            let mut slots = [0; shader::VERTEX_SLOTS];
            for (base, words) in slots.iter_mut().zip(data) {
                *base = (self.upload(word_bytes(&words))? / 4) as u32;
            }
            (slots, 0)
        };
        let (index_buffer, index_type, draw_indices, index_count) =
            self.place_draw_indices(&indices, cached_indices)?;
        let memexport_region = self.reserve_draw_memexport(
            shaders,
            plan.count,
            &indices,
            scissor,
            &mut slots,
            &mut slots_in_cache,
        )?;
        Ok(PreparedVertices {
            indices,
            slots,
            slots_in_cache,
            index_buffer,
            index_type,
            draw_indices,
            index_count,
            memexport_region,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{export_base, export_span, shader, vertex_read_end, PaddingStats};

    #[test]
    fn vertex_exports_keep_index_distances_without_an_unused_prefix() {
        assert_eq!(export_span(&[]), (0, 0));
        assert_eq!(export_span(&[7, 7]), (7, 1));
        assert_eq!(export_span(&[0, u32::MAX]), (0, 1u64 << 32));
        for first in [0, 7152, u32::MAX - 3] {
            let indices = [first + 2, first, first + 3, first + 2];
            assert_eq!(export_span(&indices), (first, 4));
            let offset = 256;
            let records = 11;
            let stride = records * shader::MEMEXPORT_RECORD_WORDS;
            let base = export_base(offset, first, records);
            for index in indices {
                let word = base.wrapping_add(index.wrapping_mul(stride));
                assert_eq!(word, (offset / 4) as u32 + (index - first) * stride);
            }
        }
    }

    #[test]
    fn padding_counts_each_binding_and_logs_new_bursts() {
        let mut stats = PaddingStats::default();
        assert!(stats.should_log(29));
        assert!(!stats.should_log(29));
        assert!(stats.should_log(30));
        assert!(!stats.should_log(31));
        assert!(stats.should_log(32));
        assert!(stats.should_log(40));
        assert_eq!((stats.frames, stats.bindings), (5, 6));
    }

    #[test]
    fn only_a_bounded_field_index_extends_a_short_binding() {
        assert_eq!(vertex_read_end(24, 12, true), 12);
        assert_eq!(vertex_read_end(24, 48, true), 48);
        assert_eq!(vertex_read_end(24, shader::WHOLE_BUFFER, true), 24);
        assert_eq!(vertex_read_end(24, 48, false), 24);
    }
}

#[cfg(test)]
mod plan_tests {
    use super::*;

    fn two_vertices(source: u32, primitive: u32) -> Draw<'static> {
        Draw {
            opcode: 0,
            initiator: (2 << 16) | (source << 6) | primitive,
            payload: &[],
            vertex_shader: &[],
            pixel_shader: &[],
            vertex_hash: 0,
            pixel_hash: 0,
        }
    }

    #[test]
    fn auto_indices_narrow_only_the_direct_slots_in_whole_words() {
        let draw = two_vertices(SOURCE_AUTO, primitive::POINT_LIST);
        let mut plan = VertexPlan {
            count: 2,
            ..VertexPlan::default()
        };
        plan.slots[..2].copy_from_slice(&[7, 9]);
        plan.bounds[..2].copy_from_slice(&[(4, 4), (0, shader::WHOLE_BUFFER)]);
        let mut r = frey_gpu::registers::Registers::default();
        r.set(reg::VGT_INDX_OFFSET, 4);
        r.set(reg::FETCH_CONSTANTS + 14, 0x2003);
        r.set(reg::FETCH_CONSTANTS + 18, 0x3003);
        r.set(reg::FETCH_CONSTANTS + 19, 64 << 2);
        for endian in 0..4 {
            r.set(reg::FETCH_CONSTANTS + 15, (64 << 2) | endian);
            let mut reads = Vec::new();
            assert!(!plan.reads(&r, &draw, |at, bytes| {
                reads.push((at, bytes));
                false
            }));
            assert_eq!(reads, [(0x2040, 32), (0x3000, 256)]);
        }
        let hits = |byte| plan.reads(&r, &draw, |at, bytes| (at..at + bytes).contains(&byte));
        assert!(!hits(0x203f) && hits(0x2040) && hits(0x205f) && !hits(0x2060));
        assert!(hits(0x30ff));
    }

    #[test]
    fn uncertain_vertex_reads_keep_the_full_binding() {
        let mut plan = VertexPlan {
            count: 1,
            ..VertexPlan::default()
        };
        plan.bounds[0] = (4, 4);
        let mut r = frey_gpu::registers::Registers::default();
        for (source, primitive, offset, address, words) in [
            (SOURCE_DMA, primitive::POINT_LIST, 1, 0x1000, 24),
            (SOURCE_IMMEDIATE, primitive::POINT_LIST, 1, 0x1000, 24),
            (SOURCE_AUTO, primitive::QUAD_PATCH, 1, 0x1000, 24),
            (SOURCE_AUTO, primitive::RECTANGLE_LIST, 1, 0x1000, 24),
            (SOURCE_AUTO, primitive::POINT_LIST, 1, 0x1000, 9),
            (SOURCE_AUTO, primitive::POINT_LIST, 1, 0xe000_1000, 24),
            (SOURCE_AUTO, primitive::POINT_LIST, 1, 0x1fff_fff0, 24),
            (SOURCE_AUTO, primitive::POINT_LIST, u32::MAX, 0x1000, 24),
        ] {
            let draw = two_vertices(source, primitive);
            r.set(reg::VGT_INDX_OFFSET, offset);
            r.set(reg::FETCH_CONSTANTS, address | 3);
            r.set(reg::FETCH_CONSTANTS + 1, words << 2);
            assert!(plan.reads(&r, &draw, |at, bytes| (at, bytes) == (address, words * 4)));
        }
    }

    #[test]
    fn prepared_vertex_ranges_match_the_general_fetch_path() {
        let mut plan = VertexPlan {
            count: 4,
            ..VertexPlan::default()
        };
        plan.bounds[..4].copy_from_slice(&[(0, 0), (3, 5), (0, u32::MAX), (32, 32)]);
        for patch in [false, true] {
            for indices in [None, Some((5, 11)), Some((u32::MAX - 1, u32::MAX))] {
                let reach = plan.direct_reach(indices, patch);
                for (i, &(stride, words)) in plan.bounds.iter().enumerate() {
                    let expected = crate::vertex_index_reach::slot_words(
                        None,
                        stride,
                        words,
                        indices,
                        patch,
                        &|_, _| unreachable!(),
                    );
                    assert_eq!(reach[i], expected);
                }
            }
        }
    }
}
