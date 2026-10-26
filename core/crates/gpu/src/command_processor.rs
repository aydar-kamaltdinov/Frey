//! The command processor: executes PM4 packets from the ring buffer and indirect buffers.
//!
//! Ring buffer (homebrew drivers libxenon, gpu-005): physical base, size, a read pointer the GPU
//! advances and optionally writes back to memory, and a write pointer the CPU sets through the
//! MMIO register CP_RB_WPTR. Pointers count dwords.
//!
//! Synchronisation the D3D runtime relies on: scratch registers mirrored to memory, MEM_WRITE and
//! EVENT_WRITE_SHD fences, WAIT_REG_MEM (the processor stops until the condition holds and is
//! retried later), INTERRUPT (raises the CPU interrupt). Drawing is not implemented yet: draws
//! are counted and reported once ("draw dropped: no renderer").
//!
//! Speed (decision F8): no allocation per packet (one reusable payload buffer), registers and
//! constants in one flat array (SET_CONSTANT targets register space).

use std::collections::BTreeMap;

use crate::bus::{GpuBus, PHYSICAL_MASK};
use crate::pm4::opcodes::*;
use crate::pm4::Packet;
use crate::registers::*;

/// Indirect buffers may chain this deep
const MAX_INDIRECT_DEPTH: u32 = 4;
/// SET_CONSTANT targets: type in the high half of the first word, offset in the low half;
/// the type selects a register range (freedreno a2xx)
const CONSTANT_TYPE_SHIFT: u32 = 16;
const CONSTANT_OFFSET_MASK: u32 = 0x7FF;
const CONSTANT_BASES: [u32; 5] = [0x4000, 0x4800, 0x4900, 0x4908, 0x2000];
/// WAIT_REG_MEM / COND_WRITE: function in bits 0-2, memory (not register) when bit 4 is set
const WAIT_FUNCTION_MASK: u32 = 0x7;
const WAIT_MEMORY_SPACE: u32 = 1 << 4;
/// COND_WRITE: write to memory (not a register) when bit 8 is set
const COND_WRITE_MEMORY: u32 = 1 << 8;
/// Memory addresses in packets carry an endian-swap mode in their low two bits
const ADDRESS_MASK: u32 = PHYSICAL_MASK & !0x3;
/// RB_SAMPLE_COUNT_ADDR (NFS writes it before each ZPASS_DONE event write)
const RB_SAMPLE_COUNT_ADDR: u32 = 0x2325;
/// Occlusion counter entries and the samples a draw counts for (see EVENT_WRITE_ZPD)
const SAMPLE_COUNT_ENTRIES: u32 = 4;
const SAMPLES_PER_DRAW: u32 = 1024;
/// IM_LOAD shader types
const SHADER_VERTEX: u32 = 0;
const SHADER_PIXEL: u32 = 1;
const SHADER_TYPE_MASK: u32 = 0x3;
/// IM_LOAD_IMMEDIATE: size in the low half of the second word
const IMMEDIATE_SIZE_MASK: u32 = 0xFFFF;

#[derive(Clone, Copy, Debug, Default)]
pub struct Ring {
    pub base: u32,
    pub size_dwords: u32,
}

/// What the processor did in one `process` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    /// Read pointer reached the write pointer
    Idle,
    /// A WAIT_REG_MEM condition does not hold yet; call again later
    Waiting,
}

#[derive(Debug)]
pub struct Statistics {
    pub packets: u64,
    /// Predicated packets skipped by the bin mask
    pub predicated_skipped: u64,
    /// Predicated draws by (bin select, ran): which bands the tiled passes drew in
    pub predicated_draws: std::collections::BTreeMap<(u64, bool), u64>,
    /// Executions of each indirect buffer (base address) from its start
    pub indirect_runs: std::collections::HashMap<u32, u64>,
    /// Ring dwords the CPU made available (write pointer advances) and the processor consumed
    pub ring_written: u64,
    pub ring_consumed: u64,
    last_write_pointer: u32,
    pub type3: [u64; 128],
    pub draws: u64,
    pub register_writes: u64,
}

impl Default for Statistics {
    fn default() -> Self {
        Self {
            packets: 0,
            predicated_skipped: 0,
            predicated_draws: Default::default(),
            indirect_runs: std::collections::HashMap::new(),
            ring_written: 0,
            ring_consumed: 0,
            last_write_pointer: 0,
            type3: [0; 128],
            draws: 0,
            register_writes: 0,
        }
    }
}

/// A WAIT_REG_MEM the command processor is stopped on: memory or register `address & mask`
/// read as `value`, compared by `function` with `reference`
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WaitState {
    pub memory: bool,
    pub address: u32,
    pub mask: u32,
    pub value: u32,
    pub function: u32,
    pub reference: u32,
}

impl std::fmt::Display for WaitState {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "{} {:#x} & {:#x} = {:#x}, function {} reference {:#x}",
            if self.memory { "memory" } else { "register" },
            self.address,
            self.mask,
            self.value,
            self.function,
            self.reference
        )
    }
}

#[derive(Default)]
pub struct CommandProcessor {
    /// Executes draws (the Vulkan renderer); None counts and drops them
    pub renderer: Option<Box<dyn crate::renderer::Renderer>>,
    pub ring: Option<Ring>,
    pub read_pointer: u32,
    /// Physical address the read pointer is written back to
    pub read_pointer_writeback: Option<u32>,
    /// Last loaded shader microcode
    pub vertex_shader: Vec<u32>,
    pub pixel_shader: Vec<u32>,
    /// Hashes of the loaded shaders' words (as shader dump names), made once per load
    pub vertex_shader_hash: u64,
    pub pixel_shader_hash: u64,
    /// Every distinct shader loaded so far, for listings: (pixel, words) by hash
    pub loaded_shaders: std::collections::HashMap<u64, (bool, Vec<u32>)>,
    /// CP interrupts raised since the last `take_interrupts`
    pub interrupts: Vec<u32>,
    pub statistics: Statistics,
    /// Each warning once (reason text)
    /// Missing features and dropped work, by reason, with how often each happened
    pub warnings: BTreeMap<String, u64>,
    /// Indirect buffers being executed when a wait stopped the processor: (base, size, next
    /// index), outermost first, the innermost last; execution resumes from the last
    indirect_stack: Vec<(u32, u32, u32)>,
    /// Frames of the wait being unwound right now, innermost first
    blocked_frames: Vec<(u32, u32, u32)>,
    /// PFP bin registers (64-bit): predicated packets run when they share a bit
    bin_mask: BinRegister,
    bin_select: BinRegister,
    /// Draws to describe (`FREY_LOG_DRAWS`): how many more, and the descriptions
    pub draw_log_remaining: usize,
    pub draw_log: Vec<String>,
    /// VdSwap markers seen: the frame number in draw logs
    pub frames: u64,
    /// The WAIT_REG_MEM the processor is stopped on, for reports
    pub waiting_on: Option<WaitState>,
    /// Where that packet is: stream base, its size in dwords, packet index, ring (wraps)
    pub waiting_at: Option<(u32, u32, u32, bool)>,
    payload: Vec<u32>,
}

/// A 64-bit bin register; all bins until a title sets it.
#[derive(Clone, Copy, Debug)]
struct BinRegister(u64);

impl Default for BinRegister {
    fn default() -> Self {
        Self(u64::MAX)
    }
}

/// Where packets come from: the ring (wrapping) or an indirect buffer (linear).
#[derive(Clone, Copy)]
struct Stream {
    base: u32,
    size: u32,
    wrap: bool,
}

impl Stream {
    fn address(&self, index: u32) -> u32 {
        let index = if self.wrap { index % self.size } else { index };
        self.base.wrapping_add(4 * index) & PHYSICAL_MASK
    }
}

fn compare(function: u32, value: u32, reference: u32) -> bool {
    match function {
        0 => true,
        1 => value < reference,
        2 => value <= reference,
        3 => value == reference,
        4 => value != reference,
        5 => value >= reference,
        6 => value > reference,
        _ => false,
    }
}

impl CommandProcessor {
    pub fn set_ring(&mut self, base: u32, size_dwords: u32) {
        self.ring = Some(Ring {
            base: base & PHYSICAL_MASK,
            size_dwords,
        });
        // A new ring starts clean: nothing from the old one may resume
        self.read_pointer = 0;
        self.indirect_stack.clear();
        self.blocked_frames.clear();
        self.waiting_on = None;
    }

    fn warn(&mut self, reason: impl Into<String>) {
        *self.warnings.entry(reason.into()).or_default() += 1;
    }

    /// Executes ring packets until the read pointer meets the write pointer or a wait blocks.
    /// Whether `process` has packets to look at (the ring advanced or an indirect buffer is
    /// in progress), for timing reports.
    pub fn has_work(&self, bus: &mut dyn GpuBus) -> bool {
        let Some(ring) = self.ring else {
            return false;
        };
        !self.indirect_stack.is_empty()
            || bus.registers().get(CP_RB_WPTR) % ring.size_dwords.max(1) != self.read_pointer
    }

    pub fn process(&mut self, bus: &mut dyn GpuBus) -> Progress {
        let Some(ring) = self.ring else {
            return Progress::Idle;
        };
        let stream = Stream {
            base: ring.base,
            size: ring.size_dwords,
            wrap: true,
        };
        if !self.resume_indirect(bus) {
            self.publish_read_pointer(bus);
            return Progress::Waiting;
        }
        let size = ring.size_dwords.max(1);
        let write_pointer = bus.registers().get(CP_RB_WPTR) % size;
        let advanced = (write_pointer + size - self.statistics.last_write_pointer % size) % size;
        self.statistics.ring_written += advanced as u64;
        self.statistics.last_write_pointer = write_pointer;
        loop {
            let write_pointer = bus.registers().get(CP_RB_WPTR) % ring.size_dwords.max(1);
            if self.read_pointer == write_pointer {
                self.publish_read_pointer(bus);
                return Progress::Idle;
            }
            match self.execute(bus, stream, self.read_pointer, 0) {
                Some(next) => {
                    self.statistics.ring_consumed += (next - self.read_pointer) as u64;
                    self.read_pointer = next % ring.size_dwords
                }
                None => {
                    self.publish_read_pointer(bus);
                    return Progress::Waiting;
                }
            }
            if !self.blocked_frames.is_empty() {
                self.park_blocked_frames();
                self.publish_read_pointer(bus);
                return Progress::Waiting;
            }
        }
    }

    fn publish_read_pointer(&mut self, bus: &mut dyn GpuBus) {
        let pointer = self.read_pointer;
        bus.registers().set(CP_RB_RPTR, pointer);
        if let Some(address) = self.read_pointer_writeback {
            bus.write_physical(address, pointer);
        }
    }

    /// Runs the indirect buffer `[base, base + size)` from `index`; false if a wait stopped it
    /// (its frames are then in `blocked_frames`, innermost first).
    fn run_indirect(
        &mut self,
        bus: &mut dyn GpuBus,
        base: u32,
        size: u32,
        mut index: u32,
        depth: u32,
    ) -> bool {
        if depth > MAX_INDIRECT_DEPTH {
            self.warn("pm4: indirect buffers nested too deep");
            return true;
        }
        let stream = Stream {
            base,
            size,
            wrap: false,
        };
        while index < size {
            let pending = self.blocked_frames.len();
            match self.execute(bus, stream, index, depth) {
                // A nested buffer stopped inside this packet: continue after it later
                Some(next) if self.blocked_frames.len() > pending => {
                    self.blocked_frames.push((base, size, next));
                    return false;
                }
                Some(next) => index = next,
                None => {
                    self.blocked_frames.push((base, size, index));
                    return false;
                }
            }
        }
        true
    }

    /// Moves the frames of a wait onto the resume stack (innermost last).
    fn park_blocked_frames(&mut self) {
        while let Some(frame) = self.blocked_frames.pop() {
            self.indirect_stack.push(frame);
        }
    }

    /// Continues indirect buffers a wait stopped, innermost first; false if still waiting.
    fn resume_indirect(&mut self, bus: &mut dyn GpuBus) -> bool {
        while let Some((base, size, index)) = self.indirect_stack.pop() {
            let depth = self.indirect_stack.len() as u32 + 1;
            if !self.run_indirect(bus, base, size, index, depth) {
                self.park_blocked_frames();
                return false;
            }
        }
        true
    }

    /// Executes the packet at `index`; returns the index after it, or `None` if it must wait.
    fn execute(
        &mut self,
        bus: &mut dyn GpuBus,
        stream: Stream,
        index: u32,
        depth: u32,
    ) -> Option<u32> {
        let header = bus.read_physical(stream.address(index));
        let packet = Packet::decode(header);
        let words = packet.payload_words();
        self.payload.clear();
        for offset in 0..words {
            let word = bus.read_physical(stream.address(index + 1 + offset));
            self.payload.push(word);
        }
        self.statistics.packets += 1;
        match packet {
            Packet::Type0 {
                base, one_register, ..
            } => {
                for offset in 0..words {
                    let register = if one_register { base } else { base + offset };
                    let value = self.payload[offset as usize];
                    self.write_register(bus, register, value);
                }
            }
            Packet::Type1 { first, second } => {
                let (a, b) = (self.payload[0], self.payload[1]);
                self.write_register(bus, first, a);
                self.write_register(bus, second, b);
            }
            Packet::Type2 => {}
            Packet::Type3 {
                opcode, predicated, ..
            } => {
                self.statistics.type3[opcode as usize] += 1;
                // Predicated packets run only in the bin passes the bin mask selects (D3D's
                // predicated tiling replays a frame once per screen band)
                let skipped = predicated
                    && self.bin_mask.0 & self.bin_select.0 == 0
;
                if predicated && matches!(opcode, DRAW_INDX | DRAW_INDX_2) {
                    *self
                        .statistics
                        .predicated_draws
                        .entry((self.bin_select.0, !skipped))
                        .or_default() += 1;
                }
                if skipped {
                    self.statistics.predicated_skipped += 1;
                    return Some(index + 1 + words);
                }
                if !self.execute_type3(bus, opcode, depth) {
                    self.waiting_at = Some((stream.base, stream.size, index, stream.wrap));
                    return None;
                }
            }
        }
        Some(index + 1 + words)
    }

    fn write_register(&mut self, bus: &mut dyn GpuBus, register: u32, value: u32) {
        self.statistics.register_writes += 1;
        bus.registers().set(register, value);
        let scratch_end = SCRATCH_REG0 + SCRATCH_REGISTER_COUNT;
        if (SCRATCH_REG0..scratch_end).contains(&register) {
            let index = register - SCRATCH_REG0;
            let mask = bus.registers().get(SCRATCH_UMSK);
            if mask & (1 << index) != 0 {
                let address = bus.registers().get(SCRATCH_ADDR) & ADDRESS_MASK;
                bus.write_physical(address + 4 * index, value);
            }
        }
        if register == CP_INT_ACK {
            let status = bus.registers().get(CP_INT_STATUS);
            bus.registers().set(CP_INT_STATUS, status & !value);
        }
    }

    /// Reads a register or memory word for WAIT_REG_MEM / COND_WRITE.
    fn poll(bus: &mut dyn GpuBus, info: u32, address: u32) -> u32 {
        if info & WAIT_MEMORY_SPACE != 0 {
            bus.read_physical(address & ADDRESS_MASK)
        } else {
            bus.registers().get(address)
        }
    }

    /// Returns false when the packet must wait.
    fn execute_type3(&mut self, bus: &mut dyn GpuBus, opcode: u8, depth: u32) -> bool {
        let p = |index: usize, payload: &Vec<u32>| payload.get(index).copied().unwrap_or(0);
        let payload = std::mem::take(&mut self.payload);
        let mut proceed = true;
        match opcode {
            NOP if payload.starts_with(&crate::pm4::SWAP_MARKER) => {
                self.frames += 1;
                if let Some(renderer) = self.renderer.as_mut() {
                    // VdSwap's payload: marker (2 words), the front buffer image, more arguments
                    renderer.frame_end(bus, p(2, &payload));
                }
            }
            ME_INIT | NOP | INVALIDATE_STATE | SET_SHADER_BASES | CONTEXT_UPDATE | VIZ_QUERY
            | SET_BIN_DATA | WAIT_FOR_IDLE | SET_STATE | WAIT_UNTIL_READ => {}
            INDIRECT_BUFFER | INDIRECT_BUFFER_PFD => {
                let (base, size) = (p(0, &payload) & ADDRESS_MASK, p(1, &payload) & 0xF_FFFF);
                *self.statistics.indirect_runs.entry(base).or_default() += 1;
                if !self.run_indirect(bus, base, size, 0, depth + 1) {
                    // The ring advances past this packet; the buffer resumes from its stack
                    self.payload = payload;
                    return true;
                }
            }
            WAIT_REG_MEM => {
                let info = p(0, &payload);
                let value = Self::poll(bus, info, p(1, &payload)) & p(3, &payload);
                proceed = compare(info & WAIT_FUNCTION_MASK, value, p(2, &payload));
                // A plain value (no text built on every poll: the processor polls each turn)
                self.waiting_on = (!proceed).then(|| WaitState {
                    memory: info & WAIT_MEMORY_SPACE != 0,
                    address: p(1, &payload),
                    mask: p(3, &payload),
                    value,
                    function: info & WAIT_FUNCTION_MASK,
                    reference: p(2, &payload),
                });
            }
            REG_RMW => {
                let register = p(0, &payload);
                let value = (bus.registers().get(register) & p(1, &payload)) | p(2, &payload);
                self.write_register(bus, register, value);
            }
            COND_WRITE => {
                let info = p(0, &payload);
                let value = Self::poll(bus, info, p(1, &payload)) & p(3, &payload);
                if compare(info & WAIT_FUNCTION_MASK, value, p(2, &payload)) {
                    let (target, data) = (p(4, &payload), p(5, &payload));
                    if info & COND_WRITE_MEMORY != 0 {
                        bus.write_physical(target & ADDRESS_MASK, data);
                    } else {
                        self.write_register(bus, target, data);
                    }
                }
            }
            MEM_WRITE => {
                let address = p(0, &payload) & ADDRESS_MASK;
                for (offset, value) in payload.iter().skip(1).enumerate() {
                    bus.write_physical(address + 4 * offset as u32, *value);
                }
            }
            REG_TO_MEM => {
                let value = bus.registers().get(p(0, &payload));
                bus.write_physical(p(1, &payload) & ADDRESS_MASK, value);
            }
            EVENT_WRITE => {}
            EVENT_WRITE_SHD => {
                bus.write_physical(p(1, &payload) & ADDRESS_MASK, p(2, &payload));
            }
            EVENT_WRITE_CFL => {
                self.warn(format!("pm4: event write {opcode:#x} has no effect yet"));
            }
            EVENT_WRITE_ZPD => {
                // ZPASS_DONE: the sample counter goes to RB_SAMPLE_COUNT_ADDR, four 8-byte
                // entries of two little-endian words. Layout from NFS MW's D3D query code: it
                // fills the words at +0, +8, +16, +24 of the end block with 0xFFFFFEED and
                // waits until all are overwritten (8258FA4C), then sums (w16 + w20) of the
                // end block minus the same of the begin block 0x20 bytes on (8258FAB4).
                // Approximation: no real sample count yet; the counter grows by
                // SAMPLES_PER_DRAW a draw, so a query is visible when anything was drawn
                // between its begin and end.
                self.warn("pm4: occlusion query counts draws, not samples (approximation)");
                let address = bus.registers().get(RB_SAMPLE_COUNT_ADDR) & ADDRESS_MASK;
                let counter = (self.statistics.draws as u32).wrapping_mul(SAMPLES_PER_DRAW);
                for entry in 0..SAMPLE_COUNT_ENTRIES {
                    bus.write_physical(address + 8 * entry, counter.swap_bytes());
                    bus.write_physical(address + 8 * entry + 4, 0);
                }
            }
            SET_CONSTANT => {
                let target = p(0, &payload);
                let kind = (target >> CONSTANT_TYPE_SHIFT) as usize;
                match CONSTANT_BASES.get(kind) {
                    Some(base) => {
                        let first = base + (target & CONSTANT_OFFSET_MASK);
                        for (offset, value) in payload.iter().skip(1).enumerate() {
                            self.write_register(bus, first + offset as u32, *value);
                        }
                    }
                    None => self.warn(format!("pm4: SET_CONSTANT type {kind}")),
                }
            }
            LOAD_CONSTANT_CONTEXT => self.warn("pm4: LOAD_CONSTANT_CONTEXT not implemented"),
            SET_BIN_MASK => {
                self.bin_mask = BinRegister(p(0, &payload) as u64 | (p(1, &payload) as u64) << 32)
            }
            SET_BIN_SELECT => {
                self.bin_select = BinRegister(p(0, &payload) as u64 | (p(1, &payload) as u64) << 32)
            }
            IM_LOAD => {
                // Xenos: two words, address | type and start << 16 | size (NFS: 1837C001
                // 000000A8, a pixel shader of 0xA8 words)
                let kind = p(0, &payload) & SHADER_TYPE_MASK;
                let address = p(0, &payload) & ADDRESS_MASK;
                let size = p(1, &payload) & IMMEDIATE_SIZE_MASK;
                let words: Vec<u32> = (0..size)
                    .map(|i| bus.read_physical(address + 4 * i))
                    .collect();
                self.store_shader(kind, words);
            }
            IM_LOAD_IMMEDIATE => {
                let kind = p(0, &payload) & SHADER_TYPE_MASK;
                let size = (p(1, &payload) & IMMEDIATE_SIZE_MASK) as usize;
                let words: Vec<u32> = payload.iter().skip(2).take(size).copied().collect();
                self.store_shader(kind, words);
            }
            DRAW_INDX | DRAW_INDX_2 | DRAW_INDX_BIN | DRAW_INDX_2_BIN => {
                self.statistics.draws += 1;
                if self.draw_log_remaining > 0 {
                    self.draw_log_remaining -= 1;
                    let line = self.describe_draw(bus, opcode, &payload);
                    self.draw_log.push(line);
                }
                self.render(bus, opcode, &payload);
            }
            INTERRUPT | XE_INTERRUPT => {
                let status = bus.registers().get(CP_INT_STATUS) | p(0, &payload);
                bus.registers().set(CP_INT_STATUS, status);
                self.interrupts.push(p(0, &payload));
            }
            COND_EXEC => self.warn("pm4: COND_EXEC not implemented"),
            other => {
                if std::env::var("FREY_LOG_UNKNOWN_PM4").is_ok() && self.statistics.draws % 5000 == 0 {
                    eprintln!("pm4 {other:#04x} payload {:08X?}", payload);
                }
                self.warn(format!("pm4: type-3 opcode {other:#04x} not implemented"))
            }
        }
        self.payload = payload;
        proceed
    }

    fn render(&mut self, bus: &mut dyn GpuBus, opcode: u8, payload: &[u32]) {
        let Some(mut renderer) = self.renderer.take() else {
            self.warn("draw dropped: no renderer");
            return;
        };
        let indexed = opcode == DRAW_INDX || opcode == DRAW_INDX_BIN;
        // DRAW_INDX: viz query, initiator, index base, index size; DRAW_INDX_2: initiator, data
        let (initiator, rest) = if indexed {
            (
                payload.get(1).copied().unwrap_or(0),
                payload.get(2..).unwrap_or(&[]),
            )
        } else {
            (
                payload.first().copied().unwrap_or(0),
                payload.get(1..).unwrap_or(&[]),
            )
        };
        let draw = crate::renderer::Draw {
            opcode,
            initiator,
            payload: rest,
            vertex_shader: &self.vertex_shader,
            pixel_shader: &self.pixel_shader,
            vertex_hash: self.vertex_shader_hash,
            pixel_hash: self.pixel_shader_hash,
        };
        if let Err(reason) = renderer.draw(bus, &draw) {
            self.warn(format!("draw dropped: {reason}"));
        }
        self.renderer = Some(renderer);
    }

    /// One line about a draw for `FREY_LOG_DRAWS`: initiator, render target, copy (resolve)
    /// state, viewport, shaders, the first vertex fetch constants.
    fn describe_draw(&self, bus: &mut dyn GpuBus, opcode: u8, payload: &[u32]) -> String {
        use std::hash::{Hash, Hasher};
        let hash = |words: &Vec<u32>| {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            words.hash(&mut hasher);
            hasher.finish() & 0xFFFF
        };
        let r = bus.registers();
        let initiator = if opcode == DRAW_INDX || opcode == DRAW_INDX_BIN {
            payload.get(1).copied().unwrap_or(0)
        } else {
            payload.first().copied().unwrap_or(0)
        };
        let float = |register: u32| f32::from_bits(r.get(register));
        let fetch: Vec<String> = [0u32, 95]
            .iter()
            .map(|slot| {
                let base = VERTEX_FETCH_CONSTANTS + 2 * slot;
                format!("vf{slot} {:08X} {:08X}", r.get(base), r.get(base + 1))
            })
            .collect();
        format!(
            "frame {} op {opcode:#x} prim {} src {} count {} | surface {:08X} color {:08X} depth {:08X} mode {} | copy {:08X} dest {:08X} pitch {:08X} info {:08X} | vport x {}*{} y {}*{} | vs {:04x} ps {:04x} | {} | payload {:08X?}",
            self.frames,
            initiator & 0x3F,
            (initiator >> 6) & 0x3,
            initiator >> 16,
            r.get(RB_SURFACE_INFO),
            r.get(RB_COLOR_INFO),
            r.get(RB_DEPTH_INFO),
            r.get(RB_MODECONTROL) & 0x7,
            r.get(RB_COPY_CONTROL),
            r.get(RB_COPY_DEST_BASE),
            r.get(RB_COPY_DEST_PITCH),
            r.get(RB_COPY_DEST_INFO),
            float(PA_CL_VPORT_XSCALE),
            float(PA_CL_VPORT_XSCALE + 1),
            float(PA_CL_VPORT_XSCALE + 2),
            float(PA_CL_VPORT_XSCALE + 3),
            hash(&self.vertex_shader),
            hash(&self.pixel_shader),
            fetch.join(", "),
            &payload[..payload.len().min(4)]
        )
    }

    fn store_shader(&mut self, kind: u32, words: Vec<u32>) {
        let hash = crate::renderer::shader_hash(&words);
        if kind == SHADER_VERTEX || kind == SHADER_PIXEL {
            self.loaded_shaders
                .entry(hash)
                .or_insert_with(|| (kind == SHADER_PIXEL, words.clone()));
        }
        match kind {
            SHADER_VERTEX => (self.vertex_shader, self.vertex_shader_hash) = (words, hash),
            SHADER_PIXEL => (self.pixel_shader, self.pixel_shader_hash) = (words, hash),
            other => self.warn(format!("pm4: IM_LOAD shader type {other}")),
        }
    }

    pub fn take_interrupts(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.interrupts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registers::Registers;

    struct FakeBus {
        memory: Vec<u32>,
        registers: Registers,
    }

    impl GpuBus for FakeBus {
        fn read_physical(&mut self, physical: u32) -> u32 {
            self.memory[(physical / 4) as usize]
        }
        fn write_physical(&mut self, physical: u32, value: u32) {
            self.memory[(physical / 4) as usize] = value;
        }
        fn registers(&mut self) -> &mut Registers {
            &mut self.registers
        }
    }

    const RING: u32 = 0x1000;
    const RING_DWORDS: u32 = 64;

    fn bus_with(packets: &[u32]) -> (FakeBus, CommandProcessor) {
        let mut bus = FakeBus {
            memory: vec![0; 0x2000],
            registers: Registers::default(),
        };
        for (index, word) in packets.iter().enumerate() {
            bus.memory[RING as usize / 4 + index] = *word;
        }
        bus.registers.set(CP_RB_WPTR, packets.len() as u32);
        let mut cp = CommandProcessor::default();
        cp.set_ring(RING, RING_DWORDS);
        (bus, cp)
    }

    fn type3(opcode: u8, payload: &[u32]) -> Vec<u32> {
        let mut words =
            vec![0xC000_0000 | ((payload.len() as u32 - 1) << 16) | ((opcode as u32) << 8)];
        words.extend_from_slice(payload);
        words
    }

    #[test]
    fn mem_write_is_a_fence_the_cpu_can_read() {
        let (mut bus, mut cp) = bus_with(&type3(MEM_WRITE, &[0x100 | 2, 7, 8]));
        assert_eq!(cp.process(&mut bus), Progress::Idle);
        assert_eq!(bus.memory[0x100 / 4], 7);
        assert_eq!(bus.memory[0x104 / 4], 8);
        assert_eq!(bus.registers.get(CP_RB_RPTR), 4);
    }

    #[test]
    fn scratch_registers_mirror_to_memory() {
        let mut packets = vec![0x0000_0000 | SCRATCH_UMSK, 0x1];
        packets.extend([SCRATCH_ADDR, 0x200]);
        packets.extend([SCRATCH_REG0, 42]);
        let (mut bus, mut cp) = bus_with(&packets);
        cp.process(&mut bus);
        assert_eq!(bus.memory[0x200 / 4], 42);
    }

    #[test]
    fn wait_reg_mem_stops_until_the_condition_holds() {
        // wait until memory[0x300] == 1 (function 3, memory space)
        let mut packets = type3(
            WAIT_REG_MEM,
            &[3 | WAIT_MEMORY_SPACE, 0x300, 1, 0xFFFF_FFFF, 0],
        );
        packets.extend(type3(MEM_WRITE, &[0x304, 5]));
        let (mut bus, mut cp) = bus_with(&packets);
        assert_eq!(cp.process(&mut bus), Progress::Waiting);
        assert_eq!(bus.memory[0x304 / 4], 0);
        bus.memory[0x300 / 4] = 1;
        assert_eq!(cp.process(&mut bus), Progress::Idle);
        assert_eq!(bus.memory[0x304 / 4], 5);
    }

    #[test]
    fn indirect_buffers_run_inline() {
        let indirect = type3(MEM_WRITE, &[0x400, 9]);
        let (mut bus, mut cp) = bus_with(&type3(INDIRECT_BUFFER, &[0x800, indirect.len() as u32]));
        for (index, word) in indirect.iter().enumerate() {
            bus.memory[0x800 / 4 + index] = *word;
        }
        cp.process(&mut bus);
        assert_eq!(bus.memory[0x400 / 4], 9);
    }

    #[test]
    fn waits_inside_indirect_buffers_resume_in_place() {
        let mut indirect = type3(
            WAIT_REG_MEM,
            &[3 | WAIT_MEMORY_SPACE, 0x300, 1, 0xFFFF_FFFF, 0],
        );
        indirect.extend(type3(MEM_WRITE, &[0x400, 9]));
        let mut ring = type3(INDIRECT_BUFFER, &[0x800, indirect.len() as u32]);
        ring.extend(type3(MEM_WRITE, &[0x404, 7]));
        let (mut bus, mut cp) = bus_with(&ring);
        for (index, word) in indirect.iter().enumerate() {
            bus.memory[0x800 / 4 + index] = *word;
        }
        assert_eq!(cp.process(&mut bus), Progress::Waiting);
        assert_eq!(
            bus.memory[0x404 / 4],
            0,
            "the ring must not run ahead of the buffer"
        );
        bus.memory[0x300 / 4] = 1;
        assert_eq!(cp.process(&mut bus), Progress::Idle);
        assert_eq!(bus.memory[0x400 / 4], 9);
        assert_eq!(bus.memory[0x404 / 4], 7);
    }

    #[test]
    fn nested_indirect_waits_stop_every_level() {
        let mut inner = type3(
            WAIT_REG_MEM,
            &[3 | WAIT_MEMORY_SPACE, 0x300, 1, 0xFFFF_FFFF, 0],
        );
        inner.extend(type3(MEM_WRITE, &[0x400, 1]));
        let mut outer = type3(INDIRECT_BUFFER, &[0xA00, inner.len() as u32]);
        // Runs only after the inner buffer finished: it waits for the inner buffer's write
        outer.extend(type3(
            WAIT_REG_MEM,
            &[3 | WAIT_MEMORY_SPACE, 0x400, 1, 0xFFFF_FFFF, 0],
        ));
        outer.extend(type3(MEM_WRITE, &[0x404, 2]));
        let mut ring = type3(INDIRECT_BUFFER, &[0x800, outer.len() as u32]);
        ring.extend(type3(MEM_WRITE, &[0x408, 3]));
        let (mut bus, mut cp) = bus_with(&ring);
        for (index, word) in outer.iter().enumerate() {
            bus.memory[0x800 / 4 + index] = *word;
        }
        for (index, word) in inner.iter().enumerate() {
            bus.memory[0xA00 / 4 + index] = *word;
        }
        assert_eq!(cp.process(&mut bus), Progress::Waiting);
        assert_eq!(bus.memory[0x404 / 4], 0);
        assert_eq!(bus.memory[0x408 / 4], 0);
        bus.memory[0x300 / 4] = 1;
        assert_eq!(cp.process(&mut bus), Progress::Idle);
        assert_eq!(
            [
                bus.memory[0x400 / 4],
                bus.memory[0x404 / 4],
                bus.memory[0x408 / 4]
            ],
            [1, 2, 3]
        );
    }

    #[test]
    fn set_constant_targets_register_space() {
        let (mut bus, mut cp) = bus_with(&type3(SET_CONSTANT, &[(4 << 16) | 0x5, 0xABCD]));
        cp.process(&mut bus);
        assert_eq!(bus.registers.get(0x2005), 0xABCD);
    }
}
