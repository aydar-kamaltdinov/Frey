// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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

mod completion;
mod draw_reads;

use std::collections::BTreeMap;

use crate::bus::{physical_address, GpuBus, PHYSICAL_MASK};
use crate::pm4::opcodes::*;
use crate::pm4::Packet;
use crate::registers::*;

/// Indirect buffers may chain this deep
const MAX_INDIRECT_DEPTH: u32 = 4;
/// SET_CONSTANT targets: type in the high half of the first word, offset in the low half;
/// the type selects a register range (freedreno a2xx)
const CONSTANT_TYPE_SHIFT: u32 = 16;

/// FREY_TRACE_ADDRESS (hex), read once
fn trace_address() -> Option<u32> {
    static ADDRESS: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *ADDRESS.get_or_init(|| {
        std::env::var("FREY_TRACE_ADDRESS")
            .ok()
            .and_then(|text| u32::from_str_radix(&text, 16).ok())
    })
}

/// FREY_LOG_SKIPPED (debugging: the first predicated packets the bin mask leaves out), read once
fn log_skipped() -> bool {
    static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LOG.get_or_init(|| std::env::var("FREY_LOG_SKIPPED").is_ok())
}

/// Whether registers `first..first + count` take a plain store run: no scratch register
/// (mirrored to memory), no CP_INT_ACK (clears interrupt status), no WAIT_UNTIL, no cache
/// controls or display controller register (`Registers::plain_run`)
fn plain_register_run(first: u32, count: u32) -> bool {
    let end = first.saturating_add(count);
    let scratch_end = SCRATCH_REG0 + SCRATCH_REGISTER_COUNT;
    !(first < scratch_end && end > SCRATCH_REG0)
        && !(first <= CP_INT_ACK && end > CP_INT_ACK)
        && !(first <= completion::WAIT_UNTIL && end > completion::WAIT_UNTIL)
        && !(first <= COHER_BASE_HOST && end > COHER_SIZE_HOST)
        && !(first <= TC_CNTL_STATUS && end > TC_CNTL_STATUS)
        && Registers::plain_run(first, count)
}

/// FREY_TRACE_REGISTER (hex), read once
fn trace_register() -> Option<u32> {
    static REGISTER: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *REGISTER.get_or_init(|| {
        std::env::var("FREY_TRACE_REGISTER")
            .ok()
            .and_then(|text| u32::from_str_radix(&text, 16).ok())
    })
}
const CONSTANT_OFFSET_MASK: u32 = 0x7FF;
const CONSTANT_BASES: [u32; 5] = [0x4000, 0x4800, 0x4900, 0x4908, 0x2000];
/// WAIT_REG_MEM / COND_WRITE: function in bits 0-2, memory (not register) when bit 4 is set
const WAIT_FUNCTION_MASK: u32 = 0x7;
const WAIT_MEMORY_SPACE: u32 = 1 << 4;
/// COND_WRITE: write to memory (not a register) when bit 8 is set
const COND_WRITE_MEMORY: u32 = 1 << 8;
/// Memory addresses in packets carry an endian-swap mode in their low two bits
const ADDRESS_MASK: u32 = PHYSICAL_MASK & !0x3;
/// EVENT_WRITE_EXT's extents: min/max x, y (pixels, the largest surface) and z
const WHOLE_SURFACE_EXTENTS: [u16; 6] = [0, 8191, 0, 8191, 0, 0xFFFF];
/// The low word of a 64-bit bin register
const LOW_WORD: u64 = 0xFFFF_FFFF;
/// RB_SAMPLE_COUNT_ADDR (NFS writes it before each ZPASS_DONE event write)
const RB_SAMPLE_COUNT_ADDR: u32 = 0x2325;
/// Occlusion counter entries and the samples a draw counts for (see EVENT_WRITE_ZPD)
pub const SAMPLE_COUNT_ENTRIES: u32 = 4;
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
    /// No packets to process, including after a terminal renderer failure.
    Idle,
    /// A WAIT_REG_MEM condition does not hold yet; call again later
    Waiting,
}

#[derive(Debug)]
pub struct Statistics {
    pub packets: u64,
    /// Calls to process, including calls that only service renderer results.
    pub process_calls: u64,
    /// Calls that attempted no packet, not necessarily idle on the renderer.
    pub no_packet_polls: u64,
    /// WAIT_REG_MEM checks, excluding predicated skips and failed readbacks.
    pub wait_checks: u64,
    /// Checks that stopped the stream, including unsuccessful retries.
    pub wait_blocked: u64,
    /// Checks of the same stopped packet with no intervening packet.
    pub wait_retries: u64,
    /// Retries still blocked on exactly the same predicate and masked value.
    pub wait_retries_unchanged: u64,
    /// Packet ordinal and physical address expected on resuming a blocked wait.
    retry_at: Option<(u64, u32)>,
    /// Predicated packets skipped by the bin mask, in all and by type-3 opcode
    pub predicated_skipped: u64,
    pub predicated_skipped_by_opcode: [u64; 128],
    /// Predicated draws by (bin select, ran): which bands the tiled passes drew in
    pub predicated_draws: std::collections::BTreeMap<(u64, bool), u64>,
    /// Executions of each indirect buffer (base address) from its start
    pub indirect_runs: crate::fast_hash::FastMap<u32, u64>,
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
            process_calls: 0,
            no_packet_polls: 0,
            wait_checks: 0,
            wait_blocked: 0,
            wait_retries: 0,
            wait_retries_unchanged: 0,
            retry_at: None,
            predicated_skipped: 0,
            predicated_skipped_by_opcode: [0; 128],
            predicated_draws: Default::default(),
            indirect_runs: Default::default(),
            ring_written: 0,
            ring_consumed: 0,
            last_write_pointer: 0,
            type3: [0; 128],
            draws: 0,
            register_writes: 0,
        }
    }
}

impl Statistics {
    fn checked_wait(
        &mut self,
        packet: u32,
        previous: Option<WaitState>,
        blocked: Option<WaitState>,
    ) {
        self.wait_checks += 1;
        // The ring can advance past a suspended indirect buffer. Its
        // pointer alone cannot distinguish retries from new commands.
        if self.retry_at == Some((self.packets, packet)) {
            self.wait_retries += 1;
            self.wait_retries_unchanged += u64::from(blocked.is_some() && previous == blocked);
        }
        self.wait_blocked += u64::from(blocked.is_some());
        self.retry_at = blocked.map(|_| (self.packets.wrapping_add(1), packet));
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

/// Adds one to `counts[index]`, growing the counts to it
fn count_at(counts: &mut Vec<u64>, index: usize) {
    if counts.len() <= index {
        counts.resize(index + 1, 0);
    }
    counts[index] += 1;
}

/// Places in memory shaders are remembered at (`CommandProcessor::shaders_at`); all are
/// forgotten beyond
const KNOWN_SHADER_PLACES: usize = 8192;

#[derive(Default)]
pub struct CommandProcessor {
    /// Physical address of the type-3 packet being executed (FREY_TRACE_REGISTER output)
    trace_packet: u32,
    /// Root ring packet address and publication time. Indirect resumes finish this
    /// packet's descendants before the next root can replace the stamp.
    trace_ring_root: Option<(u32, f64)>,
    /// Executes draws (the Vulkan renderer); None counts and drops them
    pub renderer: Option<Box<dyn crate::renderer::Renderer>>,
    /// The front buffer the last swap presented (VdSwap's image address; debugging dumps)
    pub last_front_buffer: u32,
    pub ring: Option<Ring>,
    pub read_pointer: u32,
    /// Physical address the read pointer is written back to
    pub read_pointer_writeback: Option<u32>,
    /// Last loaded shader microcode
    pub vertex_shader: std::sync::Arc<Vec<u32>>,
    pub pixel_shader: std::sync::Arc<Vec<u32>>,
    /// Shaders loaded from memory before, by (type, address, words): the bytes memory held, the
    /// words and their hash. A title loads its shaders before each draw, mostly a different
    /// one than the last: while memory still holds those bytes the shader is the known one,
    /// with nothing to read, hash or allocate (5 % of the GPU thread in Forza Horizon 2)
    shaders_at:
        crate::fast_hash::FastMap<(u32, u32, u32), (Vec<u8>, std::sync::Arc<Vec<u32>>, u64)>,
    /// Hashes of the loaded shaders' words (as shader dump names), made once per load
    pub vertex_shader_hash: u64,
    pub pixel_shader_hash: u64,
    /// Every distinct shader loaded so far, for listings: (pixel, words) by hash
    pub loaded_shaders: crate::fast_hash::FastMap<u64, (bool, Vec<u32>)>,
    /// First loads traced by stage and hash. Allocated only when pipeline tracing is on.
    traced_shader_loads: crate::fast_hash::FastSet<(u32, u64)>,
    /// Shader words → their `shader_hash` name: titles switch shaders around almost every
    /// draw, and the name (SipHash over a copy of the words, kept for the names dumps and notes
    /// use) was computed each time
    shader_names: crate::fast_hash::FastMap<Vec<u32>, u64>,
    /// CP interrupts raised since the last `take_interrupts`
    pub interrupts: Vec<u32>,
    /// When fences, the processor's writes and its interrupts become visible
    completion: completion::Completion,
    pub statistics: Statistics,
    /// Each warning once (reason text)
    /// Missing features and dropped work, by reason, with how often each happened
    /// (`warning_list` adds the ignored packets and events)
    pub warnings: BTreeMap<std::borrow::Cow<'static, str>, u64>,
    /// Type-3 packets and EVENT_WRITE events without an effect, by number
    ignored_packets: Vec<u64>,
    ignored_events: Vec<u64>,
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
    /// The first frame whose draws are described (`FREY_LOG_DRAWS_FROM`)
    pub draw_log_from: u64,
    pub draw_log: Vec<String>,
    /// VdSwap markers seen: the frame number in draw logs
    pub frames: u64,
    /// Reports the one-based frame number at each PM4 swap marker, before renderer work.
    pub on_frame: Option<Box<dyn FnMut(u64) + Send>>,
    /// Debugging (env FREY_LOG_OBJECTS): this frame's and the last frame's draws by signature
    /// (shaders and the draw packet), with how often each ran and was skipped by its bin mask
    objects: ObjectLog,
    /// The WAIT_REG_MEM the processor is stopped on, for reports
    pub waiting_on: Option<WaitState>,
    /// Where that packet is: stream base, its size in dwords, packet index, ring (wraps)
    pub waiting_at: Option<(u32, u32, u32, bool)>,
    payload: Vec<u32>,
    /// Reusable buffer for SET_SHADER_CONSTANTS reads (avoids heap allocation per packet)
    constants_scratch: Vec<u32>,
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

    /// Borrow a contiguous payload. A wrapped ring read needs per-word addressing.
    fn payload_bytes<'a>(&self, bus: &'a impl GpuBus, start: u32, count: u32) -> Option<&'a [u8]> {
        if self.wrap && start + count > self.size {
            return None;
        }
        bus.physical_bytes(self.address(start), 4 * count as usize)
    }

    fn read_payload(&self, bus: &mut impl GpuBus, start: u32, words: &mut [u32]) {
        if let [word] = words {
            *word = bus.read_physical(self.address(start));
        } else if let Some(bytes) = self.payload_bytes(bus, start, words.len() as u32) {
            for (dst, word) in words.iter_mut().zip(bytes.chunks_exact(4)) {
                *dst = u32::from_be_bytes(word.try_into().expect("4 bytes"));
            }
        } else {
            for (offset, dst) in words.iter_mut().enumerate() {
                *dst = bus.read_physical(self.address(start + offset as u32));
            }
        }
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

/// The register index field of SET_CONSTANT2 and SET_SHADER_CONSTANTS_INLINE
const REGISTER_INDEX_MASK: u32 = 0xFFFF;

/// "type-3 opcode … not implemented", made once per opcode (NFS MW sends 0x5A ~10 000 times a
/// second)
fn unknown_opcode_warning(opcode: u8) -> &'static str {
    static TEXTS: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    TEXTS.get_or_init(|| {
        (0..=u8::MAX)
            .map(|opcode| {
                &*Box::leak(
                    format!("pm4: type-3 opcode {opcode:#04x} not implemented").into_boxed_str(),
                )
            })
            .collect()
    })[opcode as usize]
}

impl CommandProcessor {
    pub fn set_ring(&mut self, base: u32, size_dwords: u32) {
        self.ring = Some(Ring {
            base: base & PHYSICAL_MASK,
            size_dwords,
        });
        // A new ring starts clean: nothing from the old one may resume
        self.read_pointer = 0;
        self.trace_ring_root = None;
        self.indirect_stack.clear();
        self.blocked_frames.clear();
        self.waiting_on = None;
        self.statistics.retry_at = None;
    }

    /// Counts a gap or approximation; fixed reasons cost no allocation (some come thousands
    /// of times a second)
    /// Every warning with its count: `warnings` and the ignored packets and events
    pub fn warning_list(&self) -> Vec<(String, u64)> {
        let mut list: Vec<(String, u64)> = self
            .warnings
            .iter()
            .map(|(reason, &count)| (reason.to_string(), count))
            .collect();
        for (opcode, &count) in self
            .ignored_packets
            .iter()
            .enumerate()
            .filter(|(_, c)| **c > 0)
        {
            let name = if opcode as u8 == VIZ_QUERY {
                "pm4: VIZ_QUERY ignored (expected one word)".to_string()
            } else {
                format!("pm4: packet {opcode:#x} has no effect")
            };
            list.push((name, count));
        }
        for (event, &count) in self
            .ignored_events
            .iter()
            .enumerate()
            .filter(|(_, c)| **c > 0)
        {
            list.push((format!("pm4: event write {event:#x} has no effect"), count));
        }
        list
    }

    fn warn(&mut self, reason: impl Into<std::borrow::Cow<'static, str>>) {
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
            || bus.registers().ring_write_pointer() % ring.size_dwords.max(1) != self.read_pointer
    }

    /// The renderer still owes results the title may poll for (`Renderer::results_pending`)
    pub fn results_pending(&self) -> bool {
        self.effects_held()
            || self
                .renderer
                .as_ref()
                .is_some_and(|renderer| renderer.results_pending())
    }

    /// Materializes any GPU-resident resolve covering physical byte `physical` into guest RAM
    /// so a trapped guest CPU access can proceed with coherent bytes.
    pub fn materialize_gpu_read(&mut self, bus: &mut dyn GpuBus, physical: u32) {
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.materialize_gpu_read(bus, physical);
        }
    }

    /// Services any guest CPU threads blocked on `PAGE_GPU_READ` pages.
    #[inline]
    pub fn service_gpu_read_requests(&mut self, bus: &mut impl GpuBus) {
        if !bus.has_gpu_read_requests() {
            return;
        }
        self.service_gpu_read_requests_slow(bus);
    }

    #[cold]
    #[inline(never)]
    fn service_gpu_read_requests_slow(&mut self, bus: &mut dyn GpuBus) {
        let mut pending = Vec::new();
        bus.take_gpu_read_requests(&mut pending);
        for address in pending {
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.request_gpu_read(bus, address);
            }
        }
    }

    pub fn process(&mut self, bus: &mut impl GpuBus) -> Progress {
        self.statistics.process_calls += 1;
        self.service_gpu_read_requests(bus);
        self.deliver_held(bus);
        // Failure is terminal for this session. Do not retry a packet against stale RAM.
        if self.completion.failed() {
            self.statistics.no_packet_polls += 1;
            return Progress::Idle;
        }
        let packets = self.statistics.packets;
        let progress = self.process_ring(bus);
        self.statistics.no_packet_polls += u64::from(self.statistics.packets == packets);
        if self.completion.failed() {
            return progress;
        }
        self.service_gpu_read_requests(bus);
        // The ring is empty, or a wait packet blocks it: the renderer delivers results the
        // title may be polling for (sample counts, exported memory), which need its submitted
        // work done. A wait for such a value (ZPASS_DONE, then WAIT_REG_MEM on its address)
        // never ended when only an empty ring let the renderer finish
        if progress == Progress::Waiting
            || (progress == Progress::Idle && self.indirect_stack.is_empty())
        {
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.idle(bus);
            }
            self.submit_held(progress == Progress::Waiting);
            self.deliver_held(bus);
        }
        progress
    }

    fn process_ring(&mut self, bus: &mut impl GpuBus) -> Progress {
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
        let registers = bus.registers();
        let trace_ring = registers.traces_ring_publication();
        let write_pointer = registers.ring_write_pointer() % size;
        let advanced = (write_pointer + size - self.statistics.last_write_pointer % size) % size;
        self.statistics.ring_written += advanced as u64;
        self.statistics.last_write_pointer = write_pointer;
        loop {
            self.service_gpu_read_requests(bus);
            self.deliver_held(bus);
            if self.completion.failed() {
                return Progress::Idle;
            }
            let raw_tail = bus.registers().ring_write_pointer();
            let write_pointer = raw_tail % size;
            if self.read_pointer == write_pointer {
                self.publish_read_pointer(bus);
                return Progress::Idle;
            }
            // A packet runs only once all its words are written: the CPU may move the write
            // pointer past a header before its payload (Beyond Good & Evil HD), and running it
            // early read stale words and carried the read pointer past the write pointer, after
            // which the processor replayed the whole old ring over and over
            let header = bus.read_physical(stream.address(self.read_pointer));
            let packet = Packet::decode(header);
            let words = 1 + packet.payload_words();
            let available = (write_pointer + size - self.read_pointer) % size;
            if words > available {
                self.publish_read_pointer(bus);
                return Progress::Idle;
            }
            if trace_ring {
                self.trace_ring_root = bus
                    .registers()
                    .ring_packet_published_at(ring.size_dwords, self.read_pointer, words, raw_tail)
                    .map(|at_s| (stream.address(self.read_pointer), at_s));
            }
            match self.execute_packet(bus, stream, self.read_pointer, 0, packet) {
                Some(next) => {
                    self.statistics.ring_consumed += (next - self.read_pointer) as u64;
                    self.read_pointer = next % ring.size_dwords;
                    // The hardware writes the read pointer back as it reads, not once the ring
                    // is empty: titles that wait for ring space spin on it (NFS MW's render
                    // thread did while a busy GPU kept the old value)
                    self.publish_read_pointer(bus);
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
        if self.completion.failed() {
            return;
        }
        let pointer = self.read_pointer;
        bus.registers().set(CP_RB_RPTR, pointer);
        if let Some(address) = self.read_pointer_writeback {
            bus.write_ring_read_pointer(address, pointer);
        }
    }

    /// Runs the indirect buffer `[base, base + size)` from `index`; false if a wait stopped it
    /// (its frames are then in `blocked_frames`, innermost first).
    fn run_indirect(
        &mut self,
        bus: &mut impl GpuBus,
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
        if !self.prepare_memory(bus, stream.address(index), size.saturating_sub(index) * 4) {
            return false;
        }
        while index < size {
            self.service_gpu_read_requests(bus);
            let packet = Packet::decode(bus.read_physical(stream.address(index)));
            let pending = self.blocked_frames.len();
            match self.execute_packet(bus, stream, index, depth, packet) {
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
    fn resume_indirect(&mut self, bus: &mut impl GpuBus) -> bool {
        while let Some((base, size, index)) = self.indirect_stack.pop() {
            let depth = self.indirect_stack.len() as u32 + 1;
            if !self.run_indirect(bus, base, size, index, depth) {
                self.park_blocked_frames();
                return false;
            }
        }
        true
    }

    /// Executes an already-decoded packet at `index`; returns the index after it, or `None` if it must wait.
    #[inline]
    fn execute_packet(
        &mut self,
        bus: &mut impl GpuBus,
        stream: Stream,
        index: u32,
        depth: u32,
        packet: Packet,
    ) -> Option<u32> {
        self.statistics.packets += 1;
        if packet == Packet::Type2 {
            return Some(index + 1);
        }
        if self.write_registers_in_place(bus, stream, index, packet) {
            return Some(index + 1 + packet.payload_words());
        }
        self.execute_payload(bus, stream, index, depth, packet)
    }

    /// Decode the payload for commands and register writes that cannot run in place.
    fn execute_payload(
        &mut self,
        bus: &mut impl GpuBus,
        stream: Stream,
        index: u32,
        depth: u32,
        packet: Packet,
    ) -> Option<u32> {
        let words = packet.payload_words();
        if let Packet::Type3 {
            opcode,
            predicated: true,
            ..
        } = packet
        {
            if self.bin_mask.0 & self.bin_select.0 == 0 && !self.skipped_payload_wanted(opcode) {
                self.statistics.type3[opcode as usize] += 1;
                self.count_predicated(opcode, true);
                return Some(index + 1 + words);
            }
        }
        const INLINE_PAYLOAD_WORDS: usize = 8;
        let words_len = words as usize;
        let mut inline = [0u32; INLINE_PAYLOAD_WORDS];
        let mut scratch = if words_len > INLINE_PAYLOAD_WORDS {
            let mut buf = std::mem::take(&mut self.payload);
            buf.clear();
            buf.resize(words_len, 0);
            Some(buf)
        } else {
            None
        };
        let payload_out = match &mut scratch {
            Some(buf) => &mut buf[..],
            None => &mut inline[..words_len],
        };
        stream.read_payload(bus, index + 1, payload_out);
        let payload: &[u32] = payload_out;
        let result = match packet {
            Packet::Type0 {
                base, one_register, ..
            } => {
                if let Some(register) = trace_register() {
                    if !one_register && register >= base && register < base + payload.len() as u32 {
                        eprintln!(
                            "trace register {register:04X} type-0 word at {:08X}",
                            stream.address(index + 1 + register - base)
                        );
                    }
                }
                self.write_registers(bus, base, payload, one_register);
                Some(index + 1 + words)
            }
            Packet::Type1 { first, second } => {
                let (a, b) = (payload[0], payload[1]);
                self.write_register(bus, first, a);
                if !self.completion.failed() {
                    self.write_register(bus, second, b);
                }
                Some(index + 1 + words)
            }
            Packet::Type2 => unreachable!("type-2 packets have no payload"),
            Packet::Type3 {
                opcode, predicated, ..
            } => {
                self.statistics.type3[opcode as usize] += 1;
                // Debugging (env FREY_TRACE_ADDRESS=<hex physical>): packets naming that 256-byte area
                if let Some(watched) = trace_address() {
                    if payload
                        .iter()
                        .any(|&w| (w & 0x1FFF_FF00) == watched & 0x1FFF_FF00)
                    {
                        eprintln!(
                            "trace address: type-3 {opcode:#04x} payload {:08X?}",
                            &payload[..payload.len().min(8)]
                        );
                    }
                }
                // Predicated packets run only in the bin passes the bin mask selects (D3D's
                // predicated tiling replays a frame once per screen band)
                let skipped = predicated && self.bin_mask.0 & self.bin_select.0 == 0;
                if predicated {
                    self.count_predicated(opcode, skipped);
                }
                if matches!(opcode, DRAW_INDX | DRAW_INDX_2) && self.objects.enabled() {
                    let key = ObjectKey {
                        vertex: self.vertex_shader_hash,
                        pixel: self.pixel_shader_hash,
                        packet: payload
                            .get(1..)
                            .unwrap_or(&[])
                            .iter()
                            .take(3)
                            .copied()
                            .collect(),
                    };
                    let entry = self.objects.now.entry(key).or_default();
                    if skipped {
                        entry.skipped += 1;
                    } else {
                        entry.ran += 1;
                    }
                    entry.bin_mask = self.bin_mask.0;
                }
                if skipped {
                    // Debugging (env FREY_LOG_SKIPPED): the first skipped packets
                    const LOGGED_SKIPPED: u64 = 40;
                    if log_skipped() && self.statistics.predicated_skipped <= LOGGED_SKIPPED {
                        eprintln!(
                            "skipped type-3 {opcode:#04x} bin mask {:016X} select {:016X} payload {:08X?}",
                            self.bin_mask.0,
                            self.bin_select.0,
                            &payload[..payload.len().min(6)]
                        );
                    }
                    Some(index + 1 + words)
                } else {
                    // A draw followed by EVENT_WRITE_EXT before the next draw: its extents will be
                    // asked for (`extents_follow`)
                    let dump = crate::renderer::extents_dump(self.frames);
                    if matches!(
                        opcode,
                        DRAW_INDX | DRAW_INDX_2 | DRAW_INDX_BIN | DRAW_INDX_2_BIN
                    ) {
                        let capturing =
                            self.renderer.as_ref().is_some_and(|r| r.captures_extents());
                        let captured = if capturing || dump {
                            extents_follow(
                                bus,
                                &stream,
                                index + 1 + words,
                                self.bin_mask.0,
                                self.bin_select.0,
                            )
                        } else {
                            false
                        };
                        if captured && capturing {
                            if let Some(renderer) = self.renderer.as_mut() {
                                renderer.capture_extents_of_next_draw();
                            }
                        }
                        if dump {
                            eprintln!(
                                "extents dump {} draw {:08X} initiator {:08X} mask {:016X} select {:016X} captured {captured}",
                                self.frames,
                                stream.address(index),
                                payload.get(1).copied().unwrap_or(0),
                                self.bin_mask.0,
                                self.bin_select.0
                            );
                        }
                    } else if dump
                        && matches!(
                            opcode,
                            SET_BIN_MASK
                                | SET_BIN_SELECT
                                | SET_BIN_MASK_LO
                                | SET_BIN_MASK_HI
                                | SET_BIN_SELECT_LO
                                | SET_BIN_SELECT_HI
                                | EVENT_WRITE_EXT
                                | XE_INTERRUPT
                        )
                    {
                        eprintln!(
                            "extents dump {} op {opcode:#04x} at {:08X} payload {:08X?}",
                            self.frames,
                            stream.address(index),
                            &payload[..payload.len().min(3)]
                        );
                    }
                    self.trace_packet = stream.address(index);
                    if self.execute_type3(bus, opcode, depth, payload) {
                        Some(index + 1 + words)
                    } else {
                        self.waiting_at = Some((stream.base, stream.size, index, stream.wrap));
                        None
                    }
                }
            }
        };
        if let Some(buf) = scratch {
            self.payload = buf;
        }
        // A packet can fail indirectly, e.g. via a scratch mirror or nested buffer.
        // Do not advance either stream past it.
        result.filter(|_| !self.completion.failed())
    }

    /// Counts a predicated packet: draws by bin select and whether they ran, packets the bin
    /// mask left out by opcode. One place for the packets skipped with and without their
    /// payload read (`execute_packet`).
    fn count_predicated(&mut self, opcode: u8, skipped: bool) {
        if matches!(opcode, DRAW_INDX | DRAW_INDX_2) {
            *self
                .statistics
                .predicated_draws
                .entry((self.bin_select.0, !skipped))
                .or_default() += 1;
        }
        if skipped {
            self.statistics.predicated_skipped += 1;
            self.statistics.predicated_skipped_by_opcode[opcode as usize & 0x7F] += 1;
        }
    }

    /// Whether a skipped predicated packet's payload is still read: something looks at it
    /// (the address trace, the skipped-packet log, the per-object draw counts)
    fn skipped_payload_wanted(&mut self, opcode: u8) -> bool {
        trace_address().is_some()
            || log_skipped()
            || (matches!(opcode, DRAW_INDX | DRAW_INDX_2) && self.objects.enabled())
    }

    /// Writes a register run straight from the packet's bytes in guest memory, without
    /// copying the payload: Type-0 runs and the packets that set constants (not left
    /// out by the bin mask), when the bus lends memory and registers at once
    /// (`GpuBus::shared_registers`) and no register of the run needs more than the store.
    /// The caller already counted the packet. Count its register writes and type-3
    /// opcode here only on success. Traces that inspect payloads use the copying path.
    fn write_registers_in_place(
        &mut self,
        bus: &mut impl GpuBus,
        stream: Stream,
        index: u32,
        packet: Packet,
    ) -> bool {
        let words = packet.payload_words();
        let opcode = match packet {
            Packet::Type0 { .. } => None,
            Packet::Type3 {
                opcode, predicated, ..
            } if ((matches!(
                opcode,
                SET_CONSTANT | SET_CONSTANT2 | SET_SHADER_CONSTANTS_INLINE
            ) && words > 1)
                || (opcode == SET_SHADER_CONSTANTS && words == 3))
                && !(predicated && self.bin_mask.0 & self.bin_select.0 == 0) =>
            {
                Some(opcode)
            }
            _ => return false,
        };
        if trace_register().is_some() || trace_address().is_some() {
            return false;
        }
        let (Some(registers), Some(bytes)) = (
            bus.shared_registers(),
            stream.payload_bytes(bus, index + 1, words),
        ) else {
            return false;
        };
        let (first, one_register, values) = match packet {
            Packet::Type0 {
                base, one_register, ..
            } => (base, one_register, bytes),
            _ if opcode == Some(SET_SHADER_CONSTANTS) => {
                let address =
                    u32::from_be_bytes(bytes[0..4].try_into().expect("4 bytes")) & ADDRESS_MASK;
                let target = u32::from_be_bytes(bytes[4..8].try_into().expect("4 bytes"));
                let count = u32::from_be_bytes(bytes[8..12].try_into().expect("4 bytes"));
                let Some(base) = CONSTANT_BASES.get((target >> CONSTANT_TYPE_SHIFT) as usize)
                else {
                    return false;
                };
                // Readback and publishing GPU writes need a mutable bus.
                let bytes = count.saturating_mul(4);
                if bus.has_gpu_read(address, bytes) || self.needs_settle(address, bytes) {
                    return false;
                }
                let Some(values) = bus.physical_bytes(address, 4 * count as usize) else {
                    return false;
                };
                (base + (target & CONSTANT_OFFSET_MASK), false, values)
            }
            _ => {
                // The first word names the first register, the values follow
                let target = u32::from_be_bytes(bytes[..4].try_into().expect("4 bytes"));
                let first = if opcode == Some(SET_CONSTANT) {
                    // An unknown constant type goes the copying path, which warns about it
                    match CONSTANT_BASES.get((target >> CONSTANT_TYPE_SHIFT) as usize) {
                        Some(base) => base + (target & CONSTANT_OFFSET_MASK),
                        None => return false,
                    }
                } else {
                    target & REGISTER_INDEX_MASK
                };
                (first, false, &bytes[4..])
            }
        };
        let count = (values.len() / 4) as u32;
        if !plain_register_run(first, if one_register { 1 } else { count }) {
            return false;
        }
        registers.set_run_be_bytes(first, values, one_register);
        self.statistics.register_writes += u64::from(count);
        if let Some(opcode) = opcode {
            self.statistics.type3[opcode as usize] += 1;
            self.trace_packet = stream.address(index);
        }
        true
    }

    /// `values` into the registers from `first` on (`one_register`: all into `first`): one
    /// store run when none of them needs more than the store, else register by register.
    fn write_registers(
        &mut self,
        bus: &mut dyn GpuBus,
        first: u32,
        values: &[u32],
        one_register: bool,
    ) {
        let count = if one_register { 1 } else { values.len() as u32 };
        let end = first.saturating_add(count);
        if let Some(register) = trace_register() {
            if register >= first && register < end {
                eprintln!(
                    "trace register {register:04X} = {:08X} (write {first:04X} x{count}) draws {}",
                    values[if one_register {
                        values.len() - 1
                    } else {
                        (register - first) as usize
                    }],
                    self.statistics.draws
                );
            }
        }
        if !plain_register_run(first, count) {
            let mut words = values.iter().copied().enumerate();
            while let Some((offset, value)) = words.next() {
                let register = if one_register {
                    first
                } else {
                    first + offset as u32
                };
                // Use both words of a COHER pair from this packet. Reporting
                // the new size with the old base would authorize an unrelated
                // texture, and an MMIO writer can change either register.
                if register == COHER_SIZE_HOST && !one_register {
                    if let Some((_, base)) = words.next() {
                        let registers = bus.registers();
                        registers.write_pm4(COHER_SIZE_HOST, value);
                        registers.write_pm4(COHER_BASE_HOST, base);
                        self.statistics.register_writes += 2;
                        self.invalidate_range(base, value);
                        continue;
                    }
                }
                self.write_register(bus, register, value);
                if self.completion.failed() {
                    break;
                }
            }
            return;
        }
        self.statistics.register_writes += values.len() as u64;
        bus.registers().set_run(first, values, one_register);
    }

    fn write_register(&mut self, bus: &mut dyn GpuBus, register: u32, value: u32) {
        self.statistics.register_writes += 1;
        bus.registers().write_pm4(register, value);
        if let Some(address) = bus.registers().scratch_mirror(register) {
            self.write_words(bus, address, &[value]);
        }
        match register {
            completion::WAIT_UNTIL => self.wait_until(value),
            // Only write_registers sees both words in a single packet.
            // The other register here could be left over from a previous flush.
            COHER_SIZE_HOST | COHER_BASE_HOST => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.forget_texture_flushes();
                }
            }
            TC_CNTL_STATUS if value & TC_L2_INVALIDATE != 0 => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.texture_cache_invalidated();
                }
            }
            _ => {}
        }
    }

    /// COHER names bytes. Rounding the base down to a word would drop
    /// the last bytes of an unaligned range.
    fn invalidate_range(&mut self, base: u32, bytes: u32) {
        if bytes != 0 {
            if let Some(renderer) = &mut self.renderer {
                renderer.caches_invalidated(physical_address(base), bytes);
            }
        }
    }

    /// Before the processor reads or writes RAM: its own held writes there are made, and
    /// resolves there are read back.
    fn prepare_memory(&mut self, bus: &mut dyn GpuBus, address: u32, bytes: u32) -> bool {
        self.settle_words(bus, address, bytes);
        self.read_back(bus, address, bytes)
    }

    /// PM4 accesses RAM directly, bypassing guest CPU page traps. Read back only
    /// overlapping resolves, including before partial writes that must survive a
    /// later readback. A range can straddle two pages even when shorter than one.
    fn read_back(&mut self, bus: &mut dyn GpuBus, address: u32, bytes: u32) -> bool {
        // Settling an earlier write can itself have failed.
        if self.completion.failed() {
            return false;
        }
        let bytes = bytes.min(PHYSICAL_MASK + 1);
        let contiguous = bytes.min(PHYSICAL_MASK + 1 - address);
        if contiguous < bytes && !self.prepare_contiguous(bus, 0, bytes - contiguous) {
            return false;
        }
        self.prepare_contiguous(bus, address, contiguous)
    }

    fn prepare_contiguous(&mut self, bus: &mut dyn GpuBus, address: u32, bytes: u32) -> bool {
        const PAGE: u32 = 4096;
        if bytes == 0 || !bus.has_gpu_read(address, bytes) {
            return true;
        }
        let first = address & !(PAGE - 1);
        let last = (address + bytes - 1) & !(PAGE - 1);
        for page in (first..=last).step_by(PAGE as usize) {
            if first == last || bus.has_gpu_read(page, PAGE) {
                self.materialize_gpu_read(bus, page);
                // A synchronous readback must release the page. On failure the
                // renderer keeps the old bytes protected while the session stops.
                if bus.has_gpu_read(page, PAGE) {
                    self.completion.fail();
                    return false;
                }
            }
        }
        true
    }

    /// Reads a register or memory word for COND_WRITE.
    fn poll(&mut self, bus: &mut dyn GpuBus, info: u32, address: u32) -> Option<u32> {
        if info & WAIT_MEMORY_SPACE != 0 {
            let address = address & ADDRESS_MASK;
            self.prepare_memory(bus, address, 4)
                .then(|| bus.read_physical(address))
        } else {
            Some(bus.registers().get(address))
        }
    }

    /// Returns false when the packet must wait.
    fn execute_type3(
        &mut self,
        bus: &mut impl GpuBus,
        opcode: u8,
        depth: u32,
        payload: &[u32],
    ) -> bool {
        let p = |index: usize, payload: &[u32]| payload.get(index).copied().unwrap_or(0);
        let mut proceed = true;
        match opcode {
            NOP if payload.starts_with(&crate::pm4::SWAP_MARKER) => {
                self.objects.frame_end(self.frames);
                self.frames += 1;
                if let Some(on_frame) = &mut self.on_frame {
                    on_frame(self.frames);
                }
                crate::shader_early::frame(bus, self.frames as u64);
                self.last_front_buffer = p(2, payload);
                if let Some(renderer) = self.renderer.as_mut() {
                    // VdSwap's payload: marker (2 words), the front buffer image, more arguments
                    renderer.frame_end(bus, p(2, payload));
                }
            }
            // Nothing to do here: initialisation, state the registers already hold, a wait the
            // processor satisfies by running in order
            ME_INIT | NOP | WAIT_UNTIL_READ => {}
            WAIT_FOR_IDLE => self.wait_for_pipeline(),
            VIZ_QUERY if payload.len() == 1 => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.viz_query(payload[0]);
                }
            }
            // No instruction address/size shortcut to invalidate. IM_LOAD checks
            // the actual bytes after readback and IM_LOAD_IMMEDIATE replaces them.
            // Neither invalidates the program already bound for a draw.
            INVALIDATE_STATE
                if payload.len() == 1
                    && payload[0] & !(INVALIDATE_VERTEX_SHADER | INVALIDATE_PIXEL_SHADER) == 0 => {}
            // Not emulated: named in the report (once a kind) so a missing effect shows up
            // (counted by number: a string per packet cost a format and a map search on every
            // one of millions of packets; `warning_list` names them)
            VIZ_QUERY | INVALIDATE_STATE | SET_SHADER_BASES | CONTEXT_UPDATE | SET_STATE => {
                count_at(&mut self.ignored_packets, opcode as usize & 0x7F);
            }
            INDIRECT_BUFFER | INDIRECT_BUFFER_PFD => {
                let (base, size) = (p(0, payload) & ADDRESS_MASK, p(1, payload) & 0xF_FFFF);
                *self.statistics.indirect_runs.entry(base).or_default() += 1;
                if !self.run_indirect(bus, base, size, 0, depth + 1) {
                    // The ring advances past this packet; the buffer resumes from its stack
                    return true;
                }
            }
            WAIT_REG_MEM => {
                let info = p(0, payload);
                let (function, mask, reference) =
                    (info & WAIT_FUNCTION_MASK, p(3, payload), p(2, payload));
                // The wake-up must watch exactly the word tested here. Passing the raw
                // packet address to the bus can select the CPU's offset 4K window.
                let memory = info & WAIT_MEMORY_SPACE != 0;
                let mut address = p(1, payload);
                let value;
                (proceed, value) = if memory {
                    address &= ADDRESS_MASK;
                    self.wait_for_word(bus, address, (mask, function, reference))
                } else {
                    let value = bus.registers().get(address) & mask;
                    (compare(function, value, reference), value)
                };
                // A plain value (no text built on every poll: the processor polls each turn)
                let blocked = (!proceed).then_some(WaitState {
                    memory,
                    address,
                    mask,
                    value,
                    function,
                    reference,
                });
                if !self.completion.failed() {
                    self.statistics
                        .checked_wait(self.trace_packet, self.waiting_on, blocked);
                }
                self.waiting_on = blocked;
            }
            REG_RMW => {
                let register = p(0, payload);
                let value = (bus.registers().get(register) & p(1, payload)) | p(2, payload);
                self.write_register(bus, register, value);
            }
            COND_WRITE => {
                let info = p(0, payload);
                let Some(value) = self.poll(bus, info, p(1, payload)) else {
                    return false;
                };
                let masked = value & p(3, payload);
                if compare(info & WAIT_FUNCTION_MASK, masked, p(2, payload)) {
                    let (target, data) = (p(4, payload), p(5, payload));
                    if info & COND_WRITE_MEMORY != 0 {
                        let address = target & ADDRESS_MASK;
                        self.write_words(bus, address, &[data]);
                    } else {
                        self.write_register(bus, target, data);
                    }
                }
            }
            MEM_WRITE => {
                let address = p(0, payload) & ADDRESS_MASK;
                self.write_words(bus, address, payload.get(1..).unwrap_or(&[]));
            }
            REG_TO_MEM => {
                let value = bus.registers().get(p(0, payload));
                let address = p(1, payload) & ADDRESS_MASK;
                self.write_words(bus, address, &[value]);
            }
            // These addressless flushes publish prior writes, without a fence.
            // Render targets stay resident. Resolve barriers order GPU consumers,
            // and page ownership forces readback at the first RAM consumer.
            EVENT_WRITE if matches!(payload, [CACHE_FLUSH | TILE_FLUSH]) => {}
            EVENT_WRITE => count_at(&mut self.ignored_events, p(0, payload) as usize & 0x3F),
            EVENT_WRITE_SHD => {
                let address = p(1, payload) & ADDRESS_MASK;
                self.write_end_of_pipe(bus, address, p(2, payload));
            }
            EVENT_WRITE_EXT => {
                // Screen extents of the draws before (D3D's predicated tiling turns them into
                // the bin masks of later bands): six 16-bit values, min x, max x, min y, max y,
                // min z, max z (the order Beyond Good & Evil HD's masks come out right with).
                // Approximation: the whole surface, so a draw runs in every band and the
                // band's scissor keeps it there; exact extents would only skip work.
                if !self.renderer.as_ref().is_some_and(|r| r.captures_extents()) {
                    self.warn("pm4: EVENT_WRITE_EXT reports whole-surface extents (approximation)");
                }
                let address = p(1, payload) & ADDRESS_MASK;
                if !self.prepare_memory(bus, address, WHOLE_SURFACE_EXTENTS.len() as u32 * 2) {
                    return false;
                }
                for (index, pair) in WHOLE_SURFACE_EXTENTS.chunks(2).enumerate() {
                    let word = (pair[0] as u32) << 16 | pair[1] as u32;
                    bus.write_physical(address + 4 * index as u32, word);
                }
                // The renderer replaces them with the captured draws' extents before the title
                // reads them (`write_extents` at the interrupt)
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.extents_event(bus, address);
                }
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
                // The renderer counts samples (`Renderer::sample_count`); without one the
                // counter grows by SAMPLES_PER_DRAW a draw (an approximation), so a query is
                // visible when anything was drawn between its begin and end.
                let address = bus.registers().get(RB_SAMPLE_COUNT_ADDR) & ADDRESS_MASK;
                if !self.prepare_memory(bus, address, SAMPLE_COUNT_ENTRIES * 8) {
                    return false;
                }
                // Debugging (env FREY_SAMPLES_BY_DRAWS): the draw-count approximation even with a
                // renderer, so every query that drew something reads as visible
                static BY_DRAWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let by_draws =
                    *BY_DRAWS.get_or_init(|| std::env::var("FREY_SAMPLES_BY_DRAWS").is_ok());
                if let Some(renderer) = self.renderer.as_mut().filter(|_| !by_draws) {
                    if renderer.sample_count(bus, address) {
                        self.completion
                            .note_samples(address, renderer.sample_ticket());
                        return proceed;
                    }
                }
                self.warn("pm4: occlusion query counts draws, not samples (approximation)");
                let counter = (self.statistics.draws as u32).wrapping_mul(SAMPLES_PER_DRAW);
                for entry in 0..SAMPLE_COUNT_ENTRIES {
                    let low = address + 8 * entry;
                    bus.write_physical(low & PHYSICAL_MASK, counter.swap_bytes());
                    bus.write_physical((low + 4) & PHYSICAL_MASK, 0);
                }
            }
            SET_CONSTANT => {
                let target = p(0, payload);
                let kind = (target >> CONSTANT_TYPE_SHIFT) as usize;
                match CONSTANT_BASES.get(kind) {
                    Some(base) => {
                        let first = base + (target & CONSTANT_OFFSET_MASK);
                        // Debugging (env FREY_TRACE_REGISTER=<hex register>): writes covering it
                        if let Some(register) = trace_register() {
                            let count = payload.len().saturating_sub(1) as u32;
                            if register >= first && register < first + count {
                                eprintln!(
                                    "trace register {register:04X} = {:08X} (SET_CONSTANT {target:08X} x{count} at {:08X}) draws {}",
                                    payload[1 + (register - first) as usize],
                                    self.trace_packet,
                                    self.statistics.draws
                                );
                            }
                        }
                        self.write_registers(bus, first, payload.get(1..).unwrap_or(&[]), false);
                    }
                    None => self.warn(format!("pm4: SET_CONSTANT type {kind}")),
                }
            }
            SET_CONSTANT2 | SET_SHADER_CONSTANTS_INLINE => {
                let first = p(0, payload) & REGISTER_INDEX_MASK;
                if let Some(register) = trace_register() {
                    let count = payload.len().saturating_sub(1) as u32;
                    if register >= first && register < first + count {
                        eprintln!(
                            "trace register {register:04X} = {:08X} (packet {opcode:#x} x{count}) draws {}",
                            payload[1 + (register - first) as usize],
                            self.statistics.draws
                        );
                    }
                }
                self.write_registers(bus, first, payload.get(1..).unwrap_or(&[]), false);
            }
            LOAD_CONSTANT_CONTEXT => self.warn("pm4: LOAD_CONSTANT_CONTEXT not implemented"),
            SET_SHADER_CONSTANTS => {
                let (address, target, count) =
                    (p(0, payload) & ADDRESS_MASK, p(1, payload), p(2, payload));
                let kind = (target >> CONSTANT_TYPE_SHIFT) as usize;
                match CONSTANT_BASES.get(kind) {
                    Some(base) => {
                        let first = base + (target & CONSTANT_OFFSET_MASK);
                        if !self.prepare_memory(bus, address, count.saturating_mul(4)) {
                            return false;
                        }
                        // In place from memory when the bus lends it with the registers
                        // (`write_registers_in_place`); the trace prints words, so it copies
                        let in_place = trace_register().is_none()
                            && plain_register_run(first, count)
                            && match (
                                bus.physical_bytes(address, 4 * count as usize),
                                bus.shared_registers(),
                            ) {
                                (Some(bytes), Some(registers)) => {
                                    registers.set_run_be_bytes(first, bytes, false);
                                    true
                                }
                                _ => false,
                            };
                        if in_place {
                            self.statistics.register_writes += u64::from(count);
                        } else {
                            let mut values = std::mem::take(&mut self.constants_scratch);
                            values.clear();
                            values.extend(
                                (0..count).map(|word| bus.read_physical(address + 4 * word)),
                            );
                            // Debugging (env FREY_TRACE_REGISTER): where in memory that register came from
                            if let Some(register) =
                                trace_register().filter(|&r| r >= first && r < first + count)
                            {
                                eprintln!(
                                    "trace register {register:04X} = {:08X} (SET_SHADER_CONSTANTS from {:08X} x{count}) draws {}",
                                    values[(register - first) as usize],
                                    address + 4 * (register - first),
                                    self.statistics.draws
                                );
                            }
                            self.write_registers(bus, first, &values, false);
                            self.constants_scratch = values;
                        }
                    }
                    None => self.warn(format!("pm4: SET_SHADER_CONSTANTS type {kind}")),
                }
            }
            SET_BIN_MASK | SET_BIN_SELECT | SET_BIN_MASK_LO | SET_BIN_MASK_HI
            | SET_BIN_SELECT_LO | SET_BIN_SELECT_HI => {
                write_bin_register(
                    opcode,
                    payload,
                    &mut self.bin_mask.0,
                    &mut self.bin_select.0,
                );
            }
            IM_LOAD => {
                // Xenos: two words, address | type and start << 16 | size (NFS: 1837C001
                // 000000A8, a pixel shader of 0xA8 words)
                let kind = p(0, payload) & SHADER_TYPE_MASK;
                let address = p(0, payload) & ADDRESS_MASK;
                let size = p(1, payload) & IMMEDIATE_SIZE_MASK;
                if !self.prepare_memory(bus, address, size * 4) {
                    return false;
                }
                self.load_shader_from_memory(bus, kind, address, size);
            }
            IM_LOAD_IMMEDIATE => {
                let kind = p(0, payload) & SHADER_TYPE_MASK;
                let size = (p(1, payload) & IMMEDIATE_SIZE_MASK) as usize;
                let words: Vec<u32> = payload.iter().skip(2).take(size).copied().collect();
                self.store_shader(kind, words, "IM_LOAD_IMMEDIATE");
            }
            DRAW_INDX | DRAW_INDX_2 | DRAW_INDX_BIN | DRAW_INDX_2_BIN => {
                self.settle_for_draw(bus, opcode, payload);
                if self.completion.failed() {
                    return false;
                }
                self.statistics.draws += 1;
                if self.draw_log_remaining > 0 && self.frames >= self.draw_log_from {
                    self.draw_log_remaining -= 1;
                    let line = self.describe_draw(bus, opcode, payload);
                    self.draw_log.push(line);
                }
                self.render(bus, opcode, payload);
            }
            INTERRUPT | XE_INTERRUPT => {
                // The title's interrupt handler reads the extents EVENT_WRITE_EXT reported
                // (predicated tiling: its bin masks): they are written first
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.write_extents(bus);
                }
                self.raise_interrupt(bus, p(0, payload));
            }
            COND_EXEC => self.warn("pm4: COND_EXEC not implemented"),
            other => {
                // Debugging (env FREY_LOG_UNKNOWN_PM4): the first packets' payloads
                const LOGGED_UNKNOWN: u32 = 40;
                static LOG_UNKNOWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let log =
                    *LOG_UNKNOWN.get_or_init(|| std::env::var("FREY_LOG_UNKNOWN_PM4").is_ok());
                if log && LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < LOGGED_UNKNOWN
                {
                    eprintln!("pm4 {other:#04x} payload {:08X?}", payload);
                }
                self.warn(unknown_opcode_warning(other))
            }
        }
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
        let result = match (opcode, payload) {
            (DRAW_INDX, &[word, ..]) if word != 0 => renderer.draw_viz(bus, &draw, word),
            _ => renderer.draw(bus, &draw),
        };
        if let Err(reason) = result {
            let warning = format!("draw dropped: {reason}");
            if !self.warnings.contains_key(warning.as_str()) {
                eprintln!(
                    "{warning}; the first: vs {:016x} ps {:016x} initiator {initiator:08X}",
                    self.vertex_shader_hash, self.pixel_shader_hash
                );
            }
            self.warn(warning);
        }
        self.renderer = Some(renderer);
    }

    /// One line about a draw for `FREY_LOG_DRAWS`: initiator, render target, copy (resolve)
    /// state, viewport, shaders, the first vertex fetch constants.
    fn describe_draw(&self, bus: &mut dyn GpuBus, opcode: u8, payload: &[u32]) -> String {
        // PA_SC_WINDOW_OFFSET, then PA_SC_WINDOW_SCISSOR_TL and _BR; PA_CL_VTE_CNTL (rnndb)
        const PA_SC_WINDOW_OFFSET_REGISTER: u32 = 0x2080;
        const PA_CL_VTE_CNTL_REGISTER: u32 = 0x2206;
        // The renderer's shader hashes, their first 8 hex digits: what FREY_SKIP_SHADER and
        // shader dumps take as prefixes
        let hash = |full: u64| full >> 32;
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
        // Texture fetch constants 0-15 (6 words from VERTEX_FETCH_CONSTANTS each; type 2 in
        // word 0's low bits): slot, base address, packed size word
        let textures: Vec<String> = (0..16u32)
            .filter_map(|slot| {
                let base = VERTEX_FETCH_CONSTANTS + 6 * slot;
                (r.get(base) & 3 == 2).then(|| {
                    format!(
                        "t{slot} {:08X} {:08X}",
                        r.get(base + 1) & !0xFFF,
                        r.get(base + 2)
                    )
                })
            })
            .collect();
        format!(
            "frame {} op {opcode:#x} prim {} src {} count {} | surface {:08X} color {:08X} depth {:08X} mode {} mask {:08X} blend {:08X} colorcontrol {:08X} depthcontrol {:08X} | window offset {:08X} scissor {:08X}-{:08X} vte {:08X} | copy {:08X} dest {:08X} pitch {:08X} info {:08X} | vport x {}*{} y {}*{} | vs {:08x} ps {:08x} | {} | {} | payload {:08X?}",
            self.frames,
            initiator & 0x3F,
            (initiator >> 6) & 0x3,
            initiator >> 16,
            r.get(RB_SURFACE_INFO),
            r.get(RB_COLOR_INFO),
            r.get(RB_DEPTH_INFO),
            r.get(RB_MODECONTROL) & 0x7,
            r.get(0x2104),
            r.get(0x2201),
            r.get(0x2202),
            r.get(0x2200),
            r.get(PA_SC_WINDOW_OFFSET_REGISTER),
            r.get(PA_SC_WINDOW_OFFSET_REGISTER + 1),
            r.get(PA_SC_WINDOW_OFFSET_REGISTER + 2),
            r.get(PA_CL_VTE_CNTL_REGISTER),
            r.get(RB_COPY_CONTROL),
            r.get(RB_COPY_DEST_BASE),
            r.get(RB_COPY_DEST_PITCH),
            r.get(RB_COPY_DEST_INFO),
            float(PA_CL_VPORT_XSCALE),
            float(PA_CL_VPORT_XSCALE + 1),
            float(PA_CL_VPORT_XSCALE + 2),
            float(PA_CL_VPORT_XSCALE + 3),
            hash(self.vertex_shader_hash),
            hash(self.pixel_shader_hash),
            fetch.join(", "),
            textures.join(", "),
            &payload[..payload.len().min(4)]
        )
    }

    fn store_shader(&mut self, kind: u32, words: Vec<u32>, load: &str) {
        // The same shader again (titles load it before each draw that uses it): nothing to hash
        let current = match kind {
            SHADER_VERTEX => self.vertex_shader.as_slice(),
            SHADER_PIXEL => self.pixel_shader.as_slice(),
            _ => &[],
        };
        if !words.is_empty() && current == words.as_slice() {
            return;
        }
        let hash = match self.shader_names.get(words.as_slice()) {
            Some(&hash) => hash,
            None => {
                let hash = crate::renderer::shader_hash(&words);
                self.shader_names.insert(words.clone(), hash);
                hash
            }
        };
        if kind == SHADER_VERTEX || kind == SHADER_PIXEL {
            let pixel = kind == SHADER_PIXEL;
            self.loaded_shaders
                .entry(hash)
                .or_insert_with(|| (pixel, words.clone()));
            if crate::renderer::pipeline_trace_enabled()
                && self.traced_shader_loads.insert((kind, hash))
            {
                let at_s = crate::freeze_journal::seconds();
                let stage = if pixel { "ps" } else { "vs" };
                let root = self
                    .trace_ring_root
                    .map_or_else(String::new, |(root, published)| {
                        format!(" ring_root={root:08x} ring_published_s={published:.6}")
                    });
                eprintln!(
                    "pipeline trace shader load at_s={at_s:.6} cp_frame={} stage={stage} raw={hash:016x} op={load} packet={:08x} words={}{root}",
                    self.frames,
                    self.trace_packet,
                    words.len(),
                );
            }
        }
        match kind {
            SHADER_VERTEX => (self.vertex_shader, self.vertex_shader_hash) = (words.into(), hash),
            SHADER_PIXEL => (self.pixel_shader, self.pixel_shader_hash) = (words.into(), hash),
            other => self.warn(format!("pm4: IM_LOAD shader type {other}")),
        }
    }

    /// Loads a guest shader, checking cached bytecode before decoding it.
    fn load_shader_from_memory(
        &mut self,
        bus: &mut dyn GpuBus,
        kind: u32,
        address: u32,
        size: u32,
    ) {
        let key = (kind, address, size);
        let stage = match kind {
            SHADER_VERTEX => Some((&mut self.vertex_shader, &mut self.vertex_shader_hash)),
            SHADER_PIXEL => Some((&mut self.pixel_shader, &mut self.pixel_shader_hash)),
            _ => None,
        };
        let Some((current, current_hash)) = stage else {
            self.warn(format!("pm4: IM_LOAD shader type {kind}"));
            return;
        };
        let bytes = bus.physical_bytes(address, size as usize * 4);
        if let Some((known_bytes, words, hash)) = self.shaders_at.get(&key) {
            if bytes == Some(known_bytes.as_slice()) {
                // Consecutive draws commonly reuse the same shader. Avoid changing the
                // reference count when this is already the bound allocation.
                if !std::sync::Arc::ptr_eq(current, words) {
                    *current = words.clone();
                    *current_hash = *hash;
                }
                return;
            }
        }
        let unpack = |word: &[u8]| u32::from_be_bytes(word.try_into().expect("4 bytes"));
        let same_size = current.len() == size as usize && size > 0;
        let cacheable = bytes.is_some();
        let decoded = match bytes {
            Some(bytes) => {
                let incoming = bytes.chunks_exact(4).map(unpack);
                let unchanged = same_size && incoming.clone().eq(current.iter().copied());
                (!unchanged).then(|| incoming.collect())
            }
            None => {
                let unchanged = same_size
                    && (0..size).all(|i| bus.read_physical(address + 4 * i) == current[i as usize]);
                (!unchanged).then(|| {
                    (0..size)
                        .map(|i| bus.read_physical(address + 4 * i))
                        .collect()
                })
            }
        };
        let changed = decoded.is_some();
        if let Some(words) = decoded {
            self.store_shader(kind, words, "IM_LOAD");
        }
        let (current, hash) = if kind == SHADER_VERTEX {
            (&self.vertex_shader, self.vertex_shader_hash)
        } else {
            (&self.pixel_shader, self.pixel_shader_hash)
        };
        if cacheable {
            if self.shaders_at.len() >= KNOWN_SHADER_PLACES {
                self.shaders_at.clear();
            }
            // Build the key bytes from the decoded words. Reading guest memory twice could
            // associate the first shader with different bytes after a concurrent guest write.
            let encoded = current.iter().flat_map(|word| word.to_be_bytes()).collect();
            self.shaders_at
                .insert(key, (encoded, current.clone(), hash));
        }
        if changed {
            crate::shader_early::note_load(
                self.frames as u64,
                address,
                size,
                hash,
                kind == SHADER_PIXEL,
                current,
            );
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
        pending_page: Option<u32>,
        memory: Vec<u32>,
        registers: Registers,
    }

    impl GpuBus for FakeBus {
        fn has_gpu_read(&self, address: u32, length: u32) -> bool {
            self.pending_page
                .is_some_and(|page| address < page + 4096 && address + length > page)
        }
        fn unprotect_gpu_read(&mut self, address: u32, length: u32) {
            if self.has_gpu_read(address, length) {
                self.pending_page = None;
            }
        }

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

    #[test]
    fn shader_cache_rechecks_guest_bytes_when_a_shader_address_is_reused() {
        #[derive(Default)]
        struct BytecodeBus {
            code: [u8; 8],
            registers: Registers,
        }

        impl GpuBus for BytecodeBus {
            fn read_physical(&mut self, address: u32) -> u32 {
                u32::from_be_bytes(self.physical_bytes(address, 4).unwrap().try_into().unwrap())
            }
            fn write_physical(&mut self, address: u32, word: u32) {
                let start = address as usize;
                self.code[start..start + 4].copy_from_slice(&word.to_be_bytes());
            }
            fn registers(&mut self) -> &mut Registers {
                &mut self.registers
            }
            fn physical_bytes(&self, address: u32, size: usize) -> Option<&[u8]> {
                let start = address as usize;
                self.code.get(start..start + size)
            }
        }

        let mut bus = BytecodeBus::default();
        let mut cp = CommandProcessor::default();
        bus.write_physical(0, 0x1234_5678);
        bus.write_physical(4, 0x9abc_def0);
        cp.load_shader_from_memory(&mut bus, SHADER_VERTEX, 0, 1);
        let first = cp.vertex_shader.clone();
        cp.load_shader_from_memory(&mut bus, SHADER_VERTEX, 4, 1);
        cp.load_shader_from_memory(&mut bus, SHADER_VERTEX, 0, 1);
        assert!(std::sync::Arc::ptr_eq(&cp.vertex_shader, &first));

        bus.write_physical(0, 0x1234_5679);
        cp.load_shader_from_memory(&mut bus, SHADER_VERTEX, 0, 1);
        assert_eq!(cp.vertex_shader.as_slice(), &[0x1234_5679]);
        assert_ne!(cp.vertex_shader_hash, crate::renderer::shader_hash(&first));
    }

    const RING: u32 = 0x1000;
    const RING_DWORDS: u32 = 64;

    fn bus_with(packets: &[u32]) -> (FakeBus, CommandProcessor) {
        let mut bus = FakeBus {
            memory: vec![0; 0x2000],
            pending_page: None,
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
    fn only_swap_markers_notify_their_own_processor_observer() {
        let mut packets = type3(NOP, &[0]);
        packets.extend(type3(NOP, &crate::pm4::SWAP_MARKER));
        packets.extend(type3(NOP, &crate::pm4::SWAP_MARKER));
        let (mut bus, mut cp) = bus_with(&packets);
        let (mut other_bus, mut other) = bus_with(&packets);
        let (tx, rx) = std::sync::mpsc::channel();
        cp.on_frame = Some(Box::new(move |frame| tx.send(frame).unwrap()));
        other.process(&mut other_bus);
        assert_eq!(rx.try_iter().count(), 0);
        cp.process(&mut bus);
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), [1, 2]);
        assert_eq!((cp.frames, other.frames), (2, 2));
    }

    #[test]
    fn shader_loads_keep_their_direct_or_resumed_indirect_root() {
        let wait = |address| {
            type3(
                WAIT_REG_MEM,
                &[3 | WAIT_MEMORY_SPACE, address, 1, u32::MAX, 0],
            )
        };
        let mut inner = wait(0x300);
        inner.extend(type3(IM_LOAD_IMMEDIATE, &[SHADER_PIXEL, 1, 0x1122]));
        inner.extend(wait(0x304));
        let outer = type3(INDIRECT_BUFFER, &[0xa00, inner.len() as u32]);
        let mut ring = type3(IM_LOAD_IMMEDIATE, &[SHADER_VERTEX, 1, 0x3344]);
        let direct = ring.len() as u32;
        ring.extend(type3(INDIRECT_BUFFER, &[0x800, outer.len() as u32]));
        let indirect_end = ring.len() as u32;
        ring.push(0x8000_0000); // Type-2 padding, published while the root is suspended.
        let (mut bus, mut cp) = bus_with(&ring);
        bus.memory[0x800 / 4..0x800 / 4 + outer.len()].copy_from_slice(&outer);
        bus.memory[0xa00 / 4..0xa00 / 4 + inner.len()].copy_from_slice(&inner);
        bus.registers.enable_test_ring_publication(RING_DWORDS);
        bus.registers.set(CP_RB_WPTR, 0);
        bus.registers.publish_ring_pointer(direct);
        assert_eq!(cp.process(&mut bus), Progress::Idle);
        assert_eq!(cp.trace_ring_root.unwrap().0, RING);
        assert_eq!(cp.vertex_shader.as_slice(), &[0x3344]);

        bus.registers.publish_ring_pointer(indirect_end);
        assert_eq!(cp.process(&mut bus), Progress::Waiting);
        let indirect_root = cp.trace_ring_root.unwrap();
        assert_eq!(indirect_root.0, RING + direct * 4);
        bus.registers.publish_ring_pointer(indirect_end + 1);
        bus.memory[0x300 / 4] = 1;
        assert_eq!(cp.process(&mut bus), Progress::Waiting);
        assert_eq!(cp.pixel_shader.as_slice(), &[0x1122]);
        assert_eq!(cp.trace_ring_root, Some(indirect_root));
        cp.set_ring(RING, RING_DWORDS);
        assert!(cp.trace_ring_root.is_none());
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
    fn wait_statistics_compare_the_masked_word_and_predicate() {
        let address = 0x300;
        let wait = type3(WAIT_REG_MEM, &[3 | WAIT_MEMORY_SPACE, address, 1, 3, 0]);
        let (mut bus, mut cp) = bus_with(&wait);
        assert_eq!(cp.process(&mut bus), Progress::Waiting);
        bus.write_physical(address, 4); // Only a masked-out bit changed.
        assert_eq!(cp.process(&mut bus), Progress::Waiting);
        assert_eq!(cp.statistics.wait_retries_unchanged, 1);
        bus.write_physical(address, 2);
        assert_eq!(cp.process(&mut bus), Progress::Waiting);
        bus.write_physical(RING + 3 * 4, 3); // New reference, same value.
        assert_eq!(cp.process(&mut bus), Progress::Waiting);
        bus.write_physical(address, 3);
        assert_eq!(cp.process(&mut bus), Progress::Idle);
        assert_eq!(cp.statistics.wait_checks, 5);
        assert_eq!(cp.statistics.wait_blocked, 4);
        assert_eq!(cp.statistics.wait_retries, 4);
        assert_eq!(cp.statistics.wait_retries_unchanged, 1);
        assert_eq!(cp.statistics.no_packet_polls, 0);
    }

    #[test]
    fn wait_statistics_track_indirect_resumes_and_new_invocations_separately() {
        let wait = type3(WAIT_REG_MEM, &[3, SCRATCH_REG0, 1, u32::MAX, 0]);
        let inner = type3(INDIRECT_BUFFER, &[0xa00, wait.len() as u32]);
        let outer = type3(INDIRECT_BUFFER, &[0x800, inner.len() as u32]);
        let (mut bus, mut cp) = bus_with(&outer.repeat(2));
        bus.memory[0x800 / 4..0x800 / 4 + inner.len()].copy_from_slice(&inner);
        bus.memory[0xa00 / 4..0xa00 / 4 + wait.len()].copy_from_slice(&wait);
        assert_eq!(cp.process(&mut bus), Progress::Waiting);
        assert_eq!(cp.process(&mut bus), Progress::Waiting);
        bus.registers.set(SCRATCH_REG0, 1);
        assert_eq!(cp.process(&mut bus), Progress::Idle);
        assert_eq!(cp.statistics.wait_checks, 4);
        assert_eq!(cp.statistics.wait_blocked, 2);
        assert_eq!(cp.statistics.wait_retries, 2);
        assert_eq!(cp.statistics.wait_retries_unchanged, 1);
    }

    #[test]
    fn ring_reset_forgets_the_retry_but_preserves_the_totals() {
        let mut wait = type3(WAIT_REG_MEM, &[3, SCRATCH_REG0, 1, u32::MAX, 0]);
        wait[0] |= TYPE3_PREDICATE;
        let (mut bus, mut cp) = bus_with(&wait);
        assert_eq!(cp.process(&mut bus), Progress::Waiting);
        cp.set_ring(RING, RING_DWORDS);
        assert_eq!(cp.process(&mut bus), Progress::Waiting);
        cp.bin_mask.0 = 0;
        assert_eq!(cp.process(&mut bus), Progress::Idle); // Predicated skip.
        assert_eq!(cp.process(&mut bus), Progress::Idle); // Empty ring.
        assert_eq!(cp.statistics.process_calls, 4);
        assert_eq!(cp.statistics.no_packet_polls, 1);
        assert_eq!(cp.statistics.wait_checks, 2);
        assert_eq!(cp.statistics.wait_blocked, 2);
        assert_eq!(cp.statistics.wait_retries, 0);
        assert_eq!(cp.statistics.wait_retries_unchanged, 0);
    }

    #[test]
    fn only_single_word_queries_and_nonzero_draw_indx_use_visibility_hooks() {
        use crate::renderer::{Draw, Renderer};
        #[derive(Default, Clone)]
        struct Log(std::sync::Arc<std::sync::Mutex<Vec<(u32, Option<u32>)>>>);
        impl Renderer for Log {
            fn viz_query(&mut self, word: u32) {
                self.0.lock().unwrap().push((word, None));
            }
            fn draw(&mut self, _: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
                self.0.lock().unwrap().push((0, Some(draw.initiator)));
                Ok(())
            }
            fn draw_viz(
                &mut self,
                _: &mut dyn GpuBus,
                draw: &Draw,
                word: u32,
            ) -> Result<(), String> {
                assert_eq!(draw.payload, [7, 8]);
                self.0.lock().unwrap().push((word, Some(draw.initiator)));
                Ok(())
            }
        }
        let mut ring = type3(VIZ_QUERY, &[0]);
        ring.extend(type3(VIZ_QUERY, &[3, 4]));
        ring.extend(type3(DRAW_INDX, &[9, 1, 7, 8]));
        ring.extend(type3(DRAW_INDX, &[0, 2]));
        ring.extend(type3(DRAW_INDX_2, &[3]));
        ring.extend(type3(DRAW_INDX_BIN, &[9, 4]));
        ring.extend(type3(VIZ_QUERY, &[5]));
        let (mut bus, mut cp) = bus_with(&ring);
        let log = Log::default();
        cp.renderer = Some(Box::new(log.clone()));
        cp.process(&mut bus);
        assert_eq!(
            *log.0.lock().unwrap(),
            [
                (0, None),
                (9, Some(1)),
                (0, Some(2)),
                (0, Some(3)),
                (0, Some(4)),
                (5, None)
            ]
        );
    }

    /// What the extents hooks were called with, in order
    struct ExtentsLog(std::sync::Arc<std::sync::Mutex<Vec<String>>>);
    impl crate::renderer::Renderer for ExtentsLog {
        fn draw(&mut self, _: &mut dyn GpuBus, _: &crate::renderer::Draw) -> Result<(), String> {
            Ok(())
        }
        fn captures_extents(&self) -> bool {
            true
        }
        fn capture_extents_of_next_draw(&mut self) {
            self.0.lock().unwrap().push("capture".into());
        }
        fn extents_event(&mut self, _: &mut dyn GpuBus, address: u32) {
            self.0.lock().unwrap().push(format!("event {address:#x}"));
        }
        fn write_extents(&mut self, bus: &mut dyn GpuBus) {
            self.0.lock().unwrap().push("write".into());
            bus.write_physical(0x600, 0x0010_0020);
        }
    }

    /// Predicated tiling's depth pass (an indirect buffer): a draw followed by
    /// EVENT_WRITE_EXT is captured, the event names its record, and the extents are written
    /// before the interrupt the title's handler reads them at; a draw without an event after it
    /// is not captured
    #[test]
    fn extents_are_captured_and_written_before_the_interrupt() {
        let draw = || type3(DRAW_INDX_2, &[0, 0]);
        let mut indirect = draw();
        indirect.extend(type3(EVENT_WRITE_EXT, &[26, 0x600 | 1]));
        indirect.extend(draw());
        let mut ring = type3(INDIRECT_BUFFER, &[0x800, indirect.len() as u32]);
        ring.extend(type3(XE_INTERRUPT, &[0x20]));
        let (mut bus, mut cp) = bus_with(&ring);
        for (index, word) in indirect.iter().enumerate() {
            bus.memory[0x800 / 4 + index] = *word;
        }
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        cp.renderer = Some(Box::new(ExtentsLog(log.clone())));
        cp.process(&mut bus);
        assert_eq!(*log.lock().unwrap(), ["capture", "event 0x600", "write"]);
        assert_eq!(
            bus.memory[0x600 / 4],
            0x0010_0020,
            "the renderer's extents, not the whole surface"
        );
        assert_eq!(bus.registers.get(CP_INT_STATUS) & 0x20, 0x20);
    }

    #[derive(Debug, PartialEq, Eq)]
    enum FlushEvent {
        Range(u32, u32),
        All,
        Forget,
    }

    #[derive(Default)]
    struct FlushLog(std::sync::Arc<std::sync::Mutex<Vec<FlushEvent>>>);
    impl crate::renderer::Renderer for FlushLog {
        fn draw(&mut self, _: &mut dyn GpuBus, _: &crate::renderer::Draw) -> Result<(), String> {
            Ok(())
        }
        fn caches_invalidated(&mut self, physical: u32, bytes: u32) {
            self.0
                .lock()
                .unwrap()
                .push(FlushEvent::Range(physical, bytes));
        }
        fn texture_cache_invalidated(&mut self) {
            self.0.lock().unwrap().push(FlushEvent::All);
        }
        fn forget_texture_flushes(&mut self) {
            self.0.lock().unwrap().push(FlushEvent::Forget);
        }
    }

    // A type-0 packet with two consecutive register values (count minus one).
    const COHER_PAIR: u32 = (1 << 16) | COHER_SIZE_HOST;

    /// The packets a title's Direct3D library sends: COHER_STATUS, then size and base in one
    /// run and a wait, or a write of TC_CNTL_STATUS. A run of ordinary registers says nothing.
    #[test]
    fn cache_flushes_reach_the_renderer_with_their_range() {
        let coher = |size: u32, base: u32| {
            let mut words = vec![0x0A31, 0x0300_0000, COHER_PAIR, size, base];
            words.extend(type3(WAIT_REG_MEM, &[3, 0x0A31, 0, 0x8000_0000, 8]));
            words
        };
        let mut ring = coher(0, 0);
        ring.extend(coher(0x2000, 0xA012_3000));
        ring.extend([TC_CNTL_STATUS, 0, TC_CNTL_STATUS, TC_L2_INVALIDATE]);
        ring.extend([0x0001_2100, 1, 2]);
        let (mut bus, mut cp) = bus_with(&ring);
        let log = FlushLog::default();
        let seen = log.0.clone();
        cp.renderer = Some(Box::new(log));
        cp.process(&mut bus);
        assert_eq!(bus.registers.texture_mmio_epoch(), 0);
        let seen = seen.lock().unwrap();
        assert_eq!(
            *seen,
            [FlushEvent::Range(0x0012_3000, 0x2000), FlushEvent::All]
        );
    }

    #[test]
    fn a_partial_flush_uses_the_texture_window_and_keeps_the_last_byte() {
        // The last byte falls on the first byte of a new texture page.
        let ring = [COHER_PAIR, 2, 0xE001_0FFF];
        let (mut bus, mut cp) = bus_with(&ring);
        let log = FlushLog::default();
        let seen = log.0.clone();
        cp.renderer = Some(Box::new(log));
        cp.process(&mut bus);
        assert_eq!(*seen.lock().unwrap(), [FlushEvent::Range(0x0001_1FFF, 2)]);
        assert_eq!(bus.registers.texture_mmio_epoch(), 0);
    }

    #[test]
    fn separate_coher_packets_forget_checks_without_reusing_the_old_base_or_size() {
        for separate in [
            [COHER_SIZE_HOST, 0x2000, COHER_BASE_HOST, 0x8000],
            [COHER_BASE_HOST, 0x8000, COHER_SIZE_HOST, 0x2000],
        ] {
            let mut ring = vec![COHER_PAIR, 0x1000, 0x3000];
            ring.extend(separate);
            let (mut bus, mut cp) = bus_with(&ring);
            let log = FlushLog::default();
            let seen = log.0.clone();
            cp.renderer = Some(Box::new(log));
            cp.process(&mut bus);
            assert_eq!(
                *seen.lock().unwrap(),
                [
                    FlushEvent::Range(0x3000, 0x1000),
                    FlushEvent::Forget,
                    FlushEvent::Forget,
                ]
            );
            assert_eq!(bus.registers.get(COHER_BASE_HOST), 0x8000);
            assert_eq!(bus.registers.get(COHER_SIZE_HOST), 0x2000);
            assert_eq!(bus.registers.texture_mmio_epoch(), 0);
        }
    }

    struct ReadbackProbe(std::sync::Arc<std::sync::Mutex<Vec<u32>>>);
    impl crate::renderer::Renderer for ReadbackProbe {
        fn draw(&mut self, _: &mut dyn GpuBus, _: &crate::renderer::Draw) -> Result<(), String> {
            Ok(())
        }
        fn materialize_gpu_read(&mut self, bus: &mut dyn GpuBus, physical: u32) {
            self.0.lock().unwrap().push(physical);
            bus.write_physical(physical, 0xCAFE_BABE);
            bus.unprotect_gpu_read(physical, 4096);
        }
    }
    #[test]
    fn memory_write_preserves_gpu_bytes_on_a_partial_last_page() {
        let (mut bus, mut cp) = bus_with(&type3(MEM_WRITE, &[0x2ffc, 1, 2]));
        bus.pending_page = Some(0x3000);
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        cp.renderer = Some(Box::new(ReadbackProbe(seen.clone())));
        cp.process(&mut bus);
        assert_eq!(*seen.lock().unwrap(), [0x3000]);
        assert_eq!(bus.pending_page, None);
        assert_eq!(&bus.memory[0x2ffc / 4..0x3004 / 4], &[1, 2]);
    }

    #[test]
    fn memory_wait_reads_the_resolve_before_comparing() {
        let wait = type3(
            WAIT_REG_MEM,
            &[3 | WAIT_MEMORY_SPACE, 0x3000, 0xCAFE_BABE, u32::MAX, 0],
        );
        let (mut bus, mut cp) = bus_with(&wait);
        bus.pending_page = Some(0x3000);
        cp.renderer = Some(Box::new(ReadbackProbe(Default::default())));
        assert_eq!(cp.process(&mut bus), Progress::Idle);
    }

    #[test]
    fn only_known_invalidation_masks_and_addressless_flushes_are_handled() {
        let mut ring = type3(INVALIDATE_STATE, &[0x300]);
        ring.extend(type3(EVENT_WRITE, &[CACHE_FLUSH]));
        ring.extend(type3(EVENT_WRITE, &[TILE_FLUSH]));
        ring.extend(type3(INVALIDATE_STATE, &[0x400]));
        ring.extend(type3(EVENT_WRITE, &[CACHE_FLUSH, 0x3000]));
        ring.extend(type3(EVENT_WRITE, &[0x20]));
        let (mut bus, mut cp) = bus_with(&ring);
        cp.process(&mut bus);
        assert_eq!(cp.warning_list().iter().map(|(_, n)| n).sum::<u64>(), 3);
    }

    #[test]
    fn shader_load_observes_gpu_writes_before_reusing_bytecode() {
        let mut ring = type3(INVALIDATE_STATE, &[0x100]);
        ring.extend(type3(IM_LOAD, &[0x3000 | SHADER_VERTEX, 1]));
        let (mut bus, mut cp) = bus_with(&ring);
        cp.load_shader_from_memory(&mut bus, SHADER_VERTEX, 0x3000, 1);
        bus.pending_page = Some(0x3000);
        cp.renderer = Some(Box::new(ReadbackProbe(Default::default())));
        cp.process(&mut bus);
        assert_eq!(cp.vertex_shader.as_slice(), &[0xCAFE_BABE]);
    }

    #[test]
    fn materialize_gpu_read_forwards_physical_address_to_renderer() {
        let (mut bus, mut cp) = bus_with(&[]);
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        cp.renderer = Some(Box::new(ReadbackProbe(seen.clone())));
        cp.materialize_gpu_read(&mut bus, 0x300);
        assert_eq!(*seen.lock().unwrap(), [0x300]);
        assert_eq!(bus.memory[0x300 / 4], 0xCAFE_BABE);
    }

    /// The band passes replay the depth pass's buffer with its EVENT_WRITE_EXT predicated off
    /// (bin mask and select share no bit): those draws are not captured
    #[test]
    fn predicated_off_extents_events_capture_nothing() {
        let mut indirect = type3(SET_BIN_MASK, &[1, 0]);
        indirect.extend(type3(SET_BIN_SELECT, &[2, 0]));
        indirect.extend(type3(DRAW_INDX_2, &[0, 0]));
        let mut event = type3(EVENT_WRITE_EXT, &[26, 0x600 | 1]);
        event[0] |= crate::pm4::opcodes::TYPE3_PREDICATE;
        indirect.extend(event);
        let ring = type3(INDIRECT_BUFFER, &[0x800, indirect.len() as u32]);
        let (mut bus, mut cp) = bus_with(&ring);
        for (index, word) in indirect.iter().enumerate() {
            bus.memory[0x800 / 4 + index] = *word;
        }
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        cp.renderer = Some(Box::new(ExtentsLog(log.clone())));
        cp.process(&mut bus);
        assert!(log.lock().unwrap().is_empty(), "{:?}", log.lock().unwrap());
    }

    /// Fable II's depth pass as traced: the draw, SET_BIN_MASK_LO 80000000, then the
    /// predicated EVENT_WRITE_EXT. Captured in the depth pass (select 80000001), not when a
    /// band replays it (select 00000001)
    #[test]
    fn a_bin_mask_set_before_the_event_is_followed() {
        for (select, captured) in [(0x8000_0001u32, true), (0x0000_0001, false)] {
            let mut indirect = type3(SET_BIN_MASK, &[u32::MAX, 0]);
            indirect.extend(type3(SET_BIN_SELECT, &[select, 0]));
            indirect.extend(type3(DRAW_INDX_2, &[0, 0]));
            indirect.extend(type3(SET_BIN_MASK_LO, &[0x8000_0000]));
            let mut event = type3(EVENT_WRITE_EXT, &[26, 0x600 | 1]);
            event[0] |= crate::pm4::opcodes::TYPE3_PREDICATE;
            indirect.extend(event);
            let ring = type3(INDIRECT_BUFFER, &[0x800, indirect.len() as u32]);
            let (mut bus, mut cp) = bus_with(&ring);
            for (index, word) in indirect.iter().enumerate() {
                bus.memory[0x800 / 4 + index] = *word;
            }
            let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            cp.renderer = Some(Box::new(ExtentsLog(log.clone())));
            cp.process(&mut bus);
            let expected: &[&str] = if captured {
                &["capture", "event 0x600"]
            } else {
                &[]
            };
            assert_eq!(*log.lock().unwrap(), expected, "select {select:08X}");
        }
    }

    #[test]
    fn padding_does_not_borrow_a_payload_or_skip_readback_polls() {
        #[derive(Default)]
        struct PaddingBus {
            registers: Registers,
            polls: std::cell::Cell<u32>,
        }
        impl GpuBus for PaddingBus {
            fn read_physical(&mut self, _: u32) -> u32 {
                TYPE2 << TYPE_SHIFT
            }
            fn write_physical(&mut self, _: u32, _: u32) {
                panic!("padding cannot write memory");
            }
            fn registers(&mut self) -> &mut Registers {
                &mut self.registers
            }
            fn physical_bytes(&self, _: u32, _: usize) -> Option<&[u8]> {
                panic!("padding has no payload");
            }
            fn has_gpu_read_requests(&self) -> bool {
                self.polls.set(self.polls.get() + 1);
                false
            }
        }

        let mut bus = PaddingBus::default();
        let mut cp = CommandProcessor::default();
        assert!(cp.run_indirect(&mut bus, RING, RING_DWORDS, 0, 1));
        assert_eq!(cp.statistics.packets, u64::from(RING_DWORDS));
        assert_eq!(bus.polls.get(), RING_DWORDS);
    }

    #[test]
    fn bin_word_waits_for_publication_across_ring_wrap() {
        let (mut bus, mut cp) = bus_with(&[]);
        let last = RING_DWORDS - 1;
        let header = RING + last * 4;
        bus.write_physical(header, type3(SET_BIN_MASK_LO, &[0])[0]);
        cp.read_pointer = last;
        assert_eq!(cp.process(&mut bus), Progress::Idle);
        assert_eq!(cp.read_pointer, last);
        assert_eq!(cp.statistics.packets, 0);
        assert_eq!(cp.statistics.no_packet_polls, 1);

        bus.write_physical(RING, 42);
        bus.registers.set(CP_RB_WPTR, 1);
        assert_eq!(cp.process(&mut bus), Progress::Idle);
        assert_eq!(cp.read_pointer, 1);
        assert_eq!(cp.bin_mask.0, 0xFFFF_FFFF_0000_002A);
        assert_eq!(cp.trace_packet, header);
        assert_eq!(cp.statistics.packets, 1);
        assert_eq!(cp.statistics.type3[SET_BIN_MASK_LO as usize], 1);
        assert_eq!(cp.statistics.ring_consumed, 2);
    }

    #[test]
    fn predicated_bin_write_uses_the_previous_mask_and_select() {
        let mut ring = type3(SET_BIN_MASK_HI, &[0]);
        ring.extend(type3(SET_BIN_SELECT_HI, &[0]));
        ring.extend(type3(SET_BIN_MASK_LO, &[1]));
        ring.extend(type3(SET_BIN_SELECT_LO, &[2]));
        let mut change = type3(SET_BIN_MASK_LO, &[4]);
        change[0] |= TYPE3_PREDICATE;
        ring.extend_from_slice(&change);
        ring.extend(type3(SET_BIN_SELECT_LO, &[1]));
        ring.extend_from_slice(&change);
        let (mut bus, mut cp) = bus_with(&ring);
        assert_eq!(cp.process(&mut bus), Progress::Idle);
        assert_eq!((cp.bin_mask.0, cp.bin_select.0), (4, 1));
        assert_eq!(cp.statistics.packets, 7);
        assert_eq!(cp.statistics.type3[SET_BIN_MASK_LO as usize], 3);
        assert_eq!(cp.statistics.predicated_skipped, 1);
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

    /// Guest memory as stored (big-endian bytes), lent in place; `lend_registers` says
    /// whether it lends the registers with it (`GpuBus::shared_registers`)
    struct ByteBus {
        bytes: Vec<u8>,
        registers: Registers,
        lend_registers: bool,
        register_borrows: u64,
    }

    impl GpuBus for ByteBus {
        fn read_physical(&mut self, physical: u32) -> u32 {
            u32::from_be_bytes(
                self.physical_bytes(physical, 4)
                    .unwrap()
                    .try_into()
                    .unwrap(),
            )
        }
        fn write_physical(&mut self, physical: u32, value: u32) {
            let start = physical as usize;
            self.bytes[start..start + 4].copy_from_slice(&value.to_be_bytes());
        }
        fn registers(&mut self) -> &mut Registers {
            self.register_borrows += 1;
            &mut self.registers
        }
        fn shared_registers(&self) -> Option<&Registers> {
            self.lend_registers.then_some(&self.registers)
        }
        fn physical_bytes(&self, physical: u32, length: usize) -> Option<&[u8]> {
            let start = physical as usize;
            self.bytes.get(start..start.checked_add(length)?)
        }
    }

    #[test]
    fn shader_constants_observe_memory_exports_after_a_wait_on_both_paths() {
        use crate::renderer::{Draw, Renderer};

        const SOURCE: u32 = 0x1800;
        struct PendingExport(bool);
        impl Renderer for PendingExport {
            fn draw(&mut self, _: &mut dyn GpuBus, _: &Draw) -> Result<(), String> {
                unreachable!()
            }
            fn exports_recorded(&self) -> u64 {
                1
            }
            fn finish_work(&mut self, ticket: u64) {
                assert_eq!(ticket, 1);
                assert!(!self.0, "waited again after publishing the export");
                self.0 = true;
            }
            fn complete_work(&mut self, bus: &mut dyn GpuBus) -> u64 {
                if self.0 {
                    bus.write_physical(SOURCE, 42);
                }
                u64::from(self.0)
            }
        }

        let load = |offset| type3(SET_SHADER_CONSTANTS, &[SOURCE, offset, 1]);
        let ring = [
            load(0x10),
            type3(WAIT_FOR_IDLE, &[0]),
            load(0x11),
            load(0x12),
        ]
        .concat();
        for lend_registers in [false, true] {
            let mut bus = ByteBus {
                bytes: vec![0; 0x2000],
                registers: Registers::default(),
                lend_registers,
                register_borrows: 0,
            };
            for (index, &word) in ring.iter().enumerate() {
                bus.write_physical(RING + 4 * index as u32, word);
            }
            bus.write_physical(SOURCE, 17);
            bus.registers.set(CP_RB_WPTR, ring.len() as u32);
            let mut cp = CommandProcessor::default();
            cp.set_ring(RING, RING_DWORDS);
            cp.renderer = Some(Box::new(PendingExport(false)));
            assert_eq!(cp.process(&mut bus), Progress::Idle);
            assert_eq!(
                [0x4010, 0x4011, 0x4012].map(|r| bus.registers.get(r)),
                [17, 42, 42],
                "lend_registers={lend_registers}"
            );
        }
    }

    #[test]
    fn register_payload_wraps_instead_of_reading_past_the_ring() {
        let mut bus = ByteBus {
            bytes: vec![0; 0x2000],
            registers: Registers::default(),
            lend_registers: true,
            register_borrows: 0,
        };
        let mut cp = CommandProcessor::default();
        cp.set_ring(RING, RING_DWORDS);
        cp.read_pointer = RING_DWORDS - 2;

        let end = RING + RING_DWORDS * 4;
        bus.write_physical(end - 8, (1 << COUNT_SHIFT) | 0x2100);
        bus.write_physical(end - 4, 11);
        bus.write_physical(RING, 22);
        bus.write_physical(end, 33);
        bus.registers.set(CP_RB_WPTR, 1);

        assert_eq!(cp.process(&mut bus), Progress::Idle);
        assert_eq!(bus.registers.get(0x2100), 11);
        assert_eq!(bus.registers.get(0x2101), 22);
        assert_eq!(cp.read_pointer, 1);
    }

    #[test]
    fn register_runs_written_in_place_match_the_copying_path() {
        const CONSTANTS_IN_MEMORY: u32 = 0x1800;
        const SCRATCH_MEMORY: u32 = 0x1C00;
        let type0 = |base: u32, values: &[u32]| {
            let mut words = vec![((values.len() as u32 - 1) << 16) | base];
            words.extend_from_slice(values);
            words
        };
        let mut ring = type0(0x2100, &[1, 2, 3]);
        ring.extend(type0(0x2110 | TYPE0_ONE_REGISTER, &[7, 8]));
        ring.extend(type3(SET_CONSTANT, &[4, 10, 11, 12, 13]));
        ring.extend(type3(SET_CONSTANT2, &[0x4404, 20, 21]));
        ring.extend(type3(
            SET_SHADER_CONSTANTS_INLINE,
            &[0x4408, 40, 41, 42, 43],
        ));
        ring.extend(type3(SET_SHADER_CONSTANTS, &[CONSTANTS_IN_MEMORY, 0x10, 4]));
        // Mirrored to memory: never a plain run
        ring.extend(type0(SCRATCH_REG0, &[0x55]));
        // Left out by the bin mask (0 below)
        let mut skipped = type3(SET_CONSTANT, &[0x40, 99]);
        skipped[0] |= TYPE3_PREDICATE;
        ring.extend(skipped);

        let run = |lend_registers: bool| {
            let mut bus = ByteBus {
                bytes: vec![0; 0x8000],
                registers: Registers::default(),
                lend_registers,
                register_borrows: 0,
            };
            for (index, &word) in ring.iter().enumerate() {
                bus.write_physical(RING + 4 * index as u32, word);
            }
            for (index, value) in [30, 31, 32, 33].into_iter().enumerate() {
                bus.write_physical(CONSTANTS_IN_MEMORY + 4 * index as u32, value);
            }
            bus.registers.set(SCRATCH_UMSK, 1);
            bus.registers.set(SCRATCH_ADDR, SCRATCH_MEMORY);
            bus.registers.set(CP_RB_WPTR, ring.len() as u32);
            let mut cp = CommandProcessor::default();
            cp.set_ring(RING, RING_DWORDS);
            cp.bin_mask = BinRegister(0);
            cp.process(&mut bus);
            let registers: Vec<u32> = (0x2100..0x2112)
                .chain(0x4000..0x4500)
                .map(|register| bus.registers.get(register))
                .collect();
            let statistics = (
                cp.statistics.packets,
                cp.statistics.register_writes,
                cp.statistics.type3,
                cp.statistics.predicated_skipped,
            );
            let constants = bus.registers.take_constant_dirty();
            let scratch = bus.read_physical(SCRATCH_MEMORY);
            (
                registers,
                statistics,
                constants,
                scratch,
                bus.register_borrows,
            )
        };
        let (copied, in_place) = (run(false), run(true));
        assert_eq!(in_place.0, copied.0);
        assert_eq!(in_place.1, copied.1);
        assert_eq!(in_place.2, copied.2);
        assert_eq!((in_place.3, copied.3), (0x55, 0x55));
        assert!(in_place.4 < copied.4, "the runs went through `registers`");
        let at = |register: u32| copied.0[(register - 0x4000) as usize + 0x12];
        assert_eq!(copied.0[..4], [1, 2, 3, 0]);
        assert_eq!(copied.0[0x10], 8);
        assert_eq!(
            [at(0x4004), at(0x4007), at(0x4404), at(0x4405)],
            [10, 13, 20, 21]
        );
        assert_eq!([at(0x4010), at(0x4013), at(0x4040)], [30, 33, 0]);
        assert_eq!([0x4408, 0x4409, 0x440A, 0x440B].map(at), [40, 41, 42, 43]);
        assert_eq!(copied.1 .3, 1);
    }

    #[test]
    fn set_constant_targets_register_space() {
        let (mut bus, mut cp) = bus_with(&type3(SET_CONSTANT, &[(4 << 16) | 0x5, 0xABCD]));
        cp.process(&mut bus);
        assert_eq!(bus.registers.get(0x2005), 0xABCD);
    }
}

#[cfg(test)]
mod audit_frey_progress {
    use super::*;
    use crate::renderer::{Draw, Renderer};

    struct Bus {
        words: Vec<u32>,
        registers: crate::registers::Registers,
    }
    impl GpuBus for Bus {
        fn read_physical(&mut self, address: u32) -> u32 {
            self.words[address as usize / 4]
        }
        fn write_physical(&mut self, address: u32, value: u32) {
            self.words[address as usize / 4] = value;
        }
        fn registers(&mut self) -> &mut crate::registers::Registers {
            &mut self.registers
        }
    }
    struct DeferredSamples {
        address: Option<u32>,
    }
    impl Renderer for DeferredSamples {
        fn draw(&mut self, _: &mut dyn GpuBus, _: &Draw) -> Result<(), String> {
            Ok(())
        }
        fn sample_count(&mut self, _: &mut dyn GpuBus, address: u32) -> bool {
            self.address = Some(address);
            true
        }
        fn idle(&mut self, bus: &mut dyn GpuBus) {
            if let Some(address) = self.address.take() {
                bus.write_physical(address, 1);
            }
        }
    }
    fn packet(op: u8, payload: &[u32]) -> Vec<u32> {
        let mut words = vec![0xC000_0000 | ((payload.len() as u32 - 1) << 16) | ((op as u32) << 8)];
        words.extend_from_slice(payload);
        words
    }
    #[test]
    fn audit_frey_wait_on_renderer_result_can_make_progress() {
        let mut words = packet(EVENT_WRITE_ZPD, &[0]);
        words.extend(packet(
            WAIT_REG_MEM,
            &[WAIT_MEMORY_SPACE | 3, 0x300, 1, u32::MAX, 0],
        ));
        words.extend(packet(MEM_WRITE, &[0x304, 7]));
        let mut bus = Bus {
            words: vec![0; 0x2000],
            registers: Default::default(),
        };
        bus.words[0x1000 / 4..0x1000 / 4 + words.len()].copy_from_slice(&words);
        bus.registers.set(CP_RB_WPTR, words.len() as u32);
        bus.registers.set(RB_SAMPLE_COUNT_ADDR, 0x300);
        let mut cp = CommandProcessor::default();
        cp.set_ring(0x1000, 64);
        cp.renderer = Some(Box::new(DeferredSamples { address: None }));
        for _ in 0..3 {
            cp.process(&mut bus);
        }
        assert_eq!(
            bus.words[0x304 / 4],
            7,
            "a GPU wait must allow the renderer producing its value to complete"
        );
    }
}

/// A draw's signature for `ObjectLog`: its shaders and the draw packet after the visibility
/// word (initiator, index base, size)
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ObjectKey {
    vertex: u64,
    pixel: u64,
    packet: Vec<u32>,
}

#[derive(Clone, Copy, Debug, Default)]
struct ObjectSeen {
    ran: u32,
    skipped: u32,
    bin_mask: u64,
}

/// Debugging (env FREY_LOG_OBJECTS[=<lines>]): per frame, the draws that appeared, disappeared
/// or ran in no band (every pass skipped them by their bin mask) against the frame before
#[derive(Default)]
struct ObjectLog {
    lines: Option<Option<usize>>,
    now: crate::fast_hash::FastMap<ObjectKey, ObjectSeen>,
    before: crate::fast_hash::FastMap<ObjectKey, ObjectSeen>,
}

impl ObjectLog {
    fn enabled(&mut self) -> bool {
        let lines = *self.lines.get_or_insert_with(|| {
            std::env::var("FREY_LOG_OBJECTS")
                .ok()
                .map(|text| text.parse().unwrap_or(8))
        });
        lines.is_some()
    }

    fn frame_end(&mut self, frame: u64) {
        let Some(Some(lines)) = self.lines else {
            return;
        };
        let describe = |key: &ObjectKey, seen: &ObjectSeen| {
            format!(
                "vs {:08x} ps {:08x} packet {:08X?} ran {} skipped {} bin mask {:016X}",
                key.vertex >> 32,
                key.pixel >> 32,
                key.packet,
                seen.ran,
                seen.skipped,
                seen.bin_mask
            )
        };
        let gone: Vec<_> = self
            .before
            .iter()
            .filter(|(key, _)| !self.now.contains_key(key))
            .collect();
        let new: Vec<_> = self
            .now
            .iter()
            .filter(|(key, _)| !self.before.contains_key(key))
            .collect();
        let unran: Vec<_> = self.now.iter().filter(|(_, seen)| seen.ran == 0).collect();
        // Ran last frame, skipped in every band now
        let dropped: Vec<_> = unran
            .iter()
            .filter(|(key, _)| self.before.get(key).is_some_and(|seen| seen.ran > 0))
            .collect();
        eprintln!(
            "objects frame {frame}: {} draws, {} new, {} gone, {} ran in no band ({} ran last frame)",
            self.now.len(), new.len(), gone.len(), unran.len(), dropped.len()
        );
        // Draws per shader pair whose count changed: a group of objects coming and going
        let pairs = |map: &crate::fast_hash::FastMap<ObjectKey, ObjectSeen>| {
            let mut counts: std::collections::BTreeMap<(u64, u64), u32> = Default::default();
            for (key, seen) in map.iter().filter(|(_, seen)| seen.ran > 0) {
                let _ = seen;
                *counts
                    .entry((key.vertex >> 32, key.pixel >> 32))
                    .or_default() += 1;
            }
            counts
        };
        let (now_pairs, before_pairs) = (pairs(&self.now), pairs(&self.before));
        let mut changed = Vec::new();
        for pair in now_pairs
            .keys()
            .chain(before_pairs.keys())
            .collect::<std::collections::BTreeSet<_>>()
        {
            let (a, b) = (
                before_pairs.get(pair).copied().unwrap_or(0),
                now_pairs.get(pair).copied().unwrap_or(0),
            );
            if a != b {
                changed.push(format!("{:08x}/{:08x} {a}->{b}", pair.0, pair.1));
            }
        }
        if !changed.is_empty() {
            eprintln!("  pairs changed: {}", changed.join(", "));
        }
        for (key, seen) in dropped.iter().take(lines) {
            eprintln!("  no band now: {}", describe(key, seen));
        }
        for (key, seen) in gone.iter().take(lines) {
            eprintln!("  gone: {}", describe(key, seen));
        }
        for (key, seen) in new.iter().take(lines) {
            eprintln!("  new: {}", describe(key, seen));
        }
        self.before = std::mem::take(&mut self.now);
    }
}

/// A SET_BIN_* packet's write into the bin mask or select (64-bit PFP registers)
fn write_bin_register(opcode: u8, payload: &[u32], mask: &mut u64, select: &mut u64) {
    let word = |index: usize| payload.get(index).copied().unwrap_or(0) as u64;
    match opcode {
        SET_BIN_MASK => *mask = word(0) | word(1) << 32,
        SET_BIN_SELECT => *select = word(0) | word(1) << 32,
        SET_BIN_MASK_LO => *mask = (*mask & !LOW_WORD) | word(0),
        SET_BIN_MASK_HI => *mask = (*mask & LOW_WORD) | word(0) << 32,
        SET_BIN_SELECT_LO => *select = (*select & !LOW_WORD) | word(0),
        SET_BIN_SELECT_HI => *select = (*select & LOW_WORD) | word(0) << 32,
        _ => {}
    }
}

/// Packets looked at after a draw for an `EVENT_WRITE_EXT` before the next draw
const EXTENTS_LOOKAHEAD: u32 = 16;

/// Whether an `EVENT_WRITE_EXT` that will run comes in `stream` from `index` before the next
/// draw (within `EXTENTS_LOOKAHEAD` packets of an indirect buffer; the ring is not looked into:
/// the title may not have written it yet). Predicated packets run when the bin mask and
/// select share a bit: the bin registers written on the way are followed (D3D sets the mask
/// between the depth pass draw and its event), and predicated tiling replays the depth pass's
/// buffer in every band with its events predicated off: those draws are not captured
fn extents_follow(
    bus: &mut dyn GpuBus,
    stream: &Stream,
    mut index: u32,
    mut mask: u64,
    mut select: u64,
) -> bool {
    if stream.wrap {
        return false;
    }
    for _ in 0..EXTENTS_LOOKAHEAD {
        if index >= stream.size {
            return false;
        }
        let packet = Packet::decode(bus.read_physical(stream.address(index)));
        let words = packet.payload_words();
        if index + 1 + words > stream.size {
            return false;
        }
        if let Packet::Type3 {
            opcode, predicated, ..
        } = packet
        {
            let runs = !predicated || mask & select != 0;
            match opcode {
                EVENT_WRITE_EXT => return runs,
                DRAW_INDX | DRAW_INDX_2 | DRAW_INDX_BIN | DRAW_INDX_2_BIN => return false,
                SET_BIN_MASK | SET_BIN_SELECT | SET_BIN_MASK_LO | SET_BIN_MASK_HI
                | SET_BIN_SELECT_LO | SET_BIN_SELECT_HI
                    if runs =>
                {
                    let mut payload = [0u32; 2];
                    let len = (words as usize).min(payload.len());
                    for i in 0..len {
                        payload[i] = bus.read_physical(stream.address(index + 1 + i as u32));
                    }
                    write_bin_register(opcode, &payload[..len], &mut mask, &mut select);
                }
                _ => {}
            }
        }
        index += 1 + words;
    }
    false
}
