// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use std::sync::{Arc, Mutex};

use super::super::*;
use crate::renderer::{Draw, Renderer, FAILED_TICKET};

const RING: u32 = 0x1000;
const RING_DWORDS: u32 = 64;
const FENCE: u32 = 0x100;
const SCRATCH: u32 = 0x200;
const EXPORT: u32 = 0x300;
const QUERY: u32 = 0x400;
const PASSED: u32 = QUERY + 16;
const EQUAL_IN_MEMORY: u32 = 3 | WAIT_MEMORY_SPACE;
const IDLE_CLEAN: u32 = 0x20000;

struct Bus {
    memory: Vec<u32>,
    registers: Registers,
    writes: Vec<u32>,
    pending_page: Option<u32>,
    /// Mask, status and scratch value observed by the CPU at notification.
    delivered: Option<Vec<(u32, u32, u32)>>,
}

impl GpuBus for Bus {
    fn read_physical(&mut self, address: u32) -> u32 {
        self.memory[address as usize / 4]
    }
    fn write_physical(&mut self, address: u32, value: u32) {
        self.writes.push(address);
        self.memory[address as usize / 4] = value;
    }
    fn registers(&mut self) -> &mut Registers {
        &mut self.registers
    }
    fn publish_interrupt(&mut self, mask: u32, _: u64) -> bool {
        let Some(delivered) = &mut self.delivered else {
            return false;
        };
        delivered.push((
            mask,
            self.registers.get(CP_INT_STATUS),
            self.memory[SCRATCH as usize / 4],
        ));
        true
    }
    fn has_gpu_read(&self, address: u32, length: u32) -> bool {
        self.pending_page
            .is_some_and(|page| address < page + 4096 && address + length > page)
    }
}

/// Every draw is one piece of work, done when the test says so
#[derive(Default)]
struct Gpu {
    recorded: u64,
    export_at: u64,
    published: bool,
    samples: Vec<(u64, u32)>,
    immediate: bool,
    submitted: u64,
    submitted_before_draw: u64,
    completed: u64,
    busy: bool,
}

#[derive(Default, Clone)]
struct Gate(Arc<Mutex<Gpu>>);

impl Renderer for Gate {
    fn sample_count(&mut self, bus: &mut dyn GpuBus, address: u32) -> bool {
        let mut gpu = self.0.lock().unwrap();
        gpu.recorded += 1;
        let ticket = gpu.recorded;
        let passed = (address + 16) & PHYSICAL_MASK;
        if gpu.immediate {
            bus.write_physical(passed, ticket as u32);
        } else {
            gpu.samples.push((ticket, passed));
        }
        true
    }
    fn sample_ticket(&self) -> u64 {
        let gpu = self.0.lock().unwrap();
        if gpu.immediate {
            0
        } else {
            gpu.recorded
        }
    }
    fn draw(&mut self, _: &mut dyn GpuBus, _: &Draw) -> Result<(), String> {
        let mut gpu = self.0.lock().unwrap();
        gpu.submitted_before_draw = gpu.submitted;
        gpu.recorded += 1;
        Ok(())
    }
    fn work_recorded(&self) -> u64 {
        self.0.lock().unwrap().recorded
    }
    fn exports_recorded(&self) -> u64 {
        let gpu = self.0.lock().unwrap();
        if gpu.recorded >= gpu.export_at {
            gpu.export_at
        } else {
            0
        }
    }
    fn complete_work(&mut self, bus: &mut dyn GpuBus) -> u64 {
        let mut gpu = self.0.lock().unwrap();
        if gpu.completed == FAILED_TICKET {
            return FAILED_TICKET;
        }
        if gpu.export_at != 0 && gpu.completed >= gpu.export_at && !gpu.published {
            bus.write_physical(EXPORT, 42);
            gpu.published = true;
        }
        let completed = gpu.completed;
        gpu.samples.retain(|&(ticket, address)| {
            if ticket <= completed {
                bus.write_physical(address, ticket as u32);
            }
            ticket > completed
        });
        gpu.completed
    }
    fn submit_work(&mut self, ticket: u64, now: bool) {
        let mut gpu = self.0.lock().unwrap();
        if now || !gpu.busy {
            gpu.submitted = gpu.submitted.max(ticket);
        }
    }
    fn finish_work(&mut self, ticket: u64) {
        let mut gpu = self.0.lock().unwrap();
        gpu.completed = gpu.completed.max(ticket);
    }
}

struct Console {
    bus: Bus,
    processor: CommandProcessor,
    gate: Gate,
    written: u32,
}

impl Console {
    fn ordinary() -> Self {
        let mut console = Self::new();
        console.processor.completion.strict = false;
        let renderer = console.processor.renderer.take().unwrap();
        console.processor.renderer = Some(Box::new(crate::replay::RecordingRenderer::on_request(
            renderer,
            "",
            Default::default(),
        )));
        console
    }

    fn new() -> Self {
        let gate = Gate::default();
        let mut processor = CommandProcessor {
            ring: Some(Ring {
                base: RING,
                size_dwords: RING_DWORDS,
            }),
            renderer: Some(Box::new(gate.clone())),
            ..Default::default()
        };
        processor.completion.strict = true;
        let bus = Bus {
            memory: vec![0; 0x2000],
            registers: Registers::default(),
            writes: Vec::new(),
            pending_page: None,
            delivered: None,
        };
        Self {
            bus,
            processor,
            gate,
            written: 0,
        }
    }

    fn run(&mut self, packets: &[Vec<u32>]) -> Progress {
        for word in packets.concat() {
            self.bus.memory[(RING / 4 + self.written) as usize] = word;
            self.written += 1;
        }
        self.bus.registers.set(CP_RB_WPTR, self.written);
        self.processor.process(&mut self.bus)
    }

    fn complete(&mut self, ticket: u64) -> Progress {
        self.gate.0.lock().unwrap().completed = ticket;
        self.run(&[])
    }

    fn word(&self, address: u32) -> u32 {
        self.bus.memory[address as usize / 4]
    }

    fn submitted(&self) -> u64 {
        self.gate.0.lock().unwrap().submitted
    }
}

fn type3(opcode: u8, payload: &[u32]) -> Vec<u32> {
    let header = 0xC000_0000 | ((payload.len() as u32 - 1) << 16) | (u32::from(opcode) << 8);
    [&[header], payload].concat()
}

fn register(register: u32, value: u32) -> Vec<u32> {
    vec![register, value]
}

fn draw() -> Vec<u32> {
    type3(DRAW_INDX_2, &[0x0003_0088])
}

fn fence(value: u32) -> Vec<u32> {
    type3(EVENT_WRITE_SHD, &[0x8000_0003, FENCE, value])
}

fn sample(address: u32) -> Vec<u32> {
    [
        register(RB_SAMPLE_COUNT_ADDR, address),
        type3(EVENT_WRITE_ZPD, &[0]),
    ]
    .concat()
}

fn wait(address: u32, value: u32) -> Vec<u32> {
    type3(
        WAIT_REG_MEM,
        &[EQUAL_IN_MEMORY, address, value, u32::MAX, 0],
    )
}

#[test]
fn a_fence_without_work_before_it_is_written_at_once() {
    let mut console = Console::new();
    console.run(&[fence(7)]);
    assert_eq!(console.word(FENCE), 7);
}

#[test]
fn a_fence_is_written_when_the_draws_before_it_are_done() {
    let mut console = Console::new();
    console.run(&[draw(), fence(1), draw(), fence(2)]);
    assert_eq!(console.word(FENCE), 0);
    assert!(console.processor.results_pending());
    console.complete(1);
    assert_eq!(console.word(FENCE), 1);
    console.complete(2);
    assert_eq!(console.word(FENCE), 2);
    assert!(!console.processor.results_pending());
}

#[test]
fn the_processors_own_writes_do_not_wait_unless_the_stream_does() {
    let mut console = Console::new();
    console.run(&[draw(), type3(MEM_WRITE, &[SCRATCH, 5])]);
    assert_eq!(console.word(SCRATCH), 5);
    console.run(&[
        register(completion::WAIT_UNTIL, IDLE_CLEAN),
        type3(MEM_WRITE, &[SCRATCH, 6]),
        type3(INTERRUPT, &[1]),
    ]);
    assert_eq!(console.word(SCRATCH), 5);
    assert!(console.processor.take_interrupts().is_empty());
    console.complete(1);
    assert_eq!(console.word(SCRATCH), 6);
    assert_eq!(console.processor.take_interrupts(), [1]);
}

#[test]
fn wait_for_idle_holds_back_what_follows() {
    let mut console = Console::new();
    console.run(&[draw(), type3(WAIT_FOR_IDLE, &[0]), type3(INTERRUPT, &[1])]);
    assert!(console.processor.take_interrupts().is_empty());
    console.complete(1);
    assert_eq!(console.processor.take_interrupts(), [1]);
}

#[test]
fn threaded_interrupt_waits_for_prior_writes_and_is_cancelled_on_failure() {
    for ticket in [1, FAILED_TICKET] {
        let mut console = Console::new();
        console.bus.delivered = Some(Vec::new());
        console.run(&[
            draw(),
            type3(WAIT_FOR_IDLE, &[0]),
            type3(MEM_WRITE, &[SCRATCH, 7]),
            type3(INTERRUPT, &[4]),
        ]);
        assert!(console.bus.delivered.as_ref().unwrap().is_empty());
        console.complete(ticket);
        let delivered = console.bus.delivered.unwrap();
        if ticket == FAILED_TICKET {
            assert!(delivered.is_empty());
            assert_eq!(console.bus.registers.get(CP_INT_STATUS), 0);
        } else {
            assert_eq!(delivered, [(4, 4, 7)]);
        }
        assert!(console.processor.take_interrupts().is_empty());
    }
}

#[test]
fn a_wait_for_the_streams_own_fence_does_not_stop_reading() {
    let mut console = Console::new();
    let progress = console.run(&[
        draw(),
        fence(9),
        wait(FENCE, 9),
        type3(MEM_WRITE, &[SCRATCH, 1]),
        draw(),
    ]);
    assert_eq!(progress, Progress::Idle);
    assert_eq!(console.word(FENCE), 0);
    assert_eq!(console.word(SCRATCH), 0);
    console.complete(1);
    assert_eq!(console.word(FENCE), 9);
    assert_eq!(console.word(SCRATCH), 1);
}

#[test]
fn a_draw_finds_the_held_writes_it_fetches() {
    const VERTICES: u32 = VERTEX_FETCH_CONSTANTS;
    const VERTEX_KIND: u32 = 3;
    let held_write = [
        draw(),
        register(completion::WAIT_UNTIL, IDLE_CLEAN),
        type3(MEM_WRITE, &[SCRATCH, 1]),
    ]
    .concat();
    let two_words = 2 << 2;
    for (address, seen) in [(SCRATCH - 4, 1), (SCRATCH + 4, 0)] {
        let mut console = Console::new();
        console.bus.registers.set(VERTICES, address | VERTEX_KIND);
        console.bus.registers.set(VERTICES + 1, two_words);
        console.run(&[held_write.clone(), draw()]);
        assert_eq!(console.word(SCRATCH), seen);
    }
    let mut console = Console::new();
    let indexed = type3(DRAW_INDX, &[0, 0x0003_0008, SCRATCH, 3]);
    console.run(&[held_write, indexed]);
    assert_eq!(console.word(SCRATCH), 1);
}

#[test]
fn an_answer_from_the_title_is_waited_for_after_its_interrupt() {
    let mut console = Console::new();
    console.bus.registers.set(SCRATCH_UMSK, 1);
    console.bus.registers.set(SCRATCH_ADDR, SCRATCH);
    let progress = console.run(&[
        draw(),
        register(completion::WAIT_UNTIL, IDLE_CLEAN),
        register(SCRATCH_REG0, 4),
        wait(SCRATCH, 4),
        type3(INTERRUPT, &[1]),
        wait(SCRATCH, 0),
    ]);
    // Stopped until the title's handler clears the word: the work goes to the GPU now
    assert_eq!(progress, Progress::Waiting);
    assert_eq!(console.submitted(), 1);
    assert_eq!(console.word(SCRATCH), 0);
    assert_eq!(console.complete(1), Progress::Waiting);
    assert_eq!(console.word(SCRATCH), 4);
    assert_eq!(console.processor.take_interrupts(), [1]);
    console.bus.memory[SCRATCH as usize / 4] = 0;
    assert_eq!(console.run(&[]), Progress::Idle);
}

#[test]
fn an_idle_gpu_starts_the_fenced_batch_before_later_draws() {
    let mut console = Console::new();
    console.run(&[draw(), fence(7), draw()]);
    assert_eq!(console.gate.0.lock().unwrap().submitted_before_draw, 1);
    assert_eq!(console.word(FENCE), 0);
    console.complete(1);
    assert_eq!(console.word(FENCE), 7);
}

#[test]
fn work_a_fence_waits_for_is_sent_when_the_gpu_has_nothing_else() {
    let mut console = Console::new();
    console.gate.0.lock().unwrap().busy = true;
    console.run(&[draw(), fence(1)]);
    assert_eq!(console.submitted(), 0);
    console.gate.0.lock().unwrap().busy = false;
    console.run(&[]);
    assert_eq!(console.submitted(), 1);
}

#[test]
fn the_processor_reads_its_own_held_writes() {
    let mut console = Console::new();
    console.run(&[
        draw(),
        register(completion::WAIT_UNTIL, IDLE_CLEAN),
        type3(MEM_WRITE, &[SCRATCH, 0x55]),
        type3(
            COND_WRITE,
            &[
                EQUAL_IN_MEMORY | COND_WRITE_MEMORY,
                SCRATCH,
                0x55,
                u32::MAX,
                FENCE,
                3,
            ],
        ),
    ]);
    assert_eq!(console.word(FENCE), 3);
}

#[test]
fn ordinary_fences_do_not_wait_for_other_work() {
    let mut console = Console::new();
    console.processor.completion.strict = false;
    console.run(&[
        draw(),
        fence(1),
        type3(WAIT_FOR_IDLE, &[0]),
        type3(INTERRUPT, &[1]),
    ]);
    assert_eq!(console.word(FENCE), 1);
    assert_eq!(console.processor.take_interrupts(), [1]);
}

#[test]
fn ordinary_fences_publish_exports_before_signalling_even_through_the_recorder() {
    let mut console = Console::ordinary();
    console.gate.0.lock().unwrap().export_at = 1;
    console.run(&[
        draw(),
        fence(7),
        type3(WAIT_FOR_IDLE, &[0]),
        type3(MEM_WRITE, &[SCRATCH, 9]),
        type3(INTERRUPT, &[1]),
        draw(),
    ]);
    assert_eq!(console.submitted(), 1);
    assert!(console.bus.writes.is_empty());
    assert!(console.processor.take_interrupts().is_empty());
    console.complete(1);
    assert_eq!(console.bus.writes, [EXPORT, FENCE, SCRATCH]);
    assert_eq!(console.processor.take_interrupts(), [1]);
    console.run(&[fence(8)]);
    assert_eq!(console.word(FENCE), 8, "the second draw has no export");
}

#[test]
fn each_sample_result_precedes_its_own_fence() {
    let mut console = Console::ordinary();
    console.run(&[sample(QUERY), fence(7), sample(QUERY + 32), fence(8)]);
    assert!(console.bus.writes.is_empty());
    console.complete(1);
    assert_eq!(console.bus.writes, [PASSED, FENCE]);
    assert_eq!(console.word(FENCE), 7);
    console.complete(2);
    assert_eq!(console.bus.writes, [PASSED, FENCE, PASSED + 32, FENCE]);
    assert_eq!(console.word(FENCE), 8);
    console.run(&[draw(), fence(9)]);
    assert_eq!(console.word(FENCE), 9);
    assert_eq!(console.submitted(), 2, "private work stays queued");
}

#[test]
fn a_wait_for_a_query_fence_orders_later_effects_and_submits_even_on_a_busy_gpu() {
    let mut console = Console::ordinary();
    console.gate.0.lock().unwrap().busy = true;
    let progress = console.run(&[
        sample(QUERY),
        fence(7),
        wait(FENCE, 7),
        type3(WAIT_FOR_IDLE, &[0]),
        type3(MEM_WRITE, &[SCRATCH, 9]),
        type3(INTERRUPT, &[1]),
        wait(EXPORT, 1),
    ]);
    assert_eq!(progress, Progress::Waiting);
    assert_eq!(console.submitted(), 1);
    assert!(console.bus.writes.is_empty());
    assert!(console.processor.take_interrupts().is_empty());
    console.complete(1);
    assert_eq!(console.bus.writes, [PASSED, FENCE, SCRATCH]);
    assert_eq!(console.processor.take_interrupts(), [1]);
}

#[test]
fn a_query_fence_wait_makes_the_result_readable_by_the_processor() {
    let mut console = Console::ordinary();
    console.run(&[
        sample(QUERY),
        fence(7),
        wait(FENCE, 7),
        type3(
            COND_WRITE,
            &[
                EQUAL_IN_MEMORY | COND_WRITE_MEMORY,
                PASSED,
                1,
                u32::MAX,
                SCRATCH,
                9,
            ],
        ),
    ]);
    assert_eq!(console.word(SCRATCH), 9);
}

#[test]
fn a_draw_reads_a_waited_counter_in_a_pitched_texture() {
    const BASE: u32 = 0x2000;
    const PITCH: u32 = 256;
    let rgba = [
        2 | ((PITCH / 32) << 22),
        BASE | 6,
        31 | (31 << 13),
        0,
        0,
        1 << 9,
    ];
    for (query, expected) in [(BASE + 16 * PITCH * 4, 1), (BASE - 32, 0)] {
        let mut console = Console::ordinary();
        console
            .bus
            .registers
            .set_run(VERTEX_FETCH_CONSTANTS, &rgba, false);
        console.run(&[sample(query), fence(7), wait(FENCE, 7), draw()]);
        assert_eq!(console.word(query + 16), expected);
    }
}

#[test]
fn a_draw_waits_for_the_second_aligned_bc_mip() {
    const MIPS: u32 = 0x2000;
    // BC3 128x128. Level 1 (64x64) occupies a full 32x32 block tile.
    let query = MIPS + 32 * 32 * 16;
    let mut words = [
        2 | (4 << 22) | (1 << 31),
        0x10000 | crate::compressed::FORMAT_DXT4_5,
        127 | (127 << 13),
        0,
        7 << 6,
        MIPS | (1 << 9) | (1 << 11),
    ];
    // A shader can override the descriptor's base-only filter.
    for filter in [1, 2] {
        let mut console = Console::ordinary();
        words[3] = filter << 23;
        console
            .bus
            .registers
            .set_run(VERTEX_FETCH_CONSTANTS, &words, false);
        console.run(&[sample(query), fence(7), wait(FENCE, 7), draw()]);
        assert_eq!(console.word(query + 16), 1);
    }
}

#[test]
fn a_draw_reads_a_waited_counter_in_the_last_page_aligned_cube_face() {
    const BASE: u32 = 0x2000;
    let cube = [
        2 | (1 << 22),
        BASE | crate::texture::FORMAT_8,
        31 | (31 << 13),
        0,
        0,
        3 << 9,
    ];
    let mut console = Console::ordinary();
    console
        .bus
        .registers
        .set_run(VERTEX_FETCH_CONSTANTS, &cube, false);
    let query = BASE + 5 * 4096;
    console.run(&[sample(query), fence(7), wait(FENCE, 7), draw()]);
    assert_eq!(console.word(query + 16), 1);
}

#[test]
fn a_counter_block_crossing_the_end_of_ram_writes_whole_words_at_zero() {
    // Passed is the third 8-byte entry. Each word is a new physical address.
    let mut console = Console::ordinary();
    let query = PHYSICAL_MASK + 1 - 16;
    console.run(&[
        sample(query),
        fence(7),
        wait(FENCE, 7),
        type3(SET_SHADER_CONSTANTS, &[16, 0x10, 1]),
    ]);
    assert!(
        console.bus.writes.is_empty(),
        "the first word past the block can proceed"
    );
    console.run(&[type3(SET_SHADER_CONSTANTS, &[0, 0x11, 1])]);
    assert_eq!(console.bus.registers.get(0x4011), 1);
    assert_eq!(console.bus.writes, [0, FENCE]);
}

#[test]
fn held_words_overlap_wrapped_reads_and_writes() {
    let last = PHYSICAL_MASK - 3;
    let words = completion::Effect::Words {
        address: last,
        words: vec![1, 2],
    };
    assert_eq!(words.word_at(0), Some(2));
    assert!(words.overlaps(0, 4));
    assert!(!words.overlaps(4, 4));
    assert!(!words.overlaps(0, 0));
    let fence = completion::Effect::Fence {
        address: 0,
        value: 7,
    };
    assert!(fence.overlaps(last, 8));
    assert!(!fence.overlaps(last, 4));
}

#[test]
fn packet_writes_and_approximate_counters_wrap_each_word_address() {
    #[derive(Default)]
    struct Log {
        registers: Registers,
        writes: Vec<(u32, u32)>,
    }
    impl GpuBus for Log {
        fn registers(&mut self) -> &mut Registers {
            &mut self.registers
        }
        fn read_physical(&mut self, _: u32) -> u32 {
            unreachable!()
        }
        fn write_physical(&mut self, address: u32, value: u32) {
            self.writes.push((address, value));
        }
    }

    let mut processor = CommandProcessor::default();
    let mut bus = Log::default();
    let last = PHYSICAL_MASK - 3;
    processor.execute_type3(&mut bus, MEM_WRITE, 0, &[last, 1, 2]);
    assert_eq!(bus.writes, [(last, 1), (0, 2)]);

    bus.writes.clear();
    bus.registers.set(RB_SAMPLE_COUNT_ADDR, last);
    processor.statistics.draws = 1;
    processor.execute_type3(&mut bus, EVENT_WRITE_ZPD, 0, &[0]);
    let count = SAMPLES_PER_DRAW.swap_bytes();
    assert_eq!(
        bus.writes,
        [
            (last, count),
            (0, 0),
            (4, count),
            (8, 0),
            (12, count),
            (16, 0),
            (20, count),
            (24, 0)
        ]
    );
}

#[test]
fn scratch_mirror_wraps_after_adding_the_register_offset() {
    for base in [PHYSICAL_MASK - 3, u32::MAX - 3] {
        let mut console = Console::ordinary();
        console.bus.registers.set(SCRATCH_ADDR, base);
        console.bus.registers.set(SCRATCH_UMSK, 1 << 2);
        console.run(&[register(SCRATCH_REG0 + 2, 7)]);
        assert_eq!(console.word(4), 7);
    }
}

#[test]
fn immediate_queries_and_unfenced_counts_do_not_force_a_submission() {
    let mut console = Console::ordinary();
    console.gate.0.lock().unwrap().immediate = true;
    console.run(&[sample(QUERY), fence(7)]);
    assert_eq!(console.bus.writes, [PASSED, FENCE]);
    console.gate.0.lock().unwrap().immediate = false;
    console.run(&[
        sample(QUERY),
        type3(WAIT_FOR_IDLE, &[0]),
        type3(INTERRUPT, &[1]),
    ]);
    assert_eq!(console.processor.take_interrupts(), [1]);
    assert_eq!(console.submitted(), 0);
}

#[test]
fn a_terminal_failure_cancels_the_query_fence_while_waiting() {
    let mut console = Console::ordinary();
    assert_eq!(
        console.run(&[sample(QUERY), fence(7), wait(EXPORT, 1)]),
        Progress::Waiting
    );
    assert!(console.processor.results_pending());
    console.bus.memory[EXPORT as usize / 4] = 1;
    let stopped = console.processor.read_pointer;
    console.complete(FAILED_TICKET);
    assert_eq!(console.processor.read_pointer, stopped);
    assert!(!console.processor.results_pending());
    assert!(console.bus.writes.is_empty());
}

#[test]
fn a_failed_readback_cannot_satisfy_a_wait_with_the_old_word() {
    let mut console = Console::new();
    console.bus.pending_page = Some(FENCE & !0xFFF);
    assert_eq!(console.run(&[wait(FENCE, 0)]), Progress::Waiting);
    assert_eq!(console.processor.statistics.wait_checks, 0);
    assert_eq!(console.processor.statistics.wait_blocked, 0);
}

#[test]
fn a_failed_readback_stops_the_packet_and_the_ring() {
    let old = register(SCRATCH_REG0, 7);
    for packet in [
        type3(INDIRECT_BUFFER, &[QUERY, old.len() as u32]),
        type3(
            COND_WRITE,
            &[EQUAL_IN_MEMORY, FENCE, 0, u32::MAX, SCRATCH_REG0, 7],
        ),
        type3(SET_SHADER_CONSTANTS, &[QUERY, 0, 1]),
        type3(IM_LOAD, &[QUERY | SHADER_VERTEX, 1]),
        type3(EVENT_WRITE_EXT, &[0, QUERY]),
        type3(EVENT_WRITE_ZPD, &[0]),
    ] {
        let mut console = Console::new();
        console.bus.registers.set(RB_SAMPLE_COUNT_ADDR, QUERY);
        console.processor.read_pointer_writeback = Some(SCRATCH);
        let start = QUERY as usize / 4;
        console.bus.memory[start..start + old.len()].copy_from_slice(&old);
        console.bus.pending_page = Some(QUERY & !0xFFF);
        console.run(&[packet, draw()]);
        assert_eq!(console.bus.registers.get(SCRATCH_REG0), 0);
        assert_eq!(console.bus.registers.get(CONSTANT_BASES[0]), 0);
        assert!(console.processor.vertex_shader.is_empty());
        assert!(console.bus.writes.is_empty());
        assert_eq!(console.gate.0.lock().unwrap().recorded, 0);
        assert_eq!(console.processor.read_pointer, 0);

        console.bus.pending_page = None;
        console.run(&[register(SCRATCH_REG0, 8)]);
        assert_eq!(console.bus.registers.get(SCRATCH_REG0), 0);
        assert_eq!(console.gate.0.lock().unwrap().recorded, 0);
    }
}

#[test]
fn a_failed_mirror_stops_the_register_run() {
    let next = SCRATCH_REG0 + 1;
    for header in [
        (1 << COUNT_SHIFT) | SCRATCH_REG0,
        (TYPE1 << TYPE_SHIFT) | (next << TYPE1_SECOND_SHIFT) | SCRATCH_REG0,
    ] {
        let mut console = Console::new();
        console.bus.registers.set(SCRATCH_ADDR, SCRATCH);
        console.bus.registers.set(SCRATCH_UMSK, 1);
        console.bus.pending_page = Some(SCRATCH & !0xFFF);
        console.run(&[vec![header, 7, 8]]);
        assert_eq!(console.bus.registers.get(next), 0);
    }
}

#[test]
fn a_failed_settle_stops_the_draw_that_needed_the_export() {
    let mut console = Console::ordinary();
    console.gate.0.lock().unwrap().export_at = 1;
    console.run(&[draw(), type3(WAIT_FOR_IDLE, &[0])]);
    console.gate.0.lock().unwrap().completed = FAILED_TICKET;
    console.run(&[type3(DRAW_INDX, &[0, 0x0003_0008, EXPORT, 3]), draw()]);
    assert_eq!(console.gate.0.lock().unwrap().recorded, 1);
}

#[test]
fn a_failed_fence_readback_cancels_publication() {
    check_failed_readback(fence(7), FENCE & !0xFFF);
}

#[test]
fn a_failed_readback_on_the_last_page_cancels_the_whole_packet() {
    check_failed_readback(type3(MEM_WRITE, &[0x2FFC, 1, 2]), 0x3000);
}

fn check_failed_readback(packet: Vec<u32>, page: u32) {
    for held in [false, true] {
        let mut console = Console::new();
        // Gate leaves the page protected even after its work completes.
        console.bus.pending_page = Some(page);
        if held {
            console.run(&[draw(), type3(WAIT_FOR_IDLE, &[0])]);
        }
        console.run(&[
            packet.clone(),
            type3(MEM_WRITE, &[0x4000, 3]),
            type3(INTERRUPT, &[1]),
        ]);
        if held {
            assert!(console.processor.results_pending());
            console.complete(1);
        }
        assert!(!console.processor.results_pending());
        assert!(console.bus.writes.is_empty());
        assert!(console.processor.take_interrupts().is_empty());
        assert_eq!(console.bus.registers.get(CP_INT_STATUS), 0);

        console.bus.pending_page = None;
        console.run(&[
            fence(8),
            type3(MEM_WRITE, &[SCRATCH, 4]),
            type3(INTERRUPT, &[2]),
        ]);
        assert!(console.bus.writes.is_empty());
        assert!(console.processor.take_interrupts().is_empty());
    }
}

#[test]
fn an_external_wait_submits_the_export_and_a_terminal_failure_cancels_the_fence() {
    let mut console = Console::new();
    console.processor.completion.strict = false;
    {
        let mut gpu = console.gate.0.lock().unwrap();
        gpu.export_at = 1;
        gpu.busy = true;
    }
    let progress = console.run(&[draw(), fence(7), wait(SCRATCH, 1)]);
    assert_eq!(progress, Progress::Waiting);
    assert_eq!(console.submitted(), 1);
    assert!(console.processor.results_pending());
    console.complete(FAILED_TICKET);
    assert!(!console.processor.results_pending());
    console.bus.memory[SCRATCH as usize / 4] = 1;
    console.run(&[
        fence(8),
        type3(MEM_WRITE, &[SCRATCH, 2]),
        type3(INTERRUPT, &[1]),
    ]);
    assert!(console.bus.writes.is_empty());
    assert!(console.processor.take_interrupts().is_empty());
}

#[test]
fn a_memory_read_after_a_wait_observes_exports_outside_the_fence_word() {
    for strict in [false, true] {
        let mut console = Console::new();
        console.processor.completion.strict = strict;
        console.gate.0.lock().unwrap().export_at = 1;
        console.run(&[
            draw(),
            type3(WAIT_FOR_IDLE, &[0]),
            type3(
                COND_WRITE,
                &[
                    EQUAL_IN_MEMORY | COND_WRITE_MEMORY,
                    EXPORT,
                    42,
                    u32::MAX,
                    SCRATCH,
                    9,
                ],
            ),
        ]);
        assert_eq!(console.word(SCRATCH), 9);
    }
}

#[test]
fn a_wait_on_an_export_fence_can_read_on_until_the_first_fetch() {
    let mut console = Console::new();
    console.processor.completion.strict = false;
    console.gate.0.lock().unwrap().export_at = 1;
    assert_eq!(
        console.run(&[draw(), fence(7), wait(FENCE, 7), draw()]),
        Progress::Idle
    );
    assert!(console.bus.writes.is_empty());
    console.run(&[type3(DRAW_INDX, &[0, 0x0003_0008, EXPORT, 3])]);
    assert_eq!(console.bus.writes, [EXPORT, FENCE]);
}

#[test]
fn draw_after_wait_reads_fence_as_vertex_data() {
    let mut console = Console::new();
    console.bus.registers.set(VERTEX_FETCH_CONSTANTS, FENCE | 3);
    console
        .bus
        .registers
        .set(VERTEX_FETCH_CONSTANTS + 1, 2 << 2);
    console.run(&[draw(), fence(9), wait(FENCE, 9), draw()]);
    assert_eq!(console.word(FENCE), 9);
}
