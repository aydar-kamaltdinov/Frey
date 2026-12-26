// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use std::sync::{Arc, Mutex};

use super::super::*;
use crate::renderer::{Draw, Renderer};

const RING: u32 = 0x1000;
const RING_DWORDS: u32 = 64;
const FENCE: u32 = 0x100;
const SCRATCH: u32 = 0x200;
const EQUAL_IN_MEMORY: u32 = 3 | WAIT_MEMORY_SPACE;
const IDLE_CLEAN: u32 = 0x20000;

struct Bus {
    memory: Vec<u32>,
    registers: Registers,
}

impl GpuBus for Bus {
    fn read_physical(&mut self, address: u32) -> u32 {
        self.memory[address as usize / 4]
    }
    fn write_physical(&mut self, address: u32, value: u32) {
        self.memory[address as usize / 4] = value;
    }
    fn registers(&mut self) -> &mut Registers {
        &mut self.registers
    }
}

/// Every draw is one piece of work, done when the test says so
#[derive(Default)]
struct Gpu {
    recorded: u64,
    submitted: u64,
    submitted_before_draw: u64,
    completed: u64,
    busy: bool,
}

#[derive(Default, Clone)]
struct Gate(Arc<Mutex<Gpu>>);

impl Renderer for Gate {
    fn draw(&mut self, _: &mut dyn GpuBus, _: &Draw) -> Result<(), String> {
        let mut gpu = self.0.lock().unwrap();
        gpu.submitted_before_draw = gpu.submitted;
        gpu.recorded += 1;
        Ok(())
    }
    fn work_recorded(&self) -> u64 {
        self.0.lock().unwrap().recorded
    }
    fn complete_work(&mut self, _: &mut dyn GpuBus) -> u64 {
        self.0.lock().unwrap().completed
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
        processor.completion.ordered = true;
        let bus = Bus {
            memory: vec![0; 0x2000],
            registers: Registers::default(),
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
fn switched_off_every_effect_is_seen_at_once() {
    let mut console = Console::new();
    console.processor.completion.ordered = false;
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
fn draw_after_wait_reads_fence_as_vertex_data() {
    let mut console = Console::new();
    console.bus.registers.set(VERTEX_FETCH_CONSTANTS, FENCE | 3);
    console.bus.registers.set(VERTEX_FETCH_CONSTANTS + 1, 2 << 2);
    console.run(&[draw(), fence(9), wait(FENCE, 9), draw()]);
    assert_eq!(console.word(FENCE), 9);
}
