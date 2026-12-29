// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Exercise graphics interrupts through PM4, the guest dispatch stub and the real
//! worker pool. The guest's PCR and the worker actually running it must agree.

use std::time::Duration;

use frey_cpu::memory::Memory;
use frey_gpu::bus::GpuBus;
use frey_gpu::pm4::opcodes::XE_INTERRUPT;
use frey_gpu::registers::{DISPLAY_INTERRUPT_STATUS, DISPLAY_VBLANK_PENDING};

use super::super::{DISPATCH_LEVEL, WORKER_ID};
use crate::hle::{Call, Failure, Outcome};
use crate::kernel::layout::pcr;
use crate::loader::{BLR, SC};
use crate::system::audit_deep::{add_test_import, import_test_system};
use crate::system::{AfterCall, Stop, System};

const CALLBACK: u32 = 0x2000;
const RING: u32 = 0x10000;
const PACKET: u32 = 0xc000_0000 | ((XE_INTERRUPT as u32) << 8);
const LIMIT: Duration = Duration::from_secs(5);

fn observe(call: &mut Call) -> Result<Outcome, Failure> {
    let worker = WORKER_ID.get().unwrap();
    let cpu = call
        .memory
        .read_u8(call.state.gpr[13] as u32 + pcr::PROCESSOR_NUMBER)?;
    let status = call.memory.gpu_registers.get(DISPLAY_INTERRUPT_STATUS);
    let vblank = status & DISPLAY_VBLANK_PENDING != 0;
    let (source, context) = (call.argument_u32(0), call.argument_u32(1));
    call.kernel.log.push(format!(
        "irq {source} {context} cpu {cpu} worker {worker} vblank {vblank}"
    ));
    Ok(Outcome::Return(0))
}

fn calls(system: &System) -> Vec<&str> {
    system
        .kernel
        .log
        .iter()
        .map(String::as_str)
        .filter(|s| s.starts_with("irq "))
        .collect()
}

fn register(system: &mut System, site: u32, callback: u32, context: u64) {
    let mut state = (*system.kernel.scheduler.threads[0].state).clone();
    state.gpr[3] = callback.into();
    state.gpr[4] = context;
    assert!(matches!(
        system.call_import(0, &mut state, site),
        AfterCall::Continue
    ));
}

fn dispatcher() -> (System, u32) {
    let (mut system, _) = import_test_system();
    system.memory.map(CALLBACK, 4096).unwrap();
    system.memory.write_u32(CALLBACK, SC).unwrap();
    system.memory.write_u32(CALLBACK + 4, BLR).unwrap();
    system.kernel.internal_calls.insert(CALLBACK, observe);
    let site = add_test_import(&mut system, "VdSetGraphicsInterruptCallback");
    register(&mut system, site, CALLBACK, 17);
    system.kernel.graphics.next_vblank = u64::MAX;
    (system, site)
}

fn turn(system: &mut System) {
    let (stop, steps) = system.run_workers(1, LIMIT);
    assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
    assert_ne!(steps, 0);
}

fn park_dispatcher(system: &mut System) {
    system.kernel.scheduler.threads[0].suspend_count = 1;
    turn(system);
    assert!(!system.kernel.scheduler.threads[1].runnable());
}

fn prepare_ring(system: &mut System, words: &[u32]) {
    system.kernel.graphics.processor().set_ring(RING, 64);
    for (i, &word) in words.iter().enumerate() {
        system.memory.write_physical(RING + 4 * i as u32, word);
    }
}

#[test]
fn a_dispatcher_subscription_only_requests_a_check_for_an_existing_signal() {
    use crate::kernel::objects;

    for signalled in [false, true] {
        let (mut system, _) = dispatcher();
        let event = system.kernel.graphics.interrupt_event;
        let stub = system.kernel.graphics.interrupt_stub;
        let mut state = (*system.kernel.scheduler.threads[1].state).clone();
        let now = system.kernel.clock.system_time();
        system.checked_waits(now);
        system.wake_pending = false;
        if signalled {
            objects::set_signal_state(&mut system.memory, event, 1).unwrap();
        }
        assert!(matches!(
            system.call_import(1, &mut state, stub),
            AfterCall::EndQuantum(_)
        ));
        assert_eq!(system.wake_pending, signalled);
        // A ready main thread would otherwise postpone the check until the next tick.
        assert!(system.pick_serial(now).unwrap().is_some());
        assert_eq!(system.kernel.scheduler.threads[1].runnable(), signalled);
        assert_eq!(objects::signal_state(&mut system.memory, event).unwrap(), 0);
    }
}

#[test]
fn a_queued_graphics_interrupt_only_signals_a_waiting_stub_once() {
    use crate::kernel::objects;

    let (mut system, _) = dispatcher();
    park_dispatcher(&mut system);
    let event = system.kernel.graphics.interrupt_event;
    prepare_ring(&mut system, &[PACKET, 1, PACKET, 1]);
    system.memory.registers().publish_ring_pointer(2);
    assert_eq!(system.poll_graphics(0).unwrap(), Some(event));
    // A second service before the scheduler consumes the signal.
    assert_eq!(system.poll_graphics(0).unwrap(), None);
    system.kernel.scheduler.wake(&mut system.memory, 0).unwrap();
    assert!(system.kernel.scheduler.threads[1].runnable());
    // Another packet arrives while the first is still queued. The
    // dispatcher has consumed its signal and will see both packets.
    system.memory.registers().publish_ring_pointer(4);
    assert_eq!(system.poll_graphics(0).unwrap(), None);
    assert_eq!(system.kernel.graphics.pending.len(), 2);
    assert_eq!(objects::signal_state(&mut system.memory, event).unwrap(), 0);
    turn(&mut system);
    assert_eq!(system.kernel.graphics.delivered, [0, 2]);
    assert!(!system.kernel.scheduler.threads[1].runnable());
}

#[test]
fn a_suspended_dispatcher_drains_both_interrupts_on_resume() {
    let (mut system, _) = dispatcher();
    let suspend = add_test_import(&mut system, "KeSuspendThread");
    let resume = add_test_import(&mut system, "KeResumeThread");
    let kthread = system.kernel.scheduler.threads[1].block.kthread;
    let mut state = (*system.kernel.scheduler.threads[0].state).clone();
    park_dispatcher(&mut system);
    state.gpr[3] = kthread.into();
    assert!(matches!(
        system.call_import(0, &mut state, suspend),
        AfterCall::Continue
    ));
    assert_eq!(system.kernel.scheduler.threads[1].suspend_count, 1);
    prepare_ring(&mut system, &[PACKET, 1, PACKET, 1]);
    system.memory.registers().publish_ring_pointer(2);
    system.service_graphics(0).unwrap();
    system.kernel.scheduler.wake(&mut system.memory, 0).unwrap();
    assert!(!system.kernel.scheduler.threads[1].runnable());
    system.memory.registers().publish_ring_pointer(4);
    assert_eq!(system.poll_graphics(0).unwrap(), None);
    assert_eq!(system.kernel.graphics.pending.len(), 2);
    state.gpr[3] = kthread.into();
    assert!(matches!(
        system.call_import(0, &mut state, resume),
        AfterCall::Continue
    ));
    assert!(system.kernel.scheduler.threads[1].runnable());
    turn(&mut system);
    assert_eq!(system.kernel.graphics.delivered, [0, 2]);
    assert!(system.kernel.graphics.pending.is_empty());
}

#[test]
fn an_irq_wakes_its_stub_without_postponing_an_unrelated_wait() {
    use super::super::idle::Idle;
    use crate::kernel::objects::{self, ObjectType};

    let (mut system, _) = dispatcher();
    park_dispatcher(&mut system);
    // A direct guest store to another object must still be noticed on
    // the original full pass. The interrupt has its own subscription.
    let object = CALLBACK + 0x100;
    objects::initialize(
        &mut system.memory,
        object,
        ObjectType::SynchronizationEvent,
        0,
    )
    .unwrap();
    let scheduler = &mut system.kernel.scheduler;
    scheduler.threads[0].suspend_count = 0;
    let wait = scheduler.wait_for_signal(object);
    scheduler.park(0, wait);
    objects::set_signal_state(&mut system.memory, object, 1).unwrap();
    let now = system.kernel.clock.system_time();
    system.wake_pending = false;
    system.checked_waits(now);
    let due = system.next_wait_check;
    let mut idle = Idle::for_run(&system);
    prepare_ring(&mut system, &[PACKET, 1]);
    system.memory.registers().publish_ring_pointer(2);
    let ready = system.service_at(now + 1, true, &mut idle).unwrap();
    assert_eq!(ready.wake, 1);
    assert!(system.kernel.scheduler.threads[1].runnable());
    assert!(!system.kernel.scheduler.threads[0].runnable());
    assert_eq!(system.next_wait_check, due);
    system.service_at(due, true, &mut idle).unwrap();
    assert!(system.kernel.scheduler.threads[0].runnable());
}

#[test]
fn graphics_interrupts_run_on_the_addressed_workers_in_order() {
    let (mut system, site) = dispatcher();
    park_dispatcher(&mut system);
    register(&mut system, site, 0, 0);
    // Two addressed processors, then the default target and a vblank on
    // the processor that registered the callback.
    let words = [PACKET, (1 << 1) | (1 << 4), PACKET, 0];
    prepare_ring(&mut system, &words);
    system
        .memory
        .registers()
        .publish_ring_pointer(words.len() as u32);
    system.service_graphics(0).unwrap();
    // A queued packet must not repeatedly wake an unregistered handler.
    system.kernel.scheduler.wake(&mut system.memory, 0).unwrap();
    assert!(!system.kernel.scheduler.threads[1].runnable());
    register(&mut system, site, CALLBACK, 42);
    system.kernel.graphics.next_vblank = 0;
    system.service_graphics(0).unwrap();
    system.kernel.graphics.next_vblank = u64::MAX;
    for _ in 0..8 {
        turn(&mut system);
        if !system.kernel.scheduler.threads[1].runnable() {
            break;
        }
    }
    assert_eq!(
        calls(&system),
        [
            "irq 1 42 cpu 1 worker 1 vblank false",
            "irq 1 42 cpu 4 worker 4 vblank false",
            "irq 1 42 cpu 0 worker 0 vblank false",
            "irq 0 42 cpu 0 worker 0 vblank true",
        ]
    );
    assert_eq!(system.kernel.graphics.delivered, [1, 3]);
    assert!(system.kernel.graphics.pending.is_empty());
    assert!(!system.kernel.scheduler.threads[1].runnable());
}

#[test]
fn graphics_interrupt_migration_readies_the_target_without_lock_backoff() {
    let (mut system, _) = dispatcher();
    park_dispatcher(&mut system);
    let target = 2;
    prepare_ring(&mut system, &[PACKET, 1 << target]);
    system.memory.registers().publish_ring_pointer(2);
    system.service_graphics(0).unwrap();

    // Stop immediately after the dispatch SC gives up the original worker.
    turn(&mut system);
    let scheduler = &system.kernel.scheduler;
    let dispatcher = &scheduler.threads[1];
    assert_eq!(dispatcher.processor(), target);
    assert_eq!(
        system
            .kernel
            .graphics
            .interrupt_worker
            .load(std::sync::atomic::Ordering::Relaxed) as u32,
        target
    );
    assert_eq!(system.kernel.graphics.interrupt_processor, 0);
    assert_eq!(dispatcher.state.pc, system.kernel.graphics.interrupt_stub);
    assert_eq!(dispatcher.backoff_until, 0);
    assert_eq!(scheduler.sync_stats.retry_turns, 0);
    let ready = system.ready_workers(system.kernel.clock.system_time(), &Default::default());
    assert_eq!(ready.wake, 1 << target);
    assert_eq!(system.kernel.graphics.pending.len(), 1);
    assert!(calls(&system).is_empty());

    turn(&mut system);
    assert_eq!(calls(&system), ["irq 1 17 cpu 2 worker 2 vblank false"]);
    assert!(system.kernel.graphics.pending.is_empty());
}

#[test]
fn graphics_interrupt_wakes_a_dispatcher_parked_on_another_worker() {
    let (mut system, _) = dispatcher();
    park_dispatcher(&mut system);
    prepare_ring(&mut system, &[PACKET, 1 << 4, PACKET, 1 << 1]);
    system.start_gpu_thread();
    for (tail, processor) in [(2, 4), (4, 1)] {
        // On the second packet wake the dispatcher on 4 even though the
        // callback was registered on 0 and must now run on 1.
        let wake = system.workers.wake.clone();
        let mut registers = system.memory.gpu_registers.clone();
        let gpu = system.memory.gpu_kick.clone().unwrap();
        let publish = std::thread::spawn(move || {
            wake.wait_until_all_idle();
            registers.publish_ring_pointer(tail);
            gpu.unpark();
        });
        // A single run covers the wake, a one-instruction migration and delivery.
        let (stop, _) = system.run_workers(2, LIMIT);
        publish.join().unwrap();
        assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
        assert_eq!(system.kernel.graphics.interrupt_processor, 0);
        let dispatcher = &system.kernel.scheduler.threads[1];
        assert_eq!(dispatcher.processor(), processor);
        assert_eq!(
            system
                .kernel
                .graphics
                .interrupt_worker
                .load(std::sync::atomic::Ordering::Relaxed) as u32,
            processor
        );
        assert!(!dispatcher.runnable());
    }
    assert_eq!(
        calls(&system),
        [
            "irq 1 17 cpu 4 worker 4 vblank false",
            "irq 1 17 cpu 1 worker 1 vblank false",
        ]
    );
}

#[test]
fn interrupt_handler_runs_while_a_later_draw_holds_the_processor() {
    use frey_gpu::pm4::opcodes::DRAW_INDX_2;
    use frey_gpu::registers::CP_INT_STATUS;
    use frey_gpu::renderer::{Draw, Renderer};
    use std::sync::mpsc;

    struct BlockDraw {
        entered: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
    }

    impl Renderer for BlockDraw {
        fn draw(&mut self, _: &mut dyn GpuBus, _: &Draw) -> Result<(), String> {
            self.entered.send(()).unwrap();
            let _ = self.release.recv_timeout(LIMIT);
            Ok(())
        }
    }

    let (mut system, _) = dispatcher();
    park_dispatcher(&mut system);
    let (entered, drawing) = mpsc::channel();
    let (resume, release) = mpsc::channel();
    system.attach_renderer(Box::new(BlockDraw { entered, release }));
    let words = [
        PACKET,
        1 << 2,
        0xc000_0000 | (u32::from(DRAW_INDX_2) << 8),
        0x0001_0081,
    ];
    prepare_ring(&mut system, &words);
    system
        .memory
        .registers()
        .publish_ring_pointer(words.len() as u32);
    system.start_gpu_thread();
    drawing.recv_timeout(LIMIT).unwrap();
    assert_eq!(system.memory.gpu_registers.get(CP_INT_STATUS), 1 << 2);
    let gpu = system.kernel.graphics.gpu_thread.as_ref().unwrap();
    assert!(gpu.has_interrupts());

    // The guest stub must be able to migrate, run the callback and park again
    // without taking the command processor lock still held by the renderer.
    let (stop, _) = system.run_workers(2, LIMIT);
    assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
    assert_eq!(calls(&system), ["irq 1 17 cpu 2 worker 2 vblank false"]);
    assert!(system.kernel.graphics.try_processor().is_none());
    resume.send(()).unwrap();
    // Synchronize with the end of the round and check for duplicate delivery.
    assert!(system
        .kernel
        .graphics
        .processor()
        .take_interrupts()
        .is_empty());
    let gpu = system.kernel.graphics.gpu_thread.as_ref().unwrap();
    assert!(gpu.take_interrupts().is_empty());
}

#[test]
fn graphics_interrupt_waits_for_the_target_to_lower_irql() {
    const RESUME: u32 = CALLBACK + 8;
    const LOWER: u32 = RESUME + 4;
    let (mut system, _) = dispatcher();
    system.memory.write_u32(RESUME, SC).unwrap();
    system.memory.write_u32(LOWER, SC).unwrap();
    system.kernel.graphics.next_vblank = 0;
    system.service_graphics(0).unwrap();
    system.kernel.graphics.next_vblank = u64::MAX;

    // Make the higher-priority handler ready during the title's quantum.
    // Yield at dispatch level must still reach LOWER before switching threads.
    system.kernel.scheduler.threads[1].suspend_count = 1;
    let title = &mut system.kernel.scheduler.threads[0];
    title.state.pc = RESUME;
    let irql = title.block.pcr + pcr::CURRENT_IRQL;
    system.memory.write_u8(irql, DISPATCH_LEVEL).unwrap();
    system.kernel.internal_calls.insert(RESUME, |call| {
        call.kernel.scheduler.threads[1].suspend_count = 0;
        Ok(Outcome::Yield(0))
    });
    system.kernel.internal_calls.insert(LOWER, |call| {
        call.memory
            .write_u8(call.state.gpr[13] as u32 + pcr::CURRENT_IRQL, 0)?;
        call.kernel.scheduler.threads[0].suspend_count = 1;
        Ok(Outcome::Yield(0))
    });
    turn(&mut system);
    assert_eq!(system.memory.read_u8(irql).unwrap(), 0);
    assert_eq!(system.kernel.graphics.delivered, [0, 0]);
    turn(&mut system);
    assert_eq!(system.kernel.graphics.delivered, [1, 0]);
}
