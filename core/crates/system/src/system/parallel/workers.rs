// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Persistent host workers and the state each carries from one run to the next.

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use frey_cpu::jit::{SharedCodeCache, SharedJitWorker};

use super::{enabled, now, run_worker, Locked, Run, Wake, WorkerTime, WORKERS};
use crate::loader::LoadedImage;
use crate::memory::GuestMemory;
use crate::system::fast_calls::FastCalls;
use crate::system::journal::Ring;
use crate::system::worker_pool::WorkerPool;
use crate::system::{Stop, System};

#[derive(Default)]
pub(in crate::system) struct Workers {
    // A page may become readable after the current run ends.
    wake: Arc<Wake>,
    session: Option<Box<Session>>,
    // The compiler may start precompiling before the first run creates any workers.
    cache: Option<SharedCodeCache<GuestMemory>>,
}

struct Session {
    pool: WorkerPool,
    fast: FastCalls,
    states: [WorkerState; WORKERS],
}

/// One state per host thread, kept at the same index in every run.
struct WorkerState {
    cpu: SharedJitWorker<GuestMemory>,
    ring: Ring,
    counts: Vec<u64>,
}

impl Workers {
    pub(in crate::system) fn for_image(memory: &GuestMemory, image: &LoadedImage) -> Self {
        let cache = enabled().then(|| {
            let cache = SharedCodeCache::new(memory.view(), true);
            if std::env::var("FREY_NO_PRECOMPILE").as_deref() != Ok("1") {
                let functions = if image.pdata_functions.is_empty() {
                    std::slice::from_ref(&image.entry_point)
                } else {
                    &image.pdata_functions
                };
                cache.precompile(functions);
            }
            cache
        });
        Self {
            session: None,
            wake: Arc::default(),
            cache,
        }
    }

    fn prepare(&mut self, system: &mut System) -> &mut Session {
        match &mut self.session {
            Some(session) => {
                session.fast.refresh(system);
                system.memory.mark_watched_range();
                session
            }
            slot @ None => {
                let fast = FastCalls::new(system);
                system.memory.mark_watched_range();
                let cache = self
                    .cache
                    .get_or_insert_with(|| SharedCodeCache::new(system.memory.view(), true));
                let states = std::array::from_fn(|worker| WorkerState {
                    cpu: cache.worker(),
                    ring: Ring::new(worker),
                    counts: Vec::new(),
                });
                slot.insert(Box::new(Session {
                    pool: WorkerPool::new(WORKERS),
                    fast,
                    states,
                }))
            }
        }
    }
}

impl System {
    /// Compilation counters from the cache used by the guest workers.
    pub fn jit_statistics(&self) -> frey_cpu::jit::JitStatistics {
        self.workers
            .cache
            .as_ref()
            .map_or_else(|| self.cpu().statistics(), SharedCodeCache::statistics)
    }

    /// Runs all workers until the instruction budget, time limit or a guest stop is reached.
    pub(super) fn run_workers(&mut self, max_steps: u64, limit: Duration) -> (Stop, u64) {
        let views: [GuestMemory; WORKERS] = std::array::from_fn(|_| self.memory.worker_view());
        let wake = self.workers.wake.clone();
        let observed = wake.clone();
        self.memory
            .set_poll_waker(Some(Arc::new(move || observed.notify_observed())));
        let notified = wake.clone();
        let interrupt_worker = self.kernel.graphics.interrupt_processor as usize % WORKERS;
        self.set_gpu_waker(Some(Arc::new(move |interrupt_raised| {
            if interrupt_raised {
                notified.notify_gpu_interrupt(interrupt_worker);
            } else {
                notified.notify_backoff(None);
            }
        })));
        let time = std::mem::take(&mut self.worker_time);
        let worker_times: [WorkerTime; WORKERS] = std::array::from_fn(|_| WorkerTime::default());

        // Jobs borrow disjoint worker states while the kernel lock contains the rest of System.
        let mut workers = std::mem::take(&mut self.workers);
        let session = workers.prepare(self);
        let shared = Mutex::new(Locked {
            system: &mut *self,
            stop: None,
        });
        let steps = AtomicU64::new(0);
        let over_at = AtomicU64::new(0);
        let run = Run {
            shared: &shared,
            time: &time,
            fast: &session.fast,
            wake: &wake,
            steps: &steps,
            max_steps,
            limit,
            started: now(),
            over_at: &over_at,
        };
        let jobs = views
            .into_iter()
            .zip(&mut session.states)
            .zip(&worker_times)
            .enumerate()
            .map(
                |(worker, ((view, state), time))| -> Box<dyn FnOnce() + Send + '_> {
                    let worker_run = Run { time, ..run };
                    Box::new(move || {
                        run_worker(
                            worker,
                            view,
                            &mut state.cpu,
                            &mut state.ring,
                            &mut state.counts,
                            &worker_run,
                        );
                    })
                },
            )
            .collect();
        session.pool.run(jobs);
        let stop = shared
            .into_inner()
            .unwrap_or_else(|poison| poison.into_inner())
            .stop;

        self.kernel.audio.frames_submitted += self.kernel.audio.output.take_fast_frames_submitted();
        for (state, worker_time) in session.states.iter().zip(&worker_times) {
            session.fast.book(&state.counts, self);
            time.merge(worker_time);
        }
        if let Some(stop) = &stop {
            self.print_journal(session.states.iter().map(|state| &state.ring), stop);
        }
        self.workers = workers;
        self.worker_time = time;
        self.set_gpu_waker(None);
        self.memory.set_poll_waker(None);
        for thread in &mut self.kernel.scheduler.threads {
            thread.cancel_tick_wait();
        }
        (stop.unwrap_or(Stop::StepLimit), steps.into_inner())
    }

    fn set_gpu_waker(&self, waker: Option<crate::gpu_thread::Waker>) {
        if let Some(gpu) = &self.kernel.graphics.gpu_thread {
            gpu.set_waker(waker);
        }
    }
}

#[cfg(test)]
mod tests {
    use frey_cpu::memory::Memory;

    use super::*;
    use crate::loader::SC;
    use crate::system::audit_deep::{add_test_import, import_test_system};

    fn parked() -> System {
        let (mut system, _) = import_test_system();
        system.memory.map(0x10000, 4096).unwrap();
        let t = &mut system.kernel.scheduler.threads[0];
        t.tick_wait = Some(crate::system::poll::TickWait::fixture(
            &system.memory,
            0x10000,
        ));
        t.backoff_until = u64::MAX;
        system
    }

    fn assert_released(system: &System) {
        assert!(system.memory.observe_word(0x10000).is_some());
        let t = &system.kernel.scheduler.threads[0];
        assert!(t.tick_wait.is_none());
        assert_eq!(t.backoff_until, 0);
    }

    #[test]
    fn worker_session_releases_a_suspended_poll() {
        let mut system = parked();
        system.kernel.scheduler.threads[0].suspend_count = 1;
        let _ = system.run_workers(0, Duration::ZERO);
        assert_released(&system);
    }

    #[test]
    fn terminating_a_thread_disarms_the_page() {
        let mut system = parked();
        let _ = system.exit_thread(0, 0);
        assert_released(&system);
    }

    #[test]
    fn suspend_disarms_a_parked_thread() {
        let mut system = parked();
        let mut state = frey_cpu::state::ThreadState::default();
        state.gpr[3] = system.kernel.scheduler.threads[0].block.kthread.into();
        let mut call = crate::hle::Call {
            state: &mut state,
            memory: &mut system.memory,
            data: &mut system.data,
            kernel: &mut system.kernel,
            image: &system.image,
        };
        let f = crate::hle::find("xboxkrnl.exe", "KeSuspendThread").unwrap();
        f(&mut call).unwrap();
        assert_eq!(call.kernel.scheduler.threads[0].suspend_count, 1);
        assert!(call.kernel.scheduler.threads[0].tick_wait.is_none());
        call.state.gpr[3] = call.kernel.scheduler.threads[0].block.kthread.into();
        crate::hle::find("xboxkrnl.exe", "KeResumeThread").unwrap()(&mut call).unwrap();
        assert_eq!(system.kernel.scheduler.threads[0].suspend_count, 0);
        assert_released(&system);
    }

    #[test]
    fn a_probe_inside_a_counted_delay_does_not_sleep_again() {
        let (mut system, _) = import_test_system();
        system.memory.map(0x1000, 4096).unwrap();
        system.memory.write_u32(0x1000, 0x7fff_fb78).unwrap(); // or r31,r31,r31
        system.memory.write_u32(0x1004, 0x4200_fffc).unwrap(); // bdnz 0x1000
        system.memory.write_u32(0x1008, 0x4800_0000).unwrap(); // b .

        // A cold worker can interpret every hint separately and miss the counted JIT path.
        let cache = SharedCodeCache::new(system.memory.view(), true);
        if cache.enabled() {
            cache.precompile(&[0x1000]);
            let start = std::time::Instant::now();
            while cache.statistics().blocks == 0 {
                assert!(start.elapsed() < Duration::from_secs(5));
                std::thread::yield_now();
            }
        }
        system.workers.cache = Some(cache);
        let thread = &mut system.kernel.scheduler.threads[0];
        thread.state.ctr = 128;
        // The earlier observation must expire even if this turn is all hints.
        thread.state.poll_load = [0xc000_3000, 7];
        thread.backoff_until = 1; // Expired, so the first turn is a short probe.
        let (stop, _) = system.run_workers(1, Duration::from_secs(2));
        assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
        let thread = &system.kernel.scheduler.threads[0];
        assert!((1..128).contains(&thread.state.ctr));
        assert_eq!(thread.state.poll_load, [0; 2]);
        assert_eq!(thread.backoff_until, 0);
    }

    #[test]
    fn signaled_wait_resumes_without_a_spin_delay() {
        use crate::kernel::objects::{self, ObjectType};
        let mut delays = Vec::new();
        for parallel in [false, true] {
            let (mut system, _) = import_test_system();
            let site = add_test_import(&mut system, "KeWaitForSingleObject");
            system.memory.map(site, 4096).unwrap();
            system.memory.write_u32(site, SC).unwrap();
            let event = 0x3000;
            system.memory.map(event, 4096).unwrap();
            objects::initialize(
                &mut system.memory,
                event,
                ObjectType::SynchronizationEvent,
                0,
            )
            .unwrap();
            let state = &mut system.kernel.scheduler.threads[0].state;
            state.gpr[3..8].copy_from_slice(&[event.into(), 0, 0, 0, 0]);
            let stop = if parallel {
                let before = system.workers.wake.seen(0).progress;
                let stop = system.run_workers(1, Duration::from_secs(2)).0;
                // Parking on an event must not broadcast progress to unrelated pollers.
                assert_eq!(system.workers.wake.seen(0).progress, before);
                stop
            } else {
                system.run(1)
            };
            assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
            let scheduler = &mut system.kernel.scheduler;
            assert!(!scheduler.threads[0].runnable());
            objects::set_signal_state(&mut system.memory, event, 1).unwrap();
            scheduler
                .wake(&mut system.memory, system.kernel.clock.system_time())
                .unwrap();
            let thread = &scheduler.threads[0];
            assert!(thread.runnable());
            assert_eq!(thread.state.pc, site + 4);
            assert_eq!(thread.state.gpr[3], 0);
            assert_eq!(objects::signal_state(&mut system.memory, event).unwrap(), 0);
            delays.push(thread.backoff_until);
        }
        assert_eq!(delays, [0, 0]);
    }

    /// A title's recursive lock over a kernel spin lock: lock word, count, owner. Threads of
    /// different processors never overlap inside, and the count always returns to zero.
    #[test]
    #[ignore = "loads the worker states all tests share: run it alone"]
    fn a_counted_spin_lock_keeps_processors_apart() {
        use crate::enhancements::powerpc::{Block, Condition, CR0};
        use crate::system::create_thread;

        const PROCESSORS: [u32; 4] = [0, 3, 4, 5];
        const ROUNDS: u32 = 200_000;
        const CODE: u32 = 0x10000;
        const LOCK: u32 = 0x20000;
        const COUNT: i16 = 4;
        const OWNER: i16 = 8;
        const GUARDED: i16 = 0x40;
        const BLR_AFTER_SC: u32 = 4;
        const THUNKS: [(u32, &str); 4] = [
            (0x11000, "KeRaiseIrqlToDpcLevel"),
            (0x11010, "KeAcquireSpinLockAtRaisedIrql"),
            (0x11020, "KeReleaseSpinLockFromRaisedIrql"),
            (0x11030, "KfLowerIrql"),
        ];
        let [raise, acquire, release, lower] = THUNKS.map(|(address, _)| address);

        let (mut system, _) = import_test_system();
        system.memory.map(CODE, 0x2000).unwrap();
        system.memory.map(LOCK, 0x1000).unwrap();
        for (address, name) in THUNKS {
            add_test_import(&mut system, name);
            let import = system.imports.len() - 1;
            system.import_by_site.insert(address, import);
            system.memory.write_u32(address, SC).unwrap();
            let mut end = Block::default();
            end.blr();
            let word = end.finish()[0];
            system
                .memory
                .write_u32(address + BLR_AFTER_SC, word)
                .unwrap();
        }
        let mut code = Block::default();
        code.load_immediate(31, LOCK);
        code.load_immediate(30, ROUNDS);
        code.label("round");
        code.call(raise);
        code.mr(29, 3);
        code.lwz(11, COUNT, 31);
        code.cmpwi(CR0, 11, 0);
        code.branch_if(Condition::Equal, CR0, "take");
        code.lwz(10, OWNER, 31);
        code.cmplw(CR0, 13, 10);
        code.branch_if(Condition::Equal, CR0, "taken");
        code.label("take");
        code.mr(3, 31);
        code.call(acquire);
        code.lwz(11, COUNT, 31);
        code.stw(13, OWNER, 31);
        code.label("taken");
        code.addi(11, 11, 1);
        code.stw(11, COUNT, 31);
        // Torn when two threads are inside at once
        code.lwz(9, GUARDED, 31);
        code.addi(9, 9, 1);
        code.stw(9, GUARDED, 31);
        code.lwz(10, COUNT, 31);
        code.addi(11, 10, -1);
        code.stw(11, COUNT, 31);
        code.cmpwi(CR0, 11, 0);
        code.branch_if(Condition::NotEqual, CR0, "leaked");
        code.load_immediate(10, 0);
        code.stw(10, OWNER, 31);
        code.mr(3, 31);
        code.call(release);
        code.mr(3, 29);
        code.call(lower);
        code.addi(30, 30, -1);
        code.cmpwi(CR0, 30, 0);
        code.branch_if(Condition::NotEqual, CR0, "round");
        code.label("done");
        code.branch("done");
        code.label("leaked");
        code.branch("leaked");
        for (index, word) in code.finish().into_iter().enumerate() {
            let address = CODE + 4 * index as u32;
            system.memory.write_u32(address, word).unwrap();
        }
        // The fixture's own thread takes no part
        system.kernel.scheduler.threads[0].suspend_count = 1;
        for processor in PROCESSORS {
            let thread = create_thread(
                &mut system.memory,
                &mut system.data,
                &mut system.kernel,
                4096,
                CODE,
                &[],
                false,
            )
            .unwrap();
            system.kernel.scheduler.threads[thread].affinity = 1 << processor;
        }
        let expected = PROCESSORS.len() as u32 * ROUNDS;
        let guarded = LOCK + GUARDED as u32;
        let began = std::time::Instant::now();
        while system.memory.read_u32(guarded).unwrap() != expected {
            let words = [0, COUNT as u32, OWNER as u32, GUARDED as u32]
                .map(|offset| system.memory.read_u32(LOCK + offset).unwrap());
            let left: Vec<u64> = system.kernel.scheduler.threads[1..]
                .iter()
                .map(|thread| thread.state.gpr[30])
                .collect();
            assert!(
                began.elapsed() < Duration::from_secs(20),
                "stopped: lock, count, owner, guarded {words:08X?}; rounds left {left:?}"
            );
            let (stop, _) = system.run_workers(u64::MAX / 2, Duration::from_millis(200));
            assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
        }
    }

    #[test]
    fn pending_load_leaves_the_processor_available_and_retries_without_retiring() {
        use crate::gpu_thread::ReadbackQueue;
        use crate::system::create_thread;
        use frey_gpu::bus::GpuBus;

        let (mut system, _) = import_test_system();
        let other = create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            4096,
            0x1100,
            &[],
            false,
        )
        .unwrap();
        let pa = 0x100_0000;
        let address = 0xc000_0000 + pa;
        system.memory.map(0x1000, 4096).unwrap();
        system.memory.write_u32(0x1000, 0x8483_0004).unwrap(); // lwzu r4,4(r3)
        system.memory.write_u32(0x1004, 0x4800_0000).unwrap(); // b .
        system.memory.write_u32(0x1100, 0x4800_0000).unwrap();
        let (queue, requests) = ReadbackQueue::for_test();
        system.memory.attach_gpu_readback_queue(queue);
        system.memory.protect_gpu_read(pa, 16);
        let t = &mut system.kernel.scheduler.threads[0];
        t.priority = 5;
        t.state.gpr[3] = address.into();
        t.state.gpr[4] = 77;
        let limit = Duration::from_secs(2);
        let (stop, _) = system.run_workers(1, limit);
        assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
        let t = &system.kernel.scheduler.threads[0];
        assert!(!t.runnable());
        assert_eq!(
            (
                t.state.pc,
                t.state.gpr[3],
                t.state.gpr[4],
                t.state.retired_instructions
            ),
            (0x1000, address.into(), 77, 0)
        );
        assert_eq!(t.backoff_until, 0);
        assert!(
            system.kernel.scheduler.threads[other]
                .state
                .retired_instructions
                > 0
        );
        let mut pages = vec![];
        requests.drain_into(&mut pages);
        assert_eq!(pages, [pa]);
        system.memory.write_physical(pa + 4, 0x1234_5678);
        system.memory.unprotect_gpu_read(pa, 16);
        assert!(system.kernel.scheduler.threads[0].runnable());
        let (stop, _) = system.run_workers(1, limit);
        assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
        let t = &system.kernel.scheduler.threads[0];
        assert_eq!(
            (t.state.pc, t.state.gpr[3], t.state.gpr[4]),
            (0x1004, (address + 4).into(), 0x1234_5678)
        );
        assert!(!requests.has_pending());

        // At dispatch level the same instruction must retain the processor.
        let peer_steps = system.kernel.scheduler.threads[other]
            .state
            .retired_instructions;
        let t = &mut system.kernel.scheduler.threads[0];
        let irql = t.block.pcr + crate::kernel::layout::pcr::CURRENT_IRQL;
        system
            .memory
            .write_u8(irql, super::super::DISPATCH_LEVEL)
            .unwrap();
        t.state.pc = 0x1000;
        t.state.gpr[3] = address.into();
        system.memory.protect_gpu_read(pa, 16);
        let mut gpu = system.memory.gpu_view();
        let producer = std::thread::spawn(move || {
            let began = std::time::Instant::now();
            while !requests.has_pending() && began.elapsed() < limit {
                std::thread::yield_now();
            }
            gpu.write_physical(pa + 4, 0x89ab_cdef);
            gpu.unprotect_gpu_read(pa, 16);
            assert!(requests.has_pending());
        });
        let (stop, _) = system.run_workers(1, limit);
        producer.join().unwrap();
        assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
        let threads = &system.kernel.scheduler.threads;
        assert_eq!(threads[0].state.gpr[4], 0x89ab_cdef);
        assert_eq!(threads[other].state.retired_instructions, peer_steps);
    }

    #[test]
    fn pending_load_preserves_vmx_and_scalar_registers_in_both_engines() {
        use frey_cpu::{interpreter::Exit, jit::Jit, state::ThreadState};
        use frey_gpu::bus::GpuBus;
        let mut memory = GuestMemory::new();
        let (queue, _) = crate::gpu_thread::ReadbackQueue::for_test();
        memory.attach_gpu_readback_queue(queue);
        memory.map(0x1000, 4096).unwrap();
        let pa = 0x100_0000;
        let address: u32 = 0xc000_0000 + pa;
        // The preceding addi must execute only once.
        let cases = [
            (0x1000, 0x1020_1c03), // lvlx128 v1,0,r3
            (0x1010, 0x8483_0004), // lwzu r4,4(r3)
            (0x1030, 0xc483_0004), // lfsu f4,4(r3)
            (0x1040, 0x7c83_2828), // lwarx r4,r3,r5
        ];
        for (pc, word) in cases {
            memory.write_u32(pc, 0x38c6_0001).unwrap();
            memory.write_u32(pc + 4, word).unwrap();
            memory.write_u32(pc + 8, SC).unwrap();
        }
        // These forms compute a permutation mask or zero and never access RAM.
        memory.write_u32(0x1020, 0x1020_1803).unwrap(); // lvsl128 v1,0,r3
        memory.write_u32(0x1024, 0x1020_1c43).unwrap(); // aligned lvrx128 v1,0,r3
        memory.write_u32(0x1028, SC).unwrap();
        for mut cpu in [Jit::interpreter_only(), Jit::new()] {
            let mut state = ThreadState {
                pc: 0x1020,
                ..Default::default()
            };
            state.gpr[3] = address.into();
            memory.protect_gpu_read(pa, 16);
            assert_eq!(
                cpu.run(&mut state, &mut memory.worker_view(), 3),
                (3, Some(Exit::SystemCall { level: 0 }))
            );
            assert_eq!(state.vr[1], 0);
            memory.unprotect_gpu_read(pa, 16);
            for (pc, _) in cases {
                let mut state = ThreadState {
                    pc,
                    ..Default::default()
                };
                state.gpr[3] = address.into();
                state.gpr[4] = 9;
                state.vr[1] = 55;
                state.gpr[5] = 4;
                state.fpr[4] = -1.;
                state.reservation.size = 8;
                let before = state.reservation;
                let mut view = memory.worker_view();
                memory.protect_gpu_read(pa, 16);
                assert_eq!(
                    cpu.run(&mut state, &mut view, 3),
                    (1, Some(Exit::PendingLoad { page: pa >> 12 }))
                );
                assert_eq!(
                    (state.pc, state.gpr[3], state.gpr[4], state.vr[1]),
                    (pc + 4, address.into(), 9, 55)
                );
                assert_eq!(state.fpr[4], -1.);
                assert_eq!(state.reservation, before);
                memory.write_physical(pa + 4, 0x1234_5678);
                memory.unprotect_gpu_read(pa, 16);
                assert_eq!(
                    cpu.run(&mut state, &mut view, 2),
                    (2, Some(Exit::SystemCall { level: 0 }))
                );
                assert_eq!((state.gpr[6], state.retired_instructions), (1, 3));
                match pc {
                    0x1000 => assert_eq!(state.vr[1], 0x1234_5678u128 << 64),
                    0x1010 => assert_eq!(
                        (state.gpr[3], state.gpr[4]),
                        ((address + 4).into(), 0x1234_5678)
                    ),
                    0x1030 => {
                        assert_eq!(state.gpr[3], u64::from(address + 4));
                        assert_eq!(state.fpr[4], f32::from_bits(0x1234_5678) as f64);
                    }
                    _ => {
                        assert_eq!(state.gpr[4], 0x1234_5678);
                        assert_eq!(state.reservation.address, address + 4);
                        assert_eq!(state.reservation.size, 4);
                        assert_eq!(state.reservation.value, state.gpr[4]);
                    }
                }
            }
        }
    }

    #[test]
    fn a_later_run_does_not_book_fast_calls_from_an_earlier_run() {
        let (mut system, _) = import_test_system();
        let query = add_test_import(&mut system, "KeQueryPerformanceFrequency");
        let unimplemented = add_test_import(&mut system, "UnimplementedWorkerTest");
        system.memory.map(query, 8).unwrap();
        system.memory.write_u32(query, SC).unwrap();
        system.memory.write_u32(unimplemented, SC).unwrap();

        let limit = Duration::from_secs(5);
        let (stop, _) = system.run_workers(100, limit);
        assert!(matches!(stop, Stop::UnimplementedImport { .. }), "{stop:?}");
        assert_eq!(system.imports[0].calls, 1);
        assert!(!system.locked_call_time.contains_key(&query));

        let (stop, steps) = system.run_workers(0, limit);
        assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
        assert_eq!(steps, 0);
        assert_eq!(system.imports[0].calls, 1);
    }
}
