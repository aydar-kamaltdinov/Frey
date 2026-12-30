// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Persistent host workers and the state each carries from one run to the next.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use frey_cpu::jit::{SharedCodeCache, SharedJitWorker};

use super::{enabled, guest_profile, now, run_worker, Locked, Run, Wake, WorkerTime, WORKERS};
use crate::loader::LoadedImage;
use crate::memory::{GuestMemory, WorkerReservations};
use crate::system::fast_calls::FastCalls;
use crate::system::journal::Ring;
use crate::system::poll::Observer;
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
    profile: Option<guest_profile::Profile>,
    fast: FastCalls,
    states: [WorkerState; WORKERS],
}

/// One state per host thread, kept at the same index in every run.
struct WorkerState {
    reservations: WorkerReservations,
    cpu: SharedJitWorker<GuestMemory>,
    /// Kept between runs (16 ms each): its interpreter builds a table of all instructions,
    /// about 0.1 ms of work
    observer: Observer,
    ring: Ring,
    counts: Vec<u64>,
    sync_stats: crate::kernel::sync_stats::SyncStats,
}

fn code_cache(memory: &GuestMemory) -> SharedCodeCache<GuestMemory> {
    let synchronous = super::synchronous_jit();
    if synchronous {
        eprintln!("jit: synchronous compilation on demand");
    }
    SharedCodeCache::with_synchronous_compilation(memory.view(), true, synchronous)
}

impl Workers {
    pub(in crate::system) fn register_gpu_host(&self) {
        let _ = self.wake.host.set(std::thread::current());
    }

    pub(in crate::system) fn for_image(memory: &GuestMemory, image: &LoadedImage) -> Self {
        let cache = enabled().then(|| {
            let cache = code_cache(memory);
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
                let cache = self.cache.get_or_insert_with(|| code_cache(&system.memory));
                let states = std::array::from_fn(|worker| WorkerState {
                    reservations: WorkerReservations::default(),
                    cpu: cache.worker(),
                    observer: Observer::default(),
                    ring: Ring::new(worker),
                    counts: Vec::new(),
                    sync_stats: Default::default(),
                });
                slot.insert(Box::new(Session {
                    pool: WorkerPool::new(WORKERS),
                    profile: guest_profile::Profile::start(),
                    fast,
                    states,
                }))
            }
        }
    }
}

impl System {
    /// A terminal error can arrive without a pending page read or interrupt.
    /// Publish it first, then wake both kinds of scheduler, including a worker
    /// that has picked idle but has yet to register with its condition variable.
    pub(in crate::system) fn renderer_failure_handler(&self) -> frey_gpu::renderer::FailureHandler {
        let fail = self.memory.gpu_failure_handler();
        let wake = self.workers.wake.clone();
        Box::new(move |reason| {
            fail(reason);
            if let Some(host) = wake.host.get() {
                host.unpark();
            }
            wake.notify_all();
        })
    }

    /// Compilation counters from the cache used by the guest workers.
    pub fn jit_statistics(&self) -> frey_cpu::jit::JitStatistics {
        self.workers
            .cache
            .as_ref()
            .map_or_else(|| self.cpu().statistics(), SharedCodeCache::statistics)
    }

    /// Only the JIT cache serving this session owns the patch history.
    pub fn jit_patch_report(&self) -> Option<String> {
        self.workers
            .cache
            .as_ref()
            .map_or_else(|| self.cpu().patch_report(), SharedCodeCache::patch_report)
    }

    /// Runs all workers until the instruction budget, time limit or a guest stop is reached.
    pub(super) fn run_workers(&mut self, max_steps: u64, limit: Duration) -> (Stop, u64) {
        if self.kernel.clock.paused() {
            self.kernel.scheduler.issue = Default::default();
        }
        let views: [GuestMemory; WORKERS] = std::array::from_fn(|_| self.memory.worker_view());
        let wake = self.workers.wake.clone();
        let observed = wake.clone();
        self.memory
            .set_poll_waker(Some(Arc::new(move || observed.notify_observed())));
        let notified = wake.clone();
        // Check the published word before signalling a parked host thread.
        // This view only reads shared RAM and the publication sequence.
        let publications = self.memory.view();
        // The guest stub can migrate several times during this run. A
        // stale hint is harmless: housekeeping checks the actual affinity.
        let interrupt_worker = self.kernel.graphics.interrupt_worker.clone();
        self.set_gpu_waker(Some(Box::new(move |interrupt_raised| {
            if interrupt_raised {
                notified.notify_gpu_interrupt(interrupt_worker.load(Ordering::Relaxed) as usize);
            } else {
                notified.notify_backoff(Some(&publications));
            }
        })));
        let time = std::mem::take(&mut self.worker_time);
        let worker_times: [WorkerTime; WORKERS] = std::array::from_fn(|_| WorkerTime::default());

        // Jobs borrow disjoint worker states while the kernel lock contains the rest of System.
        let mut workers = std::mem::take(&mut self.workers);
        let session = workers.prepare(self);
        let shared = Mutex::new(Locked::new(self));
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
        let profile = session.profile.as_ref();
        let jobs = views
            .into_iter()
            .zip(&mut session.states)
            .zip(&worker_times)
            .enumerate()
            .map(
                |(worker, ((mut view, state), time))| -> Box<dyn FnOnce() + Send + '_> {
                    state.reservations.bind(&mut view);
                    let worker_run = Run { time, ..run };
                    Box::new(move || {
                        let _profiled = profile.map(|profile| profile.register(worker));
                        run_worker(
                            worker,
                            view,
                            &mut state.cpu,
                            &mut state.observer,
                            &mut state.ring,
                            &mut state.counts,
                            &worker_run,
                        );
                        crate::kernel::sync_stats::drain_fast(&mut state.sync_stats);
                    })
                },
            )
            .collect();
        session.pool.run(jobs);
        let stop = shared
            .into_inner()
            .unwrap_or_else(|poison| poison.into_inner())
            .stop;

        // A worker blocked in an HLE memory access may have returned a generic
        // memory fault. Keep the original renderer diagnostic in the stop report.
        let stop = self
            .memory
            .gpu_failure()
            .map(|reason| Stop::RendererFailed(reason.into()))
            .or(stop);
        self.kernel.audio.frames_submitted += self.kernel.audio.output.take_fast_frames_submitted();
        for (state, worker_time) in session.states.iter_mut().zip(&worker_times) {
            self.kernel
                .scheduler
                .sync_stats
                .merge_fast(&mut state.sync_stats);
            if crate::system::profile_hints() {
                self.kernel
                    .scheduler
                    .sync_stats
                    .stores
                    .add(state.cpu.take_store_profile());
            }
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
            thread.state.poll_load = [0; 2];
            thread.cancel_tick_wait();
        }
        (stop.unwrap_or(Stop::StepLimit), steps.into_inner())
    }

    fn set_gpu_waker(&self, waker: Option<crate::gpu_thread::WorkerWaker>) {
        if let Some(gpu) = &self.kernel.graphics.gpu_thread {
            gpu.set_worker_waker(waker);
        }
    }
}

#[cfg(test)]
mod interrupt_tests;

#[cfg(test)]
mod tests {
    use frey_cpu::memory::Memory;

    use super::*;
    use crate::loader::SC;
    use crate::system::audit_deep::{add_test_import, import_test_system};

    #[test]
    fn worker_delay_accounting_survives_slices_and_real_wait_has_no_spin_penalty() {
        let (mut system, _) = import_test_system();
        let site = add_test_import(&mut system, "KeDelayExecutionThread");
        system.memory.map(site, 0x2000).unwrap();
        system.memory.write_u32(site, SC).unwrap();
        let limit = Duration::from_secs(2);
        for (i, value) in [0, -10_000_000i64].into_iter().enumerate() {
            system.memory.write_u64(0x2000, value as u64).unwrap();
            let t = &mut system.kernel.scheduler.threads[0];
            t.state.pc = site;
            t.state.lr = 0x82340000;
            t.state.gpr[3..6].copy_from_slice(&[0, 0, 0x2000]);
            let (stop, _) = system.run_workers(1, limit);
            assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
            let t = &system.kernel.scheduler.threads[0];
            assert_eq!(t.backoff_until > 0, i == 0);
            assert_eq!(
                matches!(t.status, crate::kernel::scheduler::ThreadStatus::Waiting(_)),
                i == 1
            );
        }
        system.run_workers(0, limit);
        assert_eq!(
            system.kernel.scheduler.sync_stats.delay,
            [0, 1, 0, 0, 0, 0, 1, 0, 0]
        );
        assert!(system
            .sync_report()
            .iter()
            .any(|line| line.contains("LR 82340000: 2")));
    }

    #[test]
    fn fast_wait_counts_a_hit_and_a_zero_miss_once_each() {
        use crate::kernel::objects::{self, ObjectType};
        let (mut system, _) = import_test_system();
        let site = add_test_import(&mut system, "NtWaitForSingleObjectEx");
        let end = add_test_import(&mut system, "EndOfWaitTest");
        system.memory.map(site, 0x2000).unwrap();
        system.memory.write_u32(site, SC).unwrap();
        system.memory.write_u32(end, SC).unwrap();
        system.memory.write_u64(0x2000, 0).unwrap();
        let event = system
            .data
            .allocate(&mut system.memory, objects::EVENT_SIZE)
            .unwrap();
        objects::initialize(
            &mut system.memory,
            event,
            ObjectType::SynchronizationEvent,
            1,
        )
        .unwrap();
        let handle = system.kernel.handles.insert(event);
        for expected in [0, crate::hle::status::TIMEOUT] {
            let state = &mut system.kernel.scheduler.threads[0].state;
            state.pc = site;
            state.gpr[3..7].copy_from_slice(&[handle as u64, 0, 0, 0x2000]);
            let (stop, _) = system.run_workers(100, Duration::from_secs(2));
            assert!(matches!(stop, Stop::UnimplementedImport { .. }), "{stop:?}");
            assert_eq!(
                system.kernel.scheduler.threads[0].state.gpr[3],
                expected as u64
            );
        }
        assert_eq!(system.kernel.scheduler.sync_stats.nt, [1, 1, 0, 0, 0, 0]);
        assert_eq!(system.imports[0].calls, 2);
    }

    #[test]
    fn input_pacing_retains_the_original_sc_between_worker_runs() {
        for name in ["XamInputGetState", "XamInputSetState"] {
            let (mut system, _) = import_test_system();
            let rule = crate::system::input_tests::bind(&mut system, 0x1000, name);
            system.memory.map(0x1000, 0x2000).unwrap();
            system.memory.write_u32(0x1000, SC).unwrap();
            system.memory.write_u32(0x1004, 0x4800_0000).unwrap(); // b .
            let now = system.kernel.clock.live_system_time().unwrap();
            let thread = &mut system.kernel.scheduler.threads[0];
            thread.state.gpr[3..6].copy_from_slice(&[0, 7, 0x2000]);
            // Preload a future deadline to avoid depending on JIT compilation time.
            thread.input_polls.admit(rule, 0, now + 10_000_000);
            let (stop, _) = system.run_workers(1, Duration::from_secs(2));
            assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
            if !crate::kernel::input_poll::InputPoll::enabled() {
                assert_eq!(system.imports[0].calls, 1);
                assert_eq!(system.imports[0].paced_calls, 0);
                continue;
            }
            assert_eq!(system.imports[0].calls, 0);
            assert_eq!(system.imports[0].paced_calls, 1);
            let thread = &mut system.kernel.scheduler.threads[0];
            assert_eq!(thread.state.pc, 0x1000);
            assert_eq!(&thread.state.gpr[3..6], &[0, 7, 0x2000]);
            assert!(thread.poll_until > now);
            // Expire the deadline without making the test sleep for a second.
            thread.poll_until = now;
            thread.input_polls = Default::default();
            let (stop, _) = system.run_workers(1, Duration::from_secs(2));
            assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
            assert_eq!(system.imports[0].calls, 1);
            assert_eq!(system.imports[0].paced_calls, 1);
            assert_eq!(system.kernel.scheduler.threads[0].state.pc, 0x1004);
        }
    }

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
    fn idle_workers_restart_and_service_a_guest_timeout() {
        use crate::kernel::scheduler::Wait;

        let (mut system, _) = import_test_system();
        system.kernel.scheduler.threads[0].suspend_count = 1;
        let (stop, steps) = system.run_workers(1, Duration::from_millis(10));
        assert!(matches!(stop, Stop::StepLimit));
        assert_eq!(steps, 0);

        system.memory.map(0x1000, 4096).unwrap();
        system.memory.write_u32(0x1000, 0x4800_0000).unwrap(); // b .
        system.kernel.clock.refresh();
        let deadline =
            system.kernel.clock.system_time() + 2_000 * super::super::TICKS_PER_MICROSECOND;
        let thread = &mut system.kernel.scheduler.threads[0];
        thread.affinity = 1 << (WORKERS - 1);
        thread.suspend_count = 0;
        system.kernel.scheduler.park(0, Wait::delay(deadline));
        let (stop, steps) = system.run_workers(1, Duration::from_secs(2));
        assert!(matches!(stop, Stop::StepLimit));
        assert!(system.kernel.clock.system_time() >= deadline);
        assert!(steps > 0);
    }

    #[test]
    fn failure_before_sleep_changes_every_workers_wake_sequence() {
        let (system, _) = import_test_system();
        let wake = &system.workers.wake;
        let seen = std::array::from_fn::<_, WORKERS, _>(|worker| wake.seen(worker));
        system.renderer_failure_handler()("device lost".into());
        assert_eq!(system.memory.gpu_failure(), Some("device lost"));
        for (worker, before) in seen.into_iter().enumerate() {
            assert_ne!(before, wake.seen(worker));
        }
    }

    #[test]
    fn renderer_failure_during_idle_stops_every_worker() {
        let (mut system, _) = import_test_system();
        system.kernel.scheduler.threads[0].suspend_count = 1;
        let wake = system.workers.wake.clone();
        let fail = system.renderer_failure_handler();
        let trigger = std::thread::spawn(move || {
            wake.wait_until_all_idle();
            fail("device lost".into());
        });
        let (stop, steps) = system.run_workers(1, Duration::from_secs(5));
        trigger.join().unwrap();
        assert!(matches!(stop, Stop::RendererFailed(message) if message == "device lost"));
        assert_eq!(steps, 0);
    }

    #[test]
    fn renderer_failure_stops_both_schedulers() {
        let mut system = parked();
        system.renderer_failure_handler()("device lost".into());
        let (stop, steps) = system.run_workers(100, Duration::from_secs(1));
        assert!(matches!(stop, Stop::RendererFailed(message) if message == "device lost"));
        assert_eq!(steps, 0);
        assert!(
            matches!(system.run(100), Stop::RendererFailed(message) if message == "device lost")
        );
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
    fn a_hint_inside_a_block_observes_the_load_before_exhausting_the_quantum() {
        use frey_cpu::state::YIELD_HINT;

        let (mut system, _) = import_test_system();
        let code = [
            0x6000_0000, // nop outside the loop
            0x2c27_0000, // cmpdi r7,0
            YIELD_HINT,
            0xe8e4_0000, // ld r7,0(r4)
            0x2c27_0000, // cmpdi r7,0
            0x4082_fff4, // bne to hint
            0x90e4_0008, // stw r7,8(r4)
            0,           // undefined instruction ends the second run
        ];
        let base = 0x1000;
        let data = 0xa000_3000;
        system.memory.map(base, 4096).unwrap();
        for (i, word) in code.into_iter().enumerate() {
            system.memory.write_u32(base + i as u32 * 4, word).unwrap();
        }
        let value = 1u64 << 32;
        system.memory.write_u64(data, value).unwrap();
        system.memory.write_u32(data + 8, 1).unwrap();
        let cache = SharedCodeCache::new(system.memory.view(), true);
        if cache.enabled() {
            cache.precompile(&[base]);
            let start = std::time::Instant::now();
            while cache.statistics().blocks == 0 {
                assert!(start.elapsed() < Duration::from_secs(5));
                std::thread::yield_now();
            }
        }
        system.workers.cache = Some(cache);
        let state = &mut system.kernel.scheduler.threads[0].state;
        state.gpr[4] = data.into();
        state.gpr[7] = value;
        // A step limit of one stops at the first worker handoff.
        let (stop, steps) = system.run_workers(1, Duration::from_secs(2));
        assert!(matches!(stop, Stop::StepLimit));
        assert_eq!(steps, 7);
        assert_eq!(system.kernel.scheduler.sync_stats.spin_hints, 2);
        assert_eq!(system.kernel.scheduler.threads[0].state.pc, base + 12);
        assert_eq!(system.memory.read_u32(data + 8).unwrap(), 1);
        system.memory.write_u64(data, 0).unwrap();
        let (stop, _) = system.run_workers(100, Duration::from_secs(2));
        assert!(matches!(stop, Stop::Cpu { pc, .. } if pc == base + 28));
        assert_eq!(system.memory.read_u32(data + 8).unwrap(), 0);
    }

    const COUNTER_TIMEOUT: Duration = Duration::from_secs(5);
    const COUNTER_PHYSICAL: u32 = 0x3000;

    fn compiled_counter_loop(code: &[u32]) -> Option<(System, u32)> {
        use crate::memory::map::{physical_to_window, PHYSICAL_4K_BASE};
        use frey_gpu::bus::GpuBus;
        let (mut system, initial) = import_test_system();
        let base = initial.pc;
        system.memory.map(base, 4096).unwrap();
        for (i, &word) in code.iter().enumerate() {
            system.memory.write_u32(base + i as u32 * 4, word).unwrap();
        }
        system.memory.gpu_view().write_fence(COUNTER_PHYSICAL, 3);
        let cache = SharedCodeCache::new(system.memory.view(), true);
        if !cache.enabled() || std::env::var_os("FREY_JIT_NO_SIDE_EXITS").is_some() {
            return None;
        }
        cache.precompile(&[base]);
        let start = std::time::Instant::now();
        while cache.statistics().blocks == 0 {
            assert!(start.elapsed() < COUNTER_TIMEOUT);
            std::thread::yield_now();
        }
        system.workers.cache = Some(cache);
        let state = &mut system.kernel.scheduler.threads[0].state;
        state.gpr[5] = physical_to_window(COUNTER_PHYSICAL, PHYSICAL_4K_BASE).into();
        state.gpr[8] = 15;
        state.gpr[9] = 4;
        Some((system, base))
    }

    #[test]
    fn a_published_counter_stops_after_a_stable_retry_then_runs_when_changed() {
        use frey_gpu::bus::GpuBus;
        let code = [
            frey_cpu::state::YIELD_HINT,
            0x80c5_0000, // lwz r6,0(r5)
            0x7ce6_4050, // subf r7,r6,r8
            0x7d09_3840, // cmplw cr2,r9,r7
            0x4188_fff0, // blt cr2,base
            0,           // undefined instruction on completion
        ];
        let Some((mut system, base)) = compiled_counter_loop(&code) else {
            return;
        };
        let (stop, steps) = system.run_workers(1, COUNTER_TIMEOUT);
        assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
        assert_eq!(steps, 10);
        assert_eq!(system.kernel.scheduler.threads[0].state.pc, base);
        assert_eq!(system.kernel.scheduler.sync_stats.spin_hints, 2);
        system.memory.gpu_view().write_fence(COUNTER_PHYSICAL, 11);
        let (stop, _) = system.run_workers(super::super::WORKER_QUANTUM, COUNTER_TIMEOUT);
        assert!(
            matches!(stop, Stop::Cpu { pc, .. } if pc == base + 20),
            "{stop:?}"
        );
        assert_eq!(system.kernel.scheduler.threads[0].state.gpr[6], 11);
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
        // Two instructions per iteration. A probe cannot finish this loop.
        const ITERATIONS: u64 = super::super::QUANTUM;
        thread.state.ctr = ITERATIONS;
        // The earlier observation must expire even if this turn is all hints.
        thread.state.poll_load = [0xc000_3000, 7];
        thread.backoff_until = 1; // Expired, so the first turn is a short probe.
        let (stop, _) = system.run_workers(1, Duration::from_secs(2));
        assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
        let thread = &system.kernel.scheduler.threads[0];
        assert_eq!(thread.state.ctr, ITERATIONS - super::super::QUANTUM / 2);
        assert_eq!(
            system.kernel.scheduler.sync_stats.spin_hints,
            ITERATIONS - thread.state.ctr
        );
        assert_eq!(thread.state.poll_load, [0; 2]);
        assert_eq!(thread.backoff_until, 0);
    }

    #[test]
    fn a_changing_operand_keeps_running_against_an_unchanged_gpu_counter() {
        let code = [
            frey_cpu::state::YIELD_HINT,
            0x3908_ffff, // addi r8,r8,-1
            0x80c5_0000, // lwz r6,0(r5)
            0x7ce6_4050, // subf r7,r6,r8
            0x7d09_3840, // cmplw cr2,r9,r7
            0x4188_ffec, // blt cr2,base
            0,           // undefined instruction on completion
        ];
        let Some((mut system, base)) = compiled_counter_loop(&code) else {
            return;
        };
        // The first handoff must be the fault. Only r8 changes the comparison:
        // from 15 it takes eight decrements to reach the fence (3) plus r9 (4).
        let (stop, _) = system.run_workers(1, COUNTER_TIMEOUT);
        assert!(
            matches!(stop, Stop::Cpu { pc, .. } if pc == base + 24),
            "{stop:?}"
        );
        let scheduler = &system.kernel.scheduler;
        let thread = &scheduler.threads[0];
        assert_eq!(thread.quanta, 1);
        assert_eq!(thread.state.gpr[6], 3);
        assert_eq!(thread.state.gpr[8], 7);
        assert_eq!(thread.state.retired_instructions, 8 * 6);
        assert_eq!(scheduler.sync_stats.spin_hints, 8);
        assert_eq!(scheduler.sync_stats.observed_turns, 0);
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

    fn system_with_pending_load() -> (System, usize, u32, Arc<crate::gpu_thread::ReadbackRequests>)
    {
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
        (system, other, pa, requests)
    }

    fn peer_steps_after_load(priority: i32, affinity: u32, irql: u8) -> u64 {
        use super::super::{run_quantum, Observer};
        use frey_gpu::bus::GpuBus;

        let (mut system, peer, pa, requests) = system_with_pending_load();
        let mut pages = Vec::new();
        requests.drain_into(&mut pages);
        assert_eq!(pages, [pa]);
        // Run one turn in isolation. Housekeeping on a different worker
        // must not be needed to discover a read that has just finished.
        let mut view = system.memory.worker_view();
        let mut workers = std::mem::take(&mut system.workers);
        let wake = workers.wake.clone();
        let session = workers.prepare(&mut system);
        let scheduler = &mut system.kernel.scheduler;
        let mut cursor = 0;
        let (index, sliced) = scheduler.pick_for(0, 0, WORKERS, &mut cursor).unwrap();
        assert_eq!((index, sliced), (peer, true));
        wake.dispatched(0);
        // The waiting thread can have moved or changed priority since it faulted.
        scheduler.threads[0].priority = priority;
        scheduler.threads[0].affinity = affinity;
        let thread = &mut scheduler.threads[index];
        view.write_u8(
            thread.block.pcr + crate::kernel::layout::pcr::CURRENT_IRQL,
            irql,
        )
        .unwrap();
        thread.start_on_worker();
        let kthread = thread.block.kthread;
        let mut state = std::mem::take(&mut thread.state);
        let run = Run {
            shared: &Mutex::new(Locked::new(&mut system)),
            time: &WorkerTime::default(),
            fast: &session.fast,
            wake: &wake,
            steps: &AtomicU64::new(0),
            max_steps: u64::MAX,
            limit: Duration::from_secs(2),
            started: now(),
            over_at: &AtomicU64::new(0),
        };
        // Completion between dispatch and the first preemption check.
        let before = wake.sequence(1);
        view.unprotect_gpu_read(pa, 16);
        {
            let held = run.lock();
            assert!(held.system.kernel.scheduler.threads[0].runnable());
            assert!(!run.higher_priority_ready(0, sliced));
            assert!(
                wake.load_ready(),
                "contending check must leave the signal set"
            );
        }
        let worker = &mut session.states[0];
        let quantum = run_quantum(
            &run,
            0,
            &mut worker.cpu,
            &mut view,
            &mut worker.ring,
            &mut worker.counts,
            index,
            kthread,
            &mut state,
            &mut Observer::default(),
            sliced,
            false,
        );
        assert!(!wake.load_ready());
        assert_eq!(wake.sequence(1) != before, affinity == 2);
        quantum.steps
    }

    #[test]
    fn completed_gpu_load_preempts_a_lower_priority_peer_at_the_next_slice() {
        use super::super::{DISPATCH_LEVEL, PREEMPTION_SLICE, RAISED_IRQL_LIMIT, WORKER_QUANTUM};
        assert_eq!(peer_steps_after_load(5, 1, 0), PREEMPTION_SLICE);
        assert_eq!(peer_steps_after_load(0, 1, 0), WORKER_QUANTUM);
        assert_eq!(peer_steps_after_load(5, 2, 0), WORKER_QUANTUM);
        assert_eq!(
            peer_steps_after_load(5, 1, DISPATCH_LEVEL),
            RAISED_IRQL_LIMIT
        );
    }

    #[test]
    fn pending_load_leaves_the_processor_available_and_retries_without_retiring() {
        use frey_gpu::bus::GpuBus;

        let (mut system, other, pa, requests) = system_with_pending_load();
        let address = 0xc000_0000 + pa;
        let limit = Duration::from_secs(2);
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
    fn a_fault_reporting_a_semaphore_release_never_repeats_the_release() {
        use super::super::{run_quantum, FastExit, Observer};
        use crate::kernel::objects::{self, ObjectType};
        use frey_cpu::{interpreter::Exit, memory::MemoryFault, state::msr};

        const SEMAPHORE: u32 = 0x4000;
        const UNMAPPED: u32 = 0x8000;
        // MSR[SF] uses the interpreter without a call hook. A poll probe steps
        // the interpreter with a hook even on a host without a native JIT.
        for (mode, observing) in [(0, false), (msr::SF, false), (0, true)] {
            let (mut system, mut state) = import_test_system();
            let site = add_test_import(&mut system, "NtReleaseSemaphore");
            system.memory.map(site, 4).unwrap();
            system.memory.write_u32(site, SC).unwrap();
            system.memory.map(SEMAPHORE, 4096).unwrap();
            objects::initialize(&mut system.memory, SEMAPHORE, ObjectType::Semaphore, 0).unwrap();
            system
                .memory
                .write_u32(SEMAPHORE + objects::SEMAPHORE_LIMIT, 2)
                .unwrap();
            let handle = system.kernel.handles.insert(SEMAPHORE);
            let block = system.kernel.scheduler.threads[0].block;
            state.gpr[3..6].copy_from_slice(&[handle.into(), 1, UNMAPPED.into()]);
            state.msr = mode;
            let fast = FastCalls::new(&system);
            let mut view = system.memory.worker_view();
            let mut observer = Observer::default();
            if observing {
                observer.reset([block.stack_limit, block.stack_base], Some(0x6000));
                for _ in 0..2 {
                    let acquired = FastExit::Acquired { timeout: 0x5000 };
                    observer.call(acquired, handle, &state, &view, &fast);
                    observer.call(FastExit::Released, handle, &state, &view, &fast);
                }
                assert!(observer.observing());
            }
            let cache = SharedCodeCache::new(system.memory.view(), true);
            let run = Run {
                shared: &Mutex::new(Locked::new(&mut system)),
                time: &WorkerTime::default(),
                fast: &fast,
                wake: &Arc::default(),
                steps: &AtomicU64::new(0),
                max_steps: 100,
                limit: Duration::from_secs(5),
                started: now(),
                over_at: &AtomicU64::new(0),
            };
            let mut counts = [0];
            let quantum = run_quantum(
                &run,
                0,
                &mut cache.worker(),
                &mut view,
                &mut Ring::new(0),
                &mut counts,
                0,
                block.kthread,
                &mut state,
                &mut observer,
                false,
                false,
            );
            assert_eq!(objects::signal_state(&mut view, SEMAPHORE).unwrap(), 1);
            assert_eq!(counts, [1]);
            assert_eq!(quantum.steps, 1);
            assert!(!observer.observing());
            assert!(
                matches!(
                    quantum.stop,
                    Some(Stop::Cpu {
                        pc, thread,
                        exit: Exit::MemoryFault(MemoryFault { address: UNMAPPED, write: true })
                    }) if pc == site && thread == block.id
                ),
                "{:?}",
                quantum.stop
            );
        }
    }

    #[test]
    fn pending_io_poll_retries_the_real_call_after_completion() {
        use crate::hle::xam::overlapped::ERROR_IO_PENDING;
        let (mut system, _) = import_test_system();
        let site = add_test_import(&mut system, "XamGetOverlappedResult");
        system.imports[0] = crate::system::ImportSlot::bind(crate::loader::Import {
            library: "xam.xex".into(),
            name: Some("XamGetOverlappedResult"),
            ordinal: 0,
        });
        const IO: u32 = 0x3000;
        system.memory.map(site, 4096).unwrap();
        system.memory.map(IO, 4096).unwrap();
        // sc, li r3,IO, b -8
        for (i, word) in [SC, 0x3860_0000 | IO, 0x4bff_fff8].into_iter().enumerate() {
            system.memory.write_u32(site + i as u32 * 4, word).unwrap();
        }
        system
            .memory
            .write_u32(IO, ERROR_IO_PENDING as u32)
            .unwrap();
        system.kernel.scheduler.threads[0].state.gpr[3..6].copy_from_slice(&[
            IO.into(),
            (IO + 32).into(),
            0,
        ]);
        let (stop, _) = system.run_workers(1, Duration::from_secs(2));
        assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
        assert_eq!(
            system.imports[0].calls, 2,
            "one actual poll and a closed guest path"
        );
        system.memory.write_u32(IO + 4, 99).unwrap();
        system.memory.write_u32(IO, 0).unwrap();
        let (stop, _) = system.run_workers(1, Duration::from_secs(2));
        assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
        assert_eq!(system.memory.read_u32(IO + 32).unwrap(), 99);
    }

    #[test]
    fn xma_block_resumes_after_dispatch_without_a_clock_tick() {
        for parallel in [false, true] {
            let (mut system, _) = import_test_system();
            let site = add_test_import(&mut system, "XMAEnableContext");
            let block = add_test_import(&mut system, "XMABlockWhileInUse");
            let end = add_test_import(&mut system, "EndXmaTest");
            system.import_by_site.remove(&block);
            system.import_by_site.insert(end, 1);
            system.import_by_site.insert(end + 4, 2);
            system.memory.map(site, 4096).unwrap();
            // Enable, restore context from r4, wait, sentinel.
            for (i, word) in [SC, 0x7c83_2378, SC, SC].into_iter().enumerate() {
                system.memory.write_u32(site + i as u32 * 4, word).unwrap();
            }
            let context = crate::memory::map::PHYSICAL_64K_BASE | system.memory.xma_context_array();
            assert_eq!(system.memory.xma().take_free(), Some(0));
            system.kernel.scheduler.threads[0].state.gpr[3..5].fill(context.into());
            system.kernel.clock.pause();
            let stop = if parallel {
                system.run_workers(256, Duration::from_secs(2)).0
            } else {
                system.run(256)
            };
            assert!(matches!(stop, Stop::UnimplementedImport { .. }), "{stop:?}");
            assert_eq!(system.imports[1].calls, 1);
            assert!(!system.memory.xma().in_use(0));
            assert_eq!(system.kernel.scheduler.threads[0].state.gpr[3], 0);
        }
    }

    #[test]
    fn controller_calls_allow_progress_without_advancing_guest_time() {
        for name in ["XamInputGetState", "XamInputSetState"] {
            for parallel in [false, true] {
                let (mut system, _) = import_test_system();
                let site = add_test_import(&mut system, name);
                system.imports[0].import.library = "xam.xex".into();
                system.imports[0] =
                    crate::system::ImportSlot::bind(system.imports[0].import.clone());
                let end = add_test_import(&mut system, "EndControllerTest");
                system.import_by_site.remove(&end);
                system.import_by_site.insert(site + 12, 1);
                system.memory.map(site, 4096).unwrap();
                // sc, addi r6,r6,1, bdnz -8, sentinel sc. Success in r3 selects pad zero again.
                for (i, word) in [SC, 0x38c6_0001, 0x4200_fff8, SC].into_iter().enumerate() {
                    system.memory.write_u32(site + i as u32 * 4, word).unwrap();
                }
                system.kernel.clock.pause();
                let now = system.kernel.clock.system_time();
                let thread = &mut system.kernel.scheduler.threads[0];
                let out = thread.block.stack_base - 64;
                thread.state.gpr[3..7].copy_from_slice(&[0, 0, out.into(), 0]);
                thread.state.ctr = 64;
                let stop = if parallel {
                    system.run_workers(256, Duration::from_secs(2)).0
                } else {
                    system.run_thread(0, 256).1.unwrap()
                };
                assert!(matches!(stop, Stop::UnimplementedImport { .. }), "{stop:?}");
                assert_eq!(system.kernel.clock.system_time(), now);
                assert_eq!(system.imports[0].calls, 64);
                assert_eq!(system.kernel.scheduler.threads[0].state.gpr[6], 64);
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
