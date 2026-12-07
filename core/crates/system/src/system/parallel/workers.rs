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
        let views: [GuestMemory; WORKERS] = std::array::from_fn(|_| self.memory.view());
        let wake = Arc::new(Wake::default());
        let notified = wake.clone();
        let interrupt_worker = self.kernel.graphics.interrupt_processor as usize % WORKERS;
        self.set_gpu_waker(Some(Arc::new(move |interrupt_raised| {
            if interrupt_raised {
                notified.notify_gpu_interrupt(interrupt_worker);
            } else {
                notified.notify_backoff();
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

        self.kernel.audio.frames_submitted +=
            self.kernel.audio.output.take_fast_frames_submitted();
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
