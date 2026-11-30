// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Graphics pipelines made on threads of their own (`frey-pipelines`), off the GPU thread.
//!
//! The driver compiles a pipeline's shaders when it is made: 50–600 ms on Adreno for a title's
//! heavier shaders, and a new area brings several at once. Made on the GPU thread, each
//! stopped the interpretation of the frame. Here the GPU thread asks for a pipeline and goes
//! on preparing the next draws (`PipelineRef::Pending`); the pipelines of one frame are made
//! at once on `THREADS` threads; the recording thread waits for one only when it records the
//! draw that uses it (`recorder`). No draw is left out.
//!
//! Invariants: a `Pending` gets its result exactly once; `finish` waits for every job, so
//! no pipeline is being made when the renderer destroys the pipelines and the cache.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use ash::vk;

/// Threads making pipelines (the title's threads and the render threads keep the other cores)
const THREADS: usize = 4;

/// Pipeline threads: 4..=6 based on host cores, or env FREY_PIPELINE_THREADS (measuring)
fn thread_count() -> usize {
    std::env::var("FREY_PIPELINE_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism().map_or(THREADS, |n| n.get().clamp(THREADS, 6))
        })
}

/// A pipeline being made
#[derive(Default)]
pub(crate) struct Pending {
    /// Lock-free readiness flag so polling `try_get` avoids locking while still compiling
    ready: AtomicBool,
    result: Mutex<Option<Result<vk::Pipeline, String>>>,
    made: Condvar,
}

impl Pending {
    /// The result if the pipeline is made
    pub(crate) fn try_get(&self) -> Option<Result<vk::Pipeline, String>> {
        if !self.ready.load(Ordering::Acquire) {
            return None;
        }
        self.result
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Waits until the pipeline is made
    pub(crate) fn wait(&self) -> Result<vk::Pipeline, String> {
        let mut result = self.result.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(done) = result.as_ref() {
                return done.clone();
            }
            result = self.made.wait(result).unwrap_or_else(|p| p.into_inner());
        }
    }

    pub(crate) fn set(&self, done: Result<vk::Pipeline, String>) {
        *self.result.lock().unwrap_or_else(|p| p.into_inner()) = Some(done);
        self.ready.store(true, Ordering::Release);
        self.made.notify_all();
    }
}

/// A pipeline as a draw names it: made, or being made
#[derive(Clone)]
pub(crate) enum PipelineRef {
    Ready(vk::Pipeline),
    Pending(Arc<Pending>),
}

/// What making a pipeline cost, for the report
#[derive(Default, Clone)]
pub(crate) struct Statistics {
    pub made: u64,
    /// Host time making them, summed over the threads, and the longest
    pub nanos: u64,
    pub longest: u64,
    /// The slowest: nanoseconds and what the job named (`Job::describe`)
    pub slowest: Vec<(u64, String)>,
    /// Every pipeline: when it was started (s from start), nanoseconds, what the job named
    pub all: Vec<(f64, u64, String)>,
}

/// Slowest pipelines kept for the report
const SLOWEST_KEPT: usize = 12;

struct Job {
    make: Box<dyn FnOnce() -> Result<vk::Pipeline, String> + Send>,
    describe: String,
    pending: Arc<Pending>,
}

/// Jobs waiting, in order
#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    closed: bool,
}

#[derive(Default)]
struct Jobs {
    queue: Mutex<Queue>,
    added: Condvar,
}

#[derive(Default)]
struct Counters {
    made: AtomicU64,
    nanos: AtomicU64,
}

#[derive(Clone)]
pub(crate) struct PoolStats {
    statistics: Arc<Mutex<Statistics>>,
    counters: Arc<Counters>,
}

impl PoolStats {
    pub(crate) fn record(&self, nanos: u64, describe: String) {
        record_stats(&self.statistics, &self.counters, nanos, describe);
    }
}

pub(crate) struct PipelinePool {
    jobs: Arc<Jobs>,
    threads: Vec<JoinHandle<()>>,
    statistics: Arc<Mutex<Statistics>>,
    counters: Arc<Counters>,
}

fn serve(jobs: &Jobs, statistics: &Mutex<Statistics>, counters: &Counters) {
    loop {
        // The next job; asleep on the condition variable while there is none
        let job = {
            let mut queue = jobs.queue.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if let Some(job) = queue.jobs.pop_front() {
                    break job;
                }
                if queue.closed {
                    return;
                }
                queue = jobs.added.wait(queue).unwrap_or_else(|p| p.into_inner());
            }
        };
        let began = std::time::Instant::now();
        let result = (job.make)();
        let nanos = began.elapsed().as_nanos() as u64;
        // Publish the compiled pipeline immediately so any waiting draw thread resumes without
        // waiting on statistics bookkeeping or lock contention.
        job.pending.set(result);
        record_stats(statistics, counters, nanos, job.describe);
    }
}

fn record_stats(statistics: &Mutex<Statistics>, counters: &Counters, nanos: u64, describe: String) {
    counters.made.fetch_add(1, Ordering::Relaxed);
    counters.nanos.fetch_add(nanos, Ordering::Relaxed);
    if nanos >= crate::recorder::JOURNAL_NANOS {
        let end = frey_gpu::freeze_journal::seconds();
        frey_gpu::freeze_journal::note(end - nanos as f64 / 1e9, end, || {
            format!("pipeline thread made {describe}")
        });
    }
    let mut statistics = statistics.lock().unwrap_or_else(|p| p.into_inner());
    statistics.made += 1;
    statistics.nanos += nanos;
    statistics.longest = statistics.longest.max(nanos);
    statistics.all.push((
        frey_gpu::freeze_journal::seconds() - nanos as f64 / 1e9,
        nanos,
        describe.clone(),
    ));
    statistics.slowest.push((nanos, describe));
    statistics
        .slowest
        .sort_by_key(|entry| std::cmp::Reverse(entry.0));
    statistics.slowest.truncate(SLOWEST_KEPT);
}

impl PipelinePool {
    pub(crate) fn new() -> Self {
        let jobs = Arc::new(Jobs::default());
        let statistics = Arc::new(Mutex::new(Statistics::default()));
        let counters = Arc::new(Counters::default());
        let threads = (0..thread_count())
            .map(|index| {
                let (jobs, statistics, counters) =
                    (jobs.clone(), statistics.clone(), counters.clone());
                std::thread::Builder::new()
                    .name(format!("frey-pipelines-{index}"))
                    .spawn(move || serve(&jobs, &statistics, &counters))
                    .expect("pipeline thread")
            })
            .collect();
        Self {
            jobs,
            threads,
            statistics,
            counters,
        }
    }

    /// Starts making a pipeline with `make` (`describe` names it in the report)
    pub(crate) fn make(
        &self,
        make: impl FnOnce() -> Result<vk::Pipeline, String> + Send + 'static,
        describe: String,
    ) -> Arc<Pending> {
        let pending = Arc::new(Pending::default());
        let job = Job {
            make: Box::new(make),
            describe,
            pending: pending.clone(),
        };
        let mut queue = self.jobs.queue.lock().unwrap_or_else(|p| p.into_inner());
        if queue.closed {
            pending.set(Err("pipeline threads gone".into()));
            return pending;
        }
        queue.jobs.push_back(job);
        drop(queue);
        self.jobs.added.notify_one();
        pending
    }

    pub(crate) fn stats_handle(&self) -> PoolStats {
        PoolStats {
            statistics: self.statistics.clone(),
            counters: self.counters.clone(),
        }
    }

    /// Lock-free `(made, nanos)` snapshot for per-frame accounting without cloning `Statistics`.
    pub(crate) fn counters(&self) -> (u64, u64) {
        (
            self.counters.made.load(Ordering::Relaxed),
            self.counters.nanos.load(Ordering::Relaxed),
        )
    }

    pub(crate) fn statistics(&self) -> Statistics {
        self.statistics
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Makes what was asked for and ends the threads
    pub(crate) fn finish(&mut self) {
        self.jobs
            .queue
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .closed = true;
        self.jobs.added.notify_all();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

impl Drop for PipelinePool {
    fn drop(&mut self) {
        self.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn jobs_run_at_once_and_each_pending_gets_its_own_result() {
        let mut pool = PipelinePool::new();
        let began = std::time::Instant::now();
        let pendings: Vec<_> = (1..=THREADS as u64)
            .map(|n| {
                pool.make(
                    move || {
                        std::thread::sleep(std::time::Duration::from_millis(50));
                        Ok(vk::Pipeline::from_raw(n))
                    },
                    format!("job {n}"),
                )
            })
            .collect();
        for (n, pending) in (1..).zip(&pendings) {
            assert_eq!(pending.wait().unwrap().as_raw(), n);
        }
        assert!(
            began.elapsed() < std::time::Duration::from_millis(50 * THREADS as u64),
            "made at once"
        );
        let failed = pool.make(|| Err("no".into()), "failing".into());
        assert_eq!(failed.wait(), Err("no".into()));
        pool.finish();
        assert_eq!(pool.statistics().made, THREADS as u64 + 1);
    }
}
