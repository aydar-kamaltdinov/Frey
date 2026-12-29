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
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::Instant;

use ash::vk;

mod trace;
pub(crate) use trace::{create_graphics_pipeline, record_shader_part};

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
    priority: OnceLock<Priority>,
    trace: Option<Box<trace::Trace>>,
}

impl Pending {
    fn traced(kind: trace::Kind) -> Self {
        Self {
            trace: trace::Trace::new(kind),
            ..Self::default()
        }
    }

    pub(crate) fn link() -> Self {
        Self::traced(trace::Kind::Link)
    }

    pub(crate) fn trace_link_begin(&self) {
        if let Some(trace) = &self.trace {
            trace.begin(Instant::now());
        }
    }

    pub(crate) fn trace_link_finished(&self, describe: &str) {
        if let Some(trace) = &self.trace {
            trace.built(describe, None);
        }
    }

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
        self.prioritize();
        let mut result = self.result.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(done) = result.as_ref() {
                return done.clone();
            }
            result = self.made.wait(result).unwrap_or_else(|p| p.into_inner());
        }
    }

    pub(crate) fn wait_timed(&self) -> (Result<vk::Pipeline, String>, std::time::Duration) {
        trace::measure_wait(
            Instant::now,
            || self.wait(),
            |began, ended| {
                if let Some(trace) = &self.trace {
                    trace.waited(began, ended);
                }
            },
        )
    }

    fn prioritize(&self) {
        if self.ready.load(Ordering::Acquire) {
            return;
        }
        let Some(priority) = self.priority.get() else {
            return;
        };
        let Some(jobs) = priority.jobs.upgrade() else {
            return;
        };
        let mut queue = jobs.queue.lock().unwrap_or_else(|p| p.into_inner());
        let mut first = 0;
        for target in &priority.targets {
            if let Some(index) = queue
                .jobs
                .iter()
                .position(|job| std::ptr::eq(Arc::as_ptr(&job.pending), target.as_ptr()))
            {
                if index > first {
                    let job = queue.jobs.remove(index).expect("found queued job");
                    queue.jobs.insert(first, job);
                }
                first += 1;
            }
        }
    }

    pub(crate) fn set(&self, done: Result<vk::Pipeline, String>) {
        if let Some(trace) = &self.trace {
            trace.finish();
        }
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

impl PipelineRef {
    /// Promote a completed job in place. The caller decides whether to retry failures.
    pub(crate) fn poll(&mut self) -> Result<Self, String> {
        if let Self::Pending(job) = self {
            if let Some(result) = job.try_get() {
                *self = Self::Ready(result?);
            }
        }
        Ok(self.clone())
    }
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

pub(crate) type Waiters = Vec<Box<dyn FnOnce() + Send>>;
type Build = (Result<vk::Pipeline, String>, Waiters);
type Make = Box<dyn FnOnce() -> Build + Send>;

struct Job {
    make: Make,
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

/// Jobs needed for the first draw blocked on a pipeline. Weak references avoid a cycle
/// from a queue through the jobs it still owns.
struct Priority {
    jobs: Weak<Jobs>,
    targets: [Weak<Pending>; 2],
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
        record_stats(
            &self.statistics,
            &self.counters,
            Instant::now(),
            nanos,
            describe,
        );
    }
}

pub(crate) struct PipelinePool {
    jobs: Arc<Jobs>,
    threads: Vec<JoinHandle<()>>,
    statistics: Arc<Mutex<Statistics>>,
    counters: Arc<Counters>,
}

fn serve(
    jobs: &Jobs,
    statistics: &Mutex<Statistics>,
    counters: &Counters,
    now: impl Fn() -> Instant,
) {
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
        let began = now();
        let make = job.make;
        let ((result, waiters), vulkan) = match &job.pending.trace {
            Some(trace) => {
                trace.begin(began);
                trace::capture_vulkan(make)
            }
            None => (make(), None),
        };
        let finished = now();
        let nanos = finished.duration_since(began).as_nanos() as u64;
        // Publish the compiled pipeline immediately so any waiting draw thread resumes without
        // waiting on statistics bookkeeping
        job.pending.set(result);
        // A completed shader part can link several dependent pipelines inline.
        // They have their own timers and must not wait for the statistics lock.
        for waiter in waiters {
            waiter();
        }
        if let Some(trace) = &job.pending.trace {
            trace.built(&job.describe, vulkan);
        }
        record_stats(statistics, counters, finished, nanos, job.describe);
    }
}

fn record_stats(
    statistics: &Mutex<Statistics>,
    counters: &Counters,
    finished: Instant,
    nanos: u64,
    describe: String,
) {
    counters.made.fetch_add(1, Ordering::Relaxed);
    counters.nanos.fetch_add(nanos, Ordering::Relaxed);
    let end = frey_gpu::freeze_journal::seconds() - finished.elapsed().as_secs_f64();
    let start = end - nanos as f64 / 1e9;
    if nanos >= crate::recorder::JOURNAL_NANOS {
        frey_gpu::freeze_journal::note(start, end, || format!("pipeline thread made {describe}"));
    }
    let mut statistics = statistics.lock().unwrap_or_else(|p| p.into_inner());
    statistics.made += 1;
    statistics.nanos += nanos;
    statistics.longest = statistics.longest.max(nanos);
    statistics.all.push((start, nanos, describe.clone()));
    statistics.slowest.push((nanos, describe));
    statistics
        .slowest
        .sort_by_key(|entry| std::cmp::Reverse(entry.0));
    statistics.slowest.truncate(SLOWEST_KEPT);
}

impl PipelinePool {
    pub(crate) fn new() -> Self {
        Self::with_clock(Instant::now)
    }

    pub(super) fn with_clock(now: impl Fn() -> Instant + Clone + Send + 'static) -> Self {
        let jobs = Arc::new(Jobs::default());
        let statistics = Arc::new(Mutex::new(Statistics::default()));
        let counters = Arc::new(Counters::default());
        let threads = (0..thread_count())
            .map(|index| {
                let (jobs, statistics, counters) =
                    (jobs.clone(), statistics.clone(), counters.clone());
                let now = now.clone();
                std::thread::Builder::new()
                    .name(format!("frey-pipelines-{index}"))
                    .spawn(move || serve(&jobs, &statistics, &counters, now))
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
        self.make_with_waiters(move || (make(), Vec::new()), describe)
    }

    pub(crate) fn make_with_waiters(
        &self,
        make: impl FnOnce() -> Build + Send + 'static,
        describe: String,
    ) -> Arc<Pending> {
        let pending = Arc::new(Pending::traced(trace::Kind::Worker));
        self.queue_job(self.new_job(pending, make, describe))
    }

    /// A library link already has a pending result. Once its parts are ready, it can
    /// be scheduled like any other build.
    pub(crate) fn queue_link(
        &self,
        pending: Arc<Pending>,
        make: impl FnOnce() -> Result<vk::Pipeline, String> + Send + 'static,
        describe: String,
    ) -> Arc<Pending> {
        if let Some(trace) = &pending.trace {
            trace.queue();
        }
        self.queue_job(self.new_job(pending, move || (make(), Vec::new()), describe))
    }

    fn queue_job(&self, job: Job) -> Arc<Pending> {
        let pending = job.pending.clone();
        let closed = {
            let mut queue = self.jobs.queue.lock().unwrap_or_else(|p| p.into_inner());
            if queue.closed {
                true
            } else {
                queue.jobs.push_back(job);
                false
            }
        };
        if closed {
            pending.set(Err("pipeline threads gone".into()));
        } else {
            self.jobs.added.notify_one();
        }
        pending
    }

    fn new_job(
        &self,
        pending: Arc<Pending>,
        make: impl FnOnce() -> Build + Send + 'static,
        describe: String,
    ) -> Job {
        self.prioritize_dependencies(&pending, [Arc::downgrade(&pending), Weak::new()]);
        Job {
            make: Box::new(make),
            describe,
            pending,
        }
    }

    pub(crate) fn prioritize_dependencies(&self, pending: &Pending, targets: [Weak<Pending>; 2]) {
        let _ = pending.priority.set(Priority {
            jobs: Arc::downgrade(&self.jobs),
            targets,
        });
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
    fn polling_promotes_only_successful_jobs() {
        let job = Arc::new(Pending::default());
        let mut cached = PipelineRef::Pending(job.clone());
        assert!(matches!(cached.poll(), Ok(PipelineRef::Pending(p)) if Arc::ptr_eq(&p, &job)));
        let handle = vk::Pipeline::from_raw(1);
        job.set(Ok(handle));
        assert!(matches!(cached.poll(), Ok(PipelineRef::Ready(p)) if p == handle));
        assert!(matches!(cached, PipelineRef::Ready(p) if p == handle));

        let failed = Arc::new(Pending::default());
        failed.set(Err("failed".into()));
        let mut cached = PipelineRef::Pending(failed);
        assert!(matches!(cached.poll(), Err(reason) if reason == "failed"));
        assert!(matches!(cached, PipelineRef::Pending(_)));
    }

    fn unstarted_pool() -> PipelinePool {
        PipelinePool {
            jobs: Arc::new(Jobs::default()),
            threads: Vec::new(),
            statistics: Arc::new(Mutex::new(Statistics::default())),
            counters: Arc::new(Counters::default()),
        }
    }

    fn start_worker(pool: &mut PipelinePool) {
        let (jobs, stats, counters) = (
            pool.jobs.clone(),
            pool.statistics.clone(),
            pool.counters.clone(),
        );
        pool.threads.push(std::thread::spawn(move || {
            serve(&jobs, &stats, &counters, Instant::now);
        }));
    }

    #[test]
    fn a_blocked_draw_moves_its_queued_shader_parts_ahead_of_unrelated_work() {
        let mut pool = unstarted_pool();
        let background = pool.make(|| Ok(vk::Pipeline::null()), "background".into());
        let vertex = pool.make(|| Ok(vk::Pipeline::null()), "vertex".into());
        let later = pool.make(|| Ok(vk::Pipeline::null()), "later".into());
        let pixel = pool.make(|| Ok(vk::Pipeline::null()), "pixel".into());
        let link = Pending::default();
        pool.prioritize_dependencies(&link, [Arc::downgrade(&vertex), Arc::downgrade(&pixel)]);
        link.prioritize();
        let mut queue = pool.jobs.queue.lock().unwrap();
        let ordered: Vec<_> = queue.jobs.drain(..).map(|job| job.pending).collect();
        drop(queue);
        for (actual, expected) in ordered.iter().zip([vertex, pixel, background, later]) {
            assert!(Arc::ptr_eq(actual, &expected));
        }
        pool.finish();
    }

    #[test]
    fn a_ready_link_queues_and_prioritizes_its_original_pending() {
        let mut pool = unstarted_pool();
        let unrelated = pool.make(|| Ok(vk::Pipeline::from_raw(2)), "unrelated".into());
        let link = Arc::new(Pending::link());
        let queued = pool.queue_link(
            link.clone(),
            || Ok(vk::Pipeline::from_raw(1)),
            "link".into(),
        );
        assert!(Arc::ptr_eq(&link, &queued));
        link.prioritize();
        {
            let queue = pool.jobs.queue.lock().unwrap();
            assert!(Arc::ptr_eq(&queue.jobs[0].pending, &link));
            assert!(Arc::ptr_eq(&queue.jobs[1].pending, &unrelated));
        }
        start_worker(&mut pool);
        pool.finish();
        assert_eq!(link.wait().unwrap().as_raw(), 1);
        assert_eq!(unrelated.wait().unwrap().as_raw(), 2);
    }

    #[test]
    fn jobs_run_at_once_and_each_pending_gets_its_own_result() {
        use std::sync::mpsc::channel;
        use std::time::Duration;

        // Every worker must enter a job before any can finish it. Dropping
        // the gates on timeout also releases the jobs before the pool joins.
        const START_TIMEOUT: Duration = Duration::from_secs(5);
        let mut pool = PipelinePool::new();
        let jobs = pool.threads.len() as u64;
        let (entered, started) = channel();
        let mut gates = Vec::new();
        let pendings: Vec<_> = (1..=jobs)
            .map(|n| {
                let entered = entered.clone();
                let (gate, proceed) = channel::<()>();
                gates.push(gate);
                pool.make(
                    move || {
                        let _ = entered.send(());
                        let _ = proceed.recv();
                        Ok(vk::Pipeline::from_raw(n))
                    },
                    format!("job {n}"),
                )
            })
            .collect();
        drop(entered);
        for _ in 0..jobs {
            started
                .recv_timeout(START_TIMEOUT)
                .expect("jobs must overlap");
        }
        assert!(pendings.iter().all(|job| job.try_get().is_none()));
        drop(gates);
        for (n, pending) in (1..).zip(&pendings) {
            assert_eq!(pending.wait().unwrap().as_raw(), n);
        }
        let failed = pool.make(|| Err("no".into()), "failing".into());
        assert_eq!(failed.wait(), Err("no".into()));
        pool.finish();
        assert_eq!(pool.statistics().made, jobs + 1);
    }
}
