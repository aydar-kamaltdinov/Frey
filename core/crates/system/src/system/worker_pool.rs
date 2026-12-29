// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The host threads guest code runs on (`parallel`), kept for the whole session.
//!
//! The workers stop every few milliseconds for the host's turn. Starting six new host threads
//! for each run (350 threads a second in Forza Horizon 2's level on the Odin 3) cost their
//! creation and, worse, their history: the host's scheduler places a new thread and picks its
//! core's frequency from nothing, so guest code kept starting on slow cores. These threads
//! sleep between runs and keep their cores.
//!
//! `run` hands each thread one job borrowing from the caller and returns only when all have
//! finished: the borrows end with the call, as with `std::thread::scope`.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// A job as a thread holds it; in truth it borrows from `WorkerPool::run`'s caller
type Job = Box<dyn FnOnce() + Send + 'static>;

/// What a thread is asked to do next
enum Order {
    Run(Job),
    Exit,
}

#[derive(Default)]
struct Slot {
    order: Mutex<Option<Order>>,
    given: Condvar,
}

/// Jobs of the current run still running, and whether one panicked
#[derive(Default)]
struct Progress {
    state: Mutex<(usize, bool)>,
    finished: Condvar,
}

pub(super) struct WorkerPool {
    slots: Vec<Arc<Slot>>,
    progress: Arc<Progress>,
    threads: Vec<JoinHandle<()>>,
}

fn locked<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poison| poison.into_inner())
}

fn serve(slot: &Slot, progress: &Progress) {
    crate::host_priority::raise_this_thread();
    loop {
        let order = {
            let mut order = locked(&slot.order);
            loop {
                match order.take() {
                    Some(taken) => break taken,
                    None => {
                        order = slot
                            .given
                            .wait(order)
                            .unwrap_or_else(|poison| poison.into_inner())
                    }
                }
            }
        };
        let Order::Run(job) = order else { return };
        let panicked = catch_unwind(AssertUnwindSafe(job)).is_err();
        let mut state = locked(&progress.state);
        state.0 -= 1;
        state.1 |= panicked;
        // The coordinator is the sole waiter and cannot use a partial batch.
        if state.0 == 0 {
            progress.finished.notify_one();
        }
    }
}

impl WorkerPool {
    pub(super) fn new(threads: usize) -> Self {
        let progress = Arc::new(Progress::default());
        let slots: Vec<Arc<Slot>> = (0..threads).map(|_| Arc::new(Slot::default())).collect();
        let threads = slots
            .iter()
            .enumerate()
            .map(|(index, slot)| {
                let (slot, progress) = (slot.clone(), progress.clone());
                std::thread::Builder::new()
                    .name(format!("frey-cpu-{index}"))
                    .spawn(move || serve(&slot, &progress))
                    .expect("worker thread")
            })
            .collect();
        Self {
            slots,
            progress,
            threads,
        }
    }

    /// Runs `jobs` (at most one a thread), job `n` on thread `n`, and waits for all of them.
    /// Panics after they all finished if one panicked.
    pub(super) fn run<'scope>(&mut self, jobs: Vec<Box<dyn FnOnce() + Send + 'scope>>) {
        assert!(
            jobs.len() <= self.slots.len(),
            "more jobs than worker threads"
        );
        locked(&self.progress.state).0 = jobs.len();
        // Waits for the jobs even if handing them out unwinds: they borrow from the caller
        struct Wait<'a>(&'a Progress);
        impl Drop for Wait<'_> {
            fn drop(&mut self) {
                let mut state = locked(&self.0.state);
                while state.0 > 0 {
                    state = self
                        .0
                        .finished
                        .wait(state)
                        .unwrap_or_else(|poison| poison.into_inner());
                }
            }
        }
        let wait = Wait(&self.progress);
        for (slot, job) in self.slots.iter().zip(jobs) {
            // SAFETY: only the lifetime changes. The job is run and dropped by its thread
            // before `wait` lets this call return. The mutable borrow prevents another run
            // from replacing the job or resetting the progress counter while it is live.
            let job: Job =
                unsafe { std::mem::transmute::<Box<dyn FnOnce() + Send + 'scope>, Job>(job) };
            *locked(&slot.order) = Some(Order::Run(job));
            slot.given.notify_one();
        }
        drop(wait);
        let panicked = std::mem::take(&mut locked(&self.progress.state).1);
        assert!(!panicked, "a worker panicked");
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        for slot in &self.slots {
            *locked(&slot.order) = Some(Order::Exit);
            slot.given.notify_one();
        }
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn jobs_borrow_from_the_caller_and_finish_before_run_returns() {
        let mut pool = WorkerPool::new(3);
        let sums: Vec<AtomicUsize> = (0..3).map(|_| AtomicUsize::new(0)).collect();
        for round in 1..=50 {
            let jobs: Vec<Box<dyn FnOnce() + Send + '_>> = sums
                .iter()
                .map(|sum| {
                    Box::new(move || {
                        let _ = sum.fetch_add(round, Ordering::Relaxed);
                    }) as Box<dyn FnOnce() + Send + '_>
                })
                .collect();
            pool.run(jobs);
        }
        assert!(sums
            .iter()
            .all(|sum| sum.load(Ordering::Relaxed) == 50 * 51 / 2));
    }

    #[test]
    fn the_same_threads_serve_every_run() {
        let mut pool = WorkerPool::new(2);
        let ids = Mutex::new(Vec::new());
        for _ in 0..4 {
            let jobs: Vec<Box<dyn FnOnce() + Send + '_>> = (0..2)
                .map(|_| {
                    Box::new(|| locked(&ids).push(std::thread::current().id()))
                        as Box<dyn FnOnce() + Send + '_>
                })
                .collect();
            pool.run(jobs);
        }
        let mut ids = ids.into_inner().unwrap();
        ids.sort_by_key(|id| format!("{id:?}"));
        ids.dedup();
        assert_eq!(ids.len(), 2);
    }

    #[test]
    fn a_panicking_job_fails_the_run_after_the_others_finished() {
        let mut pool = WorkerPool::new(2);
        let done = AtomicUsize::new(0);
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.run(vec![
                Box::new(|| panic!("job failed")) as Box<dyn FnOnce() + Send + '_>,
                Box::new(|| {
                    let _ = done.fetch_add(1, Ordering::Relaxed);
                }),
            ]);
        }));
        assert!(result.is_err());
        assert_eq!(done.load(Ordering::Relaxed), 1);
        // The pool still serves
        pool.run(vec![Box::new(|| {
            let _ = done.fetch_add(1, Ordering::Relaxed);
        }) as Box<dyn FnOnce() + Send + '_>]);
        assert_eq!(done.load(Ordering::Relaxed), 2);
    }
}
