//! Guest threads and a cooperative scheduler.
//!
//! Stage 5 design (Obsidian "Frey/09 Ядро HLE и запуск NFS"): all guest threads run on one host
//! thread, round-robin, a quantum of instructions each; a thread that waits is parked with its
//! [`Wait`] and resumed when the objects it waits for are signaled or its deadline passes.
//! Priorities and affinities are recorded but not used yet. Host threads per core come later.
//!
//! Wait semantics follow the NT kernel (DDK): wait-any is satisfied by the first signaled object
//! (its index is the result), wait-all only when all are; a satisfied wait acquires the objects
//! (`objects::acquire`). Timeouts: none = infinite, 0 = poll, negative = relative in 100 ns,
//! positive = absolute FILETIME.

use frey_cpu::memory::{Memory, MemoryFault};
use frey_cpu::state::ThreadState;

use super::objects;
use super::thread_block::ThreadBlock;
use crate::hle::status;
use crate::memory::GuestMemory;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WaitKind {
    Any,
    All,
    /// KeDelayExecutionThread: only the deadline ends it, with STATUS_SUCCESS
    Delay,
}

#[derive(Clone, Debug)]
pub struct Wait {
    pub objects: Vec<u32>,
    pub kind: WaitKind,
    /// FILETIME after which the wait times out; `None` waits forever
    pub deadline: Option<u64>,
}

#[derive(Clone, Debug)]
pub enum ThreadStatus {
    Ready,
    Waiting(Wait),
    Exited(u32),
}

pub struct GuestThread {
    pub block: ThreadBlock,
    pub handle: u32,
    pub state: ThreadState,
    pub status: ThreadStatus,
    pub suspend_count: u32,
    pub priority: i32,
    pub affinity: u32,
    /// When (FILETIME) and where (the waiting call's return address) the current wait began
    pub waiting_since: Option<(u64, u32, u32)>,
    /// A spinning thread (yields without work) is passed over until then (FILETIME) while
    /// other threads can run: on the console they run on other hardware threads at once
    pub backoff_until: u64,
    /// Where its last full quanta ended (a ring, `quantum_end_count` written so far): a thread
    /// whose full quanta keep ending at the same few places is polling in a loop
    pub quantum_ends: [u32; SPIN_WINDOW],
    pub quantum_end_count: usize,
    /// Its registers are out on a host thread running guest code (`System::run_parallel`):
    /// not picked by another until they come back
    pub running: bool,
}

/// Full quanta looked at, and at most this many distinct end addresses among them, for a
/// thread to count as polling (NFS MW's render thread waiting for ring space ends its quanta
/// at two addresses)
pub const SPIN_WINDOW: usize = 8;
const SPIN_DISTINCT_ENDS: usize = 2;

impl GuestThread {
    /// Notes where a full quantum ended; true when the last `SPIN_WINDOW` full quanta ended at
    /// no more than `SPIN_DISTINCT_ENDS` addresses.
    pub fn note_quantum_end(&mut self, pc: u32) -> bool {
        self.quantum_ends[self.quantum_end_count % SPIN_WINDOW] = pc;
        self.quantum_end_count += 1;
        if self.quantum_end_count < SPIN_WINDOW {
            return false;
        }
        let mut distinct: Vec<u32> = Vec::with_capacity(SPIN_WINDOW);
        for &end in &self.quantum_ends {
            if !distinct.contains(&end) {
                distinct.push(end);
                if distinct.len() > SPIN_DISTINCT_ENDS {
                    return false;
                }
            }
        }
        true
    }

    pub fn runnable(&self) -> bool {
        self.suspend_count == 0 && matches!(self.status, ThreadStatus::Ready)
    }

    /// The processor it runs on: the lowest bit of its affinity, processor 0 without one (the
    /// number its PCR holds: code that keeps per-processor data and guards it only by raising
    /// the IRQL must not see two threads of one processor run at once)
    pub fn processor(&self) -> u32 {
        if self.affinity == 0 { 0 } else { self.affinity.trailing_zeros() }
    }

    /// Whether host worker `worker` of `workers` runs it: its processor's worker (processors
    /// share workers when there are fewer)
    pub fn runs_on(&self, worker: usize, workers: usize) -> bool {
        self.processor() as usize % workers == worker
    }
}

#[derive(Default)]
pub struct Scheduler {
    pub threads: Vec<GuestThread>,
    /// Finished waits by (thread id, return address, its caller): count and total FILETIME ticks — where
    /// threads spend their time when they are not running (reports)
    pub wait_profile: frey_gpu::fast_hash::FastMap<(u32, u32, u32), (u64, u64)>,
    /// Where the round-robin search starts next
    cursor: usize,
}

/// Reads an NT timeout argument (pointer to a LARGE_INTEGER, 0 = infinite) as a deadline.
pub fn deadline(
    memory: &mut GuestMemory,
    pointer: u32,
    now: u64,
) -> Result<Option<u64>, MemoryFault> {
    if pointer == 0 {
        return Ok(None);
    }
    let value = memory.read_u64(pointer)? as i64;
    Ok(Some(if value < 0 {
        now.saturating_add(value.unsigned_abs())
    } else if value == 0 {
        now
    } else {
        value as u64
    }))
}

/// Tries to complete `wait` for `thread` (its KTHREAD): the NTSTATUS to return, or `None` to
/// keep waiting.
pub fn evaluate(
    memory: &mut GuestMemory,
    wait: &Wait,
    thread: u32,
    now: u64,
) -> Result<Option<u32>, MemoryFault> {
    match wait.kind {
        WaitKind::Delay => {}
        WaitKind::Any => {
            for (index, &object) in wait.objects.iter().enumerate() {
                if objects::is_signaled(memory, object, thread)? {
                    objects::acquire(memory, object, thread)?;
                    return Ok(Some(status::WAIT_0 + index as u32));
                }
            }
        }
        WaitKind::All => {
            let mut all = true;
            for &object in &wait.objects {
                all &= objects::is_signaled(memory, object, thread)?;
            }
            if all {
                for &object in &wait.objects {
                    objects::acquire(memory, object, thread)?;
                }
                return Ok(Some(status::WAIT_0));
            }
        }
    }
    Ok(match wait.deadline {
        Some(deadline) if now >= deadline => Some(if wait.kind == WaitKind::Delay {
            status::SUCCESS
        } else {
            status::TIMEOUT
        }),
        _ => None,
    })
}

impl Scheduler {
    pub fn spawn(&mut self, thread: GuestThread) -> usize {
        self.threads.push(thread);
        self.threads.len() - 1
    }

    pub fn by_kthread(&mut self, kthread: u32) -> Option<&mut GuestThread> {
        self.threads
            .iter_mut()
            .find(|thread| thread.block.kthread == kthread)
    }

    /// Wakes every waiting thread whose wait is now satisfied; the result goes to its r3.
    pub fn wake(&mut self, memory: &mut GuestMemory, now: u64) -> Result<(), MemoryFault> {
        for thread in &mut self.threads {
            let ThreadStatus::Waiting(wait) = &thread.status else {
                continue;
            };
            // Its registers are out on a worker that has not given them back since the wait
            // began (`System::run_parallel`): a result written now would be lost under them;
            // the next check after they are back satisfies the wait
            if thread.running {
                continue;
            }
            if let Some(result) = evaluate(memory, wait, thread.block.kthread, now)? {
                thread.state.gpr[3] = result as u64;
                thread.status = ThreadStatus::Ready;
                if let Some((since, call, caller)) = thread.waiting_since.take() {
                    let entry = self
                        .wait_profile
                        .entry((thread.block.id, call, caller))
                        .or_default();
                    entry.0 += 1;
                    entry.1 += now.saturating_sub(since);
                }
            }
        }
        Ok(())
    }

    /// Threads that could run now
    pub fn runnable_count(&self) -> usize {
        self.threads.iter().filter(|thread| thread.runnable()).count()
    }

    /// The next runnable thread after the previous one, round-robin; threads backing off
    /// (`backoff_until` after `now`) only when no other can run.
    pub fn next_runnable(&mut self, now: u64) -> Option<usize> {
        let count = self.threads.len();
        let order = |cursor: usize| (0..count).map(move |offset| (cursor + offset) % count);
        let found = order(self.cursor)
            .find(|&index| {
                let thread = &self.threads[index];
                thread.runnable() && thread.backoff_until <= now
            })
            .or_else(|| order(self.cursor).find(|&index| self.threads[index].runnable()))?;
        self.cursor = (found + 1) % count;
        Some(found)
    }

    /// The next thread host worker `worker` of `workers` may run (`GuestThread::runs_on`) that
    /// no worker runs now, round-robin from `cursor` (the worker's own); spinning threads in
    /// backoff only when nothing else is ready.
    pub fn next_runnable_for(
        &self,
        now: u64,
        worker: usize,
        workers: usize,
        cursor: &mut usize,
    ) -> Option<usize> {
        let count = self.threads.len();
        let order = |start: usize| (0..count).map(move |offset| (start + offset) % count);
        let eligible = |index: &usize| {
            let thread = &self.threads[*index];
            thread.runnable() && !thread.running && thread.runs_on(worker, workers)
        };
        let found = order(*cursor)
            .filter(eligible)
            .find(|&index| self.threads[index].backoff_until <= now)
            .or_else(|| order(*cursor).find(eligible))?;
        *cursor = (found + 1) % count;
        Some(found)
    }

    /// The earliest deadline among waiting, unsuspended threads.
    pub fn earliest_deadline(&self) -> Option<u64> {
        self.threads
            .iter()
            .filter(|thread| thread.suspend_count == 0)
            .filter_map(|thread| match &thread.status {
                ThreadStatus::Waiting(wait) => wait.deadline,
                _ => None,
            })
            .min()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::objects::{initialize, ObjectType};

    const A: u32 = 0xA000_1000;
    const B: u32 = 0xA000_1100;
    const THREAD: u32 = 0xA000_2000;

    fn wait(kind: WaitKind, deadline: Option<u64>) -> Wait {
        Wait {
            objects: vec![A, B],
            kind,
            deadline,
        }
    }

    #[test]
    fn wait_any_returns_the_signaled_index() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, A, ObjectType::SynchronizationEvent, 0).unwrap();
        initialize(&mut memory, B, ObjectType::SynchronizationEvent, 1).unwrap();
        let result = evaluate(&mut memory, &wait(WaitKind::Any, None), THREAD, 0).unwrap();
        assert_eq!(result, Some(status::WAIT_0 + 1));
        // The synchronization event was consumed
        assert_eq!(
            evaluate(&mut memory, &wait(WaitKind::Any, None), THREAD, 0).unwrap(),
            None
        );
    }

    #[test]
    fn wait_all_needs_every_object() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, A, ObjectType::NotificationEvent, 1).unwrap();
        initialize(&mut memory, B, ObjectType::NotificationEvent, 0).unwrap();
        assert_eq!(
            evaluate(&mut memory, &wait(WaitKind::All, None), THREAD, 0).unwrap(),
            None
        );
        objects::set_signal_state(&mut memory, B, 1).unwrap();
        assert_eq!(
            evaluate(&mut memory, &wait(WaitKind::All, None), THREAD, 0).unwrap(),
            Some(status::WAIT_0)
        );
    }

    #[test]
    fn deadlines_time_out_and_delays_succeed() {
        let mut memory = GuestMemory::new();
        initialize(&mut memory, A, ObjectType::NotificationEvent, 0).unwrap();
        initialize(&mut memory, B, ObjectType::NotificationEvent, 0).unwrap();
        assert_eq!(
            evaluate(&mut memory, &wait(WaitKind::Any, Some(10)), THREAD, 5).unwrap(),
            None
        );
        assert_eq!(
            evaluate(&mut memory, &wait(WaitKind::Any, Some(10)), THREAD, 10).unwrap(),
            Some(status::TIMEOUT)
        );
        let delay = Wait {
            objects: vec![],
            kind: WaitKind::Delay,
            deadline: Some(3),
        };
        assert_eq!(
            evaluate(&mut memory, &delay, THREAD, 3).unwrap(),
            Some(status::SUCCESS)
        );
    }

    #[test]
    fn timeouts_are_relative_when_negative() {
        let mut memory = GuestMemory::new();
        memory.write_u64(A, (-100i64) as u64).unwrap();
        assert_eq!(deadline(&mut memory, A, 1000).unwrap(), Some(1100));
        assert_eq!(deadline(&mut memory, 0, 1000).unwrap(), None);
    }
}
