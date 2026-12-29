// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The GPU command processor (and renderer) on its own host thread, beside the CPU (`wanted`:
//! on in the Android app, `FREY_GPU_THREAD=1` on the desktop; otherwise the system loop runs
//! it between CPU turns).
//!
//! The thread owns nothing the CPU needs: the processor stays behind its mutex (the system and
//! tools lock it now and then), memory is reached through a `GpuView`. Handing work over:
//! - CPU → GPU: the title writes the ring, then CP_RB_WPTR through the MMIO window; the write
//!   wakes the thread (`kick`); it sleeps until such an event, not for a period (wait packets:
//!   the CPU's write to the watched page or register wakes it, `PAGE_WAKE`).
//! - GPU → CPU: interrupts (each a processor mask) are collected here and the frame number
//!   published; the system loop takes them (`take_interrupts`, `frames`) and queues the
//!   title's callbacks.
//!   Fences and other memory the GPU writes are ordered before them by the atomics' release.
//! - The shown picture: asked for with `latest_frame`, copied by the thread after its next
//!   round (the app never waits for the processor's lock while it works).
//!
//! Runs are no longer repeatable to the instruction: debugging that needs that (recordings,
//! replays, watches) stays single-threaded.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use frey_gpu::bus::GpuBus;
use frey_gpu::command_processor::{CommandProcessor, Progress, WaitState};
use frey_gpu::renderer::FrameInfo;

use crate::memory::GpuView;

mod thread_cpu_time;
use thread_cpu_time::ThreadCpuTime;

/// One guest TickCount period for a renderer without completion notification
/// or a packet without a known wake source. Any kick interrupts the wait.
const UNOBSERVED_WAIT: Duration = Duration::from_nanos(
    crate::kernel::timers::TICKS_PER_MILLISECOND * crate::kernel::time::NANOS_PER_TICK,
);

/// Whether runs should use the GPU thread: env `FREY_GPU_THREAD` 1 / 0, else on in the
/// Android app (speed) and off on the desktop (repeatable runs for debugging)
pub fn wanted() -> bool {
    match std::env::var("FREY_GPU_THREAD").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => cfg!(target_os = "android"),
    }
}

/// What the thread publishes for the system loop
#[derive(Default)]
struct Shared {
    stop: AtomicBool,
    /// Processor masks of INTERRUPT packets not taken yet (rare: a lock, not an atomic count)
    interrupts: Mutex<Vec<u32>>,
    has_interrupts: AtomicBool,
    frames: AtomicU64,
    /// The app wants the renderer's latest frame (`latest_frame`)
    want_frame: AtomicBool,
    latest: Mutex<Option<Frame>>,
    /// Frame vectors the app is done with, filled again by later frames
    spare: Mutex<Vec<Vec<u8>>>,
    /// Time spent sleeping with an empty ring
    idle_nanos: AtomicU64,
    /// Time spent sleeping on a wait packet, by what it waits for (memory or register
    /// address): rounds, nanoseconds
    waits: Mutex<frey_gpu::fast_hash::FastMap<(bool, u32), (u64, u64)>>,
    /// Wall time spent on rounds (commands, renderer, driver waits), excluding explicit parks
    busy_nanos: AtomicU64,
    /// Actual host CPU time consumed by the worker since its timing baseline
    cpu_nanos: AtomicU64,
    /// False before the first sample or when the thread CPU clock is unavailable
    cpu_time_available: AtomicBool,
    /// Called with the system thread's wake-up (argument: `true` when GPU interrupts were
    /// raised, `false` when only ring progress moved)
    waker: Mutex<Option<WorkerWaker>>,
    /// Guest physical page addresses that trapped on `PAGE_GPU_READ` and need on-demand
    /// materialization on the GPU thread.
    readbacks: Arc<ReadbackRequests>,
}

/// Shared queue of physical page addresses awaiting `PAGE_GPU_READ` materialization.
#[derive(Default)]
pub(crate) struct ReadbackRequests {
    pending: AtomicBool,
    queue: Mutex<ReadbackBatch>,
}

/// Timestamp the first request for each page. A second CPU waiting on
/// the same page shares the request and must not move its start time.
#[derive(Default)]
struct ReadbackBatch {
    pages: frey_gpu::fast_hash::FastMap<u32, Instant>,
    dequeued: u64,
    batches: u64,
    elapsed: Duration,
    longest: Duration,
}

impl ReadbackRequests {
    pub(crate) fn push(&self, physical: u32) {
        let mut batch = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if let std::collections::hash_map::Entry::Vacant(slot) = batch.pages.entry(physical) {
            slot.insert(Instant::now());
            self.pending.store(true, Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn has_pending(&self) -> bool {
        self.pending.load(Ordering::Acquire)
    }

    pub(crate) fn drain_into(&self, out: &mut Vec<u32>) {
        let mut batch = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        self.pending.store(false, Ordering::Release);
        let now = Instant::now();
        batch.batches += u64::from(!batch.pages.is_empty());
        batch.dequeued += batch.pages.len() as u64;
        let ReadbackBatch {
            pages,
            elapsed,
            longest,
            ..
        } = &mut *batch;
        out.extend(pages.drain().map(|(address, since)| {
            let time = now.duration_since(since);
            *elapsed += time;
            *longest = (*longest).max(time);
            address
        }));
    }

    fn report(&self) -> String {
        let batch = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        format!(
            "  GPU readback queue: {} pages in {} batches, {:.3} ms mean, {:.2} ms longest before dequeue",
            batch.dequeued,
            batch.batches,
            batch.elapsed.as_secs_f64() * 1e3 / batch.dequeued.max(1) as f64,
            batch.longest.as_secs_f64() * 1e3,
        )
    }
}

/// Handle given to `GuestMemory` so guest CPU threads can request on-demand GPU readbacks
/// without ever locking the command processor on a CPU thread.
#[derive(Clone)]
pub(crate) struct ReadbackQueue {
    requests: Arc<ReadbackRequests>,
    thread: std::thread::Thread,
}

impl ReadbackQueue {
    #[cfg(test)]
    pub(crate) fn for_test() -> (Self, Arc<ReadbackRequests>) {
        let requests = Arc::new(ReadbackRequests::default());
        (
            Self {
                requests: requests.clone(),
                thread: std::thread::current(),
            },
            requests,
        )
    }

    pub(crate) fn request(&self, physical: u32) {
        self.requests.push(physical);
        self.thread.unpark();
    }
}

/// A wake-up callback for threads waiting on GPU progress (`true`: interrupt raised)
pub type Waker = Arc<dyn Fn(bool) + Send + Sync>;

/// The GPU owns the callback through Shared::waker. Its mutex serializes
/// calls and replacement, so a private memory view need only be Send.
pub(crate) type WorkerWaker = Box<dyn Fn(bool) + Send>;

fn wake_cpu(shared: &Shared, cpu: &std::thread::Thread, interrupt_raised: bool) {
    cpu.unpark();
    wake_workers(shared, interrupt_raised);
}

fn wake_workers(shared: &Shared, interrupt_raised: bool) {
    if let Some(waker) = shared
        .waker
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    {
        waker(interrupt_raised);
    }
}

/// The completed guest swap and its RGBA8 front buffer.
type Frame = (FrameInfo, Vec<u8>);

/// Spare frame vectors kept for reuse at most
const SPARE_FRAMES: usize = 4;

fn recycle(shared: &Shared, rgba: Vec<u8>) {
    let mut spare = shared.spare.lock().unwrap_or_else(|e| e.into_inner());
    if spare.len() < SPARE_FRAMES && rgba.capacity() > 0 {
        spare.push(rgba);
    }
}

pub struct GpuThread {
    shared: Arc<Shared>,
    handle: Option<JoinHandle<()>>,
}

/// Compare against the same masked word as WAIT_REG_MEM. The packet decoder
/// already normalized the physical address and GpuBus reads guest-endian words.
/// A pending GPU effect may shadow RAM, so leave that case to the result poll.
fn wait_changed(view: &mut GpuView, wait: WaitState, results_pending: bool) -> bool {
    let word = if wait.memory {
        if results_pending {
            return false;
        }
        view.read_physical(wait.address)
    } else {
        view.registers().get(wait.address)
    };
    word & wait.mask != wait.value
}

impl GpuThread {
    /// Sets (or clears) the callback the thread calls along with waking the system thread
    pub fn set_waker(&self, waker: Option<Waker>) {
        self.set_worker_waker(waker.map(|wake| Box::new(move |irq| wake(irq)) as WorkerWaker));
    }

    pub(crate) fn set_worker_waker(&self, waker: Option<WorkerWaker>) {
        *self.shared.waker.lock().unwrap_or_else(|e| e.into_inner()) = waker;
    }

    /// Starts the thread; the calling thread (the system loop's) is woken when an interrupt
    /// is raised (it idles in `park_timeout`).
    pub fn start(processor: Arc<Mutex<CommandProcessor>>, mut view: GpuView) -> Self {
        let shared = Arc::new(Shared::default());
        let cpu = std::thread::current();
        // Notify the CPU at each effect's completion point. The next draw may keep
        // this round busy long after the CPU can observe the fence or CP_INT_STATUS.
        let fences = shared.clone();
        view.set_fence_waker(move || wake_workers(&fences, false));
        let irq = shared.clone();
        let host = cpu.clone();
        view.set_interrupt_waker(move |mask, frames| {
            irq.frames.store(frames, Ordering::Release);
            let first = {
                let mut queue = irq.interrupts.lock().unwrap_or_else(|e| e.into_inner());
                queue.push(mask);
                irq.has_interrupts.store(true, Ordering::Release);
                queue.len() == 1
            };
            if first {
                wake_cpu(&irq, &host, true);
            }
        });
        let published = shared.clone();
        let handle = std::thread::Builder::new()
            .name("frey-gpu".into())
            .spawn(move || {
                crate::host_priority::raise_this_thread();
                let mut time_from: Option<u64> = std::env::var("FREY_GPU_TIME_FROM")
                    .ok()
                    .and_then(|v| v.parse().ok());
                let mut cpu_time = ThreadCpuTime::new();
                let mut worker = view.register_worker();
                view.set_readback_requests(published.readbacks.clone());
                // Hand off any masks left by earlier single-threaded processing first.
                {
                    let mut processor = processor.lock().unwrap_or_else(|e| e.into_inner());
                    for mask in processor.take_interrupts() {
                        view.publish_interrupt(mask, processor.frames);
                    }
                }
                let mut consumed = 0u64;
                let mut copied_frame = 0;
                while !published.stop.load(Ordering::Acquire) {
                    let began = std::time::Instant::now();
                    let mut reset_cpu_time = false;
                    let (progress, waiting_on, results_pending, result_wake) = {
                        let mut processor = processor.lock().unwrap_or_else(|e| e.into_inner());
                        let progress = processor.process(&mut view);
                        let results_pending = processor.results_pending();
                        let waiting_on = processor.waiting_on;
                        // A completed query or memory export may reach the CPU on a later idle
                        // poll, after its packets and interrupts were already consumed.
                        let mut should_wake = view.take_data_written();
                        // Packets done: fences and read pointers moved, a polling CPU thread
                        // has something new to see
                        if processor.statistics.ring_consumed != consumed {
                            consumed = processor.statistics.ring_consumed;
                            should_wake = true;
                        }
                        published.frames.store(processor.frames, Ordering::Release);
                        // FREY_GPU_TIME_FROM=<frame>: the time report covers frames from there on
                        if Some(processor.frames)
                            == time_from
                                .take_if(|from| *from <= processor.frames)
                                .map(|_| processor.frames)
                        {
                            published.busy_nanos.store(0, Ordering::Relaxed);
                            published.idle_nanos.store(0, Ordering::Relaxed);
                            published
                                .waits
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .clear();
                            reset_cpu_time = true;
                        }
                        if should_wake {
                            wake_cpu(&published, &cpu, false);
                        }
                        if processor.frames > copied_frame
                            && published.want_frame.swap(false, Ordering::AcqRel)
                        {
                            let mut rgba = published
                                .spare
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .pop()
                                .unwrap_or_default();
                            let frame = processor.renderer.as_mut().and_then(|renderer| {
                                renderer.latest_frame_after(Some(copied_frame), &mut rgba)
                            });
                            match frame {
                                Some(frame) => {
                                    copied_frame = frame.sequence;
                                    let old = published
                                        .latest
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .replace((frame, rgba));
                                    // A frame the app never took: its vector goes back
                                    if let Some((_, rgba)) = old {
                                        recycle(&published, rgba);
                                    }
                                }
                                None => {
                                    recycle(&published, rgba);
                                    published.want_frame.store(true, Ordering::Release)
                                }
                            }
                        }
                        let result_wake = results_pending
                            && processor
                                .renderer
                                .as_mut()
                                .is_some_and(|renderer| renderer.arm_result_wake());
                        (progress, waiting_on, results_pending, result_wake)
                    };
                    published
                        .busy_nanos
                        .fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    match cpu_time.finish_round(reset_cpu_time) {
                        Some(nanos) => {
                            published.cpu_nanos.store(nanos, Ordering::Relaxed);
                            published.cpu_time_available.store(true, Ordering::Release);
                        }
                        None => published.cpu_time_available.store(false, Ordering::Release),
                    }
                    let wait_key = waiting_on.map(|wait| (wait.memory, wait.address));
                    // Sleep until an event, not a period: new packets, a register write
                    // (MMIO wakes), a CPU write to the word a wait packet watches
                    // (PAGE_WAKE), a frame asked for, the end
                    let watched = match (progress, wait_key) {
                        (Progress::Waiting, Some((true, address))) => Some(address),
                        _ => None,
                    };
                    // A store before registration woke nobody. Only a pending
                    // renderer effect can hide the value from the RAM recheck
                    // below and require processing the packet a second time.
                    if worker.watch(watched) && results_pending {
                        continue;
                    }
                    // A blocking renderer call can consume the shutdown unpark token.
                    if published.stop.load(Ordering::Acquire) || published.readbacks.has_pending() {
                        continue;
                    }
                    // Recheck both new and existing watches. Renderer work after the
                    // packet read can consume a store's unpark token, and the
                    // processor can publish a register without a CPU MMIO kick.
                    if progress == Progress::Waiting
                        && waiting_on
                            .is_some_and(|wait| wait_changed(&mut view, wait, results_pending))
                    {
                        continue;
                    }
                    let slept = std::time::Instant::now();
                    match (progress, wait_key) {
                        _ if results_pending && !result_wake => {
                            std::thread::park_timeout(UNOBSERVED_WAIT)
                        }
                        (Progress::Idle, _) | (Progress::Waiting, Some(_)) => std::thread::park(),
                        // A wait without a known source (none expected): looked at again soon
                        (Progress::Waiting, None) => std::thread::park_timeout(UNOBSERVED_WAIT),
                    }
                    let slept = slept.elapsed().as_nanos() as u64;
                    match (progress, wait_key) {
                        (Progress::Waiting, Some(key)) => {
                            let mut waits =
                                published.waits.lock().unwrap_or_else(|e| e.into_inner());
                            let entry = waits.entry(key).or_default();
                            entry.0 += 1;
                            entry.1 += slept;
                        }
                        _ => {
                            published.idle_nanos.fetch_add(slept, Ordering::Relaxed);
                        }
                    }
                }
            })
            .expect("GPU thread");
        Self {
            shared,
            handle: Some(handle),
        }
    }

    /// The ring has new packets (CP_RB_WPTR written)
    pub fn kick(&self) {
        if let Some(handle) = &self.handle {
            handle.thread().unpark();
        }
    }

    /// The thread's handle, for waking it from the MMIO window (`kick`)
    pub fn thread(&self) -> Option<std::thread::Thread> {
        self.handle.as_ref().map(|handle| handle.thread().clone())
    }

    /// Queue through which guest CPU threads request on-demand GPU readbacks.
    pub(crate) fn readback_queue(&self) -> Option<ReadbackQueue> {
        self.handle.as_ref().map(|handle| ReadbackQueue {
            requests: self.shared.readbacks.clone(),
            thread: handle.thread().clone(),
        })
    }

    /// Lock-free check whether GPU interrupts are queued for `service_graphics`.
    #[inline]
    pub fn has_interrupts(&self) -> bool {
        self.shared.has_interrupts.load(Ordering::Acquire)
    }

    /// Interrupts raised since the last call
    pub fn take_interrupts(&self) -> Vec<u32> {
        let mut guard = self
            .shared
            .interrupts
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.shared.has_interrupts.store(false, Ordering::Release);
        std::mem::take(&mut *guard)
    }

    /// The renderer's latest frame copied since the last call, if any; asks for the next one
    pub fn latest_frame(&self) -> Option<Frame> {
        self.shared.want_frame.store(true, Ordering::Release);
        self.kick();
        self.shared
            .latest
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    /// Where the thread's time went: working, idle with an empty ring, and waiting on each wait
    /// packet's address (the longest first)
    pub fn time_report(&self) -> Vec<String> {
        let ms = |nanos: u64| nanos as f64 / 1e6;
        let mut lines = vec![format!(
            "gpu thread: working {:.0} ms, ring empty {:.0} ms",
            ms(self.shared.busy_nanos.load(Ordering::Relaxed)),
            ms(self.shared.idle_nanos.load(Ordering::Relaxed))
        )];
        lines.push(match self.cpu_nanos() {
            Some(nanos) => format!("  host worker CPU time: {:.0} ms", ms(nanos)),
            None => "  host worker CPU time: unavailable".to_string(),
        });
        lines.push(format!("  {}", crate::host_priority::report()));
        lines.push(format!("  {}", crate::memory::watch_costs_report()));
        lines.push(self.shared.readbacks.report());
        let mut waits: Vec<_> = self
            .shared
            .waits
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(&key, &value)| (key, value))
            .collect();
        waits.sort_by_key(|(_, (_, nanos))| std::cmp::Reverse(*nanos));
        for ((memory, address), (rounds, nanos)) in waits.into_iter().take(8) {
            lines.push(format!(
                "  waiting on {} {address:08X}: {:.0} ms in {rounds} sleeps",
                if memory { "memory" } else { "register" },
                ms(nanos)
            ));
        }
        lines
    }

    /// Wall time inside command-processing rounds, not hardware GPU busy time
    pub fn busy_nanos(&self) -> u64 {
        self.shared.busy_nanos.load(Ordering::Relaxed)
    }

    /// Actual host CPU time used by this worker, sampled after completed rounds. This
    /// includes command processing and driver CPU work, not hardware GPU execution time.
    pub fn cpu_nanos(&self) -> Option<u64> {
        self.shared
            .cpu_time_available
            .load(Ordering::Acquire)
            .then(|| self.shared.cpu_nanos.load(Ordering::Relaxed))
    }

    /// Gives a shown frame's vector back for a later frame
    pub fn recycle(&self, rgba: Vec<u8>) {
        recycle(&self.shared, rgba);
    }

    /// Frames the command processor has finished
    pub fn frames(&self) -> u64 {
        self.shared.frames.load(Ordering::Acquire)
    }
}

impl Drop for GpuThread {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod time_report_tests {
    use super::*;

    #[test]
    fn readback_queue_counts_one_wait_per_page_in_each_batch() {
        let queue = ReadbackRequests::default();
        let mut ready = Vec::new();
        for _ in 0..2 {
            queue.push(0x1000);
            queue.push(0x1000);
            assert!(queue.has_pending());
            queue.drain_into(&mut ready);
            assert!(!queue.has_pending());
        }
        assert_eq!(ready, [0x1000, 0x1000]);
        let batch = queue.queue.lock().unwrap();
        assert_eq!((batch.dequeued, batch.batches), (2, 2));
    }

    #[test]
    fn cpu_time_is_optional_and_separate_from_round_wall_time() {
        let thread = GpuThread {
            shared: Arc::new(Shared::default()),
            handle: None,
        };
        assert_eq!(thread.cpu_nanos(), None);
        assert!(thread
            .time_report()
            .iter()
            .any(|line| line.contains("CPU time: unavailable")));
        thread
            .shared
            .busy_nanos
            .store(100_000_000, Ordering::Relaxed);
        thread.shared.cpu_nanos.store(42_000_000, Ordering::Relaxed);
        thread
            .shared
            .cpu_time_available
            .store(true, Ordering::Release);
        assert_eq!(thread.cpu_nanos(), Some(42_000_000));
        let lines = thread.time_report();
        assert!(lines[0].contains("working 100 ms"));
        assert!(lines[1].contains("CPU time: 42 ms"));
        thread
            .shared
            .cpu_time_available
            .store(false, Ordering::Release);
        assert_eq!(thread.cpu_nanos(), None);
    }
}

#[cfg(test)]
mod result_wake_tests {
    use super::*;
    use frey_gpu::renderer::{Draw, Renderer};
    use std::sync::mpsc;

    #[test]
    fn shutdown_survives_a_renderer_consuming_the_unpark_token() {
        struct BlockingIdle(mpsc::Sender<std::thread::Thread>);
        impl Renderer for BlockingIdle {
            fn draw(&mut self, _: &mut dyn GpuBus, _: &Draw) -> Result<(), String> {
                Ok(())
            }

            fn idle(&mut self, _: &mut dyn GpuBus) {
                self.0.send(std::thread::current()).unwrap();
                std::thread::park();
            }
        }
        let timeout = Duration::from_secs(2);
        let (entered, waiting) = mpsc::channel();
        let mut memory = crate::memory::GuestMemory::new();
        let mut processor = CommandProcessor::default();
        processor.renderer = Some(Box::new(BlockingIdle(entered)));
        let gpu = GpuThread::start(Arc::new(Mutex::new(processor)), memory.gpu_view());
        let worker = waiting.recv_timeout(timeout).unwrap();
        let (finished, stopped) = mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                drop(gpu);
                let _ = finished.send(());
            });
            if stopped.recv_timeout(timeout).is_err() {
                worker.unpark(); // Let the join complete even on regression.
                panic!("GPU worker parked again after shutdown");
            }
        });
    }

    #[test]
    fn fence_wakes_pollers_after_the_store_and_before_the_next_packet() {
        use frey_gpu::pm4::opcodes::{EVENT_WRITE_SHD, MEM_WRITE};
        use frey_gpu::registers::CP_RB_WPTR;

        let mut memory = crate::memory::GuestMemory::new();
        let mut bus = memory.gpu_view();
        let mut observer = memory.gpu_view();
        let (send, wakes) = mpsc::channel();
        bus.set_fence_waker(move || {
            send.send(observer.read_physical(0x2000)).unwrap();
        });
        let packets = [
            0xc002_0000 | (u32::from(EVENT_WRITE_SHD) << 8),
            3,
            0x2002,
            7,
            0xc001_0000 | (u32::from(MEM_WRITE) << 8),
            0x2002,
            9,
        ];
        for (i, &word) in packets.iter().enumerate() {
            bus.write_physical(0x1000 + 4 * i as u32, word);
        }
        let mut cp = CommandProcessor::default();
        cp.set_ring(0x1000, 64);
        bus.registers().set(CP_RB_WPTR, packets.len() as u32);
        assert_eq!(cp.process(&mut bus), Progress::Idle);
        assert_eq!(wakes.try_iter().collect::<Vec<_>>(), [7]);
        assert_eq!(bus.read_physical(0x2000), 9);
        assert!(bus.take_data_written());
    }

    struct DeferredResult {
        ready: Arc<AtomicBool>,
        polled: mpsc::Sender<()>,
    }

    impl Renderer for DeferredResult {
        fn draw(&mut self, _: &mut dyn GpuBus, _: &Draw) -> Result<(), String> {
            Ok(())
        }

        fn idle(&mut self, bus: &mut dyn GpuBus) {
            if self.ready.swap(false, Ordering::AcqRel) {
                bus.write_physical(0x2000, 0x1234);
            }
            self.polled.send(()).unwrap();
        }
    }

    fn wait_for_guest_store(packet_address: u32, writeback: u32) {
        use frey_gpu::pm4::opcodes::{MEM_WRITE, WAIT_REG_MEM};

        let mut memory = crate::memory::GuestMemory::new();
        let packets = [
            0xc004_0000 | (u32::from(WAIT_REG_MEM) << 8),
            0x13, // equality in memory
            packet_address,
            1,
            u32::MAX,
            0,
            0xc001_0000 | (u32::from(MEM_WRITE) << 8),
            0x4000,
            7,
        ];
        for (i, &word) in packets.iter().enumerate() {
            memory.write_physical(0x1000 + 4 * i as u32, word);
        }
        memory.write_physical(writeback, u32::MAX);
        memory
            .registers()
            .publish_ring_pointer(packets.len() as u32);
        let mut cp = CommandProcessor::default();
        cp.set_ring(0x1000, 64);
        cp.read_pointer_writeback = Some(writeback);
        let (polled, polls) = mpsc::channel();
        cp.renderer = Some(Box::new(DeferredResult {
            ready: Arc::default(),
            polled,
        }));
        let gpu = GpuThread::start(Arc::new(Mutex::new(cp)), memory.gpu_view());
        let timeout = Duration::from_secs(2);
        // The worker verifies RAM after installing PAGE_WAKE, without
        // requiring a second idle call to close the registration race.
        polls.recv_timeout(timeout).unwrap();
        assert_eq!(memory.read_physical(writeback), 0);
        // Allow spurious wakes, but a write-back must not keep the worker running.
        let mut extra = 0;
        while polls.recv_timeout(Duration::from_millis(10)).is_ok() {
            extra += 1;
            assert!(extra < 8, "the GPU keeps waking itself");
        }
        memory.write_physical(0x2000, 1);
        polls
            .recv_timeout(timeout)
            .expect("the watched word must wake the GPU");
        drop(gpu);
        assert_eq!(memory.read_physical(0x4000), 7);
        assert_eq!(memory.read_physical(writeback), packets.len() as u32);
    }

    #[test]
    fn ring_pointer_on_wait_page_does_not_wake_the_gpu_repeatedly() {
        wait_for_guest_store(0x2002, 0x2004);
    }

    #[test]
    fn wait_watches_the_same_physical_word_it_tests() {
        wait_for_guest_store(0xe000_2002, 0x5000);
    }

    #[test]
    fn a_watched_word_is_rechecked_after_the_renderer_consumes_its_wake() {
        publish_during_idle(2);
    }

    #[test]
    fn a_store_before_the_first_watch_is_seen_without_a_kick() {
        publish_during_idle(1);
    }

    fn publish_during_idle(publish_on: usize) {
        use frey_gpu::pm4::opcodes::{MEM_WRITE, WAIT_REG_MEM};

        struct PublishOnRetry {
            publish_on: usize,
            rounds: usize,
            completed: mpsc::Sender<()>,
        }

        impl Renderer for PublishOnRetry {
            fn draw(&mut self, _: &mut dyn GpuBus, _: &Draw) -> Result<(), String> {
                Ok(())
            }

            fn idle(&mut self, bus: &mut dyn GpuBus) {
                self.rounds += 1;
                if self.rounds < self.publish_on {
                    // Request another round after the first watch is installed.
                    std::thread::current().unpark();
                } else if self.rounds == self.publish_on {
                    bus.write_physical(0x2000, 0x1234_5678);
                    // Coalesce any store notification and consume the token
                    // here, as a blocking renderer can do before returning.
                    std::thread::current().unpark();
                    std::thread::park();
                } else if bus.read_physical(0x4000) == 7 {
                    let _ = self.completed.send(());
                }
            }
        }

        let mut memory = crate::memory::GuestMemory::new();
        let packets = [
            0xc004_0000 | (u32::from(WAIT_REG_MEM) << 8),
            0x13, // memory equality, masked second byte
            0xe000_2002,
            0x0034_0000,
            0x00ff_0000,
            0,
            0xc001_0000 | (u32::from(MEM_WRITE) << 8),
            0x4000,
            7,
        ];
        for (i, &word) in packets.iter().enumerate() {
            memory.write_physical(0x1000 + 4 * i as u32, word);
        }
        memory
            .registers()
            .publish_ring_pointer(packets.len() as u32);
        let mut cp = CommandProcessor::default();
        cp.set_ring(0x1000, 64);
        let (completed, result) = mpsc::channel();
        cp.renderer = Some(Box::new(PublishOnRetry {
            publish_on,
            rounds: 0,
            completed,
        }));
        let gpu = GpuThread::start(Arc::new(Mutex::new(cp)), memory.gpu_view());
        result
            .recv_timeout(Duration::from_secs(2))
            .expect("the next packet must run without an external kick");
        drop(gpu);
    }

    #[test]
    fn unmasked_bits_and_held_effects_do_not_trigger_memory_retries() {
        let mut memory = crate::memory::GuestMemory::new();
        let mut view = memory.gpu_view();
        let wait = WaitState {
            memory: true,
            address: 0x2000,
            mask: 0x00ff_0000,
            value: 0x0034_0000,
            function: 3,
            reference: 0,
        };
        memory.write_physical(wait.address, 0x1234_5678);
        assert!(!wait_changed(&mut view, wait, false));
        memory.write_physical(wait.address, 0x1200_5678);
        assert!(wait_changed(&mut view, wait, false));
        assert!(!wait_changed(&mut view, wait, true));
    }

    #[test]
    fn a_register_updated_after_the_wait_check_needs_no_external_kick() {
        use frey_gpu::pm4::opcodes::WAIT_REG_MEM;
        use frey_gpu::registers::CP_RB_RPTR;

        // A new ring starts at zero. The first blocked round publishes its
        // pointer after testing the old register, without a CPU MMIO write.
        let mut memory = crate::memory::GuestMemory::new();
        let mut cp = CommandProcessor::default();
        cp.set_ring(0x1000, 64);
        memory.registers().set(CP_RB_RPTR, u32::MAX);
        let wait = [
            0xc004_0000 | (u32::from(WAIT_REG_MEM) << 8),
            3,
            CP_RB_RPTR,
            0,
            u32::MAX,
            0,
        ];
        for (i, &word) in wait.iter().enumerate() {
            memory.write_physical(0x1000 + 4 * i as u32, word);
        }
        memory.registers().publish_ring_pointer(wait.len() as u32);
        let (polled, polls) = mpsc::channel();
        cp.renderer = Some(Box::new(DeferredResult {
            ready: Arc::default(),
            polled,
        }));
        let gpu = GpuThread::start(Arc::new(Mutex::new(cp)), memory.gpu_view());
        let timeout = Duration::from_secs(2);
        polls.recv_timeout(timeout).unwrap();
        polls
            .recv_timeout(timeout)
            .expect("register publication must resume the ring");
        drop(gpu);
        assert_eq!(memory.registers().get(CP_RB_RPTR), wait.len() as u32);
    }

    #[test]
    fn deferred_gpu_results_wake_cpu_pollers_on_an_empty_ring() {
        let mut memory = crate::memory::GuestMemory::new();
        let mut cp = CommandProcessor::default();
        cp.set_ring(0x1000, 64);
        cp.read_pointer_writeback = Some(0x3000);
        let ready = Arc::new(AtomicBool::new(false));
        let (polled, polls) = mpsc::channel();
        cp.renderer = Some(Box::new(DeferredResult {
            ready: ready.clone(),
            polled,
        }));
        let gpu = GpuThread::start(Arc::new(Mutex::new(cp)), memory.gpu_view());
        let timeout = Duration::from_secs(3);
        polls.recv_timeout(timeout).unwrap();
        let (wake, wakes) = mpsc::channel();
        gpu.set_waker(Some(Arc::new(move |_interrupt| wake.send(()).unwrap())));

        ready.store(true, Ordering::Release);
        gpu.kick();
        wakes
            .recv_timeout(timeout)
            .expect("a renderer result must wake a CPU polling it");
        polls.recv_timeout(timeout).unwrap();
        gpu.kick();
        polls.recv_timeout(timeout).unwrap();
        drop(gpu);
        assert!(
            wakes.try_recv().is_err(),
            "an unchanged read pointer is not a new result"
        );
        assert_eq!(memory.gpu_view().read_physical(0x2000), 0x1234);
    }
}
