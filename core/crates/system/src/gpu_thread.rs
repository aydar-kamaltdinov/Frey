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
use std::time::Duration;

use frey_gpu::bus::GpuBus;
use frey_gpu::command_processor::{CommandProcessor, Progress};
use frey_gpu::renderer::FrameInfo;

use crate::memory::GpuView;

mod thread_cpu_time;
use thread_cpu_time::ThreadCpuTime;

/// A wait packet whose wake-up source is not known (none expected): looked at again after this
const UNKNOWN_WAIT_POLL: Duration = Duration::from_millis(1);
/// How soon the thread looks again for GPU results the title may poll for (sample counts)
/// while it has nothing else to do: the renderer delivers them without blocking the thread
const RESULT_POLL: Duration = Duration::from_micros(200);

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
    waker: Mutex<Option<Waker>>,
    /// Guest physical page addresses that trapped on `PAGE_GPU_READ` and need on-demand
    /// materialization on the GPU thread.
    readbacks: Arc<ReadbackRequests>,
}

/// Shared queue of physical page addresses awaiting `PAGE_GPU_READ` materialization.
#[derive(Default)]
pub(crate) struct ReadbackRequests {
    pending: AtomicBool,
    pages: Mutex<frey_gpu::fast_hash::FastSet<u32>>,
}

impl ReadbackRequests {
    pub(crate) fn push(&self, physical: u32) {
        let mut pages = self.pages.lock().unwrap_or_else(|e| e.into_inner());
        if pages.insert(physical) {
            self.pending.store(true, Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn has_pending(&self) -> bool {
        self.pending.load(Ordering::Acquire)
    }

    pub(crate) fn drain_into(&self, out: &mut Vec<u32>) {
        let mut pages = self.pages.lock().unwrap_or_else(|e| e.into_inner());
        self.pending.store(false, Ordering::Release);
        out.extend(pages.drain());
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

impl GpuThread {
    /// Sets (or clears) the callback the thread calls along with waking the system thread
    pub fn set_waker(&self, waker: Option<Waker>) {
        *self.shared.waker.lock().unwrap_or_else(|e| e.into_inner()) = waker;
    }

    /// Starts the thread; the calling thread (the system loop's) is woken when an interrupt
    /// is raised (it idles in `park_timeout`).
    pub fn start(processor: Arc<Mutex<CommandProcessor>>, mut view: GpuView) -> Self {
        let shared = Arc::new(Shared::default());
        let cpu = std::thread::current();
        // Notify pollers after the fence store even if later packets keep this round
        // busy. Interrupts and the end-of-round notification still follow publication.
        let fences = shared.clone();
        view.set_fence_waker(move || wake_workers(&fences, false));
        let published = shared.clone();
        let handle = std::thread::Builder::new()
            .name("frey-gpu".into())
            .spawn(move || {
                crate::host_priority::raise_this_thread();
                let mut time_from: Option<u64> = std::env::var("FREY_GPU_TIME_FROM")
                    .ok()
                    .and_then(|v| v.parse().ok());
                let mut cpu_time = ThreadCpuTime::new();
                // CPU writes to the page a wait packet watches wake this thread
                view.wake_this_thread();
                view.set_readback_requests(published.readbacks.clone());
                let mut armed: Option<u32> = None;
                let mut consumed = 0u64;
                let mut copied_frame = 0;
                while !published.stop.load(Ordering::Acquire) {
                    let began = std::time::Instant::now();
                    let mut reset_cpu_time = false;
                    let (progress, waiting_on, results_pending) = {
                        let mut processor = processor.lock().unwrap_or_else(|e| e.into_inner());
                        let progress = processor.process(&mut view);
                        let results_pending = processor.results_pending();
                        let waiting_on =
                            processor.waiting_on.map(|wait| (wait.memory, wait.address));
                        let raised = processor.take_interrupts();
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
                        let interrupt_raised = !raised.is_empty();
                        if interrupt_raised {
                            published
                                .interrupts
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .extend(raised);
                            published.has_interrupts.store(true, Ordering::Release);
                            should_wake = true;
                        }
                        if should_wake {
                            wake_cpu(&published, &cpu, interrupt_raised);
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
                        (progress, waiting_on, results_pending)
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
                    // Sleep until an event, not a period: new packets, a register write
                    // (MMIO wakes), a CPU write to the page a wait packet watches
                    // (PAGE_WAKE), a frame asked for, the end
                    let watched = match (progress, waiting_on) {
                        (Progress::Waiting, Some((true, address))) => Some(address),
                        _ => None,
                    };
                    if watched != armed {
                        if let Some(old) = armed {
                            view.wake_on_write(old, false);
                        }
                        if let Some(address) = watched {
                            view.wake_on_write(address, true);
                        }
                        armed = watched;
                        if watched.is_some() {
                            // A write between the check and the mark woke nobody: look again
                            continue;
                        }
                    }
                    if published.readbacks.has_pending() {
                        continue;
                    }
                    let slept = std::time::Instant::now();
                    match (progress, waiting_on) {
                        _ if results_pending => std::thread::park_timeout(RESULT_POLL),
                        (Progress::Idle, _) | (Progress::Waiting, Some(_)) => std::thread::park(),
                        // A wait without a known source (none expected): looked at again soon
                        (Progress::Waiting, None) => std::thread::park_timeout(UNKNOWN_WAIT_POLL),
                    }
                    let slept = slept.elapsed().as_nanos() as u64;
                    match (progress, waiting_on) {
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
