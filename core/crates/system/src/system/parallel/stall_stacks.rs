// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Host stacks of a long quantum, for the freeze journal.
//!
//! Why: in Fable II on the phone a worker stayed on its core 35–46 ms while its guest thread
//! retired only 98–5300 instructions (no compiles, no slow accesses, no wait for the kernel's
//! lock). Counters could not say where that time went. A watcher thread now looks at the
//! workers every `LOOK_EVERY`; a quantum running past `SAMPLE_AFTER` gets a signal, and the
//! handler copies the host pc, link register and frame-pointer chain of the worker. When the
//! quantum ends, the worker turns the copies into `module+offset` frames for the journal
//! (`llvm-symbolizer --obj=<unstripped library> <offset>` names them offline). Only addresses
//! in the worker's JIT mapping are labelled as generated guest code.
//!
//! The handler only reads registers, the worker's own stack (checked against the stack's
//! bounds: from the interrupted sp to the top noted at `register`) and stores atomics: it is
//! async-signal-safe. Only aarch64 Linux/Android and macOS take samples; elsewhere nothing
//! happens.
//!
//! A diagnostic, off unless `FREY_STALL_STACKS=1`: the watcher wakes every `LOOK_EVERY` for
//! the whole run, which a normal run should not pay for.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

use super::{now, DOING_NAMES, WORKERS, WORKER_STATES};

/// A quantum this old gets its first sample
const SAMPLE_AFTER: u64 = 15_000_000;
/// How often the watcher looks at the workers (also the least time between two samples)
const LOOK_EVERY: Duration = Duration::from_millis(4);
/// Samples kept for one quantum
const SAMPLES: usize = 10;
/// Frames kept for one sample: pc, link register, then return addresses of the frame chain
const FRAMES: usize = 24;

/// One worker's samples of its current quantum
struct Slot {
    stack_bottom: AtomicU64,
    /// Highest stack address of the worker (frames walked stay below it)
    stack_top: AtomicU64,
    /// When the current quantum began (`now()`; 0: none)
    began: AtomicU64,
    /// Samples taken in this quantum (the handler counts up; may pass `SAMPLES`: not kept)
    taken: AtomicUsize,
    /// Per sample: `now()` it was taken, what the worker did then, frame count, frames
    at: [AtomicU64; SAMPLES],
    doing: [AtomicU64; SAMPLES],
    depth: [AtomicUsize; SAMPLES],
    frames: [[AtomicU64; FRAMES]; SAMPLES],
}

impl Slot {
    const fn new() -> Self {
        Slot {
            stack_bottom: AtomicU64::new(0),
            stack_top: AtomicU64::new(0),
            began: AtomicU64::new(0),
            taken: AtomicUsize::new(0),
            at: [const { AtomicU64::new(0) }; SAMPLES],
            doing: [const { AtomicU64::new(0) }; SAMPLES],
            depth: [const { AtomicUsize::new(0) }; SAMPLES],
            frames: [const { [const { AtomicU64::new(0) }; FRAMES] }; SAMPLES],
        }
    }
}

static SLOTS: [Slot; WORKERS] = [const { Slot::new() }; WORKERS];

thread_local! {
    /// The worker slot of this host thread (`usize::MAX`: none); read by the signal handler
    static SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// Whether this host can take samples
const SUPPORTED: bool = cfg!(all(
    target_arch = "aarch64",
    any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos"
    )
));

// The watcher holds this lock while signalling, and workers unregister before exiting.
static OWNERS: Mutex<[usize; WORKERS]> = Mutex::new([0; WORKERS]);
static ACTIVE: Condvar = Condvar::new();

#[cfg(target_os = "macos")]
fn stack_bounds() -> Option<(u64, u64)> {
    unsafe {
        let thread = libc::pthread_self();
        let end = libc::pthread_get_stackaddr_np(thread) as u64;
        let size = libc::pthread_get_stacksize_np(thread) as u64;
        Some((end.checked_sub(size)?, end))
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn stack_bounds() -> Option<(u64, u64)> {
    unsafe {
        let mut attr = std::mem::MaybeUninit::uninit();
        if libc::pthread_getattr_np(libc::pthread_self(), attr.as_mut_ptr()) != 0 {
            return None;
        }
        let mut attr = attr.assume_init();
        let mut addr = std::ptr::null_mut();
        let mut size = 0;
        let result = libc::pthread_attr_getstack(&attr, &mut addr, &mut size);
        libc::pthread_attr_destroy(&mut attr);
        if result != 0 {
            return None;
        }
        let start = addr as u64;
        Some((start, start.checked_add(size as u64)?))
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "android")))]
fn stack_bounds() -> Option<(u64, u64)> {
    None
}

pub(super) struct Registration {
    worker: usize,
    // Registration and deregistration affect the calling thread's signal handler.
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

/// Whether the workers take stall stacks (env `FREY_STALL_STACKS=1`): a diagnostic, off by
/// default; the caller asks before `register`
pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("FREY_STALL_STACKS").is_ok_and(|value| value == "1"))
}

pub(super) fn register(worker: usize) -> Option<Registration> {
    if !SUPPORTED || worker >= WORKERS {
        return None;
    }
    thread_local! { static BOUNDS: Option<(u64,u64)> = stack_bounds(); }
    let (low, high) = BOUNDS.with(|bounds| *bounds)?;
    let mut owners = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
    if owners[worker] != 0 {
        return None;
    }
    start_watcher();
    let slot = &SLOTS[worker];
    slot.stack_bottom.store(low, Ordering::Relaxed);
    slot.stack_top.store(high, Ordering::Relaxed);
    SLOT.with(|s| s.set(worker));
    owners[worker] = unsafe { libc::pthread_self() } as usize;
    if owners.iter().filter(|id| **id != 0).count() == 1 {
        ACTIVE.notify_one();
    }
    Some(Registration {
        worker,
        _thread: std::marker::PhantomData,
    })
}

impl Drop for Registration {
    fn drop(&mut self) {
        let mut owners = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
        SLOT.with(|s| s.set(usize::MAX));
        SLOTS[self.worker].began.store(0, Ordering::Release);
        owners[self.worker] = 0;
    }
}

impl Registration {
    pub(super) fn quantum_began(&self) {
        let slot = &SLOTS[self.worker];
        slot.taken.store(0, Ordering::Relaxed);
        slot.began.store(now().max(1), Ordering::Release);
    }

    pub(super) fn quantum_ended(&self, jit: Range<u64>) -> Option<String> {
        let slot = &SLOTS[self.worker];
        let began = slot.began.swap(0, Ordering::AcqRel);
        let taken = slot.taken.load(Ordering::Acquire).min(SAMPLES);
        if taken == 0 {
            return None;
        }
        let mut text = String::new();
        for sample in 0..taken {
            let at = slot.at[sample]
                .load(Ordering::Relaxed)
                .saturating_sub(began);
            let doing = DOING_NAMES
                .get(slot.doing[sample].load(Ordering::Relaxed) as usize)
                .unwrap_or(&"?");
            let depth = slot.depth[sample].load(Ordering::Relaxed).min(FRAMES);
            let frames = describe_stack(&slot.frames[sample][..depth], &jit);
            text.push_str(&format!(
                "\n      at +{:.1} ms ({doing}): {}",
                at as f64 / 1e6,
                frames
            ));
        }
        Some(text)
    }
}

/// Only the frame-pointer chain supplies definite callers. Inside generated
/// code x30 normally holds the guest link register. It can also be scratch
/// or a return address in a helper stub, so keep it outside the chain.
fn describe_stack(frames: &[AtomicU64], jit: &Range<u64>) -> String {
    let mut addresses = frames.iter().map(|value| value.load(Ordering::Relaxed));
    let Some(pc) = addresses.next() else {
        return String::new();
    };
    let mut text = describe(pc, jit);
    if let Some(lr) = addresses.next() {
        let value = if jit.contains(&pc) {
            format!("{lr:#x}")
        } else {
            describe(lr, jit)
        };
        text.push_str(&format!(" [x30={value}]"));
    }
    for caller in addresses {
        text.push_str(" < ");
        text.push_str(&describe(caller, jit));
    }
    text
}

fn describe(address: u64, jit: &Range<u64>) -> String {
    if jit.contains(&address) {
        return format!("generated {address:#x}");
    }
    native_frame(address).unwrap_or_else(|| format!("unknown {address:#x}"))
}

/// Module and offset for a host address. A stack can end in an unresolved
/// return address even when no guest code ran on the thread.
pub(super) fn native_frame(address: u64) -> Option<String> {
    if address == 0 {
        return Some("0".into());
    }
    // SAFETY: dladdr only reads the loader's tables; `info` is ours
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    let found = unsafe { libc::dladdr(address as *const libc::c_void, &mut info) } != 0;
    if !found || info.dli_fname.is_null() {
        return None;
    }
    // SAFETY: a NUL-terminated path from the loader
    let path = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) }.to_string_lossy();
    let name = path.rsplit('/').next().unwrap_or(&path).to_string();
    Some(format!(
        "{name}+{:#x}",
        address.saturating_sub(info.dli_fbase as u64)
    ))
}

/// The signal that asks a worker for a sample (ignored by default, unused by the runtime)
const SAMPLE_SIGNAL: libc::c_int = libc::SIGURG;

fn start_watcher() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        install_handler();
        let _ = std::thread::Builder::new()
            .name("frey-stall-stacks".into())
            .spawn(watch);
    });
}

fn install_handler() {
    // SAFETY: a handler that only touches atomics and the interrupted thread's stack
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = handler as *const () as usize;
        action.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
        libc::sigemptyset(&mut action.sa_mask);
        libc::sigaction(SAMPLE_SIGNAL, &action, std::ptr::null_mut());
    }
}

/// The watcher: a signal to each worker whose quantum runs long, one per `LOOK_EVERY`
fn watch() {
    let mut owners = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        owners = ACTIVE
            .wait_while(owners, |threads| threads.iter().all(|&id| id == 0))
            .unwrap_or_else(|e| e.into_inner());
        (owners, _) = ACTIVE
            .wait_timeout(owners, LOOK_EVERY)
            .unwrap_or_else(|e| e.into_inner());
        let at = now();
        for (&thread, slot) in owners.iter().zip(&SLOTS) {
            let began = slot.began.load(Ordering::Acquire);
            if thread != 0
                && began != 0
                && at.saturating_sub(began) >= SAMPLE_AFTER
                && slot.taken.load(Ordering::Relaxed) < SAMPLES
            {
                // Unregistration takes the same lock before the worker returns.
                unsafe {
                    libc::pthread_kill(thread as libc::pthread_t, SAMPLE_SIGNAL);
                }
            }
        }
    }
}

/// (pc, link register, frame pointer, stack pointer) of the interrupted code
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
unsafe fn registers(context: *mut libc::c_void) -> (u64, u64, u64, u64) {
    let context = &*context.cast::<libc::ucontext_t>();
    let machine = &context.uc_mcontext;
    (machine.pc, machine.regs[30], machine.regs[29], machine.sp)
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
unsafe fn registers(context: *mut libc::c_void) -> (u64, u64, u64, u64) {
    let context = &*context.cast::<libc::ucontext_t>();
    let state = &(*context.uc_mcontext).__ss;
    (state.__pc, state.__lr, state.__fp, state.__sp)
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android", target_os = "macos")
)))]
unsafe fn registers(_context: *mut libc::c_void) -> (u64, u64, u64, u64) {
    (0, 0, 0, 0)
}

/// The interrupted code's host pc (`guest_profile`)
///
/// # Safety
/// `context` is the `ucontext_t` a signal handler of this thread was given
pub(super) unsafe fn interrupted_pc(context: *mut libc::c_void) -> u64 {
    registers(context).0
}

extern "C" fn handler(
    _signal: libc::c_int,
    _info: *mut libc::siginfo_t,
    context: *mut libc::c_void,
) {
    let worker = SLOT.with(std::cell::Cell::get);
    let Some(slot) = SLOTS.get(worker) else {
        return;
    };
    let began = slot.began.load(Ordering::Acquire);
    if began == 0 || now().saturating_sub(began) < SAMPLE_AFTER {
        return;
    }
    let sample = slot.taken.fetch_add(1, Ordering::AcqRel);
    if sample >= SAMPLES {
        return;
    }
    // SAFETY: the kernel's signal frame of this thread
    let (pc, lr, mut fp, sp) = unsafe { registers(context) };
    let top = slot.stack_top.load(Ordering::Relaxed);
    let frames = &slot.frames[sample];
    frames[0].store(pc, Ordering::Relaxed);
    frames[1].store(lr, Ordering::Relaxed);
    let mut depth = 2;
    // The frame chain: [fp] = caller's fp, [fp + 8] = return address; each step goes up
    while depth < FRAMES
        && sp >= slot.stack_bottom.load(Ordering::Relaxed)
        && fp >= sp
        && top.checked_sub(fp).is_some_and(|n| n >= 16)
        && fp % 8 == 0
    {
        // SAFETY: inside this thread's stack (between the interrupted sp and its top)
        let (next, ret) = unsafe { (*(fp as *const u64), *((fp + 8) as *const u64)) };
        if ret == 0 {
            break;
        }
        frames[depth].store(ret, Ordering::Relaxed);
        depth += 1;
        if next <= fp {
            break;
        }
        fp = next;
    }
    slot.depth[sample].store(depth, Ordering::Relaxed);
    slot.doing[sample].store(
        WORKER_STATES[worker].doing.load(Ordering::Relaxed) as u64,
        Ordering::Relaxed,
    );
    slot.at[sample].store(now(), Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[inline(never)]
    fn busy_for(nanos: u64) -> u64 {
        let began = now();
        let mut spins = 0u64;
        while now().saturating_sub(began) < nanos {
            spins = std::hint::black_box(spins + 1);
        }
        spins
    }

    #[test]
    fn guest_lr_is_not_a_host_stack_frame() {
        let frames = [0x1000, 0x1234, 0x1010].map(AtomicU64::new);
        assert_eq!(
            describe_stack(&frames, &(0x1000..0x2000)),
            "generated 0x1000 [x30=0x1234] < generated 0x1010"
        );
    }

    #[test]
    fn only_the_workers_code_mapping_identifies_generated_frames() {
        let jit = 0x1000..0x2000;
        assert_eq!(describe(0, &jit), "0");
        assert_eq!(describe(jit.start, &jit), "generated 0x1000");
        assert_eq!(describe(jit.end, &jit), "unknown 0x2000");
        assert_eq!(describe(jit.start, &(0..0)), "unknown 0x1000");
    }

    /// Scheduling may delay a signal; verify the sampled frames when it arrives.
    #[test]
    fn a_long_quantum_gets_host_stacks() {
        if !SUPPORTED {
            return;
        }
        let worker = WORKERS - 1;
        let handle = std::thread::spawn(move || {
            let registration = register(worker).unwrap();
            assert!(register(worker).is_none());
            registration.quantum_began();
            let timeout = std::time::Instant::now() + Duration::from_secs(2);
            while SLOTS[worker].taken.load(Ordering::Acquire) == 0
                && std::time::Instant::now() < timeout
            {
                busy_for(1_000_000);
            }
            let result = registration.quantum_ended(0..0);
            drop(registration);
            assert!(register(worker).is_some());
            result
        });
        let text = handle
            .join()
            .unwrap()
            .expect("no samples before the deadline");
        eprintln!("{text}");
        assert!(text.contains("at +"), "{text}");
        assert!(text.contains("+0x"), "{text}");
        assert!(!text.contains("generated"), "{text}");
    }
}
