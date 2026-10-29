//! Frames straight into an Android window (the app's SurfaceView): each presented frame is
//! copied into the window's next buffer and posted from the thread that presents it, so the
//! UI thread neither polls nor converts frames. The window scales the buffer to its size.
//!
//! Taken from Loki (core/crates/jni/src/window.rs).
//!
//! Bindings to the NDK's `ANativeWindow` (android/native_window.h, android/native_window_jni.h).

use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// One presented frame, RGBA bytes row by row.
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[repr(C)]
struct ANativeWindow {
    _private: [u8; 0],
}

/// ANativeWindow_Buffer.
#[repr(C)]
struct WindowBuffer {
    width: i32,
    height: i32,
    /// Pixels per row.
    stride: i32,
    format: i32,
    bits: *mut c_void,
    reserved: [u32; 6],
}

/// AHARDWAREBUFFER_FORMAT_R8G8B8X8_UNORM: the frame's own byte order; the front buffer's
/// alpha is not shown.
const FORMAT_RGBX_8888: i32 = 2;
const BYTES_PER_PIXEL: usize = 4;

#[cfg_attr(target_os = "android", link(name = "android"))]
extern "C" {
    fn ANativeWindow_fromSurface(env: *mut c_void, surface: *mut c_void) -> *mut ANativeWindow;
    fn ANativeWindow_release(window: *mut ANativeWindow);
    fn ANativeWindow_setBuffersGeometry(
        window: *mut ANativeWindow,
        width: i32,
        height: i32,
        format: i32,
    ) -> i32;
    fn ANativeWindow_lock(
        window: *mut ANativeWindow,
        buffer: *mut WindowBuffer,
        bounds: *mut c_void,
    ) -> i32;
    fn ANativeWindow_unlockAndPost(window: *mut ANativeWindow) -> i32;
}

/// A window frames are shown in; released when dropped.
pub struct Window {
    window: *mut ANativeWindow,
    /// The buffer size set last.
    size: (u32, u32),
}

// SAFETY: ANativeWindow is reference counted and may be used from any thread; the presenter
// that owns this serializes its use
unsafe impl Send for Window {}
unsafe impl Sync for Window {}

impl Window {
    /// The window behind a `Surface` object.
    ///
    /// # Safety
    /// `env` and `surface` must be a valid JNIEnv and android.view.Surface reference.
    pub unsafe fn from_surface(env: *mut c_void, surface: *mut c_void) -> Option<Self> {
        let window = ANativeWindow_fromSurface(env, surface);
        (!window.is_null()).then_some(Self {
            window,
            size: (0, 0),
        })
    }

    /// The ANativeWindow, for a Vulkan surface (`frey_vulkan::present::set_window`)
    pub fn raw(&self) -> *mut c_void {
        self.window.cast()
    }

    /// Copies `frame` into the window's next buffer and posts it.
    pub fn show(&mut self, frame: &Frame) {
        let (width, height) = (frame.width, frame.height);
        // SAFETY: a valid window; the buffer is ours between lock and unlockAndPost
        unsafe {
            if self.size != (width, height) {
                ANativeWindow_setBuffersGeometry(
                    self.window,
                    width as i32,
                    height as i32,
                    FORMAT_RGBX_8888,
                );
                self.size = (width, height);
            }
            let mut buffer: WindowBuffer = std::mem::zeroed();
            if ANativeWindow_lock(self.window, &mut buffer, std::ptr::null_mut()) != 0 {
                return;
            }
            let rows = (height as usize).min(buffer.height.max(0) as usize);
            let row_bytes = (width as usize).min(buffer.width.max(0) as usize) * BYTES_PER_PIXEL;
            let stride = buffer.stride.max(0) as usize * BYTES_PER_PIXEL;
            let source_stride = width as usize * BYTES_PER_PIXEL;
            for row in 0..rows {
                let from = &frame.rgba[row * source_stride..row * source_stride + row_bytes];
                let to = buffer.bits.cast::<u8>().add(row * stride);
                std::ptr::copy_nonoverlapping(from.as_ptr(), to, row_bytes);
            }
            ANativeWindow_unlockAndPost(self.window);
        }
    }
}

/// Frames waiting for the display thread, with when each arrived, and whether it should stop.
#[derive(Default)]
struct Mailbox {
    frames: std::collections::VecDeque<(Arc<Frame>, Instant)>,
    stop: bool,
}

/// The screen's refresh period frames are paced in multiples of (60 Hz)
const REFRESH: Duration = Duration::from_micros(16_667);
/// Frames kept waiting at most: more means the screen fell behind, and the oldest go
const QUEUED_FRAMES: usize = 3;
/// Weight of a new arrival interval in the running estimate of the game's frame period
const PERIOD_SMOOTHING: f64 = 0.1;
/// Arrival gaps longer than this are pauses (loading), not the frame rate
const LONGEST_PERIOD: Duration = Duration::from_millis(100);

/// The game's frame period from frame arrivals: a running average, rounded to whole
/// refreshes (a 30 fps movie: 2), so frames go out at a steady pace whatever the jitter of
/// their arrival (the emulation hands them over between slices and GPU read-backs).
#[derive(Default)]
struct Pacer {
    last_arrival: Option<Instant>,
    average: Option<f64>,
}

impl Pacer {
    fn arrived(&mut self, at: Instant) {
        if let Some(last) = self.last_arrival {
            let gap = at.duration_since(last);
            if gap < LONGEST_PERIOD {
                let gap = gap.as_secs_f64();
                self.average = Some(match self.average {
                    Some(average) => average + (gap - average) * PERIOD_SMOOTHING,
                    None => gap,
                });
            }
        }
        self.last_arrival = Some(at);
    }

    fn period(&self) -> Duration {
        let refreshes = self
            .average
            .map_or(1.0, |average| (average / REFRESH.as_secs_f64()).round().max(1.0));
        REFRESH.mul_f64(refreshes)
    }
}

/// A thread that shows frames in a window at the game's steady pace: the presenter queues
/// frames (never waiting for the screen, whose buffers are released at its refresh), and
/// the thread posts one per period (`Pacer`). Arrival jitter showed a 30 fps movie with
/// gaps of 1, 3 and 4 refreshes and lost frames (2026-10-27, screen recordings against the
/// reference emulator). When frames come faster than the screen takes them, the oldest
/// go. Stops, and lets the window go, when dropped.
pub struct Display {
    mailbox: Arc<(Mutex<Mailbox>, Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Display {
    pub fn start(mut window: Window) -> Self {
        let mailbox: Arc<(Mutex<Mailbox>, Condvar)> = Arc::default();
        let shared = mailbox.clone();
        let thread = std::thread::Builder::new()
            .name("frey-display".into())
            .spawn(move || {
                let mut pacer = Pacer::default();
                let mut next_post: Option<Instant> = None;
                loop {
                    let frame = {
                        let (lock, ready) = &*shared;
                        let mut mailbox =
                            lock.lock().unwrap_or_else(|poison| poison.into_inner());
                        loop {
                            if mailbox.stop {
                                return;
                            }
                            if let Some((frame, arrived)) = mailbox.frames.pop_front() {
                                pacer.arrived(arrived);
                                break frame;
                            }
                            mailbox = ready
                                .wait(mailbox)
                                .unwrap_or_else(|poison| poison.into_inner());
                        }
                    };
                    // Not before the frame's turn; a frame late for it goes at once and the
                    // pace starts again from it
                    let now = Instant::now();
                    if let Some(due) = next_post.filter(|due| *due > now) {
                        std::thread::sleep(due - now);
                    }
                    let posted = Instant::now();
                    window.show(&frame);
                    let period = pacer.period();
                    next_post = Some(match next_post {
                        Some(due) if due + period > posted => due + period,
                        _ => posted + period,
                    });
                }
            })
            .ok();
        Self { mailbox, thread }
    }

    /// Queues `frame` for the display thread (dropping the oldest when too many wait).
    pub fn show(&self, frame: &Arc<Frame>) {
        let (lock, ready) = &*self.mailbox;
        let mut mailbox = lock.lock().unwrap_or_else(|poison| poison.into_inner());
        mailbox.frames.push_back((frame.clone(), Instant::now()));
        while mailbox.frames.len() > QUEUED_FRAMES {
            mailbox.frames.pop_front();
        }
        drop(mailbox);
        ready.notify_one();
    }
}

impl Drop for Display {
    fn drop(&mut self) {
        let (lock, ready) = &*self.mailbox;
        lock.lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .stop = true;
        ready.notify_one();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: the reference taken in from_surface
        unsafe { ANativeWindow_release(self.window) };
    }
}
