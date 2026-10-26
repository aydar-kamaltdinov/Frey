//! Frames straight into an Android window (the app's SurfaceView): each presented frame is
//! copied into the window's next buffer and posted from the thread that presents it, so the
//! UI thread neither polls nor converts frames. The window scales the buffer to its size.
//!
//! Taken from Loki (core/crates/jni/src/window.rs).
//!
//! Bindings to the NDK's `ANativeWindow` (android/native_window.h, android/native_window_jni.h).

use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex};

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

/// The newest frame not shown yet, and whether the display thread should stop.
#[derive(Default)]
struct Mailbox {
    frame: Option<Arc<Frame>>,
    stop: bool,
}

/// A thread that shows frames in a window: the presenter only leaves the newest frame for
/// it, so waiting for the screen (the window's buffers are released at its refresh) never
/// holds up the emulated GPU. Frames that arrive faster than the screen takes them are
/// skipped. Stops, and lets the window go, when dropped.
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
            .spawn(move || loop {
                let frame = {
                    let (lock, ready) = &*shared;
                    let mut mailbox = lock.lock().unwrap_or_else(|poison| poison.into_inner());
                    loop {
                        if mailbox.stop {
                            return;
                        }
                        if let Some(frame) = mailbox.frame.take() {
                            break frame;
                        }
                        mailbox = ready
                            .wait(mailbox)
                            .unwrap_or_else(|poison| poison.into_inner());
                    }
                };
                window.show(&frame);
            })
            .ok();
        Self { mailbox, thread }
    }

    /// Leaves `frame` for the display thread (replacing one it has not taken yet).
    pub fn show(&self, frame: &Arc<Frame>) {
        let (lock, ready) = &*self.mailbox;
        lock.lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .frame = Some(frame.clone());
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
