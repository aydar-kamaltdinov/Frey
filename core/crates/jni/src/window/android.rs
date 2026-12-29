// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! A reference to an Android SurfaceView window. The presenter serializes the pixel copy;
//! the native window owns its next buffer outside the lock/post pair.
//! Source: NDK android/native_window.h and android/native_window_jni.h.

use std::ffi::c_void;
use std::sync::Arc;

use super::Frame;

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

#[link(name = "android")]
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
    window: Arc<WindowOwner>,
    /// The buffer size set last.
    size: (u32, u32),
}

/// One reference from ANativeWindow_fromSurface, shared by CPU display and Vulkan.
struct WindowOwner(*mut ANativeWindow);

// SAFETY: the NDK window reference can cross threads. Only the display thread
// mutates CPU buffers, and Vulkan takes its own reference on surface creation.
unsafe impl Send for WindowOwner {}
unsafe impl Sync for WindowOwner {}
unsafe impl frey_vulkan::present::NativeWindow for WindowOwner {
    fn raw(&self) -> *mut c_void {
        self.0.cast()
    }
}

impl Window {
    /// The window behind a `Surface` object.
    ///
    /// # Safety
    /// `env` and `surface` must be a valid JNIEnv and android.view.Surface reference.
    pub unsafe fn from_surface(env: *mut c_void, surface: *mut c_void) -> Option<Self> {
        let window = ANativeWindow_fromSurface(env, surface);
        (!window.is_null()).then(|| Self {
            window: Arc::new(WindowOwner(window)),
            size: (0, 0),
        })
    }

    /// The ANativeWindow, for a Vulkan surface (`frey_vulkan::present::set_window`)
    pub fn reference(&self) -> frey_vulkan::present::WindowRef {
        self.window.clone()
    }

    /// Copies `frame` into the window's next buffer and posts it.
    pub fn show(&mut self, frame: &Frame) {
        let (width, height) = (frame.width, frame.height);
        // SAFETY: a valid window; the buffer is ours between lock and unlockAndPost
        unsafe {
            if self.size != (width, height) {
                ANativeWindow_setBuffersGeometry(
                    self.window.0,
                    width as i32,
                    height as i32,
                    FORMAT_RGBX_8888,
                );
                self.size = (width, height);
            }
            let mut buffer: WindowBuffer = std::mem::zeroed();
            if ANativeWindow_lock(self.window.0, &mut buffer, std::ptr::null_mut()) != 0 {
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
            ANativeWindow_unlockAndPost(self.window.0);
        }
    }
}

impl Drop for WindowOwner {
    fn drop(&mut self) {
        // SAFETY: the reference taken in from_surface
        unsafe { ANativeWindow_release(self.0) };
    }
}
