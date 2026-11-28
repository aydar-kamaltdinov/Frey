// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! RenderDoc's in-application API: when RenderDoc injected its layer into the
//! process (it does so on Android for debuggable apps it launches), a capture request takes
//! the next whole guest frame. RenderDoc counts frames by swapchain presents and
//! the renderer has none (frames are read back and shown by the host), so captures are
//! started and ended here, around the snapshot's frame.
//!
//! The API is RenderDoc's `renderdoc_app.h`: `RENDERDOC_GetAPI(version, &api)` fills a
//! table of function pointers; version 1.1.2 has StartFrameCapture, IsFrameCapturing and
//! EndFrameCapture at entries 19 to 21. The device pointer names the renderer's instance
//! (RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE: its dispatch table pointer): Android draws the
//! app's own interface with Vulkan in the same process, and a null pointer could capture
//! that instead (its hardware-buffer images RenderDoc then cannot replay).

#[cfg(target_os = "android")]
use ash::vk::Handle;
use std::ffi::c_void;

/// eRENDERDOC_API_Version_1_1_2.
#[cfg(target_os = "android")]
const API_VERSION_1_1_2: u32 = 10102;
/// Entries of the API table (RENDERDOC_API_1_1_2).
const START_FRAME_CAPTURE: usize = 19;
const END_FRAME_CAPTURE: usize = 21;
/// Entries the table has at least (up to EndFrameCapture).
const TABLE_ENTRIES: usize = 22;

#[cfg(target_os = "android")]
type GetApi = unsafe extern "C" fn(version: u32, api: *mut *mut c_void) -> i32;
type FrameCapture = unsafe extern "C" fn(device: *mut c_void, window: *mut c_void) -> u32;

/// RenderDoc's API when its layer is in the process (copied into the recording thread's
/// work, `recorder`, so the capture brackets the commands it records)
#[derive(Clone, Copy)]
pub struct RenderDoc {
    table: *const Option<unsafe extern "C" fn()>,
    /// The renderer's instance as RenderDoc names devices (its dispatch table pointer).
    device: *mut c_void,
}

// SAFETY: the table is RenderDoc's, static for the process, and the device pointer only
// names the instance; the calls may come from any thread (RenderDoc serializes them)
unsafe impl Send for RenderDoc {}

impl RenderDoc {
    /// The API, if RenderDoc's layer is loaded already (nothing is loaded here).
    #[cfg(target_os = "android")]
    pub fn find(instance: ash::vk::Instance) -> Option<Self> {
        /// RenderDoc's Android layer library, which exports RENDERDOC_GetAPI.
        const LIBRARY: &std::ffi::CStr = c"libVkLayer_GLES_RenderDoc.so";
        // SAFETY: RTLD_NOLOAD only looks the library up; the symbol has the API's type
        unsafe {
            let library = libc::dlopen(LIBRARY.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
            if library.is_null() {
                return None;
            }
            let symbol = libc::dlsym(library, c"RENDERDOC_GetAPI".as_ptr());
            if symbol.is_null() {
                return None;
            }
            let get_api: GetApi = std::mem::transmute(symbol);
            let mut table = std::ptr::null_mut();
            if get_api(API_VERSION_1_1_2, &mut table) != 1 || table.is_null() {
                return None;
            }
            // A dispatchable handle points at its dispatch table pointer
            let device = *(instance.as_raw() as *const *mut c_void);
            Some(Self {
                table: table.cast_const().cast(),
                device,
            })
        }
    }

    #[cfg(not(target_os = "android"))]
    pub fn find(_instance: ash::vk::Instance) -> Option<Self> {
        None
    }

    fn call(&self, entry: usize) {
        debug_assert!(entry < TABLE_ENTRIES);
        // SAFETY: the table holds at least TABLE_ENTRIES function pointers; these entries
        // take (device, window) and return a u32
        unsafe {
            if let Some(function) = *self.table.add(entry) {
                let function: FrameCapture = std::mem::transmute(function);
                function(self.device, std::ptr::null_mut());
            }
        }
    }

    /// Starts capturing everything the device does until [`end`](Self::end).
    pub fn start(&self) {
        self.call(START_FRAME_CAPTURE);
    }

    /// Ends the capture and writes it (RenderDoc's capture directory).
    pub fn end(&self) {
        self.call(END_FRAME_CAPTURE);
    }
}
