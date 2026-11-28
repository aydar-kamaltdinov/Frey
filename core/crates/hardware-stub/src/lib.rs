// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! `libhardware.so` for Vulkan drivers the user adds (`frey_vulkan::driver`).
//!
//! Mesa's Android build (Turnip's `libvulkan_freedreno.so`) lists libhardware.so as needed
//! and imports `hw_get_module` from it, to look for the gralloc module. Apps may not load the
//! system's libhardware (it is not a public library), so the driver would not load at all.
//! This one answers that no module is there: the driver goes on without gralloc, which the
//! renderer does not use (no window surfaces; frames are copied out).

use std::ffi::{c_char, c_int, c_void};

/// errno ENOENT, negated as libhardware returns it
const NO_MODULE: c_int = -2;

/// `int hw_get_module(const char *id, const struct hw_module_t **module)`: none here.
///
/// # Safety
/// `module` is null or points to writable storage for a pointer, as the C API requires.
#[no_mangle]
pub unsafe extern "C" fn hw_get_module(_id: *const c_char, module: *mut *const c_void) -> c_int {
    if !module.is_null() {
        *module = std::ptr::null();
    }
    NO_MODULE
}

/// `hw_get_module_by_class`, the other lookup some builds import: none here either.
///
/// # Safety
/// As for [`hw_get_module`].
#[no_mangle]
pub unsafe extern "C" fn hw_get_module_by_class(
    _class: *const c_char,
    _instance: *const c_char,
    module: *mut *const c_void,
) -> c_int {
    hw_get_module(std::ptr::null(), module)
}
