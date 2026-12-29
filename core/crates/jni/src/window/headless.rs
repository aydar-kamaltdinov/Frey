// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Desktop builds run the core headlessly. The JNI Surface attachment has no native window.

use std::ffi::c_void;

use super::Frame;

pub enum Window {}

impl Window {
    pub unsafe fn from_surface(_env: *mut c_void, _surface: *mut c_void) -> Option<Self> {
        None
    }

    pub fn reference(&self) -> frey_vulkan::present::WindowRef {
        match *self {}
    }

    pub fn show(&mut self, _frame: &Frame) {
        match *self {}
    }
}
