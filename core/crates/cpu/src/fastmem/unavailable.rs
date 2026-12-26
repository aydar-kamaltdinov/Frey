// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! No host fault handler. Fastmem construction always fails and the JIT uses page tables.
use super::{Fastmem, Protection};

pub fn monotonic_nanos() -> u64 {
    0
}

pub(super) enum Backing {}

impl Backing {
    pub(super) fn active(&self) -> bool {
        match *self {}
    }
}

impl Fastmem {
    pub(super) fn create(_: usize, _: Option<std::fs::File>) -> Option<Self> {
        None
    }

    pub(super) fn replace(&self, _: u32, _: usize, _: Option<(usize, bool)>) {
        match self.backing {}
    }

    pub fn protect_mode(&self, _: u32, _: usize, _: Protection) {
        match self.backing {}
    }
}
