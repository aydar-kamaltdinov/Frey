// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Tests that run guest code share one process-wide reservation generation (`state.rs`): a
//! test switching threads or storing conditionally on one test thread makes reservations fail
//! on every other. Tests whose outcome depends on reservations (lwarx/stwcx. compared between
//! the engines) hold these exclusively; every other test running an engine holds them shared.

use std::cell::Cell;
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

static ENGINES: RwLock<()> = RwLock::new(());

thread_local! {
    /// Guards this test thread holds: nested ones take nothing more (a second read of a lock
    /// a writer waits for would never be granted)
    static HELD: Cell<u32> = const { Cell::new(0) };
}

/// Held while a test runs an engine (`shared`, `exclusive`)
pub(crate) struct Engines {
    _read: Option<RwLockReadGuard<'static, ()>>,
    _write: Option<RwLockWriteGuard<'static, ()>>,
}

impl Drop for Engines {
    fn drop(&mut self) {
        HELD.with(|held| held.set(held.get() - 1));
    }
}

/// For a test that runs an engine without depending on reservations
pub(crate) fn shared() -> Engines {
    let first = HELD.with(|held| held.replace(held.get() + 1)) == 0;
    Engines {
        _read: first.then(|| ENGINES.read().unwrap_or_else(|poison| poison.into_inner())),
        _write: None,
    }
}

/// For a test comparing reservations: no other engine runs meanwhile
pub(crate) fn exclusive() -> Engines {
    let first = HELD.with(|held| held.replace(held.get() + 1)) == 0;
    assert!(first, "take the exclusive guard before any engine");
    Engines {
        _read: None,
        _write: Some(ENGINES.write().unwrap_or_else(|poison| poison.into_inner())),
    }
}
