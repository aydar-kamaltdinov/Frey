// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Waits between successive swaps or audio callbacks. Snapshot the selected object
//! before the title can reuse it. Format only when a report actually needs it.
use super::{objects, status, GuestMemory, Wait, WaitKind, WakeCheck};
use frey_cpu::jit::trace::now_nanos;
use std::fmt;

pub(super) struct Completion {
    result: u32,
    kind: WaitKind,
    count: usize,
    selected: Option<(u32, Option<objects::ObjectType>)>,
    deadline: Option<u64>,
    check: WakeCheck,
}

impl Completion {
    pub(super) fn capture(
        memory: &mut GuestMemory,
        wait: &Wait,
        since: u64,
        result: u32,
        check: WakeCheck,
    ) -> Self {
        let selected = if wait.kind == WaitKind::Any && result != status::TIMEOUT {
            wait.objects
                .get((result & !status::ABANDONED_WAIT_0) as usize)
                .map(|&address| (address, objects::object_type(memory, address).ok()))
        } else {
            None
        };
        Self {
            result,
            kind: wait.kind.clone(),
            count: wait.objects.len(),
            selected,
            deadline: wait.deadline.map(|end| end.saturating_sub(since)),
            check,
        }
    }
}

impl fmt::Display for Completion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some((address, kind)) = self.selected {
            match kind {
                Some(kind) => write!(f, "{kind:?} ")?,
                None => write!(f, "object ")?,
            }
            write!(
                f,
                "{address:08X} (index {})",
                self.result & !status::ABANDONED_WAIT_0
            )?;
        } else if self.result == status::TIMEOUT {
            write!(f, "deadline expired")?;
        } else if matches!(self.kind, WaitKind::IoCompletion(_)) {
            write!(f, "I/O completion, status {:08X}", self.result)?;
        } else if self.kind == WaitKind::Delay {
            write!(f, "delay elapsed")?;
        } else {
            write!(f, "all {} objects signaled", self.count)?;
        }
        match self.deadline {
            Some(ticks) => write!(f, ", deadline {:.1} ms from entry", ticks as f64 / 10_000.0)?,
            None => write!(f, ", no deadline")?,
        }
        write!(
            f,
            ", {}",
            self.check
                .describe(self.selected.map(|(address, _)| address))
        )
    }
}

struct Longest {
    nanos: u64,
    caller: u32,
    completion: Completion,
    dispatch_ns: Option<u64>,
}

#[derive(Default)]
pub(crate) struct WaitStats {
    since: Option<u64>,
    ready: Option<u64>,
    count: u64,
    total_ns: u64,
    longest: Option<Longest>,
}

impl WaitStats {
    pub(crate) fn begin(&mut self) {
        self.since = Some(now_nanos());
    }

    pub(super) fn complete(&mut self, caller: u32, capture: impl FnOnce() -> Completion) {
        let Some(start) = self.since.take() else {
            return;
        };
        let end = now_nanos();
        let nanos = end.saturating_sub(start);
        self.count += 1;
        self.total_ns += nanos;
        if self.longest.as_ref().is_none_or(|old| nanos > old.nanos) {
            self.longest = Some(Longest {
                nanos,
                caller,
                completion: capture(),
                dispatch_ns: None,
            });
            self.ready = Some(end);
        }
    }

    pub(super) fn dispatched(&mut self) {
        if let (Some(ready), Some(longest)) = (self.ready.take(), &mut self.longest) {
            longest.dispatch_ns = Some(now_nanos().saturating_sub(ready));
        }
    }
}

impl fmt::Display for WaitStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = |ns: u64| ns as f64 / 1e6;
        write!(
            f,
            "{} completed waits {:.1} ms",
            self.count,
            ms(self.total_ns)
        )?;
        if let Some(w) = &self.longest {
            write!(
                f,
                " (longest {:.1} ms, caller {:08X}, status {:X}, {}",
                ms(w.nanos),
                w.caller,
                w.completion.result,
                w.completion
            )?;
            if let Some(ns) = w.dispatch_ns {
                write!(f, ", satisfied to dispatch {:.2} ms", ms(ns))?;
            }
            write!(f, ")")?;
        }
        Ok(())
    }
}
