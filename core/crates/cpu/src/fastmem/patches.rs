// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! FREY_FASTMEM_REPORT=1 records the persistent faults behind each patched
//! instruction. Sample only after the helper has serviced a fault. The signal
//! handler and ordinary generated accesses never touch this state.

use super::FaultInfo;
use crate::memory::Memory;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy)]
pub(crate) enum Access {
    Load,
    Store(u32, usize),
    Fallback,
}

#[derive(Clone, Copy)]
pub(super) struct Sample {
    pc: u32,
    address: u32,
    access: &'static str,
    reason: &'static str,
    flags: u8,
}

// Keep a few examples per trigger. A noisy site class must not crowd out
// a different, rare fault. Count every patch, including discarded examples.
const EXAMPLES_PER_TRIGGER: u64 = 8;

#[derive(Default)]
struct Report {
    total: u64,
    triggers: BTreeMap<(&'static str, &'static str), u64>,
    examples: Vec<Vec<Sample>>,
}

impl Report {
    fn add(&mut self, row: Vec<Sample>) {
        let Some(last) = row.last() else { return };
        self.total += 1;
        let count = self.triggers.entry((last.access, last.reason)).or_default();
        *count += 1;
        if *count <= EXAMPLES_PER_TRIGGER {
            self.examples.push(row);
        }
    }
}

#[derive(Default)]
pub(super) struct History {
    pub(super) pending: Mutex<BTreeMap<usize, Vec<Sample>>>,
    report: Arc<Mutex<Report>>,
}

impl History {
    pub(super) fn take(&self, entry: usize) {
        let row = self.pending.lock().unwrap().remove(&entry);
        if let Some(row) = row {
            self.report.lock().unwrap().add(row);
        }
    }
}

impl super::FaultSites {
    /// A fresh arena in this cache shares completed counts. Pending faults
    /// refer to old host addresses and stay with their original arena.
    pub(crate) fn continue_report(&mut self, previous: &Self) {
        if let (Some(current), Some(old)) = (&mut self.history, &previous.history) {
            current.report = old.report.clone();
        }
    }

    pub(crate) fn patch_report(&self) -> Option<String> {
        let history = self.history.as_ref()?;
        Some(describe(&history.report.lock().unwrap()))
    }
}

pub(super) fn enabled() -> bool {
    std::env::var("FREY_FASTMEM_REPORT").as_deref() == Ok("1")
}

pub(crate) fn record(memory: &impl Memory, fault: FaultInfo, pc: u32, access: Access) {
    super::with_active(|frame| {
        let sites = frame.sites;
        let sample = sites.history.as_ref().map(|_| {
            let (access, store) = match access {
                Access::Load => ("load", None),
                Access::Store(start, bytes) => ("store", Some((start, bytes))),
                Access::Fallback => ("fallback", None),
            };
            let (reason, flags) = memory.fastmem_fault_reason(fault.guest, store);
            Sample {
                pc,
                address: fault.guest,
                access,
                reason,
                flags,
            }
        });
        sites.record_with(fault.site, sample);
    });
}

/// The trigger is the fault that reached the threshold. The counts below
/// it include all contributing faults, even if the reason changed.
fn describe(summary: &Report) -> String {
    let mut details = String::new();
    for row in &summary.examples {
        let Some(last) = row.last() else { continue };
        let mut causes = BTreeMap::new();
        for sample in row {
            *causes.entry((sample.reason, sample.flags)).or_insert(0) += 1;
        }
        let Sample {
            pc,
            address,
            access,
            ..
        } = last;
        write!(details, "\n  {access} pc={pc:08X} fault={address:08X}").unwrap();
        for ((cause, flags), count) in causes {
            write!(details, " {cause}/{flags:02X}={count}").unwrap();
        }
    }
    let mut report = format!("fastmem patch triggers: {}", summary.total);
    for ((access, cause), count) in &summary.triggers {
        write!(report, " {access}/{cause}={count}").unwrap();
    }
    let omitted = summary.total - summary.examples.len() as u64;
    if omitted != 0 {
        write!(
            details,
            "\n  {omitted} additional patches counted without examples"
        )
        .unwrap();
    }
    report + &details
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fastmem::{FaultSites, HOT_FAULTS};

    fn store(reason: &'static str) -> Sample {
        Sample {
            pc: 0x8200_0120,
            address: 0xC000_0008,
            access: "store",
            reason,
            flags: 0x80,
        }
    }

    #[test]
    fn compiler_reports_only_faults_that_contributed_to_a_patch() {
        let mut sites = FaultSites::default();
        sites.history = Some(Default::default());
        sites.add(100, 200);
        let (_, entry) = sites.resume(100).unwrap();
        for _ in 1..HOT_FAULTS {
            sites.record_with(entry, Some(store("dma-neighbor")));
        }
        assert!(sites.take_hot().is_empty());
        sites.record_with(entry, Some(store("dma-unresolved")));
        // A different worker faults before the branch was installed.
        sites.record_with(entry, Some(store("late")));
        assert_eq!(sites.take_hot(), [(100, 200)]);
        assert!(sites
            .history
            .as_ref()
            .unwrap()
            .pending
            .lock()
            .unwrap()
            .is_empty());
        let report = sites.patch_report().unwrap();
        assert!(report.contains("store/dma-unresolved=1"));
        assert!(report.contains("pc=82000120 fault=C0000008"));
        assert!(report.contains(&format!("dma-neighbor/80={}", HOT_FAULTS - 1)));
        assert!(!report.contains("late"));
    }

    #[test]
    fn examples_are_bounded_per_trigger_and_totals_belong_to_one_cache() {
        let mut sites = FaultSites::default();
        sites.history = Some(Default::default());
        let n = EXAMPLES_PER_TRIGGER + 4;
        for index in 0..=n {
            let address = (index as usize + 1) * 8;
            sites.add(address, address + 4);
            let (_, entry) = sites.resume(address).unwrap();
            let reason = if index == n { "rare" } else { "frequent" };
            for _ in 0..HOT_FAULTS {
                sites.record_with(entry, Some(store(reason)));
            }
            assert_eq!(sites.take_hot().len(), 1);
        }
        let report = sites.patch_report().unwrap();
        assert!(report.contains(&format!("store/frequent={n}")));
        assert_eq!(
            report.matches(" frequent/80=").count() as u64,
            EXAMPLES_PER_TRIGGER
        );
        assert_eq!(report.matches(" rare/80=").count(), 1);
        assert!(report.contains("4 additional patches"));
        let mut fresh = FaultSites::default();
        fresh.history = Some(Default::default());
        assert_eq!(fresh.patch_report().unwrap(), "fastmem patch triggers: 0");
        fresh.continue_report(&sites);
        sites.clear();
        assert_eq!(fresh.patch_report().unwrap(), report);
    }

    #[test]
    fn recycled_arena_parts_do_not_mix_fault_histories() {
        let mut sites = FaultSites::parts(0, 256, 2);
        sites.history = Some(Default::default());
        for address in [100, 300] {
            sites.add(address, address + 4);
            let (_, entry) = sites.resume(address).unwrap();
            sites.record_with(entry, Some(store("watch")));
        }
        sites.clear_part(1);
        assert_eq!(
            sites
                .history
                .as_ref()
                .unwrap()
                .pending
                .lock()
                .unwrap()
                .len(),
            1
        );
        sites.clear();
        assert!(sites
            .history
            .as_ref()
            .unwrap()
            .pending
            .lock()
            .unwrap()
            .is_empty());
    }
}
