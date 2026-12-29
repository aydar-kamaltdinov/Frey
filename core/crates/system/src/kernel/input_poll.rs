// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XAM input pacing uses the host service intervals as an emulation policy.
//! Blocking semantics of the original XAM exports have not been established.
//!
//! The scheduler owns one set of deadlines per guest thread. Each row has an
//! independent deadline for every valid user slot, even across different thunks.
//! An early attempt never moves the deadline or reads a guest buffer.

use super::input::{INPUT_INTERVAL, MAX_PADS, OUTPUT_INTERVAL};
use crate::loader::Import;

struct Rule {
    library: &'static str,
    export: &'static str,
    period: u64,
}

// Only for XAM calls with a controller index in r3. Import resolution runs once
// per slot. The hot path uses a row index, with no string comparison or allocation.
const RULES: &[Rule] = &[
    Rule {
        library: "xam.xex",
        export: "XamInputGetState",
        period: INPUT_INTERVAL,
    },
    Rule {
        library: "xam.xex",
        export: "XamInputSetState",
        period: OUTPUT_INTERVAL,
    },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InputPoll(usize);

impl InputPoll {
    pub(crate) fn from_import(import: &Import) -> Option<Self> {
        let name = import.name?;
        RULES
            .iter()
            .position(|rule| {
                name == rule.export && import.library.eq_ignore_ascii_case(rule.library)
            })
            .map(Self)
    }

    pub(crate) fn enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("FREY_NO_INPUT_PACING").as_deref() != Ok("1"))
    }
}

#[derive(Default)]
pub(crate) struct InputPolls {
    next: [[u64; MAX_PADS]; RULES.len()],
}

impl InputPolls {
    /// First call is immediate. Later calls must be at least one period apart.
    /// Late callers start a fresh interval without accumulating unused credits.
    /// Invalid user indices go straight to XAM for its normal error handling.
    pub(crate) fn admit(&mut self, rule: InputPoll, user: u32, now: u64) -> Option<u64> {
        let next = self.next[rule.0].get_mut(user as usize)?;
        if now < *next {
            return Some(*next);
        }
        *next = now.saturating_add(RULES[rule.0].period);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolve(library: &str, name: Option<&'static str>) -> Option<InputPoll> {
        InputPoll::from_import(&Import {
            library: library.into(),
            ordinal: 0,
            name,
        })
    }

    #[test]
    fn only_listed_exports_in_the_right_library_are_paced() {
        assert_eq!(resolve("xboxkrnl.exe", Some("XamInputGetState")), None);
        assert_eq!(resolve("xam.xex", Some("XamInputGetCapabilities")), None);
        assert_eq!(resolve("xam.xex", Some("XamInputGetKeystroke")), None);
        assert_eq!(resolve("xam.xex", None), None);
        for (i, rule) in RULES.iter().enumerate() {
            assert_eq!(resolve(rule.library, Some(rule.export)), Some(InputPoll(i)));
            assert!(crate::hle::find(rule.library, rule.export).is_some());
            assert!(rule.period > 0);
        }
    }

    #[test]
    fn second_call_waits_without_sliding_the_deadline() {
        for (name, period) in [("XamInputGetState", 40_000), ("XamInputSetState", 80_000)] {
            let rule = resolve("XAM.XEX", Some(name)).unwrap();
            let mut polls = InputPolls::default();
            let start = 100;
            let deadline = start + period;
            assert_eq!(polls.admit(rule, 0, start), None);
            assert_eq!(polls.admit(rule, 0, start), Some(deadline));
            assert_eq!(polls.admit(rule, 0, deadline - 1), Some(deadline));
            assert_eq!(polls.admit(rule, 0, deadline), None);
            assert_eq!(polls.admit(rule, 0, deadline + 1), Some(deadline + period));
            let late = deadline + 10 * period;
            assert_eq!(polls.admit(rule, 0, late), None);
            assert_eq!(polls.admit(rule, 0, late + 1), Some(late + period));
        }
    }

    #[test]
    fn threads_controllers_and_exports_are_independent() {
        let get = resolve("xam.xex", Some("XamInputGetState")).unwrap();
        let set = resolve("xam.xex", Some("XamInputSetState")).unwrap();
        let mut a = InputPolls::default();
        let mut b = InputPolls::default();
        for user in 0..MAX_PADS as u32 {
            assert_eq!(a.admit(get, user, 0), None);
            assert_eq!(a.admit(set, user, 0), None);
            assert_eq!(b.admit(get, user, 0), None);
            assert_eq!(a.admit(get, user, 1), Some(INPUT_INTERVAL));
            assert_eq!(a.admit(set, user, 1), Some(OUTPUT_INTERVAL));
        }
        for user in [MAX_PADS as u32, u32::MAX] {
            assert_eq!(a.admit(get, user, 0), None);
            assert_eq!(a.admit(get, user, 1), None);
        }
    }
}
