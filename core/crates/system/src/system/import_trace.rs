// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Trace selection and the shared line budget for import and instruction tracing.
//! Policy comes from Frey's FREY_TRACE_* settings. The scheduler owns execution and
//! logging; a trace decision belongs to one call and never leaks into a later call.

use crate::kernel::files::FileLog;

const TRACE_LIMIT: u64 = 100_000;

#[derive(Default)]
pub(super) struct Trace {
    imports: Option<String>,
    after_open: Option<String>,
    skipped_imports: Vec<String>,
    lines: u64,
}

impl Trace {
    pub(super) fn from_env() -> Self {
        Self {
            imports: std::env::var("FREY_TRACE_IMPORT").ok(),
            after_open: std::env::var("FREY_TRACE_AFTER")
                .ok()
                .filter(|text| !text.is_empty()),
            skipped_imports: std::env::var("FREY_TRACE_SKIP")
                .map(|text| text.split(',').map(str::to_string).collect())
                .unwrap_or_default(),
            lines: 0,
        }
    }

    #[cfg(test)]
    pub(super) fn everything_for_test() -> Self {
        Self {
            imports: Some("*".into()),
            ..Self::default()
        }
    }

    pub(super) fn imports_enabled(&self) -> bool {
        self.imports.is_some()
    }

    pub(super) fn note_instruction(&mut self) -> bool {
        if self.lines >= trace_limit() {
            return false;
        }
        self.lines += 1;
        true
    }

    pub(super) fn select_import(
        &mut self,
        name: Option<&str>,
        calls: u64,
        files: &FileLog,
    ) -> bool {
        let Some(filter) = &self.imports else {
            return false;
        };
        if filter != "*" {
            return name.is_some_and(|name| filter.split(',').any(|item| item == name))
                && calls <= trace_limit();
        }
        if let Some(text) = &self.after_open {
            let opened = files.iter().next_back().is_some_and(|line| {
                line.starts_with("open") && line.to_ascii_lowercase().contains(text.as_str())
            });
            if !opened {
                return false;
            }
            self.after_open = None;
        }
        if name.is_some_and(|name| self.skipped_imports.iter().any(|skip| skip == name)) {
            return false;
        }
        self.note_instruction()
    }
}

fn trace_limit() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("FREY_TRACE_LIMIT")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(TRACE_LIMIT)
    })
}
