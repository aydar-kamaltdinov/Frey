// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The kernel's log lines (`kernel.log`: DLC taken, the console language, sign-ins, notes) and
//! its file requests (`kernel.files.log`: opens, directory queries, content calls) written to
//! the app's log (stderr, `log.txt`) as they come, so a run that hangs or is closed still leaves
//! them. The command line prints the same logs whole at its end; here they stay in memory too,
//! only a cursor moves.

use std::io::Write;

use frey_system::System;

/// How far each log has been written
#[derive(Default)]
pub struct LogLines {
    /// Kernel log lines written (the log only grows)
    kernel: usize,
    /// File log lines written, counted from the session's start (the log keeps only its latest
    /// lines: `FileLog::total` counts the dropped ones too)
    files: u64,
}

impl LogLines {
    /// Writes the lines added since the last call, in one write
    pub fn write_new(&mut self, system: &System, out: &mut impl Write) {
        let mut text = String::new();
        let kernel = &system.kernel.log;
        for line in kernel.iter().skip(self.kernel) {
            text.push_str("kernel: ");
            text.push_str(line);
            text.push('\n');
        }
        self.kernel = kernel.len();

        let files = &system.kernel.files.log;
        let total = files.total();
        let new = total - self.files;
        let kept = new.min(files.len() as u64);
        if new > kept {
            text.push_str(&format!(
                "file: {} lines not written (dropped from the kept {} before this write; env FREY_FILE_LOG keeps all)\n",
                new - kept,
                files.len()
            ));
        }
        for line in files.iter().skip(files.len() - kept as usize) {
            text.push_str("file: ");
            text.push_str(line);
            text.push('\n');
        }
        self.files = total;

        if !text.is_empty() {
            let _ = out.write_all(text.as_bytes());
        }
    }
}
