// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Device temperatures and GPU clock, sampled once per history line of the report
//! (`session.rs`), so a run shows how hot the phone got and whether it throttled.
//!
//! The thermal zones are found once by their type name (`/sys/class/thermal/*/type`), then
//! only their `temp` files are read. Missing or unreadable files leave their field out; the
//! line says what was readable, nothing is guessed.

use std::fs;
use std::path::PathBuf;

const THERMAL_DIR: &str = "/sys/class/thermal";
/// Qualcomm KGSL GPU: current clock in Hz and busy share of the last sampling window
const GPU_CLOCK_FILE: &str = "/sys/class/kgsl/kgsl-3d0/gpuclk";
const GPU_BUSY_FILE: &str = "/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage";
/// Current clock of the first core of each CPU cluster (kHz)
const CPU_CLOCK_FILES: [(&str, &str); 2] = [
    (
        "small",
        "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
    ),
    (
        "big",
        "/sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq",
    ),
];
/// Zone groups by type-name prefix; the hottest zone of a group is shown
const GROUPS: [(&str, &str); 3] = [
    ("cpu small", "cpu-0-"),
    ("cpu big", "cpu-1-"),
    ("gpu", "gpuss-"),
];
/// Single zones by exact type name
const SINGLE: [(&str, &str); 2] = [("battery", "battery"), ("skin", "sys-therm-0")];
/// Thermal zones report millidegrees Celsius
const MILLI: f64 = 1000.0;

pub struct DeviceHeat {
    /// (label, temp files of the zones in the group)
    groups: Vec<(&'static str, Vec<PathBuf>)>,
}

impl DeviceHeat {
    pub fn find() -> Self {
        let mut zones: Vec<(String, PathBuf)> = Vec::new();
        if let Ok(entries) = fs::read_dir(THERMAL_DIR) {
            for entry in entries.flatten() {
                let dir = entry.path();
                let Ok(kind) = fs::read_to_string(dir.join("type")) else {
                    continue;
                };
                zones.push((kind.trim().to_string(), dir.join("temp")));
            }
        }
        let mut groups = Vec::new();
        for (label, prefix) in GROUPS {
            let files = zones
                .iter()
                .filter(|(k, _)| k.starts_with(prefix))
                .map(|(_, p)| p.clone())
                .collect();
            groups.push((label, files));
        }
        for (label, name) in SINGLE {
            let files = zones
                .iter()
                .filter(|(k, _)| k == name)
                .map(|(_, p)| p.clone())
                .collect();
            groups.push((label, files));
        }
        Self { groups }
    }

    /// One line part: "heat: cpu small 55°C, cpu big 62°C, gpu 51°C, battery 35°C, skin 46°C;
    /// GPU 900 MHz 40% busy; CPU small 2246 MHz, big 2227 MHz"
    pub fn sample(&self) -> String {
        let mut temps = Vec::new();
        for (label, files) in &self.groups {
            let hottest = files.iter().filter_map(|file| read_number(file)).max();
            if let Some(milli) = hottest {
                temps.push(format!("{label} {:.0}°C", milli as f64 / MILLI));
            }
        }
        let mut line = format!("heat: {}", temps.join(", "));
        let clock = read_number(&PathBuf::from(GPU_CLOCK_FILE));
        let busy = read_number(&PathBuf::from(GPU_BUSY_FILE));
        if let Some(hz) = clock {
            line += &format!("; GPU {} MHz", hz / 1_000_000);
        }
        if let Some(percent) = busy {
            line += &format!(" {percent}% busy");
        }
        let cpu: Vec<String> = CPU_CLOCK_FILES
            .iter()
            .filter_map(|(label, file)| {
                read_number(&PathBuf::from(file)).map(|khz| format!("{label} {} MHz", khz / 1000))
            })
            .collect();
        if !cpu.is_empty() {
            line += &format!("; CPU {}", cpu.join(", "));
        }
        line
    }
}

/// The first integer in the file ("40 %" → 40); None when unreadable
fn read_number(file: &PathBuf) -> Option<i64> {
    let text = fs::read_to_string(file).ok()?;
    let digits: String = text
        .trim()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '-')
        .collect();
    digits.parse().ok()
}
