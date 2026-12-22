// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Device temperatures and CPU/GPU clocks, sampled once per history line of the report
//! (`session.rs`), so a run shows how hot the phone got and whether it throttled.
//!
//! The thermal zones are found once by their type name (`/sys/class/thermal/*/type`), then
//! only their `temp` files are read. Missing or unreadable files leave their field out; the
//! line says what was readable, nothing is guessed.

use std::fs;
use std::path::{Path, PathBuf};

const THERMAL_DIR: &str = "/sys/class/thermal";
/// Qualcomm KGSL GPU: current clock in Hz and busy share of the last sampling window
const GPU_CLOCK_FILE: &str = "/sys/class/kgsl/kgsl-3d0/gpuclk";
const GPU_BUSY_FILE: &str = "/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage";
const CPU_DIR: &str = "/sys/devices/system/cpu";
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
    cpu_clocks: Vec<(String, PathBuf)>,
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
        // SAFETY: sysconf takes a constant query and no pointers. Use configured
        // CPUs, not just those in the app's current affinity mask.
        let count = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_CONF) }.max(0) as usize;
        let cpu_clocks = cpu_clocks(Path::new(CPU_DIR), count);
        Self { groups, cpu_clocks }
    }

    /// One line part: "heat: cpu small 55°C, cpu big 62°C, gpu 51°C, battery 35°C, skin 46°C;
    /// GPU 900 MHz 40% busy; CPU [0 1 2 3] 2246 MHz, [4 5 6] 2227 MHz, [7] 940 MHz"
    pub fn sample(&self) -> String {
        let mut temps = Vec::new();
        for (label, files) in &self.groups {
            let hottest = files.iter().filter_map(|file| read_number(file)).max();
            if let Some(milli) = hottest {
                temps.push(format!("{label} {:.0}°C", milli as f64 / MILLI));
            }
        }
        let mut line = format!("heat: {}", temps.join(", "));
        let clock = read_number(Path::new(GPU_CLOCK_FILE));
        let busy = read_number(Path::new(GPU_BUSY_FILE));
        if let Some(hz) = clock {
            line += &format!("; GPU {} MHz", hz / 1_000_000);
        }
        if let Some(percent) = busy {
            line += &format!(" {percent}% busy");
        }
        let cpu: Vec<String> = self
            .cpu_clocks
            .iter()
            .filter_map(|(label, file)| {
                read_number(file).map(|khz| format!("{label} {} MHz", khz / 1000))
            })
            .collect();
        if !cpu.is_empty() {
            line += &format!("; CPU {}", cpu.join(", "));
        }
        line
    }
}

/// Android may allow reads of cpuN/cpufreq but deny listing the policy
/// directory or reading related_cpus. In that case report each readable core.
fn cpu_clocks(root: &Path, count: usize) -> Vec<(String, PathBuf)> {
    let mut clocks = Vec::new();
    for index in 0..count {
        let dir = root.join(format!("cpu{index}/cpufreq"));
        let file = dir.join("scaling_cur_freq");
        if read_number(&file).is_none() {
            continue;
        }
        let cores = fs::read_to_string(dir.join("related_cpus")).unwrap_or_default();
        let label = match cores.trim() {
            "" => format!("[{index}]"),
            ids => format!("[{ids}]"),
        };
        if !clocks.iter().any(|(seen, _)| seen == &label) {
            clocks.push((label, file));
        }
    }
    clocks
}

/// The first integer in the file ("40 %" → 40); None when unreadable
fn read_number(file: &Path) -> Option<i64> {
    let text = fs::read_to_string(file).ok()?;
    let digits: String = text
        .trim()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '-')
        .collect();
    digits.parse().ok()
}

#[test]
fn clocks_group_related_cores_and_keep_unlabelled_ones() {
    let root = std::env::temp_dir().join(format!("frey-clocks-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    for (index, group) in ["0 1", "0 1", "2", ""].into_iter().enumerate() {
        let dir = root.join(format!("cpu{index}/cpufreq"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("scaling_cur_freq"), "940000\n").unwrap();
        if !group.is_empty() {
            fs::write(dir.join("related_cpus"), group).unwrap();
        }
    }
    let clocks = cpu_clocks(&root, 5);
    fs::remove_dir_all(&root).unwrap();
    let labels: Vec<_> = clocks.iter().map(|(label, _)| label.as_str()).collect();
    assert_eq!(labels, ["[0 1]", "[2]", "[3]"]);
}
