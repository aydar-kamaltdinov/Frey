// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The Vulkan pipeline cache kept on disk between runs: a pipeline the driver compiled once
//! (seconds of stutter the first time a scene shows) is loaded from it next time.
//!
//! The host names the directory: `set_directory` (the Android app's cache directory) or env
//! `FREY_PIPELINE_CACHE`. The file is `pipelines-<vendor>-<device>.bin`: our header (magic,
//! format version, the driver's cache UUID and version) and the driver's data. A file from
//! another device or driver, or a damaged one, is ignored and replaced.

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use ash::vk;

use crate::device::Device;

const MAGIC: [u8; 8] = *b"FREYPC01";
/// Header: magic, format version (u32), cache UUID (16), driver version (u32), data length (u64)
const HEADER_BYTES: usize = 8 + 4 + 16 + 4 + 8;
/// Changed when the shader translator's output changes, so the old pipelines are dropped
/// instead of accumulating
const FORMAT_VERSION: u32 = 9;
/// Larger files are not loaded (and start over)
const MAX_BYTES: usize = 64 << 20;
/// New pipelines are saved at most this often (and when the renderer goes)
const SAVE_INTERVAL: Duration = Duration::from_secs(10);

static DIRECTORY: Mutex<Option<PathBuf>> = Mutex::new(None);

/// The directory renderers made from now on keep their pipeline cache in (None: env
/// FREY_PIPELINE_CACHE, else no cache on disk).
pub fn set_directory(directory: Option<PathBuf>) {
    *DIRECTORY.lock().unwrap_or_else(|p| p.into_inner()) = directory;
}

fn directory() -> Option<PathBuf> {
    DIRECTORY
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
        .or_else(|| std::env::var_os("FREY_PIPELINE_CACHE").map(PathBuf::from))
}

pub struct PipelineCache {
    pub cache: vk::PipelineCache,
    path: Option<PathBuf>,
    /// Completed pipeline count covered by the last successful save
    saved: u64,
    last_save: Instant,
    /// Bytes of driver data loaded at start (report)
    pub loaded_bytes: usize,
    /// A writer returns its starting count only after replacing the file.
    saving: Option<std::thread::JoinHandle<Option<u64>>>,
}

/// Takes the driver's data and writes the file; false when either failed
fn write_file(
    device: &ash::Device,
    cache: vk::PipelineCache,
    path: &std::path::Path,
    uuid: [u8; 16],
    driver_version: u32,
) -> bool {
    // SAFETY: the cache belongs to this device; taking its data needs no external
    // synchronization with pipeline creation (Vulkan: only merging into and destroying a
    // cache do)
    let Ok(data) = (unsafe { device.get_pipeline_cache_data(cache) }) else {
        return false;
    };
    if data.len() + HEADER_BYTES > MAX_BYTES {
        return false;
    }
    let file = with_header(&data, &uuid, driver_version);
    // Written aside, then renamed: a run stopped midway leaves the old file whole
    let temporary = path.with_extension("tmp");
    path.parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(&temporary, &file))
        .and_then(|()| std::fs::rename(&temporary, path))
        .is_ok()
}

impl PipelineCache {
    /// The cache for `device`, from its file when there is a matching one.
    pub fn new(device: &Device) -> Self {
        // Every launch cold (user's rule: smooth from the first launch; a cache from earlier
        // launches hid what a first launch costs and mixed up comparisons): nothing is read
        // from disk or written there unless FREY_DISK_PIPELINE_CACHE=1. The cache object
        // itself stays: pipelines of one run share compiled shaders through it
        let path = disk_cache_enabled()
            .then(directory)
            .flatten()
            .map(|directory| {
                directory.join(format!(
                    "pipelines-{:04x}-{:08x}.bin",
                    device.vendor_id, device.device_id
                ))
            });
        let data = path
            .as_ref()
            .and_then(|path| std::fs::read(path).ok())
            .and_then(|bytes| {
                payload(&bytes, &device.pipeline_cache_uuid, device.driver_version)
                    .map(<[u8]>::to_vec)
            })
            .unwrap_or_default();
        let create = |data: &[u8]| {
            // SAFETY: data the driver itself gave out for this device (the header checked);
            // a driver that still rejects it fails and an empty cache is made instead
            unsafe {
                device.device.create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default().initial_data(data),
                    None,
                )
            }
        };
        // Measuring (env FREY_PIPELINE_CACHE=none): no cache object, to see what sharing one
        // cache between the pipeline threads costs (simpleperf 12-14: a third of their time in
        // a lock's atomics)
        if std::env::var("FREY_PIPELINE_CACHE").as_deref() == Ok("none") {
            return Self {
                cache: vk::PipelineCache::null(),
                path: None,
                saved: 0,
                last_save: Instant::now(),
                loaded_bytes: 0,
                saving: None,
            };
        }
        let (cache, loaded_bytes) = match create(&data) {
            Ok(cache) => (cache, data.len()),
            Err(_) => (create(&[]).unwrap_or(vk::PipelineCache::null()), 0),
        };
        Self {
            cache,
            path: path.filter(|_| cache != vk::PipelineCache::null()),
            saved: 0,
            last_save: Instant::now(),
            loaded_bytes,
            saving: None,
        }
    }

    /// At shutdown the last writer must finish before comparing its snapshot
    /// with the final count. A failed save leaves the previous count intact.
    fn save_path_if_due(&mut self, completed: u64, force: bool) -> Option<PathBuf> {
        let path = self.path.as_ref()?;
        if let Some(writer) = self.saving.take_if(|saving| force || saving.is_finished()) {
            if let Ok(Some(saved)) = writer.join() {
                self.saved = saved;
            }
        }
        (self.saving.is_none()
            && self.saved != completed
            && (force || self.last_save.elapsed() >= SAVE_INTERVAL))
            .then(|| path.clone())
    }

    /// Writes the cache when pipelines were added and the interval passed (`force`: now, and
    /// waited for). Otherwise the work is done on a thread of its own: taking 23 MiB from the
    /// driver and writing them stopped the renderer's thread for the length of several frames
    /// every time a scene brought new pipelines.
    pub fn save(&mut self, device: &Device, completed: u64, force: bool) {
        let Some(path) = self.save_path_if_due(completed, force) else {
            return;
        };
        let (uuid, driver_version) = (device.pipeline_cache_uuid, device.driver_version);
        self.last_save = Instant::now();
        if force {
            if write_file(&device.device, self.cache, &path, uuid, driver_version) {
                self.saved = completed;
            }
            return;
        }
        let (vulkan, cache) = (device.device.clone(), self.cache);
        self.saving = std::thread::Builder::new()
            .name("frey-pipeline-save".into())
            .spawn(move || {
                write_file(&vulkan, cache, &path, uuid, driver_version).then_some(completed)
            })
            .ok();
    }

    /// Saves what is new and destroys the cache.
    pub fn destroy(&mut self, device: &Device, completed: u64) {
        self.save(device, completed, true);
        // SAFETY: no pipeline creation uses it any more
        unsafe { device.device.destroy_pipeline_cache(self.cache, None) };
        self.cache = vk::PipelineCache::null();
    }
}

/// `data` behind our header for this cache UUID and driver version
fn with_header(data: &[u8], uuid: &[u8; 16], driver_version: u32) -> Vec<u8> {
    let mut file = Vec::with_capacity(HEADER_BYTES + data.len());
    file.extend_from_slice(&MAGIC);
    file.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    file.extend_from_slice(uuid);
    file.extend_from_slice(&driver_version.to_le_bytes());
    file.extend_from_slice(&(data.len() as u64).to_le_bytes());
    file.extend_from_slice(data);
    file
}

/// The driver data of a saved file when it was made for this cache UUID and driver version
fn payload<'a>(bytes: &'a [u8], uuid: &[u8; 16], driver_version: u32) -> Option<&'a [u8]> {
    if bytes.len() < HEADER_BYTES || bytes.len() > MAX_BYTES || bytes[..8] != MAGIC {
        return None;
    }
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let length = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
    (word(8) == FORMAT_VERSION
        && bytes[12..28] == *uuid
        && word(28) == driver_version
        && length == bytes.len() - HEADER_BYTES)
        .then(|| &bytes[HEADER_BYTES..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shutdown_saves_pipelines_completed_after_the_last_frame() {
        let mut cache = PipelineCache {
            cache: vk::PipelineCache::null(),
            path: Some(PathBuf::from("test.bin")),
            saved: 0,
            last_save: Instant::now() - SAVE_INTERVAL,
            loaded_bytes: 0,
            saving: None,
        };
        // The first frame that sees new work can already start a periodic save.
        assert!(cache.save_path_if_due(0, false).is_none());
        assert!(cache.save_path_if_due(3, false).is_some());
        cache.last_save = Instant::now();
        cache.saving = Some(std::thread::spawn(|| Some(3)));
        // Two more pipelines finish before the pool joins, with no further frame.
        assert!(cache.save_path_if_due(5, true).is_some());
        assert_eq!(cache.saved, 3);
        cache.saving = Some(std::thread::spawn(|| None));
        assert!(
            cache.save_path_if_due(5, true).is_some(),
            "retry on failure"
        );
        cache.saving = Some(std::thread::spawn(|| Some(5)));
        assert!(cache.save_path_if_due(5, true).is_none(), "already saved");
    }

    #[test]
    fn only_a_matching_whole_file_is_loaded() {
        let (uuid, other) = ([7u8; 16], [8u8; 16]);
        let file = with_header(b"driver data", &uuid, 42);
        assert_eq!(payload(&file, &uuid, 42), Some(&b"driver data"[..]));
        assert_eq!(payload(&file, &other, 42), None, "another device");
        assert_eq!(payload(&file, &uuid, 43), None, "another driver version");
        let mut old = file.clone();
        old[8..12].copy_from_slice(&(FORMAT_VERSION - 1).to_le_bytes());
        assert_eq!(payload(&old, &uuid, 42), None, "older translator");
        assert_eq!(
            payload(&file[..file.len() - 1], &uuid, 42),
            None,
            "cut short"
        );
        let mut damaged = file.clone();
        damaged[0] ^= 1;
        assert_eq!(payload(&damaged, &uuid, 42), None, "not ours");
    }
}

/// Whether the pipeline cache is read from and written to disk (env FREY_DISK_PIPELINE_CACHE=1;
/// off by default: every launch is a first launch)
fn disk_cache_enabled() -> bool {
    std::env::var_os("FREY_DISK_PIPELINE_CACHE").is_some_and(|v| v == "1")
}
