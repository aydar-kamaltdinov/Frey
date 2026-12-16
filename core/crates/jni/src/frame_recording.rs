// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The app's "Record frames" button: every session's renderer is wrapped in a recorder that
//! records only when asked (`NativeCore.recordFrames`). A recording holds the guest memory and
//! GPU registers at a frame end and the frames after it (as many as the app's setting asks), and
//! is replayed on the Mac with `frey-replay` (pull it with `adb pull`). `FREY_RECORD` from `debug.frey.env`
//! keeps its own trigger and also answers the button.

use std::path::PathBuf;
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex};

use frey_gpu::renderer::Renderer;
use frey_gpu::replay::{RecordingRenderer, RecordingSpec};

/// The folder the next sessions record into (`NativeCore.setRecordingFolder`); none: the
/// button records nothing
static FOLDER: Mutex<Option<PathBuf>> = Mutex::new(None);

pub fn set_folder(folder: Option<PathBuf>) {
    *FOLDER.lock().unwrap_or_else(|poison| poison.into_inner()) = folder;
}

/// The first recording's file of a session opened now: `frey-<unix seconds>.rec`; the next
/// ones of the same session are numbered after it (`frey-<seconds>-2.rec`...)
fn session_path(folder: &std::path::Path) -> PathBuf {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs());
    folder.join(format!("frey-{seconds}.rec"))
}

/// `renderer` wrapped in a recorder: `FREY_RECORD`'s when set, else one that records on
/// `request` into the folder (made when missing). Without either the renderer is returned as is.
pub fn wrap(renderer: Box<dyn Renderer>, request: &Arc<AtomicU32>) -> Box<dyn Renderer> {
    if let Some(spec) = RecordingSpec::from_env() {
        return Box::new(
            RecordingRenderer::from_spec(renderer, spec).when_requested(request.clone()),
        );
    }
    let folder = FOLDER
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .clone();
    let Some(folder) = folder else {
        return renderer;
    };
    if let Err(error) = std::fs::create_dir_all(&folder) {
        println!(
            "frame recording: {} not made ({error}): button records nothing",
            folder.display()
        );
        return renderer;
    }
    let path = session_path(&folder);
    Box::new(RecordingRenderer::on_request(
        renderer,
        &path.to_string_lossy(),
        request.clone(),
    ))
}
