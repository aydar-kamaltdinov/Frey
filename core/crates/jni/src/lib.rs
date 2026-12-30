// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! JNI entry points of `libfrey.so` for the Android app (`dev.frey.emu.core.NativeCore`).
//!
//! The app walks the games directory through the Storage Access Framework and hands us one
//! descriptor per candidate; we take ownership of it, read the metadata and close it.
//!
//! A game runs as a session (`session::Session`) behind a `jlong` handle: opened, run, reported
//! on, paused and closed from the app's emulation thread. The UI accesses the shared
//! fields of Handle, never the running System.

mod frame_recording;
mod log_lines;
mod record;
mod session;
#[cfg(target_os = "android")]
mod sound;
mod window;

use std::fs::File;
use std::os::fd::FromRawFd;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use frey_formats::game::{self, DumpFormat};
use frey_formats::storage::{FileStorage, ReadAt};
use frey_formats::volume::gdfx::GdfxVolume;
use frey_formats::volume::zarchive::ZArchiveVolume;
use frey_formats::volume::Volume;
use frey_formats::xcontent::{self, VolumeDescriptor, XContentHeader};
use frey_formats::Result;
use jni::objects::{JClass, JObject, JString};
use jni::sys::{jboolean, jbyteArray, jint, jlong, jstring, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;

/// What the descriptor is, as the app found it (`NativeCore.KIND_*`).
const KIND_EXECUTABLE: jint = 0;
const KIND_DISC_IMAGE: jint = 1;
const KIND_PACKAGE: jint = 2;
const KIND_ZARCHIVE: jint = 3;

fn read(fd: jint, kind: jint) -> Result<Vec<u8>> {
    // SAFETY: the app detached this descriptor for us; nothing else closes it
    let file = unsafe { File::from_raw_fd(fd) };
    let storage: Arc<dyn ReadAt> = Arc::new(FileStorage::new(file)?);
    match kind {
        KIND_EXECUTABLE => {
            let metadata = game::executable_metadata(storage.as_ref())?;
            Ok(record::game(&metadata, DumpFormat::Folder.label()))
        }
        KIND_DISC_IMAGE | KIND_ZARCHIVE => {
            let (volume, format): (Box<dyn Volume>, _) = if kind == KIND_ZARCHIVE {
                (
                    Box::new(ZArchiveVolume::open(storage)?),
                    DumpFormat::ZArchive,
                )
            } else {
                (Box::new(GdfxVolume::open(storage)?), DumpFormat::DiscImage)
            };
            let executable = volume.open(game::EXECUTABLE)?;
            let metadata = game::executable_metadata(executable.as_ref())?;
            Ok(record::game(&metadata, format.label()))
        }
        KIND_PACKAGE => {
            if xcontent::signature(&storage.read_vec(0, 4)?).is_none() {
                return Ok(record::not_a_game());
            }
            let header = XContentHeader::read(storage.as_ref())?;
            // A title update goes with its game as its DLC does (`kernel::title_update`)
            if matches!(
                header.kind,
                xcontent::ContentKind::Marketplace | xcontent::ContentKind::TitleUpdate
            ) {
                return Ok(record::dlc(&header));
            }
            if !header.kind.is_game() {
                return Ok(record::not_a_game());
            }
            let format = match header.descriptor {
                VolumeDescriptor::Svod { .. } => DumpFormat::GamesOnDemand,
                VolumeDescriptor::Stfs(_) => DumpFormat::Package(header.kind),
            };
            let metadata = game::package_metadata(storage.as_ref())?;
            Ok(record::game(&metadata, format.label()))
        }
        other => Ok(record::error(&format!("unknown descriptor kind {other}"))),
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_readMetadata(
    env: JNIEnv,
    _class: JClass,
    fd: jint,
    kind: jint,
) -> jbyteArray {
    let bytes = match read(fd, kind) {
        Ok(bytes) => bytes,
        Err(error) => record::error(&error.to_string()),
    };
    match env.byte_array_from_slice(&bytes) {
        Ok(array) => array.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

const ILLEGAL_ARGUMENT: &str = "java/lang/IllegalArgumentException";

struct Handle {
    session: session::Session,
    display: Arc<Mutex<Option<window::Display>>>,
    presented: Arc<std::sync::atomic::AtomicU64>,
    capture: Arc<std::sync::atomic::AtomicBool>,
    record: Arc<std::sync::atomic::AtomicU32>,
    controls: Arc<frey_system::kernel::input::HostControls>,
    signin: Arc<Mutex<frey_system::kernel::profiles::SigninExchange>>,
}

/// # Safety
/// `handle` is a live value from `openSession`, used from the emulation thread.
/// Borrow only the session field. UI calls can concurrently borrow sibling fields.
unsafe fn session_mut<'a>(handle: jlong) -> &'a mut session::Session {
    &mut (*(handle as *mut Handle)).session
}

/// The Vulkan driver library the next session renders with (null: the system driver), from
/// the app's driver list (`frey_vulkan::driver`).
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setVulkanDriver(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
) {
    let path: Option<String> = if path.is_null() {
        None
    } else {
        env.get_string(&path).ok().map(Into::into)
    };
    #[cfg(target_os = "android")]
    frey_vulkan::driver::choose(path);
    #[cfg(not(target_os = "android"))]
    let _ = path;
}

/// Turnip's flags (`TU_DEBUG`, comma separated; empty: none): Turnip reads them from the
/// environment when the chosen driver makes its device, so they are set before the next session
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setTuDebug(
    mut env: JNIEnv,
    _class: JClass,
    flags: JString,
) {
    let flags: String = env.get_string(&flags).map(Into::into).unwrap_or_default();
    // SAFETY: set before the session's threads start (no other thread reads the environment)
    if flags.is_empty() {
        std::env::remove_var("TU_DEBUG");
    } else {
        std::env::set_var("TU_DEBUG", &flags);
        eprintln!("renderer: TU_DEBUG={flags}");
    }
}

/// Whether frames go straight into the window through a Vulkan swapchain (else the app
/// copies them into it). Any thread; renderers follow at their next frame.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setDirectPresent(
    _env: JNIEnv,
    _class: JClass,
    enabled: jboolean,
) {
    frey_vulkan::present::set_wanted(enabled != JNI_FALSE);
}

/// The display's refresh rate, read once when the app starts.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setDisplayRefreshRate(
    _env: JNIEnv,
    _class: JClass,
    hz: jni::sys::jint,
) {
    frey_system::system::parallel::set_display_hz(hz.max(0) as u32);
    // Frames reaching the screen steer the guest's vblank (`display_sync`)
    frey_vulkan::present::set_display_listeners(
        frey_system::system::display_sync::set_nominal_refresh,
        frey_system::system::display_sync::note_displayed,
    );
}

/// The directory sessions opened from now on keep the Vulkan pipeline cache in (the app's
/// cache directory): pipelines compiled once load from it on the next run.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setPipelineCacheDirectory(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
) {
    let path: Option<String> = if path.is_null() {
        None
    } else {
        env.get_string(&path).ok().map(Into::into)
    };
    frey_vulkan::pipeline_cache::set_directory(path.map(std::path::PathBuf::from));
}

/// The directory sessions opened from now on keep the player's profile, its settings and the
/// games' saves in (the app's files directory); null: none (every run starts afresh).
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setProfileDirectory(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
) {
    let path = optional_string(&mut env, &path);
    frey_system::kernel::user_storage::set_directory(path.map(std::path::PathBuf::from));
}

/// The DLC and title update packages sessions opened from now on have for their title
/// (`kernel::dlc`, `kernel::title_update`): host paths one per line (the app's library found
/// them for the game); null: env FREY_DLC
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setDlcPaths(
    mut env: JNIEnv,
    _class: JClass,
    paths: JString,
) {
    let paths = optional_string(&mut env, &paths).map(|text| {
        text.lines()
            .filter(|line| !line.is_empty())
            .map(std::path::PathBuf::from)
            .collect()
    });
    frey_system::kernel::dlc::set_paths(paths);
}

/// The console language sessions opened from now on report (XC_LANGUAGE id, 1-12; 0: the
/// default, English)
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setGameLanguage(
    _env: JNIEnv,
    _class: JClass,
    language: jint,
) {
    let language = u32::try_from(language)
        .ok()
        .filter(|&language| language != 0);
    frey_system::kernel::xconfig::set_language(language);
}

/// Choose how workers handle a cold block in the next session.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setSynchronousJit(
    _env: JNIEnv,
    _class: JClass,
    enabled: jboolean,
) {
    frey_system::system::parallel::set_synchronous_jit(enabled != JNI_FALSE);
}

/// The enhancements sessions opened from now on apply: their ids, comma separated (empty:
/// none; null: each one's default)
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setEnhancements(
    mut env: JNIEnv,
    _class: JClass,
    ids: JString,
) {
    let ids: Option<Vec<String>> = if ids.is_null() {
        None
    } else {
        let text: String = env.get_string(&ids).map(Into::into).unwrap_or_default();
        Some(
            text.split(',')
                .map(|id| id.trim().to_string())
                .filter(|id| !id.is_empty())
                .collect(),
        )
    };
    frey_system::enhancements::set_enabled(ids);
}

/// Every enhancement for the settings: one line each, `id`, name, description and 1/0 (on by
/// default) separated by tabs
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_enhancements<'local>(
    env: JNIEnv<'local>,
    _class: JClass,
) -> JString<'local> {
    let lines: Vec<String> = frey_system::enhancements::ENHANCEMENTS
        .iter()
        .map(|enhancement| {
            format!(
                "{}\t{}\t{}\t{}",
                enhancement.id,
                enhancement.name,
                enhancement.description,
                u8::from(enhancement.on_by_default)
            )
        })
        .collect();
    env.new_string(lines.join("\n"))
        .unwrap_or_else(|_| JString::from(jni::objects::JObject::null()))
}

/// The languages the game at `path` (dump folder, disc image or package) has, as XC_LANGUAGE
/// ids in order; throws IllegalArgumentException with the reason when they cannot be read
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_gameLanguages(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
) -> jni::sys::jintArray {
    let path: String = env.get_string(&path).map(Into::into).unwrap_or_default();
    let languages = game::open(std::path::Path::new(&path)).and_then(|dump| {
        dump.ok_or_else(|| frey_formats::Error::unsupported("not a game"))?
            .languages()
    });
    let ids: Vec<jint> = match languages {
        Ok(languages) => languages.iter().map(|(id, _)| *id as jint).collect(),
        Err(error) => {
            let _ = env.throw_new(ILLEGAL_ARGUMENT, format!("{path}: {error}"));
            return std::ptr::null_mut();
        }
    };
    match env.new_int_array(ids.len() as i32) {
        Ok(array) => {
            let _ = env.set_int_array_region(&array, 0, &ids);
            array.into_raw()
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// A Java string, None for null
fn optional_string(env: &mut JNIEnv, text: &JString) -> Option<String> {
    if text.is_null() {
        None
    } else {
        env.get_string(text).ok().map(Into::into)
    }
}

/// The profile storage in `directory`, None when the path cannot be read
fn profile_storage(
    env: &mut JNIEnv,
    directory: &JString,
) -> Option<frey_system::kernel::user_storage::Storage> {
    optional_string(env, directory)
        .map(|path| frey_system::kernel::user_storage::Storage::at(path.into()))
}

/// The name of the profile stored in `directory` (the one games sign in with), null when none
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_profileName<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass,
    directory: JString,
) -> JString<'local> {
    let name = profile_storage(&mut env, &directory)
        .and_then(|storage| storage.signed_in())
        .map(|profile| profile.gamertag);
    match name.and_then(|name| env.new_string(name).ok()) {
        Some(text) => text,
        None => JString::from(jni::objects::JObject::null()),
    }
}

/// The XUID of the profile games sign in with in `directory`, as 16 hex digits (null: none).
/// Save transfer tells by it whether saves come from this profile (titles may keep it inside
/// their saves)
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_profileXuid<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass,
    directory: JString,
) -> JString<'local> {
    let xuid = profile_storage(&mut env, &directory)
        .and_then(|storage| storage.signed_in())
        .map(|profile| format!("{:016X}", profile.xuid));
    match xuid.and_then(|text| env.new_string(text).ok()) {
        Some(text) => text,
        None => JString::from(jni::objects::JObject::null()),
    }
}

/// Signs in the profile `xuid` (16 hex digits) named `name` in `directory`, made if it is new:
/// imported saves keep the XUID of the profile that made them; whether it was stored
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_signInProfile(
    mut env: JNIEnv,
    _class: JClass,
    directory: JString,
    xuid: JString,
    name: JString,
) -> jboolean {
    let xuid =
        optional_string(&mut env, &xuid).and_then(|text| u64::from_str_radix(&text, 16).ok());
    let name = optional_string(&mut env, &name).unwrap_or_default();
    let gamertag: String = name
        .trim()
        .chars()
        .take(frey_system::kernel::profiles::GAMERTAG_CAPACITY - 1)
        .collect();
    let signed_in = match (profile_storage(&mut env, &directory), xuid) {
        (Some(storage), Some(xuid)) if !gamertag.is_empty() => storage
            .sign_in(&frey_system::kernel::profiles::Profile { xuid, gamertag })
            .is_ok(),
        _ => false,
    };
    if signed_in {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

/// Makes the profile `name` in `directory` (replacing which one games sign in with); whether
/// it was stored
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_createProfile(
    mut env: JNIEnv,
    _class: JClass,
    directory: JString,
    name: JString,
) -> jboolean {
    let name = optional_string(&mut env, &name).unwrap_or_default();
    let created = profile_storage(&mut env, &directory)
        .is_some_and(|storage| storage.create_profile(&name).is_ok());
    if created {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

/// Renames the profile in `directory` (its saves stay); whether it was stored
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_renameProfile(
    mut env: JNIEnv,
    _class: JClass,
    directory: JString,
    name: JString,
) -> jboolean {
    let name = optional_string(&mut env, &name).unwrap_or_default();
    let renamed = profile_storage(&mut env, &directory)
        .is_some_and(|storage| storage.rename_profile(&name).is_ok());
    if renamed {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

/// Removes the profile in `directory` with its settings and saves; whether it is gone
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_deleteProfile(
    mut env: JNIEnv,
    _class: JClass,
    directory: JString,
) -> jboolean {
    let deleted = profile_storage(&mut env, &directory)
        .is_some_and(|storage| storage.delete_profile().is_ok());
    if deleted {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

/// The kernel's log (stdout and stderr: warnings, unimplemented calls, the journal printed when
/// the game stops on a fault — threads, registers, last kernel calls) goes to the file at `path`
/// from now on, emptied first. An app's stdout and stderr go nowhere on Android: without this a
/// stopped game left no trace of why.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setLogFile(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
) -> jboolean {
    let Ok(path) = env.get_string(&path).map(String::from) else {
        return JNI_FALSE;
    };
    let Ok(file) = std::fs::File::create(&path) else {
        return JNI_FALSE;
    };
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    use std::os::fd::AsRawFd;
    // SAFETY: duplicating a file descriptor this function owns onto the process's standard ones
    let redirected = unsafe {
        libc::dup2(file.as_raw_fd(), libc::STDOUT_FILENO) >= 0
            && libc::dup2(file.as_raw_fd(), libc::STDERR_FILENO) >= 0
    };
    if redirected {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

/// Debugging on the phone without a rebuild: the system property `debug.frey.env` holds
/// `NAME=value` pairs separated by `;` (`adb shell setprop debug.frey.env
/// "FREY_JIT_MAP=/sdcard/Android/data/dev.frey.emu/files/jit.map"`), set as environment
/// variables before a session opens. Most are read once per process: the app is restarted
/// after a change.
#[cfg(target_os = "android")]
fn environment_from_property() {
    extern "C" {
        fn __system_property_get(
            name: *const std::ffi::c_char,
            value: *mut std::ffi::c_char,
        ) -> i32;
    }
    // PROP_VALUE_MAX
    let mut value = [0 as std::ffi::c_char; 92];
    // SAFETY: a NUL-terminated name and a buffer of PROP_VALUE_MAX bytes
    let length = unsafe { __system_property_get(c"debug.frey.env".as_ptr(), value.as_mut_ptr()) };
    if length <= 0 {
        return;
    }
    // SAFETY: the call wrote a NUL-terminated string
    let text = unsafe { std::ffi::CStr::from_ptr(value.as_ptr()) }.to_string_lossy();
    for pair in text.split(';') {
        if let Some((name, value)) = pair.split_once('=') {
            std::env::set_var(name.trim(), value.trim());
        }
    }
}

#[cfg(not(target_os = "android"))]
fn environment_from_property() {}

/// Opens the game at `path` (a dump folder, disc image or package). Throws
/// IllegalArgumentException when it cannot be loaded.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_openSession(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
) -> jlong {
    let path: String = match env.get_string(&path) {
        Ok(text) => text.into(),
        Err(_) => return 0,
    };
    environment_from_property();
    match session::Session::open(std::path::Path::new(&path)) {
        Ok(session) => {
            let display = session.display();
            let presented = session.presented();
            let capture = session.capture_flag();
            let record = session.record_flag();
            let controls = session.controls();
            let signin = session.signin();
            Box::into_raw(Box::new(Handle {
                session,
                display,
                presented,
                capture,
                record,
                controls,
                signin,
            })) as jlong
        }
        Err(message) => {
            let _ = env.throw_new(ILLEGAL_ARGUMENT, message);
            0
        }
    }
}

/// Pause between runs. The next run resumes the same session.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_pauseSession(
    _env: JNIEnv,
    _class: JClass,
    session: jlong,
) {
    // SAFETY: see `session_mut`
    unsafe { session_mut(session) }.pause();
}

/// Runs the game for `millis` milliseconds; false once it has stopped.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_runSession(
    _env: JNIEnv,
    _class: JClass,
    session: jlong,
    millis: jlong,
) -> jboolean {
    // SAFETY: see `session_mut`
    let running = unsafe { session_mut(session) }.run(Duration::from_millis(millis.max(0) as u64));
    if running {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

/// Frames go to `surface` from now on (null: nowhere). Any thread.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setSurface(
    env: JNIEnv,
    _class: JClass,
    session: jlong,
    surface: JObject,
) {
    // SAFETY: the handle lives until closeSession, which the app orders after this; only the
    // display slot is touched
    let slot = unsafe { &(*(session as *const Handle)).display };
    let window = if surface.is_null() {
        None
    } else {
        // SAFETY: a valid env and Surface reference from the JVM
        unsafe { window::Window::from_surface(env.get_raw().cast(), surface.as_raw().cast()) }
    };
    // The renderer presents into it through a swapchain when it can (the surface takes its
    // own reference); the display copies frames into it otherwise
    frey_vulkan::present::set_window(window.as_ref().map(window::Window::reference));
    let display = window.map(window::Display::start);
    // The old display (and its window) goes away outside the lock
    let old = std::mem::replace(
        &mut *slot.lock().unwrap_or_else(|poison| poison.into_inner()),
        display,
    );
    drop(old);
}

/// The controller (pad 0): XINPUT_GAMEPAD buttons, triggers 0..=255, sticks
/// -32768..=32767 with up and right positive. Any thread; the game sees it from the next slice.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setInput(
    _env: JNIEnv,
    _class: JClass,
    session: jlong,
    buttons: jint,
    left_trigger: jint,
    right_trigger: jint,
    left_x: jint,
    left_y: jint,
    right_x: jint,
    right_y: jint,
) {
    // SAFETY: as in setSurface; only the controls slot is touched
    let slot = unsafe { &(*(session as *const Handle)).controls };
    let axis = |value: jint| value.clamp(i16::MIN as jint, i16::MAX as jint) as i16;
    let trigger = |value: jint| value.clamp(0, u8::MAX as jint) as u8;
    slot.publish(frey_system::kernel::input::Controls {
        buttons: buttons as u16,
        left_trigger: trigger(left_trigger),
        right_trigger: trigger(right_trigger),
        thumbs: [axis(left_x), axis(left_y), axis(right_x), axis(right_y)],
    });
}

/// Frames the game presented so far. Any thread.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_framesPresented(
    _env: JNIEnv,
    _class: JClass,
    session: jlong,
) -> jlong {
    // SAFETY: as in setSurface; only the counter is touched
    let presented = unsafe { &(*(session as *const Handle)).presented };
    presented.load(std::sync::atomic::Ordering::Relaxed) as jlong
}

#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_flushSessionSaves(
    _env: JNIEnv,
    _class: JClass,
    session: jlong,
) -> jboolean {
    // SAFETY: see `session_mut`
    unsafe { session_mut(session) }.flush_saves().into()
}

#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_sessionReport(
    env: JNIEnv,
    _class: JClass,
    session: jlong,
) -> jstring {
    // SAFETY: see `session_mut`
    let report = unsafe { session_mut(session) }.report();
    env.new_string(report)
        .map(|text| text.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

/// Asks for a RenderDoc capture of the next whole frame (taken by the emulation thread;
/// without RenderDoc in the process it only logs). Any thread.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_captureFrame(
    _env: JNIEnv,
    _class: JClass,
    session: jlong,
) -> jboolean {
    // SAFETY: as in framesPresented; only the flag is touched
    let capture = unsafe { &(*(session as *const Handle)).capture };
    capture.store(true, std::sync::atomic::Ordering::Relaxed);
    JNI_TRUE
}

/// The folder the next sessions write frame recordings into (null: none, the "Record frames"
/// button records nothing); see `frame_recording`
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_setRecordingFolder(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
) {
    let folder = if path.is_null() {
        None
    } else {
        env.get_string(&path)
            .ok()
            .map(|text| std::path::PathBuf::from(String::from(text)))
    };
    frame_recording::set_folder(folder);
}

/// Records the guest memory and GPU registers at the next frame end and the `frames` frames
/// after it; the log names the file. Any thread.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_recordFrames(
    _env: JNIEnv,
    _class: JClass,
    session: jlong,
    frames: jint,
) -> jboolean {
    if frames <= 0 {
        return JNI_FALSE;
    }
    // SAFETY: as in framesPresented; only the request is touched
    let record = unsafe { &(*(session as *const Handle)).record };
    record.store(frames as u32, std::sync::atomic::Ordering::Relaxed);
    JNI_TRUE
}

/// The sign-in prompt waiting for the player (the game opened the sign-in UI): its id, 0
/// when none. Any thread.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_signinPrompt(
    _env: JNIEnv,
    _class: JClass,
    session: jlong,
) -> jlong {
    // SAFETY: as in setSurface; only the sign-in slot is touched
    let slot = unsafe { &(*(session as *const Handle)).signin };
    let pending = slot
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .pending();
    pending.unwrap_or(0) as jlong
}

/// The player's answer to sign-in prompt `id`: the new profile's name, null when cancelled.
/// Any thread; the game learns it at its next notification check.
#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_answerSignin(
    mut env: JNIEnv,
    _class: JClass,
    session: jlong,
    id: jlong,
    name: JString,
) {
    let name: Option<String> = if name.is_null() {
        None
    } else {
        env.get_string(&name).ok().map(Into::into)
    };
    // SAFETY: as in setSurface; only the sign-in slot is touched
    let slot = unsafe { &(*(session as *const Handle)).signin };
    slot.lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .answer(id as u64, name);
}

#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_closeSession(
    _env: JNIEnv,
    _class: JClass,
    session: jlong,
) {
    if session != 0 {
        // SAFETY: the value from openSession, closed once
        drop(unsafe { Box::from_raw(session as *mut Handle) });
    }
}
