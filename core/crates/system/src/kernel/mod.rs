// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! State the HLE kernel keeps between calls: virtual memory regions, objects and handles.
//! One module per subsystem.

use frey_gpu::fast_hash::FastMap as HashMap;

pub mod achievements;
pub mod audio;
pub mod content;
pub mod disc_language;
pub mod dlc;
pub mod files;
pub mod graphics;
pub mod handles;
pub mod input;
pub mod layout;
pub mod modules;
pub mod notifications;
pub mod objects;
pub mod pool;
pub mod profiles;
pub mod scheduler;
pub mod spin_loops;
pub mod thread_block;
pub mod time;
pub mod timers;
pub mod title_update;
pub mod tls;
pub mod user_storage;
pub mod variables;
pub mod video;
pub mod virtual_memory;
pub mod xconfig;
#[derive(Default)]
pub struct Kernel {
    pub virtual_memory: virtual_memory::VirtualMemory,
    pub tls: tls::Tls,
    pub variables: variables::Variables,
    /// Physical allocations by window address: (size, protection)
    pub physical_allocations: std::collections::BTreeMap<u32, (u32, u32)>,
    pub clock: time::Clock,
    /// The network library's last error (WSAGetLastError; one for all threads, an approximation)
    pub network_error: u32,
    /// Effective 13-byte XNetStartupParams from NetDll_XNetStartup (for NetDll_XNetGetOpt)
    pub xnet_startup_params: Option<[u8; 13]>,
    /// Launch data the title set for the next title it launches (XamLoaderSetLaunchData)
    pub launch_data: Option<Vec<u8>>,
    /// The guest path of the executable the title asked to start in its place
    /// (XamLoaderLaunchTitle); the run stops and the host starts it (`System::take_launch`)
    pub launch_request: Option<String>,
    /// Sockets made (NetDll_socket) and the next socket handle
    pub sockets: frey_gpu::fast_hash::FastSet<u32>,
    pub next_socket: u32,
    pub handles: handles::Handles,
    pub audio: audio::Audio,
    /// User APCs waiting for their thread's next alertable wait, by KTHREAD: (routine,
    /// context, io status) — I/O completion routines (`hle::xboxkrnl::sync::deliver_apc`)
    pub user_apcs: HashMap<u32, std::collections::VecDeque<[u32; 3]>>,
    /// The guest trampoline APCs run through (0 until first needed)
    pub apc_stub: u32,
    /// The guest trampoline DPC routines run through (0 until first needed)
    pub dpc_stub: u32,
    /// KTHREADs of XAM tasks XamTaskCancel asked to stop (`XamTaskShouldExit` tells them)
    pub cancelled_tasks: std::collections::HashSet<u32>,
    /// Kernel pool blocks (ExAllocatePool*)
    pub pool: pool::Pool,
    /// The title's execution info block (XamGetExecutionId; 0 until first asked)
    pub execution_id: u32,
    /// The contended critical section trampoline (`hle::xboxkrnl::critical_section`)
    pub critical_section_stub: u32,
    /// Threads (KTHREAD) waiting for each critical section
    pub section_waiters: HashMap<u32, frey_gpu::fast_hash::FastSet<u32>>,
    pub input: input::Input,
    pub graphics: graphics::Graphics,
    /// Guest block holding the graphics interrupt callback for the interrupt thread
    pub graphics_callback_block: Option<u32>,
    pub profiles: profiles::Profiles,
    /// Where profiles, their settings and saves are kept between runs (None: for the run only)
    pub user_storage: Option<user_storage::Storage>,
    /// The console language titles are told (XC_LANGUAGE id; `xconfig::language_from_host`)
    pub language: xconfig::ConsoleLanguage,
    /// Profile settings titles wrote, by (XUID, title id): setting id → value (loaded from the
    /// storage when first asked for)
    pub profile_settings:
        HashMap<(u64, u32), std::collections::BTreeMap<u32, user_storage::SettingValue>>,
    pub achievements: achievements::Achievements,
    pub notifications: notifications::Notifications,
    pub files: files::FileSystem,
    pub modules: modules::Modules,
    /// LZX decompression contexts (LDICreateDecompression) by handle
    pub lzx: HashMap<u32, lzxd::Lzxd>,
    pub timers: timers::Timers,
    pub scheduler: scheduler::Scheduler,
    /// PCR, KTHREAD and TLS blocks of exited threads, oldest first, for new threads
    /// (`system::create_thread`): titles that start threads all the time (Alone in the Dark,
    /// thousands in a minute) ran the system data window out
    pub spare_thread_blocks: std::collections::VecDeque<thread_block::ThreadBlock>,
    /// Stand-ins for exited threads whose handles stay open (a signaled thread header, 16
    /// bytes, instead of the whole KTHREAD), live and free ones: Alone in the Dark never
    /// closes the handles of its thousands of one-shot worker threads
    pub thread_tombstones: frey_gpu::fast_hash::FastSet<u32>,
    pub free_thread_tombstones: Vec<u32>,
    /// The title's KPROCESS (made with the first thread; 0 before)
    pub title_process: u32,
    /// Address of the stub threads return to when their start routine ends
    pub thread_exit_stub: u32,
    /// Stack size of threads created with size 0
    pub default_stack_size: u32,
    pub next_thread_id: u32,
    /// System stubs: address of their `sc` → the HLE function it calls
    pub internal_calls: crate::address_map::AddressMap<crate::hle::Function>,
    /// Notable kernel events for reports (services answered as unavailable, ...)
    pub log: Vec<String>,
    /// Lines `note_once` already logged (hot HLE paths note approximations without scanning
    /// the log)
    pub noted: frey_gpu::fast_hash::FastSet<String>,
    /// Keys `note_once_keyed` already logged
    pub noted_keys: frey_gpu::fast_hash::FastSet<u64>,
}

/// `note_once_keyed` tags (bits 32 and up)
pub const NOTE_CRITICAL_SECTION: u64 = 2 << 32;
pub const NOTE_PROFILE_SETTING: u64 = 3 << 32;
pub const NOTE_LOGON_TITLE_ID: u64 = 5 << 32;
pub const NOTE_APP_MESSAGE: u64 = 6 << 32;

impl Kernel {
    /// Logs the note `make` builds the first time `key` comes: for hot paths (no text is
    /// built or hashed on later calls). Keys: a `NOTE_*` tag in the top bits, a value below.
    pub fn note_once_keyed(&mut self, key: u64, make: impl FnOnce() -> String) {
        if self.noted_keys.insert(key) {
            self.log.push(make());
        }
    }

    /// The answer to an open sign-in prompt, once there (answered at once without a host):
    /// a name makes a local profile for user 0; then the UI closes (XN_SYS_UI 0) and, with a
    /// new profile, XN_SYS_SIGNINCHANGED tells the title
    pub fn service_signin(
        &mut self,
        memory: &mut crate::memory::GuestMemory,
    ) -> Result<(), frey_cpu::memory::MemoryFault> {
        if !self.profiles.prompt_open {
            return Ok(());
        }
        let answer = {
            let mut exchange = self
                .profiles
                .signin
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if !exchange.host {
                if let Some(id) = exchange.pending() {
                    let name = std::env::var("FREY_PROFILE_NAME")
                        .unwrap_or_else(|_| profiles::DEFAULT_GAMERTAG.into());
                    exchange.answer(id, Some(name));
                }
            }
            exchange.take_answer()
        };
        let Some(answer) = answer else {
            return Ok(());
        };
        self.profiles.prompt_open = false;
        let created = answer
            .map(|name| profiles::Profile::local(name.trim()))
            .filter(|profile| !profile.gamertag.is_empty());
        match &created {
            Some(profile) => self.log.push(format!(
                "sign-in: profile {:?} ({:016X}) signed in as user 0",
                profile.gamertag, profile.xuid
            )),
            None => self.log.push("sign-in: cancelled".into()),
        }
        if let Some(profile) = created {
            if let Some(storage) = &self.user_storage {
                if let Err(error) = storage.sign_in(&profile) {
                    self.log
                        .push(format!("sign-in: profile not stored: {error}"));
                }
            }
            self.profiles.signed_in[0] = Some(profile);
            let mask = self.profiles.signed_in_mask();
            let _held = self
                .scheduler
                .contended
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            self.notifications
                .post(memory, notifications::XN_SYS_SIGNINCHANGED, mask)?;
        }
        let _held = self
            .scheduler
            .contended
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        self.notifications.post(memory, notifications::XN_SYS_UI, 0)
    }

    /// Takes the host storage (`user_storage::from_host`) for the title `title`: user 0 signs in
    /// with the profile stored at the last sign-in, and saves load from and go to it
    pub fn attach_user_storage(&mut self, storage: Option<user_storage::Storage>, title: u32) {
        self.files.content.storage = storage.clone();
        self.files.content.title = title;
        let stored = storage.as_ref().and_then(user_storage::Storage::signed_in);
        if let (Some(profile), Some(_)) = (stored, &self.profiles.signed_in[0]) {
            self.log.push(format!(
                "profile {:?} ({:016X}) signed in from the host storage",
                profile.gamertag, profile.xuid
            ));
            self.profiles.signed_in[0] = Some(profile);
        }
        self.user_storage = storage;
    }

    /// Offers the title `title` its DLC among the host's packages (`dlc::from_host`); every
    /// package taken and every file left out is logged
    pub fn attach_dlc(&mut self, paths: &[std::path::PathBuf], title: u32) {
        let (found, log) = dlc::open_for_title(paths, title);
        self.log.extend(log);
        self.files.content.dlc = found;
    }

    /// Puts the files of the title update the title started with on `update:`
    pub fn attach_title_update(
        &mut self,
        volume: std::sync::Arc<dyn frey_formats::volume::Volume>,
    ) {
        self.files
            .content
            .read_only
            .insert(title_update::DEVICE.into(), volume);
    }

    /// The settings `title` wrote for profile `xuid` (loaded from the storage the first time)
    pub fn profile_settings(
        &mut self,
        xuid: u64,
        title: u32,
    ) -> &mut std::collections::BTreeMap<u32, user_storage::SettingValue> {
        let storage = &self.user_storage;
        self.profile_settings
            .entry((xuid, title))
            .or_insert_with(|| {
                storage
                    .as_ref()
                    .map(|storage| storage.settings(xuid, title))
                    .unwrap_or_default()
            })
    }

    /// Writes the settings `title` keeps for profile `xuid` to the storage, if there is one
    pub fn store_profile_settings(&mut self, xuid: u64, title: u32) {
        let (Some(storage), Some(settings)) = (
            &self.user_storage,
            self.profile_settings.get(&(xuid, title)),
        ) else {
            return;
        };
        if let Err(error) = storage.save_settings(xuid, title, settings) {
            self.log.push(format!(
                "profile settings of {xuid:016X} not stored: {error}"
            ));
        }
    }

    /// Logs `note` the first time only.
    pub fn note_once(&mut self, note: &str) {
        if !self.noted.contains(note) {
            self.noted.insert(note.to_string());
            self.log.push(note.to_string());
        }
    }
}
