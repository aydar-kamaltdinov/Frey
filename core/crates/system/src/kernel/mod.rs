//! State the HLE kernel keeps between calls: virtual memory regions, objects and handles.
//! One module per subsystem.

use frey_gpu::fast_hash::FastMap as HashMap;

pub mod audio;
pub mod content;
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
pub mod thread_block;
pub mod time;
pub mod timers;
pub mod tls;
pub mod variables;
pub mod video;
pub mod virtual_memory;
pub mod xconfig;
pub mod xma_decoder;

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
    /// Kernel pool blocks (ExAllocatePool*)
    pub pool: pool::Pool,
    /// The title's execution info block (XamGetExecutionId; 0 until first asked)
    pub execution_id: u32,
    /// The contended critical section trampoline (`hle::xboxkrnl::critical_section`)
    pub critical_section_stub: u32,
    /// Threads (KTHREAD) waiting for each critical section
    pub section_waiters: HashMap<u32, frey_gpu::fast_hash::FastSet<u32>>,
    /// The XMA decoder hardware, for titles that drive it directly (`memory::xma`)
    /// Behind a lock of its own: the workers decode before they take the kernel's lock for
    /// the audio driver's frame call (`System::run_parallel`)
    pub xma_decoder: std::sync::Arc<std::sync::Mutex<xma_decoder::XmaDecoder>>,
    /// This frame's decoding was done by the caller before the audio driver's frame call
    /// (`hle::xboxkrnl::xaudio::wait_for_frame` takes it)
    pub xma_decoded_ahead: bool,
    pub input: input::Input,
    pub graphics: graphics::Graphics,
    /// Guest block holding the graphics interrupt callback for the interrupt thread
    pub graphics_callback_block: Option<u32>,
    pub profiles: profiles::Profiles,
    pub notifications: notifications::Notifications,
    pub files: files::FileSystem,
    pub modules: modules::Modules,
    /// LZX decompression contexts (LDICreateDecompression) by handle
    pub lzx: HashMap<u32, lzxd::Lzxd>,
    pub timers: timers::Timers,
    pub scheduler: scheduler::Scheduler,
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
pub const NOTE_XMA_SILENT: u64 = 1 << 32;
pub const NOTE_CRITICAL_SECTION: u64 = 2 << 32;
pub const NOTE_PROFILE_SETTING: u64 = 3 << 32;
pub const NOTE_CONTENT: u64 = 4 << 32;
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
            self.profiles.signed_in[0] = Some(profile);
            let mask = self.profiles.signed_in_mask();
            self.notifications
                .post(memory, notifications::XN_SYS_SIGNINCHANGED, mask)?;
        }
        self.notifications.post(memory, notifications::XN_SYS_UI, 0)
    }

    /// Logs `note` the first time only.
    pub fn note_once(&mut self, note: &str) {
        if !self.noted.contains(note) {
            self.noted.insert(note.to_string());
            self.log.push(note.to_string());
        }
    }
}
