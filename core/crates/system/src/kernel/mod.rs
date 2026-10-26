//! State the HLE kernel keeps between calls: virtual memory regions, objects and handles.
//! One module per subsystem.

pub mod audio;
pub mod files;
pub mod graphics;
pub mod handles;
pub mod input;
pub mod layout;
pub mod notifications;
pub mod objects;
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

#[derive(Default)]
pub struct Kernel {
    pub virtual_memory: virtual_memory::VirtualMemory,
    pub tls: tls::Tls,
    pub variables: variables::Variables,
    /// Physical allocations by window address: (size, protection)
    pub physical_allocations: std::collections::BTreeMap<u32, (u32, u32)>,
    pub clock: time::Clock,
    pub handles: handles::Handles,
    pub audio: audio::Audio,
    pub input: input::Input,
    pub graphics: graphics::Graphics,
    /// Guest block holding the graphics interrupt callback for the interrupt thread
    pub graphics_callback_block: Option<u32>,
    pub profiles: profiles::Profiles,
    pub notifications: notifications::Notifications,
    pub files: files::FileSystem,
    pub timers: timers::Timers,
    pub scheduler: scheduler::Scheduler,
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
    pub noted: std::collections::HashSet<String>,
}

impl Kernel {
    /// Logs `note` the first time only.
    pub fn note_once(&mut self, note: &str) {
        if !self.noted.contains(note) {
            self.noted.insert(note.to_string());
            self.log.push(note.to_string());
        }
    }
}
