// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest-visible kernel structures. Offsets from xkelib's `kernel/kePrivateStructs.h`
//! (homebrew kernel headers, `references/cache/xkelib`), each confirmed when a title touches it.
//! Only the fields we fill are listed; everything else stays zero.

/// Processor control region (KPCR), addressed by r13 in every guest thread; size 0x2D8.
pub mod pcr {
    pub const SIZE: u32 = 0x2D8;
    /// TLS block of `__declspec(thread)` data
    pub const TLS_DATA: u32 = 0x00;
    pub const CURRENT_IRQL: u32 = 0x18;
    pub const STACK_BASE: u32 = 0x70;
    pub const STACK_LIMIT: u32 = 0x74;
    /// PrcbData.CurrentThread (KPRCB starts at 0x100): NFS 8262EC60 `lwz r11,0x100(r13)`
    pub const CURRENT_THREAD: u32 = 0x100;
    /// PrcbData.Number: the hardware thread (0-5) the guest thread runs on. NFS indexes
    /// per-processor D3D events with it (825AAA9C `lbz r10,0x10C(r13)`)
    pub const PROCESSOR_NUMBER: u32 = 0x10C;
}

/// Kernel thread object (KTHREAD); size 0xAB0.
pub mod thread {
    pub const SIZE: u32 = 0xAB0;
    pub const STACK_BASE: u32 = 0x5C;
    pub const STACK_LIMIT: u32 = 0x60;
    pub const TLS_DATA: u32 = 0x68;
    pub const PRIORITY: u32 = 0x70;
    pub const CREATE_PROCESS_TYPE: u32 = 0x72;
    pub const CURRENT_PROCESS_TYPE: u32 = 0x73;
    pub const USER_MODE_DISPATCHER: u32 = 0x124;
    pub const USER_MODE_TRAP_FRAME: u32 = 0x128;
    /// UFC Undisputed 3, 823C3DD4: after testing the thread signal, load its exit code.
    pub const EXIT_STATUS: u32 = 0x140;
    /// NFS 8262EC64 `lwz r3,0x14C(r11)` (GetCurrentThreadId)
    pub const THREAD_ID: u32 = 0x14C;
    pub const START_ADDRESS: u32 = 0x150;
    pub const LAST_ERROR: u32 = 0x160;
    /// Kernel APC disable count (KeEnterCriticalRegion decrements it)
    pub const KERNEL_APC_DISABLE: u32 = 0xB0;
    /// The thread's process (KPROCESS*): Forza Horizon 2 reads and sets its thread quantum
    /// through it (82BF2190 `lwz r11,0x84(r11)`)
    pub const PROCESS: u32 = 0x84;
}

/// Kernel process object (KPROCESS); one for the title, every thread points at it
pub mod process {
    pub const SIZE: u32 = 0x60;
    /// Thread quantum: Forza Horizon 2 keeps 3 per unit there (82BF2178 stores value * 3,
    /// 82BF2190 reads it / 3)
    pub const THREAD_QUANTUM: u32 = 0x0C;
    /// The quantum a process starts with: 20 units (an assumption; titles that ask read it back)
    pub const DEFAULT_THREAD_QUANTUM: u32 = 60;
}

/// KPROC_TYPE values
pub mod process_type {
    pub const USER: u8 = 1;
    pub const SYSTEM: u8 = 2;
}
