//! The Xenos register file: 0x8000 dword registers, byte offset = number × 4 in the MMIO window.
//! Numbers from freedreno rnndb (`adreno-common.xml`, `adreno-a2xx.xml`).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// Registers in the file (the MMIO window is 0x20000 bytes)
pub const REGISTER_COUNT: usize = 0x8000;

// Command processor: ring buffer
pub const CP_RB_BASE: u32 = 0x01C0;
pub const CP_RB_CNTL: u32 = 0x01C1;
pub const CP_RB_RPTR_ADDR: u32 = 0x01C3;
pub const CP_RB_RPTR: u32 = 0x01C4;
pub const CP_RB_WPTR: u32 = 0x01C5;
// Scratch registers mirrored to memory (fences of the D3D runtime)
pub const SCRATCH_UMSK: u32 = 0x01DC;
pub const SCRATCH_ADDR: u32 = 0x01DD;
pub const SCRATCH_REG0: u32 = 0x0578;
pub const SCRATCH_REGISTER_COUNT: u32 = 8;
// Interrupts and status
pub const CP_INT_CNTL: u32 = 0x01F2;
pub const CP_INT_STATUS: u32 = 0x01F3;
pub const CP_INT_ACK: u32 = 0x01F4;
pub const RBBM_STATUS: u32 = 0x05D0;
pub const RBBM_INT_STATUS: u32 = 0x03B5;
// Indirect buffers
pub const CP_IB1_BASE: u32 = 0x0458;
pub const CP_IB1_BUFSZ: u32 = 0x0459;
pub const CP_IB2_BASE: u32 = 0x045A;
pub const CP_IB2_BUFSZ: u32 = 0x045B;
// Drawing state (context registers)
/// Display controller (AVIVO-like, Linux radeon `r500_reg.h`; byte offset = register × 4)
/// D1MODE_VIEWPORT_SIZE (0x6584): width << 16 | height
pub const D1MODE_VIEWPORT_SIZE: u32 = 0x1961;
/// 0x6530, not in the R500 headers: titles read it as the current scanline (low 14 bits;
/// NFS MW 82598848 divides it by the viewport height). Assumption from the title's code.
pub const DISPLAY_SCANLINE: u32 = 0x194C;
/// 0x6544, not in the R500 headers: NFS MW's interrupt handler (82597A44) treats an interrupt
/// as vblank only when bit 0 is set. Assumption from the title's code.
pub const DISPLAY_INTERRUPT_STATUS: u32 = 0x1951;
pub const DISPLAY_VBLANK_PENDING: u32 = 1 << 0;

pub const RB_SURFACE_INFO: u32 = 0x2000;
pub const RB_COLOR_INFO: u32 = 0x2001;
pub const RB_DEPTH_INFO: u32 = 0x2002;
pub const SQ_PROGRAM_CNTL: u32 = 0x2180;
pub const VGT_DRAW_INITIATOR: u32 = 0x21FC;
pub const RB_MODECONTROL: u32 = 0x2208;
pub const RB_COPY_CONTROL: u32 = 0x2318;
pub const RB_COPY_DEST_BASE: u32 = 0x2319;
pub const RB_COPY_DEST_PITCH: u32 = 0x231A;
pub const RB_COPY_DEST_INFO: u32 = 0x231B;
pub const RB_COPY_DEST_OFFSET: u32 = 0x231C;
pub const PA_CL_VPORT_XSCALE: u32 = 0x210F;
/// Fetch constants: 6 words per texture, 2 per vertex buffer (SET_CONSTANT type 1)
pub const VERTEX_FETCH_CONSTANTS: u32 = 0x4800;

/// RBBM_STATUS: GUI_ACTIVE (bit 31) clear means idle
pub const RBBM_STATUS_IDLE: u32 = 0;

/// The register file. Clones share it: the CPU's MMIO window and a command processor on its
/// own thread see one set of values. Values are relaxed atomics (plain loads and stores on the
/// host); whoever hands work across threads orders it with fences (`frey_system::gpu_thread`).
#[derive(Clone)]
pub struct Registers {
    values: Arc<[AtomicU32]>,
    /// The display controller block (bytes 0x6000-0x67FF: scanout, gamma LUT): what the display
    /// hardware is told
    display: Arc<Mutex<Display>>,
}

/// Writes to the display controller block
#[derive(Clone, Default)]
pub struct Display {
    /// Per register (dword index): writes and the last value
    pub counts: std::collections::BTreeMap<u32, (u64, u32)>,
    pub gamma: crate::display::GammaLut,
}

/// Display controller registers (dword index): bytes 0x6000-0x67FF
const DISPLAY_FIRST: u32 = 0x6000 / 4;
const DISPLAY_END: u32 = 0x6800 / 4;

impl Default for Registers {
    fn default() -> Self {
        Self {
            values: (0..REGISTER_COUNT).map(|_| AtomicU32::new(0)).collect(),
            display: Arc::default(),
        }
    }
}

impl Registers {
    /// Where a write of `register` is mirrored in memory: the scratch registers enabled in
    /// SCRATCH_UMSK go to SCRATCH_ADDR + 4 x index, whoever writes them (the command stream or
    /// the CPU: Beyond Good & Evil HD's interrupt handler clears scratch 0 by MMIO and the
    /// stream waits on its memory copy). The physical address, or None.
    pub fn scratch_mirror(&self, register: u32) -> Option<u32> {
        let index = register.wrapping_sub(SCRATCH_REG0);
        if index >= SCRATCH_REGISTER_COUNT || self.get(SCRATCH_UMSK) & (1 << index) == 0 {
            return None;
        }
        Some((self.get(SCRATCH_ADDR) & crate::bus::PHYSICAL_MASK & !3) + 4 * index)
    }

    pub fn get(&self, register: u32) -> u32 {
        self.values
            .get(register as usize)
            .map_or(0, |value| value.load(Ordering::Relaxed))
    }

    /// `count` registers from `first` (for copying constant blocks at once)
    pub fn range(&self, first: u32, count: u32) -> &[u32] {
        let start = (first as usize).min(self.values.len());
        let end = (start + count as usize).min(self.values.len());
        let values = &self.values[start..end];
        // SAFETY: AtomicU32 has the layout of u32. The CPU writes only MMIO registers, never
        // the constant blocks this reads, so nothing changes them meanwhile
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u32>(), values.len()) }
    }

    pub fn set(&mut self, register: u32, value: u32) {
        if (DISPLAY_FIRST..DISPLAY_END).contains(&register) {
            let mut display = self.display.lock().unwrap_or_else(|e| e.into_inner());
            let count = display.counts.entry(register).or_default();
            // Debugging (env FREY_LOG_DISPLAY): display register values as they change (not
            // the LUT data, see FREY_LOG_GAMMA)
            static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let changed = count.0 == 0 || count.1 != value;
            if changed
                && *LOG.get_or_init(|| std::env::var("FREY_LOG_DISPLAY").is_ok())
                && !matches!(register * 4, crate::display::DC_LUT_PWL_DATA | crate::display::DC_LUT_30_COLOR)
            {
                eprintln!("display {:04X} = {value:08X} (write {})", register * 4, count.0 + 1);
            }
            *count = (count.0 + 1, value);
            display.gamma.write(register * 4, value);
        }
        if let Some(slot) = self.values.get(register as usize) {
            slot.store(value, Ordering::Relaxed);
        }
    }

    /// Writes `values` to the registers from `first` on (`one_register`: all to `first`) in
    /// one go: for runs without registers that need more than the store (`set` logs display
    /// controller writes; the command processor handles scratch and interrupt registers).
    pub fn set_run(&mut self, first: u32, values: &[u32], one_register: bool) {
        if one_register {
            if let (Some(slot), Some(&last)) = (self.values.get(first as usize), values.last()) {
                slot.store(last, Ordering::Relaxed);
            }
            return;
        }
        let start = first as usize;
        let end = (start + values.len()).min(self.values.len());
        if start < end {
            for (slot, &value) in self.values[start..end].iter().zip(values) {
                slot.store(value, Ordering::Relaxed);
            }
        }
    }

    /// Whether `set_run` may write `first..first + count` (no display controller register)
    pub fn plain_run(first: u32, count: u32) -> bool {
        let end = first.saturating_add(count);
        end <= DISPLAY_FIRST || first >= DISPLAY_END
    }

    /// The display controller state so far
    pub fn display(&self) -> Display {
        self.display.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The gamma ramp
    pub fn gamma(&self) -> crate::display::GammaLut {
        self.display.lock().unwrap_or_else(|e| e.into_inner()).gamma.clone()
    }

    /// The gamma ramp's change count (`GammaLut::generation`)
    pub fn gamma_generation(&self) -> u64 {
        self.display.lock().unwrap_or_else(|e| e.into_inner()).gamma.generation
    }

    /// Every gamma-port write, including cursor changes that do not change the ramp.
    pub(crate) fn gamma_revision(&self) -> u64 {
        self.display.lock().unwrap_or_else(|e| e.into_inner()).gamma.revision()
    }

    /// Restores the full indexed LUT state after a replay's ordinary register delta.
    pub(crate) fn restore_gamma(&mut self, gamma: crate::display::GammaLut) {
        self.display.lock().unwrap_or_else(|e| e.into_inner()).gamma = gamma;
    }
}
