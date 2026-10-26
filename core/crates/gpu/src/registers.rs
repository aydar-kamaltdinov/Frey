//! The Xenos register file: 0x8000 dword registers, byte offset = number × 4 in the MMIO window.
//! Numbers from freedreno rnndb (`adreno-common.xml`, `adreno-a2xx.xml`).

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

pub struct Registers {
    values: Vec<u32>,
    /// Writes to the display controller block (bytes 0x6000-0x67FF: scanout, gamma LUT), in
    /// order, the first `DISPLAY_LOG_LIMIT` — what the display hardware is told
    pub display_writes: Vec<(u32, u32)>,
}

/// Display controller registers (dword index): bytes 0x6000-0x67FF
const DISPLAY_FIRST: u32 = 0x6000 / 4;
const DISPLAY_END: u32 = 0x6800 / 4;
const DISPLAY_LOG_LIMIT: usize = 4096;

impl Default for Registers {
    fn default() -> Self {
        Self {
            values: vec![0; REGISTER_COUNT],
            display_writes: Vec::new(),
        }
    }
}

impl Registers {
    pub fn get(&self, register: u32) -> u32 {
        self.values.get(register as usize).copied().unwrap_or(0)
    }

    /// `count` registers from `first` (for copying constant blocks at once)
    pub fn range(&self, first: u32, count: u32) -> &[u32] {
        let start = (first as usize).min(self.values.len());
        let end = (start + count as usize).min(self.values.len());
        &self.values[start..end]
    }

    pub fn set(&mut self, register: u32, value: u32) {
        if (DISPLAY_FIRST..DISPLAY_END).contains(&register)
            && self.display_writes.len() < DISPLAY_LOG_LIMIT
        {
            self.display_writes.push((register, value));
        }
        if let Some(slot) = self.values.get_mut(register as usize) {
            *slot = value;
        }
    }
}
