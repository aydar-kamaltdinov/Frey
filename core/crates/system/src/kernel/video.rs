// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The display configuration the system reports: a 720p HDMI output.
//! One place, so every query (XGetVideoMode, the Vd* functions later) agrees.

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;
pub const INTERLACED: bool = false;
pub const WIDESCREEN: bool = true;
pub const HIGH_DEFINITION: bool = true;
pub const REFRESH_RATE: f32 = 60.0;
/// Video standard: NTSC-M (assumption: 1 = NTSC-M, 2 = NTSC-J, 3 = PAL-I)
pub const STANDARD: u32 = 1;

/// XVIDEO_MODE +0x1C: the pixel clock in MHz. Derived from NFS MW (825A76AC): it divides
/// VdGpuClockInMHz by this word (GPU clocks per pixel; a 0 there trapped as a division by
/// zero, twi at 825A76A0, entering a quick race). 1280x720 at 60 Hz has a 74.25 MHz pixel
/// clock (CEA-861). Approximation: the field's meaning is not documented in a source we hold.
pub const PIXEL_CLOCK_MHZ: u32 = 74;

/// XVIDEO_MODE fields as written by XGetVideoMode and VdQueryVideoMode (see `hle::xam::video`):
/// width, height, interlaced, widescreen, high definition, refresh rate (float), standard,
/// pixel clock, then reserved words written as 0 (the structure is 0x30 bytes with
/// Reserved[5] after the standard; callers keep it on the stack, so nothing is left unset).
pub fn video_mode_words() -> [u32; 12] {
    [
        WIDTH,
        HEIGHT,
        INTERLACED as u32,
        WIDESCREEN as u32,
        HIGH_DEFINITION as u32,
        REFRESH_RATE.to_bits(),
        STANDARD,
        PIXEL_CLOCK_MHZ,
        0,
        0,
        0,
        0,
    ]
}

/// VdQueryVideoFlags: bit 0 = widescreen (assumption: the only bit NFS tests, 825A7B00, in a
/// branch that adjusts the width to the aspect)
pub const VIDEO_FLAG_WIDESCREEN: u32 = 0x1;

pub fn video_flags() -> u32 {
    if WIDESCREEN {
        VIDEO_FLAG_WIDESCREEN
    } else {
        0
    }
}

/// The display controller state the kernel programs before a title starts: the viewport of the
/// video mode. CPU MMIO reads use Scanout for the current beam position.
pub fn initialize_display_registers(registers: &mut frey_gpu::registers::Registers) {
    use frey_gpu::registers::{D1MODE_VIEWPORT_SIZE, DISPLAY_SCANLINE};
    registers.set(D1MODE_VIEWPORT_SIZE, WIDTH << 16 | HEIGHT);
    registers.set(DISPLAY_SCANLINE, 0);
    registers.set(CRTC_V_TOTAL, TOTAL_LINES as u32 - 1);
    // In our scanline coordinates active video starts at line zero.
    registers.set(CRTC_V_BLANK_START_END, HEIGHT);
}

/// XGetAVPack: the kind of video cable. Beyond Good & Evil HD (820B07E8) skips its own output
/// setup for 3, 4, 6 and 8, so those are the digital/HD packs; 6 is taken for our HDMI-like
/// output. Approximation: no source we hold names the values.
pub const AV_PACK: u32 = 6;

/// XGetVideoCapabilities: extra output abilities as flags. DOOM 3 BFG (821EAB00) prints
/// "XC_VIDEO_STEREOSCOPIC_3D_ENABLED" for bit 0 and "XC_VIDEO_STEREOSCOPIC_3D_720P_60HZ" for
/// bit 4, then turns stereo rendering on when both are set. No stereo 3D display is modelled,
/// so no bit is set (other bits are not named by a source we hold).
pub const VIDEO_CAPABILITIES: u32 = 0;

/// XGetDisplaySize: the low 16 bits are the screen size; 0 = not known. DOOM 3 BFG (821EABBC)
/// takes 0 as "use 100 cm screen width", otherwise derives the width from the value as a
/// 16:9 diagonal. The display has no physical size here, so 0 is reported.
pub const DISPLAY_SIZE: u32 = 0;

// AVIVO register layout (Linux r500_reg.h), applied to Frey's 720p model.
// The status flag describes the beam, independent of interrupt acknowledgement.
const CRTC_V_TOTAL: u32 = 0x6020 / 4;
const CRTC_V_BLANK_START_END: u32 = 0x6024 / 4;
pub(crate) const CRTC_STATUS: u32 = 0x609c / 4;
pub(crate) const CRTC_POSITION: u32 = 0x60a0 / 4;
const TOTAL_LINES: u64 = 750; // CTA-861 VIC 4, including 30 lines of blanking

#[derive(Default, Clone, Copy)]
pub(crate) struct Scanout {
    started: Option<std::time::Instant>,
    base: u64,
    blank: u64,
    period: u64,
}
impl Scanout {
    pub(crate) fn period(&self) -> u64 {
        if self.period == 0 {
            super::graphics::VBLANK_TICKS
        } else {
            self.period
        }
    }
    pub(crate) fn sync(&mut self, clock: &super::time::Clock, next: Option<u64>, period: u64) {
        (self.started, self.base) = clock.display_anchor();
        self.period = period;
        self.blank = next.unwrap_or(0);
    }
    fn line_at(&self, now: u64, total: u64, start: u64) -> u32 {
        if self.period == 0 {
            return 0;
        }
        let phase = (now % self.period + self.period - self.blank % self.period) % self.period;
        ((start + phase * total / self.period) % total) as u32
    }
    // Blank begins at phase zero. The first active line starts at the
    // ceiling of the number of blank lines scaled to the frame period.
    fn blank_window(&self, now: u64, total: u64, start: u64, end: u64) -> Option<(bool, u64)> {
        if self.period == 0 || start >= total || end >= total || start == end {
            return None;
        }
        let phase = (now % self.period + self.period - self.blank % self.period) % self.period;
        let active = (((end + total - start) % total) * self.period).div_ceil(total);
        let blank = phase < active;
        Some((blank, (if blank { active } else { self.period }) - phase))
    }

    pub(crate) fn blank_transition(
        &self,
        registers: &frey_gpu::registers::Registers,
    ) -> Option<(bool, std::time::Instant)> {
        let started = self.started?;
        let total = (registers.get(CRTC_V_TOTAL) & 0x1fff) + 1;
        let bounds = registers.get(CRTC_V_BLANK_START_END);
        let elapsed = started.elapsed().as_nanos() as u64 / 100;
        let (blank, left) = self.blank_window(
            self.base + elapsed,
            total.into(),
            (bounds & 0x1fff).into(),
            ((bounds >> 16) & 0x1fff).into(),
        )?;
        Some((
            blank,
            started + std::time::Duration::from_nanos((elapsed + left) * 100),
        ))
    }

    pub(crate) fn beam(&self, registers: &frey_gpu::registers::Registers) -> (u32, bool) {
        let total = (registers.get(CRTC_V_TOTAL) & 0x1fff) + 1;
        let bounds = registers.get(CRTC_V_BLANK_START_END);
        let start = bounds & 0x1fff;
        let end = (bounds >> 16) & 0x1fff;
        let elapsed = self
            .started
            .map_or(0, |t| t.elapsed().as_nanos() as u64 / 100);
        let line = self.line_at(self.base + elapsed, total.into(), start.into());
        let blank = if start > end {
            line >= start || line < end
        } else {
            line >= start && line < end
        };
        (line, blank)
    }
}

#[test]
fn scanout_follows_vblank_even_when_the_callback_is_late() {
    for period in [166_667, 200_000] {
        let blank = period * 7;
        let display = Scanout {
            blank,
            period,
            ..Default::default()
        };
        let line = |now| display.line_at(now, TOTAL_LINES, HEIGHT.into());
        assert_eq!(line(blank - 1), 719);
        assert_eq!(line(blank), 720);
        assert_eq!(line(blank + (period * 30).div_ceil(750)), 0);
        assert_eq!(line(blank + period * 4), 720);
    }
}

#[test]
fn blank_deadline_is_the_first_tick_of_the_other_phase() {
    for period in [166_667, 200_000] {
        let beam = Scanout {
            period,
            blank: period * 7,
            ..Default::default()
        };
        for (start, end) in [(720, 0), (12, 42), (740, 20)] {
            let at = |now| {
                let line = u64::from(beam.line_at(now, TOTAL_LINES, start));
                if start > end {
                    line >= start || line < end
                } else {
                    line >= start && line < end
                }
            };
            for phase in [0, 1, period / 2, period - 1] {
                let (blank, left) = beam.blank_window(phase, TOTAL_LINES, start, end).unwrap();
                assert_eq!(at(phase), blank);
                assert_eq!(at(phase + left - 1), blank);
                assert_ne!(at(phase + left), blank);
            }
        }
        assert!(beam.blank_window(0, TOTAL_LINES, 0, 0).is_none());
    }
}
