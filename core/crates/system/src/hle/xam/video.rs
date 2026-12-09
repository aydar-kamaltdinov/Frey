// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Video queries of xam.xex.
//!
//! XVIDEO_MODE as NFS reads it (8244032C: width at +0x0 compared with 1280, widescreen flag at
//! +0xC): width, height, interlaced, widescreen, high definition, refresh rate (float),
//! video standard, then the pixel clock and reserved words (`kernel::video::video_mode_words`).

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use crate::kernel::video;

pub fn x_get_video_mode(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(0);
    let fields = video::video_mode_words();
    for (index, value) in fields.iter().enumerate() {
        call.memory.write_u32(out + 4 * index as u32, *value)?;
    }
    Ok(Outcome::Return(0))
}

/// XGetAVPack() -> the video cable kind (`kernel::video::AV_PACK`, an approximation)
pub fn x_get_av_pack(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XGetAVPack: reported pack 6 (assumed HDMI-like; values undocumented here)");
    Ok(Outcome::Return(video::AV_PACK as u64))
}

/// XGetVideoCapabilities() -> output ability flags (`kernel::video::VIDEO_CAPABILITIES`: none)
pub fn x_get_video_capabilities(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XGetVideoCapabilities: reported 0 (no stereoscopic 3D display)");
    Ok(Outcome::Return(video::VIDEO_CAPABILITIES as u64))
}

/// XGetDisplaySize() -> the screen size (`kernel::video::DISPLAY_SIZE`: 0 = not known)
pub fn x_get_display_size(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XGetDisplaySize: reported 0 (screen size not known)");
    Ok(Outcome::Return(video::DISPLAY_SIZE as u64))
}

/// The console's game region XGetGameRegion reports: North America (the low byte for its
/// countries, as region masks have them; an approximation, any region-free title accepts it)
const GAME_REGION: u32 = 0x00FF;

/// XGetLanguage() -> the console's XConfig language (the one chosen for the game)
pub fn x_get_language(call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(call.kernel.language.0 as u64))
}

/// XamGetLocale() / XamGetLocaleEx() -> the console's locale (agrees with its XConfig country)
pub fn xam_get_locale(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(
        crate::kernel::xconfig::LOCALE_UNITED_STATES as u64,
    ))
}

/// XGetGameRegion() -> the console's game region
pub fn x_get_game_region(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XGetGameRegion: reported 0x00FF (North America, assumed)");
    Ok(Outcome::Return(GAME_REGION as u64))
}

/// Bytes of the dashboard app info written (Forza Horizon 2 zeroes and reads 16, 82C5F5D8)
const DASH_APP_INFO_BYTES: u32 = 16;

/// XamGetActiveDashAppInfo(info*): no dashboard app runs beside the title (zeroed info)
pub fn xam_get_active_dash_app_info(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(0);
    if out != 0 {
        call.memory
            .write_bytes(out, &[0; DASH_APP_INFO_BYTES as usize])?;
    }
    Ok(Outcome::Return(0))
}

/// XamGetLanguage() -> the console's language, as XGetLanguage
pub fn xam_get_language(call: &mut Call) -> Result<Outcome, Failure> {
    x_get_language(call)
}
