//! Console settings (XConfig) the system reports. Categories, keys and value sizes from xkelib
//! `kernel/keXConfig.h`; values are this emulator's console profile. A setting not listed here
//! stops the run with its category and key, so a title never silently reads a guess.

/// Categories
pub const SECURED: u16 = 0x2;
pub const USER: u16 = 0x3;

/// USER keys
pub const USER_TIME_ZONE_BIAS: u16 = 0x1;
pub const USER_LANGUAGE: u16 = 0x9;
pub const USER_VIDEO_FLAGS: u16 = 0xA;
pub const USER_AUDIO_FLAGS: u16 = 0xB;
pub const USER_RETAIL_FLAGS: u16 = 0xC;
pub const USER_COUNTRY: u16 = 0xE;
/// SECURED keys
pub const SECURED_AV_REGION: u16 = 0x2;
pub const SECURED_GAME_REGION: u16 = 0x3;

/// Language: English (XC_LANGUAGE numbering assumed: 1 English ... 12 Russian; to be a user
/// setting)
const LANGUAGE_ENGLISH: u32 = 1;
/// Video flags: widescreen | 720p, assuming the 360 kept the original Xbox AV flag layout
/// (OpenXDK: WIDESCREEN 0x00010000, HDTV_720p 0x00020000). Unverified: NFS stores the value
/// (825A86F8 → device +0x3D00) without a bit test we could find.
const VIDEO_FLAGS_WIDESCREEN: u32 = 0x0003_0000;
/// Retail flags: out-of-box experience has run (xkelib XC_MISC_FLAG_OOBE_HAS_RUN)
const RETAIL_FLAGS: u32 = 0x40;
/// Country: the United States (one byte; XONLINE country numbering assumed, 103 = US;
/// Beyond Good & Evil HD reads it at start)
const COUNTRY_UNITED_STATES: u8 = 103;
/// Game region: all regions
const GAME_REGION_ALL: u32 = 0x0000_00FF;

/// The value of a setting, big-endian bytes, if the system defines it.
pub fn setting(category: u16, key: u16) -> Option<Vec<u8>> {
    let word = |value: u32| Some(value.to_be_bytes().to_vec());
    match (category, key) {
        (USER, USER_TIME_ZONE_BIAS) => word(0),
        (USER, USER_LANGUAGE) => word(LANGUAGE_ENGLISH),
        (USER, USER_VIDEO_FLAGS) => word(VIDEO_FLAGS_WIDESCREEN),
        (USER, USER_AUDIO_FLAGS) => word(0),
        (USER, USER_RETAIL_FLAGS) => word(RETAIL_FLAGS),
        (USER, USER_COUNTRY) => Some(vec![COUNTRY_UNITED_STATES]),
        (SECURED, SECURED_GAME_REGION) => word(GAME_REGION_ALL),
        _ => None,
    }
}
