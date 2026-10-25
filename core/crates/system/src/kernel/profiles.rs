//! Player profiles and who is signed in.
//!
//! For now one local profile, "Frey", signed in at user index 0 (decision of 2026-10-25). Later
//! the user creates and picks profiles in the app (Obsidian "Frey/03 План этапов"); this module
//! is the only place that knows them, so the XAM functions do not change then.

/// Controller slots / user indices
pub const MAX_USERS: usize = 4;
/// XUSER_SIGNIN_STATE (XDK): not signed in, signed in locally, signed in to Live
pub const NOT_SIGNED_IN: u32 = 0;
pub const SIGNED_IN_LOCALLY: u32 = 1;
/// Offline XUIDs carry 0xE in the top nibble
const OFFLINE_XUID_BASE: u64 = 0xE000_0000_0000_0000;
/// Gamertags are at most 15 characters (XUSER_NAME_SIZE 16 with the terminator)
pub const GAMERTAG_CAPACITY: usize = 16;

#[derive(Clone, Debug)]
pub struct Profile {
    pub xuid: u64,
    pub gamertag: String,
}

pub struct Profiles {
    /// Signed-in profile per user index
    pub signed_in: [Option<Profile>; MAX_USERS],
}

impl Default for Profiles {
    fn default() -> Self {
        let frey = Profile {
            xuid: OFFLINE_XUID_BASE | u32::from_be_bytes(*b"Frey") as u64,
            gamertag: "Frey".into(),
        };
        Self {
            signed_in: [Some(frey), None, None, None],
        }
    }
}

impl Profiles {
    pub fn user(&self, index: u32) -> Option<&Profile> {
        self.signed_in.get(index as usize)?.as_ref()
    }

    pub fn signin_state(&self, index: u32) -> u32 {
        if self.user(index).is_some() {
            SIGNED_IN_LOCALLY
        } else {
            NOT_SIGNED_IN
        }
    }
}
