// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Player profiles and who is signed in.
//!
//! One local profile, "Frey", signed in at user index 0 from the start (decision of
//! 2026-10-25). When a title opens the sign-in UI (XamShowSigninUI) the host asks the player
//! for a new profile's name ([`SigninExchange`]); the profile made from the answer replaces
//! user 0's. With host storage (`user_storage`) that profile is kept and signs in at the next
//! start in place of the default one; without it profiles live for the run only.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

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

impl Profile {
    /// A local profile named `gamertag` (cut to 15 characters); its offline XUID derives from
    /// the name (FNV-1a), so the same name keeps its XUID
    pub fn local(gamertag: &str) -> Self {
        const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
        const XUID_BITS: u64 = 0x0FFF_FFFF_FFFF_FFFF;
        let gamertag: String = gamertag.chars().take(GAMERTAG_CAPACITY - 1).collect();
        let hash = gamertag.bytes().fold(FNV_OFFSET, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
        });
        Self {
            xuid: OFFLINE_XUID_BASE | (hash & XUID_BITS),
            gamertag,
        }
    }
}

/// The player's answer to a sign-in prompt: a new profile's name, or None (cancelled)
pub type SigninAnswer = Option<String>;

/// The sign-in prompt between the kernel and the host (shared: the app answers from its own
/// thread): the pending request's id and the answer to it
#[derive(Default)]
pub struct SigninExchange {
    next_id: u64,
    request: Option<u64>,
    answer: Option<(u64, SigninAnswer)>,
    /// A host shows the prompt (the Android app); without one it is answered at once
    pub host: bool,
}

impl SigninExchange {
    /// Opens a prompt unless one is open; its id
    pub fn open(&mut self) -> u64 {
        if let Some(id) = self.request {
            return id;
        }
        self.next_id += 1;
        self.request = Some(self.next_id);
        self.next_id
    }

    /// The prompt waiting for the player (host side)
    pub fn pending(&self) -> Option<u64> {
        self.request
    }

    /// The player's answer to prompt `id` (host side)
    pub fn answer(&mut self, id: u64, answer: SigninAnswer) {
        if self.request == Some(id) {
            self.request = None;
            self.answer = Some((id, answer));
        }
    }

    /// The answer, once given (kernel side)
    pub fn take_answer(&mut self) -> Option<SigninAnswer> {
        self.answer.take().map(|(_, answer)| answer)
    }
}

/// Workers see only the sign-in bits. Profile data stays under the kernel lock.
/// The single writer publishes before posting XN_SYS_SIGNINCHANGED.
#[derive(Clone, Default)]
pub(crate) struct SigninMask(Arc<AtomicU32>);

impl SigninMask {
    #[inline]
    pub(crate) fn state(&self, index: u32) -> u32 {
        if index < MAX_USERS as u32 && self.0.load(Ordering::Acquire) & (1 << index) != 0 {
            SIGNED_IN_LOCALLY
        } else {
            NOT_SIGNED_IN
        }
    }
}

pub struct Profiles {
    /// Signed-in profile per user index
    signed_in: [Option<Profile>; MAX_USERS],
    mask: SigninMask,
    pub signin: Arc<Mutex<SigninExchange>>,
    /// A sign-in prompt is open (its answer is looked for: `Kernel::service_signin`)
    pub prompt_open: bool,
    /// Gamer picture awards in this session, by local XUID, title and XDBF image ID.
    pub(crate) awarded_tiles: std::collections::HashMap<(u64, u32, u32), Vec<u8>>,
}

/// The profile signed in from the start, and the name a prompt gets without a host (env
/// FREY_PROFILE_NAME sets that one)
pub const DEFAULT_GAMERTAG: &str = "Frey";

impl Default for Profiles {
    fn default() -> Self {
        // Debugging (env FREY_SIGNED_OUT): nobody signed in at start
        let first = std::env::var_os("FREY_SIGNED_OUT")
            .is_none()
            .then(|| Profile::local(DEFAULT_GAMERTAG));
        Self {
            mask: SigninMask(Arc::new(AtomicU32::new(u32::from(first.is_some())))),
            signed_in: [first, None, None, None],
            signin: Arc::default(),
            prompt_open: false,
            awarded_tiles: Default::default(),
        }
    }
}

impl Profiles {
    pub(crate) fn signin_view(&self) -> SigninMask {
        self.mask.clone()
    }

    pub fn set_user(&mut self, slot: usize, profile: Option<Profile>) {
        self.signed_in[slot] = profile;
        self.mask.0.store(self.signed_in_mask(), Ordering::Release);
    }

    pub fn user(&self, index: u32) -> Option<&Profile> {
        self.signed_in.get(index as usize)?.as_ref()
    }

    /// Bit n set for each user index n signed in (XN_SYS_SIGNINCHANGED's parameter)
    pub fn signed_in_mask(&self) -> u32 {
        (0..MAX_USERS)
            .filter(|&index| self.signed_in[index].is_some())
            .fold(0, |mask, index| mask | 1 << index)
    }

    pub fn signin_state(&self, index: u32) -> u32 {
        if self.user(index).is_some() {
            SIGNED_IN_LOCALLY
        } else {
            NOT_SIGNED_IN
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_profiles_keep_their_xuid_and_a_short_gamertag() {
        let profile = Profile::local("A very long gamertag");
        assert_eq!(profile.gamertag, "A very long gam");
        assert_eq!(profile.xuid >> 60, 0xE);
        assert_eq!(Profile::local("A very long gam").xuid, profile.xuid);
    }

    #[test]
    fn a_prompt_is_answered_once() {
        let mut exchange = SigninExchange::default();
        let id = exchange.open();
        assert_eq!(exchange.open(), id);
        exchange.answer(id + 1, None);
        assert_eq!(exchange.take_answer(), None);
        exchange.answer(id, Some("Aydar".into()));
        assert_eq!(exchange.pending(), None);
        assert_eq!(exchange.take_answer(), Some(Some("Aydar".into())));
    }
}
