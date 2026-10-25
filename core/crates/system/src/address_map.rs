//! Hash maps keyed by guest addresses, with a multiplicative hash instead of SipHash: keys come
//! from the title, not from an attacker, and these maps are looked up on every system call.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Fibonacci hashing constant (2^64 / golden ratio)
const MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Default)]
pub struct AddressHasher(u64);

impl Hasher for AddressHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ byte as u64).wrapping_mul(MULTIPLIER);
        }
    }

    fn write_u32(&mut self, value: u32) {
        self.0 = (self.0 ^ value as u64).wrapping_mul(MULTIPLIER);
    }
}

pub type AddressMap<V> = HashMap<u32, V, BuildHasherDefault<AddressHasher>>;
