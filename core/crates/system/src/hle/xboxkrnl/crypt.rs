// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XeCrypt hashes (SHA-1, SHA-256). The state lives in the title's XECRYPT_SHA_STATE /
//! XECRYPT_SHA256_STATE (xkelib: byte count, the state words, 64-byte block buffer; big-endian
//! words), so it survives between calls; the compression functions are the `sha1` and `sha2`
//! crates'.

use frey_cpu::memory::Memory;
use sha2::digest::generic_array::GenericArray;

use super::super::{Call, Failure, Outcome};
use crate::memory::GuestMemory;

const STATE_COUNT: u32 = 0;
const STATE_WORDS: u32 = 4;
const BLOCK: usize = 64;

/// One hash: its state words from the start (FIPS 180-4) and its compression function
struct Hash {
    initial: &'static [u32],
    compress: fn(&mut [u32], &[u8; BLOCK]),
}

impl Hash {
    fn buffer(&self) -> u32 {
        STATE_WORDS + 4 * self.initial.len() as u32
    }

    fn digest_bytes(&self) -> u32 {
        4 * self.initial.len() as u32
    }
}

const SHA1: Hash = Hash {
    initial: &[
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ],
    compress: |words, block| {
        let mut state: [u32; 5] = words.try_into().expect("five words");
        sha1::compress(&mut state, &[GenericArray::clone_from_slice(block)]);
        words.copy_from_slice(&state);
    },
};

const SHA256: Hash = Hash {
    initial: &[
        0x6A09_E667,
        0xBB67_AE85,
        0x3C6E_F372,
        0xA54F_F53A,
        0x510E_527F,
        0x9B05_688C,
        0x1F83_D9AB,
        0x5BE0_CD19,
    ],
    compress: |words, block| {
        let mut state: [u32; 8] = words.try_into().expect("eight words");
        sha2::compress256(&mut state, &[GenericArray::clone_from_slice(block)]);
        words.copy_from_slice(&state);
    },
};

/// XeCryptShaInit(state)
/// SHA-1 of up to three byte runs one after another (empty or null ones skipped)
fn sha1_of(parts: &[&[u8]]) -> [u8; 20] {
    use sha1::Digest;
    let mut hasher = sha1::Sha1::new();
    for part in parts {
        hasher.update(part);
    }
    hasher.finalize().into()
}

/// XeCryptSha(input 1, length 1, input 2, length 2, input 3, length 3, out, out length): the
/// SHA-1 of the three inputs together, its first `out length` bytes (at most 20) written
pub fn xe_crypt_sha(call: &mut Call) -> Result<Outcome, Failure> {
    let mut parts = Vec::new();
    for index in 0..3 {
        let (address, length) = (
            call.argument_u32(2 * index),
            call.argument_u32(2 * index + 1),
        );
        let mut bytes = vec![0u8; if address == 0 { 0 } else { length as usize }];
        for (offset, byte) in bytes.iter_mut().enumerate() {
            *byte = call.memory.read_u8(address + offset as u32)?;
        }
        parts.push(bytes);
    }
    let digest = sha1_of(&parts.iter().map(Vec::as_slice).collect::<Vec<_>>());
    let (out, out_length) = (call.argument_u32(6), call.argument_u32(7));
    let written = (out_length as usize).min(digest.len());
    call.memory.write_bytes(out, &digest[..written])?;
    Ok(Outcome::Return(0))
}

pub fn xe_crypt_sha_init(call: &mut Call) -> Result<Outcome, Failure> {
    init(call, &SHA1)
}

/// XeCryptShaUpdate(state, data, size)
pub fn xe_crypt_sha_update(call: &mut Call) -> Result<Outcome, Failure> {
    update_call(call, &SHA1)
}

/// XeCryptShaFinal(state, out, out size): the digest, cut to `out size` bytes
pub fn xe_crypt_sha_final(call: &mut Call) -> Result<Outcome, Failure> {
    final_call(call, &SHA1)
}

/// XeCryptSha256Init(state)
pub fn xe_crypt_sha256_init(call: &mut Call) -> Result<Outcome, Failure> {
    init(call, &SHA256)
}

/// XeCryptSha256Update(state, data, size)
pub fn xe_crypt_sha256_update(call: &mut Call) -> Result<Outcome, Failure> {
    update_call(call, &SHA256)
}

/// XeCryptSha256Final(state, out, out size): the digest, cut to `out size` bytes
pub fn xe_crypt_sha256_final(call: &mut Call) -> Result<Outcome, Failure> {
    final_call(call, &SHA256)
}

/// The console's own key behind XeKeysObscureKey: ours is fixed (a real console's is secret
/// and differs per console; titles only need the same key back each time)
const CONSOLE_KEY: [u8; 16] = *b"Frey console key";
const KEY_BYTES: u32 = 16;

/// XeKeysObscureKey(key in, key out): the 16-byte key hidden under the console's key (XOR
/// with CONSOLE_KEY here); Forza Horizon 2 tests the status for >= 0 (82DEC570)
pub fn xe_keys_obscure_key(call: &mut Call) -> Result<Outcome, Failure> {
    let (input, output) = (call.argument_u32(0), call.argument_u32(1));
    let mut key = [0u8; KEY_BYTES as usize];
    call.memory.read(input, &mut key)?;
    for (byte, mask) in key.iter_mut().zip(CONSOLE_KEY) {
        *byte ^= mask;
    }
    call.memory.write_bytes(output, &key)?;
    call.kernel
        .note_once("XeKeysObscureKey: hidden under a fixed console key");
    Ok(Outcome::Return(0))
}

/// XeKeysAesCbcUsingKey(obscured key, input, length, output, feed, encrypt): AES-128-CBC with
/// the key XeKeysObscureKey hid; `feed` holds the IV and gets the last ciphertext block
/// (argument order from Forza Horizon 2's save code, 82DED9CC: in place, length a multiple
/// of 16)
pub fn xe_keys_aes_cbc_using_key(call: &mut Call) -> Result<Outcome, Failure> {
    use aes::cipher::{BlockDecrypt, BlockEncrypt, KeyInit};
    let (key_at, input, length) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    let (output, feed, encrypt) = (
        call.argument_u32(3),
        call.argument_u32(4),
        call.argument_u32(5) != 0,
    );
    if length % KEY_BYTES != 0 {
        return Err(Failure::Unsupported(format!("AES-CBC of {length} bytes")));
    }
    let mut key = [0u8; KEY_BYTES as usize];
    call.memory.read(key_at, &mut key)?;
    for (byte, mask) in key.iter_mut().zip(CONSOLE_KEY) {
        *byte ^= mask;
    }
    let cipher = aes::Aes128::new(&key.into());
    let mut chain = [0u8; KEY_BYTES as usize];
    call.memory.read(feed, &mut chain)?;
    let mut data = vec![0u8; length as usize];
    call.memory.read(input, &mut data)?;
    for block in data.chunks_exact_mut(KEY_BYTES as usize) {
        let mut array = GenericArray::clone_from_slice(block);
        if encrypt {
            array
                .iter_mut()
                .zip(chain)
                .for_each(|(byte, previous)| *byte ^= previous);
            cipher.encrypt_block(&mut array);
            chain.copy_from_slice(&array);
        } else {
            let ciphertext: [u8; KEY_BYTES as usize] = array.into();
            cipher.decrypt_block(&mut array);
            array
                .iter_mut()
                .zip(chain)
                .for_each(|(byte, previous)| *byte ^= previous);
            chain = ciphertext;
        }
        block.copy_from_slice(&array);
    }
    call.memory.write_bytes(output, &data)?;
    call.memory.write_bytes(feed, &chain)?;
    Ok(Outcome::Return(0))
}

fn init(call: &mut Call, hash: &Hash) -> Result<Outcome, Failure> {
    let state = call.argument_u32(0);
    call.memory.write_u32(state + STATE_COUNT, 0)?;
    write_words(call.memory, state, hash.initial)?;
    Ok(Outcome::Return(0))
}

fn update_call(call: &mut Call, hash: &Hash) -> Result<Outcome, Failure> {
    let (state, data, size) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    let mut input = vec![0u8; size as usize];
    call.memory.read(data, &mut input)?;
    update(call.memory, hash, state, &input)?;
    Ok(Outcome::Return(0))
}

fn final_call(call: &mut Call, hash: &Hash) -> Result<Outcome, Failure> {
    let (state, out, out_size) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    let digest = finish(call.memory, hash, state)?;
    call.memory
        .write_bytes(out, &digest[..out_size.min(hash.digest_bytes()) as usize])?;
    Ok(Outcome::Return(0))
}

/// Pads the message at `state` and returns its digest
fn finish(memory: &mut GuestMemory, hash: &Hash, state: u32) -> Result<Vec<u8>, Failure> {
    let count = memory.read_u32(state + STATE_COUNT)?;
    let used = count as usize % BLOCK;
    let padding = if used < BLOCK - 8 {
        BLOCK - 8 - used
    } else {
        2 * BLOCK - 8 - used
    };
    let mut tail = vec![0u8; padding];
    tail[0] = 0x80;
    tail.extend_from_slice(&(u64::from(count) * 8).to_be_bytes());
    update(memory, hash, state, &tail)?;
    Ok(read_words(memory, hash, state)?
        .iter()
        .flat_map(|word| word.to_be_bytes())
        .collect())
}

/// Adds `input` to the hash at `state`: fills the block buffer, compresses whole blocks
fn update(memory: &mut GuestMemory, hash: &Hash, state: u32, input: &[u8]) -> Result<(), Failure> {
    let count = memory.read_u32(state + STATE_COUNT)?;
    let mut buffer = [0u8; BLOCK];
    memory.read(state + hash.buffer(), &mut buffer)?;
    let mut words = read_words(memory, hash, state)?;
    let mut filled = count as usize % BLOCK;
    for &byte in input {
        buffer[filled] = byte;
        filled += 1;
        if filled == BLOCK {
            (hash.compress)(&mut words, &buffer);
            filled = 0;
        }
    }
    memory.write_bytes(state + hash.buffer(), &buffer)?;
    write_words(memory, state, &words)?;
    memory.write_u32(state + STATE_COUNT, count.wrapping_add(input.len() as u32))?;
    Ok(())
}

fn read_words(memory: &mut GuestMemory, hash: &Hash, state: u32) -> Result<Vec<u32>, Failure> {
    (0..hash.initial.len() as u32)
        .map(|index| Ok(memory.read_u32(state + STATE_WORDS + 4 * index)?))
        .collect()
}

fn write_words(memory: &mut GuestMemory, state: u32, words: &[u32]) -> Result<(), Failure> {
    for (index, &word) in words.iter().enumerate() {
        memory.write_u32(state + STATE_WORDS + 4 * index as u32, word)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(hash: &Hash, parts: &[&[u8]]) -> String {
        const STATE: u32 = 0x4000_0000;
        let mut memory = GuestMemory::new();
        memory.map(STATE, 0x1000).unwrap();
        memory.write_u32(STATE + STATE_COUNT, 0).unwrap();
        write_words(&mut memory, STATE, hash.initial).unwrap();
        for part in parts {
            update(&mut memory, hash, STATE, part).unwrap();
        }
        finish(&mut memory, hash, STATE)
            .unwrap()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    #[test]
    fn digests_match_fips_vectors() {
        let message = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        let (head, tail) = message.split_at(10);
        assert_eq!(
            digest(&SHA256, &[b"abc"]),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            digest(&SHA256, &[head, tail]),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            digest(&SHA1, &[b"abc"]),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            digest(&SHA1, &[head, tail]),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
    }

    #[test]
    fn one_shot_sha_joins_its_inputs() {
        let hex = |bytes: [u8; 20]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let message = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        let (head, rest) = message.split_at(10);
        let (middle, tail) = rest.split_at(20);
        assert_eq!(
            hex(sha1_of(&[head, middle, tail])),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
        assert_eq!(
            hex(sha1_of(&[b"abc", b"", b""])),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
    }
}
