// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XeCrypt hashes (SHA-1, SHA-256). The state lives in the title's XECRYPT_SHA_STATE /
//! XECRYPT_SHA256_STATE (xkelib: byte count, the state words, 64-byte block buffer; big-endian
//! words), so it survives between calls; the compression functions are the `sha1` and `sha2`
//! crates'.

use aes::cipher::generic_array::GenericArray;
use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use crate::memory::GuestMemory;

/// XeCryptRandom(out, byte_count), xkelib keXeCrypt.h, ordinal 394.
/// Use the host OS random source and bound scratch space independently of the request.
pub fn xe_crypt_random(call: &mut Call) -> Result<Outcome, Failure> {
    use std::io::Read;

    let out = call.argument_u32(0);
    let count = call.argument_u32(1);
    if count == 0 {
        return Ok(Outcome::Return(0));
    }
    if out.checked_add(count - 1).is_none() {
        return Err(Failure::Unsupported("XeCryptRandom output wraps".into()));
    }
    let unavailable = |e| Failure::Unsupported(format!("XeCryptRandom: {e}"));
    let mut source = std::fs::File::open("/dev/urandom").map_err(unavailable)?;
    let mut bytes = [0; 1024];
    for offset in (0..count).step_by(bytes.len()) {
        let size = bytes.len().min((count - offset) as usize);
        source.read_exact(&mut bytes[..size]).map_err(unavailable)?;
        call.memory.write_bytes(out + offset, &bytes[..size])?;
    }
    Ok(Outcome::Return(0))
}

const STATE_COUNT: u32 = 0;
const STATE_WORDS: u32 = 4;
const BLOCK: usize = 64;

/// One hash: its state words from the start (FIPS 180-4) and its compression function
struct Hash {
    initial: &'static [u32],
    compress: fn(&mut [u32], &[[u8; BLOCK]]),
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
    compress: |words, blocks| {
        sha1::block_api::compress(words.try_into().expect("five words"), blocks);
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
    compress: |words, blocks| {
        sha2::block_api::compress256(words.try_into().expect("eight words"), blocks);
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

/// XECRYPT_SHA512_STATE (0xC8 bytes, shared by SHA-384 and SHA-512; confirmed in NHL Legacy at
/// 83068874..830688B8): u64 byte count (+0), eight big-endian u64 state words (+8), 128-byte
/// block buffer (+72)
const STATE512_COUNT: u32 = 0;
const STATE512_WORDS: u32 = 8;
const STATE512_BUFFER: u32 = 72;
const BLOCK512: usize = 128;

struct Hash512 {
    initial: [u64; 8],
    digest_bytes: u32,
}

const SHA384: Hash512 = Hash512 {
    initial: [
        0xCBBB_9D5D_C105_9ED8,
        0x629A_292A_367C_D507,
        0x9159_015A_3070_DD17,
        0x152F_ECD8_F70E_5939,
        0x6733_2667_FFC0_0B31,
        0x8EB4_4A87_6858_1511,
        0xDB0C_2E0D_64F9_8FA7,
        0x47B5_481D_BEFA_4FA4,
    ],
    digest_bytes: 48,
};

const SHA512: Hash512 = Hash512 {
    initial: [
        0x6A09_E667_F3BC_C908,
        0xBB67_AE85_84CA_A73B,
        0x3C6E_F372_FE94_F82B,
        0xA54F_F53A_5F1D_36F1,
        0x510E_527F_ADE6_82D1,
        0x9B05_688C_2B3E_6C1F,
        0x1F83_D9AB_FB41_BD6B,
        0x5BE0_CD19_137E_2179,
    ],
    digest_bytes: 64,
};

/// XeCryptSha384Init(state)
pub fn xe_crypt_sha384_init(call: &mut Call) -> Result<Outcome, Failure> {
    init512(call, &SHA384)
}

/// XeCryptSha384Update(state, data, size)
pub fn xe_crypt_sha384_update(call: &mut Call) -> Result<Outcome, Failure> {
    update512_call(call)
}

/// XeCryptSha384Final(state, out, out size)
pub fn xe_crypt_sha384_final(call: &mut Call) -> Result<Outcome, Failure> {
    final512_call(call, &SHA384)
}

/// XeCryptSha512Init(state)
pub fn xe_crypt_sha512_init(call: &mut Call) -> Result<Outcome, Failure> {
    init512(call, &SHA512)
}

/// XeCryptSha512Update(state, data, size)
pub fn xe_crypt_sha512_update(call: &mut Call) -> Result<Outcome, Failure> {
    update512_call(call)
}

/// XeCryptSha512Final(state, out, out size)
pub fn xe_crypt_sha512_final(call: &mut Call) -> Result<Outcome, Failure> {
    final512_call(call, &SHA512)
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

type AesKey = [u8; KEY_BYTES as usize];

/// The first AES-128 round key is the input key. Keep it in guest memory so
/// copying the opaque state works. RustCrypto expands it on use.
pub fn xe_crypt_aes_key(call: &mut Call) -> Result<Outcome, Failure> {
    let (state, input) = (call.argument_u32(0), call.argument_u32(1));
    let mut key = AesKey::default();
    call.memory.read(input, &mut key)?;
    call.memory.write_bytes(state, &key)?;
    Ok(Outcome::Return(0))
}

pub fn xe_crypt_aes_cbc(call: &mut Call) -> Result<Outcome, Failure> {
    let mut key = AesKey::default();
    call.memory.read(call.argument_u32(0), &mut key)?;
    aes_cbc(call, key)
}

/// XeKeysAesCbcUsingKey(obscured key, input, length, output, feed, encrypt): AES-128-CBC with
/// the key XeKeysObscureKey hid; `feed` holds the IV and gets the last ciphertext block
/// (argument order from Forza Horizon 2's save code, 82DED9CC: in place, length a multiple
/// of 16)
pub fn xe_keys_aes_cbc_using_key(call: &mut Call) -> Result<Outcome, Failure> {
    let key_at = call.argument_u32(0);
    let mut key = [0u8; KEY_BYTES as usize];
    call.memory.read(key_at, &mut key)?;
    for (byte, mask) in key.iter_mut().zip(CONSOLE_KEY) {
        *byte ^= mask;
    }
    aes_cbc(call, key)
}

fn aes_cbc(call: &mut Call, key: AesKey) -> Result<Outcome, Failure> {
    use aes::cipher::{BlockDecrypt, BlockEncrypt, KeyInit};
    let (input, length) = (call.argument_u32(1), call.argument_u32(2));
    let (output, feed, encrypt) = (
        call.argument_u32(3),
        call.argument_u32(4),
        call.argument_u32(5) != 0,
    );
    if length % KEY_BYTES != 0 {
        return Err(Failure::Unsupported(format!("AES-CBC of {length} bytes")));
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

/// Pass whole blocks to RustCrypto in one batch. The guest can read the entire
/// buffer, including the suffix left by the last complete block after a short write.
fn feed_blocks<const N: usize>(
    buffer: &mut [u8; N],
    used: usize,
    mut input: &[u8],
    mut compress: impl FnMut(&[[u8; N]]),
) {
    if used != 0 {
        let take = input.len().min(N - used);
        buffer[used..used + take].copy_from_slice(&input[..take]);
        if used + take < N {
            return;
        }
        compress(std::slice::from_ref(buffer));
        input = &input[take..];
    }
    let (blocks, tail) = input.as_chunks::<N>();
    if let Some(last) = blocks.last() {
        compress(blocks);
        *buffer = *last;
    }
    buffer[..tail.len()].copy_from_slice(tail);
}

/// Adds `input` to the hash at `state`.
fn update(memory: &mut GuestMemory, hash: &Hash, state: u32, input: &[u8]) -> Result<(), Failure> {
    let count = memory.read_u32(state + STATE_COUNT)?;
    let mut buffer = [0u8; BLOCK];
    memory.read(state + hash.buffer(), &mut buffer)?;
    let mut words = read_words(memory, hash, state)?;
    feed_blocks(&mut buffer, count as usize % BLOCK, input, |blocks| {
        (hash.compress)(&mut words, blocks);
    });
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

fn init512(call: &mut Call, hash: &Hash512) -> Result<Outcome, Failure> {
    let state = call.argument_u32(0);
    call.memory.write_u64(state + STATE512_COUNT, 0)?;
    write_words512(call.memory, state, &hash.initial)?;
    Ok(Outcome::Return(0))
}

fn update512_call(call: &mut Call) -> Result<Outcome, Failure> {
    let (state, data, size) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    let mut input = vec![0u8; size as usize];
    call.memory.read(data, &mut input)?;
    update512(call.memory, state, &input)?;
    Ok(Outcome::Return(0))
}

fn final512_call(call: &mut Call, hash: &Hash512) -> Result<Outcome, Failure> {
    let (state, out, out_size) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    let digest = finish512(call.memory, hash, state)?;
    call.memory
        .write_bytes(out, &digest[..out_size.min(hash.digest_bytes) as usize])?;
    Ok(Outcome::Return(0))
}

fn finish512(memory: &mut GuestMemory, hash: &Hash512, state: u32) -> Result<Vec<u8>, Failure> {
    let count = memory.read_u64(state + STATE512_COUNT)?;
    let used = (count % BLOCK512 as u64) as usize;
    let padding = if used < BLOCK512 - 16 {
        BLOCK512 - 16 - used
    } else {
        2 * BLOCK512 - 16 - used
    };
    let mut tail = vec![0u8; padding];
    tail[0] = 0x80;
    tail.extend_from_slice(&(u128::from(count) * 8).to_be_bytes());
    update512(memory, state, &tail)?;
    let full: Vec<u8> = read_words512(memory, state)?
        .into_iter()
        .flat_map(u64::to_be_bytes)
        .collect();
    Ok(full[..hash.digest_bytes as usize].to_vec())
}

fn update512(memory: &mut GuestMemory, state: u32, input: &[u8]) -> Result<(), Failure> {
    let count = memory.read_u64(state + STATE512_COUNT)?;
    let mut buffer = [0u8; BLOCK512];
    memory.read(state + STATE512_BUFFER, &mut buffer)?;
    let mut words = read_words512(memory, state)?;
    feed_blocks(&mut buffer, count as usize % BLOCK512, input, |blocks| {
        sha2::block_api::compress512(&mut words, blocks);
    });
    memory.write_bytes(state + STATE512_BUFFER, &buffer)?;
    write_words512(memory, state, &words)?;
    memory.write_u64(
        state + STATE512_COUNT,
        count.wrapping_add(input.len() as u64),
    )?;
    Ok(())
}

fn read_words512(memory: &mut GuestMemory, state: u32) -> Result<[u64; 8], Failure> {
    let mut words = [0u64; 8];
    for (index, word) in words.iter_mut().enumerate() {
        *word = memory.read_u64(state + STATE512_WORDS + 8 * index as u32)?;
    }
    Ok(words)
}

fn write_words512(memory: &mut GuestMemory, state: u32, words: &[u64; 8]) -> Result<(), Failure> {
    for (index, &word) in words.iter().enumerate() {
        memory.write_u64(state + STATE512_WORDS + 8 * index as u32, word)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::Digest;

    // Before the first full block, unused bytes keep their initial contents.
    // Later, the partial block overwrites only the front of the last full block.
    const UNTOUCHED: u8 = 0xA5;

    fn check_buffer<const N: usize>(memory: &mut GuestMemory, address: u32, input: &[u8]) {
        let mut expected = [UNTOUCHED; N];
        for chunk in input.chunks(N) {
            expected[..chunk.len()].copy_from_slice(chunk);
        }
        let mut actual = [0; N];
        memory.read(address, &mut actual).unwrap();
        assert_eq!(actual, expected, "after {} bytes", input.len());
    }

    // An empty update, a partial block completed ahead of two whole blocks
    // and a tail, an exact fill, several aligned blocks, then a short tail.
    fn split_points(block: usize) -> [usize; 6] {
        [7, 7, 3 * block + 11, 4 * block, 7 * block, 7 * block + 11]
    }

    #[test]
    fn sha1_and_sha256_preserve_guest_state_between_updates() {
        const STATE: u32 = 0x4000_0000;
        let input: Vec<u8> = (0..7 * BLOCK + 11).map(|i| (i % 251) as u8).collect();
        let mut memory = GuestMemory::new();
        memory.map(STATE, 0x1000).unwrap();
        for (hash, buffer, expected) in [
            (&SHA1, STATE + 24, sha1::Sha1::digest(&input).to_vec()),
            (&SHA256, STATE + 36, sha2::Sha256::digest(&input).to_vec()),
        ] {
            memory.write_u32(STATE, 0).unwrap();
            write_words(&mut memory, STATE, hash.initial).unwrap();
            memory.write_bytes(buffer, &[UNTOUCHED; BLOCK]).unwrap();
            let mut start = 0;
            for end in split_points(BLOCK) {
                update(&mut memory, hash, STATE, &input[start..end]).unwrap();
                assert_eq!(memory.read_u32(STATE).unwrap(), end as u32);
                check_buffer::<BLOCK>(&mut memory, buffer, &input[..end]);
                start = end;
            }
            assert_eq!(finish(&mut memory, hash, STATE).unwrap(), expected);
        }
    }

    #[test]
    fn sha384_and_sha512_preserve_guest_state_between_updates() {
        const STATE: u32 = 0x4000_0000;
        const BUFFER: u32 = STATE + 72;
        let input: Vec<u8> = (0..7 * BLOCK512 + 11).map(|i| (i % 251) as u8).collect();
        let mut memory = GuestMemory::new();
        memory.map(STATE, 0x1000).unwrap();
        for (hash, expected) in [
            (&SHA384, sha2::Sha384::digest(&input).to_vec()),
            (&SHA512, sha2::Sha512::digest(&input).to_vec()),
        ] {
            memory.write_u64(STATE, 0).unwrap();
            write_words512(&mut memory, STATE, &hash.initial).unwrap();
            memory.write_bytes(BUFFER, &[UNTOUCHED; BLOCK512]).unwrap();
            let mut start = 0;
            for end in split_points(BLOCK512) {
                update512(&mut memory, STATE, &input[start..end]).unwrap();
                assert_eq!(memory.read_u64(STATE).unwrap(), end as u64);
                check_buffer::<BLOCK512>(&mut memory, BUFFER, &input[..end]);
                start = end;
            }
            assert_eq!(finish512(&mut memory, hash, STATE).unwrap(), expected);
        }
    }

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

    fn digest512(hash: &Hash512, parts: &[&[u8]]) -> String {
        const STATE: u32 = 0x4000_0000;
        let mut memory = GuestMemory::new();
        memory.map(STATE, 0x1000).unwrap();
        memory.write_u64(STATE + STATE512_COUNT, 0).unwrap();
        write_words512(&mut memory, STATE, &hash.initial).unwrap();
        for part in parts {
            update512(&mut memory, STATE, part).unwrap();
        }
        finish512(&mut memory, hash, STATE)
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
        let long_512 = b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
        let (long_head, long_tail) = long_512.split_at(73);
        assert_eq!(
            digest512(&SHA384, &[b"abc"]),
            "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"
        );
        assert_eq!(
            digest512(&SHA384, &[long_head, long_tail]),
            "09330c33f71147e83d192fc782cd1b4753111b173b3b05d22fa08086e3b0f712fcc7c71a557e2db966c3e9fa91746039"
        );
        assert_eq!(
            digest512(&SHA512, &[b"abc"]),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
        assert_eq!(
            digest512(&SHA512, &[long_head, long_tail]),
            "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909"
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
