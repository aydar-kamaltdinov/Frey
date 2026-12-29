// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XeCrypt public-key calls. ABI and XECRYPT_RSA sizes: xkelib keXeCrypt.h.
//! Native integers have the least significant QWORD first, with each QWORD
//! in guest byte order. The PKCS#1 functions use little-endian bytes instead.

use frey_cpu::memory::Memory;
use num_bigint::BigUint;

use super::super::{Call, Failure, Outcome};

const QWORD: usize = 8;
const PUBLIC_EXPONENT: u32 = 4;
const MODULUS: u32 = 0x10;
const MAX_RSA_BYTES: usize = 4096 / 8;
const SHA1_BYTES: usize = 20;

/// XeCryptBnQw_SwapDwQwLeBe(input, output, cqw). The guest can convert in place.
pub fn swap_dw_qw_le_be(call: &mut Call) -> Result<Outcome, Failure> {
    let (input, output, count) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    for i in 0..count {
        let offset = i.wrapping_mul(QWORD as u32);
        let word = call.memory.read_u64(input.wrapping_add(offset))?;
        call.memory
            .write_u64(output.wrapping_add(offset), word.swap_bytes())?;
    }
    Ok(Outcome::Return(0))
}

fn swap_words(bytes: &mut [u8]) {
    for word in bytes.chunks_exact_mut(QWORD) {
        word.reverse();
    }
}

/// XeCryptBnQwNeRsaPubCrypt(input, output, public_key). Public operation only
/// (RFC 8017, sections 5.1.1 and 5.2.2). Check the representative before modpow.
pub fn rsa_pub_crypt(call: &mut Call) -> Result<Outcome, Failure> {
    let (input, output, key) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    let words = call.memory.read_u32(key)?;
    if !matches!(words, 16 | 24 | 32 | 64) {
        return Ok(Outcome::Return(0));
    }
    let exponent = call.memory.read_u32(key.wrapping_add(PUBLIC_EXPONENT))?;
    if exponent < 3 || exponent & 1 == 0 {
        return Ok(Outcome::Return(0));
    }
    let size = words as usize * QWORD;
    let mut bytes = vec![0; size];
    call.memory.read(key.wrapping_add(MODULUS), &mut bytes)?;
    swap_words(&mut bytes);
    let modulus = BigUint::from_bytes_le(&bytes);
    if !modulus.bit(0) || modulus <= BigUint::from(exponent) {
        return Ok(Outcome::Return(0));
    }
    call.memory.read(input, &mut bytes)?;
    swap_words(&mut bytes);
    let value = BigUint::from_bytes_le(&bytes);
    if value >= modulus {
        return Ok(Outcome::Return(0));
    }
    let mut result = value
        .modpow(&BigUint::from(exponent), &modulus)
        .to_bytes_le();
    result.resize(size, 0);
    swap_words(&mut result);
    call.memory.write(output, &result)?;
    Ok(Outcome::Return(1))
}

/// DER DigestInfo for SHA-1, up to the 20-byte digest (RFC 8017, section 9.2).
const SHA1_PREFIX: &[u8] = &[
    0x30, 0x21, 0x30, 0x09, 0x06, 0x05, 0x2b, 0x0e, 0x03, 0x02, 0x1a, 0x05, 0x00, 0x04, 0x14,
];
const MIN_PADDING: usize = 8;

/// XeCryptBnDwLePkcs1Verify(hash, encoded, bytes). The caller already
/// performed the RSA public operation. Compare the entire encoded message.
pub fn pkcs1_verify(call: &mut Call) -> Result<Outcome, Failure> {
    let size = call.argument_u32(2) as usize;
    const MIN_SIZE: usize = 3 + MIN_PADDING + SHA1_PREFIX.len() + SHA1_BYTES;
    if !(MIN_SIZE..=MAX_RSA_BYTES).contains(&size) {
        return Ok(Outcome::Return(0));
    }
    let mut digest = [0; SHA1_BYTES];
    call.memory.read(call.argument_u32(0), &mut digest)?;
    let mut encoded = vec![0; size];
    call.memory.read(call.argument_u32(1), &mut encoded)?;
    encoded.reverse();
    let separator = size - SHA1_BYTES - SHA1_PREFIX.len() - 1;
    let valid = encoded.starts_with(&[0, 1])
        && encoded[2..separator].iter().all(|&b| b == 0xff)
        && encoded[separator] == 0
        && encoded[separator + 1..size - SHA1_BYTES] == *SHA1_PREFIX
        && encoded.ends_with(&digest);
    Ok(Outcome::Return(u64::from(valid)))
}
