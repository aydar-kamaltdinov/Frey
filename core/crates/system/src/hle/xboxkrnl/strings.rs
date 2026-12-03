// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Counted strings of xboxkrnl.exe (Rtl*AnsiString / Rtl*UnicodeString).
//!
//! ANSI_STRING and UNICODE_STRING (NT): `u16 Length` (bytes, without the terminator),
//! `u16 MaximumLength`, `u32 Buffer` — 8 bytes with 32-bit pointers. Unicode is UTF-16BE in
//! guest memory. Buffers that the kernel allocates come from system data and are not freed yet.

use frey_cpu::memory::{Memory, MemoryFault};

use super::super::{status, Call, Failure, Outcome};

pub const LENGTH: u32 = 0x0;
pub const MAXIMUM_LENGTH: u32 = 0x2;
pub const BUFFER: u32 = 0x4;
/// Longest string the kernel scans for a terminator
const MAX_SCAN: usize = 0xFFFE;

fn write_header(
    call: &mut Call,
    string: u32,
    length: u32,
    maximum: u32,
    buffer: u32,
) -> Result<(), Failure> {
    call.memory.write_u16(string + LENGTH, length as u16)?;
    call.memory
        .write_u16(string + MAXIMUM_LENGTH, maximum as u16)?;
    call.memory.write_u32(string + BUFFER, buffer)?;
    Ok(())
}

/// Bytes of a counted string.
pub fn read_ansi(call: &mut Call, string: u32) -> Result<Vec<u8>, Failure> {
    let length = call.memory.read_u16(string + LENGTH)? as usize;
    let buffer = call.memory.read_u32(string + BUFFER)?;
    let mut bytes = vec![0; length];
    call.memory.read(buffer, &mut bytes)?;
    Ok(bytes)
}

/// UTF-16 units of a counted Unicode string.
pub fn read_unicode(call: &mut Call, string: u32) -> Result<Vec<u16>, Failure> {
    let length = call.memory.read_u16(string + LENGTH)? as u32;
    let buffer = call.memory.read_u32(string + BUFFER)?;
    (0..length / 2)
        .map(|index| Ok(call.memory.read_u16(buffer + 2 * index)?))
        .collect()
}

/// RtlInitAnsiString(PANSI_STRING, const char*)
pub fn rtl_init_ansi_string(call: &mut Call) -> Result<Outcome, Failure> {
    let string = call.argument_u32(0);
    let source = call.argument_u32(1);
    let length = if source == 0 {
        0
    } else {
        call.memory.read_c_string(source, MAX_SCAN)?.len() as u32
    };
    let maximum = if source == 0 { 0 } else { length + 1 };
    write_header(call, string, length, maximum, source)?;
    Ok(Outcome::Return(0))
}

/// RtlInitUnicodeString(PUNICODE_STRING, const wchar_t*)
pub fn rtl_init_unicode_string(call: &mut Call) -> Result<Outcome, Failure> {
    let string = call.argument_u32(0);
    let source = call.argument_u32(1);
    let mut units = 0u32;
    if source != 0 {
        while call.memory.read_u16(source + 2 * units)? != 0 && (units as usize) < MAX_SCAN / 2 {
            units += 1;
        }
    }
    let maximum = if source == 0 { 0 } else { 2 * units + 2 };
    write_header(call, string, 2 * units, maximum, source)?;
    Ok(Outcome::Return(0))
}

/// RtlFreeAnsiString / RtlFreeUnicodeString: buffers are not reclaimed yet
pub fn rtl_free_string(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// RtlAnsiStringToUnicodeString(PUNICODE_STRING dst, PANSI_STRING src, BOOLEAN allocate)
pub fn rtl_ansi_string_to_unicode_string(call: &mut Call) -> Result<Outcome, Failure> {
    let destination = call.argument_u32(0);
    let source = call.argument_u32(1);
    let allocate = call.argument_u32(2) & 0xFF != 0;
    let bytes = read_ansi(call, source)?;
    let units: Vec<u16> = bytes.iter().map(|&byte| byte as u16).collect();
    let length = 2 * units.len() as u32;
    let buffer = if allocate {
        let buffer = call.data.allocate(call.memory, length + 2)?;
        write_header(call, destination, length, length + 2, buffer)?;
        buffer
    } else {
        let maximum = call.memory.read_u16(destination + MAXIMUM_LENGTH)? as u32;
        if length > maximum {
            return Ok(Outcome::Return(status::BUFFER_OVERFLOW as u64));
        }
        call.memory.write_u16(destination + LENGTH, length as u16)?;
        call.memory.read_u32(destination + BUFFER)?
    };
    for (index, unit) in units.iter().enumerate() {
        call.memory.write_u16(buffer + 2 * index as u32, *unit)?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// RtlUnicodeStringToAnsiString(PANSI_STRING dst, PUNICODE_STRING src, BOOLEAN allocate):
/// characters above 0xFF become '?'
pub fn rtl_unicode_string_to_ansi_string(call: &mut Call) -> Result<Outcome, Failure> {
    let destination = call.argument_u32(0);
    let source = call.argument_u32(1);
    let allocate = call.argument_u32(2) & 0xFF != 0;
    let bytes: Vec<u8> = read_unicode(call, source)?
        .into_iter()
        .map(|unit| u8::try_from(unit).unwrap_or(b'?'))
        .collect();
    let length = bytes.len() as u32;
    let buffer = if allocate {
        let buffer = call.data.allocate(call.memory, length + 1)?;
        write_header(call, destination, length, length + 1, buffer)?;
        buffer
    } else {
        let maximum = call.memory.read_u16(destination + MAXIMUM_LENGTH)? as u32;
        if length > maximum {
            return Ok(Outcome::Return(status::BUFFER_OVERFLOW as u64));
        }
        call.memory.write_u16(destination + LENGTH, length as u16)?;
        call.memory.read_u32(destination + BUFFER)?
    };
    call.memory.write_bytes(buffer, &bytes)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// The arguments of RtlMultiByteToUnicodeN and RtlUnicodeToMultiByteN, in call order
pub(crate) struct Conversion {
    out: u32,
    /// Bytes `out` has room for
    capacity: u32,
    /// Where the bytes written are reported; 0: nowhere
    written_out: u32,
    source: u32,
    /// Bytes at `source`
    length: u32,
}

impl Conversion {
    /// From a call's first five arguments
    pub(crate) fn from_arguments(argument: impl Fn(usize) -> u32) -> Self {
        Self {
            out: argument(0),
            capacity: argument(1),
            written_out: argument(2),
            source: argument(3),
            length: argument(4),
        }
    }

    fn report(&self, memory: &mut impl Memory, written: u32) -> Result<(), MemoryFault> {
        match self.written_out {
            0 => Ok(()),
            out => memory.write_u32(out, written),
        }
    }
}

/// Characters converted between one read and one write of guest memory (each finds its
/// pages once for the run instead of once a character)
const CONVERSION_STEP: usize = 256;

/// RtlMultiByteToUnicodeN: bytes widened to UTF-16BE (Latin-1 as the code page), as many as
/// fit. Works on guest memory alone, so it is also a fast call (`system::fast_calls`).
pub(crate) fn multi_byte_to_unicode(
    memory: &mut impl Memory,
    conversion: &Conversion,
) -> Result<(), MemoryFault> {
    let count = conversion.length.min(conversion.capacity / 2);
    let mut bytes = [0u8; CONVERSION_STEP];
    let mut units = [0u8; 2 * CONVERSION_STEP];
    for done in (0..count).step_by(CONVERSION_STEP) {
        let step = CONVERSION_STEP.min((count - done) as usize);
        memory.read(conversion.source.wrapping_add(done), &mut bytes[..step])?;
        for (unit, &byte) in units.chunks_exact_mut(2).zip(&bytes[..step]) {
            unit.copy_from_slice(&[0, byte]);
        }
        memory.write(conversion.out.wrapping_add(2 * done), &units[..2 * step])?;
    }
    conversion.report(memory, 2 * count)
}

/// RtlUnicodeToMultiByteN: UTF-16BE characters narrowed to bytes (above 0xFF become '?'), as
/// many as fit. Also a fast call, as `multi_byte_to_unicode`.
pub(crate) fn unicode_to_multi_byte(
    memory: &mut impl Memory,
    conversion: &Conversion,
) -> Result<(), MemoryFault> {
    let count = (conversion.length / 2).min(conversion.capacity);
    let mut units = [0u8; 2 * CONVERSION_STEP];
    let mut bytes = [0u8; CONVERSION_STEP];
    for done in (0..count).step_by(CONVERSION_STEP) {
        let step = CONVERSION_STEP.min((count - done) as usize);
        memory.read(
            conversion.source.wrapping_add(2 * done),
            &mut units[..2 * step],
        )?;
        for (byte, unit) in bytes.iter_mut().zip(units[..2 * step].chunks_exact(2)) {
            *byte = if unit[0] == 0 { unit[1] } else { b'?' };
        }
        memory.write(conversion.out.wrapping_add(done), &bytes[..step])?;
    }
    conversion.report(memory, count)
}

/// RtlMultiByteToUnicodeN(unicode*, max bytes, written bytes*, multibyte*, bytes); written
/// bytes optional
pub fn rtl_multi_byte_to_unicode_n(call: &mut Call) -> Result<Outcome, Failure> {
    let conversion = Conversion::from_arguments(|index| call.argument_u32(index));
    multi_byte_to_unicode(call.memory, &conversion)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// RtlUnicodeToMultiByteN(multibyte*, max bytes, written bytes*, unicode*, bytes); written
/// bytes optional
pub fn rtl_unicode_to_multi_byte_n(call: &mut Call) -> Result<Outcome, Failure> {
    let conversion = Conversion::from_arguments(|index| call.argument_u32(index));
    unicode_to_multi_byte(call.memory, &conversion)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// RtlCompareStringN(s1, length 1, s2, length 2, case insensitive) → < 0, 0, > 0 (the raw-buffer
/// form of RtlCompareString; argument order from Fable II's call, 82CC2E6C: the buffer and
/// Length of a STRING, a second buffer and a byte length, TRUE): byte by byte up to the
/// shorter length, then the lengths
pub fn rtl_compare_string_n(call: &mut Call) -> Result<Outcome, Failure> {
    let (first, first_length) = (call.argument_u32(0), call.argument_u32(1) & 0xFFFF);
    let (second, second_length) = (call.argument_u32(2), call.argument_u32(3) & 0xFFFF);
    let insensitive = call.argument_u32(4) & 0xFF != 0;
    for index in 0..first_length.min(second_length) {
        let (mut a, mut b) = (
            call.memory.read_u8(first + index)?,
            call.memory.read_u8(second + index)?,
        );
        if insensitive {
            (a, b) = (a.to_ascii_uppercase(), b.to_ascii_uppercase());
        }
        if a != b {
            return Ok(Outcome::Return((a as i32 - b as i32) as i64 as u64));
        }
    }
    Ok(Outcome::Return(
        (first_length as i32 - second_length as i32) as i64 as u64,
    ))
}

/// RtlUpcaseUnicodeChar(character) → its upper case (one UTF-16 unit; characters whose upper
/// case is not one unit stay as they are)
pub fn rtl_upcase_unicode_char(call: &mut Call) -> Result<Outcome, Failure> {
    let unit = call.argument_u32(0) as u16;
    let upper = char::from_u32(unit as u32)
        .map(|c| {
            let mut upper = c.to_uppercase();
            match (upper.next(), upper.next()) {
                (Some(u), None) if (u as u32) < 0x1_0000 => u as u16,
                _ => unit,
            }
        })
        .unwrap_or(unit);
    Ok(Outcome::Return(upper as u64))
}
