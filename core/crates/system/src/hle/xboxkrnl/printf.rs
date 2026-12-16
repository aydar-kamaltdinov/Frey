// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The kernel's C runtime formatting (sprintf, _snprintf, vsprintf, _vsnprintf, their wide
//! forms, and _vscprintf / _vscwprintf, which only count). Variadic
//! arguments take one 8-byte slot each (64-bit registers): r3-r10, then the caller's stack
//! (`Call::stack_argument`); a va_list points at such slots in memory. Floating-point values
//! come as the bits of a double in their slot. Formats: flags `-+ #0`, width and precision
//! (`*` too), lengths h hh l ll I64 (all read the whole slot), conversions d i u x X o c s p %
//! f F e E g G (C99 semantics).

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

/// Longest format and longest string argument read
const TEXT_LIMIT: u32 = 0x1_0000;
/// Registers that carry arguments (r3-r10)
const REGISTER_ARGUMENTS: usize = 8;

/// Where the variadic arguments come from
enum Arguments {
    /// The call's own arguments from this index on
    Call(usize),
    /// A va_list: 8-byte slots from this address on
    List(u32),
}

impl Arguments {
    fn next(&mut self, call: &mut Call) -> Result<u64, Failure> {
        match self {
            Self::Call(index) => {
                let value = if *index < REGISTER_ARGUMENTS {
                    call.argument(*index)
                } else {
                    u64::from(call.stack_argument(*index)?)
                };
                *index += 1;
                Ok(value)
            }
            Self::List(address) => {
                let value = call.memory.read_u64(*address)?;
                *address += 8;
                Ok(value)
            }
        }
    }
}

/// The text of the call's format argument `index` with its variadic arguments after it
/// (DbgPrint)
pub fn format_arguments(call: &mut Call, index: usize) -> Result<Vec<u8>, Failure> {
    let format = call.argument_u32(index);
    format_guest(call, format, Arguments::Call(index + 1))
}

/// sprintf(buffer, format, ...)
pub fn sprintf(call: &mut Call) -> Result<Outcome, Failure> {
    let (buffer, format) = (call.argument_u32(0), call.argument_u32(1));
    let text = format_guest(call, format, Arguments::Call(2))?;
    write_all(call, buffer, &text)
}

/// _snprintf(buffer, count, format, ...)
pub fn snprintf(call: &mut Call) -> Result<Outcome, Failure> {
    let (buffer, count, format) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    let text = format_guest(call, format, Arguments::Call(3))?;
    write_counted(call, buffer, count, &text)
}

/// vsprintf(buffer, format, va_list)
pub fn vsprintf(call: &mut Call) -> Result<Outcome, Failure> {
    let (buffer, format, list) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    let text = format_guest(call, format, Arguments::List(list))?;
    write_all(call, buffer, &text)
}

/// _vsnprintf(buffer, count, format, va_list)
pub fn vsnprintf(call: &mut Call) -> Result<Outcome, Failure> {
    let (buffer, count, format) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    let list = call.argument_u32(3);
    let text = format_guest(call, format, Arguments::List(list))?;
    write_counted(call, buffer, count, &text)
}

/// _vscprintf(format, va_list) → the characters the text would have (the terminator not
/// counted); nothing is written
pub fn vscprintf(call: &mut Call) -> Result<Outcome, Failure> {
    let (format, list) = (call.argument_u32(0), call.argument_u32(1));
    let text = format_guest(call, format, Arguments::List(list))?;
    Ok(Outcome::Return(text.len() as u64))
}

/// The whole text and its terminator; the length
fn write_all(call: &mut Call, buffer: u32, text: &[u8]) -> Result<Outcome, Failure> {
    call.memory.write_bytes(buffer, text)?;
    call.memory.write_u8(buffer + text.len() as u32, 0)?;
    Ok(Outcome::Return(text.len() as u64))
}

/// _snprintf's contract: at most `count` bytes; the terminator only when it fits; -1 when the
/// text was cut
fn write_counted(
    call: &mut Call,
    buffer: u32,
    count: u32,
    text: &[u8],
) -> Result<Outcome, Failure> {
    let kept = text.len().min(count as usize);
    call.memory.write_bytes(buffer, &text[..kept])?;
    if text.len() < count as usize {
        call.memory.write_u8(buffer + text.len() as u32, 0)?;
        return Ok(Outcome::Return(text.len() as u64));
    }
    if text.len() == count as usize {
        return Ok(Outcome::Return(text.len() as u64));
    }
    Ok(Outcome::Return(u64::MAX))
}

/// A NUL-terminated string of big-endian UTF-16 units, at most `limit` of them
fn read_wide_string(call: &mut Call, at: u32, limit: usize) -> Result<Vec<u16>, Failure> {
    let mut units = Vec::new();
    while units.len() < limit.min(TEXT_LIMIT as usize) {
        match call.memory.read_u16(at + 2 * units.len() as u32)? {
            0 => break,
            unit => units.push(unit),
        }
    }
    Ok(units)
}

/// The formatted text of a wide function, as big-endian UTF-16 units
fn format_wide(call: &mut Call, format: u32, arguments: Arguments) -> Result<Vec<u16>, Failure> {
    let format = String::from_utf16_lossy(&read_wide_string(call, format, TEXT_LIMIT as usize)?);
    let text = format_text(call, format.as_bytes(), arguments, true)?;
    Ok(String::from_utf8_lossy(&text).encode_utf16().collect())
}

/// vswprintf(buffer, format, va_list) → characters written (the terminator not counted)
pub fn vswprintf(call: &mut Call) -> Result<Outcome, Failure> {
    let (buffer, format, list) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    let text = format_wide(call, format, Arguments::List(list))?;
    write_wide_all(call, buffer, &text)
}

/// swprintf(buffer, format, ...) → characters written (the terminator not counted): the
/// older Microsoft form without a count
pub fn swprintf(call: &mut Call) -> Result<Outcome, Failure> {
    let (buffer, format) = (call.argument_u32(0), call.argument_u32(1));
    let text = format_wide(call, format, Arguments::Call(2))?;
    write_wide_all(call, buffer, &text)
}

/// _vscwprintf(format, va_list) → the wide characters the text would have (the terminator not
/// counted); nothing is written
pub fn vscwprintf(call: &mut Call) -> Result<Outcome, Failure> {
    let (format, list) = (call.argument_u32(0), call.argument_u32(1));
    let text = format_wide(call, format, Arguments::List(list))?;
    Ok(Outcome::Return(text.len() as u64))
}

/// The whole wide text and its terminator; the length in characters
fn write_wide_all(call: &mut Call, buffer: u32, text: &[u16]) -> Result<Outcome, Failure> {
    for (index, unit) in text.iter().chain([&0]).enumerate() {
        call.memory.write_u16(buffer + 2 * index as u32, *unit)?;
    }
    Ok(Outcome::Return(text.len() as u64))
}

/// _snwprintf(buffer, count, format, ...) → characters written, -1 when cut (`count` in
/// characters; the terminator only when it fits)
pub fn snwprintf(call: &mut Call) -> Result<Outcome, Failure> {
    let (buffer, count, format) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    let text = format_wide(call, format, Arguments::Call(3))?;
    let written = text.len().min(count as usize);
    for (index, unit) in text[..written].iter().enumerate() {
        call.memory.write_u16(buffer + 2 * index as u32, *unit)?;
    }
    if text.len() < count as usize {
        call.memory.write_u16(buffer + 2 * text.len() as u32, 0)?;
        Ok(Outcome::Return(text.len() as u64))
    } else {
        Ok(Outcome::Return(u32::MAX as u64))
    }
}

fn read_string(call: &mut Call, at: u32, limit: usize) -> Result<Vec<u8>, Failure> {
    let mut bytes = Vec::new();
    while bytes.len() < limit.min(TEXT_LIMIT as usize) {
        match call.memory.read_u8(at + bytes.len() as u32)? {
            0 => break,
            byte => bytes.push(byte),
        }
    }
    Ok(bytes)
}

/// One conversion's flags, width and precision
#[derive(Default)]
struct Spec {
    left: bool,
    plus: bool,
    space: bool,
    alternate: bool,
    zero: bool,
    width: usize,
    precision: Option<usize>,
}

impl Spec {
    /// `body` padded to the width; zero padding goes after a sign or 0x prefix
    fn pad(&self, prefix: &str, body: &str, numeric: bool) -> String {
        let length = prefix.len() + body.len();
        if length >= self.width {
            return format!("{prefix}{body}");
        }
        let fill = self.width - length;
        if self.left {
            format!("{prefix}{body}{}", " ".repeat(fill))
        } else if self.zero && numeric && self.precision.is_none() {
            format!("{prefix}{}{body}", "0".repeat(fill))
        } else {
            format!("{}{prefix}{body}", " ".repeat(fill))
        }
    }

    fn sign(&self, negative: bool) -> &'static str {
        match (negative, self.plus, self.space) {
            (true, _, _) => "-",
            (false, true, _) => "+",
            (false, false, true) => " ",
            _ => "",
        }
    }
}

fn format_guest(call: &mut Call, format: u32, arguments: Arguments) -> Result<Vec<u8>, Failure> {
    let format = read_string(call, format, TEXT_LIMIT as usize)?;
    format_text(call, &format, arguments, false)
}

/// The formatting of `format` (UTF-8 here, whatever the guest's encoding); `wide`: the
/// wide-character functions' rules (%s and %c take wide characters, %hs %S %hc narrow ones)
fn format_text(
    call: &mut Call,
    format: &[u8],
    mut arguments: Arguments,
    wide_strings: bool,
) -> Result<Vec<u8>, Failure> {
    let mut out = Vec::new();
    let mut index = 0;
    while index < format.len() {
        let byte = format[index];
        index += 1;
        if byte != b'%' {
            out.push(byte);
            continue;
        }
        let mut spec = Spec::default();
        while let Some(&flag) = format.get(index) {
            match flag {
                b'-' => spec.left = true,
                b'+' => spec.plus = true,
                b' ' => spec.space = true,
                b'#' => spec.alternate = true,
                b'0' => spec.zero = true,
                _ => break,
            }
            index += 1;
        }
        if format.get(index) == Some(&b'*') {
            let width = arguments.next(call)? as i32;
            spec.left |= width < 0;
            spec.width = width.unsigned_abs() as usize;
            index += 1;
        } else {
            spec.width = digits(&format, &mut index);
        }
        if format.get(index) == Some(&b'.') {
            index += 1;
            spec.precision = Some(if format.get(index) == Some(&b'*') {
                index += 1;
                (arguments.next(call)? as i32).max(0) as usize
            } else {
                digits(&format, &mut index)
            });
        }
        // Lengths: every argument fills a whole 8-byte slot; h/hh narrow the value, the
        // rest keep 64 bits (l is 32-bit on the console, as int)
        let mut wide = false;
        let mut narrow = 0u32;
        loop {
            match format.get(index) {
                Some(b'h') => narrow += 1,
                Some(b'l') | Some(b'L') | Some(b'q') | Some(b'j') | Some(b'z') | Some(b't') => {
                    wide = format.get(index + 1) == Some(&b'l') || wide;
                }
                Some(b'I') if format[index..].starts_with(b"I64") => {
                    wide = true;
                    index += 2;
                }
                Some(b'I') if format[index..].starts_with(b"I32") => index += 2,
                _ => break,
            }
            index += 1;
        }
        let Some(&conversion) = format.get(index) else {
            break;
        };
        index += 1;
        let text = convert(
            call,
            &mut arguments,
            &spec,
            conversion,
            wide,
            narrow,
            wide_strings,
        )?;
        out.extend_from_slice(&text);
    }
    Ok(out)
}

fn digits(format: &[u8], index: &mut usize) -> usize {
    let mut value = 0usize;
    while let Some(&digit) = format.get(*index).filter(|byte| byte.is_ascii_digit()) {
        value = value
            .saturating_mul(10)
            .saturating_add((digit - b'0') as usize);
        *index += 1;
    }
    value
}

fn convert(
    call: &mut Call,
    arguments: &mut Arguments,
    spec: &Spec,
    conversion: u8,
    wide: bool,
    narrow: u32,
    wide_strings: bool,
) -> Result<Vec<u8>, Failure> {
    let integer = |raw: u64, signed: bool| -> (bool, u64) {
        let value = match (wide, narrow, signed) {
            (true, _, true) => raw as i64,
            (true, _, false) => return (false, raw),
            (false, 0, true) => raw as i32 as i64,
            (false, 0, false) => return (false, raw as u32 as u64),
            (false, 1, true) => raw as i16 as i64,
            (false, 1, false) => return (false, raw as u16 as u64),
            (false, _, true) => raw as i8 as i64,
            (false, _, false) => return (false, raw as u8 as u64),
        };
        (value < 0, value.unsigned_abs())
    };
    let with_precision = |digits: String| match spec.precision {
        Some(0) if digits == "0" => String::new(),
        Some(precision) if digits.len() < precision => {
            format!("{}{digits}", "0".repeat(precision - digits.len()))
        }
        _ => digits,
    };
    let text = match conversion {
        b'%' => "%".to_string(),
        b'd' | b'i' => {
            let (negative, value) = integer(arguments.next(call)?, true);
            spec.pad(
                spec.sign(negative),
                &with_precision(value.to_string()),
                true,
            )
        }
        b'u' => {
            let (_, value) = integer(arguments.next(call)?, false);
            spec.pad("", &with_precision(value.to_string()), true)
        }
        b'x' | b'X' | b'o' => {
            let (_, value) = integer(arguments.next(call)?, false);
            let digits = match conversion {
                b'x' => format!("{value:x}"),
                b'X' => format!("{value:X}"),
                _ => format!("{value:o}"),
            };
            let prefix = match (spec.alternate && value != 0, conversion) {
                (true, b'x') => "0x",
                (true, b'X') => "0X",
                (true, _) => "0",
                _ => "",
            };
            spec.pad(prefix, &with_precision(digits), true)
        }
        b'p' => {
            let value = arguments.next(call)? as u32;
            spec.pad("", &format!("{value:08X}"), true)
        }
        // In the wide functions %c and %s take wide characters unless h narrows them; %C and
        // %S take the other width
        b'c' | b'C' => {
            let value = arguments.next(call)?;
            let wide_char = (wide_strings && narrow == 0) ^ (conversion == b'C');
            let character = if wide_char {
                char::from_u32(value as u16 as u32).unwrap_or('\u{FFFD}')
            } else {
                (value as u8) as char
            };
            spec.pad("", &character.to_string(), false)
        }
        b's' | b'S' => {
            let at = arguments.next(call)? as u32;
            let limit = spec.precision.unwrap_or(TEXT_LIMIT as usize);
            let wide_string = (wide_strings && narrow == 0) ^ (conversion == b'S');
            let body = if at == 0 {
                "(null)".to_string()
            } else if wide_string {
                String::from_utf16_lossy(&read_wide_string(call, at, limit)?)
            } else {
                String::from_utf8_lossy(&read_string(call, at, limit)?).into_owned()
            };
            spec.pad("", &body, false)
        }
        b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
            let value = f64::from_bits(arguments.next(call)?);
            let precision = spec.precision.unwrap_or(6);
            let body = float(value.abs(), conversion, precision, spec.alternate);
            spec.pad(
                spec.sign(value.is_sign_negative() && !value.is_nan()),
                &body,
                value.is_finite(),
            )
        }
        other => {
            return Err(Failure::Unsupported(format!(
                "printf conversion {:?}",
                other as char
            )))
        }
    };
    Ok(text.into_bytes())
}

/// A non-negative double in the f, e or g style
fn float(value: f64, conversion: u8, precision: usize, alternate: bool) -> String {
    let upper = conversion.is_ascii_uppercase();
    if !value.is_finite() {
        let text = if value.is_nan() { "nan" } else { "inf" };
        return if upper {
            text.to_uppercase()
        } else {
            text.to_string()
        };
    }
    let exponential = |precision: usize| {
        let text = format!("{value:.precision$e}");
        let (mantissa, exponent) = text.split_once('e').expect("exponent");
        let exponent: i32 = exponent.parse().expect("number");
        let sign = if exponent < 0 { '-' } else { '+' };
        format!(
            "{mantissa}{}{sign}{:02}",
            if upper { 'E' } else { 'e' },
            exponent.unsigned_abs()
        )
    };
    match conversion.to_ascii_lowercase() {
        b'f' => format!("{value:.precision$}"),
        b'e' => exponential(precision),
        _ => {
            let precision = precision.max(1);
            let exponent = if value == 0.0 {
                0
            } else {
                value.log10().floor() as i32
            };
            let mut text = if exponent < -4 || exponent >= precision as i32 {
                exponential(precision - 1)
            } else {
                let decimals = (precision as i32 - 1 - exponent).max(0) as usize;
                format!("{value:.decimals$}")
            };
            if !alternate && text.contains('.') {
                let (body, tail) = match text.find(['e', 'E']) {
                    Some(at) => (text[..at].to_string(), text[at..].to_string()),
                    None => (text.clone(), String::new()),
                };
                let body = body.trim_end_matches('0').trim_end_matches('.');
                text = format!("{body}{tail}");
            }
            text
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_follow_c() {
        assert_eq!(float(std::f64::consts::PI, b'f', 2, false), "3.14");
        assert_eq!(float(1234.5, b'e', 3, false), "1.234e+03");
        assert_eq!(float(0.0001, b'g', 6, false), "0.0001");
        assert_eq!(float(1e-5, b'g', 6, false), "1e-05");
        assert_eq!(float(100.0, b'g', 6, false), "100");
    }

    #[test]
    fn padding_puts_zeros_after_the_sign() {
        let spec = Spec {
            zero: true,
            width: 6,
            ..Spec::default()
        };
        assert_eq!(spec.pad("-", "42", true), "-00042");
        let left = Spec {
            left: true,
            width: 5,
            ..Spec::default()
        };
        assert_eq!(left.pad("", "ab", false), "ab   ");
    }
}
