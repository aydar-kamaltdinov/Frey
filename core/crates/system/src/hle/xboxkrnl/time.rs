// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Time functions of xboxkrnl.exe (see `kernel::time`).

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

/// KeQuerySystemTime(LARGE_INTEGER* out): current FILETIME
pub fn ke_query_system_time(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(0);
    let now = call.kernel.clock.system_time();
    call.memory.write_u64(out, now)?;
    Ok(Outcome::Return(0))
}

/// Counts per second of the performance counter, which is the CPU time base
pub fn ke_query_performance_frequency(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(crate::kernel::time::TIME_BASE_FREQUENCY))
}

/// TIME_FIELDS: Year, Month, Day, Hour, Minute, Second, Milliseconds, Weekday (16 bits each)
const TIME_FIELDS: usize = 8;
/// Ticks (100 ns) per millisecond and per day
const TICKS_PER_MILLISECOND: i64 = 10_000;
const MILLISECONDS_PER_DAY: i64 = 86_400_000;
/// Days from 1601-01-01 to 1970-01-01
const DAYS_1601_TO_1970: i64 = 134_774;

/// Days since 1970-01-01 → (year, month, day) in the proleptic Gregorian calendar (H. Hinnant's
/// civil_from_days)
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    (year, month, day)
}

/// (year, month, day) → days since 1970-01-01 (days_from_civil)
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// RtlTimeToTimeFields(LARGE_INTEGER* time, TIME_FIELDS* fields)
pub fn rtl_time_to_time_fields(call: &mut Call) -> Result<Outcome, Failure> {
    let (time, fields) = (call.argument_u32(0), call.argument_u32(1));
    let ticks = call.memory.read_u64(time)? as i64;
    let milliseconds = ticks / TICKS_PER_MILLISECOND;
    let days = milliseconds.div_euclid(MILLISECONDS_PER_DAY);
    let in_day = milliseconds.rem_euclid(MILLISECONDS_PER_DAY);
    let (year, month, day) = civil_from_days(days - DAYS_1601_TO_1970);
    // 1601-01-01 was a Monday (weekday 1, Sunday = 0)
    let weekday = (days + 1).rem_euclid(7);
    let values: [i64; TIME_FIELDS] = [
        year,
        month,
        day,
        in_day / 3_600_000,
        in_day / 60_000 % 60,
        in_day / 1000 % 60,
        in_day % 1000,
        weekday,
    ];
    for (index, value) in values.iter().enumerate() {
        call.memory
            .write_u16(fields + 2 * index as u32, *value as u16)?;
    }
    Ok(Outcome::Return(0))
}

/// RtlTimeFieldsToTime(TIME_FIELDS* fields, LARGE_INTEGER* time) → TRUE (the weekday is ignored)
pub fn rtl_time_fields_to_time(call: &mut Call) -> Result<Outcome, Failure> {
    let (fields, time) = (call.argument_u32(0), call.argument_u32(1));
    let mut values = [0i64; TIME_FIELDS];
    for (index, value) in values.iter_mut().enumerate() {
        *value = call.memory.read_u16(fields + 2 * index as u32)? as i16 as i64;
    }
    let days = days_from_civil(values[0], values[1], values[2]) + DAYS_1601_TO_1970;
    let milliseconds = days * MILLISECONDS_PER_DAY
        + values[3] * 3_600_000
        + values[4] * 60_000
        + values[5] * 1000
        + values[6];
    call.memory
        .write_u64(time, (milliseconds * TICKS_PER_MILLISECOND) as u64)?;
    Ok(Outcome::Return(1))
}
