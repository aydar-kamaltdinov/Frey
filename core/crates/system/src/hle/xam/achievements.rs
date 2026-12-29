// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Achievements of xam.xex (see `kernel::achievements`): their enumeration and the message
//! that earns them. Layouts read from UFC Undisputed 3, which lists its achievements at start
//! (82338B80) and takes an empty list for a lost storage device.

use std::collections::VecDeque;
use std::sync::Arc;

use frey_cpu::memory::Memory;
use frey_formats::xdbf::Xdbf;

use super::super::{Call, Failure, Outcome};
use super::content::ENUMERATOR_OBJECT_SIZE;
use super::user::title_or_running;
use crate::kernel::achievements::{Achievement, Enumeration, Listed};

const ERROR_SUCCESS: u32 = 0;
const ERROR_NO_MORE_FILES: u32 = 0x12;
const ERROR_INSUFFICIENT_BUFFER: u32 = 0x7A;
const ERROR_NOT_LOGGED_ON: u32 = 0x4DF;

/// XACHIEVEMENT_DETAILS: id, label*, description*, unachieved text*, image id, gamerscore,
/// FILETIME earned, flags
const DETAILS_SIZE: u32 = 0x24;
const DETAILS_LABEL: u32 = 0x04;
const DETAILS_DESCRIPTION: u32 = 0x08;
const DETAILS_UNACHIEVED: u32 = 0x0C;
const DETAILS_IMAGE: u32 = 0x10;
const DETAILS_GAMERSCORE: u32 = 0x14;
const DETAILS_TIME: u32 = 0x18;
const DETAILS_FLAGS: u32 = 0x20;
/// An item with its texts, which follow the array of details (32000 bytes for 64 items)
const FULL_SIZE: u32 = 500;
/// Detail flags: the three texts are asked for
const WITH_TEXTS: u32 = 7;
/// Details flags: earned (the bit the title tests at 82338D04)
const FLAG_EARNED: u32 = 0x2_0000;

/// XUSER_ACHIEVEMENT: user index, achievement id
const RECORD_SIZE: u32 = 8;

/// The running title's achievements, read from its resource the first time
fn defined(call: &mut Call) -> Result<Arc<Vec<Achievement>>, Failure> {
    if let Some(list) = &call.kernel.achievements.defined {
        return Ok(list.clone());
    }
    let name = format!("{:08X}", call.image.title_id);
    let resource = call
        .image
        .resources
        .iter()
        .find(|resource| resource.name.eq_ignore_ascii_case(&name));
    let mut list = Vec::new();
    if let Some(resource) = resource {
        let mut raw = vec![0; resource.size as usize];
        call.memory.read(resource.address, &mut raw)?;
        let language = call.kernel.language.0;
        match Xdbf::parse(&raw).and_then(|database| database.achievements(language)) {
            Ok(found) => list = found,
            Err(error) => call
                .kernel
                .log
                .push(format!("achievements: title resource {name}: {error}")),
        }
    }
    call.kernel
        .log
        .push(format!("achievements: the title defines {}", list.len()));
    let list = Arc::new(list);
    call.kernel.achievements.defined = Some(list.clone());
    Ok(list)
}

/// XamUserCreateAchievementEnumerator(title id, user index, XUID, detail flags, first index,
/// items, DWORD* buffer size, HANDLE*). The running title's only: what another title defines
/// is in that title's files, so its list is empty
pub fn xam_user_create_achievement_enumerator(call: &mut Call) -> Result<Outcome, Failure> {
    let title = title_or_running(call, call.argument_u32(0));
    let user = call.argument_u32(1);
    let details = call.argument_u32(3);
    let first = call.argument_u32(4);
    let per_call = call.argument_u32(5);
    let size_out = call.argument_u32(6);
    let handle_out = call.argument_u32(7);
    let item_size = if details & WITH_TEXTS != 0 {
        FULL_SIZE
    } else {
        DETAILS_SIZE
    };
    let mut left = VecDeque::new();
    if title == call.image.title_id {
        let list = defined(call)?;
        let xuid = call.kernel.profiles.user(user).map(|profile| profile.xuid);
        let kernel = &mut *call.kernel;
        let earned = xuid.map(|xuid| {
            kernel
                .achievements
                .earned(kernel.user_storage.as_ref(), xuid, title)
        });
        left = list
            .iter()
            .skip(first as usize)
            .map(|one| {
                let time = earned.as_ref().and_then(|earned| earned.get(&one.id));
                (one.clone(), time.copied())
            })
            .collect();
    } else {
        call.kernel.note_once(&format!(
            "achievements: those of another title ({title:08X}) are not known, listed as none"
        ));
    }
    if size_out != 0 {
        call.memory
            .write_u32(size_out, per_call.saturating_mul(item_size))?;
    }
    let object = call.data.allocate(call.memory, ENUMERATOR_OBJECT_SIZE)?;
    let handle = call.kernel.handles.insert(object);
    call.memory.write_u32(handle_out, handle)?;
    call.kernel.achievements.enumerations.insert(
        object,
        Enumeration {
            left,
            per_call,
            item_size,
        },
    );
    Ok(Outcome::Return(ERROR_SUCCESS.into()))
}

/// The next items of the achievement enumeration at `object` into `buffer`: the result and
/// their count. The details come first, then the texts they point to
pub fn enumerate(
    call: &mut Call,
    object: u32,
    buffer: u32,
    size: u32,
) -> Result<(u32, u32), Failure> {
    let Some(open) = call.kernel.achievements.enumerations.get_mut(&object) else {
        return Ok((ERROR_NO_MORE_FILES, 0));
    };
    if open.left.is_empty() {
        return Ok((ERROR_NO_MORE_FILES, 0));
    }
    let count = (size / open.item_size)
        .min(open.per_call)
        .min(open.left.len() as u32);
    if count == 0 {
        return Ok((ERROR_INSUFFICIENT_BUFFER, 0));
    }
    let with_texts = open.item_size == FULL_SIZE;
    let batch: Vec<Listed> = open.left.drain(..count as usize).collect();
    let end = buffer + size;
    let mut text_at = buffer + count * DETAILS_SIZE;
    for (index, (one, time)) in batch.iter().enumerate() {
        let at = buffer + index as u32 * DETAILS_SIZE;
        call.memory.write_bytes(at, &[0; DETAILS_SIZE as usize])?;
        call.memory.write_u32(at, one.id)?;
        if with_texts {
            for (field, text) in [
                (DETAILS_LABEL, &one.label),
                (DETAILS_DESCRIPTION, &one.description),
                (DETAILS_UNACHIEVED, &one.unachieved),
            ] {
                call.memory.write_u32(at + field, text_at)?;
                text_at = write_text(call, text_at, end, text)?;
            }
        }
        call.memory.write_u32(at + DETAILS_IMAGE, one.image_id)?;
        call.memory
            .write_u32(at + DETAILS_GAMERSCORE, one.gamerscore)?;
        let time = time.as_ref();
        if let Some(time) = time {
            // FILETIME: the low word first
            call.memory.write_u32(at + DETAILS_TIME, *time as u32)?;
            call.memory
                .write_u32(at + DETAILS_TIME + 4, (*time >> 32) as u32)?;
        }
        let earned = if time.is_some() { FLAG_EARNED } else { 0 };
        call.memory
            .write_u32(at + DETAILS_FLAGS, one.flags | earned)?;
    }
    Ok((ERROR_SUCCESS, count))
}

/// Writes `text` in UTF-16 with its terminator at `at`, cut to end before `end`; the address
/// after it. With no room left it points at the last terminator
fn write_text(call: &mut Call, at: u32, end: u32, text: &str) -> Result<u32, Failure> {
    let at = at.min(end - 2);
    let room = ((end - at) / 2 - 1) as usize;
    let mut next = at;
    for unit in text.encode_utf16().take(room).chain([0]) {
        call.memory.write_u16(next, unit)?;
        next += 2;
    }
    Ok(next)
}

/// XUserWriteAchievements' message, buffer { count, XUSER_ACHIEVEMENT* } (UFC Undisputed 3
/// 823C31E0): each achievement is earned now, unless it was before. The Win32 result
pub fn write(call: &mut Call, buffer: u32) -> Result<u32, Failure> {
    let count = call.memory.read_u32(buffer)?;
    let records = call.memory.read_u32(buffer + 4)?;
    let title = call.image.title_id;
    let list = defined(call)?;
    let now = call.kernel.clock.system_time();
    let mut result = ERROR_SUCCESS;
    let mut owners = std::collections::BTreeSet::new();
    for index in 0..count {
        let user = call.memory.read_u32(records + index * RECORD_SIZE)?;
        let id = call.memory.read_u32(records + index * RECORD_SIZE + 4)?;
        let Some(xuid) = call.kernel.profiles.user(user).map(|profile| profile.xuid) else {
            result = ERROR_NOT_LOGGED_ON;
            continue;
        };
        let Some(one) = list.iter().find(|one| one.id == id) else {
            call.kernel
                .log
                .push(format!("achievement {id}: the title does not define it"));
            continue;
        };
        let kernel = &mut *call.kernel;
        if owners.insert(xuid) {
            kernel
                .achievements
                .earned(kernel.user_storage.as_ref(), xuid, title);
        }
        if kernel.achievements.earn(xuid, title, id, now) {
            kernel.log.push(format!(
                "achievement {id} earned: {:?} ({} G)",
                one.label, one.gamerscore
            ));
        }
    }
    // Write once per user, including a retry of any previously failed batch.
    for xuid in owners {
        if let Err(error) = call.kernel.store_achievements(xuid, title) {
            result = super::content::save_error(error) as u32;
        }
    }
    Ok(result)
}
