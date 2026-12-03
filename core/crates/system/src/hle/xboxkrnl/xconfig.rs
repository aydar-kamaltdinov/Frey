// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! ExGetXConfigSetting(WORD category, WORD setting, PVOID buffer, WORD size, PWORD needed)
//! (xkelib `kernel/_kernelext.h`) over `kernel::xconfig`.

use frey_cpu::memory::Memory;

use super::super::{status, Call, Failure, Outcome};
use crate::kernel::xconfig;

pub fn ex_get_x_config_setting(call: &mut Call) -> Result<Outcome, Failure> {
    let category = call.argument(0) as u16;
    let key = call.argument(1) as u16;
    let buffer = call.argument_u32(2);
    let size = call.argument(3) as u16 as usize;
    let needed_out = call.argument_u32(4);
    let Some(value) = xconfig::setting(category, key, call.kernel.language.0) else {
        return Err(Failure::Unsupported(format!(
            "XConfig category {category:#x} key {key:#x}"
        )));
    };
    if needed_out != 0 {
        call.memory.write_u16(needed_out, value.len() as u16)?;
    }
    if buffer == 0 || size < value.len() {
        return Ok(Outcome::Return(status::BUFFER_TOO_SMALL as u64));
    }
    call.memory.write_bytes(buffer, &value)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}
