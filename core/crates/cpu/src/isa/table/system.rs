// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Special registers, cache, synchronization and privileged instructions.
//! Sources: Book I (mfspr/mtspr/mfcr/mtcrf), Book II (cache, sync, mftb), Book III (MSR, SLB,
//! TLB, rfid). Games run in user mode; privileged rows are listed so code scans recognise them.

use super::row;
use crate::isa::encoding::*;
use crate::isa::Group::{Cache, SpecialRegister, Synchronization, System};
use crate::isa::Opcode;
use crate::isa::Operand::*;
use crate::isa::Source::{PowerPcBook1, PowerPcBook2, PowerPcBook3, Unconfirmed};

/// mtocrf / mfocrf: bit 11 (IBM) set selects the one-field form
const ONE_FIELD: u32 = 1 << 20;
/// dcbz with L = 1 (bit 10 IBM): zero a 128-byte line, Xenon's cache line size
const DCBZ_L: u32 = 1 << 21;

pub const TABLE: &[Opcode] = &[
    row("sc", sc(17), &[], System, PowerPcBook1),
    // Special registers
    row(
        "mfspr",
        xfx(31, 339),
        &[Rt, Spr],
        SpecialRegister,
        PowerPcBook1,
    ),
    row(
        "mtspr",
        xfx(31, 467),
        &[Spr, Rs],
        SpecialRegister,
        PowerPcBook1,
    ),
    row(
        "mftb",
        xfx(31, 371),
        &[Rt, Tbr],
        SpecialRegister,
        PowerPcBook2,
    ),
    row(
        "mfocrf",
        pin(xfx(31, 19), ONE_FIELD, ONE_FIELD),
        &[Rt, Crm],
        SpecialRegister,
        PowerPcBook1,
    ),
    row(
        "mfcr",
        pin(xfx(31, 19), 0, ONE_FIELD),
        &[Rt],
        SpecialRegister,
        PowerPcBook1,
    ),
    row(
        "mtocrf",
        pin(xfx(31, 144), ONE_FIELD, ONE_FIELD),
        &[Crm, Rs],
        SpecialRegister,
        PowerPcBook1,
    ),
    row(
        "mtcrf",
        pin(xfx(31, 144), 0, ONE_FIELD),
        &[Crm, Rs],
        SpecialRegister,
        PowerPcBook1,
    ),
    row("mcrxr", x(31, 512), &[Crfd], SpecialRegister, PowerPcBook1),
    // Cache management
    row("dcbf", x(31, 86), &[Ra0, Rb], Cache, PowerPcBook2),
    row("dcbst", x(31, 54), &[Ra0, Rb], Cache, PowerPcBook2),
    row("dcbt", x(31, 278), &[Ra0, Rb], Cache, PowerPcBook2),
    row("dcbtst", x(31, 246), &[Ra0, Rb], Cache, PowerPcBook2),
    row(
        "dcbz128",
        pin(x(31, 1014), DCBZ_L, DCBZ_L),
        &[Ra0, Rb],
        Cache,
        Unconfirmed,
    ),
    row(
        "dcbz",
        pin(x(31, 1014), 0, DCBZ_L),
        &[Ra0, Rb],
        Cache,
        PowerPcBook2,
    ),
    row("icbi", x(31, 982), &[Ra0, Rb], Cache, PowerPcBook2),
    row("dcbi", x(31, 470), &[Ra0, Rb], Cache, PowerPcBook3),
    // Synchronization (sync L: 0 sync, 1 lwsync, 2 ptesync)
    row("sync", x(31, 598), &[SyncL], Synchronization, PowerPcBook2),
    row("eieio", x(31, 854), &[], Synchronization, PowerPcBook2),
    row("isync", xl(19, 150), &[], Synchronization, PowerPcBook2),
    // Privileged
    row("mfmsr", x(31, 83), &[Rt], System, PowerPcBook3),
    row("mtmsr", x(31, 146), &[Rs, MsrL], System, PowerPcBook3),
    row("mtmsrd", x(31, 178), &[Rs, MsrL], System, PowerPcBook3),
    row("rfid", xl(19, 18), &[], System, PowerPcBook3),
    row("tlbie", x(31, 306), &[Rb, L], System, PowerPcBook3),
    row("tlbiel", x(31, 274), &[Rb, L], System, PowerPcBook3),
    row("tlbsync", x(31, 566), &[], System, PowerPcBook3),
    row("slbie", x(31, 434), &[Rb], System, PowerPcBook3),
    row("slbia", x(31, 498), &[], System, PowerPcBook3),
    row("slbmte", x(31, 402), &[Rs, Rb], System, PowerPcBook3),
    row("slbmfev", x(31, 851), &[Rt, Rb], System, PowerPcBook3),
    row("slbmfee", x(31, 915), &[Rt, Rb], System, PowerPcBook3),
];
