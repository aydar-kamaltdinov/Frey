// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! VMX arithmetic shared by the interpreter and the JIT. Both must supply
//! the same estimate before guest code refines it.

/// IEEE 754 binary32 stores 23 fraction bits. The leading bit is implicit.
const SINGLE_FRACTION_BITS: u32 = 23;

/// AltiVec PIM, vec_rsqrte permits relative error up to 2^-12 (1/4096).
/// We keep 12 fraction bits so rounding costs at most 2^-13, leaving room
/// for host sqrt and division. The exact Xenon estimate table is unknown.
const RSQRT_ESTIMATE_FRACTION_BITS: u32 = 12;

/// Low fraction bits discarded when rounding a reciprocal square root estimate.
pub(crate) const RSQRT_ROUND_SHIFT: u32 = SINGLE_FRACTION_BITS - RSQRT_ESTIMATE_FRACTION_BITS;
