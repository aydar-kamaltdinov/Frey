// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Abstract execution of one taken loop. Only recognize a first-match search
//! when the data flow proves two bounds, an all-lanes predicate, a hit exit
//! and independent induction variables. Unknown operations reject the plan.

use super::index::STRIDE;
use crate::isa::{fields::*, Decoder};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pattern {
    pub(super) pointer: usize,
    pub(super) index: usize,
    pub(super) increment: u32,
    pub(super) limit: usize,
    pub(super) lo: usize,
    pub(super) hi: usize,
    pub(super) point: usize,
    pub(super) control: usize,
    pub(super) zero: usize,
    pub(super) length: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scalar {
    Input,
    Constant(i64),
    Summary,
    Extracted,
    Advanced(u32),
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Vector {
    Input,
    Lower,
    Upper,
    Above(usize),
    Below(usize),
    Bounds,
    Test,
}

impl Pattern {
    pub(super) fn decode(words: &[u32], decoder: &Decoder) -> Option<Self> {
        use Scalar::{Advanced, Constant, Extracted, Summary};
        use Vector::{Above, Below, Bounds, Lower, Test, Upper};
        let mut g = [Scalar::Input; 32];
        let mut v = [Vector::Input; 128];
        let (mut pointer, mut point, mut control, mut zero) = (None, None, None, None);
        let (mut lo, mut hi, mut index, mut limit) = (None, None, None, None);
        let (mut tested, mut hit_exit, mut back) = (false, false, false);
        for (i, &w) in words.iter().enumerate() {
            let name = decoder.decode(w)?.opcode.mnemonic;
            let (d, a, b) = (rt(w), ra(w), rb(w));
            let (vd, va, vb, vc) = if name.ends_with("128") || name.ends_with("128.") {
                (
                    vd128(w) as usize,
                    va128(w) as usize,
                    vb128(w) as usize,
                    field(w, 6, 3) as usize,
                )
            } else {
                (d, a, b, rc(w))
            };
            match name {
                "ori" if d == a && uimm16(w) == 0 => {}
                "addi" if a == 0 && g[d] == Scalar::Input => g[d] = Constant(simm16(w)),
                "addi" if hit_exit && d == a && simm16(w) > 0 && g[d] == Scalar::Input => {
                    g[d] = Advanced(simm16(w) as u32);
                }
                "lvx" | "lvx128" if v[vd] == Vector::Input && !tested => {
                    let (base, delta) = if a == 0 {
                        (b, 0)
                    } else if let Constant(n) = g[b] {
                        (a, n)
                    } else if let Constant(n) = g[a] {
                        (b, n)
                    } else {
                        return None;
                    };
                    if base == 0 || g[base] != Scalar::Input || *pointer.get_or_insert(base) != base
                    {
                        return None;
                    }
                    v[vd] = match delta {
                        0 if lo.is_none() => {
                            lo = Some(vd);
                            Lower
                        }
                        16 if lo.is_some() && hi.is_none() => {
                            hi = Some(vd);
                            Upper
                        }
                        _ => return None,
                    };
                }
                "vsubfp" | "vsubfp128" => {
                    v[vd] = match (v[va], v[vb]) {
                        (Vector::Input, Lower) if vd == vb => Above(va),
                        (Upper, Vector::Input) if vd == va => Below(vb),
                        _ => return None,
                    };
                }
                "vperm" | "vperm128" if vd == va => {
                    let (Above(p), Below(q)) = (v[va], v[vb]) else {
                        return None;
                    };
                    if p != q {
                        return None;
                    }
                    point = Some(p);
                    control = Some(vc);
                    v[vd] = Bounds;
                }
                "vcmpgtfp128." | "vcmpgtfp"
                    if vd == va && v[va] == Bounds && (name.ends_with('.') || bit21(w)) =>
                {
                    zero = Some(vb);
                    v[vd] = Test;
                    tested = true;
                }
                "mfocrf"
                    if tested
                        && !hit_exit
                        && field(w, 12, 8) == 2
                        && matches!(g[d], Scalar::Input | Constant(_)) =>
                {
                    g[d] = Summary
                }
                // CR6.LT means all true. The scratch must be overwritten by the
                // extracted bit, since CR6.EQ can differ between failed tests.
                "rlwinm"
                    if d == a
                        && g[d] == Summary
                        && (sh5(w), mb5(w), me5(w), bit31(w)) == (25, 31, 31, true) =>
                {
                    g[d] = Extracted
                }
                "cmpl"
                    if hit_exit
                        && crfd(w) == 6
                        && field(w, 21, 2) == 0
                        && index.is_none()
                        && matches!(g[a], Advanced(_)) =>
                {
                    index = Some(a);
                    limit = Some(b);
                }
                "bc" if !bit30(w) && !bit31(w) => {
                    let target = (i as i64) * 4 + bd(w);
                    if !hit_exit
                        && tested
                        && target >= words.len() as i64 * 4
                        && ((bo(w), bi(w)) == (12, 24)
                            || ((bo(w), bi(w)) == (4, 2) && g.contains(&Extracted)))
                    {
                        hit_exit = true;
                    } else if index.is_some()
                        && (bo(w), bi(w)) == (12, 24)
                        && target == 0
                        && i + 1 == words.len()
                    {
                        back = true;
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        let (pointer, index, limit) = (pointer?, index?, limit?);
        let (point, control, zero) = (point?, control?, zero?);
        let Advanced(increment) = g[index] else {
            return None;
        };
        if !back
            || index == pointer
            || g[limit] != Scalar::Input
            || g[pointer] != Advanced(STRIDE as u32)
            || g.iter().enumerate().any(|(r, &x)| {
                x == Summary || matches!(x, Advanced(_)) && r != index && r != pointer
            })
            || [point, control, zero]
                .iter()
                .any(|&r| v[r] != Vector::Input)
        {
            return None;
        }
        Some(Self {
            pointer,
            index,
            increment,
            limit,
            lo: lo?,
            hi: hi?,
            point,
            control,
            zero,
            length: words.len(),
        })
    }
}

#[cfg(test)]
pub(crate) const LEN: usize = 14;
#[cfg(test)]
pub(crate) fn example() -> [u32; LEN] {
    let op = |name| {
        crate::isa::table::all()
            .find(|r| r.mnemonic == name)
            .unwrap()
            .value
    };
    let abc = |name, d: u32, a: u32, b: u32| op(name) | d << 21 | a << 16 | b << 11;
    let addi = |d, a, imm: u32| abc("addi", d, a, 0) | imm;
    let bc = |cond, flag, delta: i16| abc("bc", cond, flag, 0) | u32::from(delta as u16);
    let (tmp, ptr, idx, end) = (11, 12, 14, 15);
    let (lo, hi, point, zero, mask) = (16, 17, 18, 19, 3u32);
    [
        addi(tmp, 0, 16),
        abc("lvx128", lo, 0, ptr),
        abc("vsubfp128", lo, point, lo),
        abc("lvx128", hi, ptr, tmp),
        abc("vsubfp128", hi, hi, point),
        abc("vperm128", lo, lo, hi) | mask << 6,
        abc("vcmpgtfp128.", lo, lo, zero),
        op("mfocrf") | tmp << 21 | 2 << 12,
        abc("rlwinm", tmp, tmp, 25) | 31 << 6 | 31 << 1 | 1,
        bc(4, 2, 64 - 9 * 4),
        addi(idx, idx, 2),
        addi(ptr, ptr, 32),
        abc("cmpl", 6 << 2, idx, end),
        bc(12, 24, -((LEN as i16 - 1) * 4)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binds_operands_and_rejects_unsafe_variants() {
        let decoder = Decoder::new();
        let decode = |w: [u32; LEN]| Pattern::decode(&w, &decoder);
        let p = decode(example()).unwrap();
        assert_eq!((p.pointer, p.index, p.limit), (12, 14, 15));
        assert_eq!((p.point, p.control, p.zero), (18, 3, 19));
        for (slot, bits) in [
            (0, 1),
            (1, 1 << 16),
            (2, 4),
            (3, 1 << 11),
            (4, 1),
            (5, 1 << 16),
            (6, 64),
            (7, 1 << 12),
            (8, 1),
            (9, 1),
            (9, 2),
            (9, 1 << 22),
            (11, 16),
            (12, 1 << 21),
            (13, 4),
            (13, 1),
            (13, 2),
            (12, 1 << 11), // limit aliases index
        ] {
            let mut words = example();
            words[slot] ^= bits;
            assert!(decode(words).is_none(), "slot {slot}, mask {bits:#x}");
        }
    }
}
