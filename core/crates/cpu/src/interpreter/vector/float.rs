// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Vector single-precision operations (AltiVec PEM Rev. 3, chapter 6) and the VMX128 dot
//! products.
//!
//! Non-Java mode (VSCR[NJ]) flushes denormal inputs and results to zero, as the PEM specifies;
//! the system layer starts threads with NJ set (assumption until measured).
//! vrsqrtefp supplies a reduced-precision seed. Other estimates use host math.

use super::lanes::{floats, from_floats, from_words, words};
use super::Context;
use crate::vmx::RSQRT_ROUND_SHIFT;

impl Context {
    fn flush(&self, value: f32) -> f32 {
        if self.non_java && value.is_subnormal() {
            0.0f32.copysign(value)
        } else {
            value
        }
    }

    /// A result whose exact value (before rounding) is `exact`: in non-Java mode a zero of its
    /// sign when that is below the smallest normal, as the PEM detects underflow before
    /// rounding (3.2.4.6): a product just below 2^-126 that rounds up to it is zero there
    fn flush_result(&self, value: f32, exact: f64) -> f32 {
        if self.non_java && exact != 0.0 && exact.abs() < SMALLEST_NORMAL {
            0.0f32.copysign(exact as f32)
        } else {
            self.flush(value)
        }
    }

    /// The four elements of `value` as an instruction reads them (denormals flushed in
    /// non-Java mode: compares too, AltiVec PEM 3.2.1 "denormalized input operands are
    /// flushed ... before being used by the instruction")
    pub(super) fn flush_lanes(&self, value: u128) -> u128 {
        from_floats(floats(value).map(|element| self.flush(element)))
    }
}

/// The first NaN of `operands` in VMX order (vA, vB, vC), quieted: the result of any
/// operation with a NaN operand (AltiVec PEM 6.2: operand order decides, not which NaN is
/// signaling). Explicit, as host instructions order NaNs their own way (ARM: signaling
/// first, a multiply-add's addend first) and compilers commute operands.
fn first_nan(operands: &[f32]) -> Option<f32> {
    const QUIET: u32 = 0x0040_0000;
    operands
        .iter()
        .find(|value| value.is_nan())
        .map(|value| f32::from_bits(value.to_bits() | QUIET))
}

/// 2^-126, the smallest normal single: exact results below it underflow (`flush_result`)
const SMALLEST_NORMAL: f64 = f32::MIN_POSITIVE as f64;

/// The NaN an operation makes from non-NaN operands (inf * 0, inf - inf): ARM's default NaN,
/// fixed here so the result does not depend on the host
const DEFAULT_NAN: u32 = 0x7FC0_0000;

/// `operation` on x and y, or the first NaN of them quieted; a NaN the operation makes is
/// the default NaN. Explicit, as compilers commute `+` and `*` operands (which NaN wins).
fn ordered(x: f32, y: f32, operation: impl FnOnce() -> f32) -> f32 {
    if let Some(nan) = first_nan(&[x, y]) {
        return nan;
    }
    let value = operation();
    if value.is_nan() {
        f32::from_bits(DEFAULT_NAN)
    } else {
        value
    }
}

/// `f` of each pair of elements (flushed), the result flushed by its exact value `exact`
/// (`flush_result`)
fn map2(
    a: u128,
    b: u128,
    context: &Context,
    f: impl Fn(f32, f32) -> f32,
    exact: impl Fn(f32, f32) -> f64,
) -> u128 {
    let (a, b) = (floats(a), floats(b));
    from_floats(std::array::from_fn(|i| {
        if let Some(nan) = first_nan(&[a[i], b[i]]) {
            return nan;
        }
        let (x, y) = (context.flush(a[i]), context.flush(b[i]));
        context.flush_result(f(x, y), exact(x, y))
    }))
}

/// The exact value of an operation whose results below 2^-126 are exact (sums: every single
/// is a multiple of 2^-149, so a sum that small is one too; maximum, minimum, rounding):
/// the rounded result itself
fn as_rounded(f: impl Fn(f32, f32) -> f32) -> impl Fn(f32, f32) -> f64 {
    move |x, y| f64::from(f(x, y))
}

/// `f` of each element (flushed), the result flushed by its exact value `exact`
fn map1(b: u128, context: &Context, f: impl Fn(f32) -> f32, exact: impl Fn(f32) -> f64) -> u128 {
    let b = floats(b);
    from_floats(std::array::from_fn(|i| {
        let x = context.flush(b[i]);
        context.flush_result(f(x), exact(x))
    }))
}

pub fn add(a: u128, b: u128, context: &mut Context) -> u128 {
    map2(a, b, context, |x, y| x + y, as_rounded(|x, y| x + y))
}

pub fn subtract(a: u128, b: u128, context: &mut Context) -> u128 {
    map2(a, b, context, |x, y| x - y, as_rounded(|x, y| x - y))
}

pub fn multiply(a: u128, b: u128, context: &mut Context) -> u128 {
    // A product of singles is exact in f64
    map2(
        a,
        b,
        context,
        |x, y| x * y,
        |x, y| f64::from(x) * f64::from(y),
    )
}

/// The PEM's max/min: NaN operands propagate (handled by `map2`) and signed zeros obey
/// vmaxfp(+0.0, -0.0) = +0.0, vminfp(+0.0, -0.0) = -0.0 (AltiVec PEM Rev. 3, chapter 6).
pub fn maximum(a: u128, b: u128, context: &mut Context) -> u128 {
    map2(a, b, context, larger, as_rounded(larger))
}

pub fn minimum(a: u128, b: u128, context: &mut Context) -> u128 {
    map2(a, b, context, smaller, as_rounded(smaller))
}

fn larger(x: f32, y: f32) -> f32 {
    if x == 0.0 && y == 0.0 {
        f32::from_bits(x.to_bits() & y.to_bits())
    } else if x > y {
        x
    } else {
        y
    }
}

fn smaller(x: f32, y: f32) -> f32 {
    if x == 0.0 && y == 0.0 {
        f32::from_bits(x.to_bits() | y.to_bits())
    } else if x < y {
        x
    } else {
        y
    }
}

/// `a * c + b` with a single rounding
pub fn multiply_add(a: u128, c: u128, b: u128, context: &Context) -> u128 {
    let (a, c, b) = (floats(a), floats(c), floats(b));
    from_floats(std::array::from_fn(|i| {
        if let Some(nan) = first_nan(&[a[i], b[i], c[i]]) {
            return nan;
        }
        let (x, y, z) = (
            context.flush(a[i]),
            context.flush(c[i]),
            context.flush(b[i]),
        );
        // The exact value in f64 (the product is exact there; the sum rounds only at f64
        // precision, which decides underflow differently only within 2^-53 of 2^-126)
        let exact = f64::from(x).mul_add(f64::from(y), f64::from(z));
        context.flush_result(x.mul_add(y, z), exact)
    }))
}

/// `-(a * c - b)` with a single rounding, then negated: an exact zero difference gives -0
/// (AltiVec PEM: vD = -RndToNearFP32(vA * vC - vB))
pub fn negative_multiply_subtract(a: u128, c: u128, b: u128, context: &Context) -> u128 {
    let (a, c, b) = (floats(a), floats(c), floats(b));
    from_floats(std::array::from_fn(|i| {
        if let Some(nan) = first_nan(&[a[i], b[i], c[i]]) {
            return nan;
        }
        let (x, y, z) = (
            context.flush(a[i]),
            context.flush(c[i]),
            context.flush(b[i]),
        );
        let difference = x.mul_add(y, -z);
        // As `multiply_add`'s
        let exact = -f64::from(x).mul_add(f64::from(y), -f64::from(z));
        // The negation stays a step of its own: the compiler folds `-fma(a, c, -b)` into one
        // AArch64 FNMADD, `-(a * c) + b`, which rounds an exact zero to +0
        context.flush_result(-std::hint::black_box(difference), exact)
    }))
}

pub fn reciprocal_estimate(b: u128, context: &mut Context) -> u128 {
    // The exact quotient in f64 (below 2^-126 exactly when |x| > 2^126)
    map1(b, context, |x| 1.0 / x, |x| 1.0 / f64::from(x))
}

pub fn reciprocal_square_root_estimate(b: u128, context: &mut Context) -> u128 {
    const UNIT: u32 = 1 << RSQRT_ROUND_SHIFT;
    // A finite nonzero result is always normal. Preserve quieted NaN payloads.
    from_floats(floats(b).map(|x| {
        let seed = 1.0 / context.flush(x).sqrt();
        if seed.is_nan() {
            return seed;
        }
        f32::from_bits((seed.to_bits() + UNIT / 2) & !(UNIT - 1))
    }))
}

pub fn exp2_estimate(b: u128, context: &mut Context) -> u128 {
    map1(b, context, f32::exp2, |x| f64::from(x).exp2())
}

pub fn log2_estimate(b: u128, context: &mut Context) -> u128 {
    // Never below 2^-126 but zero: log2 of the singles next to 1 is near 2^-23
    map1(b, context, f32::log2, |x| f64::from(x.log2()))
}

pub fn round_nearest(b: u128, context: &mut Context) -> u128 {
    map1(b, context, f32::round_ties_even, |x| {
        f64::from(f32::round_ties_even(x))
    })
}

pub fn round_zero(b: u128, context: &mut Context) -> u128 {
    map1(b, context, f32::trunc, |x| f64::from(f32::trunc(x)))
}

pub fn round_positive(b: u128, context: &mut Context) -> u128 {
    map1(b, context, f32::ceil, |x| f64::from(f32::ceil(x)))
}

pub fn round_negative(b: u128, context: &mut Context) -> u128 {
    map1(b, context, f32::floor, |x| f64::from(f32::floor(x)))
}

/// Integer words to floats, divided by 2^scale (vcfsx/vcfux and the VMX128 forms)
pub fn from_signed(b: u128, scale: i32, context: &Context) -> u128 {
    from_floats(words(b).map(|w| context.flush((w as i32 as f64 / 2f64.powi(scale)) as f32)))
}

pub fn from_unsigned(b: u128, scale: i32, context: &Context) -> u128 {
    from_floats(words(b).map(|w| context.flush((w as f64 / 2f64.powi(scale)) as f32)))
}

/// Floats times 2^scale to integer words, truncating and saturating (vctsxs/vctuxs)
pub fn to_signed(b: u128, scale: i32, context: &mut Context) -> u128 {
    from_words(floats(b).map(|f| {
        let f = context.flush(f);
        let value = (f as f64 * 2f64.powi(scale)).trunc();
        if f.is_nan() {
            context.saturated = true;
            0
        } else if value > i32::MAX as f64 || value < i32::MIN as f64 {
            context.saturated = true;
            value.clamp(i32::MIN as f64, i32::MAX as f64) as i32 as u32
        } else {
            value as i32 as u32
        }
    }))
}

pub fn to_unsigned(b: u128, scale: i32, context: &mut Context) -> u128 {
    from_words(floats(b).map(|f| {
        let f = context.flush(f);
        let value = (f as f64 * 2f64.powi(scale)).trunc();
        if f.is_nan() {
            context.saturated = true;
            0
        } else if value > u32::MAX as f64 || value < 0.0 {
            context.saturated = true;
            value.clamp(0.0, u32::MAX as f64) as u32
        } else {
            value as u32
        }
    }))
}

/// vmsum3fp128: dot product of elements 0-2, in every element
pub fn dot3(a: u128, b: u128, context: &mut Context) -> u128 {
    dot(a, b, 3, context)
}

/// Products of the first `count` elements (flushed factors) summed with one rounding, the sum
/// flushed, in every element. Games build object-to-clip matrices with these dot products from
/// terms of hundreds that cancel down to a few units (Fable II's poster on a wall: world
/// coordinates near 180, depth rows near 5). Rounding each product and each partial sum leaves
/// an error of the hundreds' last bit, 1.5e-5, in the depth constants: 0.75 mm of depth at
/// 5 m, more than the poster's gap to the wall, so it fell behind the wall in some frames
/// while the camera moved. One rounding leaves the result's own last bit (5e-7); the title
/// shows no such flicker on the console. Exact products and their sum in f64 (exact but for
/// 2^-53 of the largest term), then one rounding to single: it can differ from one exact
/// rounding only when the f64 sum lies within 2^-53 of a single rounding boundary.
/// A non-finite product or sum keeps the stepwise result and its NaN rules (`ordered` at each
/// step, `overflow_as_nan`).
fn dot(a: u128, b: u128, count: usize, context: &Context) -> u128 {
    let (a, b) = (floats(a), floats(b));
    let product = |i: usize| {
        let (x, y) = (context.flush(a[i]), context.flush(b[i]));
        ordered(x, y, || overflow_as_nan(x, y, x * y))
    };
    let mut sum = product(0);
    for i in 1..count {
        let term = product(i);
        sum = ordered(sum, term, || sum + term);
    }
    if sum.is_finite() {
        let exact: f64 = (0..count)
            .map(|i| context.flush(a[i]) as f64 * context.flush(b[i]) as f64)
            .sum();
        return from_floats([context.flush_result(exact as f32, exact); 4]);
    }
    from_floats([context.flush(sum); 4])
}

/// A product of the dot products: finite factors whose product overflows give a NaN, not an
/// infinity. Derived from Forza Horizon 2's closest-points search (82ECD9E8): it starts with
/// the closest point at -FLT_MAX in every element and the last squared distance at FLT_MAX,
/// then stops when `epsilon * last >= last - vmsum3fp128(point, point)`. With an infinite dot
/// product that is true at once (`last - inf = -inf`) and no body ever touches another; the
/// search only runs on if the comparison is unordered, a NaN. Unconfirmed on hardware: what
/// infinite factors and a sum of finite products that overflows give (IEEE here).
fn overflow_as_nan(x: f32, y: f32, product: f32) -> f32 {
    if product.is_infinite() && x.is_finite() && y.is_finite() {
        f32::from_bits(DEFAULT_NAN)
    } else {
        product
    }
}

/// vmsum4fp128: dot product of all four elements, in every element
pub fn dot4(a: u128, b: u128, context: &mut Context) -> u128 {
    dot(a, b, 4, context)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reciprocal_root_estimates_meet_the_altivec_error_bound() {
        let mut context = Context::default();
        for exponent in 0..255 {
            for fraction in [1, 0x123456, 0x400000, 0x7fffff] {
                let x = f32::from_bits(exponent << 23 | fraction);
                let estimate = reciprocal_square_root_estimate(from_floats([x; 4]), &mut context);
                let relative_error = f64::from(floats(estimate)[0]) * f64::from(x).sqrt() - 1.0;
                assert!(
                    relative_error.abs() <= 1.0 / 4096.0,
                    "{x}: {relative_error}"
                );
            }
        }
    }

    #[test]
    fn reciprocal_root_keeps_special_values_and_flushes_inputs_in_non_java_mode() {
        let mut context = Context::default();
        let input = from_floats([0.0, -0.0, f32::INFINITY, -1.0]);
        let result = floats(reciprocal_square_root_estimate(input, &mut context));
        assert_eq!(result[..3], [f32::INFINITY, f32::NEG_INFINITY, 0.0]);
        assert!(result[3].is_nan());
        context.non_java = true;
        let input = from_words([1, 0x80000001, 0x7fc00123, 0x7f800123]);
        let result = words(reciprocal_square_root_estimate(input, &mut context));
        assert_eq!(result, [0x7f800000, 0xff800000, 0x7fc00123, 0x7fc00123]);
    }

    #[test]
    fn refined_direction_stays_in_the_acos_domain() {
        // A Newton step in single precision can round a full-precision seed
        // back to itself, leaving this direction's squared length above one.
        let mut c = Context::default();
        let direction = from_words([0xbf1cee34, 0, 0xbf4a424c, 0]);
        let length2 = dot4(direction, direction, &mut c);
        let seed = reciprocal_square_root_estimate(length2, &mut c);
        let half = from_floats([0.5; 4]);
        let half_length2 = multiply(length2, half, &mut c);
        let square = multiply(seed, seed, &mut c);
        let correction = negative_multiply_subtract(half_length2, square, half, &c);
        let scale = multiply_add(seed, correction, seed, &c);
        let unit = multiply(direction, scale, &mut c);
        let cosine = floats(dot4(unit, unit, &mut c))[0];
        assert!((1.0 - f32::EPSILON..=1.0).contains(&cosine));
    }

    /// vnmsubfp negates the rounded difference: an exact zero difference gives -0, also when a
    /// flushed denormal made it (Far Cry 3's values: -1.97e16 × -0 - denormal)
    #[test]
    fn negative_multiply_subtract_negates_an_exact_zero_difference() {
        let context = Context {
            non_java: true,
            ..Context::default()
        };
        let a = f32::from_bits(0xDA8C_194A);
        let value = floats(negative_multiply_subtract(
            from_floats([a, 2.0, 1.0, 3.0]),
            from_floats([-0.0, 3.0, 1.0, 2.0]),
            from_floats([f32::from_bits(0x007F_FFFF), 6.0, 1.0, 1.0]),
            &context,
        ));
        assert_eq!(
            value.map(f32::to_bits),
            [0x8000_0000, 0x8000_0000, 0x8000_0000, (-5.0f32).to_bits()]
        );
    }

    #[test]
    fn non_java_mode_flushes_denormals() {
        let context = Context {
            non_java: true,
            ..Context::default()
        };
        let tiny = f32::from_bits(1);
        let value = floats(multiply_add(
            from_floats([tiny; 4]),
            from_floats([1.0; 4]),
            0,
            &context,
        ));
        assert_eq!(value[0], 0.0);
    }

    #[test]
    fn dot_products_fill_every_element() {
        let mut context = Context::default();
        let a = from_floats([1.0, 2.0, 3.0, 4.0]);
        assert_eq!(floats(dot3(a, a, &mut context)), [14.0; 4]);
        assert_eq!(floats(dot4(a, a, &mut context)), [30.0; 4]);
    }

    #[test]
    fn dot_products_round_once() {
        let mut context = Context::default();
        // Terms near 180 cancelling to a few units: one rounding of the exact sum
        let x = [181.234_57f32, -0.731_2, 0.682_1, 1.0];
        let y = [0.999_731f32, 247.913_2, 263.418_9, -178.901_3];
        let exact: f64 = (0..4).map(|i| x[i] as f64 * y[i] as f64).sum();
        let stepwise = (1..4).fold(x[0] * y[0], |sum, i| sum + x[i] * y[i]);
        assert_ne!(stepwise, exact as f32, "the case must show the difference");
        let (a, b) = (from_floats(x), from_floats(y));
        assert_eq!(floats(dot4(a, b, &mut context)), [exact as f32; 4]);
        let exact3: f64 = (0..3).map(|i| x[i] as f64 * y[i] as f64).sum();
        assert_eq!(floats(dot3(a, b, &mut context)), [exact3 as f32; 4]);
    }

    #[test]
    fn dot_product_overflow_is_unordered() {
        let mut context = Context::default();
        let far = from_floats([-f32::MAX; 4]);
        assert!(floats(dot3(far, far, &mut context))[0].is_nan());
        // Infinite factors and ordinary values keep their IEEE results
        let infinite = from_floats([f32::INFINITY, 1.0, 1.0, 1.0]);
        assert_eq!(
            floats(dot3(infinite, infinite, &mut context))[0],
            f32::INFINITY
        );
        let big = from_floats([1e19, 0.0, 0.0, 0.0]);
        assert_eq!(floats(dot3(big, big, &mut context))[0], 1e19f32 * 1e19f32);
    }

    #[test]
    fn conversion_saturates() {
        let mut context = Context::default();
        let value = words(to_signed(
            from_floats([1e20, -1.5, 2.5, 0.0]),
            0,
            &mut context,
        ));
        assert_eq!(value[0], i32::MAX as u32);
        assert_eq!(value[1] as i32, -1);
        assert!(context.saturated);
    }
}
