//! Binary64 Cartesian distance, revision 1. The norm is an ordered fold
//! of correctly rounded two-input lengths. Keep distance.cu in lockstep.

/// Include this identifier in the numerical contract of saved experiments
/// whose observations or state changes depend on geometric cutoffs.
pub const DISTANCE_VERSION: &str = "cartesian-distance-v1";

const UNIT: u64 = 1 << 52;
const ONE: u64 = 1023 * UNIT;

/// Magnitude in units of the larger component's binary exponent. The
/// subtraction for subnormals removes the implicit bit exactly.
#[inline]
fn scaled(bits: u64, gap: u64) -> f64 {
    let base = ONE - gap * UNIT;
    let value = f64::from_bits(base | (bits & (UNIT - 1)));
    if bits < UNIT {
        value - f64::from_bits(base)
    } else {
        value
    }
}

/// Twice the integer significand, with subnormals on the minimum normal grid.
#[inline]
fn twice(bits: u64) -> u128 {
    u128::from(2 * ((bits & (UNIT - 1)) | if bits < UNIT { 0 } else { UNIT }))
}

/// Return true when rounding puts the result strictly above grid index i.
/// The spacing doubles at 2, including when the last finite value rounds up.
#[inline]
fn above(i: u64, squared: u128, tail: bool) -> bool {
    let midpoint = u128::from(if i < 2 * UNIT {
        2 * i + 1
    } else {
        4 * (i - UNIT) + 2
    });
    let boundary = midpoint * midpoint;
    squared > boundary || (squared == boundary && (tail || i & 1 != 0))
}

/// Inputs are finite components or a previous nonnegative overflow.
#[inline]
fn combine(a: f64, b: f64) -> f64 {
    let (a, b) = (a.abs().to_bits(), b.abs().to_bits());
    let (x, y) = (a.max(b), a.min(b));
    if y == 0 || x == f64::INFINITY.to_bits() {
        return f64::from_bits(x);
    }
    let exponent = (x >> 52).max(1);
    let gap = exponent - (y >> 52).max(1);
    // In units of x's last place, y² < 2^52 <= x for this exponent gap.
    // It cannot reach the midpoint between x and its successor.
    if gap >= 27 {
        return f64::from_bits(x);
    }

    // Normalize before the estimate so even the smallest squared term is
    // normal. Encode the result on a grid starting at zero. Below one the
    // extra leading bit rounds directly onto the subnormal grid.
    let high = scaled(x, 0);
    let low = scaled(y, gap);
    let root = (high * high + low * low).sqrt();
    let mut i = if root < 1.0 {
        (1.0 + root).to_bits() - ONE
    } else {
        root.to_bits() - (ONE - UNIT)
    };

    // In half units of x's last place the squared midpoints are integers.
    // Keep the exact integer part (at most 109 bits) and a sticky bit for
    // the fractional part. Only a midpoint equality can need that bit.
    let (m, n) = (twice(x), twice(y));
    let small = n * n;
    let shift = 2 * gap;
    let aligned = small >> shift;
    let squared = m * m + aligned;
    let tail = small != aligned << shift;
    while above(i, squared, tail) {
        i += 1;
    }
    while i > 0 && !above(i - 1, squared, tail) {
        i -= 1;
    }
    f64::from_bits(((exponent - 1) * UNIT + i).min(f64::INFINITY.to_bits()))
}

/// All displacement components have already passed geometric validation.
#[inline]
pub(super) fn length<const D: usize>(delta: [f64; D]) -> f64 {
    delta.into_iter().fold(0.0, combine)
}
