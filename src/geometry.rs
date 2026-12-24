//! Native Cartesian geometry for open space and rectangular periodic boxes.
//! Inputs and outputs use one coordinate unit. No wrapping changes stored positions.

use std::{error, fmt};

/// A spatial input or a required binary64 result is outside its domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GeometryError {
    /// A position must have at least one component.
    EmptySpace,
    /// A box length is nonpositive or nonfinite.
    InvalidPeriod,
    /// A supplied coordinate is nonfinite.
    InvalidPosition,
    /// A displacement component or distance exceeds the finite range.
    Overflow,
}

impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::EmptySpace => "expected at least one spatial dimension",
            Self::InvalidPeriod => "box lengths must be finite and positive",
            Self::InvalidPosition => "non-finite position",
            Self::Overflow => "spatial result exceeds the finite range",
        })
    }
}
impl error::Error for GeometryError {}

/// Euclidean space with open coordinates or a period for every Cartesian axis.
/// Points may be anywhere, including many periods outside the primary box.
/// The geometry carries no particle identity, neighbor list or connection history.
///
/// ```
/// use staged_math::CartesianSpace;
/// let open = CartesianSpace::<2>::open()?;
/// let cell = CartesianSpace::periodic([10.0, 8.0])?;
/// let (a, b) = ([9.5, 0.5], [0.5, 7.5]);
/// assert_eq!(open.displacement(a, b)?, [-9.0, 7.0]);
/// assert_eq!(cell.displacement(a, b)?, [1.0, -1.0]);
/// # Ok::<(), staged_math::GeometryError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartesianSpace<const D: usize> {
    /// Construction validates every period once. Open axes have no clipping bounds.
    periods: Option<[f64; D]>,
}

impl<const D: usize> CartesianSpace<D> {
    /// Unbounded space of positive dimension.
    pub fn open() -> Result<Self, GeometryError> {
        if D == 0 {
            return Err(GeometryError::EmptySpace);
        }
        Ok(Self { periods: None })
    }

    /// An axis-aligned periodic box with finite, positive side lengths.
    pub fn periodic(lengths: [f64; D]) -> Result<Self, GeometryError> {
        if D == 0 {
            return Err(GeometryError::EmptySpace);
        }
        if lengths.iter().any(|&l| !l.is_finite() || l <= 0.0) {
            return Err(GeometryError::InvalidPeriod);
        }
        Ok(Self {
            periods: Some(lengths),
        })
    }

    /// Vector from the first position to the second. In a periodic box use
    /// the nearest image independently on each axis. At exactly half a period,
    /// retain the direction between representatives in (-L/2, L/2].
    #[inline]
    pub fn displacement(&self, from: [f64; D], to: [f64; D]) -> Result<[f64; D], GeometryError> {
        let mut result = [0.0; D];
        for i in 0..D {
            if !from[i].is_finite() || !to[i].is_finite() {
                return Err(GeometryError::InvalidPosition);
            }
            result[i] = match &self.periods {
                None => to[i] - from[i],
                Some(lengths) => nearest(from[i], to[i], lengths[i]),
            };
            if !result[i].is_finite() {
                return Err(GeometryError::Overflow);
            }
        }
        Ok(result)
    }

    /// Euclidean norm in component order. Combining lengths with hypot avoids
    /// overflowing or underflowing an intermediate squared component.
    #[inline]
    pub fn distance(&self, from: [f64; D], to: [f64; D]) -> Result<f64, GeometryError> {
        let length = self
            .displacement(from, to)?
            .into_iter()
            .fold(0.0, f64::hypot);
        if length.is_finite() {
            Ok(length)
        } else {
            Err(GeometryError::Overflow)
        }
    }
}

/// Reduce before subtraction so even opposite extreme coordinates are valid.
/// Centering also keeps a small negative offset from rounding up to one period.
#[inline]
fn centered(x: f64, period: f64) -> f64 {
    let r = if x.abs() < period { x } else { x % period };
    let other = period - r.abs();
    if r > other {
        r - period
    } else if r <= -other {
        r + period
    } else {
        r
    }
}

/// Preserve the low part of a near-period difference across the seam. When
/// the rounded magnitude is exactly half a period, the low part also tells
/// which side of the tie the exact displacement occupies.
#[inline]
fn nearest(from: f64, to: f64, period: f64) -> f64 {
    let a = centered(from, period);
    let b = centered(to, period);
    if a == b {
        return 0.0;
    }
    let delta = b - a;
    let other = period - delta.abs();
    if delta.abs() < other {
        return delta;
    }
    // FastTwoSum residual of b + (-a), with the larger magnitude first.
    let residual = if b.abs() >= a.abs() {
        -a - (delta - b)
    } else {
        b - (delta + a)
    };
    if delta.abs() == other
        && (residual == 0.0 || residual.is_sign_negative() != delta.is_sign_negative())
    {
        return delta;
    }
    (delta - period.copysign(delta)) + residual
}
