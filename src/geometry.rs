//! Native Cartesian geometry for open space and rectangular periodic boxes.
//! Inputs and outputs use one coordinate unit. No wrapping changes stored positions.

use crate::{IntoDomain, Real};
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
    /// An open space has no translated images.
    NonzeroOpenImage,
    /// A required image count cannot be represented exactly.
    ImageRange,
    /// A displacement component or distance exceeds the finite range.
    Overflow,
}

impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::EmptySpace => "expected at least one spatial dimension",
            Self::InvalidPeriod => "box lengths must be finite and positive",
            Self::InvalidPosition => "non-finite position",
            Self::NonzeroOpenImage => "nonzero image in open space",
            Self::ImageRange => "image count outside the exact representation range",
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
pub struct CoordinateSpace<const D: usize, R> {
    /// Construction validates every period once. Open axes have no clipping bounds.
    periods: Option<[R; D]>,
}

impl<const D: usize, R: Coordinate> CoordinateSpace<D, R> {
    /// Unbounded space of positive dimension.
    pub fn open() -> Result<Self, GeometryError> {
        if D == 0 {
            return Err(GeometryError::EmptySpace);
        }
        Ok(Self { periods: None })
    }

    /// An axis-aligned periodic box with finite, positive side lengths.
    pub fn periodic(lengths: [R; D]) -> Result<Self, GeometryError> {
        if D == 0 {
            return Err(GeometryError::EmptySpace);
        }
        if lengths.iter().any(|&l| !l.is_finite() || l <= R::zero()) {
            return Err(GeometryError::InvalidPeriod);
        }
        Ok(Self {
            periods: Some(lengths),
        })
    }

    /// The validated side lengths in component order, or `None` for open space.
    /// Providers can bind this immutable declaration once during preparation.
    pub fn periods(&self) -> Option<&[R; D]> {
        self.periods.as_ref()
    }

    /// Project onto the index axis without modifying the point coordinates.
    pub(super) fn first_coordinate(&self, x: R) -> R {
        self.first_period()
            .map_or(x, |period| centered(x, period).0)
    }

    /// The native sweep uses the same first-axis period as the full metric.
    pub(super) fn first_period(&self) -> Option<R> {
        self.periods.as_ref().map(|periods| periods[0])
    }

    /// Vector from the first position to the second. In a periodic box use
    /// the nearest image independently on each axis. At exactly half a period,
    /// retain the direction between representatives in (-L/2, L/2].
    #[inline]
    pub fn displacement(&self, from: [R; D], to: [R; D]) -> Result<[R; D], GeometryError> {
        let mut result = [R::zero(); D];
        for i in 0..D {
            if !from[i].is_finite() || !to[i].is_finite() {
                return Err(GeometryError::InvalidPosition);
            }
            result[i] = match &self.periods {
                None => to[i] - from[i],
                Some(lengths) => nearest(from[i], to[i], lengths[i]).0,
            };
            if !result[i].is_finite() {
                return Err(GeometryError::Overflow);
            }
        }
        Ok(result)
    }

    /// Fold the displacement in component order under [crate::DISTANCE_VERSION].
    /// Binary64 uses the versioned distance contract. Binary32 folds native hypot.
    #[inline]
    pub fn distance(&self, from: [R; D], to: [R; D]) -> Result<R, GeometryError> {
        let length = R::length(self.displacement(from, to)?);
        if length.is_finite() {
            Ok(length)
        } else {
            Err(GeometryError::Overflow)
        }
    }
}

/// The original binary64 geometry, including exact winding-count operations.
pub type CartesianSpace<const D: usize> = CoordinateSpace<D, f64>;
/// Supported coordinate arithmetic.
pub trait Coordinate: num_traits::Float + std::fmt::Debug + Send + Sync + 'static {
    /// Norm of a displacement in this coordinate system.
    fn length<const D: usize>(delta: [Self; D]) -> Self;
    /// A deterministic total ordering for the spatial index.
    fn order(self, other: Self) -> std::cmp::Ordering;
}
impl Coordinate for f64 {
    fn length<const D: usize>(delta: [Self; D]) -> Self {
        crate::distance::length(delta)
    }
    fn order(self, other: Self) -> std::cmp::Ordering {
        self.total_cmp(&other)
    }
}
impl Coordinate for f32 {
    fn length<const D: usize>(delta: [Self; D]) -> Self {
        delta.into_iter().fold(0., Self::hypot)
    }
    fn order(self, other: Self) -> std::cmp::Ordering {
        self.total_cmp(&other)
    }
}
impl<const D: usize> CoordinateSpace<D, f64> {
    /// Signed whole periods to add to the second point to reach its nearest
    /// image. Uses the same tie rule as `displacement`. Open space returns zero.
    /// Explicit image tracking requires representable winding counts.
    pub fn nearest_image(&self, from: [f64; D], to: [f64; D]) -> Result<[i64; D], GeometryError> {
        let mut image = [0; D];
        for i in 0..D {
            if !from[i].is_finite() || !to[i].is_finite() {
                return Err(GeometryError::InvalidPosition);
            }
            if let Some(lengths) = &self.periods {
                let p = lengths[i];
                let local = nearest(from[i], to[i], p).1;
                let offset = i128::from(local) + i128::from(turns(from[i], p)?)
                    - i128::from(turns(to[i], p)?);
                image[i] = i64::try_from(offset).map_err(|_| GeometryError::ImageRange)?;
                image_scalar(image[i])?;
            }
        }
        Ok(image)
    }

    /// Return the candidate relative image after wrapping both endpoints.
    /// A positive crossing means one period was subtracted from a coordinate.
    /// The three terms are combined before checking the final count so equal
    /// crossings cancel even near the signed limits.
    pub fn image_after_crossings(
        &self,
        image: [i64; D],
        from_crossings: [i64; D],
        to_crossings: [i64; D],
    ) -> Result<[i64; D], GeometryError> {
        if self.periods.is_none()
            && (image != [0; D] || from_crossings != [0; D] || to_crossings != [0; D])
        {
            return Err(GeometryError::NonzeroOpenImage);
        }
        let mut updated = image;
        for i in 0..D {
            image_scalar(image[i])?;
            let offset =
                i128::from(image[i]) + i128::from(to_crossings[i]) - i128::from(from_crossings[i]);
            updated[i] = i64::try_from(offset).map_err(|_| GeometryError::ImageRange)?;
            image_scalar(updated[i])?;
        }
        Ok(updated)
    }

    /// Displacement to a specified image of the second point. Each component
    /// is to − from + image × period. The caller owns the image history.
    /// Keep the offset fixed for unwrapped coordinates. If coordinates wrap,
    /// add the second endpoint's signed crossings and subtract the first's.
    ///
    /// ```
    /// use staged_math::CartesianSpace;
    /// let cell = CartesianSpace::periodic([10.0])?;
    /// let image = cell.nearest_image([9.0], [1.0])?;
    /// assert_eq!(image, [1]);
    /// assert_eq!(cell.displacement_in_image([9.0], [5.0], image)?, [6.0]);
    /// assert_eq!(cell.displacement([9.0], [5.0])?, [-4.0]);
    /// # Ok::<(), staged_math::GeometryError>(())
    /// ```
    pub fn displacement_in_image(
        &self,
        from: [f64; D],
        to: [f64; D],
        image: [i64; D],
    ) -> Result<[f64; D], GeometryError> {
        let Some(lengths) = &self.periods else {
            if image != [0; D] {
                return Err(GeometryError::NonzeroOpenImage);
            }
            return self.displacement(from, to);
        };
        let mut result = [0.0; D];
        for i in 0..D {
            let (a, b) = (from[i], to[i]);
            if !a.is_finite() || !b.is_finite() {
                return Err(GeometryError::InvalidPosition);
            }
            let n = image_scalar(image[i])?;
            let delta = b - a;
            // Preserve the subtraction residual across cancellation at a face.
            // When the direct difference overflows, translate the endpoint first.
            result[i] = if delta.is_finite() {
                n.mul_add(lengths[i], delta) + difference_tail(a, b, delta)
            } else {
                n.mul_add(lengths[i], b) - a
            };
            if !result[i].is_finite() {
                return Err(GeometryError::Overflow);
            }
        }
        Ok(result)
    }
}
/// Integer quotient corresponding to the signed remainder. Beyond 2^53 a
/// binary64 quotient could lose an odd turn even when the final relative
/// image is representable. Divide the exact significands only at formation.
fn turns(x: f64, period: f64) -> Result<i64, GeometryError> {
    if x.abs() < period {
        return Ok(0);
    }
    // Subnormals have the same scale as the first normal bin and no leading one.
    let parts = |value: f64| {
        let bits = value.abs().to_bits();
        let exponent = bits >> 52;
        let leading = 1_u64 << 52;
        let significand = (bits & (leading - 1)) | if exponent == 0 { 0 } else { leading };
        (exponent.max(1), i128::from(significand))
    };
    let (xe, xm) = parts(x);
    let (pe, pm) = parts(period);
    let shift = xe - pe;
    // A larger gap implies at least 2^64 periods. The admitted shift
    // keeps all 53 significant bits inside the wide intermediate.
    if shift > 64 {
        return Err(GeometryError::ImageRange);
    }
    let magnitude = (xm << shift) / pm;
    let signed = if x.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    };
    i64::try_from(signed).map_err(|_| GeometryError::ImageRange)
}

/// Explicitly reject loss of an integer winding when evaluating a real vector.
fn image_scalar(image: i64) -> Result<f64, GeometryError> {
    <i64 as IntoDomain<Real>>::convert(image).ok_or(GeometryError::ImageRange)
}

/// Reduce before subtraction so even opposite extreme coordinates are valid.
/// The integer is the shift relative to the signed remainder, excluding full turns.
#[inline]
fn centered<R: Coordinate>(x: R, period: R) -> (R, i64) {
    let r = if x.abs() < period { x } else { x % period };
    let other = period - r.abs();
    if r > other {
        (r - period, -1)
    } else if r <= -other {
        (r + period, 1)
    } else {
        (r, 0)
    }
}

/// FastTwoSum residual of b + (-a), with the larger magnitude first.
#[inline]
fn difference_tail<R: Coordinate>(a: R, b: R, delta: R) -> R {
    if b.abs() >= a.abs() {
        -a - (delta - b)
    } else {
        b - (delta + a)
    }
}

/// Return the shortest displacement and the relative shift between signed
/// remainders. The low part selects the correct side of a rounded half-period.
#[inline]
pub(super) fn nearest<R: Coordinate>(from: R, to: R, period: R) -> (R, i64) {
    let (a, start) = centered(from, period);
    let (b, end) = centered(to, period);
    let shift = end - start;
    if a == b {
        return (R::zero(), shift);
    }
    let delta = b - a;
    let other = period - delta.abs();
    if delta.abs() < other {
        return (delta, shift);
    }
    let residual = difference_tail(a, b, delta);
    if delta.abs() == other
        && (residual == R::zero() || residual.is_sign_negative() != delta.is_sign_negative())
    {
        return (delta, shift);
    }
    let image = if delta > R::zero() {
        shift - 1
    } else {
        shift + 1
    };
    ((delta - period.copysign(delta)) + residual, image)
}
