//! Explicit, lossless conversions. Arithmetic and selection never call these implicitly.
use crate::{Complex, ComplexValue, Domain, Integer, Number, Real};

/// An explicit request to change representation without changing the domain.
pub trait ExactFrom<S: Number>: Number<Domain = S::Domain> {
    /// Return None if the destination cannot preserve the input exactly.
    fn exact_from(source: S) -> Option<Self>;
}

/// A named inclusion or checked restriction between mathematical domains.
pub trait IntoDomain<D: Domain>: Number {
    /// First representation in the destination domain.
    type Output: Number<Domain = D>;
    /// Convert exactly, rejecting any value outside the destination.
    fn convert(self) -> Option<Self::Output>;
}

impl<T: Number> ExactFrom<T> for T {
    fn exact_from(value: T) -> Option<T> {
        value.valid().then_some(value)
    }
}
impl ExactFrom<f32> for f64 {
    fn exact_from(value: f32) -> Option<Self> {
        value.is_finite().then(|| Self::from(value))
    }
}
impl ExactFrom<f64> for f32 {
    fn exact_from(value: f64) -> Option<Self> {
        let narrowed = value as f32;
        (value.is_finite() && f64::from(narrowed).to_bits() == value.to_bits()).then_some(narrowed)
    }
}
macro_rules! integral {
    ($source:ty => $($target:ty),+) => {
        $(impl ExactFrom<$source> for $target{
            fn exact_from(x:$source)->Option<Self>{Self::try_from(x).ok()}
        })+
        impl IntoDomain<Real> for $source {
            type Output=f64;
            fn convert(self)->Option<f64>{
                let value=self as f64;
                // Use a wider signed comparison so saturating casts cannot hide rounding
                // at i64::MAX or u64::MAX.
                (value as i128==i128::from(self)).then_some(value)
            }
        }
    }
}
integral!(i32=>i64,u32,u64);
integral!(i64=>i32,u32,u64);
integral!(u32=>i32,i64,u64);
integral!(u64=>i32,i64,u32);

macro_rules! real_domain {
    ($t:ty, $other:ty) => {
        impl IntoDomain<Integer> for $t {
            type Output = i64;
            fn convert(self) -> Option<i64> {
                if !self.is_finite() || self.fract() != 0.0 {
                    return None;
                }
                i64::try_from(self as i128).ok()
            }
        }
        impl IntoDomain<Complex> for $t {
            type Output = ComplexValue<$t>;
            fn convert(self) -> Option<Self::Output> {
                self.is_finite()
                    .then_some(ComplexValue { re: self, im: 0.0 })
            }
        }
        impl IntoDomain<Real> for ComplexValue<$t> {
            type Output = $t;
            fn convert(self) -> Option<$t> {
                (self.im == 0.0 && self.re.is_finite()).then_some(self.re)
            }
        }
        impl ExactFrom<ComplexValue<$other>> for ComplexValue<$t> {
            fn exact_from(value: ComplexValue<$other>) -> Option<Self> {
                Some(Self {
                    re: <$t>::exact_from(value.re)?,
                    im: <$t>::exact_from(value.im)?,
                })
            }
        }
    };
}
real_domain!(f32, f64);
real_domain!(f64, f32);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_boundaries_and_signed_zero() {
        assert_eq!(<i64 as IntoDomain<Real>>::convert(i64::MAX), None);
        assert_eq!(<u64 as IntoDomain<Real>>::convert(u64::MAX), None);
        assert_eq!(
            <i64 as IntoDomain<Real>>::convert(i64::MIN),
            Some(-9223372036854775808.0)
        );
        assert_eq!(
            <f64 as IntoDomain<Integer>>::convert(9223372036854775808.0),
            None
        );
        assert_eq!(<f64 as IntoDomain<Integer>>::convert(0.5), None);
        assert_eq!(u32::exact_from(-1_i64), None);
        assert_eq!(
            f32::exact_from(-0.0_f64).unwrap().to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(f32::exact_from(16777217.0_f64), None);
        assert_eq!(f32::exact_from(f64::NAN), None);
        assert_eq!(f32::exact_from(f64::INFINITY), None);
        assert_eq!(
            f32::exact_from(f64::from(f32::from_bits(1))),
            Some(f32::from_bits(1))
        );
    }
}
