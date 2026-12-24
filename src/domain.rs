//! Mathematical domains and checked host operations, independent of execution.
use std::{
    any::{TypeId, type_name},
    fmt,
    marker::PhantomData,
};

/// The mathematical domain fixes the default representation for a typed declaration.
pub trait Domain: Sized + 'static {
    /// Default storage when the caller chooses no other width.
    type Repr: Number<Domain = Self>;
}
/// Exact integral values within the selected representation's range.
pub enum Integer {}
/// Real quantities with a binary floating-point representation.
pub enum Real {}
/// Complex quantities with two equal-width real components.
pub enum Complex {}
impl Domain for Integer {
    type Repr = i64;
}
impl Domain for Real {
    type Repr = f64;
}
impl Domain for Complex {
    type Repr = ComplexValue<f64>;
}

/// Real and imaginary parts in Cartesian coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ComplexValue<R> {
    /// Real component.
    pub re: R,
    /// Imaginary component.
    pub im: R,
}

/// A typed selection token. This carries no numeric value.
#[derive(Debug, Clone, Copy)]
pub struct Encoding<R>(PhantomData<R>);
impl<R: Number> Encoding<R> {
    /// Token for a supported representation, including complex component pairs.
    pub const TYPE: Self = Self(PhantomData);

    /// Key for comparing admissible first bindings within one mathematical domain.
    /// Only the identifier loses its concrete width. No numerical value is erased.
    pub fn key(self) -> Representation<R::Domain> {
        Representation {
            element: TypeId::of::<R>(),
            name: type_name::<R>(),
            domain: PhantomData,
        }
    }
}

/// Representation identity for a domain. Keys are process-local planning data.
/// Persist the scientific configuration separately from Rust type identifiers.
///
/// ```compile_fail
/// use staged_math::{F32,I32};
/// let alternatives=[F32.key(),I32.key()];
/// ```
pub struct Representation<D: Domain> {
    element: TypeId,
    name: &'static str,
    domain: PhantomData<fn() -> D>,
}

impl<D: Domain> Copy for Representation<D> {}
impl<D: Domain> Clone for Representation<D> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<D: Domain> PartialEq for Representation<D> {
    fn eq(&self, other: &Self) -> bool {
        self.element == other.element
    }
}
impl<D: Domain> Eq for Representation<D> {}
impl<D: Domain> fmt::Debug for Representation<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name)
    }
}

/// A concrete numerical representation. Undefined, overflowing, or non-finite
/// arithmetic returns None. Integer division must have zero remainder.
pub trait Number: Copy + Default + Send + Sync + 'static {
    /// Mathematical meaning of this representation.
    type Domain: Domain;
    /// Checked sum.
    fn sum(self, rhs: Self) -> Option<Self>;
    /// Checked difference.
    fn difference(self, rhs: Self) -> Option<Self>;
    /// Checked product.
    fn product(self, rhs: Self) -> Option<Self>;
    /// Checked quotient within the existing domain.
    fn quotient(self, rhs: Self) -> Option<Self>;
    /// True for values in the domain.
    fn valid(self) -> bool;
}

macro_rules! integer {
    ($t:ty,$name:ident) => {
        #[doc=concat!("Select `",stringify!($t),"` storage.")]
        pub const $name: Encoding<$t> = Encoding::TYPE;
        impl Number for $t {
            type Domain = Integer;
            fn sum(self, rhs: Self) -> Option<Self> {
                self.checked_add(rhs)
            }
            fn difference(self, rhs: Self) -> Option<Self> {
                self.checked_sub(rhs)
            }
            fn product(self, rhs: Self) -> Option<Self> {
                self.checked_mul(rhs)
            }
            fn quotient(self, rhs: Self) -> Option<Self> {
                if self.checked_rem(rhs)? == 0 {
                    self.checked_div(rhs)
                } else {
                    None
                }
            }
            #[inline]
            fn valid(self) -> bool {
                true
            }
        }
    };
}
integer!(i32, I32);
integer!(i64, I64);
integer!(u32, U32);
integer!(u64, U64);

macro_rules! real_number {
    ($t:ty,$name:ident) => {
        #[doc=concat!("Select `",stringify!($t),"` storage.")]
        pub const $name: Encoding<$t> = Encoding::TYPE;
        impl Number for $t {
            type Domain = Real;
            #[inline]
            fn sum(self, rhs: Self) -> Option<Self> {
                let x = self + rhs;
                x.is_finite().then_some(x)
            }
            #[inline]
            fn difference(self, rhs: Self) -> Option<Self> {
                let x = self - rhs;
                x.is_finite().then_some(x)
            }
            #[inline]
            fn product(self, rhs: Self) -> Option<Self> {
                let x = self * rhs;
                x.is_finite().then_some(x)
            }
            #[inline]
            fn quotient(self, rhs: Self) -> Option<Self> {
                let x = self / rhs;
                (rhs.is_finite() && x.is_finite()).then_some(x)
            }
            #[inline]
            fn valid(self) -> bool {
                self.is_finite()
            }
        }
        impl Number for ComplexValue<$t> {
            type Domain = Complex;
            fn sum(self, rhs: Self) -> Option<Self> {
                Some(Self {
                    re: self.re.sum(rhs.re)?,
                    im: self.im.sum(rhs.im)?,
                })
            }
            fn difference(self, rhs: Self) -> Option<Self> {
                Some(Self {
                    re: self.re.difference(rhs.re)?,
                    im: self.im.difference(rhs.im)?,
                })
            }
            fn product(self, rhs: Self) -> Option<Self> {
                let value = Self {
                    re: self.re * rhs.re - self.im * rhs.im,
                    im: self.re * rhs.im + self.im * rhs.re,
                };
                value.valid().then_some(value)
            }
            fn quotient(self, rhs: Self) -> Option<Self> {
                // Form the ratio with the larger denominator component first.
                let (a, b, c, d) = (self.re, self.im, rhs.re, rhs.im);
                if !self.valid() || !rhs.valid() || (c == 0.0 && d == 0.0) {
                    return None;
                }
                let (x, y, z) = if c.abs() >= d.abs() {
                    let t = d / c;
                    (a + b * t, b - a * t, c + d * t)
                } else {
                    let t = c / d;
                    (a * t + b, b * t - a, c * t + d)
                };
                Some(Self {
                    re: x.quotient(z)?,
                    im: y.quotient(z)?,
                })
            }
            fn valid(self) -> bool {
                self.re.is_finite() && self.im.is_finite()
            }
        }
    };
}
real_number!(f32, F32);
real_number!(f64, F64);
