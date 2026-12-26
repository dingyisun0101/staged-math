//! Ordered, complex manifest-selected transforms and pointwise products.
use crate::{
    compute::{Error, Field, Program, Result},
    fourier::{Complex, Direction, Normalization, transform},
};
#[cfg(feature = "cuda")]
mod resident;

use crate::compute::{Binding, Precision, StorageDomain};
/// Component types supported by all enabled Fourier providers.
pub trait SpectralReal:
    crate::fourier::FftNum + num_traits::Float + Default + private::Provider
{
}
impl SpectralReal for f32 {}
impl SpectralReal for f64 {}
mod private {
    #[cfg(feature = "cuda")]
    use super::*;
    pub trait Provider: Sized {
        #[cfg(feature = "cuda")]
        fn offer(
            program: Program,
            state: &Field<Complex<Self>>,
            ops: &[Operation<'_, Self>],
        ) -> Result<Program>
        where
            Self: SpectralReal;
    }
    #[cfg(not(feature = "cuda"))]
    impl Provider for f32 {}
    #[cfg(not(feature = "cuda"))]
    impl Provider for f64 {}
}
struct Components<R>(Binding<R>);
impl<R: SpectralReal> StorageDomain for Components<R> {
    type Value = Complex<R>;
    fn precision(&self) -> Option<Precision> {
        Some(self.0.precision())
    }
}
/// Allocate a complex signal with the group's selected component width.
pub fn signal<R: SpectralReal>(
    fields: Binding<R>,
    shape: impl Into<Box<[usize]>>,
) -> Result<Field<Complex<R>>> {
    fields.field(Components(fields), shape)
}
/// One operation in a repeating spectral program. The inverse includes 1/N.
#[derive(Clone, Copy)]
pub enum Operation<'a, R: SpectralReal> {
    /// Multiply by an immutable complex field element by element.
    Multiply(&'a Field<Complex<R>>),
    /// Unscaled negative-exponent transform.
    Forward,
    /// Normalized positive-exponent transform.
    Inverse,
}

/// Declare a full ordered step. Immutable factors can be reused anywhere in
/// the list. With CUDA enabled the whole step can stay resident on device.
pub fn program<R: SpectralReal>(
    state: &mut Field<Complex<R>>,
    ops: &[Operation<'_, R>],
) -> Result<Program> {
    if ops.is_empty() {
        return Err(Error::EmptyTransition);
    }
    if state.shape().len() != 1 {
        return Err(Error::ShapeMismatch);
    }
    let mut p = state.manifest().program();
    for &op in ops {
        let transition = match op {
            Operation::Forward => transform(state, Direction::Forward, Normalization::Inverse)?,
            Operation::Inverse => transform(state, Direction::Inverse, Normalization::Inverse)?,
            Operation::Multiply(mask) => {
                if mask.shape() != state.shape() {
                    return Err(Error::ShapeMismatch);
                }
                state.manifest().ordered(&mut *state, |mut dst| {
                    dst.update_with("complex product", mask, |old, factors, out| {
                        for ((z, b), a) in out.iter_mut().zip(factors).zip(old) {
                            *z = *a * *b;
                            if !z.re.is_finite() || !z.im.is_finite() {
                                return Err(Error::Kernel("nonfinite complex product"));
                            }
                        }
                        Ok(())
                    })
                })?
            }
        };
        p = p.transition(transition);
    }
    #[cfg(feature = "cuda")]
    let p = R::offer(p, state, ops)?;
    Ok(p)
}
