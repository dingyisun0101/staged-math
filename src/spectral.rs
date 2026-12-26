//! Ordered, complex double-precision transforms and pointwise products.
use crate::{
    compute::{Error, Field, Program, Result, Transition},
    fourier::{Complex, Direction, Normalization, transform},
};
#[cfg(feature = "cuda")]
mod resident;

/// One operation in a repeating spectral program. The inverse includes 1/N.
#[derive(Clone, Copy)]
pub enum Operation<'a> {
    /// Multiply by an immutable complex field element by element.
    Multiply(&'a Field<Complex<f64>>),
    /// Unscaled negative-exponent transform.
    Forward,
    /// Normalized positive-exponent transform.
    Inverse,
}

/// Declare a full ordered step. Immutable factors can be reused anywhere in
/// the list. With CUDA enabled the whole step can stay resident on device.
pub fn program(state: &mut Field<Complex<f64>>, ops: &[Operation<'_>]) -> Result<Program> {
    if ops.is_empty() {
        return Err(Error::EmptyTransition);
    }
    if state.shape().len() != 1 {
        return Err(Error::ShapeMismatch);
    }
    let mut p = Program::declare();
    for &op in ops {
        let transition = match op {
            Operation::Forward => transform(state, Direction::Forward, Normalization::Inverse)?,
            Operation::Inverse => transform(state, Direction::Inverse, Normalization::Inverse)?,
            Operation::Multiply(mask) => {
                if mask.shape() != state.shape() {
                    return Err(Error::ShapeMismatch);
                }
                Transition::ordered(&mut *state, |mut dst| {
                    dst.update_with("complex product", mask, |old, factors, out| {
                        for ((z, b), a) in out.iter_mut().zip(factors).zip(old) {
                            *z = *a * *b;
                            if !z.is_finite() {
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
    let p = resident::offer(p, state, ops)?;
    Ok(p)
}
