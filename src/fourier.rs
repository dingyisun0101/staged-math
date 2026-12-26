//! Reusable one-dimensional transforms for complex wave amplitudes and real data.
//! Plans own scratch. Clone once per parallel lane to share only the FFT kernels.
use realfft::num_traits::Float;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};
pub use rustfft::{FftNum, num_complex::Complex};
use std::sync::Arc;

/// All forward transforms use the unscaled, negative-exponent convention.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Normalization {
    /// Scale the inverse by 1/N for unit round-trip gain.
    Inverse,
    /// Leave both transforms unscaled. The round-trip gain is N.
    Unnormalized,
}
/// Wrong data shape, unsupported length or invalid real spectrum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FourierError(pub &'static str);
impl core::fmt::Display for FourierError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for FourierError {}

/// An in-place complex plan with a fixed length and scaling convention.
#[derive(Clone)]
pub struct FourierPlan<F: FftNum> {
    forward: Arc<dyn Fft<F>>,
    inverse: Arc<dyn Fft<F>>,
    scratch: Vec<Complex<F>>,
    scale: Option<F>,
}
fn scale<F: FftNum>(n: usize, normalization: Normalization) -> Result<Option<F>, FourierError> {
    if n == 0 || n > isize::MAX as usize / size_of::<Complex<F>>() {
        return Err(FourierError("invalid transform length"));
    }
    Ok(match normalization {
        Normalization::Inverse => {
            Some(F::one() / F::from_usize(n).ok_or(FourierError("invalid transform length"))?)
        }
        Normalization::Unnormalized => None,
    })
}
impl<F: FftNum + Float> FourierPlan<F> {
    /// Prepare both directions once. Execution performs no workspace allocation.
    pub fn resolve(
        _fields: crate::compute::Binding<F>,
        n: usize,
        normalization: Normalization,
    ) -> Result<Self, FourierError> {
        let scale = scale(n, normalization)?;
        let mut planner = FftPlanner::new();
        let forward = planner.plan_fft_forward(n);
        let inverse = planner.plan_fft_inverse(n);
        let scratch = vec![
            Complex::new(F::zero(), F::zero());
            forward
                .get_inplace_scratch_len()
                .max(inverse.get_inplace_scratch_len())
        ];
        Ok(Self {
            forward,
            inverse,
            scratch,
            scale,
        })
    }
    /// Replace one signal by its complex spectrum.
    pub fn forward(&mut self, values: &mut [Complex<F>]) -> Result<(), FourierError> {
        if values.len() != self.forward.len() {
            return Err(FourierError("complex length mismatch"));
        }
        self.forward.process_with_scratch(values, &mut self.scratch);
        check_spectrum(values)
    }
    /// Replace one spectrum by the corresponding time-domain values.
    pub fn inverse(&mut self, values: &mut [Complex<F>]) -> Result<(), FourierError> {
        if values.len() != self.inverse.len() {
            return Err(FourierError("complex length mismatch"));
        }
        self.inverse.process_with_scratch(values, &mut self.scratch);
        if let Some(f) = self.scale {
            for z in values.iter_mut() {
                *z = *z * f;
            }
        }
        check_spectrum(values)
    }
}

/// Real-to-Hermitian transforms. Both directions may use the input as scratch.
#[derive(Clone)]
pub struct RealFourierPlan<F: FftNum> {
    forward: Arc<dyn RealToComplex<F>>,
    inverse: Arc<dyn ComplexToReal<F>>,
    scratch: Vec<Complex<F>>,
    scale: Option<F>,
}
impl<F: FftNum + Float> RealFourierPlan<F> {
    /// Prepare a fixed real length. Odd and even inputs are supported.
    pub fn resolve(
        _fields: crate::compute::Binding<F>,
        n: usize,
        normalization: Normalization,
    ) -> Result<Self, FourierError> {
        let scale = scale(n, normalization)?;
        let mut planner = RealFftPlanner::new();
        let forward = planner.plan_fft_forward(n);
        let inverse = planner.plan_fft_inverse(n);
        let scratch = vec![
            Complex::new(F::zero(), F::zero());
            forward.get_scratch_len().max(inverse.get_scratch_len())
        ];
        Ok(Self {
            forward,
            inverse,
            scratch,
            scale,
        })
    }
    /// Allocate a reusable nonnegative-frequency buffer of floor(N/2)+1 bins.
    pub fn spectrum(&self) -> Vec<Complex<F>> {
        self.forward.make_output_vec()
    }
    /// Transform a real signal, overwriting the input workspace.
    pub fn forward(&mut self, input: &mut [F], out: &mut [Complex<F>]) -> Result<(), FourierError> {
        self.forward
            .process_with_scratch(input, out, &mut self.scratch)
            .map_err(|_| FourierError("real forward length mismatch"))?;
        check_spectrum(out)
    }
    /// Transform a half-spectrum with real DC and, for even N, real Nyquist.
    /// Discard both buffers if the spectrum or lengths are invalid.
    pub fn inverse(&mut self, input: &mut [Complex<F>], out: &mut [F]) -> Result<(), FourierError> {
        self.inverse
            .process_with_scratch(input, out, &mut self.scratch)
            .map_err(|_| FourierError("invalid real inverse input or length"))?;
        if let Some(f) = self.scale {
            for x in out.iter_mut() {
                *x = *x * f;
            }
        }
        if out.iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(FourierError("nonfinite inverse result"))
        }
    }
}

fn check_spectrum<F: Float>(values: &[Complex<F>]) -> Result<(), FourierError> {
    if values.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        Ok(())
    } else {
        Err(FourierError("nonfinite transform result"))
    }
}

/// Direction of a complex field transform in a staged program.
#[cfg(feature = "deferred")]
#[derive(Clone, Copy, Debug)]
pub enum Direction {
    /// Unscaled forward transform.
    Forward,
    /// Inverse using the selected normalization.
    Inverse,
}

/// Prepare a host transform on a rank-one field. Kernels are shared while
/// each run has its own charged scratch buffer. The old field stays published
/// if the transformed result is nonfinite.
#[cfg(feature = "deferred")]
pub fn transform<F: FftNum + Float + Default>(
    signal: &mut crate::compute::Field<Complex<F>>,
    direction: Direction,
    normalization: Normalization,
) -> crate::compute::Result<crate::compute::Transition> {
    use crate::compute::{Error, Workspace};
    let &[n] = signal.shape() else {
        return Err(Error::ShapeMismatch);
    };
    let scale = scale::<F>(n, normalization).map_err(|e| Error::Kernel(e.0))?;
    let mut planner = FftPlanner::new();
    let kernel = match direction {
        Direction::Forward => planner.plan_fft_forward(n),
        Direction::Inverse => planner.plan_fft_inverse(n),
    };
    let len = kernel.get_inplace_scratch_len();
    let bytes = len
        .checked_mul(size_of::<Complex<F>>())
        .ok_or(Error::SizeOverflow)?;
    let scratch = Workspace::new(bytes, move || Ok(vec![Complex::default(); len]));
    signal.manifest().ordered(signal, |mut state| {
        state.update_with_workspace(
            "Fourier transform",
            (),
            scratch,
            move |old, (), out, scratch| {
                out.copy_from_slice(old);
                kernel.process_with_scratch(out, scratch);
                if let (Direction::Inverse, Some(f)) = (direction, scale) {
                    for z in &mut *out {
                        *z = *z * f;
                    }
                }
                check_spectrum(out).map_err(|e| Error::Kernel(e.0))
            },
        )
    })
}
