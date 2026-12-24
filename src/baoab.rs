//! Fixed-order BAOAB for one-dimensional nearest-neighbor equations.
//! The operation owner supplies the conservative acceleration and the
//! full-interval Ornstein–Uhlenbeck velocity map.

use std::{error, fmt};

/// Select the B–A–O–A–B splitting of Leimkuhler and Matthews.
#[derive(Clone, Copy, Debug)]
pub struct Baoab;

/// One prescribed interval. The two half drifts stay separate even when
/// the middle operation is the identity.
#[derive(Clone, Copy, Debug)]
pub struct BaoabStep {
    half: f64,
}

/// A failed numerical step leaves the caller's input slices intact.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BaoabError {
    /// The duration must be finite and positive with an exactly representable half.
    Interval,
    /// The two inputs and both output buffers must have the same nonzero length.
    Shape,
    /// A site cannot be represented by the indexed sampler's coordinate.
    Index,
    /// A force, intermediate state or final value was non-finite.
    NonFinite,
    /// The supplied bath rejected the velocity or its sample.
    Bath,
}

impl BaoabError {
    fn message(self) -> &'static str {
        match self {
            Self::Interval => "invalid BAOAB interval",
            Self::Shape => "BAOAB requires equal nonempty fields",
            Self::Index => "BAOAB site index overflow",
            Self::NonFinite => "non-finite BAOAB stage",
            Self::Bath => "BAOAB bath rejected a velocity",
        }
    }
}

impl fmt::Display for BaoabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}
impl error::Error for BaoabError {}

impl Baoab {
    /// Validate the full time increment once, before preparing a workload.
    pub fn prepare(self, dt: f64) -> Result<BaoabStep, BaoabError> {
        let half = 0.5 * dt;
        if !half.is_finite() || half <= 0.0 || half + half != dt {
            return Err(BaoabError::Interval);
        }
        Ok(BaoabStep { half })
    }
}

/// Missing neighbors repeat the endpoint in the current position field.
#[inline]
fn window(q: &[f64], i: usize) -> [f64; 3] {
    [q[i.saturating_sub(1)], q[i], q[(i + 1).min(q.len() - 1)]]
}

impl BaoabStep {
    /// Advance independent input slices into caller-owned scratch. Supply
    /// two pure maps. The first receives a position triple. The second
    /// receives a logical site index and the velocity after the first kick,
    /// returning the velocity after one full bath interval or None on failure.
    /// On error discard both scratch slices. There are no heap allocations.
    ///
    /// ```
    /// use staged_math::Baoab;
    /// let mut q = [0.0];
    /// let mut v = [0.0];
    /// // Unit oscillator without damping, initially at rest.
    /// Baoab.prepare(0.5)?.advance(
    ///     (&[1.0], &[0.0]), (&mut q, &mut v),
    ///     |[_, x, _]| -x, |_, u| Some(u),
    /// )?;
    /// assert_eq!((q, v), ([0.875], [-0.46875]));
    /// # Ok::<(), staged_math::BaoabError>(())
    /// ```
    pub fn advance(
        self,
        (q, v): (&[f64], &[f64]),
        (next_q, next_v): (&mut [f64], &mut [f64]),
        acceleration: impl Fn([f64; 3]) -> f64,
        bath: impl Fn(u64, f64) -> Option<f64>,
    ) -> Result<(), BaoabError> {
        let n = q.len();
        if n == 0 || v.len() != n || next_q.len() != n || next_v.len() != n {
            return Err(BaoabError::Shape);
        }
        self.drift_bath((q, v), 0, (next_q, next_v), &acceleration, bath)?;
        self.kick(next_q, 0, next_v, acceleration)
    }

    fn drift_bath(
        self,
        (q, v): (&[f64], &[f64]),
        start: usize,
        (next_q, next_v): (&mut [f64], &mut [f64]),
        acceleration: impl Fn([f64; 3]) -> f64,
        bath: impl Fn(u64, f64) -> Option<f64>,
    ) -> Result<(), BaoabError> {
        for (j, (position, velocity)) in next_q.iter_mut().zip(next_v).enumerate() {
            let i = start + j;
            let u = v[i] + self.half * acceleration(window(q, i));
            let r = q[i] + self.half * u;
            if !u.is_finite() || !r.is_finite() {
                return Err(BaoabError::NonFinite);
            }
            let item = u64::try_from(i).map_err(|_| BaoabError::Index)?;
            let w = bath(item, u).ok_or(BaoabError::Bath)?;
            let x = r + self.half * w;
            if !w.is_finite() || !x.is_finite() {
                return Err(BaoabError::NonFinite);
            }
            *position = x;
            *velocity = w;
        }
        Ok(())
    }

    fn kick(
        self,
        next_q: &[f64],
        start: usize,
        next_v: &mut [f64],
        acceleration: impl Fn([f64; 3]) -> f64,
    ) -> Result<(), BaoabError> {
        // Only now is the entire new neighbor stencil available. The
        // post-bath velocity can be overwritten in its private buffer.
        for (i, velocity) in next_v.iter_mut().enumerate() {
            *velocity += self.half * acceleration(window(next_q, start + i));
            if !velocity.is_finite() {
                return Err(BaoabError::NonFinite);
            }
        }
        Ok(())
    }

    /// Declare one host transition with one indexed standard normal per
    /// site. The bath callback receives the velocity and final sampled value.
    /// Both output fields and the next event publish in the same outer step.
    #[cfg(feature = "tensor")]
    pub fn transition<F>(
        self,
        fields: (
            &mut crate::Vector<crate::Real>,
            &mut crate::Vector<crate::Real>,
        ),
        parameter: &crate::Scalar<crate::Real>,
        events: &mut crate::random::IndexedEvents<'_, F>,
        acceleration: impl Fn([f64; 3], f64) -> f64 + Send + Sync + 'static,
        bath: impl Fn(f64, f64) -> Option<f64> + Send + Sync + 'static,
    ) -> crate::Result<crate::compute::Transition>
    where
        F: Fn(crate::random::RandomEvent) -> f64 + Copy + Send + Sync + 'static,
    {
        if events.normal_transform_f64().is_none() {
            return Err(crate::Error::Kernel("BAOAB requires standard normal f64"));
        }
        events.pair_transition(
            fields,
            parameter,
            "BAOAB",
            move |old, p, draws, (q, v), pool| {
                let sites = 8192.try_into().unwrap();
                let force = |x| acceleration(x, p);
                let failure = |e: BaoabError| crate::Error::Kernel(e.message());
                pool.for_each_pair(q, v, sites, |start, x, u| {
                    self.drift_bath(old, start, (x, u), force, |i, w| {
                        bath(w, draws.sample(i, 0))
                    })
                    .map_err(failure)
                })?;
                // Joining the first pass makes both neighbors visible across tile edges.
                pool.for_each(v, sites, |start, u| {
                    self.kick(q, start, u, force).map_err(failure)
                })
            },
        )
    }
}
