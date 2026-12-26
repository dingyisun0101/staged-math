//! One logical event per vector update. Fields carry continuation data and
//! the typed sample fixes the mapping before the program is prepared.

use super::{ExperimentRng, NormalTransform, RandomEvent, Sample, SampleStep, sampling::Recipe};
use crate::{
    Error, Number, Real, Result, Scalar, Vector,
    compute::{CheckpointSchema, Field, Inputs, Partitions, Selection, Transition},
};

/// Per-run seed and next logical event for one declared sampling purpose.
/// Use distinct purposes for independent sequences, even when both act on
/// the same vector. The host operation always uses logical component zero.
pub struct IndexedEvents<'a, F> {
    sample: Sample<'a, F>,
    placement: Option<Selection>,
    seed: Field<u64>,
    next: Field<u64>,
}

impl<'a, F: Copy> Sample<'a, F> {
    /// Declare a host event sequence without selecting a case or allocating a run.
    /// Only the logical coordinate evolves. There is no mutable generator.
    pub fn events(self, manifest: crate::compute::Manifest) -> Result<IndexedEvents<'a, F>> {
        Ok(IndexedEvents {
            sample: self,
            placement: None,
            seed: manifest.field(crate::compute::Counter, [])?,
            next: manifest.field(crate::compute::Counter, [])?,
        })
    }

    /// Resolve the sampling constraint before planning. The seed and first
    /// event are still run inputs, so eligible replicates can share a plan.
    pub fn events_for(
        self,
        manifest: crate::compute::Manifest,
        experiment: &ExperimentRng,
        case: &str,
        replicate: u64,
    ) -> Result<IndexedEvents<'a, F>> {
        let placement = experiment
            .bind(case, replicate, self)
            .map_err(|_| Error::Kernel("unregistered stream or sampler"))?
            .placement()
            .map_err(|_| Error::IncompatibleProvider)?;
        let mut events = self.events(manifest)?;
        events.placement = Some(placement);
        Ok(events)
    }
}

impl<F: Copy> IndexedEvents<'_, F> {
    /// The declared binary64 normal transform, if any. Operation owners
    /// can distinguish a genuine standard normal from a uniform of equal width.
    /// Independent streams retain their ordinary placement rules.
    pub fn normal_transform_f64(&self) -> Option<NormalTransform> {
        match self.sample.purpose().recipe {
            Some(Recipe::Normal64(transform)) => Some(transform),
            _ => None,
        }
    }

    /// Generate a registered sampler for an eligible device implementation.
    /// Host sequences and paired host transforms have no CUDA offer.
    #[cfg(feature = "cuda")]
    pub fn cuda(&self, slot: u32) -> Option<CudaEvents> {
        use crate::compute::{Cpu, Required};
        match self.placement {
            None | Some(Required(Cpu)) => None,
            Some(_) => {
                let purpose = self.sample.purpose();
                Some(CudaEvents {
                    source: super::cuda::generate(purpose.recipe?, purpose.id, slot),
                    seed: self.seed.reader(),
                    next: self.next.reader(),
                })
            }
        }
    }

    /// Check the exact sampler and placement, then bind the resolved
    /// stream seed and first event. A prepared plan can serve many replicates.
    pub fn bind(
        &self,
        inputs: &mut Inputs,
        experiment: &ExperimentRng,
        case: &str,
        replicate: u64,
        first: u64,
    ) -> Result<()> {
        let bound = experiment
            .bind(case, replicate, self.sample)
            .map_err(|_| Error::Kernel("unregistered stream or sampler"))?;
        let rule = bound.placement().map_err(|_| Error::IncompatibleProvider)?;
        let allowed = self
            .placement
            .unwrap_or(Selection::Required(crate::compute::Cpu));
        if rule != Selection::Automatic && rule != allowed {
            return Err(Error::IncompatibleProvider);
        }
        inputs.bind_shaped(&self.next, [], [first])?;
        inputs.bind_shaped(&self.seed, [], [bound.seed])
    }

    /// Observe the coordinate of the next event without advancing it.
    pub fn next_event(&self) -> &Field<u64> {
        &self.next
    }

    /// Register both fields. Save the matching experiment record separately.
    pub fn checkpoint(&self, schema: &mut CheckpointSchema, seed: &str, next: &str) -> Result<()> {
        schema.field(seed, &self.seed)?;
        schema.field(next, &self.next)
    }

    /// Share one logical event between two coupled fields. The simultaneous
    /// reads see the old counter. Check exhaustion before either numerical pass.
    pub(crate) fn pair_transition(
        &mut self,
        (x, v): (&mut Vector<Real>, &mut Vector<Real>),
        parameter: &Scalar<Real>,
        name: &'static str,
        kernel: impl Fn(
            (&[f64], &[f64]),
            f64,
            SampleStep<F>,
            (&mut [f64], &mut [f64]),
            &Partitions,
        ) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Result<Transition>
    where
        F: Send + Sync + 'static,
    {
        x.check_alignment(v)?;
        let steps = self.sample.host_steps();
        let seed = &self.seed;
        self.next.manifest().simultaneous(
            (&mut x.0.field, &mut v.0.field, &mut self.next),
            |(mut a, mut b, mut t)| {
                if let Some(rule) = self.placement {
                    a.select_device(rule);
                }
                t.update("advance indexed event", |clock, next| {
                    next[0] = clock[0].checked_add(1).ok_or(Error::StepOverflow)?;
                    Ok(())
                })?;
                a.overwrite_pair_with(
                    &mut b,
                    name,
                    (parameter.field(), seed, t.read()),
                    move |old, (p, seed, clock), out, pool| {
                        kernel(old, p[0], steps(seed[0], clock[0]), out, pool)
                    },
                )
            },
        )
    }

    /// Return a simultaneous host transition on the vector and its event
    /// coordinate. The pure map receives the old value and the final typed
    /// sample for that global index. It must preserve the representation.
    /// Any error discards all candidates, including the increment.
    pub fn transition<T, S>(
        &mut self,
        values: &mut Vector<T::Domain, T>,
        name: &'static str,
        map: impl Fn(T, S) -> Result<T> + Send + Sync + 'static,
    ) -> Result<Transition>
    where
        T: Number,
        F: Fn(RandomEvent) -> S + Send + Sync + 'static,
    {
        let steps = self.sample.host_steps();
        let seed = &self.seed;
        self.next.manifest().simultaneous(
            (&mut values.0.field, &mut self.next),
            |(mut v, mut t)| {
                if let Some(rule) = self.placement {
                    v.select_device(rule);
                }
                v.overwrite_pair_with(
                    &mut t,
                    name,
                    seed,
                    move |(old, counter), seed, (out, next), pool| {
                        next[0] = counter[0].checked_add(1).ok_or(Error::StepOverflow)?;
                        let step = steps(seed[0], counter[0]);
                        pool.for_each(out, 8192.try_into().unwrap(), |start, out| {
                            let input = &old[start..start + out.len()];
                            for (i, (&value, dest)) in input.iter().zip(out).enumerate() {
                                if !value.valid() {
                                    return Err(Error::Kernel("invalid indexed input"));
                                }
                                let item =
                                    u64::try_from(start + i).map_err(|_| Error::SizeOverflow)?;
                                let candidate = map(value, step.sample(item, 0))?;
                                if !candidate.valid() {
                                    return Err(Error::Kernel("invalid indexed result"));
                                }
                                *dest = candidate;
                            }
                            Ok(())
                        })
                    },
                )
            },
        )
    }

    /// Apply a pure, total floating-point map, checking the entire region
    /// together. The function must accept every binary64 input. A rejected
    /// sample, non-finite input or non-finite output cancels both writes.
    /// Use `transition` for a fallible callback with per-site error details.
    pub fn finite_transition<S>(
        &mut self,
        values: &mut Vector<Real>,
        name: &'static str,
        map: impl Fn(f64, S) -> Option<f64> + Send + Sync + 'static,
    ) -> Result<Transition>
    where
        F: Fn(RandomEvent) -> S + Send + Sync + 'static,
    {
        let steps = self.sample.host_steps();
        let seed = &self.seed;
        self.next.manifest().simultaneous(
            (&mut values.0.field, &mut self.next),
            |(mut v, mut t)| {
                if let Some(rule) = self.placement {
                    v.select_device(rule);
                }
                v.overwrite_pair_steps_with(
                    &mut t,
                    name,
                    seed,
                    16.try_into().unwrap(),
                    move |(old, counter), seed, (out, next), pool, count| {
                        let first = counter[0];
                        next[0] = first
                            .checked_add(u64::from(count))
                            .ok_or(Error::StepOverflow)?;
                        let region = |start: usize, out: &mut [f64]| {
                            let input = &old[start..start + out.len()];
                            // Cache only site coordinates. Draws still depend on the
                            // seed, purpose, step, component and typed transformation.
                            const SIZE: usize = 512;
                            let mut keys = [0u64; SIZE];
                            for (k, part) in out.chunks_mut(SIZE).enumerate() {
                                let keys = &mut keys[..part.len()];
                                for (j, key) in keys.iter_mut().enumerate() {
                                    let item = u64::try_from(start + k * SIZE + j)
                                        .map_err(|_| Error::SizeOverflow)?;
                                    *key = super::indexed::coordinate(item);
                                }
                                part.copy_from_slice(&input[k * SIZE..k * SIZE + part.len()]);
                                for t in first..next[0] {
                                    if !advance_tile(part, keys, steps(seed[0], t), &map) {
                                        return Err(Error::Kernel(name));
                                    }
                                }
                            }
                            Ok(())
                        };
                        pool.for_each(out, 8192.try_into().unwrap(), region)
                    },
                )
            },
        )
    }
}

// Keep the contiguous inner loop separate so the compiler can vectorize it.
#[inline(never)]
fn advance_tile<F: Fn(RandomEvent) -> S, S>(
    part: &mut [f64],
    keys: &[u64],
    step: SampleStep<F>,
    map: &impl Fn(f64, S) -> Option<f64>,
) -> bool {
    let mut valid = true;
    for (value, &key) in part.iter_mut().zip(keys) {
        let v = map(*value, step.prepared(key)).unwrap_or(f64::NAN);
        valid &= value.is_finite() & v.is_finite();
        *value = v;
    }
    valid
}

/// Checked CUDA sampler and the exact pair of event fields it consumes.
/// Only eligible sequences can supply this declaration.
#[cfg(feature = "cuda")]
pub struct CudaEvents {
    source: String,
    seed: crate::compute::Reader<u64>,
    next: crate::compute::Reader<u64>,
}

#[cfg(feature = "cuda")]
impl CudaEvents {
    /// Append after INDEXED_CUDA. Neither the seed nor the initial coordinate
    /// is compiled into the sampler.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Check whether two stages advance the same event coordinate.
    pub fn same_sequence(&self, other: &Self) -> bool {
        self.next.same_field(&other.next)
    }

    /// Register the seed input and the mutable coordinate as rank-zero u64
    /// fields, returning their provider keys in that order.
    pub fn register<B: crate::compute::DeviceBlock>(
        &self,
        fields: &mut crate::compute::DeviceBindings<B>,
        read_next: impl Fn(&B) -> Result<u64> + Send + Sync + 'static,
    ) -> Result<(
        crate::compute::DeviceField<u64>,
        crate::compute::DeviceField<u64>,
    )> {
        let seed = fields.input(self.seed.field(), [])?;
        let next = fields.state(self.next.field(), [], move |b| Ok(vec![read_next(b)?]))?;
        Ok((seed, next))
    }
}
