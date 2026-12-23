//! One logical event per vector update. Fields carry continuation data and
//! the typed sample fixes the mapping before the program is prepared.

use super::{ExperimentRng, NormalTransform, RandomEvent, Sample, SampleStep, sampling::Recipe};
use crate::{
    Error, Number, Real, Result, Scalar, Vector,
    compute::{CheckpointSchema, Field, Inputs, Transition},
};

/// Per-run seed and next logical event for one declared sampling purpose.
/// Use distinct purposes for independent sequences, even when both act on
/// the same vector. The host operation always uses logical component zero.
pub struct IndexedEvents<'a, F> {
    sample: Sample<'a, F>,
    seed: Field<u64>,
    next: Field<u64>,
}

impl<'a, F: Copy> Sample<'a, F> {
    /// Declare an event sequence without selecting a case or allocating a run.
    /// Only the logical coordinate evolves. There is no mutable generator.
    pub fn events(self) -> Result<IndexedEvents<'a, F>> {
        Ok(IndexedEvents {
            sample: self,
            seed: Field::new([])?,
            next: Field::new([])?,
        })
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

    /// Check the exact sampler and host eligibility, then bind the resolved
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
        bound.host().map_err(|_| Error::IncompatibleProvider)?;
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
        kernel: impl Fn((&[f64], &[f64]), f64, SampleStep<F>, (&mut [f64], &mut [f64])) -> Result<()>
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
        Transition::simultaneous(
            (&mut x.0.field, &mut v.0.field, &mut self.next),
            |(mut a, mut b, mut t)| {
                t.update("advance indexed event", |clock, next| {
                    next[0] = clock[0].checked_add(1).ok_or(Error::StepOverflow)?;
                    Ok(())
                })?;
                a.update_pair_with(
                    &mut b,
                    name,
                    (parameter.field(), seed, t.read()),
                    move |old, (p, seed, clock), out| {
                        kernel(old, p[0], steps(seed[0], clock[0]), out)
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
        Transition::simultaneous((&mut values.0.field, &mut self.next), |(mut v, mut t)| {
            v.update_pair_with(
                &mut t,
                name,
                seed,
                move |(old, counter), seed, (out, next)| {
                    next[0] = counter[0].checked_add(1).ok_or(Error::StepOverflow)?;
                    let step = steps(seed[0], counter[0]);
                    for (i, (&value, dest)) in old.iter().zip(out).enumerate() {
                        if !value.valid() {
                            return Err(Error::Kernel("invalid indexed input"));
                        }
                        let item = u64::try_from(i).map_err(|_| Error::SizeOverflow)?;
                        let candidate = map(value, step.sample(item, 0))?;
                        if !candidate.valid() {
                            return Err(Error::Kernel("invalid indexed result"));
                        }
                        *dest = candidate;
                    }
                    Ok(())
                },
            )
        })
    }
}
