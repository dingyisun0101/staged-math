//! A purpose fixes the final sampled value. The record stores the
//! versioned transform and its parameters. A private typed function evaluates it without a
//! per-draw registry lookup, allocation or distribution switch.
use super::{ExperimentRng, IndexedRng, Purpose, RandomError, RandomEvent, RandomStep};

/// One native Box-Muller implementation for the entire paired purpose.
/// Keep the execution environment fixed across the comparison and replay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NormalTransform {
    /// Host v1, preserving the PiP indexed mapping.
    Host,
    /// CUDA v1 under one fixed device, compiler and math configuration.
    Cuda,
}

/// Stable sampler identity including the output representation and every
/// parameter that affects corresponding samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Recipe {
    Word(u64),
    Unit32(u64),
    Unit64(u64),
    Index(u64),
    Normal32(NormalTransform),
    Normal64(NormalTransform),
}

impl Recipe {
    /// Only native normal transforms lack cross-device bit equivalence.
    pub(super) fn transform(self) -> Option<NormalTransform> {
        match self {
            Self::Normal32(t) | Self::Normal64(t) => Some(t),
            _ => None,
        }
    }
}

/// A typed specification. Register [Self::purpose] with the experiment and
/// pass the same specification to [ExperimentRng::bind].
#[derive(Clone, Copy)]
pub struct Sample<'a, F> {
    purpose: Purpose<'a>,
    evaluate: F,
}

impl<'a, F> Sample<'a, F> {
    /// Retain the typed mapping after the declaration's borrowed name expires.
    /// Event bindings check the registration and host eligibility before use.
    #[cfg(feature = "tensor")]
    pub(super) fn host_steps(self) -> impl Fn(u64, u64) -> SampleStep<F> + use<F>
    where
        F: Copy,
    {
        let purpose = self.purpose.id;
        let evaluate = self.evaluate;
        move |seed, step| {
            HostSample {
                rng: IndexedRng::splitmix64_v1(seed),
                purpose,
                evaluate,
            }
            .at(step)
        }
    }

    /// Include this sample's full contract in the purpose registry.
    pub fn purpose(&self) -> Purpose<'a> {
        self.purpose
    }
}

impl<'a> Purpose<'a> {
    /// Only built-in typed constructors can associate code with a recipe.
    fn sample<F>(mut self, recipe: Recipe, evaluate: F) -> Sample<'a, F> {
        self.recipe = Some(recipe);
        Sample {
            purpose: self,
            evaluate,
        }
    }

    /// Share the indexed word at the specified draw.
    pub fn word(self, draw: u64) -> Sample<'a, impl Fn(RandomEvent) -> u64 + Copy> {
        self.sample(Recipe::Word(draw), move |e: RandomEvent| e.word(draw))
    }

    /// Share an f32 uniform value at the specified draw.
    pub fn unit_f32(self, draw: u64) -> Sample<'a, impl Fn(RandomEvent) -> f32 + Copy> {
        self.sample(Recipe::Unit32(draw), move |e: RandomEvent| e.unit_f32(draw))
    }

    /// Share an f64 uniform value at the specified draw.
    pub fn unit_f64(self, draw: u64) -> Sample<'a, impl Fn(RandomEvent) -> f64 + Copy> {
        self.sample(Recipe::Unit64(draw), move |e: RandomEvent| e.unit_f64(draw))
    }

    /// Share a bounded index, including the exclusive bound and rejection rule.
    pub fn uniform_index(
        self,
        upper: u64,
    ) -> Sample<'a, impl Fn(RandomEvent) -> Result<Option<u64>, RandomError> + Copy> {
        self.sample(Recipe::Index(upper), move |e: RandomEvent| {
            e.uniform_index(upper)
        })
    }

    /// Share a final f32 standard normal with a single paired implementation.
    pub fn standard_normal_f32(
        self,
        paired: NormalTransform,
    ) -> Sample<'a, impl Fn(RandomEvent) -> f32 + Copy> {
        self.sample(Recipe::Normal32(paired), RandomEvent::standard_normal_f32)
    }

    /// Share a final f64 standard normal with a single paired implementation.
    pub fn standard_normal_f64(
        self,
        paired: NormalTransform,
    ) -> Sample<'a, impl Fn(RandomEvent) -> f64 + Copy> {
        self.sample(Recipe::Normal64(paired), RandomEvent::standard_normal_f64)
    }
}

/// A case's declared sample. Placement restrictions apply to the operation
/// that generates the sample, including any kernel that fuses it.
#[derive(Clone, Copy)]
pub struct BoundSample<F> {
    pub(super) seed: u64,
    pub(super) purpose: u64,
    #[cfg(feature = "cuda")]
    pub(super) recipe: Recipe,
    pub(super) required: Option<NormalTransform>,
    evaluate: F,
}

impl ExperimentRng {
    /// Check a typed sample against the saved contract before choosing a
    /// provider. All paired cases for this purpose share the same transform.
    /// Independent cases retain their unrestricted choice of provider.
    pub fn bind<F>(
        &self,
        case: &str,
        replicate: u64,
        sample: Sample<'_, F>,
    ) -> Result<BoundSample<F>, RandomError> {
        let seed = self.resolved_seed(case, replicate)?;
        let purpose = sample.purpose;
        let registration = self
            .purposes
            .get(purpose.name)
            .ok_or(RandomError::UnknownPurpose)?;
        let recipe = purpose.recipe.ok_or(RandomError::IncompatibleSampler)?;
        if *registration != (purpose.id, Some(recipe)) {
            return Err(RandomError::IncompatibleSampler);
        }
        let required = self.cases[case]
            .group
            .as_ref()
            .and_then(|_| recipe.transform());
        Ok(BoundSample {
            seed,
            purpose: purpose.id,
            #[cfg(feature = "cuda")]
            recipe,
            required,
            evaluate: sample.evaluate,
        })
    }
}

impl<F> BoundSample<F> {
    /// Admit the host sampler before execution. This check happens once.
    pub fn host(self) -> Result<HostSample<F>, RandomError> {
        if self.required == Some(NormalTransform::Cuda) {
            return Err(RandomError::IncompatiblePlacement);
        }
        Ok(HostSample {
            rng: IndexedRng::splitmix64_v1(self.seed),
            purpose: self.purpose,
            evaluate: self.evaluate,
        })
    }

    /// Supply this rule to select_device on the operation generating the
    /// sample, before preparation. Providers must also obtain the checked
    /// host or CUDA implementation. Downstream consumers need no restriction.
    #[cfg(feature = "deferred")]
    pub fn placement(&self) -> Result<crate::compute::Selection, RandomError> {
        use crate::compute::{Automatic, Cpu, Gpu, Required};
        match self.required {
            None => Ok(Automatic),
            Some(NormalTransform::Host) => Ok(Required(Cpu)),
            Some(NormalTransform::Cuda) if cfg!(feature = "cuda") => Ok(Required(Gpu)),
            Some(NormalTransform::Cuda) => Err(RandomError::IncompatiblePlacement),
        }
    }
}

/// A checked host kernel for one bound sample, usable without compute.
#[derive(Clone, Copy)]
pub struct HostSample<F> {
    rng: IndexedRng,
    purpose: u64,
    evaluate: F,
}

impl<F: Copy> HostSample<F> {
    /// Prepare the shared step prefix before visiting items.
    #[inline]
    pub fn at(self, step: u64) -> SampleStep<F> {
        SampleStep {
            prefix: self.rng.at(step, self.purpose),
            evaluate: self.evaluate,
        }
    }
}

/// Final typed samples at a fixed logical step and purpose.
#[derive(Clone, Copy)]
pub struct SampleStep<F> {
    prefix: RandomStep,
    evaluate: F,
}

impl<F> SampleStep<F> {
    #[cfg(feature = "tensor")]
    #[inline]
    pub(super) fn prepared<T>(&self, key: u64) -> T
    where
        F: Fn(RandomEvent) -> T,
    {
        (self.evaluate)(self.prefix.prepared_event(key, 0))
    }

    /// Evaluate at the global item ID and logical component.
    #[inline]
    pub fn sample<T>(&self, item: u64, component: u64) -> T
    where
        F: Fn(RandomEvent) -> T,
    {
        (self.evaluate)(self.prefix.event(item, component))
    }
}

#[cfg(all(test, feature = "deferred"))]
#[test]
fn cuda_normal_requires_a_compatible_build() -> Result<(), RandomError> {
    use super::Stream;
    use crate::compute::{Gpu, Required};
    let noise = Purpose::named("noise").standard_normal_f64(NormalTransform::Cuda);
    let experiment =
        ExperimentRng::splitmix64_v1(17, [Stream::paired("a", 0, "pair")], [noise.purpose()])?;
    let sample = experiment.bind("a", 0, noise)?;
    let expected = if cfg!(feature = "cuda") {
        Ok(Required(Gpu))
    } else {
        Err(RandomError::IncompatiblePlacement)
    };
    assert_eq!(sample.placement(), expected);
    Ok(())
}
