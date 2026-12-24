//! CUDA provider boundary. Keep the stream seed a launch argument so a
//! provider can reuse one compiled implementation across all replicates.
use super::{BoundSample, NormalTransform, RandomError, sampling::Recipe};

/// Checked device code and the resolved seed for this launch.
pub struct CudaSample {
    source: String,
    seed: u64,
}

impl CudaSample {
    /// Append this function after [super::INDEXED_CUDA] once per kernel slot.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Supply this u64 as the first argument of the generated function.
    pub fn seed(&self) -> u64 {
        self.seed
    }
}

impl<F> BoundSample<F> {
    /// Admit a CUDA sampler and generate staged_random_v1::sample_SLOT
    /// taking (seed, step, item, component) as four U64s. Bounded sampling
    /// takes one additional U64 output reference and returns IndexStatus.
    /// Use a distinct numeric slot for each sampler in the same source file.
    pub fn cuda(&self, slot: u32) -> Result<CudaSample, RandomError> {
        if self.required == Some(NormalTransform::Host) {
            return Err(RandomError::IncompatiblePlacement);
        }
        Ok(CudaSample {
            seed: self.seed,
            source: generate(self.recipe, self.purpose, slot),
        })
    }
}

pub(super) fn generate(recipe: Recipe, purpose: u64, slot: u32) -> String {
    let (output, extra, call) = match recipe {
        Recipe::Word(d) => ("U64", "", format!("word({d}ULL)")),
        Recipe::Unit32(d) => ("float", "", format!("unit_f32({d}ULL)")),
        Recipe::Unit64(d) => ("double", "", format!("unit_f64({d}ULL)")),
        Recipe::Index(n) => (
            "IndexStatus",
            ", U64& index",
            format!("uniform_index({n}ULL, index)"),
        ),
        Recipe::Normal32(_) => ("float", "", String::from("standard_normal_f32()")),
        Recipe::Normal64(_) => ("double", "", String::from("standard_normal_f64()")),
    };
    format!(
        "namespace staged_random_v1 {{\n\
             __device__ __forceinline__ Step step_{slot}(U64 seed, U64 step) {{\n\
             return at(seed, step, {purpose}ULL);\n\
             }}\n\
             __device__ __forceinline__ {output} sample_{slot}(Step prefix, U64 item, U64 component{extra}) {{\n\
             return prefix.event(item, component).{call};\n\
             }}\n\
             __device__ __forceinline__ {output} sample_{slot}(U64 seed, U64 step, U64 item, U64 component{extra}) {{\n\
             return sample_{slot}(step_{slot}(seed,step),item,component{forward});\n\
             }}\n}}\n",
        forward = if extra.is_empty() { "" } else { ",index" }
    )
}
