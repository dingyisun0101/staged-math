//! Publishes a consumed private result while preserving the canonical owner and aliases.
use super::{element::Element, runtime::NativeValue};
use staged_compute::{Error, KernelContext, Phase, Result};
use std::sync::Arc;

/// Replaces a complete dense allocation only after the closed producer and alias
/// checks have succeeded. The caller consumes the result, so its old payload can
/// never be read as the computed result afterward. Selected, shared and structured
/// results retain ordinary logical copy semantics. Admission remains accurate:
/// both allocations have the same represented element count, before and after swap.
#[cfg(feature = "cpu")]
pub(super) fn replace_checked<R: Element>(
    context: &KernelContext<'_>,
    source: &NativeValue<R>,
    destination: &NativeValue<R>,
) -> Result<bool> {
    if source.layout.contiguous_range() != Some(0..source.layout.len())
        || destination.layout.contiguous_range() != Some(0..destination.layout.len())
        || source.layout.len() != destination.layout.len()
        || Arc::strong_count(&source.owner) != 1
        || Arc::ptr_eq(&source.owner, &destination.owner)
    {
        return Ok(false);
    }
    let input = context.host(&source.owner)?;
    let target = context.host(&destination.owner)?;
    #[cfg(feature = "cuda")]
    {
        input.synchronize(context)?;
        target.synchronize(context)?;
    }
    let mut values = input.values.write().map_err(|_| {
        Error::new(
            Phase::Execution,
            "private result allocation lock was poisoned",
        )
    })?;
    let mut output = target
        .values
        .write()
        .map_err(|_| Error::new(Phase::Execution, "destination allocation lock was poisoned"))?;
    // A contiguous prefix is still a view, even when its base is zero.
    // Its backing vector is larger, so preserve ordinary selected copying.
    if values.len() != source.layout.len() || output.len() != destination.layout.len() {
        return Ok(false);
    }
    // The allocation identity is unchanged: every retained alias still sees
    // this same target. Coherence and facts follow the existing guarded-write rule.
    input.invalidate();
    target.invalidate();
    std::mem::swap(&mut *values, &mut *output);
    Ok(true)
}
