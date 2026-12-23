//! Closed request adapters keep resident values and mutable aliases private.
use super::PreparedObservation;
use crate::{
    Result,
    execution::MathematicalObject,
    preparation::{CollectionBindings, ReadPlan, value::NativeObservation},
};
use std::sync::Arc;

/// A retained mathematical object or a measurement prepared for the same state.
/// Applications use this capability through `observe`; external libraries describe
/// their measurements with ObservationDefinition instead of implementing this trait.
#[allow(private_bounds)]
pub trait ObservationTarget: Sealed<Self::Observation> {
    /// Independent owned observation, preserving its mathematical role.
    type Observation;
}
pub(crate) trait Sealed<Output> {
    fn request<'a>(&'a self, bindings: &Arc<CollectionBindings>) -> Result<ObservationRequest<'a>>;
    fn convert(&self, value: NativeObservation) -> Result<Output>;
}
impl<T: MathematicalObject + ?Sized> ObservationTarget for T {
    type Observation = <T as MathematicalObject>::Observation;
}
impl<T: MathematicalObject + ?Sized> Sealed<<T as MathematicalObject>::Observation> for T {
    fn request<'a>(&'a self, bindings: &Arc<CollectionBindings>) -> Result<ObservationRequest<'a>> {
        Ok(ObservationRequest::Root(
            bindings.slot(self.object_key(), self.object_requirements())?,
        ))
    }
    fn convert(&self, value: NativeObservation) -> Result<<T as MathematicalObject>::Observation> {
        self.observation_from(value)
    }
}
impl<T> ObservationTarget for PreparedObservation<T> {
    type Observation = T;
}
impl<T> Sealed<T> for PreparedObservation<T> {
    fn request<'a>(&'a self, bindings: &Arc<CollectionBindings>) -> Result<ObservationRequest<'a>> {
        if !Arc::ptr_eq(bindings, &self.bindings) {
            return Err(crate::Error::new(
                crate::ErrorKind::Execution,
                "observation was prepared for a different state's numerical bindings",
            ));
        }
        Ok(ObservationRequest::Read(&self.plan))
    }
    fn convert(&self, value: NativeObservation) -> Result<T> {
        Ok((self.convert)(value))
    }
}

/// One admitted compute observation; derived outputs remain private and transient.
pub(crate) enum ObservationRequest<'a> {
    Root(usize),
    Read(&'a Arc<ReadPlan>),
}
