//! Measurement recipes contain effects only as private computations, never commits.
use crate::{
    Error, ErrorKind, Result,
    execution::{MathematicalObject, Update, UpdateKind},
    preparation::{CollectionBindings, ReadPlan, value::NativeObservation},
};
use std::sync::Arc;

/// One read-only result described using the same checked numerical operation as an update.
/// The destination defines the result's mathematical role; it is never modified.
pub struct ObservationDefinition<Output> {
    pub(crate) update: Update,
    pub(crate) convert: fn(NativeObservation) -> Output,
}
/// A numeric expression already describes its result. No dummy destination or
/// update command is needed to prepare it as a read-only measurement.
#[allow(private_bounds)]
impl<O> From<&O> for ObservationDefinition<O::Observation>
where
    O: MathematicalObject + super::super::object::NumericalObservation,
{
    fn from(object: &O) -> Self {
        let values = object.capture();
        Self {
            update: Update {
                kind: UpdateKind::Assignment {
                    destination: values.clone(),
                    values,
                },
            },
            convert: O::from_observation,
        }
    }
}
impl<Output> ObservationDefinition<Output> {
    /// Captures one numeric result without filling it or executing its update.
    /// Multi-result kernels require an explicit result selection and are rejected
    /// here until their read-only publication contract is available.
    #[allow(private_bounds)]
    pub fn declare<O>(update: impl Into<Update>, result: &O) -> Result<Self>
    where
        O: MathematicalObject<Observation = Output> + super::super::object::NumericalObservation,
    {
        let update = update.into();
        let outputs = match &update.kind {
            UpdateKind::Assignment { destination, .. } => std::slice::from_ref(destination),
            UpdateKind::Kernel(kernel) => kernel.outputs.as_slice(),
        };
        if outputs.len() != 1 || outputs[0].identity.key != result.object_key() {
            return Err(Error::new(
                ErrorKind::Domain,
                "a read-only observation requires exactly its declared numerical result",
            ));
        }
        Ok(Self {
            update,
            convert: O::from_observation,
        })
    }
}

/// A typed measurement bound once to one prepared state's exact numerical bindings.
/// It can be reused by independent runs of that preparation. Provider caches belong
/// to each run; observing never commits the described update or advances a clock.
pub struct PreparedObservation<Output> {
    pub(crate) plan: Arc<ReadPlan>,
    pub(crate) bindings: Arc<CollectionBindings>,
    pub(crate) convert: fn(NativeObservation) -> Output,
}
