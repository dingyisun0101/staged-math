//! Storage selected for a domain by one model-wide resolution.
use crate::{
    ComplexValue, Encoding, Integer, Number, Real, Result, Scalar,
    compute::{Binding, Manifest, Precision, StorageDomain},
};
use std::marker::PhantomData;

/// An immutable witness for the representation chosen by the planner.
/// Obtain one from the numerical binding or in a [crate::RealProgram].
///
/// ```compile_fail
/// let _ = staged_math::Scalar::<staged_math::Real, f32>::declare();
/// ```
/// ```compile_fail
/// let _ = staged_math::Scalar::<staged_math::Real>::select_representation(staged_math::compute::Required(staged_math::F32));
/// ```
#[derive(Clone, Copy)]
pub struct Slots<T>(Manifest, PhantomData<fn(T) -> T>);
impl<T: Number> StorageDomain for Slots<T> {
    type Value = T;
    fn precision(&self) -> Option<Precision> {
        Some(self.0.precision())
    }
}
impl<R: Number<Domain = Real>> From<Binding<R>> for Slots<R> {
    fn from(fields: Binding<R>) -> Self {
        Self::new(fields.manifest())
    }
}
impl<R: Number<Domain = Real>> Slots<R> {
    /// Use the same component representation for both complex components.
    pub fn complex(self) -> Slots<ComplexValue<R>>
    where
        ComplexValue<R>: Number,
    {
        Slots::new(self.0)
    }
}
/// Exact integers have a representation independent of the real group.
pub fn integers<T: Number<Domain = Integer>>(manifest: Manifest, _: Encoding<T>) -> Slots<T> {
    Slots::new(manifest)
}
impl<T: Number> Slots<T> {
    pub(crate) fn new(manifest: Manifest) -> Self {
        Self(manifest, PhantomData)
    }
    /// The group's resolved manifest.
    pub fn manifest(self) -> Manifest {
        self.0
    }
    /// A scalar in this group.
    pub fn scalar(self) -> Result<Scalar<T::Domain, T>> {
        Scalar::resolve(self)
    }
    /// A tensor with ordered axes.
    #[cfg(feature = "tensor")]
    pub fn tensor<'a>(
        self,
        axes: impl IntoIterator<Item = &'a crate::Axis>,
    ) -> Result<crate::Tensor<T::Domain, T>> {
        crate::Tensor::resolve(self, axes)
    }
    /// A vector in this group.
    #[cfg(feature = "tensor")]
    pub fn vector(self, axis: &crate::Axis) -> Result<crate::Vector<T::Domain, T>> {
        crate::Vector::from_tensor(self.tensor([axis])?)
    }
    /// A matrix in this group.
    #[cfg(feature = "tensor")]
    pub fn matrix(
        self,
        rows: &crate::Axis,
        columns: &crate::Axis,
    ) -> Result<crate::Matrix<T::Domain, T>> {
        crate::Matrix::from_tensor(self.tensor([rows, columns])?)
    }
}
