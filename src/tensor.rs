use crate::{
    Domain, Error, Result,
    compute::{Field, Inputs, Source},
};
use std::sync::Arc;

/// Axis clones share identity. A new axis of equal length remains unrelated.
#[derive(Clone, Debug)]
pub struct Axis(Arc<usize>);

impl Axis {
    /// Declare a nonempty axis.
    pub fn with_length(n: usize) -> Result<Self> {
        if n == 0 {
            return Err(Error::ShapeMismatch);
        }
        Ok(Self(Arc::new(n)))
    }
    /// Fixed number of labels on the axis.
    pub fn length(&self) -> usize {
        *self.0
    }
}
impl PartialEq for Axis {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for Axis {}

/// A tensor holds only ordered axes and one compute identity. Runs own all data.
pub struct Tensor<D: Domain> {
    axes: Box<[Axis]>,
    pub(crate) field: Field<D::Repr>,
}
impl<D: Domain> Tensor<D> {
    /// Declare the ordered dimensions at their final extents.
    pub fn declare<'a>(axes: impl IntoIterator<Item = &'a Axis>) -> Result<Self> {
        let axes: Box<[_]> = axes.into_iter().cloned().collect();
        let shape: Vec<_> = axes.iter().map(Axis::length).collect();
        Ok(Self {
            axes,
            field: Field::new(shape)?,
        })
    }
    /// Axis order determines rank and alignment.
    pub fn axes(&self) -> &[Axis] {
        &self.axes
    }
    /// The original declaration without additional write authority.
    pub fn field(&self) -> &Field<D::Repr> {
        &self.field
    }
}

/// A rank-one mathematical role over the shared tensor storage.
pub struct Vector<D: Domain>(pub(crate) Tensor<D>);
impl<D: Domain> Vector<D> {
    /// Declare on an existing shared axis.
    pub fn declare(axis: &Axis) -> Result<Self> {
        Ok(Self(Tensor::declare([axis])?))
    }
    /// Check rank when transferring a tensor into its vector role, preserving identity.
    pub fn from_tensor(tensor: Tensor<D>) -> Result<Self> {
        if tensor.axes.len() != 1 {
            return Err(Error::ShapeMismatch);
        }
        Ok(Self(tensor))
    }
    /// Borrow the underlying tensor without copying.
    pub fn tensor(&self) -> &Tensor<D> {
        &self.0
    }
    /// The sole axis of this vector.
    pub fn axis(&self) -> &Axis {
        &self.0.axes[0]
    }
    /// Bind an exact-length host source.
    pub fn bind(&self, inputs: &mut Inputs, values: impl Source<D::Repr>) -> Result<()> {
        inputs.bind(self.field(), values)
    }
    /// Compute identity used for observing this vector.
    pub fn field(&self) -> &Field<D::Repr> {
        self.0.field()
    }
    /// Pairing requires identity as well as equal extents.
    pub fn check_alignment(&self, other: &Self) -> Result<()> {
        if self.axis() != other.axis() {
            return Err(Error::Kernel("unrelated vector axes"));
        }
        Ok(())
    }
}
