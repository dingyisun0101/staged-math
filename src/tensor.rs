use crate::{
    Domain, Encoding, Error, Number, Result,
    compute::{Field, Inputs, Selection, Source, State, Target, TargetScope},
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

/// An ordered list of axes and one compute identity. Runs own all data.
///
/// A typed tensor operation never promotes its argument.
///
/// ```compile_fail
/// use staged_math::{Axis, NewObject, Real, ResultIn, Tensor};
/// let a = Axis::with_length(2).unwrap();
/// let x = Tensor::<Real, f32>::declare([&a]).unwrap();
/// let y = Tensor::<Real>::declare([&a]).unwrap();
/// (&y).result_in(NewObject).tensor_addition(&x).finish().unwrap();
/// ```
///
/// Checked views cannot become write targets.
///
/// ```compile_fail
/// use staged_math::{Axis, Real, Tensor, compute::Transition};
/// let a = Axis::with_length(2).unwrap();
/// let x = Tensor::<Real>::declare([&a,&a]).unwrap();
/// let mut view = x.as_matrix().unwrap();
/// Transition::ordered(&mut view, |_| Ok(())).unwrap();
/// ```
pub struct Tensor<D: Domain, T: Number<Domain = D> = <D as Domain>::Repr> {
    pub(super) axes: Arc<[Axis]>,
    pub(crate) field: Field<T>,
}
impl<D: Domain> Tensor<D> {
    /// Declare a field at the chosen width. Every supported token is available on the host.
    pub fn select_representation<'a, T: Number<Domain = D>>(
        axes: impl IntoIterator<Item = &'a Axis>,
        policy: Selection<Encoding<T>>,
    ) -> Result<Tensor<D, T>> {
        crate::binding::check_typed_selection(policy)?;
        Tensor::declare(axes)
    }
}
impl<D: Domain, T: Number<Domain = D>> Tensor<D, T> {
    /// Declare ordered dimensions at their final extents.
    pub fn declare<'a>(axes: impl IntoIterator<Item = &'a Axis>) -> Result<Self> {
        let axes: Arc<[_]> = axes.into_iter().cloned().collect();
        let shape: Vec<_> = axes.iter().map(Axis::length).collect();
        Ok(Self {
            axes,
            field: Field::new(shape)?,
        })
    }
    /// Key for offering this declaration's concrete representation to preparation.
    pub fn representation(&self) -> crate::Representation<D> {
        Encoding::<T>::TYPE.key()
    }
    /// Axis order determines rank and alignment.
    pub fn axes(&self) -> &[Axis] {
        &self.axes
    }
    /// Require the same ordered axis identities, independent of equal sizes.
    /// An explicit permutation is a separate operation.
    pub fn check_alignment(&self, other: &Self) -> Result<()> {
        if self.axes != other.axes {
            return Err(Error::Kernel("unrelated tensor axes"));
        }
        Ok(())
    }
    /// Number of axes. An empty axis list describes one element.
    pub fn rank(&self) -> usize {
        self.axes.len()
    }
    /// The original declaration without additional write authority.
    pub fn field(&self) -> &Field<T> {
        &self.field
    }
    /// Bind a flat buffer with the last axis varying fastest.
    pub fn bind(&self, inputs: &mut Inputs, values: impl Source<T>) -> Result<()> {
        let data = values.into_values();
        if !data.iter().all(|x| x.valid()) {
            return Err(Error::Kernel("invalid tensor value"));
        }
        inputs.bind_shaped(&self.field, self.field.shape(), data)
    }
    /// Check the vector role and borrow the existing identity.
    pub fn as_vector(&self) -> Result<VectorView<'_, D, T>> {
        if self.rank() != 1 {
            return Err(Error::ShapeMismatch);
        }
        Ok(VectorView(self))
    }
    /// Check the matrix role and borrow the existing identity.
    pub fn as_matrix(&self) -> Result<MatrixView<'_, D, T>> {
        if self.rank() != 2 {
            return Err(Error::ShapeMismatch);
        }
        Ok(MatrixView(self))
    }
}

/// Temporary authority to update one tensor without changing its axes.
pub struct TensorState<'a, T: Number>(pub(super) State<'a, T>, pub(super) Arc<[Axis]>);
impl<'a, T: Number> TensorState<'a, T> {
    /// Hand this scoped target to a custom compute kernel after checking its
    /// axes. The operation owner must check the domain of inputs and results.
    /// This consumes the tensor state and preserves its write scope and type.
    ///
    /// ```compile_fail
    /// use staged_math::{Axis, Real, Tensor, compute::Transition};
    /// let a = Axis::with_length(2).unwrap();
    /// let mut x = Tensor::<Real>::declare([&a]).unwrap();
    /// let mut escaped = None;
    /// Transition::ordered(&mut x, |state| {
    ///     escaped = Some(state.into_compute());
    ///     Ok(())
    /// }).unwrap();
    /// ```
    pub fn into_compute(self) -> State<'a, T> {
        self.0
    }

    /// Restrict subsequent operations on this state.
    pub fn select_device(&mut self, selection: Selection) -> &mut Self {
        self.0.select_device(selection);
        self
    }
    /// Axis identities of the original declaration.
    pub fn axes(&self) -> &[Axis] {
        &self.1
    }
}

impl<D: Domain, T: Number<Domain = D>> Target for Tensor<D, T> {
    type Handle<'a> = TensorState<'a, T>;
    fn open_target<'a>(&mut self, scope: TargetScope<'a>) -> Self::Handle<'a> {
        TensorState(scope.bind(&mut self.field), self.axes.clone())
    }
}

/// Mathematical roles forward binding and write authority to one tensor.
/// A borrowed view exposes only read operations.
macro_rules! role {
    ($role:ident, $view:ident, $check:ident, $rank:literal) => {
        #[doc=concat!("An owning rank-",stringify!($rank)," role over a tensor.")]
        pub struct $role<D: Domain, T: Number<Domain = D> = <D as Domain>::Repr>(
            pub(crate) Tensor<D, T>,
        );
        impl<D: Domain, T: Number<Domain = D>> $role<D, T> {
            /// Check the rank and take ownership without allocating a new field.
            pub fn from_tensor(tensor: Tensor<D, T>) -> Result<Self> {
                tensor.$check()?;
                Ok(Self(tensor))
            }
            /// Borrow the underlying tensor.
            pub fn tensor(&self) -> &Tensor<D, T> {
                &self.0
            }
            /// Borrow the original compute identity.
            pub fn field(&self) -> &Field<T> {
                self.0.field()
            }
            /// Bind the underlying tensor in row-major order.
            pub fn bind(&self, inputs: &mut Inputs, values: impl Source<T>) -> Result<()> {
                self.0.bind(inputs, values)
            }
        }
        impl<D: Domain, T: Number<Domain = D>> Target for $role<D, T> {
            type Handle<'a> = TensorState<'a, T>;
            fn open_target<'a>(&mut self, scope: TargetScope<'a>) -> Self::Handle<'a> {
                self.0.open_target(scope)
            }
        }
        #[doc=concat!("A checked, read-only rank-",stringify!($rank)," view.")]
        pub struct $view<'a, D: Domain, T: Number<Domain = D> = <D as Domain>::Repr>(
            &'a Tensor<D, T>,
        );
        impl<'a, D: Domain, T: Number<Domain = D>> $view<'a, D, T> {
            /// Borrow the same tensor without obtaining write authority.
            pub fn tensor(&self) -> &'a Tensor<D, T> {
                self.0
            }
            /// Borrow the shared compute identity.
            pub fn field(&self) -> &'a Field<T> {
                self.0.field()
            }
        }
    };
}
role!(Vector, VectorView, as_vector, 1);
role!(Matrix, MatrixView, as_matrix, 2);

impl<D: Domain, T: Number<Domain = D>> Vector<D, T> {
    /// Declare on an existing shared axis.
    pub fn declare(axis: &Axis) -> Result<Self> {
        Ok(Self(Tensor::declare([axis])?))
    }
    /// The sole axis of this vector.
    pub fn axis(&self) -> &Axis {
        &self.0.axes[0]
    }
    /// Pairing requires identity as well as equal extents.
    pub fn check_alignment(&self, other: &Self) -> Result<()> {
        if self.axis() != other.axis() {
            return Err(Error::Kernel("unrelated vector axes"));
        }
        Ok(())
    }
}

impl<D: Domain, T: Number<Domain = D>> Matrix<D, T> {
    /// Declare with row and column axes in that order.
    pub fn declare(rows: &Axis, columns: &Axis) -> Result<Self> {
        Ok(Self(Tensor::declare([rows, columns])?))
    }
}
