//! Tensor expressions. Validate axes while declaring the chain and carry only
//! indices, strides and typed slices through the numerical loop.
use crate::{
    Axis, Chain, Domain, Error, Matrix, MatrixView, NewObject, Number, Result, ResultIn, Tensor,
    TensorState, ThisObject, Vector, VectorView,
    compute::{Field, Measurement, ReadSet},
    expression::{Arithmetic, Binary, Input, Node, Write},
};
use std::{marker::PhantomData, sync::Arc};

mod private {
    pub trait Sealed {}
}
/// A tensor, mathematical role or scoped state with one exact element type.
pub trait TensorOperand<T: Number>: private::Sealed {
    #[doc(hidden)]
    fn parts(&self) -> (&Field<T>, &[Axis]);
}
/// A checked matrix role. A general rank-two tensor first needs a matrix view.
pub trait MatrixOperand<T: Number>: TensorOperand<T> {}

pub struct General;
pub struct MatrixRole;
pub struct Layout<Role>(Arc<[Axis]>, PhantomData<Role>);

impl<D: Domain, T: Number<Domain = D>> private::Sealed for Tensor<D, T> {}
impl<D: Domain, T: Number<Domain = D>> TensorOperand<T> for Tensor<D, T> {
    fn parts(&self) -> (&Field<T>, &[Axis]) {
        (self.field(), self.axes())
    }
}
impl<D: Domain, T: Number<Domain = D>> ResultIn<NewObject> for &Tensor<D, T> {
    type Chain = Chain<Input<T>, Layout<General>, NewObject>;
    fn result_in(self, destination: NewObject) -> Self::Chain {
        Chain::start(
            self.field.manifest(),
            Input(self.field.reader(), false),
            Layout(self.axes.clone(), PhantomData),
            destination,
        )
    }
}
macro_rules! role {
    ($ty:ty,$marker:ident) => {
        impl<D: Domain, T: Number<Domain = D>> private::Sealed for $ty {}
        impl<D: Domain, T: Number<Domain = D>> TensorOperand<T> for $ty {
            fn parts(&self) -> (&Field<T>, &[Axis]) {
                self.tensor().parts()
            }
        }
        impl<D: Domain, T: Number<Domain = D>> ResultIn<NewObject> for &$ty {
            type Chain = Chain<Input<T>, Layout<$marker>, NewObject>;
            fn result_in(self, destination: NewObject) -> Self::Chain {
                let t = self.tensor();
                Chain::start(
                    t.field.manifest(),
                    Input(t.field.reader(), false),
                    Layout(t.axes.clone(), PhantomData),
                    destination,
                )
            }
        }
    };
}
role!(Vector<D,T>,General);
role!(VectorView<'_, D, T>, General);
role!(Matrix<D,T>,MatrixRole);
role!(MatrixView<'_, D, T>, MatrixRole);
impl<D: Domain, T: Number<Domain = D>> MatrixOperand<T> for Matrix<D, T> {}
impl<D: Domain, T: Number<Domain = D>> MatrixOperand<T> for MatrixView<'_, D, T> {}

impl<T: Number> private::Sealed for TensorState<'_, T> {}
impl<T: Number> TensorOperand<T> for TensorState<'_, T> {
    fn parts(&self) -> (&Field<T>, &[Axis]) {
        (self.0.read(), self.axes())
    }
}
impl<'a, 'd, T: Number> ResultIn<ThisObject> for &'a mut TensorState<'d, T> {
    type Chain = Chain<Input<T>, Layout<General>, Write<'a, 'd, T>>;
    fn result_in(self, _: ThisObject) -> Self::Chain {
        Chain::start(
            self.0.read().manifest(),
            Input(self.0.read().reader(), false),
            Layout(self.1.clone(), PhantomData),
            Write(&mut self.0),
        )
    }
}

macro_rules! tensor_operations {
    ($($name:ident $op:ident),*)=>{$(
        #[doc=concat!("Apply `",stringify!($name),"` element by element on identical ordered axes.")]
        pub fn $name(self,rhs:&impl TensorOperand<N::Value>)->Chain<Binary<N,Input<N::Value>>,Layout<Role>,D>{
            let (field,axes)=rhs.parts();
            let right=if self.axes()==axes {
                Ok(Input(field.reader(),false))
            }else{
                Err(Error::Kernel(concat!(stringify!($name),": unrelated tensor axes")))
            };
            self.binary(right,Arithmetic::$op,stringify!($name))
        }
    )*}
}
impl<N: Node, Role, D> Chain<N, Layout<Role>, D> {
    /// Ordered axes of the current result.
    pub fn axes(&self) -> &[Axis] {
        &self.kind.0
    }
    tensor_operations!(tensor_addition Add,tensor_subtraction Subtract,tensor_multiplication Multiply,tensor_division Divide);
}

fn elements(axes: &[Axis]) -> Result<usize> {
    axes.iter().try_fold(1usize, |n, a| {
        n.checked_mul(a.length()).ok_or(Error::SizeOverflow)
    })
}

impl<N: Node, Role> Chain<N, Layout<Role>, NewObject> {
    /// Change one axis by supplying the source index of every destination entry.
    /// Only a bijection over equal extents is admissible.
    pub fn align_axis(
        mut self,
        position: usize,
        target: &Axis,
        order: impl Into<Box<[usize]>>,
    ) -> Chain<Aligned<N>, Layout<Role>, NewObject> {
        let order = order.into();
        let axes = Arc::make_mut(&mut self.kind.0);
        let validate = || {
            let source = axes.get(position).ok_or(Error::ShapeMismatch)?;
            if source.length() != target.length() || order.len() != source.length() {
                return Err(Error::ShapeMismatch);
            }
            let mut seen = vec![false; order.len()];
            for &index in &order {
                if index >= seen.len() || seen[index] {
                    return Err(Error::Kernel("align_axis requires a permutation"));
                }
                seen[index] = true;
            }
            elements(&axes[position + 1..])
        };
        let stride = validate();
        if stride.is_ok() {
            axes[position] = target.clone();
        }
        self.then("align_axis", |source| {
            Ok(Aligned {
                source,
                order,
                stride: stride?,
            })
        })
    }
    /// Record a row-major tensor result. The executor allocates the output once
    /// per evaluation, irrespective of the number of operations in this chain.
    pub fn finish(self) -> Result<Measurement<Vec<N::Value>>> {
        let n = self.node?;
        let result = self
            .manifest
            .array(
                "tensor expression",
                n.reads(),
                elements(&self.kind.0)?,
                move |inputs, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = n.at(inputs, i)?;
                    }
                    Ok(())
                },
            )?
            .with_operations(self.operations);
        Ok(if self.initial {
            result.at_initialization()
        } else {
            result
        })
    }
}

pub struct Aligned<N> {
    source: N,
    order: Box<[usize]>,
    stride: usize,
}
impl<N: Node> Node for Aligned<N> {
    type Value = N::Value;
    type Reads = N::Reads;
    fn reads(&self) -> Self::Reads {
        self.source.reads()
    }
    fn at(&self, inputs: <Self::Reads as ReadSet>::Slices<'_>, i: usize) -> Result<Self::Value> {
        let j = (i / self.stride) % self.order.len();
        self.source
            .at(inputs, i - j * self.stride + self.order[j] * self.stride)
    }
}

impl<N: Node> Chain<N, Layout<MatrixRole>, NewObject> {
    /// Multiply two matrices, contracting the shared inner axis in increasing order.
    ///
    /// ```compile_fail
    /// use staged_math::{Axis,Matrix,NewObject,Real,ResultIn,Tensor};
    /// let a=Axis::with_length(2).unwrap();
    /// let x=Matrix::<Real>::declare(&a,&a).unwrap();
    /// let y=Tensor::<Real>::declare([&a,&a]).unwrap();
    /// (&x).result_in(NewObject).matrix_multiplication(&y).finish().unwrap();
    /// ```
    pub fn matrix_multiplication(
        mut self,
        rhs: &impl MatrixOperand<N::Value>,
    ) -> Chain<Product<N>, Layout<MatrixRole>, NewObject> {
        let (field, axes) = rhs.parts();
        let aligned = self.axes()[1] == axes[0];
        if aligned {
            Arc::make_mut(&mut self.kind.0)[1] = axes[1].clone();
        }
        let size = elements(self.axes());
        self.then("matrix_multiplication", |left| {
            if !aligned {
                return Err(Error::Kernel("unrelated contraction axes"));
            }
            size?;
            Ok(Product {
                left,
                right: Input(field.reader(), false),
                inner: axes[0].length(),
                columns: axes[1].length(),
            })
        })
    }
}

pub struct Product<N: Node> {
    left: N,
    right: Input<N::Value>,
    inner: usize,
    columns: usize,
}
impl<N: Node> Node for Product<N> {
    type Value = N::Value;
    type Reads = (N::Reads, <Input<N::Value> as Node>::Reads);
    fn reads(&self) -> Self::Reads {
        (self.left.reads(), self.right.reads())
    }
    fn at(&self, (a, b): <Self::Reads as ReadSet>::Slices<'_>, i: usize) -> Result<Self::Value> {
        let row = i / self.columns;
        let column = i % self.columns;
        let error = || Error::Kernel("matrix_multiplication");
        let term = |k| {
            let x = self.left.at(a, row * self.inner + k)?;
            let y = self.right.at(b, k * self.columns + column)?;
            x.product(y).ok_or_else(error)
        };
        // Axes are nonempty. Starting at the first product avoids an extra
        // addition of a synthetic zero, preserving signed zero.
        let mut sum = term(0)?;
        for k in 1..self.inner {
            sum = sum.sum(term(k)?).ok_or_else(error)?;
        }
        Ok(sum)
    }
}
