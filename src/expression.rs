//! Typed expression composition. A chain collects reads and logical operations,
//! then lowers once to a measurement or to a scoped transition write.
use crate::{
    Domain, Error, ExactFrom, IntoDomain, NewObject, Number, Result, ResultIn, Scalar, ThisObject,
    compute::{Measurement, ReadSet, Reader, Selection, State},
};

/// A typed component of a fused calculation. Reads are flattened once and decoded
/// once per dispatch. The numerical loop sees only immutable typed slices.
pub trait Node: Send + Sync + 'static {
    type Value: Number;
    type Reads: ReadSet;
    fn reads(&self) -> Self::Reads;
    fn at(&self, inputs: <Self::Reads as ReadSet>::Slices<'_>, i: usize) -> Result<Self::Value>;
}

pub struct Input<T: Number>(pub(super) Reader<T>, pub(super) bool);
impl<T: Number> Node for Input<T> {
    type Value = T;
    type Reads = Reader<T>;
    fn reads(&self) -> Self::Reads {
        self.0.clone()
    }
    fn at(&self, data: &[T], i: usize) -> Result<T> {
        let x = data[if self.1 { 0 } else { i }];
        x.valid()
            .then_some(x)
            .ok_or(Error::Kernel("invalid mathematical input"))
    }
}

pub struct Constant<T: Number>(T);
impl<T: Number> Node for Constant<T> {
    type Value = T;
    type Reads = ();
    fn reads(&self) {}
    fn at(&self, (): (), _: usize) -> Result<T> {
        Ok(self.0)
    }
}

/// Only a scalar with the same numerical type or a domain literal is admissible.
pub trait ScalarOperand<T: Number> {
    #[doc(hidden)]
    type Expression: Node<Value = T>;
    #[doc(hidden)]
    fn operand(&self) -> Result<Self::Expression>;
}
impl<D: Domain, T: Number<Domain = D>> ScalarOperand<T> for Scalar<D, T> {
    type Expression = Input<T>;
    fn operand(&self) -> Result<Input<T>> {
        Ok(Input(self.field().reader(), true))
    }
}

/// An unbound real literal. A real operand determines its first representation.
pub struct RealLiteral(#[doc(hidden)] pub &'static str);
/// An unbound integer literal. An integer operand determines its first representation.
pub struct IntegerLiteral(#[doc(hidden)] pub &'static str);

/// Supply a real literal directly in the chain's representation.
#[macro_export]
macro_rules! real {
    ($x:literal) => {
        $crate::RealLiteral(stringify!($x))
    };
}
/// Supply an exact integer literal in the chain's representation.
#[macro_export]
macro_rules! integer {
    ($x:literal) => {
        $crate::IntegerLiteral(stringify!($x))
    };
}

macro_rules! literals {
    (real $t:ty) => {
        impl ScalarOperand<$t> for RealLiteral {
            type Expression = Constant<$t>;
            fn operand(&self) -> Result<Self::Expression> {
                let text = self.0.replace(['_', ' '], "");
                let err = || Error::Kernel("real literal outside representation");
                let value = text.parse::<$t>().map_err(|_| err())?;
                if !value.is_finite() {
                    return Err(err());
                }
                if !text.contains(['.', 'e', 'E']) {
                    let exact = text.parse::<i128>().map_err(|_| err())?;
                    if value as i128 != exact || value >= i128::MAX as $t {
                        return Err(err());
                    }
                }
                Ok(Constant(value))
            }
        }
    };
    (integer $t:ty) => {
        impl ScalarOperand<$t> for IntegerLiteral {
            type Expression = Constant<$t>;
            fn operand(&self) -> Result<Self::Expression> {
                self.0
                    .replace(['_', ' '], "")
                    .parse::<$t>()
                    .map(Constant)
                    .map_err(|_| Error::Kernel("integer literal outside representation"))
            }
        }
    };
}
literals!(real f32);
literals!(real f64);
literals!(integer i32);
literals!(integer i64);
literals!(integer u32);
literals!(integer u64);

/// Pointwise arithmetic, in written order. A failed operation identifies itself.
#[derive(Clone, Copy)]
pub enum Arithmetic {
    Add,
    Subtract,
    Multiply,
    Divide,
}
pub struct Binary<A, B>(A, B, Arithmetic, &'static str);
impl<A: Node, B: Node<Value = A::Value>> Node for Binary<A, B> {
    type Value = A::Value;
    type Reads = (A::Reads, B::Reads);
    fn reads(&self) -> Self::Reads {
        (self.0.reads(), self.1.reads())
    }
    fn at(&self, (a, b): <Self::Reads as ReadSet>::Slices<'_>, i: usize) -> Result<Self::Value> {
        let left = self.0.at(a, i)?;
        let right = self.1.at(b, i)?;
        match self.2 {
            Arithmetic::Add => left.sum(right),
            Arithmetic::Subtract => left.difference(right),
            Arithmetic::Multiply => left.product(right),
            Arithmetic::Divide => left.quotient(right),
        }
        .ok_or(Error::Kernel(self.3))
    }
}

/// Preserve the source's reads while changing its result type explicitly.
pub struct Convert<A: Node, T: Number>(A, fn(A::Value) -> Option<T>, &'static str);
impl<A: Node, T: Number> Node for Convert<A, T> {
    type Value = T;
    type Reads = A::Reads;
    fn reads(&self) -> Self::Reads {
        self.0.reads()
    }
    fn at(&self, data: <Self::Reads as ReadSet>::Slices<'_>, i: usize) -> Result<T> {
        (self.1)(self.0.at(data, i)?).ok_or(Error::Kernel(self.2))
    }
}

/// One logical scalar result.
pub struct Single;
/// A borrowed write target, constructible only from scoped state.
pub struct Write<'a, 'd, T: Number>(pub(super) &'a mut State<'d, T>);

/// A pending calculation with one destination. Construction errors are reported
/// at finish. No failed chain can publish a partial transition.
#[must_use = "finish the declaration"]
pub struct Chain<N, K, D> {
    pub(super) manifest: crate::compute::Manifest,
    pub(super) node: Result<N>,
    pub(super) kind: K,
    destination: D,
    pub(super) initial: bool,
    pub(super) operations: Vec<&'static str>,
}

macro_rules! scalar_operations {
    ($($name:ident $op:ident),*)=>{$(
        #[doc=concat!("Append `",stringify!($name),"` in the exact current domain and representation.")]
        pub fn $name<A:ScalarOperand<N::Value>>(self,operand:&A)->Chain<Binary<N,A::Expression>,K,D>{
            self.binary(operand.operand(),Arithmetic::$op,stringify!($name))
        }
    )*}
}
impl<N: Node, K, D> Chain<N, K, D> {
    pub(super) fn start(
        manifest: crate::compute::Manifest,
        node: N,
        kind: K,
        destination: D,
    ) -> Self {
        Self {
            manifest,
            node: Ok(node),
            kind,
            destination,
            operations: Vec::new(),
            initial: false,
        }
    }
    pub(super) fn then<B: Node>(
        self,
        name: &'static str,
        make: impl FnOnce(N) -> Result<B>,
    ) -> Chain<B, K, D> {
        let mut operations = self.operations;
        operations.push(name);
        Chain {
            manifest: self.manifest,
            node: self.node.and_then(make),
            kind: self.kind,
            destination: self.destination,
            initial: self.initial,
            operations,
        }
    }
    pub(super) fn binary<B: Node<Value = N::Value>>(
        self,
        right: Result<B>,
        op: Arithmetic,
        name: &'static str,
    ) -> Chain<Binary<N, B>, K, D> {
        self.then(name, |left| Ok(Binary(left, right?, op, name)))
    }
    scalar_operations!(scalar_addition Add,scalar_subtraction Subtract,scalar_multiplication Multiply,scalar_division Divide);
}

/// A chain whose next value is a checked inclusion or restriction.
pub type DomainChain<N, D, K> =
    Chain<Convert<N, <<N as Node>::Value as IntoDomain<D>>::Output>, K, NewObject>;

impl<N: Node, K> Chain<N, K, NewObject> {
    /// Snapshot the complete result at instantiation.
    pub fn at_initialization(mut self) -> Self {
        self.initial = true;
        self
    }

    /// Explicitly change mathematical domain, checking exactness at evaluation.
    pub fn into_domain<D: Domain>(self) -> DomainChain<N, D, K>
    where
        N::Value: IntoDomain<D>,
    {
        self.then("into_domain", |n| {
            Ok(Convert(
                n,
                <N::Value as IntoDomain<D>>::convert,
                "inexact domain conversion",
            ))
        })
    }
    /// Explicitly change width or signedness inside the current domain.
    pub fn into_representation<T: ExactFrom<N::Value>>(self) -> Chain<Convert<N, T>, K, NewObject> {
        self.then("into_representation", |n| {
            Ok(Convert(
                n,
                T::exact_from,
                "inexact representation conversion",
            ))
        })
    }
}

impl<N: Node> Chain<N, Single, NewObject> {
    /// Finish an independently observable scalar without evaluating it.
    pub fn finish(self) -> Result<Measurement<N::Value>> {
        let n = self.node?;
        let result = self
            .manifest
            .measure("scalar expression", n.reads(), move |inputs| {
                n.at(inputs, 0)
            })
            .with_operations(self.operations);
        Ok(if self.initial {
            result.at_initialization()
        } else {
            result
        })
    }
}

impl<N: Node, K> Chain<N, K, Write<'_, '_, N::Value>> {
    /// Register one write. If an element fails, the entire step stays unpublished.
    pub fn finish(self) -> Result<()> {
        let n = self.node?;
        self.destination
            .0
            .update_chain(self.operations, n.reads(), move |_, inputs, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = n.at(inputs, i)?;
                }
                Ok(())
            })
    }
}

impl<D: Domain, T: Number<Domain = D>> ResultIn<NewObject> for &Scalar<D, T> {
    type Chain = Chain<Input<T>, Single, NewObject>;
    fn result_in(self, destination: NewObject) -> Self::Chain {
        Chain::start(
            self.field().manifest(),
            Input(self.field().reader(), true),
            Single,
            destination,
        )
    }
}

/// Temporary authority to update one scalar in a transition.
pub struct ScalarState<'a, T: Number>(pub(super) State<'a, T>);
impl<T: Number> ScalarState<'_, T> {
    /// Restrict subsequent operations on this scalar.
    pub fn select_device(&mut self, device: Selection) -> &mut Self {
        self.0.select_device(device);
        self
    }
}
impl<T: Number> ScalarOperand<T> for ScalarState<'_, T> {
    type Expression = Input<T>;
    fn operand(&self) -> Result<Input<T>> {
        Ok(Input(self.0.read().reader(), true))
    }
}
impl<'a, 'd, T: Number> ResultIn<ThisObject> for &'a mut ScalarState<'d, T> {
    type Chain = Chain<Input<T>, Single, Write<'a, 'd, T>>;
    fn result_in(self, _: ThisObject) -> Self::Chain {
        Chain::start(
            self.0.read().manifest(),
            Input(self.0.read().reader(), true),
            Single,
            Write(&mut self.0),
        )
    }
}
