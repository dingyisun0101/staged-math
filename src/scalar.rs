//! A scalar declaration fixes one mathematical domain and one exact storage type.
use crate::{
    Domain, Encoding, Number, Result,
    compute::{Field, Inputs, Selection, State, Target},
    expression::ScalarState,
};

/// A rank-zero field. The second parameter can constrain the first binding's width.
///
/// ```compile_fail
/// use staged_math::{Scalar,Real,compute::Inputs};
/// let c=Scalar::<Real>::declare().unwrap();
/// c.bind(&mut Inputs::new(),1_f32).unwrap();
/// ```
///
/// Arithmetic accepts only the same mathematical domain and width.
///
/// ```compile_fail
/// use staged_math::{Integer,Real,Scalar,ResultIn,NewObject};
/// let x=Scalar::<Real>::declare().unwrap();
/// let n=Scalar::<Integer>::declare().unwrap();
/// (&x).result_in(NewObject).scalar_addition(&n).finish().unwrap();
/// ```
///
/// ```compile_fail
/// use staged_math::{Real,Scalar,ResultIn,NewObject};
/// let a=Scalar::<Real,f32>::declare().unwrap();
/// let b=Scalar::<Real,f64>::declare().unwrap();
/// (&b).result_in(NewObject).scalar_addition(&a).finish().unwrap();
/// ```
///
/// ```compile_fail
/// use staged_math::{Real,Complex,Scalar,ResultIn,NewObject};
/// let x=Scalar::<Real>::declare().unwrap();
/// let z=Scalar::<Complex>::declare().unwrap();
/// (&x).result_in(NewObject).scalar_multiplication(&z).finish().unwrap();
/// ```
pub struct Scalar<D: Domain, R: Number<Domain = D> = <D as Domain>::Repr> {
    field: Field<R>,
}

impl<D: Domain> Scalar<D> {
    /// Select a representation before creating the field. Every admitted token has
    /// a host implementation, so both preferred and required requests are honored.
    pub fn select_representation<R: Number<Domain = D>>(
        _: Selection<Encoding<R>>,
    ) -> Result<Scalar<D, R>> {
        Scalar::declare()
    }
}
impl<D: Domain, R: Number<Domain = D>> Scalar<D, R> {
    /// Declare an input of the requested type without supplying data.
    pub fn declare() -> Result<Self> {
        Ok(Self {
            field: Field::new([])?,
        })
    }
    /// Supply a value of exactly the declared representation.
    pub fn bind(&self, inputs: &mut Inputs, value: R) -> Result<()> {
        if !value.valid() {
            return Err(crate::Error::Kernel("invalid scalar value"));
        }
        inputs.bind_shaped(&self.field, [], [value])
    }
    /// The original rank-zero field for compute operations and observations.
    pub fn field(&self) -> &Field<R> {
        &self.field
    }
}

impl<D: Domain, R: Number<Domain = D>> Target for Scalar<D, R> {
    type Value = R;
    type Metadata = ();
    type Handle<'a> = ScalarState<'a, R>;
    fn target(&mut self) -> (&mut Field<R>, ()) {
        (&mut self.field, ())
    }
    fn scoped(state: State<'_, R>, (): ()) -> ScalarState<'_, R> {
        ScalarState(state)
    }
}
