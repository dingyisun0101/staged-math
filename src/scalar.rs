//! A scalar declaration fixes one mathematical domain and one exact storage type.
use crate::{
    Domain, Encoding, Number, Result,
    compute::{Field, Inputs, Selection, Target, TargetScope},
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
        policy: Selection<Encoding<R>>,
    ) -> Result<Scalar<D, R>> {
        crate::binding::check_typed_selection(policy)?;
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
    /// Key for offering this declaration's concrete representation to preparation.
    pub fn representation(&self) -> crate::Representation<D> {
        Encoding::<R>::TYPE.key()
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
    type Handle<'a> = ScalarState<'a, R>;
    fn open_target<'a>(&mut self, scope: TargetScope<'a>) -> Self::Handle<'a> {
        ScalarState(scope.bind(&mut self.field))
    }
}
