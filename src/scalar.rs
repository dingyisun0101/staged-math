//! A scalar declaration fixes one mathematical domain and one exact storage type.
use crate::{
    Domain, Encoding, Number, Result,
    compute::{Field, Inputs, Target, TargetScope},
    expression::ScalarState,
};

/// A rank-zero field. The second parameter can constrain the first binding's width.
///
/// ```compile_fail
/// # fn check(d:staged_math::Slots<f64>,s:staged_math::Slots<f32>){
/// use staged_math::{Scalar,Real,compute::Inputs};
/// let c=d.scalar().unwrap();
/// c.bind(&mut Inputs::new(),1_f32).unwrap();
/// # }
/// ```
///
/// Arithmetic accepts only the same mathematical domain and width.
///
/// ```compile_fail
/// # fn check(d:staged_math::Slots<f64>,s:staged_math::Slots<f32>){
/// use staged_math::{Integer,Real,Scalar,ResultIn,NewObject};
/// let x=d.scalar().unwrap();
/// let n=staged_math::integers(d.manifest(),staged_math::I64).scalar().unwrap();
/// (&x).result_in(NewObject).scalar_addition(&n).finish().unwrap();
/// # }
/// ```
///
/// ```compile_fail
/// # fn check(d:staged_math::Slots<f64>,s:staged_math::Slots<f32>){
/// use staged_math::{Real,Scalar,ResultIn,NewObject};
/// let a=s.scalar().unwrap();
/// let b=d.scalar().unwrap();
/// (&b).result_in(NewObject).scalar_addition(&a).finish().unwrap();
/// # }
/// ```
///
/// ```compile_fail
/// # fn check(d:staged_math::Slots<f64>,s:staged_math::Slots<f32>){
/// use staged_math::{Real,Complex,Scalar,ResultIn,NewObject};
/// let x=d.scalar().unwrap();
/// let z=d.complex().scalar().unwrap();
/// (&x).result_in(NewObject).scalar_multiplication(&z).finish().unwrap();
/// # }
/// ```
pub struct Scalar<D: Domain, R: Number<Domain = D> = <D as Domain>::Repr> {
    field: Field<R>,
}

impl<D: Domain, R: Number<Domain = D>> Scalar<D, R> {
    /// Declare an input of the requested type without supplying data.
    pub(crate) fn resolve(slots: crate::Slots<R>) -> Result<Self> {
        Ok(Self {
            field: slots.manifest().field(slots, [])?,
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
