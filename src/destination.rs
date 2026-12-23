/// Declare an independent derived value.
pub struct NewObject;
/// Advance the two fields authorized by the enclosing transition.
///
/// ```compile_fail
/// use staged_math::{Scalar, Real, ResultIn, ThisObject};
/// let x=Scalar::<Real>::declare().unwrap();
/// let v=Vector::<Real>::declare(&axis).unwrap();
/// let update=(&x,&v).result_in(ThisObject);
/// ```
pub struct ThisObject;

/// Select one result destination for a transformation.
pub trait ResultIn<D> {
    /// Operations available under this ownership policy.
    type Chain;
    /// Start a new description. Numerical work is deferred until observation or execution.
    fn result_in(self, destination: D) -> Self::Chain;
}
