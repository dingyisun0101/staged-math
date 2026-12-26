/// Declare an independent derived value.
pub struct NewObject;
/// Advance the receiver authorized by the enclosing transition.
///
/// ```compile_fail
/// # fn check(d:staged_math::Slots<f64>,s:staged_math::Slots<f32>){
/// use staged_math::{Scalar, Real, ResultIn, ThisObject};
/// let x=d.scalar().unwrap();
/// let update=(&x).result_in(ThisObject);
/// # }
/// ```
pub struct ThisObject;

/// Select one result destination for a transformation.
pub trait ResultIn<D> {
    /// Operations available under this ownership policy.
    type Chain;
    /// Start a new description. Numerical work is deferred until observation or execution.
    fn result_in(self, destination: D) -> Self::Chain;
}
