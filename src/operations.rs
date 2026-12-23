//! The destination is selected before a numerical operation. A read pair can only
//! construct a measurement. A scoped pair can only update its own two identities.

use crate::{
    Error, Real, Result, RungeKutta4, Scalar, Vector,
    compute::{Measurement, State, Transition},
    sum_tree,
};

/// Declare an independent derived value.
pub struct NewObject;
/// Advance the two fields authorized by the enclosing transition.
///
/// ```compile_fail
/// use staged_math::{Axis, Vector, Real, ResultIn, ThisObject};
/// let axis=Axis::with_length(3).unwrap();
/// let x=Vector::<Real>::declare(&axis).unwrap();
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

/// An immutable pair of aligned vector candidates.
pub struct PairExpression<'a>(&'a Vector<Real>, &'a Vector<Real>);
impl<'a> ResultIn<NewObject> for (&'a Vector<Real>, &'a Vector<Real>) {
    type Chain = PairExpression<'a>;
    fn result_in(self, _: NewObject) -> Self::Chain {
        PairExpression(self.0, self.1)
    }
}

/// A scalar measurement waiting for its evaluation boundary.
#[must_use = "finish the reduction to obtain a measurement"]
pub struct Reduction<'a, F> {
    pair: PairExpression<'a>,
    parameter: &'a Scalar<Real>,
    term: F,
    initial: bool,
}
impl<'a> PairExpression<'a> {
    /// Sum one term per site in the fixed 256-way tree. Each term gets the local
    /// triple of the first vector, the second vector's value and a bound parameter.
    /// Missing neighbors repeat the local value.
    pub fn sum_sites<F: Fn([f64; 3], f64, f64) -> f64 + Send + Sync + 'static>(
        self,
        parameter: &'a Scalar<Real>,
        term: F,
    ) -> Reduction<'a, F> {
        Reduction {
            pair: self,
            parameter,
            term,
            initial: false,
        }
    }
}

impl<F: Fn([f64; 3], f64, f64) -> f64 + Send + Sync + 'static> Reduction<'_, F> {
    /// Evaluate once per run, even if the first observation occurs later.
    pub fn at_initialization(mut self) -> Self {
        self.initial = true;
        self
    }
    /// Validate axis identity and record the reduction's read dependencies.
    pub fn finish(self) -> Result<Measurement<f64>> {
        let PairExpression(x, v) = self.pair;
        x.check_alignment(v)?;
        let m = Measurement::new(
            "site sum",
            (x.field(), v.field(), self.parameter.field()),
            move |(x, v, p)| {
                let value = sum_tree(x.len(), |i| {
                    let triple = [x[i.saturating_sub(1)], x[i], x[(i + 1).min(x.len() - 1)]];
                    (self.term)(triple, v[i], p[0])
                });
                if !value.is_finite() {
                    return Err(Error::Kernel("non-finite site sum"));
                }
                Ok(value)
            },
        );
        Ok(if self.initial {
            m.at_initialization()
        } else {
            m
        })
    }
}

/// Temporary write access inside a simultaneous transition.
pub struct PairState<'a>(State<'a, f64>, State<'a, f64>);
/// A pair whose output identities are fixed to its input identities.
pub struct PairUpdate<'a>(PairState<'a>);

impl Vector<Real> {
    /// Authorize a coupled update only for the duration of the declaration.
    pub fn simultaneous_with(
        &mut self,
        other: &mut Self,
        build: impl FnOnce(PairState<'_>) -> Result<()>,
    ) -> Result<Transition> {
        self.check_alignment(other)?;
        Transition::simultaneous((&mut self.0.field, &mut other.0.field), |(a, b)| {
            build(PairState(a, b))
        })
    }
}
impl<'a> ResultIn<ThisObject> for PairState<'a> {
    type Chain = PairUpdate<'a>;
    fn result_in(self, _: ThisObject) -> Self::Chain {
        PairUpdate(self)
    }
}

/// A pending declaration that can register its effect only at completion.
#[must_use = "call finish to declare the transition"]
pub struct Pending<F>(F);
impl<F: FnOnce() -> Result<()>> Pending<F> {
    /// Validate and record the update without executing numerical work.
    pub fn finish(self) -> Result<()> {
        (self.0)()
    }
}

impl PairUpdate<'_> {
    /// Integrate x' = v, v' = f([x_left, x, x_right], parameter) with classical RK4.
    /// The function must be pure. Its local triple is rebuilt at every stage.
    pub fn integrate(
        self,
        method: RungeKutta4,
        dt: f64,
        parameter: &Scalar<Real>,
        f: impl Fn([f64; 3], f64) -> f64 + Send + Sync + 'static,
    ) -> Pending<impl FnOnce() -> Result<()>> {
        Pending(move || {
            if !dt.is_finite() || dt <= 0.0 {
                return Err(Error::Kernel("expected a finite positive step"));
            }
            let PairState(mut x, mut v) = self.0;
            x.overwrite_pair(
                &mut v,
                "RK4",
                parameter.field(),
                crate::compute::Tile {
                    sites: crate::numerical::SITES.try_into().unwrap(),
                    steps: u8::try_from(crate::numerical::STEPS)
                        .unwrap()
                        .try_into()
                        .unwrap(),
                },
                move |old, p, start, steps, out| {
                    method.block(old, start, steps, out, dt, |triple| f(triple, p))
                },
            )
        })
    }
}
