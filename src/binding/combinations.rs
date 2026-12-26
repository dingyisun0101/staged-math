//! A finite list of authorized complete real representations. Entry builders
//! and result constructors run only during declaration and preparation.
use super::sweep::{Declaration, resolve_sweep};
use super::{ExperimentPrecision, RealPlan, RealProgram, RealWidths, policy::Request};
use crate::{
    Error, Real, Representation, Result, SweepCase, SweepResolution,
    compute::{ExecutionContext, Plan, Program, Resolution, Selection},
};
use std::sync::Arc;

type Key<const N: usize> = [Representation<Real>; N];
type Build<'a, M, P, const N: usize> =
    Box<dyn Fn(&M) -> Result<Candidate<'a, P, N>> + Send + Sync + 'a>;

/// Only the preparation boundary erases the type of the result constructor.
/// Its captured handles remain typed and shared across preparations.
struct Candidate<'a, P, const N: usize> {
    program: Program,
    selected: Box<dyn Fn(Resolution<Key<N>>) -> P + Send + Sync + 'a>,
}

/// A complete permission list for a model `M` and a caller-defined result enum
/// `P`. Each of the `N` positions denotes the same operand group in every row.
#[must_use]
pub struct RealCombinations<'a, M, P, const N: usize> {
    request: Request<Key<N>>,
    rows: Vec<(Key<N>, Build<'a, M, P, N>)>,
}

impl Real {
    /// Start with no permissions. Add one result variant per scientifically
    /// acceptable assignment, including the all-f64 assignment if permitted.
    pub fn combinations<'a, M, P, const N: usize>() -> RealCombinations<'a, M, P, N> {
        RealCombinations {
            request: Request::new(),
            rows: Vec::new(),
        }
    }
}

impl<'a, M: 'a, P: 'a, const N: usize> RealCombinations<'a, M, P, N> {
    /// Authorize exactly the tuple of real widths in a result variant's
    /// [RealPlan]. No other combination follows from the individual entries.
    /// Preserve this order when recurring estimates tie.
    ///
    /// The compiler checks the number of groups in every assignment.
    ///
    /// ```compile_fail
    /// use staged_math::{Real, RealPlan, RealProgram, Result, compute::Program};
    /// struct Model;
    /// impl<R: staged_math::RealWidths> RealProgram<R> for Model {
    ///     type Handles = ();
    ///     fn declare(&self,_:R::Fields) -> Result<(Program, ())> { unimplemented!() }
    /// }
    /// enum Precision {
    ///     Two(RealPlan<Model, (f64, f32)>),
    ///     Three(RealPlan<Model, (f64, f32, f32)>),
    /// }
    /// let _ = Real::combinations()
    ///     .allow_combination(Precision::Two)
    ///     .allow_combination(Precision::Three);
    /// ```
    pub fn allow_combination<R>(mut self, variant: fn(RealPlan<M, R>) -> P) -> Self
    where
        R: RealWidths<Key = Key<N>> + 'a,
        M: RealProgram<R>,
        M::Handles: Send + Sync + 'a,
    {
        let build = move |model: &M| {
            let (program, handles) =
                model.declare(<R as super::widths::private::Sealed>::issue()?)?;
            let handles = Arc::new(handles);
            Ok(Candidate {
                program,
                selected: Box::new(move |selection| variant(RealPlan::new(&handles, selection))),
            })
        };
        self.rows.push((R::key(), Box::new(build)));
        self
    }

    /// Apply a policy to whole rows. A preference for an omitted row is
    /// reported as unmet. A requirement for an omitted row fails declaration.
    pub fn select_representation(mut self, policy: Selection<Key<N>>) -> Self {
        self.request.add(policy);
        self
    }

    /// Reject duplicate rows and conflicting requirements before building
    /// any candidate. Declare each eligible tuple exactly once.
    pub fn declare(&self, model: &M) -> Result<CombinationDeclaration<'a, P, N>> {
        self.declare_matching(model, None)
    }

    /// Select the experiment's complete assignment once. A later preparation
    /// checks the current permission list and resource grant, skipping all
    /// other combinations, cost estimates and calibration trials.
    pub fn prepare_for<C: Into<Option<u128>>>(
        &self,
        experiment: &mut ExperimentPrecision<N>,
        model: &M,
        context: &ExecutionContext,
        recurring_ps: impl Fn(Key<N>, &Plan) -> C,
    ) -> Result<P> {
        let mut sweep = self.prepare_sweep_for(
            experiment,
            &[SweepCase::new(model, context, 1)],
            |_, key, plan| recurring_ps(key, plan),
        )?;
        Ok(sweep.cases.remove(0))
    }

    /// Select one complete assignment feasible across the declared sweep.
    /// Each case carries its own model, context and expected steps. The
    /// estimator receives the zero-based case index, tuple and prepared plan.
    /// A restored assignment is required across all cases without new trials.
    pub fn prepare_sweep_for<C: Into<Option<u128>>>(
        &self,
        experiment: &mut ExperimentPrecision<N>,
        cases: &[SweepCase<'_, &M>],
        recurring_ps: impl Fn(usize, Key<N>, &Plan) -> C,
    ) -> Result<SweepResolution<Key<N>, P>> {
        let frozen = experiment.widths();
        let sweep = resolve_sweep(
            cases,
            |model| self.declare_matching(model, frozen),
            experiment.estimates(recurring_ps),
        )?;
        experiment.freeze(sweep.choice)?;
        Ok(sweep)
    }

    fn declare_matching(
        &self,
        model: &M,
        frozen: Option<Key<N>>,
    ) -> Result<CombinationDeclaration<'a, P, N>> {
        let policy = self.request.preference()?;
        for (i, (key, _)) in self.rows.iter().enumerate() {
            if self.rows[..i].iter().any(|(other, _)| key == other) {
                return Err(Error::DuplicateAlternative);
            }
        }
        let rows: Vec<_> = self
            .rows
            .iter()
            .filter(|(key, _)| {
                self.request.permits(*key) && frozen.is_none_or(|widths| widths == *key)
            })
            .map(|(key, build)| (*key, build(model)))
            .collect();
        if rows.is_empty() {
            return Err(Error::NoAlternative);
        }
        Ok(CombinationDeclaration { policy, rows })
    }
}

/// Reusable declarations of a finite set of explicitly authorized assignments.
pub struct CombinationDeclaration<'a, P, const N: usize> {
    policy: Selection<Key<N>>,
    rows: Vec<(Key<N>, Result<Candidate<'a, P, N>>)>,
}

impl<P, const N: usize> CombinationDeclaration<'_, P, N> {
    /// Compare whole plans under one resource grant. Match the returned enum
    /// once to bind, execute and observe through the selected typed handles.
    /// Return `None` for missing projections. If several plans still compete,
    /// compute needs representative fixtures and a setup calibration budget.
    pub fn prepare<C: Into<Option<u128>>>(
        &self,
        context: &ExecutionContext,
        recurring_ps: impl Fn(Key<N>, &Plan) -> C,
    ) -> Result<P> {
        self.resolve(context, recurring_ps)
    }
}

impl<P, const N: usize> Declaration for CombinationDeclaration<'_, P, N> {
    type Key = Key<N>;
    type Selected = P;

    fn policy(&self) -> Selection<Self::Key> {
        self.policy
    }

    fn choices(&self) -> impl Iterator<Item = (Self::Key, Result<&Program>)> {
        self.rows.iter().map(|(key, result)| {
            (
                *key,
                result.as_ref().map(|c| &c.program).map_err(Clone::clone),
            )
        })
    }

    fn selected(&self, selection: Resolution<Self::Key>) -> Result<P> {
        let winner = self
            .rows
            .iter()
            .find(|(key, _)| *key == selection.choice)
            .and_then(|(_, c)| c.as_ref().ok())
            .ok_or(Error::NoAlternative)?;
        Ok((winner.selected)(selection))
    }
}
