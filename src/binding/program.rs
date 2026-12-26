//! Bind one group of real operands once, before supplying numerical data.
use super::sweep::{Declaration, resolve_sweep};
use super::{ExperimentPrecision, RealBinding, RealWidths};
use crate::{
    Encoding, Error, F32, F64, Number, Real, Representation, Result, SweepCase, SweepResolution,
    compute::{Bindings, ExecutionContext, Plan, Program, Resolution, Run, Selection},
};
use std::sync::Arc;

/// A formula parameterized by one real width or an ordered tuple of widths.
/// Implement this once over the group types. Use the same axes, operations
/// and device requests in every specialization. Validate shared model
/// constraints before declaration.
pub trait RealProgram<R: RealWidths> {
    /// The original fields and measurements the caller needs to use this program.
    type Handles;

    /// Declare structure only. A width-specific failure excludes that candidate.
    fn declare(&self, fields: R::Fields) -> Result<(Program, Self::Handles)>;
}

struct Candidate<H> {
    program: Program,
    handles: Arc<H>,
}

type Admission<H> = Option<Result<Candidate<H>>>;

/// Reusable declarations of a single formula. Repreparing changes neither the
/// field identities nor the original numerical permissions.
pub struct RealDeclaration<M: RealProgram<f32> + RealProgram<f64>> {
    policy: Selection<Representation<Real>>,
    single: Admission<<M as RealProgram<f32>>::Handles>,
    double: Admission<<M as RealProgram<f64>>::Handles>,
}

impl RealBinding {
    /// Declare the formula once for each permitted width. No inputs are needed.
    /// Preparation reports width-specific errors alongside resource exclusions.
    pub fn declare<M: RealProgram<f32> + RealProgram<f64>>(
        &self,
        model: &M,
    ) -> Result<RealDeclaration<M>> {
        let policy = self.request.preference()?;
        let double = self.candidate::<f64, _>(model);
        let single = self.candidate::<f32, _>(model);
        if double.is_none() && single.is_none() {
            return Err(Error::NoAlternative);
        }
        Ok(RealDeclaration {
            policy,
            double,
            single,
        })
    }

    /// Make a fresh declaration for one experiment. On the first successful
    /// preparation, freeze its width. On subsequent preparations only the
    /// previously selected and still permitted width can be declared.
    pub fn prepare_for<M: RealProgram<f32> + RealProgram<f64>, C: Into<Option<u128>>>(
        &self,
        experiment: &mut ExperimentPrecision<1>,
        model: &M,
        context: &ExecutionContext,
        recurring_ps: impl Fn(Representation<Real>, &Plan) -> C,
    ) -> Result<PreparedReal<M>> {
        let mut sweep = self.prepare_sweep_for(
            experiment,
            &[SweepCase::new(model, context, 1)],
            |_, key, plan| recurring_ps(key, plan),
        )?;
        Ok(sweep.cases.remove(0))
    }

    /// Choose one width for all declared cases, weighting each case's
    /// recurring picoseconds by its expected steps. The estimator receives
    /// the zero-based case index. Replays recheck every grant without ranking.
    pub fn prepare_sweep_for<M: RealProgram<f32> + RealProgram<f64>, C: Into<Option<u128>>>(
        &self,
        experiment: &mut ExperimentPrecision<1>,
        cases: &[SweepCase<'_, &M>],
        recurring_ps: impl Fn(usize, Representation<Real>, &Plan) -> C,
    ) -> Result<SweepResolution<Representation<Real>, PreparedReal<M>>> {
        let mut binding = self.clone();
        if let Some([width]) = experiment.widths() {
            // A replay requirement must never grant new permission for f32.
            if !binding.admits(width) {
                return Err(Error::NoAlternative);
            }
            binding.request.add(Selection::Required(width));
        }
        let sweep = resolve_sweep(
            cases,
            |model| binding.declare(model),
            experiment.estimates(recurring_ps),
        )?;
        experiment.freeze([sweep.choice])?;
        Ok(sweep)
    }

    fn candidate<R: Number<Domain = Real>, M: RealProgram<R>>(
        &self,
        model: &M,
    ) -> Admission<M::Handles> {
        self.admits(Encoding::<R>::TYPE.key()).then(|| {
            <R as super::widths::private::Sealed>::issue()
                .and_then(|slots| model.declare(slots))
                .map(|(program, handles)| Candidate {
                    program,
                    handles: Arc::new(handles),
                })
        })
    }
}

fn offered<H>(candidate: &Admission<H>) -> Option<Result<&Program>> {
    candidate
        .as_ref()
        .map(|result| result.as_ref().map(|c| &c.program).map_err(Clone::clone))
}

impl<M: RealProgram<f32> + RealProgram<f64>> RealDeclaration<M> {
    /// Choose among admitted implementations by projected recurring picoseconds.
    /// Equal estimates with identical preference fulfillment favor f64.
    /// Return `None` for missing projections. If several plans still compete,
    /// compute needs representative fixtures and a setup calibration budget.
    pub fn prepare<C: Into<Option<u128>>>(
        &self,
        context: &ExecutionContext,
        recurring_ps: impl Fn(Representation<Real>, &Plan) -> C,
    ) -> Result<PreparedReal<M>> {
        self.resolve(context, recurring_ps)
    }
}

impl<M: RealProgram<f32> + RealProgram<f64>> Declaration for RealDeclaration<M> {
    type Key = Representation<Real>;
    type Selected = PreparedReal<M>;

    fn policy(&self) -> Selection<Self::Key> {
        self.policy
    }

    fn choices(&self) -> impl Iterator<Item = (Self::Key, Result<&Program>)> {
        [
            offered(&self.double).map(|p| (F64.key(), p)),
            offered(&self.single).map(|p| (F32.key(), p)),
        ]
        .into_iter()
        .flatten()
    }

    fn selected(&self, selection: Resolution<Self::Key>) -> Result<PreparedReal<M>> {
        if selection.choice == F64.key() {
            RealPlan::selected(&self.double, selection).map(PreparedReal::F64)
        } else {
            RealPlan::selected(&self.single, selection).map(PreparedReal::F32)
        }
    }
}

/// Match once after preparation. Each branch provides concrete handles for
/// binding, repeated execution, typed observations and checkpoint restoration.
///
/// ```compile_fail,E0308
/// use staged_math::{PreparedReal, RealProgram, Real, Scalar, Number, Result};
/// use staged_math::compute::{Inputs, Program};
/// struct Model;
/// impl<R: Number<Domain = Real>> RealProgram<R> for Model {
///     type Handles = Scalar<Real, R>;
///     fn declare(&self,fields:staged_math::Slots<R>) -> Result<(Program, Self::Handles)> {
///         Ok((fields.manifest().program(), fields.scalar()?))
///     }
/// }
/// fn bind(selected: PreparedReal<Model>) {
///     if let PreparedReal::F32(plan) = selected {
///         plan.handles().bind(&mut Inputs::new(), 1_f64).unwrap();
///     }
/// }
/// ```
pub enum PreparedReal<M: RealProgram<f32> + RealProgram<f64>> {
    /// The common representation is f32.
    F32(RealPlan<M, f32>),
    /// The common representation is f64.
    F64(RealPlan<M, f64>),
}

impl<M: RealProgram<f32> + RealProgram<f64>> PreparedReal<M> {
    /// Inspect costs and exclusions without unpacking the typed result.
    pub fn resolution(&self) -> &Resolution<Representation<Real>> {
        match self {
            Self::F32(p) => p.resolution(),
            Self::F64(p) => p.resolution(),
        }
    }
}

/// A prepared plan and the original handles for its chosen specialization.
/// The selected handles outlive the declaration and can serve many runs.
pub struct RealPlan<M: RealProgram<R>, R: RealWidths> {
    handles: Arc<M::Handles>,
    selection: Resolution<R::Key>,
}

impl<M: RealProgram<R>, R: Number<Domain = Real>> RealPlan<M, R> {
    fn selected(
        candidate: &Admission<M::Handles>,
        selection: Resolution<Representation<Real>>,
    ) -> Result<Self> {
        let selected = candidate
            .as_ref()
            .and_then(|c| c.as_ref().ok())
            .ok_or(Error::NoAlternative)?;
        Ok(Self::new(&selected.handles, selection))
    }
}

impl<M: RealProgram<R>, R: RealWidths> RealPlan<M, R> {
    pub(super) fn new(handles: &Arc<M::Handles>, selection: Resolution<R::Key>) -> Self {
        Self {
            handles: Arc::clone(handles),
            selection,
        }
    }

    /// Access this formula's concrete inputs and observations.
    pub fn handles(&self) -> &M::Handles {
        &self.handles
    }

    /// Instantiate an independent run from owned or borrowed inputs.
    pub fn instantiate<'a>(&self, inputs: impl Into<Bindings<'a>>) -> Result<Run> {
        self.selection.plan.instantiate(inputs)
    }

    /// Inspect the prepared plan, estimates, fallbacks and excluded widths.
    pub fn resolution(&self) -> &Resolution<R::Key> {
        &self.selection
    }
}
