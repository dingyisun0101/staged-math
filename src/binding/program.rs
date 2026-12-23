//! Bind one group of real operands once, before supplying numerical data.
use super::RealBinding;
use crate::{
    Encoding, Error, F32, F64, Number, Real, Representation, Result,
    compute::{
        Automatic, Bindings, ExecutionContext, Plan, Preferred, Program, Resolution, Run, Selection,
    },
};
use std::sync::Arc;

/// A formula parameterized by the common representation of its real operands.
/// Implement this once over `R`. Use the same axes, operations, and device
/// requests at both widths. Validate shared model constraints before declaration.
pub trait RealProgram<R: Number<Domain = Real>> {
    /// The original fields and measurements the caller needs to use this program.
    type Handles;

    /// Declare structure only. A width-specific failure excludes that candidate.
    fn declare(&self) -> Result<(Program, Self::Handles)>;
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
        if self.conflict {
            return Err(Error::Kernel("conflicting required real representations"));
        }
        let double = self.candidate::<f64, _>(model);
        let single = self.candidate::<f32, _>(model);
        if double.is_none() && single.is_none() {
            return Err(Error::NoAlternative);
        }
        Ok(RealDeclaration {
            policy: self.preferred.map_or(Automatic, Preferred),
            double,
            single,
        })
    }

    fn candidate<R: Number<Domain = Real>, M: RealProgram<R>>(
        &self,
        model: &M,
    ) -> Admission<M::Handles> {
        self.admits(Encoding::<R>::TYPE.key()).then(|| {
            model.declare().map(|(program, handles)| Candidate {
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
    pub fn prepare(
        &self,
        context: &ExecutionContext,
        recurring_ps: impl Fn(Representation<Real>, &Plan) -> u128,
    ) -> Result<PreparedReal<M>> {
        let choices = [
            offered(&self.double).map(|p| (F64.key(), p)),
            offered(&self.single).map(|p| (F32.key(), p)),
        ];
        let selection = context.try_prepare_alternatives(
            self.policy,
            choices.into_iter().flatten(),
            recurring_ps,
        )?;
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
///     fn declare(&self) -> Result<(Program, Self::Handles)> {
///         Ok((Program::declare(), Scalar::declare()?))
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
pub struct RealPlan<M: RealProgram<R>, R: Number<Domain = Real>> {
    handles: Arc<M::Handles>,
    selection: Resolution<Representation<Real>>,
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
        Ok(Self {
            handles: Arc::clone(&selected.handles),
            selection,
        })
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
    pub fn resolution(&self) -> &Resolution<Representation<Real>> {
        &self.selection
    }
}
