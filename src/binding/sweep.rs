//! Keep model declarations alive through joint preparation and recover each
//! case's typed handles from the selected column of the sweep.
use crate::{
    Error, Result,
    compute::{
        ExecutionContext, Plan, Program, Resolution, Selection, SweepCase, SweepResolution,
        prepare_sweep,
    },
};

/// Both single-width and tuple policies use the same ordering in every case.
/// Only the declaration knows how to pair its handles with a winning plan.
pub(super) trait Declaration {
    type Key: Copy + Eq;
    type Selected;

    fn policy(&self) -> Selection<Self::Key>;
    fn choices(&self) -> impl Iterator<Item = (Self::Key, Result<&Program>)>;
    fn selected(&self, selection: Resolution<Self::Key>) -> Result<Self::Selected>;

    /// Preserve the identities of an existing declaration across preparations.
    fn resolve<C: Into<Option<u128>>>(
        &self,
        context: &ExecutionContext,
        recurring_ps: impl Fn(Self::Key, &Plan) -> C,
    ) -> Result<Self::Selected> {
        let selection =
            context.try_prepare_alternatives(self.policy(), self.choices(), recurring_ps)?;
        self.selected(selection)
    }
}

/// Declare every allowed specialization for each model under the same policy.
/// Convert all selected cases before the experiment is allowed to freeze.
pub(super) fn resolve_sweep<M, D: Declaration, C: Into<Option<u128>>>(
    cases: &[SweepCase<'_, &M>],
    declare: impl Fn(&M) -> Result<D>,
    recurring_ps: impl Fn(usize, D::Key, &Plan) -> C,
) -> Result<SweepResolution<D::Key, D::Selected>> {
    let declarations = cases
        .iter()
        .map(|case| declare(case.workload))
        .collect::<Result<Vec<_>>>()?;
    let policy = declarations.first().ok_or(Error::EmptySweep)?.policy();
    let workloads = cases
        .iter()
        .zip(&declarations)
        .map(|(case, d)| SweepCase::new(d.choices(), case.context, case.steps));
    let sweep = prepare_sweep(policy, workloads, recurring_ps)?;
    let cases = declarations
        .iter()
        .zip(sweep.cases)
        .map(|(d, selection)| d.selected(selection))
        .collect::<Result<Vec<_>>>()?;
    Ok(SweepResolution {
        choice: sweep.choice,
        total_ps: sweep.total_ps,
        cases,
    })
}
