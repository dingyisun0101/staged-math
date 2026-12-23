//! Exclusive pure chains share one checked device pass and retain their CPU loops.
mod execution;
mod kernels;
mod planning;
pub(in crate::preparation) use planning::FusionPlan;
pub(in crate::preparation) use planning::SelectedFusionPlan;

#[cfg(test)]
mod tests;
