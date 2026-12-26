//! Packing, site addressing and execution of one simultaneous update.
use super::{Component, Neighborhood, Rule};
use crate::compute::{
    Binding, Error, Evolution, ExecutionResult, Executor, Field, Inputs, Program, Result,
};
use std::sync::Arc;

/// Policy for the two missing neighbors of a one-dimensional grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Wrap to the opposite edge of the same column.
    Periodic,
    /// Repeat the nearest endpoint for its missing neighbor.
    Clamp,
}

impl Boundary {
    /// Offset by one site, preserving the column even for a single site.
    pub(super) fn indices(self, j: usize, size: usize, columns: usize) -> Neighborhood<usize> {
        let span = size - columns;
        let left = if j >= columns {
            j - columns
        } else if self == Self::Periodic {
            span + j
        } else {
            j
        };
        let right = if j < span {
            j + columns
        } else if self == Self::Periodic {
            j - span
        } else {
            j
        };
        Neighborhood {
            left,
            center: j,
            right,
        }
    }
}

/// Build a step on a manifested field shaped [components, sites, columns].
/// Every component reads the same old generation. A nonfinite successor
/// fails the step. The host discards the scratch output on failure.
pub fn program<R: Component, const N: usize, F: Rule<R, N>>(
    field: &mut Field<R>,
    boundary: Boundary,
    rule: F,
) -> Result<Program> {
    let &[planes, sites, columns] = field.shape() else {
        return Err(Error::ShapeMismatch);
    };
    if N == 0 || planes != N || sites == 0 || columns == 0 {
        return Err(Error::ShapeMismatch);
    }
    let size = sites.checked_mul(columns).ok_or(Error::SizeOverflow)?;
    rule.validate()?;
    let rule = Arc::new(rule);
    let host = rule.clone();
    let transition = field.manifest().ordered(&mut *field, |mut target| {
        target.update("site stencil", move |old, out| {
            let read = |j: usize| std::array::from_fn(|k| old[k * size + j]);
            for j in 0..size {
                let site = boundary.indices(j, size, columns).map(read);
                let next = host.apply(site);
                for (k, value) in next.into_iter().enumerate() {
                    if !value.is_finite() {
                        return Err(Error::Kernel("nonfinite stencil state"));
                    }
                    out[k * size + j] = value;
                }
            }
            Ok(())
        })
    })?;
    let program = field.manifest().program().transition(transition);
    #[cfg(feature = "cuda")]
    let program = R::offer(program, field, boundary, rule)?;
    Ok(program)
}

/// An arithmetic rule and one initial site-major vector per component.
pub struct Initial<R, F, const N: usize> {
    rule: F,
    planes: [Vec<R>; N],
}

impl<R: Component, F: Rule<R, N>, const N: usize> Initial<R, F, N> {
    /// Pair a local update with its initial planes before allocating any fields.
    pub fn new(rule: F, planes: [Vec<R>; N]) -> Self {
        Self { rule, planes }
    }

    /// Bind the representation, shape and edge policy together. A malformed
    /// plane or an unrepresentable element is rejected before execution.
    pub fn manifest(
        self,
        fields: Binding<R>,
        [sites, columns]: [usize; 2],
        boundary: Boundary,
    ) -> Result<Batch<R, N>> {
        if N == 0 || sites == 0 || columns == 0 {
            return Err(Error::ShapeMismatch);
        }
        let count = sites.checked_mul(columns).ok_or(Error::SizeOverflow)?;
        let total = count.checked_mul(N).ok_or(Error::SizeOverflow)?;
        if self.planes.iter().any(|values| values.len() != count) {
            return Err(Error::LengthMismatch);
        }
        if self.planes.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Kernel("nonfinite initial stencil state"));
        }
        let shape = [N, sites, columns];
        let mut field = fields.real(shape)?;
        let program = program(&mut field, boundary, self.rule)?;
        let mut parts = self.planes.into_iter();
        let mut packed = parts.next().ok_or(Error::ShapeMismatch)?;
        packed
            .try_reserve_exact(total - count)
            .map_err(|_| Error::SizeOverflow)?;
        for plane in parts {
            packed.extend(plane);
        }
        let mut inputs = Inputs::new();
        inputs.bind_shaped(&field, shape, packed)?;
        Ok(Batch {
            field,
            inputs,
            program,
        })
    }
}

/// Manifested program, field identity and initial values for one batch.
pub struct Batch<R: Component, const N: usize> {
    field: Field<R>,
    inputs: Inputs,
    program: Program,
}

impl<R: Component, const N: usize> Batch<R, N> {
    /// Launch a fresh evolution while keeping this declaration for repeated runs.
    pub fn launch(&self, executor: &dyn Executor) -> ExecutionResult<Box<dyn Evolution>> {
        executor.start(&self.program, &self.inputs)
    }

    /// Observe an evolution launched with this declaration.
    pub fn sample(&self, run: &crate::compute::Run) -> Result<Snapshot<R, N>> {
        Ok(Snapshot(run.observe(&self.field)?))
    }

    /// Start under the executor's placement policy and progress ledger.
    pub fn start(self, executor: &dyn Executor) -> ExecutionResult<Running<R, N>> {
        let run = self.launch(executor)?;
        Ok(Running {
            field: self.field,
            run,
        })
    }
}

/// One evolution with its own observation identity.
pub struct Running<R: Component, const N: usize> {
    field: Field<R>,
    run: Box<dyn Evolution>,
}
impl<R: Component, const N: usize> Running<R, N> {
    /// Advance a bounded number of complete generations.
    pub fn advance(&mut self, steps: u64) -> ExecutionResult<()> {
        self.run.advance(steps)
    }
    /// Observe all components in one readback.
    pub fn sample(&self) -> Result<Snapshot<R, N>> {
        Ok(Snapshot(self.run.state().observe(&self.field)?))
    }
    /// Borrow the underlying run to inspect progress and execution evidence.
    pub fn state(&self) -> &crate::compute::Run {
        self.run.state()
    }
}

/// Packed observation with one slice per component, in declaration order.
pub struct Snapshot<R, const N: usize>(Vec<R>);
impl<R, const N: usize> Snapshot<R, N> {
    /// Borrow site-major planes without a second allocation or readback.
    pub fn planes(&self) -> [&[R]; N] {
        let size = self.0.len() / N;
        std::array::from_fn(|k| &self.0[k * size..(k + 1) * size])
    }
}
