//! Native matrix-free iterative solvers for real vectors.
//! Adapted from staged-math v0.3.0. Copyright (c) 2026 dingyisun0101, MIT.

/// Invalid operator, input, tolerance or numerical breakdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SolveError(pub &'static str);
impl core::fmt::Display for SolveError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for SolveError {}
type Result<T> = std::result::Result<T, SolveError>;

/// Last iterate and convergence evidence, including on iteration exhaustion.
#[derive(Debug)]
pub struct CgReport<R = f64> {
    /// Approximate solution.
    pub solution: Vec<R>,
    /// Recursive residual norms, starting with the right-hand side norm.
    pub history: Vec<R>,
    /// Norm of b - A x recomputed with the supplied operator.
    pub residual: R,
    /// Absolute threshold after applying relative scaling.
    pub threshold: R,
    /// True only if the recomputed residual satisfies the stopping rule.
    pub converged: bool,
}

fn dot<R: num_traits::Float + std::iter::Sum>(x: &[R], y: &[R]) -> R {
    x.iter().zip(y).map(|(a, b)| *a * *b).sum()
}

/// Solve A x = b with unpreconditioned conjugate gradients starting from zero.
/// The action must overwrite its output and represent a fixed SPD operator.
pub fn conjugate_gradient<R: num_traits::Float + std::iter::Sum + num_traits::NumAssign>(
    b: &[R],
    rtol: R,
    atol: R,
    limit: usize,
    mut apply: impl FnMut(&[R], &mut [R]) -> Result<()>,
) -> Result<CgReport<R>> {
    let error = SolveError;
    let mut rr = dot(b, b);
    let threshold = atol.max(rtol * rr.sqrt());
    if b.is_empty()
        || !rr.is_finite()
        || !threshold.is_finite()
        || !rtol.is_finite()
        || !atol.is_finite()
        || rtol < R::zero()
        || atol < R::zero()
        || limit == 0
    {
        return Err(error("invalid CG input, tolerance or iteration limit"));
    }
    let mut x = vec![R::zero(); b.len()];
    let mut r = b.to_vec();
    let mut p = r.clone();
    let mut work = x.clone();
    let mut history = vec![rr.sqrt()];
    for _ in 0..limit {
        if rr.sqrt() <= threshold {
            break;
        }
        work.fill(R::nan());
        apply(&p, &mut work)?;
        let curvature = dot(&p, &work);
        if curvature <= R::zero() || !curvature.is_finite() {
            return Err(error("nonpositive or non-finite CG curvature"));
        }
        let alpha = rr / curvature;
        for i in 0..b.len() {
            x[i] += alpha * p[i];
            r[i] -= alpha * work[i];
        }
        let next = dot(&r, &r);
        if !next.is_finite() {
            return Err(error("CG residual overflow"));
        }
        history.push(next.sqrt());
        for i in 0..b.len() {
            p[i] = r[i] + (next / rr) * p[i];
        }
        rr = next;
    }
    work.fill(R::nan());
    apply(&x, &mut work)?;
    let residual = work
        .iter()
        .zip(b)
        .map(|(a, b)| (*a - *b).powi(2))
        .sum::<R>()
        .sqrt();
    if !residual.is_finite() || x.iter().any(|v| !v.is_finite()) {
        return Err(error("non-finite CG result"));
    }
    Ok(CgReport {
        solution: x,
        history,
        residual,
        threshold,
        converged: residual <= threshold,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn solve_and_exhaust() -> Result<()> {
        let action = |x: &[f64], y: &mut [f64]| {
            y[0] = 2. * x[0] - x[1];
            y[1] = 2. * x[1] - x[0];
            Ok(())
        };
        let solve = |n| conjugate_gradient(&[3., 0.], 1e-12, 0., n, action);
        assert!(!solve(1)?.converged);
        let done = solve(2)?;
        assert_eq!(done.solution, [2., 1.]);
        assert!(done.converged);
        assert_eq!(
            conjugate_gradient(&[0.; 2], 0., 0., 2, action)?
                .history
                .len(),
            1
        );
        assert!(
            conjugate_gradient(&[1.], 1e-8, 0., 2, |x, y| {
                y[0] = -x[0];
                Ok(())
            })
            .is_err()
        );
        Ok(())
    }
}
