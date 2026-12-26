//! Dense real symmetric spectra for stationary solves.
use crate::SolveError;
use nalgebra::{DMatrix, linalg::SymmetricEigen};

/// Return ascending eigenvalues and corresponding unit columns of a real,
/// symmetric row-major square matrix. Degenerate eigenspaces have no preferred
/// basis. Compare their subspaces, not the signs of individual eigenvectors.
pub fn symmetric_eigenpairs<R: nalgebra::RealField + Copy>(
    matrix: &[R],
    n: usize,
) -> Result<Vec<(R, Vec<R>)>, SolveError> {
    if n == 0 || n.checked_mul(n) != Some(matrix.len()) || matrix.iter().any(|x| !x.is_finite()) {
        return Err(SolveError("expected a nonempty finite square matrix"));
    }
    for i in 0..n {
        if (0..i).any(|j| matrix[i * n + j] != matrix[j * n + i]) {
            return Err(SolveError("matrix is not symmetric"));
        }
    }
    let decomposition = SymmetricEigen::try_new(
        DMatrix::from_row_slice(n, n, matrix),
        R::default_epsilon(),
        n.saturating_mul(128),
    )
    .ok_or(SolveError("symmetric eigensolver did not converge"))?;
    if !decomposition
        .eigenvalues
        .iter()
        .chain(decomposition.eigenvectors.iter())
        .all(|x| x.is_finite())
    {
        return Err(SolveError("nonfinite symmetric eigensystem"));
    }
    let mut pairs: Vec<_> = decomposition
        .eigenvalues
        .iter()
        .enumerate()
        .map(|(j, &value)| {
            (
                value,
                decomposition.eigenvectors.column(j).as_slice().to_vec(),
            )
        })
        .collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite spectrum"));
    Ok(pairs)
}
