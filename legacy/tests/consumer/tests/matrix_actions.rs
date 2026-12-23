//! Matrix action storage is a result choice, independently of the operator format.
#![cfg(all(feature = "cpu", feature = "sparse"))]
use staged_math::prelude::*;

#[test]
fn sparse_matrix_action_defaults_dense_and_respects_explicit_sparse_result() -> Result<()> {
    let context = ExecutionContext::cpu_with_resources(CpuResources::bounded(1)?, None)?;
    let rows = Axis::with_length(2)?;
    let columns = Axis::with_length(3)?;
    let mut matrix = Matrix::declare(rows, columns.clone())?.with_storage(Storage::Sparse)?;
    matrix.with_initializer(real!([[1, 0, 2], [0, 3, 0]]))?;
    let mut vector = Vector::declare(columns)?;
    vector.with_initializer(real!([2, 4, 6]))?;
    let action = (&matrix)
        .matrix_vector_multiplication(&vector)
        .write_result_to(NewObject)?;
    let dense = action.prepare(&context)?.instantiate()?;
    assert_eq!(dense.storage(), Storage::Dense);
    assert_eq!(dense.observe()?.native_values::<f32>()?, &[14.0, 12.0]);
    let sparse = action
        .with_storage(Storage::Sparse)?
        .prepare(&context)?
        .instantiate()?;
    assert_eq!(sparse.storage(), Storage::Sparse);
    assert_eq!(sparse.observe()?.native_values::<f32>()?, &[14.0, 12.0]);
    Ok(())
}
