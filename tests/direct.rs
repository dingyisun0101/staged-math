//! Independent residuals and rejection tests for direct solves.
#![cfg(feature = "linear-algebra")]
use staged_math::linear::{Tridiagonal, solve_augmented};
#[test]
fn pivot_and_threshold() {
    assert_eq!(
        solve_augmented([[0f32, 1., 3.], [2., 1., 7.]], 0.).unwrap(),
        [2., 3.]
    );
    assert!(solve_augmented([[1f64, 1., 2.], [2., 2., 4.]], 0.).is_err());
    assert!(solve_augmented([[1f64, 1.]], 1.).is_err());
    assert!(solve_augmented([[0f64]], 0.).is_err());
    assert!(solve_augmented([[f32::NAN, 1.]], 0.).is_err());
}
#[test]
fn reuse_nonsymmetric_factors() {
    let f = Tridiagonal::factor(&[-1f32, 2.], &[4., 5., 6.], &[1., -1.]).unwrap();
    for scale in [1., -2.] {
        let mut rhs = [6., 6., 22.].map(|v| v * scale);
        f.solve_in_place(&mut rhs).unwrap();
        for (x, v) in rhs.into_iter().zip([1., 2., 3.]) {
            assert!((x - scale * v).abs() < 1e-5);
        }
    }
    assert!(f.solve_in_place(&mut [0.]).is_err());
    assert!(f.solve_in_place(&mut [f32::INFINITY; 3]).is_err());
    assert!(Tridiagonal::factor(&[], &[1f64, 2.], &[]).is_err());
    assert!(Tridiagonal::factor(&[1.], &[1f64, 1.], &[1.]).is_err());
    assert!(Tridiagonal::factor(&[], &[f64::NAN], &[]).is_err());
    assert!(Tridiagonal::factor(&[], &[] as &[f32], &[]).is_err());
}
#[test]
fn complex_diagonal_and_edges() {
    use nalgebra::Complex;
    let i = Complex::new(0f64, 1.);
    let f = Tridiagonal::factor(&[i], &[i + 2., i + 3.], &[-i]).unwrap();
    let mut rhs = [i + 2. - 2. * i, i + 2. * (i + 3.)];
    f.solve_in_place(&mut rhs).unwrap();
    assert!((rhs[0] - 1.).norm() < 1e-14 && (rhs[1] - 2.).norm() < 1e-14);
}
