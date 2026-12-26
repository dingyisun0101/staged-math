//! Independent references for local operators and normalized transforms.
#![cfg(feature = "deferred")]
use staged_math::{compute::*, stencil};
#[test]
fn periodic_neighbors_do_not_mix_columns() -> Result<()> {
    let mut f = support::manifest().field(staged_math::compute::Label, [3, 2])?;
    let mut inputs = Inputs::new();
    inputs.bind_shaped(&f, [3, 2], vec![1, 10, 3, 30, 7, 70])?;
    let step = support::manifest()
        .program()
        .transition(stencil::periodic(&mut f, |l, c, r| l + r - 2 * c)?)
        .transition(stencil::pointwise(&mut f, |x| x * 2)?);
    let mut run = step.start(&ExecutionContext::declare(), inputs)?;
    run.execute()?;
    assert_eq!(run.observe(&f)?, [16, 160, 4, 40, -20, -200]);
    Ok(())
}
#[cfg(feature = "fourier")]
#[test]
fn ordered_products_scale_each_inverse_and_reject_mismatched_factors() -> Result<()> {
    use staged_math::{
        fourier::Complex,
        spectral::{Operation::*, program},
    };
    let mut f = staged_math::spectral::signal(support::wide(support::manifest()), [4])?;
    let mask = staged_math::spectral::signal(support::wide(support::manifest()), [4])?;
    let bad = staged_math::spectral::signal(support::wide(support::manifest()), [3])?;
    assert!(matches!(
        program(&mut f, &[Multiply(&bad)]),
        Err(Error::ShapeMismatch)
    ));
    assert!(matches!(program(&mut f, &[]), Err(Error::EmptyTransition)));
    let mut inputs = Inputs::new();
    inputs.bind(&f, vec![Complex::new(1., 0.); 4])?;
    inputs.bind(&mask, vec![Complex::new(0., 2.); 4])?;
    let p = program(
        &mut f,
        &[Multiply(&mask), Forward, Inverse, Multiply(&mask)],
    )?;
    let mut run = p.start(&ExecutionContext::declare(), inputs)?;
    run.execute()?;
    assert_eq!(run.observe(&f)?, [Complex::new(-4., 0.); 4]);
    Ok(())
}

mod support;

#[test]
fn model_slots_preserve_representation() -> Result<()> {
    for p in [Precision::Single, Precision::Double] {
        p.prepare(|m| {
            specialize!(m, |fields, Real| {
                let scalar = staged_math::Slots::from(fields).scalar()?;
                assert_eq!(scalar.field().manifest(), m);
                let delta = staged_math::CoordinateSpace::periodic([4. as Real]).unwrap();
                let points = [[0.5], [3.5]];
                let mut index = staged_math::PairBuffer::new(2).unwrap();
                let hit = delta
                    .neighbors(&points, 1.)
                    .unwrap()
                    .indexed_pairs(staged_math::PairMode::Unordered, &mut index)
                    .unwrap()
                    .next()
                    .unwrap();
                assert_eq!(hit.distance, 1.);
                Ok::<_, Error>(())
            })
        })?;
    }
    Ok(())
}
