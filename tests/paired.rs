//! Public-API checks, independent of physics and Workflow.
#![cfg(feature = "tensor")]

use staged_math::{
    Axis, NewObject, Result, ResultIn, ThisObject, Vector,
    compute::{ExecutionContext, Inputs},
};

#[test]
fn rank_and_identity_are_distinct_constraints() -> Result<()> {
    let a = Axis::with_length(3)?;
    let b = Axis::with_length(3)?;
    let matrix = support::slots().tensor([&a, &b])?;
    assert_eq!(matrix.axes().len(), 2);
    assert!(Vector::from_tensor(matrix).is_err());
    let mut x = support::slots().vector(&a)?;
    let mut unrelated = support::slots().vector(&b)?;
    let p = support::slots().scalar()?;
    assert!(
        x.simultaneous_with(&mut unrelated, |_| panic!("misaligned"))
            .is_err()
    );
    assert!(
        (&x, &unrelated)
            .result_in(NewObject)
            .sum_sites(&p, |_, z, _| z)
            .finish()
            .is_err()
    );
    let related = Vector::from_tensor(support::slots().tensor([&a.clone()])?)?;
    x.check_alignment(&related)
}

#[test]
fn reused_method_reads_bound_values_and_initial_state() -> Result<()> {
    let axis = Axis::with_length(3)?;
    let mut x = support::slots().vector(&axis)?;
    let mut v = support::slots().vector(&axis)?;
    let p = support::slots().scalar()?;
    let total = (&x, &v)
        .result_in(NewObject)
        .sum_sites(&p, |[_, x, _], _, _| x)
        .finish()?;
    let initial = (&x, &v)
        .result_in(NewObject)
        .sum_sites(&p, |[_, x, _], _, _| x)
        .at_initialization()
        .finish()?;
    let update = x.simultaneous_with(&mut v, |state| {
        state
            .result_in(ThisObject)
            .overwrite(
                "affine",
                &p,
                staged_math::compute::Tile {
                    sites: 2.try_into().unwrap(),
                    steps: 1.try_into().unwrap(),
                },
                |(x, v), c, start, steps, (a, b)| {
                    assert_eq!(steps, 1);
                    for (j, (y, z)) in a.iter_mut().zip(b).enumerate() {
                        *y = x[start + j] + v[start + j] * 0.5 + c * 0.125;
                        *z = v[start + j] + c * 0.5;
                    }
                    Ok(())
                },
            )
            .finish()
    })?;
    let plan = support::manifest()
        .program()
        .transition(update)
        .retain(&initial)
        .prepare(&ExecutionContext::declare())?;
    for c in [0.0, 2.0] {
        let mut inputs = Inputs::new();
        x.bind(&mut inputs, [1.0, 2.0, 3.0])?;
        v.bind(&mut inputs, [1.0; 3])?;
        p.bind(&mut inputs, c)?;
        let mut run = plan.instantiate(inputs)?;
        run.execute_steps(2)?;
        assert_eq!(run.observe(&initial)?, 6.0);
        assert_eq!(run.observe(&total)?, 9.0 + 1.5 * c);
        assert_eq!(run.observe(v.field())?, [1.0 + c; 3]);
    }
    Ok(())
}

mod support;
