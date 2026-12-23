//! Public-API checks, independent of physics and Workflow.
#![cfg(feature = "tensor")]

use staged_math::{
    Axis, NewObject, Real, Result, ResultIn, RungeKutta4, Scalar, Tensor, ThisObject, Vector,
    compute::{ExecutionContext, Inputs, Program},
};

#[test]
fn rank_and_identity_are_distinct_constraints() -> Result<()> {
    let a = Axis::with_length(3)?;
    let b = Axis::with_length(3)?;
    let matrix = Tensor::<Real>::declare([&a, &b])?;
    assert_eq!(matrix.axes().len(), 2);
    assert!(Vector::from_tensor(matrix).is_err());
    let mut x = Vector::<Real>::declare(&a)?;
    let mut unrelated = Vector::declare(&b)?;
    let p = Scalar::declare()?;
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
    let related = Vector::from_tensor(Tensor::declare([&a.clone()])?)?;
    x.check_alignment(&related)
}

#[test]
fn reused_method_reads_bound_values_and_initial_state() -> Result<()> {
    let axis = Axis::with_length(3)?;
    let mut x = Vector::declare(&axis)?;
    let mut v = Vector::declare(&axis)?;
    let p = Scalar::declare()?;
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
            .integrate(RungeKutta4, 0.5, &p, |_, c| c)
            .finish()
    })?;
    let plan = Program::declare()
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

#[test]
fn reject_bad_step_at_finish() -> Result<()> {
    let axis = Axis::with_length(2)?;
    let mut x = Vector::declare(&axis)?;
    let mut v = Vector::declare(&axis)?;
    let p = Scalar::declare()?;
    for h in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            x.simultaneous_with(&mut v, |pair| pair
                .result_in(ThisObject)
                .integrate(RungeKutta4, h, &p, |_, _| 0.0)
                .finish())
                .is_err()
        );
    }
    Ok(())
}
