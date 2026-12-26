//! Scalar arithmetic, exact conversions and transition ownership through the public API.
#![cfg(feature = "deferred")]

use staged_math::{
    compute::{ExecutionContext, Inputs},
    *,
};

#[test]
fn live_initial_replay_and_independent_runs() -> Result<()> {
    let mut x = support::slots().scalar()?;
    let live = (&x)
        .result_in(NewObject)
        .scalar_addition(&real!(1))
        .finish()?;
    let initial = (&x)
        .result_in(NewObject)
        .scalar_addition(&real!(1))
        .at_initialization()
        .finish()?;
    let step = support::manifest().ordered(&mut x, |mut state| {
        (&mut state)
            .result_in(ThisObject)
            .scalar_addition(&real!(3))
            .scalar_multiplication(&real!(2))
            .finish()
    })?;
    let plan = support::manifest()
        .program()
        .retain(&live)
        .retain(&initial)
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    assert_eq!(
        plan.instructions()[0].operations(),
        ["scalar_addition", "scalar_multiplication"]
    );
    let make = |start| {
        let mut data = Inputs::new();
        x.bind(&mut data, start)?;
        plan.instantiate(data)
    };
    let mut first = make(2.0)?;
    let mut second = make(5.0)?;
    first.execute()?;
    assert_eq!(first.observe(&live)?, 11.0);
    assert_eq!(first.observe(&initial)?, 3.0);
    assert_eq!(second.observe(&initial)?, 6.0);
    second.restore(&first.checkpoint()?)?;
    assert_eq!(second.observe(&live)?, 11.0);
    assert_eq!(second.observe(&initial)?, 3.0);
    Ok(())
}

#[test]
fn conversions_are_exact_and_do_not_rebind_inputs() -> Result<()> {
    use staged_math::compute::Precision;
    let [one, two] =
        Precision::prepare_groups([Precision::Single, Precision::Double], |groups| groups)?;
    let n = staged_math::integers(one, staged_math::I64).scalar()?;
    let x = support::narrow(one).scalar()?;
    let y = staged_math::Slots::from(support::wide(two)).scalar()?;
    let wide = (&x)
        .result_in(NewObject)
        .into_representation::<f64>()
        .scalar_addition(&y)
        .finish()?;
    let fused = (&n)
        .result_in(NewObject)
        .into_domain::<Real>()
        .into_representation::<f32>()
        .scalar_addition(&x)
        .finish()?;
    let separate = (&n).result_in(NewObject).into_domain::<Real>().finish()?;
    let plan = one
        .program()
        .retain(&wide)
        .retain(&fused)
        .retain(&separate)
        .prepare(&ExecutionContext::declare())?;
    assert_eq!(
        plan.retained_operations(&fused),
        Some(["into_domain", "into_representation", "scalar_addition"].as_slice())
    );
    for integer in [42_i64, 16_777_217] {
        let mut data = Inputs::new();
        n.bind(&mut data, integer)?;
        x.bind(&mut data, 0.5_f32)?;
        y.bind(&mut data, 0.25)?;
        let run = plan.instantiate(data)?;
        assert_eq!(run.observe(&wide)?, 0.75_f64);
        let standalone = f32::exact_from(run.observe(&separate)?).map(|z| z + 0.5);
        assert_eq!(run.observe(&fused).ok(), standalone);
        if integer == 42 {
            assert_eq!(run.observe(&fused)?, 42.5_f32)
        } else {
            assert!(matches!(
                run.observe(&fused),
                Err(Error::Kernel("inexact representation conversion"))
            ));
        }
        assert_eq!(run.observe(x.field())?, [0.5_f32]);
        assert_eq!(run.observe(n.field())?, [integer]);
    }
    Ok(())
}

#[test]
fn read_versions_follow_temporal_scope() -> Result<()> {
    for simultaneous in [true, false] {
        let mut x = staged_math::integers(support::manifest(), staged_math::I32).scalar()?;
        let mut y = staged_math::integers(support::manifest(), staged_math::I32).scalar()?;
        let build = |(mut x, mut y): (ScalarState<'_, i32>, ScalarState<'_, i32>)| {
            (&mut x)
                .result_in(ThisObject)
                .scalar_addition(&integer!(1))
                .finish()?;
            (&mut y)
                .result_in(ThisObject)
                .scalar_multiplication(&x)
                .finish()
        };
        let step = if simultaneous {
            support::manifest().simultaneous((&mut x, &mut y), build)?
        } else {
            support::manifest().ordered((&mut x, &mut y), build)?
        };
        let plan = support::manifest()
            .program()
            .transition(step)
            .prepare(&ExecutionContext::declare())?;
        let mut data = Inputs::new();
        x.bind(&mut data, 2)?;
        y.bind(&mut data, 5)?;
        let mut run = plan.instantiate(data)?;
        run.execute()?;
        assert_eq!(run.observe(x.field())?, [3]);
        assert_eq!(
            run.observe(y.field())?,
            [if simultaneous { 10 } else { 15 }]
        );
    }
    Ok(())
}

#[test]
fn checked_integer_and_complex_arithmetic() -> Result<()> {
    let n = staged_math::integers(support::manifest(), staged_math::I64).scalar()?;
    let c = support::slots().complex().scalar()?;
    let quotient = (&n)
        .result_in(NewObject)
        .scalar_division(&integer!(2))
        .finish()?;
    let result = (&n)
        .result_in(NewObject)
        .into_domain::<Real>()
        .into_domain::<Complex>()
        .scalar_addition(&c)
        .finish()?;
    let real = (&c).result_in(NewObject).into_domain::<Real>().finish()?;
    let plan = support::manifest()
        .program()
        .retain(&quotient)
        .retain(&result)
        .retain(&real)
        .prepare(&ExecutionContext::declare())?;
    let mut data = Inputs::new();
    n.bind(&mut data, 3)?;
    c.bind(&mut data, ComplexValue { re: 4.0, im: -1.0 })?;
    let run = plan.instantiate(data)?;
    assert!(run.observe(&quotient).is_err());
    assert!(run.observe(&real).is_err());
    assert_eq!(run.observe(&result)?, ComplexValue { re: 7.0, im: -1.0 });
    assert_eq!(i64::MAX.sum(1), None);
    assert_eq!(i64::MIN.quotient(-1), None);
    Ok(())
}

mod support;
