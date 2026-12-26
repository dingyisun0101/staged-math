//! Precision permissions apply to complete assignments of real groups.
#![cfg(feature = "deferred")]

use staged_math::{
    ExperimentPrecision, F32, F64, Number, Real, RealLiteral, RealPlan, RealProgram, RealWidths,
    Representation, Result, ResultIn, Scalar, ScalarOperand, SweepCase, ThisObject,
    compute::{
        Automatic, Calibration, Error, ExecutionContext, Fixture, Inputs, Preferred, Program,
        Required,
    },
    real,
};
use std::cell::{Cell, RefCell};

type Key = [Representation<Real>; 2];

struct Pair {
    declared: RefCell<Vec<Key>>,
    increment: RealLiteral,
}

impl Pair {
    fn new() -> Self {
        Self {
            declared: RefCell::new(Vec::new()),
            increment: real!(1),
        }
    }
}

impl<A, B> RealProgram<(A, B)> for Pair
where
    A: Number<Domain = Real>,
    B: Number<Domain = Real>,
    RealLiteral: ScalarOperand<A> + ScalarOperand<B>,
{
    type Handles = (Scalar<Real, A>, Scalar<Real, B>);

    fn declare(
        &self,
        (a, b): (staged_math::Slots<A>, staged_math::Slots<B>),
    ) -> Result<(Program, Self::Handles)> {
        self.declared.borrow_mut().push(<(A, B)>::key());
        let mut x = a.scalar()?;
        let mut y = b.scalar()?;
        let first = a.manifest().ordered(&mut x, |mut s| {
            (&mut s)
                .result_in(ThisObject)
                .scalar_addition(&self.increment)
                .finish()
        })?;
        let second = a.manifest().ordered(&mut y, |mut s| {
            (&mut s)
                .result_in(ThisObject)
                .scalar_addition(&real!(1))
                .finish()
        })?;
        // Generate isolated, exactly typed inputs only when a trial is needed.
        let fixture = Fixture::new("two-increments-v1")
            .input(x.field(), || Ok([A::default()]))
            .input(y.field(), || Ok([B::default()]))
            .observe_field(x.field())
            .observe_field(y.field());
        Ok((
            a.manifest()
                .program()
                .transition(first)
                .transition(second)
                .with_fixture(fixture),
            (x, y),
        ))
    }
}

enum Precision {
    Full(RealPlan<Pair, (f64, f64)>),
    NarrowX(RealPlan<Pair, (f32, f64)>),
    NarrowY(RealPlan<Pair, (f64, f32)>),
    Both(RealPlan<Pair, (f32, f32)>),
}

fn permitted() -> staged_math::RealCombinations<'static, Pair, Precision, 2> {
    Real::combinations()
        .allow_combination(Precision::Full)
        .allow_combination(Precision::NarrowX)
        .allow_combination(Precision::NarrowY)
}

#[test]
fn neither_a_low_estimate_nor_memory_pressure_can_invent_a_row() -> Result<()> {
    let model = Pair::new();
    let declaration = permitted()
        .select_representation(Automatic)
        .declare(&model)?;
    let expected = [
        <(f64, f64)>::key(),
        <(f32, f64)>::key(),
        <(f64, f32)>::key(),
    ];
    assert_eq!(*model.declared.borrow(), expected);
    let costed = RefCell::new(Vec::new());
    let ctx = ExecutionContext::declare();
    let first = declaration.prepare(&ctx, |key, plan| {
        costed.borrow_mut().push(key);
        match plan.storage_bytes() {
            32 => 5,
            24 => 2,
            _ => 0,
        }
    })?;
    let Precision::NarrowX(first) = first else {
        panic!("the first approved mixed row wins a tie")
    };
    assert_eq!(*costed.borrow(), expected);
    assert_eq!(first.resolution().choice, [F32.key(), F64.key()]);
    let (x, y) = first.handles();
    let mut data = Inputs::new();
    x.bind(&mut data, 16_777_216_f32)?;
    y.bind(&mut data, 16_777_216_f64)?;
    let mut run = first.instantiate(&data)?;
    run.execute()?;
    let a: Vec<f32> = run.observe(x.field())?;
    let b: Vec<f64> = run.observe(y.field())?;
    assert_eq!(f64::from(a[0]) + b[0], 33_554_433.0);
    let checkpoint = run.checkpoint()?;
    let mut replay = first.instantiate(&data)?;
    replay.restore(&checkpoint)?;
    assert_eq!(replay.observe(y.field())?, b);
    assert_eq!(*costed.borrow(), expected);

    let second = declaration.prepare(&ctx.clone().memory_limit(24), |_, _| 1)?;
    let Precision::NarrowX(second) = second else {
        unreachable!()
    };
    assert!(std::ptr::eq(first.handles(), second.handles()));
    let mut separate = second.instantiate(&data)?;
    assert_eq!(
        separate.restore(&checkpoint),
        Err(Error::IncompatibleCheckpoint)
    );
    assert!(matches!(
        declaration.prepare(&ctx.memory_limit(16), |_, _| -> u128 { unreachable!() }),
        Err(Error::RejectedAlternatives(errors)) if errors ==
            [32,24,24].map(|required| Error::MemoryLimit { required, limit: 16 })
    ));
    assert_eq!(*model.declared.borrow(), expected);
    Ok(())
}

#[test]
fn admitting_both_narrow_groups_together_requires_its_own_row() -> Result<()> {
    let model = Pair::new();
    let only = Real::combinations()
        .allow_combination(Precision::Both)
        .declare(&model)?;
    let Precision::Both(plan) = only.prepare(&ExecutionContext::declare(), |_, _| 1)? else {
        unreachable!()
    };
    assert_eq!(*model.declared.borrow(), [[F32.key(), F32.key()]]);
    assert_eq!(plan.resolution().plan.storage_bytes(), 16);
    let (x, y) = plan.handles();
    let mut inputs = Inputs::new();
    x.bind(&mut inputs, 16_777_216_f32)?;
    y.bind(&mut inputs, 16_777_216_f32)?;
    let mut run = plan.instantiate(inputs)?;
    run.execute()?;
    let sum = f64::from(run.observe(x.field())?[0]) + f64::from(run.observe(y.field())?[0]);
    assert_eq!(sum, 33_554_432.0);
    Ok(())
}

#[test]
fn policies_filter_complete_rows_before_declaration() -> Result<()> {
    let model = Pair::new();
    let both = <(f32, f32)>::key();
    let full = <(f64, f64)>::key();
    let narrow_y = <(f64, f32)>::key();
    assert!(matches!(
        Real::combinations::<Pair, Precision, 2>().declare(&model),
        Err(Error::NoAlternative)
    ));
    assert!(matches!(
        permitted()
            .allow_combination(Precision::Full)
            .declare(&model),
        Err(Error::DuplicateAlternative)
    ));
    assert!(matches!(
        permitted()
            .select_representation(Required(both))
            .declare(&model),
        Err(Error::NoAlternative)
    ));
    assert!(matches!(
        permitted()
            .select_representation(Required(narrow_y))
            .select_representation(Required(full))
            .declare(&model),
        Err(Error::Kernel(_))
    ));
    assert!(model.declared.borrow().is_empty());
    let ctx = ExecutionContext::declare();
    let limited = permitted()
        .select_representation(Required(narrow_y))
        .select_representation(Preferred(full))
        .select_representation(Automatic)
        .declare(&model)?;
    let Precision::NarrowY(plan) = limited.prepare(&ctx, |key, _| {
        assert_eq!(key, narrow_y);
        10
    })?
    else {
        unreachable!()
    };
    assert_eq!(*model.declared.borrow(), [narrow_y]);
    assert_eq!(plan.resolution().unmet_preference, Some(full));
    assert!(matches!(
        limited.prepare(&ctx.memory_limit(16), |_, _| -> u128 { unreachable!() }),
        Err(Error::MemoryLimit {
            required: 24,
            limit: 16
        })
    ));
    Ok(())
}

#[test]
fn preferences_cannot_authorize_an_omitted_combination() -> Result<()> {
    let model = Pair::new();
    let ctx = ExecutionContext::declare();
    let both = <(f32, f32)>::key();
    let full = <(f64, f64)>::key();
    let narrow_y = <(f64, f32)>::key();
    let omitted = permitted()
        .select_representation(Preferred(both))
        .declare(&model)?;
    let Precision::Full(plan) = omitted.prepare(&ctx, |_, _| 1)? else {
        unreachable!()
    };
    assert_eq!(plan.resolution().unmet_preference, Some(both));
    assert!(!model.declared.borrow().contains(&both));
    let prefer = permitted()
        .select_representation(Preferred(full))
        .select_representation(Automatic)
        .declare(&model)?;
    let estimate = |key, _: &staged_math::compute::Plan| if key == narrow_y { 1 } else { 2 };
    assert!(matches!(
        prefer.prepare(&ctx, estimate)?,
        Precision::Full(_)
    ));
    let Precision::NarrowY(fallback) = prefer.prepare(&ctx.memory_limit(24), estimate)? else {
        unreachable!()
    };
    assert_eq!(fallback.resolution().unmet_preference, Some(full));
    assert_eq!(
        fallback.resolution().assessments[0].recurring_ps,
        Err(Error::MemoryLimit {
            required: 32,
            limit: 24
        })
    );
    Ok(())
}

#[test]
fn a_failed_declaration_affects_only_its_own_assignment() -> Result<()> {
    let model = Pair {
        increment: real!(16_777_217),
        ..Pair::new()
    };
    let requested = <(f32, f64)>::key();
    let ctx = ExecutionContext::declare();
    let prefer = permitted()
        .select_representation(Preferred(requested))
        .declare(&model)?;
    let costs = Cell::new(0);
    let Precision::Full(plan) = prefer.prepare(&ctx, |key, _| {
        assert_eq!(key[0], F64.key());
        costs.set(costs.get() + 1);
        1
    })?
    else {
        unreachable!()
    };
    assert_eq!(costs.get(), 2);
    let failure = Error::Kernel("real literal outside representation");
    assert_eq!(
        plan.resolution().assessments[1].recurring_ps,
        Err(failure.clone())
    );
    assert_eq!(plan.resolution().unmet_preference, Some(requested));
    let required = permitted()
        .select_representation(Required(requested))
        .declare(&model)?;
    assert!(
        matches!(required.prepare(&ctx, |_, _| -> u128 { unreachable!() }), Err(e) if e == failure)
    );
    Ok(())
}

#[test]
fn a_model_can_support_only_the_explicitly_allowed_specialization() -> Result<()> {
    // No other combination has an implementation. The field order matters
    // because all three assignments with one f32 use the same number of bytes.
    struct Three;
    type Widths = (f64, f32, f64);
    impl RealProgram<Widths> for Three {
        type Handles = (Scalar<Real>, Scalar<Real, f32>, Scalar<Real>);

        fn declare(
            &self,
            (a, b, c): <Widths as RealWidths>::Fields,
        ) -> Result<(Program, Self::Handles)> {
            let mut x = a.scalar()?;
            let mut y = b.scalar()?;
            let mut z = c.scalar()?;
            let step =
                a.manifest()
                    .simultaneous((&mut x, &mut y, &mut z), |(mut a, mut b, mut c)| {
                        (&mut a)
                            .result_in(ThisObject)
                            .scalar_addition(&real!(1))
                            .finish()?;
                        (&mut b)
                            .result_in(ThisObject)
                            .scalar_addition(&real!(2))
                            .finish()?;
                        (&mut c)
                            .result_in(ThisObject)
                            .scalar_addition(&real!(3))
                            .finish()
                    })?;
            Ok((a.manifest().program().transition(step), (x, y, z)))
        }
    }

    struct Selected(RealPlan<Three, Widths>);
    let Selected(plan) = Real::combinations()
        .allow_combination(Selected)
        .declare(&Three)?
        .prepare(&ExecutionContext::declare(), |key, _| {
            assert_eq!(key, [F64.key(), F32.key(), F64.key()]);
            10
        })?;
    let (x, y, z) = plan.handles();
    let mut data = Inputs::new();
    x.bind(&mut data, 1_f64)?;
    y.bind(&mut data, 2_f32)?;
    z.bind(&mut data, 3_f64)?;
    let mut run = plan.instantiate(data)?;
    run.execute()?;
    assert_eq!(run.observe(x.field())?, [2_f64]);
    assert_eq!(run.observe(y.field())?, [4_f32]);
    assert_eq!(run.observe(z.field())?, [6_f64]);
    Ok(())
}

#[test]
fn calibrate_only_the_two_permitted_rows_that_fit() -> Result<()> {
    use staged_math::compute::CostSource;
    let model = Pair::new();
    let declaration = permitted()
        .select_representation(Preferred([F64.key(), F64.key()]))
        .declare(&model)?;
    let ctx = ExecutionContext::declare()
        .memory_limit(24)
        .with_calibration(Calibration::new(
            "test-host",
            2,
            16,
            std::time::Duration::from_secs(3),
        )?);
    let mut previous = None;
    for trial_steps in [16, 0] {
        let selected = declaration.prepare(&ctx, |_, _| None)?;
        let report = match &selected {
            Precision::NarrowX(plan) => plan.resolution(),
            Precision::NarrowY(plan) => plan.resolution(),
            _ => panic!("only approved mixed assignments fit"),
        };
        assert_eq!(
            report.calibration.as_ref().unwrap().executed_steps,
            trial_steps
        );
        assert_eq!(report.unmet_preference, Some([F64.key(), F64.key()]));
        assert_eq!(report.assessments.len(), 3);
        assert!(matches!(
            report.assessments[0].recurring_ps,
            Err(Error::MemoryLimit { .. })
        ));
        assert!(report.assessments[1..].iter().all(|a| match trial_steps {
            0 => matches!(a.source, Some(CostSource::Cached(_))),
            _ => matches!(a.source, Some(CostSource::Measured(_))),
        }));
        if let Some(expected) = previous {
            assert_eq!(report.choice, expected);
        }
        previous = Some(report.choice);
    }
    assert_eq!(model.declared.borrow().len(), 3);
    Ok(())
}

#[test]
fn fresh_experiment_preparations_preserve_the_whole_ordered_assignment() -> Result<()> {
    let ctx = ExecutionContext::declare()
        .memory_limit(24)
        .with_calibration(Calibration::new(
            "host",
            2,
            16,
            std::time::Duration::from_secs(3),
        )?);
    let mut experiment = ExperimentPrecision::new("study-42", "pair-v1", ["x", "y"])?;
    let model = Pair::new();
    let selected = permitted().prepare_for(&mut experiment, &model, &ctx, |_, _| None)?;
    let report = match selected {
        Precision::NarrowX(ref p) => p.resolution(),
        Precision::NarrowY(ref p) => p.resolution(),
        _ => panic!("only mixed assignments fit"),
    };
    let chosen = report.choice;
    assert_eq!(report.calibration.as_ref().unwrap().executed_steps, 16);
    assert_eq!(experiment.widths(), Some(chosen));
    let text = experiment.record()?;
    let mut restored = ExperimentPrecision::restore("study-42", "pair-v1", ["x", "y"], &text)?;
    let model = Pair::new();
    let wider = ExecutionContext::declare();
    let prefer_full = permitted().select_representation(Preferred(<(f64, f64)>::key()));
    let selected = prefer_full.prepare_for(&mut restored, &model, &wider, |_, _| -> u128 {
        panic!("frozen precision must not be ranked again")
    })?;
    let report = match selected {
        Precision::NarrowX(ref p) => p.resolution(),
        Precision::NarrowY(ref p) => p.resolution(),
        _ => panic!("additional memory cannot change experiment precision"),
    };
    assert_eq!(report.choice, chosen);
    assert_eq!(report.assessments.len(), 1);
    assert_eq!(report.unmet_preference, Some(<(f64, f64)>::key()));
    assert!(report.calibration.is_none());
    assert_eq!(*model.declared.borrow(), [chosen]);
    assert!(matches!(
        Real::combinations()
            .allow_combination(Precision::Full)
            .prepare_for(&mut restored, &model, &wider, |_, _| None),
        Err(Error::NoAlternative)
    ));
    assert!(matches!(
        permitted()
            .select_representation(Required(<(f64, f64)>::key()))
            .prepare_for(&mut restored, &model, &wider, |_, _| None),
        Err(Error::NoAlternative)
    ));
    assert_eq!(*model.declared.borrow(), [chosen]);
    assert!(matches!(
        permitted().allow_combination(Precision::Both).prepare_for(
            &mut restored,
            &model,
            &wider.memory_limit(16),
            |_, _| None
        ),
        Err(Error::MemoryLimit {
            required: 24,
            limit: 16
        })
    ));
    assert_eq!(restored.record()?, text);
    Ok(())
}

#[test]
fn records_reject_mismatched_experiments_and_malformed_widths() -> Result<()> {
    let record = "staged-math/real-precision/v1\nstudy-42\npair-v1\nx=f32\ny=f64\n";
    let read = |text: &str| ExperimentPrecision::restore("study-42", "pair-v1", ["x", "y"], text);
    let expected = read(record)?;
    assert_eq!(expected.widths(), Some([F32.key(), F64.key()]));
    assert_eq!(expected.record()?, record);
    for invalid in [
        String::new(),
        record.replace("/v1", "/v2"),
        record.replace("study-42", "study-43"),
        record.replace("pair-v1", "pair-v2"),
        record.replace("f32", "i32"),
        record.replace("f64", "f16"),
        record.replace("x=", "y="),
        record.replace("x=f32\n", ""),
        record.trim_end().to_owned(),
        format!("{record}z=f32\n"),
        format!("{record}\n"),
    ] {
        assert!(read(&invalid).is_err());
    }
    assert!(ExperimentPrecision::restore("study-42", "pair-v1", ["y", "x"], record).is_err());
    assert!(ExperimentPrecision::restore("study-42", "pair-v1", ["x"], record).is_err());
    assert!(ExperimentPrecision::new("", "pair-v1", ["x"]).is_err());
    assert!(ExperimentPrecision::new("study-42", "pair-v1", ["x", "x"]).is_err());
    assert!(ExperimentPrecision::new("study-42", "pair-v1", ["x\ny"]).is_err());
    assert!(ExperimentPrecision::new("study-42", "pair-v1", ["x=y"]).is_err());
    Ok(())
}

#[test]
fn one_assignment_across_grants_and_case_orders_preserves_per_case_handles() -> Result<()> {
    let policy = permitted().select_representation(Preferred(<(f64, f64)>::key()));
    let roomy = ExecutionContext::declare().memory_limit(32);
    let tight = ExecutionContext::declare().memory_limit(24);
    let (a, b) = (
        Pair::new(),
        Pair {
            increment: real!(2),
            ..Pair::new()
        },
    );
    for reversed in [false, true] {
        let mut cases = [
            SweepCase::new(&a, &roomy, 1),
            SweepCase::new(&b, &tight, 100),
        ];
        if reversed {
            cases.reverse();
        }
        let mut experiment = ExperimentPrecision::new("sweep", "pair-v1", ["x", "y"])?;
        let result = policy.prepare_sweep_for(&mut experiment, &cases, |i, key, _| {
            assert_ne!(key, <(f64, f64)>::key());
            match (cases[i].steps, key[0] == F32.key()) {
                (1, true) | (100, false) => 1,
                (1, false) => 10,
                _ => 2,
            }
        })?;
        assert_eq!(result.choice, <(f64, f32)>::key());
        assert_eq!(result.total_ps, Some(110));
        assert_eq!(experiment.widths(), Some(result.choice));
        assert_eq!(result.cases.len(), 2);
        for (case, selected) in cases.iter().zip(result.cases) {
            let Precision::NarrowY(plan) = selected else {
                panic!()
            };
            assert_eq!(
                plan.resolution().unmet_preference,
                Some(<(f64, f64)>::key())
            );
            let (x, y) = plan.handles();
            let mut inputs = Inputs::new();
            x.bind(&mut inputs, 1.0_f64)?;
            y.bind(&mut inputs, 1.0_f32)?;
            let mut run = plan.instantiate(inputs)?;
            run.execute()?;
            assert_eq!(
                run.observe(x.field())?,
                [if case.steps == 1 { 2.0 } else { 3.0 }]
            );
            assert_eq!(run.observe(y.field())?, [2.0]);
        }
    }
    // Every specialization was declared once per workload per preparation.
    for model in [a, b] {
        assert_eq!(model.declared.borrow().len(), 6);
    }
    Ok(())
}

#[test]
fn replay_checks_every_case_without_recosting_or_changing_the_record() -> Result<()> {
    let host = ExecutionContext::declare();
    let tight = host
        .clone()
        .memory_limit(24)
        .with_calibration(Calibration::new(
            "test",
            1,
            8,
            std::time::Duration::from_secs(3),
        )?);
    let mut original = ExperimentPrecision::new("sweep", "pair-v1", ["x", "y"])?;
    let model = Pair::new();
    let mixed = [
        SweepCase::new(&model, &tight, 20),
        SweepCase::new(&model, &tight, 10),
    ];
    let first = permitted().prepare_sweep_for(&mut original, &mixed, |_, _, _| None)?;
    for selected in first.cases {
        let report = match selected {
            Precision::NarrowX(ref p) => p.resolution(),
            Precision::NarrowY(ref p) => p.resolution(),
            _ => panic!(),
        };
        assert_eq!(report.choice, first.choice);
        assert_eq!(report.calibration.as_ref().unwrap().executed_steps, 8);
    }
    let record = original.record()?;
    let mut restored = ExperimentPrecision::restore("sweep", "pair-v1", ["x", "y"], &record)?;
    let policy = permitted().select_representation(Preferred(<(f64, f64)>::key()));
    let no_cost = |_, _, _: &staged_math::compute::Plan| -> u128 { panic!() };
    let model = Pair::new();
    let roomy = [
        SweepCase::new(&model, &host, 20),
        SweepCase::new(&model, &host, 10),
    ];
    let replay = policy.prepare_sweep_for(&mut restored, &roomy, no_cost)?;
    assert_eq!(replay.choice, first.choice);
    assert_eq!(replay.total_ps, None);
    assert_eq!(*model.declared.borrow(), [first.choice, first.choice]);
    let impossible = host.clone().memory_limit(16);
    let later = [
        SweepCase::new(&model, &host, 1),
        SweepCase::new(&model, &impossible, 1),
    ];
    assert!(
        matches!(policy.prepare_sweep_for(&mut restored,&later,no_cost),
        Err(Error::SweepCase{index:1,cause}) if *cause == Error::MemoryLimit{required:24,limit:16})
    );
    assert_eq!(restored.record()?, record);
    Ok(())
}
