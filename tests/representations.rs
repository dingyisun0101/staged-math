//! Planning a first binding never authorizes a conversion of a bound value.
#![cfg(feature = "deferred")]
use staged_math::{
    compute::{
        Automatic, Calibration, ExecutionContext, Fixture, Inputs, Measurement, Preferred, Program,
        Required, Transition,
    },
    *,
};

use std::cell::Cell;

struct Value<R: Number<Domain = Real>> {
    x: Scalar<Real, R>,
    original: Measurement<R>,
}

struct Increment {
    amount: RealLiteral,
    declarations: Cell<usize>,
}

impl Increment {
    fn one() -> Self {
        Self {
            amount: real!(1),
            declarations: Cell::new(0),
        }
    }
}

impl<R: Number<Domain = Real>> RealProgram<R> for Increment
where
    RealLiteral: ScalarOperand<R>,
{
    type Handles = Value<R>;

    fn declare(&self) -> Result<(Program, Value<R>)> {
        self.declarations.set(self.declarations.get() + 1);
        let mut x = Scalar::<Real, R>::declare()?;
        let original = (&x).result_in(NewObject).at_initialization().finish()?;
        let step = Transition::ordered(&mut x, |mut state| {
            (&mut state)
                .result_in(ThisObject)
                .scalar_addition(&self.amount)
                .finish()
        })?;
        let fixture = Fixture::new("increment-v1")
            .input(x.field(), || Ok([R::default()]))
            .observe(&original);
        Ok((
            Program::declare()
                .retain(&original)
                .transition(step)
                .with_fixture(fixture),
            Value { x, original },
        ))
    }
}

#[test]
fn selection_admits_exact_inputs_before_any_value_is_supplied() -> Result<()> {
    let ctx = ExecutionContext::declare();
    let declaration = Real::unbound()
        .allow_representation(F32)
        .declare(&Increment::one())?;
    let auto = declaration.prepare(&ctx, |key, _| if key == F32.key() { 1 } else { 2 })?;
    let tied = declaration.prepare(&ctx, |_, _| 1)?;
    drop(declaration);
    let PreparedReal::F32(narrow) = auto else {
        panic!("lower projected cost should win")
    };
    let PreparedReal::F64(wide) = tied else {
        panic!("f64 should win a tie")
    };
    let (f, d) = (narrow.handles(), wide.handles());
    let mut a = Inputs::new();
    let mut b = Inputs::new();
    f.x.bind(&mut a, 16_777_216.0_f32)?;
    d.x.bind(&mut b, 16_777_216.0_f64)?;
    assert!(matches!(
        wide.instantiate(&a),
        Err(Error::MissingBinding { .. })
    ));
    assert!(matches!(
        narrow.instantiate(&b),
        Err(Error::MissingBinding { .. })
    ));
    let mut single = narrow.instantiate(a)?;
    let mut double = wide.instantiate(b)?;
    single.execute()?;
    double.execute()?;
    assert_eq!(single.observe(&f.original)?, 16_777_216.0_f32);
    assert_eq!(double.observe(&d.original)?, 16_777_216.0_f64);
    // Both inputs were exactly representable. The arithmetic itself differs.
    assert_eq!(single.observe(f.x.field())?, [16_777_216.0_f32]);
    assert_eq!(double.observe(d.x.field())?, [16_777_217.0_f64]);
    assert_eq!(
        double.restore(&single.checkpoint()?),
        Err(Error::IncompatibleCheckpoint)
    );
    assert_eq!(double.observe(d.x.field())?, [16_777_217.0_f64]);
    Ok(())
}

#[test]
fn preparation_reuses_declarations_but_checkpoint_identity_belongs_to_one_plan() -> Result<()> {
    let model = Increment::one();
    let declaration = Real::unbound().allow_representation(F32).declare(&model)?;
    let estimates = Cell::new(0);
    let prepare = || {
        declaration.prepare(&ExecutionContext::declare(), |key, _| {
            estimates.set(estimates.get() + 1);
            if key == F32.key() { 10 } else { 20 }
        })
    };
    let PreparedReal::F32(first) = prepare()? else {
        unreachable!()
    };
    let fields = first.handles();
    let mut inputs = Inputs::new();
    fields.x.bind(&mut inputs, 3_f32)?;
    let mut a = first.instantiate(&inputs)?;
    let mut b = first.instantiate(&inputs)?;
    a.execute_steps(64)?;
    let checkpoint = a.checkpoint()?;
    assert_eq!(b.observe(fields.x.field())?, [3_f32]);
    b.restore(&checkpoint)?;
    b.execute()?;
    assert_eq!(b.observe(fields.x.field())?, [68_f32]);
    assert_eq!(b.observe(&fields.original)?, 3_f32);
    assert_eq!(estimates.get(), 2);

    let PreparedReal::F32(second) = prepare()? else {
        unreachable!()
    };
    assert!(std::ptr::eq(fields, second.handles()));
    let mut other = second.instantiate(&inputs)?;
    assert_eq!(
        other.restore(&checkpoint),
        Err(Error::IncompatibleCheckpoint)
    );
    assert_eq!(other.observe(fields.x.field())?, [3_f32]);
    let separate = Real::unbound()
        .select_representation(Required(F32.key()))
        .declare(&Increment::one())?
        .prepare(&ExecutionContext::declare(), |_, _| 1)?;
    let PreparedReal::F32(separate) = separate else {
        unreachable!()
    };
    assert!(matches!(
        separate.instantiate(inputs),
        Err(Error::MissingBinding { .. })
    ));
    assert_eq!(model.declarations.get(), 2);
    assert_eq!(estimates.get(), 4);
    Ok(())
}

#[test]
fn only_an_admitted_width_can_replace_an_infeasible_preference() -> Result<()> {
    let eligible = Real::unbound()
        .allow_representation(F32)
        .select_representation(Preferred(F64.key()));
    let declaration = eligible.declare(&Increment::one())?;
    let ctx = ExecutionContext::declare();
    let full = declaration.prepare(&ctx, |key, _| if key == F32.key() { 1 } else { 2 })?;
    assert!(matches!(full, PreparedReal::F64(_)));
    let limited = ctx.memory_limit(12);
    let narrow = declaration.prepare(&limited, |key, _| {
        assert_eq!(key, F32.key());
        1
    })?;
    assert!(matches!(narrow, PreparedReal::F32(_)));
    assert_eq!(narrow.resolution().unmet_preference, Some(F64.key()));
    assert_eq!(
        narrow.resolution().assessments[0].recurring_ps,
        Err(Error::MemoryLimit {
            required: 24,
            limit: 12
        })
    );
    assert!(matches!(
        eligible
            .select_representation(Required(F64.key()))
            .declare(&Increment::one())?
            .prepare(&limited, |_, _| -> u128 { unreachable!() }),
        Err(Error::MemoryLimit {
            required: 24,
            limit: 12
        })
    ));
    Ok(())
}

#[test]
fn an_inexact_literal_rejects_only_the_affected_width_before_costing() -> Result<()> {
    let model = Increment {
        amount: real!(16_777_217),
        ..Increment::one()
    };
    let ctx = ExecutionContext::declare();
    let preferred = Real::unbound().select_representation(Preferred(F32.key()));
    let selected = preferred.declare(&model)?.prepare(&ctx, |key, _| {
        assert_eq!(key, F64.key());
        1
    })?;
    let error = Error::Kernel("real literal outside representation");
    assert_eq!(selected.resolution().unmet_preference, Some(F32.key()));
    assert_eq!(
        selected.resolution().assessments[1].recurring_ps,
        Err(error.clone())
    );
    let PreparedReal::F64(plan) = selected else {
        unreachable!()
    };
    let mut inputs = Inputs::new();
    plan.handles().x.bind(&mut inputs, 0_f64)?;
    let mut run = plan.instantiate(inputs)?;
    run.execute()?;
    assert_eq!(run.observe(plan.handles().x.field())?, [16_777_217_f64]);
    assert!(matches!(
        preferred.select_representation(Required(F32.key())).declare(&model)?
            .prepare(&ctx, |_, _| -> u128 { unreachable!() }),
        Err(e) if e == error
    ));
    Ok(())
}

#[test]
fn a_failed_step_cannot_change_the_chosen_width() -> Result<()> {
    let model = Increment {
        amount: real!(3.0e38),
        ..Increment::one()
    };
    let selected = Real::unbound()
        .allow_representation(F32)
        .declare(&model)?
        .prepare(&ExecutionContext::declare(), |key, _| {
            if key == F32.key() { 1 } else { 2 }
        })?;
    let PreparedReal::F32(plan) = selected else {
        unreachable!()
    };
    let mut inputs = Inputs::new();
    plan.handles().x.bind(&mut inputs, 3.0e38_f32)?;
    let mut run = plan.instantiate(inputs)?;
    assert!(matches!(
        run.execute(),
        Err(Error::Execution {
            completed_steps: 0,
            ..
        })
    ));
    assert_eq!(run.observe(plan.handles().x.field())?, [3.0e38_f32]);
    assert_eq!(plan.resolution().choice, F32.key());
    Ok(())
}

#[test]
fn equal_sizes_never_establish_signedness_or_component_width() {
    assert_ne!(I32.key(), U32.key());
    assert_ne!(I64.key(), U64.key());
    assert_ne!(
        Encoding::<ComplexValue<f32>>::TYPE.key(),
        Encoding::<ComplexValue<f64>>::TYPE.key()
    );
    assert_eq!(Encoding::<f64>::TYPE.key(), F64.key());
}

#[test]
fn planned_width_never_relaxes_exactness_of_an_explicit_conversion() -> Result<()> {
    let x = Scalar::<Integer>::declare()?;
    let narrow = (&x)
        .result_in(NewObject)
        .into_domain::<Real>()
        .into_representation::<f32>()
        .finish()?;
    let wide = (&x).result_in(NewObject).into_domain::<Real>().finish()?;
    let a = Program::declare().retain(&narrow);
    let b = Program::declare().retain(&wide);
    let selected = ExecutionContext::declare().prepare_alternatives(
        Required(F32.key()),
        [(F32.key(), &a), (F64.key(), &b)],
        |_, _| 1,
    )?;
    for n in [42, 16_777_217] {
        let mut data = Inputs::new();
        x.bind(&mut data, n)?;
        let run = selected.plan.instantiate(data)?;
        if n == 42 {
            assert_eq!(run.observe(&narrow)?, 42.0_f32)
        } else {
            assert_eq!(
                run.observe(&narrow),
                Err(Error::Kernel("inexact representation conversion"))
            )
        }
        assert_eq!(run.observe(x.field())?, [n]);
    }
    Ok(())
}

#[test]
fn omission_and_automatic_never_declare_or_cost_a_narrow_candidate() -> Result<()> {
    let context = ExecutionContext::declare();
    for binding in [
        Real::unbound(),
        Real::unbound().select_representation(Automatic),
        Real::unbound().select_representation(Preferred(F64.key())),
    ] {
        let model = Increment::one();
        let declaration = binding.declare(&model)?;
        let selected = declaration.prepare(&context, |key, _| {
            assert_eq!(key, F64.key());
            1_000_000
        })?;
        assert!(matches!(selected, PreparedReal::F64(_)));
        assert_eq!(selected.resolution().assessments.len(), 1);
        assert!(!binding.admits(F32.key()));
        assert!(matches!(
            declaration.prepare(&context.clone().memory_limit(12), |_, _| -> u128 {
                unreachable!()
            }),
            Err(Error::MemoryLimit {
                required: 24,
                limit: 12
            })
        ));
        assert_eq!(model.declarations.get(), 1);
    }
    Ok(())
}

#[test]
fn explicit_requests_survive_automatic_and_cannot_erase_requirements() -> Result<()> {
    let model = Increment::one();
    let context = ExecutionContext::declare();
    let preferred = Real::unbound()
        .select_representation(Preferred(F32.key()))
        .select_representation(Automatic);
    let narrow = preferred
        .declare(&model)?
        .prepare(&context, |key, _| if key == F64.key() { 1 } else { 20 })?;
    assert!(matches!(narrow, PreparedReal::F32(_)));
    assert_eq!(model.declarations.get(), 2);
    let required = preferred
        .select_representation(Required(F64.key()))
        .select_representation(Automatic);
    let wide = required.declare(&model)?.prepare(&context, |_, _| 1)?;
    assert!(matches!(wide, PreparedReal::F64(_)));
    assert_eq!(wide.resolution().unmet_preference, Some(F32.key()));
    assert_eq!(model.declarations.get(), 3);
    let conflicting = required.select_representation(Required(F32.key()));
    assert!(matches!(conflicting.declare(&model), Err(Error::Kernel(_))));
    assert_eq!(model.declarations.get(), 3);
    Ok(())
}

#[test]
fn a_later_operand_cannot_infer_permission_for_single_precision() -> Result<()> {
    let default = Scalar::<Real>::declare()?;
    assert_eq!(default.representation(), F64.key());
    let inferred: Result<Scalar<Real, f32>> = Scalar::<Real>::select_representation(Automatic);
    assert!(inferred.is_err());
    let explicit = Scalar::<Real>::select_representation(Required(F32))?;
    assert_eq!(explicit.representation(), F32.key());
    let preferred = Scalar::<Real>::select_representation(Preferred(F32))?;
    assert_eq!(preferred.representation(), F32.key());
    Ok(())
}

#[test]
fn calibration_keeps_the_initial_measurement_private_to_the_fixture_run() -> Result<()> {
    let ctx = ExecutionContext::declare().with_calibration(Calibration::new(
        "test-host",
        4,
        32,
        std::time::Duration::from_secs(3),
    )?);
    let model = Increment::one();
    let fixed = Real::unbound()
        .declare(&model)?
        .prepare(&ctx, |_, _| None)?;
    assert!(fixed.resolution().calibration.is_none());
    let selected = Real::unbound()
        .allow_representation(F32)
        .declare(&model)?
        .prepare(&ctx, |_, _| None)?;
    assert_eq!(
        selected
            .resolution()
            .calibration
            .as_ref()
            .unwrap()
            .executed_steps,
        32
    );
    let mut inputs = Inputs::new();
    match selected {
        PreparedReal::F32(p) => {
            p.handles().x.bind(&mut inputs, 5_f32)?;
            let run = p.instantiate(inputs)?;
            assert_eq!(run.completed_steps(), 0);
            assert_eq!(run.observe(&p.handles().original)?, 5_f32);
        }
        PreparedReal::F64(p) => {
            p.handles().x.bind(&mut inputs, 5_f64)?;
            let run = p.instantiate(inputs)?;
            assert_eq!(run.completed_steps(), 0);
            assert_eq!(run.observe(&p.handles().original)?, 5_f64);
        }
    }
    Ok(())
}

#[test]
fn frozen_single_width_never_grants_new_permission() -> Result<()> {
    let mut experiment = ExperimentPrecision::new("run-42", "increment-v1", ["x"])?;
    assert!(experiment.record().is_err());
    let allowed = Real::unbound().allow_representation(F32);
    let model = Increment::one();
    let ctx = ExecutionContext::declare();
    // Initial failure must leave the experiment unresolved.
    assert!(matches!(
        allowed.prepare_for(&mut experiment, &model, &ctx, |_, _| None),
        Err(Error::MissingCostEvidence)
    ));
    assert!(experiment.widths().is_none());
    let first = allowed.prepare_for(&mut experiment, &model, &ctx, |key, _| {
        if key == F32.key() { 1 } else { 2 }
    })?;
    assert!(matches!(first, PreparedReal::F32(_)));
    let text = experiment.record()?;
    assert_eq!(
        text,
        "staged-math/real-precision/v1\nrun-42\nincrement-v1\nx=f32\n"
    );

    let mut replay = ExperimentPrecision::restore("run-42", "increment-v1", ["x"], &text)?;
    let model = Increment::one();
    let no_cost = |_, _: &compute::Plan| -> u128 { panic!("replay cannot rank widths") };
    for restricted in [
        Real::unbound(),
        allowed.clone().select_representation(Required(F64.key())),
    ] {
        assert!(matches!(
            restricted.prepare_for(&mut replay, &model, &ctx, no_cost),
            Err(Error::NoAlternative)
        ));
    }
    assert_eq!(model.declarations.get(), 0);
    let preferred = allowed.select_representation(Preferred(F64.key()));
    for frozen in [&mut experiment, &mut replay] {
        let selected = preferred.prepare_for(frozen, &model, &ctx, no_cost)?;
        assert!(matches!(selected, PreparedReal::F32(_)));
        let report = selected.resolution();
        assert_eq!(report.unmet_preference, Some(F64.key()));
        assert!(report.calibration.is_none());
        assert_eq!(report.assessments.len(), 1);
        assert_eq!(report.assessments[0].recurring_ps, Ok(None));
        assert_eq!(frozen.record()?, text);
    }
    assert_eq!(model.declarations.get(), 2);
    Ok(())
}

#[test]
fn frozen_width_cannot_fall_back_on_lost_resources_or_a_failed_declaration() -> Result<()> {
    let ctx = ExecutionContext::declare();
    let mut frozen = ExperimentPrecision::new("test", "increment-v1", ["x"])?;
    let model = Increment::one();
    let allowed = Real::unbound().allow_representation(F32);
    let selected = allowed.prepare_for(&mut frozen, &model, &ctx, |_, _| 1)?;
    assert!(matches!(selected, PreparedReal::F64(_)));
    let tight = ctx.clone().memory_limit(12);
    assert!(matches!(
        allowed.prepare_for(&mut frozen, &model, &tight, |_, _| None),
        Err(Error::MemoryLimit {
            required: 24,
            limit: 12
        })
    ));
    assert_eq!(frozen.widths(), Some([F64.key()]));

    let mut narrow = ExperimentPrecision::new("test-2", "increment-v1", ["x"])?;
    let selected = allowed.prepare_for(&mut narrow, &model, &tight, |_, _| None)?;
    assert!(matches!(selected, PreparedReal::F32(_)));
    let bad = Increment {
        amount: real!(16_777_217),
        ..Increment::one()
    };
    assert!(matches!(
        allowed.prepare_for(&mut narrow, &bad, &ctx, |_, _| None),
        Err(Error::Kernel("real literal outside representation"))
    ));
    assert_eq!(bad.declarations.get(), 1);
    assert_eq!(narrow.widths(), Some([F32.key()]));
    Ok(())
}

#[test]
fn a_sweep_freezes_only_after_every_case_succeeds() -> Result<()> {
    let policy = Real::unbound().allow_representation(F32);
    let mut experiment = ExperimentPrecision::new("sweep", "increment-v1", ["x"])?;
    let host = ExecutionContext::declare();
    let small = host.clone().memory_limit(12);
    let narrow = Increment::one();
    let exact = Increment {
        amount: real!(16_777_217),
        ..Increment::one()
    };
    let cheap = SweepCase::new(&narrow, &small, 5);
    let wide = SweepCase::new(&exact, &host, 1);
    let no_cost = |_, _, _: &compute::Plan| -> u128 { panic!() };
    // f64 cannot fit case zero and f32 cannot express case one's literal.
    assert!(
        matches!(policy.prepare_sweep_for(&mut experiment,&[cheap,wide],no_cost),
        Err(Error::RejectedAlternatives(errors)) if matches!(errors.as_slice(), [
            Error::SweepCase{index:0,..},Error::SweepCase{index:1,..}
        ]))
    );
    assert!(experiment.widths().is_none());
    let flexible = SweepCase::new(&narrow, &host, 5);
    assert!(
        matches!(policy.prepare_sweep_for(&mut experiment,&[flexible,flexible],|_,_,_| None),
        Err(Error::SweepCase{index:0,cause}) if *cause == Error::MissingCostEvidence)
    );
    assert!(experiment.widths().is_none());
    let success = policy.prepare_sweep_for(&mut experiment, &[flexible, wide], |_, key, _| {
        assert_eq!(key, F64.key());
        7
    })?;
    assert_eq!(success.total_ps, Some(42));
    assert!(
        success
            .cases
            .iter()
            .all(|s| matches!(s, PreparedReal::F64(_)))
    );
    let record = experiment.record()?;
    assert!(
        matches!(policy.prepare_sweep_for(&mut experiment,&[wide,cheap],no_cost),
        Err(Error::SweepCase{index:1,cause}) if *cause == Error::MemoryLimit{required:24,limit:12})
    );
    assert_eq!(experiment.record()?, record);
    Ok(())
}
