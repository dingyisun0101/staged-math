//! Planning a first binding never authorizes a conversion of a bound value.
#![cfg(feature = "deferred")]
use staged_math::{
    compute::{
        Automatic, ExecutionContext, Inputs, Measurement, Preferred, Program, Required, Transition,
    },
    *,
};

struct Value<R: Number<Domain = Real>> {
    x: Scalar<Real, R>,
    original: Measurement<R>,
    program: Program,
}

fn increment<R: Number<Domain = Real>>() -> Result<Value<R>>
where
    RealLiteral: ScalarOperand<R>,
{
    let mut x = Scalar::<Real, R>::declare()?;
    let original = (&x).result_in(NewObject).at_initialization().finish()?;
    let step = Transition::ordered(&mut x, |mut state| {
        (&mut state)
            .result_in(ThisObject)
            .scalar_addition(&real!(1))
            .finish()
    })?;
    Ok(Value {
        x,
        program: Program::declare().retain(&original).transition(step),
        original,
    })
}

#[test]
fn selection_admits_exact_inputs_before_any_value_is_supplied() -> Result<()> {
    let f = increment::<f32>()?;
    let d = increment::<f64>()?;
    let variants = [
        (f.x.representation(), &f.program),
        (d.x.representation(), &d.program),
    ];
    let ctx = ExecutionContext::declare();
    let eligible = Real::unbound().allow_representation(F32);
    let auto = eligible.prepare(
        &ctx,
        variants,
        |key, _| if key == F32.key() { 1 } else { 2 },
    )?;
    let prefer_double = eligible.select_representation(Preferred(F64.key()));
    let wide = prefer_double.prepare(&ctx, variants, |_, _| 1)?;
    assert_eq!(auto.choice, F32.key());
    assert_eq!(wide.choice, F64.key());
    let mut a = Inputs::new();
    let mut b = Inputs::new();
    f.x.bind(&mut a, 16_777_216.0_f32)?;
    d.x.bind(&mut b, 16_777_216.0_f64)?;
    assert!(matches!(
        wide.plan.instantiate(&a),
        Err(Error::MissingBinding { .. })
    ));
    assert!(matches!(
        auto.plan.instantiate(&b),
        Err(Error::MissingBinding { .. })
    ));
    let mut single = auto.plan.instantiate(&a)?;
    let mut double = wide.plan.instantiate(&b)?;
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
    let limited = ctx.memory_limit(12);
    let narrow = prefer_double.prepare(&limited, variants, |_, _| 1)?;
    assert_eq!(narrow.unmet_preference, Some(F64.key()));
    assert_eq!(
        narrow.assessments[1].recurring_ps,
        Err(Error::MemoryLimit {
            required: 24,
            limit: 12
        })
    );
    assert!(matches!(
        prefer_double
            .select_representation(Required(F64.key()))
            .prepare(&limited, variants, |_, _| 1),
        Err(Error::MemoryLimit {
            required: 24,
            limit: 12
        })
    ));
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
fn omission_and_automatic_never_cost_a_narrow_candidate() -> Result<()> {
    let f = increment::<f32>()?;
    let d = increment::<f64>()?;
    let variants = [
        (f.x.representation(), &f.program),
        (d.x.representation(), &d.program),
    ];
    let context = ExecutionContext::declare();
    for binding in [
        Real::unbound(),
        Real::unbound().select_representation(Automatic),
        Real::unbound().select_representation(Preferred(F64.key())),
    ] {
        let selected = binding.prepare(&context, variants, |key, _| {
            assert_eq!(key, F64.key());
            1_000_000
        })?;
        assert_eq!(selected.choice, F64.key());
        assert_eq!(selected.assessments.len(), 1);
        assert!(!binding.admits(F32.key()));
        assert!(matches!(
            binding.prepare(
                &context.clone().memory_limit(12),
                variants,
                |_, _| unreachable!()
            ),
            Err(Error::MemoryLimit {
                required: 24,
                limit: 12
            })
        ));
        assert!(matches!(
            binding.prepare(&context, [variants[0]], |_, _| unreachable!()),
            Err(Error::NoAlternative)
        ));
    }
    Ok(())
}

#[test]
fn explicit_requests_survive_automatic_and_cannot_erase_requirements() -> Result<()> {
    let f = increment::<f32>()?;
    let d = increment::<f64>()?;
    let variants = [
        (f.x.representation(), &f.program),
        (d.x.representation(), &d.program),
    ];
    let context = ExecutionContext::declare();
    let preferred = Real::unbound()
        .select_representation(Preferred(F32.key()))
        .select_representation(Automatic);
    let narrow = preferred.prepare(
        &context,
        variants,
        |key, _| if key == F64.key() { 1 } else { 20 },
    )?;
    assert_eq!(narrow.choice, F32.key());
    let required = preferred
        .select_representation(Required(F64.key()))
        .select_representation(Automatic);
    let wide = required.prepare(&context, variants, |_, _| 1)?;
    assert_eq!(wide.choice, F64.key());
    assert_eq!(wide.unmet_preference, Some(F32.key()));
    let conflicting = required.select_representation(Required(F32.key()));
    assert!(matches!(
        conflicting.prepare(&context, variants, |_, _| unreachable!()),
        Err(Error::Kernel(_))
    ));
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
