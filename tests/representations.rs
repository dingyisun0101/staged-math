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
    let auto =
        ctx.prepare_alternatives(
            Automatic,
            variants,
            |key, _| if key == F32.key() { 1 } else { 2 },
        )?;
    let wide = ctx.prepare_alternatives(Preferred(F64.key()), variants, |_, _| 1)?;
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
    let narrow = limited.prepare_alternatives(Preferred(F64.key()), variants, |_, _| 1)?;
    assert_eq!(narrow.unmet_preference, Some(F64.key()));
    assert_eq!(
        narrow.assessments[1].recurring_ps,
        Err(Error::MemoryLimit {
            required: 24,
            limit: 12
        })
    );
    assert!(matches!(
        limited.prepare_alternatives(Required(F64.key()), variants, |_, _| 1),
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
