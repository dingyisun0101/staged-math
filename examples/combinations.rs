//! Each real field may lose one unit to rounding. Their sum may lose at most one.
use staged_math::{
    F64, Number, Real, RealLiteral, RealPlan, RealProgram, Result, ResultIn, Scalar, ScalarOperand,
    ThisObject,
    compute::{Calibration, ExecutionContext, Fixture, Inputs, Preferred, Program, Transition},
    real,
};

struct Pair;

fn increment<R: Number<Domain = Real>>() -> Result<(Scalar<Real, R>, Transition)>
where
    RealLiteral: ScalarOperand<R>,
{
    let mut field = Scalar::declare()?;
    let update = Transition::ordered(&mut field, |mut x| {
        (&mut x)
            .result_in(ThisObject)
            .scalar_addition(&real!(1))
            .finish()
    })?;
    Ok((field, update))
}

impl<A, B> RealProgram<(A, B)> for Pair
where
    A: Number<Domain = Real>,
    B: Number<Domain = Real>,
    RealLiteral: ScalarOperand<A> + ScalarOperand<B>,
{
    type Handles = (Scalar<Real, A>, Scalar<Real, B>);

    fn declare(&self) -> Result<(Program, Self::Handles)> {
        let (x, first) = increment()?;
        let (y, second) = increment()?;
        // Generate isolated, exactly typed inputs only when a trial is needed.
        let fixture = Fixture::new("two-increments-v1")
            .input(x.field(), || Ok([A::default()]))
            .input(y.field(), || Ok([B::default()]))
            .observe_field(x.field())
            .observe_field(y.field());
        Ok((
            Program::declare()
                .transition(first)
                .transition(second)
                .with_fixture(fixture),
            (x, y),
        ))
    }
}

// Each variant determines its own planner key and the types of both fields.
enum Precision {
    Full(RealPlan<Pair, (f64, f64)>),
    NarrowX(RealPlan<Pair, (f32, f64)>),
    NarrowY(RealPlan<Pair, (f64, f32)>),
}

fn evaluate<A, B>(plan: RealPlan<Pair, (A, B)>, a: A, b: B) -> Result<f64>
where
    A: Number<Domain = Real>,
    B: Number<Domain = Real>,
    RealLiteral: ScalarOperand<A> + ScalarOperand<B>,
    f64: From<A> + From<B>,
{
    if let Some(report) = &plan.resolution().calibration {
        println!(
            "{} setup steps for {}",
            report.executed_steps, report.workload
        );
    }
    let (x, y) = plan.handles();
    let mut inputs = Inputs::new();
    x.bind(&mut inputs, a)?;
    y.bind(&mut inputs, b)?;
    let mut run = plan.instantiate(inputs)?;
    run.execute()?;
    // Explicitly widen the observations before checking the combined error.
    Ok(f64::from(run.observe(x.field())?[0]) + f64::from(run.observe(y.field())?[0]))
}

fn main() -> Result<()> {
    let declaration = Real::combinations()
        .allow_combination(Precision::Full)
        .allow_combination(Precision::NarrowX)
        .allow_combination(Precision::NarrowY)
        .select_representation(Preferred([F64.key(), F64.key()]))
        .declare(&Pair)?;

    for limit in [32, 24, 16] {
        // At 24 bytes two mixed rows compete. Each trial observes both
        // fields after every step. The other limits require no comparison.
        let budget = Calibration::new("host-example-v1", 1, 8, std::time::Duration::from_secs(2))?;
        let context = ExecutionContext::declare()
            .memory_limit(limit)
            .with_calibration(budget);
        let selected = declaration.prepare(&context, |_, _| None);
        if limit == 16 {
            assert!(matches!(
                selected,
                Err(staged_math::Error::RejectedAlternatives(_))
            ));
            println!("16 bytes cannot fit an approved combination");
            continue;
        }
        let sum = match selected? {
            Precision::Full(plan) => evaluate(plan, 16_777_216_f64, 16_777_216_f64)?,
            Precision::NarrowX(plan) => evaluate(plan, 16_777_216_f32, 16_777_216_f64)?,
            Precision::NarrowY(plan) => evaluate(plan, 16_777_216_f64, 16_777_216_f32)?,
        };
        assert_eq!(
            sum,
            if limit == 32 {
                33_554_434.0
            } else {
                33_554_433.0
            }
        );
        println!("{limit} bytes available, sum {sum}");
    }
    Ok(())
}
