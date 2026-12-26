//! Each real field may lose one unit to rounding. Their sum may lose at most one.
use staged_math::{
    ExperimentPrecision, F32, F64, Number, Real, RealCombinations, RealLiteral, RealPlan,
    RealProgram, Result, ResultIn, Scalar, ScalarOperand, SweepCase, ThisObject,
    compute::{Calibration, ExecutionContext, Fixture, Inputs, Preferred, Program, Transition},
    real,
};
use std::{fs, io::Write, path::Path};

struct Pair;

fn increment<R: Number<Domain = Real>>(
    slots: staged_math::Slots<R>,
) -> Result<(Scalar<Real, R>, Transition)>
where
    RealLiteral: ScalarOperand<R>,
{
    let mut field = slots.scalar()?;
    let update = slots.manifest().ordered(&mut field, |mut x| {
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

    fn declare(
        &self,
        (a, b): (staged_math::Slots<A>, staged_math::Slots<B>),
    ) -> Result<(Program, Self::Handles)> {
        let (x, first) = increment(a)?;
        let (y, second) = increment(b)?;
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

// Each variant determines its own planner key and the types of both fields.
enum Precision {
    Full(RealPlan<Pair, (f64, f64)>),
    NarrowX(RealPlan<Pair, (f32, f64)>),
    NarrowY(RealPlan<Pair, (f64, f32)>),
}

fn evaluate<A, B>(plan: RealPlan<Pair, (A, B)>, a: A, b: B) -> Result<[f64; 2]>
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
    Ok([
        f64::from(run.observe(x.field())?[0]),
        f64::from(run.observe(y.field())?[0]),
    ])
}

fn fields(selected: Precision) -> Result<[f64; 2]> {
    match selected {
        Precision::Full(plan) => evaluate(plan, 16_777_216_f64, 16_777_216_f64),
        Precision::NarrowX(plan) => evaluate(plan, 16_777_216_f32, 16_777_216_f64),
        Precision::NarrowY(plan) => evaluate(plan, 16_777_216_f64, 16_777_216_f32),
    }
}

fn policy() -> RealCombinations<'static, Pair, Precision, 2> {
    Real::combinations()
        .allow_combination(Precision::Full)
        .allow_combination(Precision::NarrowX)
        .allow_combination(Precision::NarrowY)
        .select_representation(Preferred([F64.key(), F64.key()]))
}

fn context(limit: usize) -> Result<ExecutionContext> {
    let budget = Calibration::new("host-example-v1", 1, 8, std::time::Duration::from_secs(2))?;
    Ok(ExecutionContext::declare()
        .memory_limit(limit)
        .with_calibration(budget))
}

fn compare_grants() -> Result<()> {
    let declaration = policy().declare(&Pair)?;

    for limit in [32, 24, 16] {
        // At 24 bytes two mixed rows compete. Each trial observes both
        // fields after every step. The other limits require no comparison.
        let selected = declaration.prepare(&context(limit)?, |_, _| None);
        if limit == 16 {
            assert!(matches!(
                selected,
                Err(staged_math::Error::RejectedAlternatives(_))
            ));
            println!("16 bytes cannot fit an approved combination");
            continue;
        }
        let [x, y] = fields(selected?)?;
        let sum = x + y;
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

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.is_empty() {
        return Ok(compare_grants()?);
    }
    let (sweep, args) = match args.as_slice() {
        [flag, rest @ ..] if flag == "sweep" => (true, rest),
        single => (false, single),
    };
    let id = if sweep { "sweep-42" } else { "demo-42" };
    let (model, groups) = ("pair-v1", ["x", "y"]);
    let (mut experiment, grant, destination) = match args {
        [mode, path] if mode == "start" => (
            ExperimentPrecision::new(id, model, groups)?,
            context(24)?,
            Some(Path::new(path)),
        ),
        [mode, path] if mode == "replay" => (
            ExperimentPrecision::restore(id, model, groups, &fs::read_to_string(path)?)?,
            // Both f64 fields would now fit. Replay must retain the mixed pair.
            ExecutionContext::declare().memory_limit(32),
            None,
        ),
        _ => return Err("usage: combinations [sweep] (start NEW_PATH | replay PATH)".into()),
    };
    let plans = if sweep {
        // The first case could use full precision. Include both grants before
        // making any choice. Expected step counts affect only the projection.
        let roomy = context(32)?;
        let cases = [
            SweepCase::new(&Pair, &roomy, 10),
            SweepCase::new(&Pair, &grant, 100),
        ];
        let sweep = policy().prepare_sweep_for(&mut experiment, &cases, |_, _, _| None)?;
        if let Some(cost) = sweep.total_ps {
            println!("projected recurring cost {cost} ps");
        }
        sweep.cases
    } else {
        vec![policy().prepare_for(&mut experiment, &Pair, &grant, |_, _| None)?]
    };
    if let Some(path) = destination {
        // The application persists the decision before binding scientific inputs.
        let mut file = fs::File::create_new(path)?;
        file.write_all(experiment.record()?.as_bytes())?;
        file.sync_all()?;
    }
    let expected = experiment.widths().unwrap().map(|width| {
        if width == F32.key() {
            16_777_216.0
        } else {
            16_777_217.0
        }
    });
    for plan in plans {
        let values = fields(plan)?;
        assert_eq!(values, expected);
        println!("fields {values:?}");
    }
    Ok(())
}
