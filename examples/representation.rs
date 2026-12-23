//! Declare one formula and match once before supplying typed inputs.
use staged_math::{
    Axis, F32, F64, Number, PreparedReal, Real, RealLiteral, RealPlan, RealProgram, Result,
    ResultIn, Scalar, ScalarOperand, Tensor, ThisObject,
    compute::{ExecutionContext, Inputs, Plan, Preferred, Program, Transition},
    real,
};

struct ScaleAndShift {
    sites: Axis,
}

struct Handles<R: Number<Domain = Real>> {
    scale: Scalar<Real, R>,
    values: Tensor<Real, R>,
}

impl<R: Number<Domain = Real>> RealProgram<R> for ScaleAndShift
where
    RealLiteral: ScalarOperand<R>,
{
    type Handles = Handles<R>;

    fn declare(&self) -> Result<(Program, Handles<R>)> {
        let scale = Scalar::<Real, R>::declare()?;
        let mut values = Tensor::<Real, R>::declare([&self.sites])?;
        let update = Transition::ordered(&mut values, |mut x| {
            (&mut x)
                .result_in(ThisObject)
                .scalar_multiplication(&scale)
                .scalar_addition(&real!(1))
                .finish()
        })?;
        Ok((
            Program::declare().transition(update),
            Handles { scale, values },
        ))
    }
}

fn evaluate<R: Number<Domain = Real>>(
    prepared: &RealPlan<ScaleAndShift, R>,
    scale: R,
    initial: [R; 3],
) -> Result<Vec<R>>
where
    RealLiteral: ScalarOperand<R>,
{
    let fields = prepared.handles();
    let mut inputs = Inputs::new();
    fields.scale.bind(&mut inputs, scale)?;
    fields.values.bind(&mut inputs, initial)?;
    let mut run = prepared.instantiate(inputs)?;
    run.execute_steps(2)?;
    run.observe(fields.values.field())
}

fn main() -> Result<()> {
    let model = ScaleAndShift {
        sites: Axis::with_length(3)?,
    };
    // Two tensor buffers plus one scalar require 56 bytes or 28 bytes.
    // Synthetic projections exercise the policy only.
    let estimate = |key, _: &Plan| if key == F32.key() { 10 } else { 15 };
    let conservative = Real::unbound().declare(&model)?;
    let tight = ExecutionContext::declare().memory_limit(28);
    assert!(matches!(
        conservative.prepare(&tight, estimate),
        Err(staged_math::Error::MemoryLimit {
            required: 56,
            limit: 28
        })
    ));

    let declaration = Real::unbound()
        .allow_representation(F32)
        .select_representation(Preferred(F64.key()))
        .declare(&model)?;
    for limit in [56, 28] {
        let context = ExecutionContext::declare().memory_limit(limit);
        let selected = declaration.prepare(&context, estimate)?;
        println!(
            "{} bytes available, selected {:?}",
            limit,
            selected.resolution().choice
        );
        match selected {
            PreparedReal::F32(plan) => {
                assert_eq!(limit, 28);
                let values: Vec<f32> = evaluate(&plan, 2.0, [1., 2., 3.])?;
                assert_eq!(values, [7., 11., 15.]);
            }
            PreparedReal::F64(plan) => {
                assert_eq!(limit, 56);
                let values: Vec<f64> = evaluate(&plan, 2.0, [1., 2., 3.])?;
                assert_eq!(values, [7., 11., 15.]);
            }
        }
    }
    Ok(())
}
