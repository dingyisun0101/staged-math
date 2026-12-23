//! An operation owner authorizes two widths for one formula and supplies cost
//! estimates to the planner. No input or output needs a run-time numeric cast.

use staged_math::{
    Axis, F32, F64, Number, Real, RealLiteral, Result, ResultIn, Scalar, ScalarOperand, Tensor,
    ThisObject,
    compute::{ExecutionContext, Inputs, Plan, Preferred, Program, Transition},
    real,
};

/// Bind the scalar and every element of the tensor at one common width.
/// Retain the original typed handles so the chosen plan can be reused.
struct Model<R: Number<Domain = Real>> {
    scale: Scalar<Real, R>,
    values: Tensor<Real, R>,
    program: Program,
}

fn declare<R: Number<Domain = Real>>(sites: &Axis) -> Result<Model<R>>
where
    RealLiteral: ScalarOperand<R>,
{
    let scale = Scalar::<Real, R>::declare()?;
    let mut values = Tensor::<Real, R>::declare([sites])?;
    let update = Transition::ordered(&mut values, |mut x| {
        (&mut x)
            .result_in(ThisObject)
            .scalar_multiplication(&scale)
            .scalar_addition(&real!(1))
            .finish()
    })?;
    Ok(Model {
        scale,
        values,
        program: Program::declare().transition(update),
    })
}

fn evaluate<R: Number<Domain = Real>>(
    model: &Model<R>,
    plan: &Plan,
    scale: R,
    initial: [R; 3],
) -> Result<Vec<R>> {
    let mut inputs = Inputs::new();
    model.scale.bind(&mut inputs, scale)?;
    model.values.bind(&mut inputs, initial)?;
    let mut run = plan.instantiate(inputs)?;
    run.execute_steps(2)?;
    run.observe(model.values.field())
}

fn main() -> Result<()> {
    let sites = Axis::with_length(3)?;
    let single = declare::<f32>(&sites)?;
    let double = declare::<f64>(&sites)?;
    let candidates = [
        (double.values.representation(), &double.program),
        (single.values.representation(), &single.program),
    ];
    // Two tensor buffers plus one scalar require 56 bytes or 28 bytes.
    // Synthetic projections exercise the policy only.
    let estimate = |key, _: &Plan| if key == F32.key() { 10 } else { 15 };
    let conservative = Real::unbound();
    let full = ExecutionContext::declare().memory_limit(56);
    assert_eq!(
        conservative.prepare(&full, candidates, estimate)?.choice,
        F64.key()
    );
    let tight = ExecutionContext::declare().memory_limit(28);
    assert!(matches!(
        conservative.prepare(&tight, candidates, estimate),
        Err(staged_math::Error::MemoryLimit {
            required: 56,
            limit: 28
        })
    ));
    let flexible = conservative
        .allow_representation(F32)
        .select_representation(Preferred(F64.key()));
    for limit in [56, 28] {
        let context = ExecutionContext::declare().memory_limit(limit);
        let selection = flexible.prepare(&context, candidates, estimate)?;
        if selection.choice == F32.key() {
            let values = evaluate(&single, &selection.plan, 2.0, [1., 2., 3.])?;
            assert_eq!(values, [7., 11., 15.]);
            assert_eq!(selection.unmet_preference, Some(F64.key()));
        } else {
            let values = evaluate(&double, &selection.plan, 2.0, [1., 2., 3.])?;
            assert_eq!(values, [7., 11., 15.]);
            assert!(selection.unmet_preference.is_none());
        }
        println!("{} bytes available, selected {:?}", limit, selection.choice);
    }
    Ok(())
}
