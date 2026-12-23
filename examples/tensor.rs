//! Align a second instrument's readings to a shared site order, then compare
//! live and initial results after a change to the first instrument's values.
use staged_math::{
    Axis, NewObject, Real, Result, ResultIn, Tensor, ThisObject,
    compute::{ExecutionContext, Inputs, Program, Transition},
    real,
};

fn main() -> Result<()> {
    let sites = Axis::with_length(3)?;
    let sensor_order = Axis::with_length(3)?;
    let mut x = Tensor::<Real>::declare([&sites])?;
    let y = Tensor::<Real>::declare([&sensor_order])?;

    // Sensor entries [2, 0, 1] correspond to sites [0, 1, 2].
    let average = (&y)
        .result_in(NewObject)
        .align_axis(0, &sites, [2, 0, 1])
        .tensor_addition(&x)
        .scalar_division(&real!(2))
        .finish()?;
    let initial = average.at_initialization();
    let step = Transition::ordered(&mut x, |mut state| {
        (&mut state)
            .result_in(ThisObject)
            .scalar_addition(&real!(1))
            .finish()
    })?;
    let plan = Program::declare()
        .retain(&average)
        .retain(&initial)
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    let mut inputs = Inputs::new();
    x.bind(&mut inputs, [10., 20., 30.])?;
    y.bind(&mut inputs, [22., 32., 12.])?;
    let mut run = plan.instantiate(inputs)?;
    run.execute()?;
    let before = run.observe(&initial)?;
    let after = run.observe(&average)?;
    assert_eq!(before, [11., 21., 31.]);
    assert_eq!(after, [11.5, 21.5, 31.5]);
    println!("Initial averages {before:?}\nCurrent averages {after:?}");
    Ok(())
}
