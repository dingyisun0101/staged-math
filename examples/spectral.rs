//! Apply the same imaginary factor twice around a transform round trip.
use staged_math::{
    compute::{ExecutionContext, Field, Inputs, Result},
    fourier::Complex,
    spectral::{Operation::*, program},
};
fn main() -> Result<()> {
    let mut z = Field::new([64])?;
    let mask = Field::new([64])?;
    let mut inputs = Inputs::new();
    let initial: Vec<_> = (0..64).map(|i| Complex::new(f64::from(i), 0.)).collect();
    inputs.bind(&z, initial.clone())?;
    inputs.bind(&mask, vec![Complex::new(0., 1.); 64])?;
    let step = program(
        &mut z,
        &[Multiply(&mask), Forward, Inverse, Multiply(&mask)],
    )?;
    let ctx = ExecutionContext::declare();
    let ctx = if std::env::args().any(|v| v == "--gpu") {
        ctx.require_gpu()
    } else {
        ctx
    };
    let mut run = step.start(&ctx, inputs)?;
    run.execute()?;
    for (actual, expected) in run.observe(&z)?.iter().zip(initial) {
        assert!((*actual + expected).norm() < 1e-10);
    }
    println!("{:?}", run.execution_report());
    Ok(())
}
