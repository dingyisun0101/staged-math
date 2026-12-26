//! Apply the same imaginary factor twice around a transform round trip.
use staged_math::{
    compute::{ExecutionContext, Inputs, Result},
    fourier::Complex,
    spectral::{Operation::*, program},
};
fn main() -> Result<()> {
    use staged_math::compute::{Executor, Precision, specialize};
    let precision = if std::env::var("PRECISION").as_deref() == Ok("f32") {
        Precision::Single
    } else {
        Precision::Double
    };
    let context = ExecutionContext::declare().with_precision(precision);
    specialize!(context.manifest(), |fields, Real| {
        let mut z = staged_math::spectral::signal(fields, [64])?;
        let mask = staged_math::spectral::signal(fields, [64])?;
        let mut inputs = Inputs::new();
        let initial: Vec<_> = (0..64).map(|i| Complex::new(i as Real, 0.)).collect();
        inputs.bind(&z, initial.clone())?;
        inputs.bind(&mask, vec![Complex::new(0., 1.); 64])?;
        let step = program(
            &mut z,
            &[Multiply(&mask), Forward, Inverse, Multiply(&mask)],
        )?;
        let ctx = context;
        let ctx = if std::env::args().any(|v| v == "--gpu") {
            ctx.require_gpu()
        } else {
            ctx
        };
        let mut run = step.start(&ctx, inputs)?;
        run.execute()?;
        for (actual, expected) in run.observe(&z)?.iter().zip(initial) {
            assert!((*actual + expected).norm() < 100. * Real::EPSILON);
        }
        println!("{:?}", run.execution_report());
        Ok(())
    })
}
