//! Upwind transport of two independent tracers with a common Courant number.
use staged_math::{compute::*, stencil::Boundary};

real_module! { mod transport {
    use super::super::*;

    staged_math::site_model! {
        parameters Flow { courant: Real }
        state Cell { density: Real }

        fn advect(site: Site, p: &Flow) -> Cell {
            let inflow = site.left.density - site.center.density;
            let density = site.center.density + p.courant * inflow;
            Cell { density }
        }
    }

    pub(crate) fn simulate(ctx: &ExecutionContext, fields: Fields) -> ExecutionResult<()> {
        for boundary in [Boundary::Periodic, Boundary::Clamp] {
            let flow = Flow { courant: 0.5 };
            let start = Cell { density: vec![1., 2., 0., 2., 0., 2.] };
            let batch = flow.initialize(start).manifest(fields, [3, 2], boundary)?;
            let mut run = batch.start(ctx)?;
            run.advance(1)?;
            let sample = run.sample()?;
            let density = Cell::view(&sample).density;
            let edge = if boundary == Boundary::Periodic { 0.5 } else { 1. };
            assert_eq!(density, &[edge, 2., 0.5, 2., 0., 2.]);
            println!("{boundary:?} {density:?} {:?}", run.state().execution_report());
        }
        Ok(())
    }
}}

fn main() -> ExecutionResult<()> {
    let ctx = ExecutionContext::declare();
    let ctx = if std::env::args().any(|v| v == "--single") {
        ctx.with_precision(Precision::Single)
    } else {
        ctx.with_precision(Precision::Double)
    };
    let ctx = if std::env::args().any(|v| v == "--gpu") {
        ctx.require_gpu()
    } else {
        ctx
    };
    specialize!(ctx.manifest(), transport, |fields, model| {
        model::simulate(&ctx, fields)
    })
}
