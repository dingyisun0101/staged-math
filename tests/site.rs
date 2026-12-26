//! Numeric fixtures independent of the packing and expression lowering.
#![cfg(feature = "deferred")]
use staged_math::{compute::*, stencil::Boundary};

real_module! { mod wave {
    use super::super::*;
    staged_math::site_model! {
        parameters Dynamics { stiffness: Real, mass: Real, dt: Real }
        state Phase { position: Real, velocity: Real }
        fn advance(site: Site, p: &Dynamics) -> Phase {
            let laplacian = site.left.position + site.right.position - 2. * site.center.position;
            let acceleration = p.stiffness / p.mass * laplacian;
            let velocity = site.center.velocity + p.dt * acceleration;
            let position = site.center.position + p.dt * velocity;
            Phase { position, velocity }
        }
    }

    pub(crate) fn check(ctx: &ExecutionContext, fields: Fields, gpu: bool) -> ExecutionResult<()> {
        let p = Dynamics { stiffness: 4., mass: 2., dt: 0.25 };
        let initial = Phase { position: vec![1.,2.,0.,2.,0.,2.], velocity: vec![0.;6] };
        let batch = p.initialize(initial).manifest(fields, [3,2], Boundary::Periodic)?;
        let replica = batch.launch(ctx)?;
        let untouched = batch.sample(replica.state())?;
        let mut run = batch.start(ctx)?;
        run.advance(1)?;
        assert_eq!(Phase::view(&untouched).position, &[1.,2.,0.,2.,0.,2.]);
        let snapshot = run.sample()?;
        let next = Phase::view(&snapshot);
        assert_eq!(next.position,&[0.75,2.,0.125,2.,0.125,2.]);
        assert_eq!(next.velocity,&[-1.,0.,0.5,0.,0.5,0.]);
        if gpu {assert_eq!(run.state().execution_report().provider, "cuda-site-stencil");}
        Ok(())
    }
}}

real_module! { mod transport {
    use super::super::*;
    staged_math::site_model! {
        parameters Drift { weight: Real }
        state Cell { density: Real }
        fn move_right(s: Site, p: &Drift) -> Cell {
            let change = p.weight * (s.left.density - s.center.density);
            Cell { density: s.center.density + change }
        }
    }
    pub(crate) fn check(ctx: &ExecutionContext, fields: Fields, gpu: bool) -> ExecutionResult<()> {
        for (boundary, shape, initial, expected) in [
            (Boundary::Periodic, [3,2], vec![1.,4.,2.,5.,3.,6.], vec![2.,5.,3.,6.,1.,4.]),
            (Boundary::Clamp, [3,2], vec![1.,4.,2.,5.,3.,6.], vec![1.,4.,1.,4.,1.,4.]),
            (Boundary::Periodic, [1,2], vec![7.,9.], vec![7.,9.]),
            (Boundary::Clamp, [1,1], vec![7.], vec![7.]),
        ] {
            let drift = Drift { weight: 1. };
            let batch = drift.initialize(Cell {density:initial}).manifest(fields,shape,boundary)?;
            let mut run = batch.start(ctx)?;
            run.advance(2)?;
            let report = run.state().execution_report();
            assert_eq!(report.completed_steps,2);
            assert_eq!(report.provider == "cuda-site-stencil", gpu);
            let sample = run.sample()?;
            assert_eq!(Cell::view(&sample).density, expected);
        }
        let pair = |weight,density| Drift {weight}.initialize(Cell {density});
        let invalid = |shape| pair(1., vec![1.]).manifest(fields,shape,Boundary::Periodic);
        assert!(matches!(invalid([1,0]),Err(Error::ShapeMismatch)));
        assert!(matches!(invalid([0,1]),Err(Error::ShapeMismatch)));
        assert!(matches!(invalid([usize::MAX,2]),Err(Error::SizeOverflow)));
        assert!(matches!(invalid([2,1]),Err(Error::LengthMismatch)));
        assert!(pair(Real::NAN,vec![1.]).manifest(fields,[1,1],Boundary::Clamp).is_err());
        assert!(pair(1.,vec![Real::INFINITY]).manifest(fields,[1,1],Boundary::Clamp).is_err());
        let batch=pair(Real::MAX, vec![1.,4.]).manifest(fields,[2,1],Boundary::Periodic)?;
        let mut run = batch.start(ctx)?;
        assert!(run.advance(1).is_err());
        let report = run.state().execution_report();
        assert_eq!(report.completed_steps,0);
        if gpu {
            assert!(!report.valid);
            assert!(run.sample().is_err());
        } else {
            assert_eq!(Cell::view(&run.sample()?).density, &[1.,4.]);
        }
        Ok(())
    }
}}

real_module! { mod mixed {
    use super::super::*;
    staged_math::site_model! {
        parameters Factors { scale: Real }
        state Triple { a: Real, b: Real, c: Real }
        fn step(s: Site,p: &Factors) -> Triple {
            let a = (1. + s.right.b * 2.) / (s.left.a + 0.5);
            let b = -(2. - s.center.c) / 2. + p.scale;
            let c = 1. / (s.center.a * s.right.c - 0.25);
            Triple {a,b,c}
        }
    }
    pub(crate) fn check(ctx: &ExecutionContext,fields:Fields,gpu:bool)->ExecutionResult<()> {
        let factors = Factors {scale: -0.137};
        let initial = Triple {a: vec![0.8,1.2,2.5], b:vec![0.2,3.4,0.75], c:vec![1.1,1.3,1.7]};
        let at = |i:usize| Triple {a: initial.a[i], b: initial.b[i], c: initial.c[i]};
        let mut expected = [at(0),at(1),at(2)];
        let mut run = factors.initialize(initial).manifest(fields,[3,1],Boundary::Periodic)?.start(ctx)?;
        for steps in [1,2] {
            for _ in 0..steps {
                expected = std::array::from_fn(|j|step(Site {
                    left:expected[(j+2)%3],center:expected[j],right:expected[(j+1)%3],
                },&Factors { scale:-0.137 }));
            }
            run.advance(steps)?;
            assert_eq!(run.state().execution_report().provider == "cuda-site-stencil",gpu);
            let snapshot=run.sample()?;
            let actual=Triple::view(&snapshot);
            for (j,&state) in expected.iter().enumerate() {
                assert_eq!(Triple {a:actual.a[j],b:actual.b[j],c:actual.c[j]}, state);
            }
        }
        Ok(())
    }
}}

fn exercise(gpu: bool) -> ExecutionResult<()> {
    for width in [Precision::Single, Precision::Double] {
        let ctx = ExecutionContext::declare().with_precision(width);
        let ctx = if gpu { ctx.require_gpu() } else { ctx };
        specialize!(ctx.manifest(), wave, |fields, model| {
            model::check(&ctx, fields, gpu)?
        });
        specialize!(ctx.manifest(), transport, |fields, model| {
            model::check(&ctx, fields, gpu)?
        });
        specialize!(ctx.manifest(), mixed, |fields, model| {
            model::check(&ctx, fields, gpu)?
        });
    }
    Ok(())
}

#[test]
fn boundaries_coefficients_and_simultaneous_updates() -> ExecutionResult<()> {
    exercise(false)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an admitted CUDA device and NVRTC"]
fn resident_matches_native_rules_at_both_widths() -> ExecutionResult<()> {
    println!("{}", staged_math::cuda::device()?);
    exercise(true)
}
