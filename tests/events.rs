//! Exercise the vector transition as a standalone math consumer.
#![cfg(feature = "tensor")]

use staged_math::{
    Axis,
    compute::{Error, ExecutionContext, Gpu, Inputs, Required},
    random::{ExperimentRng, NormalTransform, Purpose, Stream},
};

type Test = Result<(), Box<dyn std::error::Error>>;

#[test]
fn one_plan_tracks_each_bound_stream_and_restores_the_next_draw() -> Test {
    let word = Purpose::named("sign").word(5);
    let e = ExperimentRng::splitmix64_v1(
        91,
        [
            Stream::paired("a", 0, "ab"),
            Stream::paired("b", 0, "ab"),
            Stream::independent("c", 1),
        ],
        [word.purpose()],
    )?;
    let mut events = word.events(support::manifest())?;
    let mut x = staged_math::integers(support::manifest(), staged_math::U64)
        .vector(&Axis::with_length(9)?)?;
    let transition = events.transition(&mut x, "xor", |old, draw| Ok(old ^ draw))?;
    let program = support::manifest().program().transition(transition);
    assert!(
        program
            .prepare(&ExecutionContext::declare().select_device(Required(Gpu)))
            .is_err()
    );
    let plan = program.prepare(&ExecutionContext::declare())?;
    let mut schema = plan.checkpoint_schema("xor", 1)?;
    schema.field("value", x.field())?;
    events.checkpoint(&mut schema, "seed", "counter")?;
    let mut results = Vec::new();
    for (case, replicate) in [("a", 0), ("b", 0), ("c", 1)] {
        let sample = e.bind(case, replicate, word)?.host()?;
        let first = (1_u64 << 54) + 9;
        let mut data = Inputs::new();
        x.bind(&mut data, [0; 9])?;
        events.bind(&mut data, &e, case, replicate, first)?;
        let mut run = plan.instantiate(data)?;
        run.execute_steps(3)?;
        let mut resumed = schema
            .import(&schema.export(&run.checkpoint()?)?)?
            .into_run()?;
        resumed.execute_steps(7)?;
        run.execute_steps(7)?;
        assert_eq!(resumed.observe(events.next_event())?, [first + 10]);
        let result = resumed.observe(x.field())?;
        assert_eq!(result, run.observe(x.field())?);
        for (i, value) in result.iter().enumerate() {
            let item = u64::try_from(i)?;
            let expected = (first..first + 10).fold(0, |a, t| a ^ sample.at(t).sample(item, 0));
            assert_eq!(*value, expected);
        }
        results.push(result);
    }
    assert_eq!(results[0], results[1]);
    assert_ne!(results[0], results[2]);
    Ok(())
}

#[test]
fn binding_checks_the_transform_before_publishing_inputs() -> Test {
    let gpu = Purpose::named("bath").standard_normal_f64(NormalTransform::Cuda);
    let host = Purpose::named("bath").standard_normal_f64(NormalTransform::Host);
    let e = ExperimentRng::splitmix64_v1(
        17,
        [
            Stream::paired("paired", 0, "group"),
            Stream::independent("free", 1),
        ],
        [gpu.purpose()],
    )?;
    let mut data = Inputs::new();
    let events = gpu.events(support::manifest())?;
    assert_eq!(events.normal_transform_f64(), Some(NormalTransform::Cuda));
    assert_eq!(
        Purpose::named("uniform")
            .unit_f64(0)
            .events(support::manifest())?
            .normal_transform_f64(),
        None
    );
    assert_eq!(
        events.bind(&mut data, &e, "paired", 0, 0),
        Err(Error::IncompatibleProvider)
    );
    assert!(
        host.events(support::manifest())?
            .bind(&mut data, &e, "free", 1, 0)
            .is_err()
    );
    assert!(events.bind(&mut data, &e, "missing", 0, 0).is_err());
    events.bind(&mut data, &e, "free", 1, 0)?;
    Ok(())
}

#[test]
fn late_failure_and_exhaustion_preserve_the_entire_vector_and_counter() -> Test {
    let uniform = Purpose::named("add").unit_f64(0);
    let e = ExperimentRng::splitmix64_v1(17, [Stream::independent("a", 0)], [uniform.purpose()])?;
    let mut events = uniform.events(support::manifest())?;
    let mut x = support::slots().vector(&Axis::with_length(3)?)?;
    let add = events.transition(&mut x, "add", |old, sample| {
        Ok(if old < 0.0 {
            f64::INFINITY
        } else {
            old + sample
        })
    })?;
    let plan = support::manifest()
        .program()
        .transition(add)
        .prepare(&ExecutionContext::declare())?;
    for (first, last, expected) in [
        (0, -1.0, Error::Kernel("invalid indexed result")),
        (u64::MAX, 1.0, Error::StepOverflow),
    ] {
        let mut data = Inputs::new();
        x.bind(&mut data, [1.0, 2.0, last])?;
        events.bind(&mut data, &e, "a", 0, first)?;
        let mut run = plan.instantiate(data)?;
        for _ in 0..2 {
            assert!(
                matches!(run.execute(), Err(Error::Execution {cause, ..}) if *cause == expected)
            );
            assert_eq!(run.completed_steps(), 0);
            assert_eq!(run.observe(x.field())?, [1.0, 2.0, last]);
            assert_eq!(run.observe(events.next_event())?, [first]);
        }
    }
    Ok(())
}

#[test]
fn resolve_transform_before_planning_and_recheck_each_binding() -> Test {
    use staged_math::compute::Cpu;
    for native in [NormalTransform::Host, NormalTransform::Cuda] {
        let normal = Purpose::named("heat").standard_normal_f64(native);
        let experiment = ExperimentRng::splitmix64_v1(
            12,
            [
                Stream::independent("free", 0),
                Stream::paired("a", 1, "common"),
                Stream::paired("b", 1, "common"),
            ],
            [normal.purpose()],
        )?;
        let free = normal.events_for(support::manifest(), &experiment, "free", 0)?;
        assert_eq!(
            free.bind(&mut Inputs::new(), &experiment, "a", 1, 0),
            Err(Error::IncompatibleProvider)
        );
        let paired = normal.events_for(support::manifest(), &experiment, "a", 1);
        if native == NormalTransform::Cuda && !cfg!(feature = "cuda") {
            assert!(matches!(paired, Err(Error::IncompatibleProvider)));
            continue;
        }
        let mut paired = paired?;
        paired.bind(&mut Inputs::new(), &experiment, "b", 1, 10)?;
        let mut x = support::slots().vector(&Axis::with_length(1)?)?;
        let op = paired.transition(&mut x, "draw", |_, draw| Ok(draw))?;
        let host = support::manifest()
            .program()
            .transition(op)
            .prepare(&ExecutionContext::declare().select_device(Required(Cpu)));
        assert_eq!(host.is_ok(), native == NormalTransform::Host);
        #[cfg(feature = "cuda")]
        {
            let generated = experiment.bind("free", 0, normal)?.cuda(7)?;
            assert_eq!(free.cuda(7).unwrap().source(), generated.source());
            assert!(normal.events(support::manifest())?.cuda(7).is_none());
            assert_eq!(paired.cuda(7).is_some(), native == NormalTransform::Cuda);
        }
    }
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn uneven_partitions_keep_both_event_streams_and_boundary_forces() -> Test {
    use staged_math::Baoab;
    let n = 2 * 8192 + 3;
    let normal = Purpose::named("bath").standard_normal_f64(NormalTransform::Host);
    let word = Purpose::named("jump").word(5);
    let e = ExperimentRng::splitmix64_v1(
        59,
        [Stream::independent("case", 0)],
        [normal.purpose(), word.purpose()],
    )?;
    let axis = Axis::with_length(n)?;
    let mut q = support::slots().vector(&axis)?;
    let mut v = support::slots().vector(&axis)?;
    let p = support::slots().scalar()?;
    let mut heat = normal.events(support::manifest())?;
    let mut jump = word.events(support::manifest())?;
    let step = Baoab.prepare(0.125)?.transition(
        (&mut q, &mut v),
        &p,
        &mut heat,
        |[l, x, r], k| k * (l - x) + k * (r - x) - x,
        |u, z| Some(u + z),
    )?;
    let post = jump.transition(&mut v, "jump", |x, w| {
        Ok(x + if w >> 63 == 0 { 1. } else { -1. })
    })?;
    let program = support::manifest()
        .program()
        .transition(step)
        .transition(post);
    let run = |ctx| -> staged_math::Result<_> {
        let plan = program.prepare(&ctx)?;
        let mut data = Inputs::new();
        p.bind(&mut data, 0.375)?;
        q.bind(&mut data, vec![0.; n])?;
        v.bind(&mut data, vec![0.; n])?;
        heat.bind(&mut data, &e, "case", 0, 57)?;
        jump.bind(&mut data, &e, "case", 0, u64::MAX - 3)?;
        let mut run = plan.instantiate(data)?;
        run.execute_steps(3)?;
        let before = (run.observe(q.field())?, run.observe(v.field())?);
        assert!(
            matches!(run.execute(),Err(Error::Execution{cause,..}) if *cause==Error::StepOverflow)
        );
        assert_eq!(run.observe(heat.next_event())?, [60]);
        assert_eq!(run.observe(jump.next_event())?, [u64::MAX]);
        assert_eq!(before, (run.observe(q.field())?, run.observe(v.field())?));
        Ok(before
            .0
            .into_iter()
            .chain(before.1)
            .map(f64::to_bits)
            .collect::<Vec<_>>())
    };
    assert_eq!(
        run(ExecutionContext::declare())?,
        run(ExecutionContext::declare().cpu_workers(3.try_into()?)?)?
    );
    Ok(())
}

#[test]
fn rejected_finite_map_publishes_neither_field_nor_clock() -> Test {
    let word = Purpose::named("word").word(0);
    let e = ExperimentRng::splitmix64_v1(12, [Stream::independent("x", 0)], [word.purpose()])?;
    for invalid in [None, Some(f64::INFINITY), Some(f64::NAN)] {
        let mut rng = word.events(support::manifest())?;
        let mut v = support::slots().vector(&Axis::with_length(3)?)?;
        let step = rng.finite_transition(&mut v, "test rejection", move |u, _| {
            if u == 2. { invalid } else { Some(0.) }
        })?;
        let plan = support::manifest()
            .program()
            .transition(step)
            .prepare(&ExecutionContext::declare())?;
        let mut data = Inputs::new();
        v.bind(&mut data, [1., 1., 2.])?;
        rng.bind(&mut data, &e, "x", 0, 9)?;
        let mut run = plan.instantiate(data)?;
        assert!(run.execute().is_err());
        assert_eq!(run.observe(v.field())?, [1., 1., 2.]);
        assert_eq!(run.observe(rng.next_event())?, [9]);
    }
    Ok(())
}

#[test]
fn cached_coordinates_match_scalar_draws_and_stop_before_failure() -> Test {
    let n = 8192 + 515;
    let word = Purpose::named("batch").word(7);
    let e = ExperimentRng::splitmix64_v1(432, [Stream::independent("x", 0)], [word.purpose()])?;
    let sample = e.bind("x", 0, word)?.host()?;
    let mut events = word.events(support::manifest())?;
    let mut v = support::slots().vector(&Axis::with_length(n)?)?;
    let stage = events.finite_transition(&mut v, "counter", |v, w| {
        if v >= 19. {
            return None;
        }
        Some(if v >= 0. {
            v + 1.
        } else if w >> 63 == 0 {
            v - 2.
        } else {
            v - 1.
        })
    })?;
    let program = support::manifest().program().transition(stage);
    let verify = |ctx| -> Test {
        let plan = program.prepare(&ctx)?;
        let mut data = Inputs::new();
        let mut values = vec![-1.; n];
        values[n - 1] = 0.;
        v.bind(&mut data, values)?;
        let first = (1_u64 << 55) + 17;
        events.bind(&mut data, &e, "x", 0, first)?;
        let mut run = plan.instantiate(data)?;
        assert!(matches!(
            run.execute_steps(40),
            Err(Error::Execution {
                completed_steps: 19,
                ..
            })
        ));
        assert_eq!(run.observe(events.next_event())?, [first + 19]);
        let actual = run.observe(v.field())?;
        assert_eq!(actual[n - 1], 19.);
        for (i, &value) in actual[..n - 1].iter().enumerate() {
            let item = u64::try_from(i)?;
            let expected = (first..first + 19).fold(-1., |v, t| {
                if sample.at(t).sample(item, 0) >> 63 == 0 {
                    v - 2.
                } else {
                    v - 1.
                }
            });
            assert_eq!(value, expected);
        }
        Ok(())
    };
    verify(ExecutionContext::declare())?;
    #[cfg(feature = "parallel")]
    verify(ExecutionContext::declare().cpu_workers(3.try_into()?)?)?;
    Ok(())
}

mod support;
