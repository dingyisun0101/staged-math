//! Publish the simulation and its next stochastic coordinate as one group.
#![cfg(feature = "deferred")]

use staged_math::{
    compute::{Error, ExecutionContext, Inputs},
    random::{ExperimentRng, IndexedRng, Purpose, Stream},
};

#[test]
fn observations_retries_and_checkpoints_preserve_the_next_draw()
-> Result<(), Box<dyn std::error::Error>> {
    let noise = Purpose::named("walk.step.v1")
        .standard_normal_f64(staged_math::random::NormalTransform::Host);
    let experiment = ExperimentRng::splitmix64_v1(
        17,
        [
            Stream::independent("walk", 0),
            Stream::independent("walk", 1),
        ],
        [noise.purpose()],
    )?;
    let purpose = experiment.purpose("walk.step.v1")?;
    let stream = experiment.stream("walk", 0)?;
    let mut position = support::wide(support::manifest()).real([17])?;
    let mut tick = support::manifest().field(staged_math::compute::Counter, [])?;
    let seed = support::manifest().field(staged_math::compute::Counter, [])?;
    let step = support::manifest().simultaneous((&mut position, &mut tick), |(mut x, mut t)| {
        x.update_pair_with(
            &mut t,
            "walk",
            &seed,
            move |(old, clock), seed, (next, time)| {
                let prefix = IndexedRng::splitmix64_v1(seed[0]).at(clock[0], purpose);
                for (item, (value, target)) in old.iter().zip(next).enumerate() {
                    let item = u64::try_from(item).map_err(|_| Error::SizeOverflow)?;
                    *target = *value + prefix.event(item, 0).standard_normal_f64();
                }
                // Exercise a late failure, after every candidate value was written.
                time[0] = clock[0].checked_add(1).ok_or(Error::StepOverflow)?;
                Ok(())
            },
        )
    })?;
    let plan = support::manifest()
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    let inputs = |initial, rng: IndexedRng| -> staged_math::Result<_> {
        let mut values = Inputs::new();
        values.bind(&position, [0.0; 17])?;
        values.bind_shaped(&seed, [], [rng.seed()])?;
        values.bind_shaped(&tick, [], [initial])?;
        Ok(values)
    };
    let mut schema = plan.checkpoint_schema("walk", 1)?;
    schema.field("position", &position)?;
    schema.field("seed", &seed)?;
    schema.field("step", &tick)?;
    let portable =
        experiment.migration_schema(&schema, "host-normal-f64-v1", "walk", 0, [noise.purpose()])?;
    let mut uninterrupted = plan.instantiate(inputs(0, stream)?)?;
    uninterrupted.execute_steps(64)?;
    let mut observed = plan.instantiate(inputs(0, stream)?)?;
    let mut expected = [0.0_f64; 17];
    let bits = |x: Vec<f64>| x.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    for i in 0..64 {
        assert_eq!(observed.observe(&tick)?, [i]);
        observed.execute()?;
        for (item, x) in expected.iter_mut().enumerate() {
            *x += stream
                .at(i, purpose)
                .event(u64::try_from(item)?, 0)
                .standard_normal_f64();
        }
        assert_eq!(
            bits(observed.observe(&position)?),
            expected.map(f64::to_bits)
        );
        if i == 18 {
            let saved = observed.checkpoint()?;
            let archive = portable.export(&saved)?;
            let mut resumed = portable.import(&archive)?.into_run()?;
            resumed.execute_steps(45)?;
            assert_eq!(
                bits(resumed.observe(&position)?),
                bits(uninterrupted.observe(&position)?)
            );
            let other_case = experiment.migration_schema(
                &schema,
                "host-normal-f64-v1",
                "walk",
                1,
                [noise.purpose()],
            )?;
            assert!(matches!(
                other_case.import(&archive),
                Err(Error::IncompatibleCheckpoint)
            ));
            // Restoration must also recover the original replicate's seed.
            let mut other = plan.instantiate(inputs(0, experiment.stream("walk", 1)?)?)?;
            other.restore(&saved)?;
            other.execute_steps(45)?;
            assert_eq!(
                bits(other.observe(&position)?),
                bits(uninterrupted.observe(&position)?)
            );
            assert_eq!(other.observe(&tick)?, [64]);
        }
    }
    assert_eq!(
        bits(uninterrupted.observe(&position)?),
        expected.map(f64::to_bits)
    );
    let mut end = plan.instantiate(inputs(u64::MAX - 1, stream)?)?;
    end.execute()?;
    let last = bits(end.observe(&position)?);
    for _ in 0..2 {
        assert!(
            matches!(end.execute(), Err(Error::Execution { completed_steps:1, cause,.. }) if *cause==Error::StepOverflow)
        );
        assert_eq!(bits(end.observe(&position)?), last);
        assert_eq!(end.observe(&tick)?, [u64::MAX]);
        assert_eq!(end.completed_steps(), 1);
    }
    Ok(())
}

#[test]
fn paired_sampler_constrains_only_the_generating_operation()
-> Result<(), Box<dyn std::error::Error>> {
    use staged_math::{
        compute::{Automatic, Cpu, Gpu, Preferred, Reason, Required, Scope},
        random::NormalTransform,
    };
    let noise = Purpose::named("bath").standard_normal_f64(NormalTransform::Host);
    let coin = Purpose::named("coin").word(0);
    let experiment = ExperimentRng::splitmix64_v1(
        17,
        [
            Stream::paired("A", 1, "trial"),
            Stream::paired("B", 1, "trial"),
            Stream::independent("free", 1),
        ],
        [noise.purpose(), coin.purpose()],
    )?;
    assert_eq!(experiment.bind("free", 1, noise)?.placement()?, Automatic);
    assert_eq!(experiment.bind("B", 1, coin)?.placement()?, Automatic);
    let bound = experiment.bind("A", 1, noise)?;
    let rule = bound.placement()?;
    assert_eq!(rule, Required(Cpu));
    let sampler = bound.host()?;
    let mut value = support::wide(support::manifest()).real([])?;
    let operation = support::manifest().ordered(&mut value, |mut state| {
        state
            .select_device(rule)
            .update("paired noise", move |_, out| {
                out[0] = sampler.at(12).sample(42, 0);
                Ok(())
            })
    })?;
    let program = support::manifest().program().transition(operation);
    let context = ExecutionContext::declare();
    assert!(matches!(
        program.prepare(&context.clone().select_device(Required(Gpu))),
        Err(Error::ConflictingRequirements {
            first: Scope::Context,
            second: Scope::Operation("paired noise")
        })
    ));
    let plan = program.prepare(&context.select_device(Preferred(Gpu)))?;
    assert_eq!(
        plan.fallbacks()[0].reason,
        Reason::RequiredBy(Scope::Operation("paired noise"))
    );
    let mut inputs = Inputs::new();
    inputs.bind_shaped(&value, [], [0.0])?;
    let mut run = plan.instantiate(inputs)?;
    run.execute()?;
    assert_eq!(
        run.observe(&value)?[0].to_bits(),
        experiment
            .bind("B", 1, noise)?
            .host()?
            .at(12)
            .sample(42, 0)
            .to_bits()
    );
    Ok(())
}

#[test]
fn migration_fixes_the_active_samplers_and_preserves_independent_placement()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use staged_math::{compute::Automatic, random::NormalTransform};
    let noise = Purpose::named("noise").standard_normal_f64(NormalTransform::Cuda);
    let coin = Purpose::named("coin").word(0);
    let pick = Purpose::named("choice").uniform_index(9);
    let e = ExperimentRng::splitmix64_v1(
        17,
        [Stream::independent("a", 1)],
        [coin.purpose(), pick.purpose(), noise.purpose()],
    )?;
    let mut value = support::manifest().field(staged_math::compute::Counter, [])?;
    let step = support::manifest().ordered(&mut value, |mut x| {
        x.update("copy", |old, out| {
            out.copy_from_slice(old);
            Ok(())
        })
    })?;
    let plan = support::manifest()
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    let mut schema = plan.checkpoint_schema("admission", 1)?;
    schema.field("value", &value)?;
    let make = |purposes: Vec<Purpose<'_>>| e.migration_schema(&schema, "u64-v1", "a", 1, purposes);
    assert!(make(vec![]).is_err());
    assert!(make(vec![Purpose::named("coin")]).is_err());
    assert!(make(vec![coin.purpose(), coin.purpose()]).is_err());
    assert!(make(vec![Purpose::named("coin").word(1).purpose()]).is_err());
    assert!(make(vec![Purpose::named("choice").uniform_index(8).purpose()]).is_err());
    assert!(
        e.migration_schema(&schema, "u64-v1", "a", 2, [coin.purpose()])
            .is_err()
    );
    assert_eq!(e.bind("a", 1, noise)?.placement()?, Automatic);
    assert!(matches!(
        make(vec![noise.purpose()]),
        Err(Error::IncompatibleCheckpoint)
    ));
    let mut data = Inputs::new();
    data.bind_shaped(&value, [], [7])?;
    let local = plan.instantiate(data)?.checkpoint()?;
    let bytes = make(vec![coin.purpose(), pick.purpose()])?.export(&local)?;
    make(vec![pick.purpose(), coin.purpose()])?.import(&bytes)?;
    assert!(make(vec![coin.purpose()])?.import(&bytes).is_err());
    Ok(())
}

mod support;
