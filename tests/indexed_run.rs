//! Publish the simulation and its next stochastic coordinate as one group.
#![cfg(feature = "deferred")]

use staged_math::{
    compute::{Error, ExecutionContext, Field, Inputs, Program, Transition},
    random::{ExperimentRng, IndexedRng, Purpose, Stream},
};

#[test]
fn observations_retries_and_checkpoints_preserve_the_next_draw()
-> Result<(), Box<dyn std::error::Error>> {
    let experiment = ExperimentRng::splitmix64_v1(
        17,
        [
            Stream::independent("walk", 0),
            Stream::independent("walk", 1),
        ],
        [Purpose::named("walk.step.v1")],
    )?;
    let purpose = experiment.purpose("walk.step.v1")?;
    let stream = experiment.stream("walk", 0)?;
    let mut position = Field::<f64>::new([17])?;
    let mut tick = Field::<u64>::new([])?;
    let seed = Field::<u64>::new([])?;
    let step = Transition::simultaneous((&mut position, &mut tick), |(mut x, mut t)| {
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
    let plan = Program::declare()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    let inputs = |initial, rng: IndexedRng| -> staged_math::Result<_> {
        let mut values = Inputs::new();
        values.bind(&position, [0.0; 17])?;
        values.bind_shaped(&seed, [], [rng.seed()])?;
        values.bind_shaped(&tick, [], [initial])?;
        Ok(values)
    };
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
    let mut value = Field::<f64>::new([])?;
    let operation = Transition::ordered(&mut value, |mut state| {
        state
            .select_device(rule)
            .update("paired noise", move |_, out| {
                out[0] = sampler.at(12).sample(42, 0);
                Ok(())
            })
    })?;
    let program = Program::declare().transition(operation);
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
