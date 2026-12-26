//! Save a running indexed walk and resume it from a fresh process.
//! The caller owns the file. Compute handles only the checked bytes.
use staged_math::{
    compute::{Error, ExecutionContext, Inputs},
    random::{IndexedRng, domain},
};
use std::{fs, io::Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    use staged_math::compute::{Executor, Precision, specialize};
    let precision = if std::env::var("PRECISION").as_deref() == Ok("f32") {
        Precision::Single
    } else {
        Precision::Double
    };
    let context = ExecutionContext::declare().with_precision(precision);
    specialize!(context.manifest(), |fields, Real| {
        let draw = <Real as staged_math::random::RandomReal>::normal;
        let args: Vec<_> = std::env::args_os().skip(1).collect();
        let mut position = fields.real([17])?;
        let mut tick = fields.manifest().field(staged_math::compute::Counter, [])?;
        let seed = fields.manifest().field(staged_math::compute::Counter, [])?;
        let baseline = fields
            .manifest()
            .measure("origin", &position, |x| Ok(x[0]))
            .at_initialization();
        let step =
            fields
                .manifest()
                .simultaneous((&mut position, &mut tick), |(mut x, mut t)| {
                    x.update_pair_with(
                        &mut t,
                        "indexed walk",
                        &seed,
                        move |(old, clock), seed, (next, time)| {
                            let prefix = IndexedRng::splitmix64_v1(seed[0])
                                .at(clock[0], domain("walk.step.v1"));
                            for (i, (a, b)) in old.iter().zip(next).enumerate() {
                                let item = u64::try_from(i).map_err(|_| Error::SizeOverflow)?;
                                *b = *a + draw(prefix.event(item, 0));
                            }
                            time[0] = clock[0].checked_add(1).ok_or(Error::StepOverflow)?;
                            Ok(())
                        },
                    )
                })?;
        let plan = fields
            .manifest()
            .program()
            .transition(step)
            .retain(&baseline)
            .prepare(&context)?;
        // The model revision covers the sampler, host transform and event mapping.
        let mut schema = plan.checkpoint_schema("indexed-walk", 1)?;
        schema.field("position", &position)?;
        schema.field("next-step", &tick)?;
        schema.field("resolved-seed", &seed)?;
        schema.initial("origin", &baseline)?;
        let start = || -> staged_math::Result<_> {
            let mut inputs = Inputs::new();
            inputs.bind(&position, [-0.0; 17])?;
            inputs.bind_shaped(&tick, [], [0])?;
            inputs.bind_shaped(&seed, [], [17])?;
            plan.instantiate(inputs)
        };
        let mut run = match args.as_slice() {
            [mode] if mode == "reference" => start()?,
            [mode, path] if mode == "save" => {
                let mut run = start()?;
                run.execute_steps(19)?;
                let bytes = schema.export(&run.checkpoint()?)?;
                let mut file = fs::File::create_new(path)?;
                file.write_all(&bytes)?;
                file.sync_all()?;
                return Ok(());
            }
            [mode, path] if mode == "resume" => schema.import(&fs::read(path)?)?.into_run()?,
            _ => return Err("usage: checkpoint (reference | save NEW_PATH | resume PATH)".into()),
        };
        let remaining = 64_u64
            .checked_sub(run.completed_steps())
            .ok_or(Error::StepOverflow)?;
        run.execute_steps(remaining)?;
        assert_eq!(run.observe(&tick)?, [64]);
        assert_eq!(run.observe(&baseline)?.to_bits(), (-0.0 as Real).to_bits());
        // Compare all final field bits, the retained origin and the completed count.
        std::io::stdout()
            .lock()
            .write_all(&schema.export(&run.checkpoint()?)?)?;
        Ok(())
    })
}
