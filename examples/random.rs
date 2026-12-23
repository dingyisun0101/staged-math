//! Run with `start NEW_PATH` and then `replay PATH` in another process.
use staged_math::random::{ExperimentRng, NormalTransform, Purpose, Stream};
use std::{fs, io::Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let noise = Purpose::named("walk.noise.v1").standard_normal_f64(NormalTransform::Host);
    let experiment = match args.as_slice() {
        [mode, path] if mode == "start" => {
            let experiment = ExperimentRng::splitmix64_v1(
                17,
                [
                    Stream::paired("control", 0, "trial"),
                    Stream::paired("variant", 0, "trial"),
                    Stream::paired("control", 1, "trial"),
                    Stream::independent("reference", 0),
                ],
                [noise.purpose()],
            )?;
            let mut file = fs::File::create_new(path)?;
            file.write_all(experiment.record().as_bytes())?;
            file.sync_all()?;
            experiment
        }
        [mode, path] if mode == "replay" => ExperimentRng::restore(&fs::read_to_string(path)?)?,
        _ => return Err("usage: random (start NEW_PATH | replay PATH)".into()),
    };
    let mut control = None;
    for (case, replicate) in [
        ("control", 0),
        ("variant", 0),
        ("control", 1),
        ("reference", 0),
    ] {
        let seed = experiment.resolved_seed(case, replicate)?;
        let sampler = experiment.bind(case, replicate, noise)?.host()?;
        let bits = sampler.at(12).sample(42, 0).to_bits();
        match (case, replicate) {
            ("control", 0) => control = Some(bits),
            ("variant", 0) => assert_eq!(Some(bits), control),
            _ => {}
        }
        println!("{case} {replicate} seed {seed} normal {bits:016x}");
    }
    Ok(())
}
