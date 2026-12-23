//! Run with `start NEW_PATH` and then `replay PATH` in another process.
use staged_math::random::{ExperimentRng, Purpose, Stream};
use std::{fs, io::Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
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
                [Purpose::named("walk.noise.v1")],
            )?;
            let mut file = fs::File::create_new(path)?;
            file.write_all(experiment.record().as_bytes())?;
            file.sync_all()?;
            experiment
        }
        [mode, path] if mode == "replay" => ExperimentRng::restore(&fs::read_to_string(path)?)?,
        _ => return Err("usage: random (start NEW_PATH | replay PATH)".into()),
    };
    let purpose = experiment.purpose("walk.noise.v1")?;
    for (case, replicate) in [
        ("control", 0),
        ("variant", 0),
        ("control", 1),
        ("reference", 0),
    ] {
        let stream = experiment.stream(case, replicate)?;
        let noise = stream.at(12, purpose);
        let word = noise.event(42, 0).word(0);
        println!("{case} {replicate} seed {} word {word:016x}", stream.seed());
    }
    Ok(())
}
