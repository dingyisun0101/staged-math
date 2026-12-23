//! Optional direct comparison to the pinned PiP library. The straight-line
//! scalar word oracle follows PiP fae0eb8 tests/correctness/random.rs,
//! copyright (c) 2026 dingyisun0101, MIT. Build as described in docs/RANDOM.md.
use physics_in_parallel::rng as pip;
use staged_math::random::{ExperimentRng, IndexedRng, Purpose, Stream, domain};

// Evaluate the complete coordinate tuple without a prepared prefix.
fn reference(seed: u64, coordinates: [u64; 5]) -> u64 {
    fn mix(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e3779b97f4a7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    let mut state = mix(seed ^ 0x6a09e667f3bcc909);
    for value in coordinates {
        state = mix(state ^ mix(value.wrapping_add(0x9e3779b97f4a7c15)));
    }
    state
}

fn main() {
    let reserved = pip::domains::RESERVED
        .iter()
        .map(|&(name, id)| Purpose::fixed(name, id));
    let experiment = ExperimentRng::splitmix64_v1(
        17,
        [
            Stream::paired("control", 7, "comparison"),
            Stream::paired("variant", 7, "comparison"),
            Stream::independent("independent", 7),
        ],
        reserved,
    )
    .unwrap();
    for &(name, number) in pip::domains::RESERVED {
        assert_eq!(experiment.purpose(name).unwrap(), number);
    }
    for name in [
        "model::bath",
        "my_crate.module.purpose.v1",
        "physics_in_parallel.pairing.mixture.v1",
    ] {
        assert_eq!(domain(name), pip::domain(name));
    }
    let method = pip::RngMethod::IndexedSplitMix64;
    assert_eq!(
        (method.name(), method.version(), method.seed_encoding()),
        ("splitmix64_indexed", "1", "u64_decimal")
    );
    let mut trace = Vec::new();
    let (mut words, mut floats, mut indices) = (0, 0, 0);
    for seed in [
        0,
        17,
        u64::MAX,
        experiment.stream("control", 7).unwrap().seed(),
        experiment.stream("independent", 7).unwrap().seed(),
    ] {
        let old = pip::IndexedRng::new(pip::ResolvedRng::new(seed, method)).unwrap();
        let new = IndexedRng::splitmix64_v1(seed);
        for step in [0, 1, u64::MAX] {
            for purpose in [71, pip::domains::LANGEVIN_NORMAL] {
                let prefix = new.at(step, purpose);
                for item in 0..257 {
                    let c = item % 7;
                    let event = prefix.event(item, c);
                    for draw in [0, 1, 3, u64::MAX] {
                        let word = event.word(draw);
                        assert_eq!(word, reference(seed, [step, purpose, item, c, draw]));
                        let single = event.unit_f32(draw).to_bits();
                        let double = event.unit_f64(draw).to_bits();
                        assert_eq!(single, old.unit_f32(step, purpose, item, c, draw).to_bits());
                        assert_eq!(double, old.unit_f64(step, purpose, item, c, draw).to_bits());
                        trace.extend(word.to_le_bytes());
                        trace.extend(single.to_le_bytes());
                        trace.extend(double.to_le_bytes());
                        words += 1;
                        floats += 2;
                    }
                    let single = event.standard_normal_f32().to_bits();
                    let double = event.standard_normal_f64().to_bits();
                    assert_eq!(
                        single,
                        old.standard_normal_f32(step, purpose, item, c).to_bits()
                    );
                    assert_eq!(
                        double,
                        old.standard_normal(step, purpose, item, c).to_bits()
                    );
                    trace.extend(single.to_le_bytes());
                    trace.extend(double.to_le_bytes());
                    floats += 2;
                    for limit in [0, 1, 3, 127, usize::MAX / 2 + 2, usize::MAX] {
                        let expected = old
                            .uniform_index(step, purpose, item, c, limit)
                            .map(|v| u64::try_from(v).unwrap());
                        let actual = event.uniform_index(u64::try_from(limit).unwrap()).unwrap();
                        assert_eq!(actual, expected);
                        trace.extend(actual.unwrap_or(u64::MAX).to_le_bytes());
                        indices += 1;
                    }
                }
            }
        }
    }
    println!(
        "Matched {words} words, {floats} floating-point results and {indices} bounded selections"
    );
    std::fs::write(std::env::args_os().nth(1).unwrap(), trace).unwrap();
}
