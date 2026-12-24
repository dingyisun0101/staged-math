//! Public indexed randomness checks. No dependency on execution or a global pool.
use staged_math::random::{
    ExperimentRng, IndexedRng, NormalTransform, Purpose, RandomError, Stream, domain,
};

type Result<T> = std::result::Result<T, RandomError>;

#[test]
fn historical_seed_has_no_experiment_prefix() -> Result<()> {
    assert_eq!(domain("hello"), 0xa430_d846_80aa_bd0b);
    let event = IndexedRng::splitmix64_v1(17).at(2, 3).event(4, 5);
    assert_eq!(event.word(6), 0x995b_eef1_54ed_1885);
    assert_eq!(event.unit_f32(6).to_bits(), 0x3f19_5bee);
    assert_eq!(event.unit_f64(6).to_bits(), 0x3fe3_2b7d_de2a_9da3);
    assert_eq!(event.uniform_index(0)?, None);
    assert_eq!(event.uniform_index(1)?, Some(0));
    Ok(())
}

#[test]
fn stable_streams_ignore_dispatch_order_and_unrelated_cases() -> Result<()> {
    let declarations = [
        Stream::independent("control", 0),
        Stream::paired("A", 0, "comparison"),
        Stream::paired("B", 0, "comparison"),
        Stream::paired("A", 1, "comparison"),
        Stream::independent("comparison", 0),
        Stream::independent("μ-force", u64::MAX),
    ];
    let purposes = [
        Purpose::named("chain.force.v1"),
        Purpose::fixed("initial", 71),
    ];
    let experiment = ExperimentRng::splitmix64_v1(17, declarations, purposes)?;
    let reverse = ExperimentRng::splitmix64_v1(
        17,
        declarations.into_iter().rev(),
        purposes.into_iter().rev(),
    )?;
    assert_eq!(reverse.record(), experiment.record());
    let record = experiment.record();
    assert_eq!(ExperimentRng::restore(&record)?.record(), record);
    assert!(ExperimentRng::restore(&record.replace("7274799391051360190", "71")).is_err());
    assert!(ExperimentRng::restore(&record.replace("7274799391051360190", "72")).is_err());
    assert_eq!(
        experiment.purpose("chain.force.v1")?,
        7_274_799_391_051_360_190
    );
    assert_eq!(
        experiment.stream("control", 0)?.seed(),
        9_064_354_283_109_703_212
    );
    assert_eq!(experiment.resolved_seed("A", 0)?, 1_776_878_045_060_680_397);
    assert_eq!(
        experiment.resolved_seed("A", 1)?,
        14_976_176_820_661_570_191
    );
    assert_eq!(
        experiment.stream("μ-force", u64::MAX)?.seed(),
        16_158_056_340_349_696_019
    );
    assert_eq!(
        experiment.resolved_seed("A", 0)?,
        experiment.resolved_seed("B", 0)?
    );
    assert_ne!(
        experiment.resolved_seed("A", 0)?,
        experiment.resolved_seed("comparison", 0)?
    );
    assert_eq!(experiment.stream("B", 1), Err(RandomError::UnknownStream));
    assert_eq!(
        experiment.purpose("future"),
        Err(RandomError::UnknownPurpose)
    );
    let subset = ExperimentRng::splitmix64_v1(17, [declarations[2]], [])?;
    assert_eq!(
        subset.resolved_seed("B", 0)?,
        experiment.resolved_seed("A", 0)?
    );
    let changed = ExperimentRng::splitmix64_v1(18, declarations, purposes)?;
    assert_ne!(
        experiment.resolved_seed("A", 0)?,
        changed.resolved_seed("A", 0)?
    );
    assert_eq!(
        experiment.stream("A", 0),
        Err(RandomError::PairedSamplerRequired)
    );
    assert!(matches!(
        experiment.bind("B", 0, Purpose::fixed("initial", 71).word(0)),
        Err(RandomError::IncompatibleSampler)
    ));
    Ok(())
}

#[test]
fn record_round_trip_checks_identity_and_mapping() -> Result<()> {
    let experiment = ExperimentRng::splitmix64_v1(
        17,
        [
            Stream::paired("B", 0, "comparison"),
            Stream::independent("control", 0),
        ],
        [Purpose::fixed("bath", 71)],
    )?;
    let text = experiment.record();
    assert_eq!(
        text,
        concat!(
            "staged-math/experiment-rng/v1\nsplitmix64_indexed\t1\tu64_decimal\n17\n1\t2\n",
            "purpose\tbath\t71\n",
            "stream\tB\t0\tcomparison\t1776878045060680397\n",
            "stream\tcontrol\t0\t\t9064354283109703212\nend\n",
        )
    );
    let replay = ExperimentRng::restore(&text)?;
    assert_eq!(replay.record(), text);
    assert_eq!(replay.root_seed(), 17);
    assert_eq!(
        replay.stream("control", 0)?,
        experiment.stream("control", 0)?
    );
    for invalid in [
        text.replace("/v1", "/v2"),
        text.replace("splitmix64_indexed", "unknown"),
        text.replace("u64_decimal", "other"),
        text.replace("17\n", "18\n"),
        text.replace("comparison", "other"),
        text.replace("control", "Control"),
        text.replace("9064354283109703212", "0"),
        text.replace("control\t0", "control\t00"),
        text.replace("purpose\tbath\t71\n", ""),
        text.replace("stream\tB\t0\tcomparison\t1776878045060680397\n", ""),
        text.trim_end().to_owned(),
        format!("{text}end\n"),
    ] {
        assert!(ExperimentRng::restore(&invalid).is_err());
    }
    Ok(())
}

#[test]
fn replay_rejects_stateful_methods_without_reinterpreting_the_seed() -> Result<()> {
    let purpose = Purpose::named("walk");
    let stream = Stream::independent("case", 0);
    // Cover both the seed-only v1 format and the typed sampler v2 format.
    for declaration in [purpose, purpose.word(0).purpose()] {
        let original = ExperimentRng::splitmix64_v1(17, [stream], [declaration])?;
        let text = original.record();
        let indexed = "splitmix64_indexed\t1\tu64_decimal\n";
        assert!(text.contains(indexed));
        for (name, version) in [
            ("pcg64", "rand_pcg-0.10.3"),
            ("pcg64_mcg", "rand_pcg-0.10.3"),
            ("small_rng", "rand-0.10.4"),
            ("chacha8", "rand_chacha-0.10"),
            ("chacha12", "rand_chacha-0.10"),
            ("chacha20", "rand_chacha-0.10"),
        ] {
            // Reject the method even when someone leaves the indexed version in place.
            for method_version in [version, "1"] {
                let header = format!("{name}\t{method_version}\tu64_decimal\n");
                let incompatible = text.replacen(indexed, &header, 1);
                assert!(
                    matches!(
                        ExperimentRng::restore(&incompatible),
                        Err(RandomError::UnsupportedVersion)
                    ),
                    "{name} {method_version}"
                );
            }
        }
        // Extra continuation data must never be silently skipped.
        let cursor = text.replace("end\n", "cursor\t0\t91\nend\n");
        assert!(matches!(
            ExperimentRng::restore(&cursor),
            Err(RandomError::InvalidRecord)
        ));
        assert_eq!(ExperimentRng::restore(&text)?.record(), text);
    }
    Ok(())
}

#[test]
fn replay_can_seek_directly_to_any_event_without_a_draw_history() -> Result<()> {
    let noise = Purpose::named("noise").standard_normal_f64(NormalTransform::Host);
    let choice = Purpose::named("choice").uniform_index((1_u64 << 63) + 1);
    let experiment = ExperimentRng::splitmix64_v1(
        17,
        [
            Stream::paired("a", 7, "trial"),
            Stream::paired("b", 7, "trial"),
        ],
        [noise.purpose(), choice.purpose()],
    )?;
    let saved = experiment.record();
    let a = experiment.bind("a", 7, noise)?.host()?;
    let pick = experiment.bind("a", 7, choice)?.host()?;
    let mut expected = Vec::new();
    for step in [0, 1, 17, u64::MAX] {
        for (item, component) in [(0, 1), (42, 3), (u64::MAX, u64::MAX)] {
            let sample = a.at(step).sample(item, component).to_bits();
            let index = pick.at(step).sample(item, component)?;
            expected.push((step, item, component, sample, index));
        }
    }
    assert_eq!(saved, experiment.record());

    // Start at the last event, skip events and revisit others. Change both
    // purpose order and call counts, including draws that may reject words.
    let replay = ExperimentRng::restore(&saved)?;
    let b = replay.bind("b", 7, noise)?.host()?;
    let other = replay.bind("b", 7, choice)?.host()?;
    for &(step, item, component, sample, index) in expected.iter().rev().step_by(2).chain(&expected)
    {
        assert_eq!(other.at(step).sample(item, component)?, index);
        assert_eq!(b.at(step).sample(item, component).to_bits(), sample);
        assert_eq!(b.at(step).sample(item, component).to_bits(), sample);
    }
    assert_eq!(saved, replay.record());
    Ok(())
}

#[test]
fn invalid_assignments_and_purpose_aliases_never_start() {
    let one = Stream::independent("case", 0);
    assert!(matches!(
        ExperimentRng::splitmix64_v1(17, [], []),
        Err(RandomError::EmptyExperiment)
    ));
    assert!(matches!(
        ExperimentRng::splitmix64_v1(17, [one, one], []),
        Err(RandomError::DuplicateStream)
    ));
    assert!(matches!(
        ExperimentRng::splitmix64_v1(17, [one, Stream::paired("case", 1, "group")], []),
        Err(RandomError::InconsistentPairing)
    ));
    for name in ["", " case", "case ", "a\nb", "a\tb"] {
        assert!(ExperimentRng::splitmix64_v1(17, [Stream::independent(name, 0)], []).is_err());
        assert!(ExperimentRng::splitmix64_v1(17, [Stream::paired("x", 0, name)], []).is_err());
        assert!(ExperimentRng::splitmix64_v1(17, [one], [Purpose::named(name)]).is_err());
    }
    for reserved in [
        Purpose::fixed("force", 0),
        Purpose::fixed("alias", domain("force")),
        Purpose::fixed("other", domain("staged_math.experiment.stream.v1")),
        Purpose::fixed("staged_math.experiment.stream.v1", 1),
    ] {
        assert!(matches!(
            ExperimentRng::splitmix64_v1(17, [one], [Purpose::named("force"), reserved]),
            Err(RandomError::PurposeCollision)
        ));
    }
}

#[test]
fn partitions_workers_and_item_order_preserve_each_draw() -> Result<()> {
    let experiment = ExperimentRng::splitmix64_v1(
        u64::MAX,
        [Stream::independent("case", 95)],
        [Purpose::named("bath")],
    )?;
    let step = experiment
        .stream("case", 95)?
        .at(u64::MAX, experiment.purpose("bath")?);
    let sample = |item: u64| {
        let e = step.event(item, item % 7);
        (
            e.word(u64::MAX),
            e.unit_f32(0).to_bits(),
            e.unit_f64(3).to_bits(),
            e.standard_normal_f32().to_bits(),
            e.standard_normal_f64().to_bits(),
            e.uniform_index(u64::MAX / 2 + 2).unwrap(),
        )
    };
    let expected: Vec<_> = (0..1027).map(sample).collect();
    for count in [1, 2, 4] {
        let mut actual = vec![Default::default(); expected.len()];
        std::thread::scope(|scope| {
            let len = actual.len().div_ceil(count);
            for (part, chunk) in actual.chunks_mut(len).enumerate().rev() {
                scope.spawn(move || {
                    for (offset, value) in chunk.iter_mut().enumerate().rev() {
                        *value = sample(u64::try_from(part * len + offset).unwrap());
                    }
                });
            }
        });
        assert_eq!(actual, expected);
    }
    Ok(())
}

#[test]
fn replay_binds_the_final_sample_before_execution() -> Result<()> {
    use NormalTransform::{Cuda, Host};
    let noise = Purpose::fixed("bath", 71).standard_normal_f64(Host);
    let device = Purpose::named("native").standard_normal_f32(Cuda);
    let word = Purpose::named("word").word(u64::MAX);
    let first = Purpose::named("first").unit_f32(0);
    let second = Purpose::named("second").unit_f64(1);
    let choice = Purpose::named("choice").uniform_index((1_u64 << 63) + 1);
    let experiment = ExperimentRng::splitmix64_v1(
        17,
        [
            Stream::paired("A", 0, "trial"),
            Stream::paired("B", 0, "trial"),
            Stream::independent("free", 0),
        ],
        [
            noise.purpose(),
            device.purpose(),
            word.purpose(),
            first.purpose(),
            second.purpose(),
            choice.purpose(),
            Purpose::named("reserved"),
        ],
    )?;
    let text = experiment.record();
    assert!(text.starts_with("staged-math/experiment-rng/v2\n"));
    assert!(text.contains("purpose\tbath\t71\tnormal-f64-v1\thost\n"));
    let replay = ExperimentRng::restore(&text)?;
    assert_eq!(replay.record(), text);
    for invalid in [
        text.replace("/v2", "/v1"),
        text.replace("normal-f32-v1", "normal-f32-v2"),
        text.replace("cuda", "other"),
        text.replace("index-v1\t9", "index-v1\t09"),
        text.replace("\thost\n", "\n"),
    ] {
        assert!(ExperimentRng::restore(&invalid).is_err());
    }
    let switched = ExperimentRng::restore(&text.replace("\thost\n", "\tcuda\n"))?;
    assert!(matches!(
        switched.bind("A", 0, noise),
        Err(RandomError::IncompatibleSampler)
    ));
    assert!(matches!(
        replay.stream("A", 0),
        Err(RandomError::PairedSamplerRequired)
    ));
    assert!(matches!(
        replay.bind("B", 0, Purpose::fixed("bath", 71).standard_normal_f32(Host)),
        Err(RandomError::IncompatibleSampler)
    ));
    assert!(matches!(
        replay.bind("B", 0, Purpose::fixed("bath", 72).standard_normal_f64(Host)),
        Err(RandomError::IncompatibleSampler)
    ));
    assert!(matches!(
        replay.bind("B", 0, Purpose::named("first").unit_f32(1)),
        Err(RandomError::IncompatibleSampler)
    ));
    assert!(matches!(
        replay.bind("B", 0, Purpose::named("choice").uniform_index(4)),
        Err(RandomError::IncompatibleSampler)
    ));
    assert!(matches!(
        replay.bind("B", 0, Purpose::named("word").unit_f64(u64::MAX)),
        Err(RandomError::IncompatibleSampler)
    ));
    assert!(matches!(
        replay.bind("B", 0, device)?.host(),
        Err(RandomError::IncompatiblePlacement)
    ));
    let independent = replay.bind("free", 0, device)?.host()?.at(12);
    assert_eq!(
        independent.sample(5, 0).to_bits(),
        replay
            .stream("free", 0)?
            .at(12, replay.purpose("native")?)
            .event(5, 0)
            .standard_normal_f32()
            .to_bits()
    );

    let values = |e: &ExperimentRng, case: &str| -> Result<_> {
        let normal = e.bind(case, 0, noise)?.host()?.at(12);
        let index = e.bind(case, 0, choice)?.host()?.at(12);
        let raw = e.bind(case, 0, word)?.host()?.at(12);
        let single = e.bind(case, 0, first)?.host()?.at(12);
        let double = e.bind(case, 0, second)?.host()?.at(12);
        (0..1027)
            .map(|i| {
                let c = i % 7;
                Ok((
                    normal.sample(i, c).to_bits(),
                    index.sample(i, c)?,
                    raw.sample(i, c),
                    single.sample(i, c).to_bits(),
                    double.sample(i, c).to_bits(),
                ))
            })
            .collect::<Result<Vec<_>>>()
    };
    assert_eq!(values(&experiment, "A")?, values(&replay, "B")?);
    Ok(())
}

#[test]
fn pairing_policy_is_checked_by_case_and_replicate_and_survives_restore() -> Result<()> {
    let experiment = ExperimentRng::splitmix64_v1(
        71,
        [
            Stream::independent("solo", 1),
            Stream::paired("left", 0, "links"),
            Stream::paired("right", 0, "links"),
            Stream::paired("left", 1, "links"),
        ],
        [],
    )?;
    let saved = experiment.record();
    let restored = ExperimentRng::restore(&saved)?;
    for registry in [&experiment, &restored] {
        assert_eq!(registry.pairing_group("solo", 1)?, None);
        for (case, replicate) in [("left", 0), ("left", 1), ("right", 0)] {
            assert_eq!(registry.pairing_group(case, replicate)?, Some("links"));
            assert_eq!(
                registry.stream(case, replicate),
                Err(RandomError::PairedSamplerRequired)
            );
        }
        for (case, replicate) in [("solo", 0), ("right", 1), ("unknown", 0)] {
            assert_eq!(
                registry.pairing_group(case, replicate),
                Err(RandomError::UnknownStream)
            );
        }
        assert_eq!(registry.record(), saved);
    }
    Ok(())
}
