//! Public indexed randomness checks. No dependency on execution or a global pool.
use staged_math::random::{ExperimentRng, IndexedRng, Purpose, RandomError, Stream, domain};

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
    assert_eq!(experiment.stream("A", 0)?.seed(), 1_776_878_045_060_680_397);
    assert_eq!(
        experiment.stream("A", 1)?.seed(),
        14_976_176_820_661_570_191
    );
    assert_eq!(
        experiment.stream("μ-force", u64::MAX)?.seed(),
        16_158_056_340_349_696_019
    );
    assert_eq!(experiment.stream("A", 0)?, experiment.stream("B", 0)?);
    assert_ne!(
        experiment.stream("A", 0)?,
        experiment.stream("comparison", 0)?
    );
    assert_eq!(experiment.stream("B", 1), Err(RandomError::UnknownStream));
    assert_eq!(
        experiment.purpose("future"),
        Err(RandomError::UnknownPurpose)
    );
    let subset = ExperimentRng::splitmix64_v1(17, [declarations[2]], [])?;
    assert_eq!(subset.stream("B", 0)?, experiment.stream("A", 0)?);
    let changed = ExperimentRng::splitmix64_v1(18, declarations, purposes)?;
    assert_ne!(experiment.stream("A", 0)?, changed.stream("A", 0)?);
    let a = experiment.stream("A", 0)?.at(7, 71).event(13, 5);
    let b = experiment.stream("B", 0)?.at(7, 71).event(13, 5);
    // A sampler's rejection count cannot advance another event or its partner.
    for bound in [3, 127, u64::MAX / 2 + 2, u64::MAX] {
        assert_eq!(a.uniform_index(bound)?, b.uniform_index(bound)?);
    }
    assert_eq!(
        a.standard_normal_f64().to_bits(),
        b.standard_normal_f64().to_bits()
    );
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
