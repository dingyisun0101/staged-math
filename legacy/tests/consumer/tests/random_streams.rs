#![cfg(feature = "random-streams")]
//! Failure preservation and independent initialization of native random streams.
use staged_math::algorithm::random::{
    NativeDistribution as Distribution, NativeRandomStream, RandomStreamLayout, ResolvedRng,
    RngMethod,
};
#[test]
fn distribution_errors_preserve_both_destination_and_stream_and_validate_empty_outputs() {
    let identity = ResolvedRng::new(78123, RngMethod::Pcg64);
    let valid = Distribution::Uniform {
        minimum: 0f32,
        maximum: 1.,
    };
    let mut stream =
        NativeRandomStream::new(identity, valid, RandomStreamLayout::ContiguousLanesVersion1)
            .unwrap();
    let mut reference = stream.clone();
    assert!(
        stream
            .set_distribution(Distribution::Uniform {
                minimum: 1.,
                maximum: 0.
            })
            .is_err()
    );
    assert_eq!(stream.distribution(), valid);
    stream
        .set_distribution(Distribution::Normal {
            mean: f32::MAX,
            standard_deviation: f32::MAX,
        })
        .unwrap();
    let mut destination = [7.; 128];
    assert!(stream.fill_slice(&mut destination).is_err());
    assert_eq!(destination, [7.; 128]);
    stream.set_distribution(valid).unwrap();
    let mut expected = [0.; 128];
    reference.fill_slice(&mut expected).unwrap();
    stream.fill_slice(&mut destination).unwrap();
    assert_eq!(destination, expected);
    assert!(
        NativeRandomStream::<i8>::new(
            identity,
            Distribution::UniformInteger {
                minimum: 2,
                maximum: 1
            },
            RandomStreamLayout::ContiguousLanesVersion1
        )
        .is_err()
    );
    assert!(
        NativeRandomStream::<f32>::new(
            identity,
            Distribution::Bernoulli {
                probability: f64::NAN
            },
            RandomStreamLayout::ContiguousLanesVersion1
        )
        .is_err()
    );
    let mut bools = NativeRandomStream::<bool>::new(
        identity,
        Distribution::Bernoulli { probability: 1. },
        RandomStreamLayout::ContiguousLanesVersion1,
    )
    .unwrap();
    let mut outcomes = [false; 5];
    bools.fill_slice(&mut outcomes).unwrap();
    assert_eq!(outcomes, [true; 5]);
}

#[cfg(feature = "cpu")]
#[test]
fn seeded_mathematical_recipes_bind_once_and_initialize_fresh_lanes() {
    use staged_math::{
        algorithm::random::{
            seeded_bernoulli, seeded_normal, seeded_uniform, seeded_uniform_integer,
        },
        execution::ExecutionContext,
        integer, real,
        tensor::{Axis, Tensor},
    };
    let context = ExecutionContext::cpu().unwrap();
    let axis = Axis::with_length(33)
        .and_then(|declared_axis| declared_axis.with_name("site"))
        .unwrap();
    let identity = ResolvedRng::new(78123, RngMethod::ChaCha12);
    let mut definition = Tensor::declare([axis.clone()]).unwrap();
    definition
        .with_initializer(
            seeded_uniform(identity)
                .minimum(real!(-2))
                .maximum(real!(3)),
        )
        .unwrap();
    let prepared = definition.prepare(&context).unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let mut stream = NativeRandomStream::<f32>::new(
        identity,
        Distribution::Uniform {
            minimum: -2.,
            maximum: 3.,
        },
        RandomStreamLayout::ContiguousLanesVersion1,
    )
    .unwrap();
    let mut expected = vec![0.; 33];
    stream.fill_slice(&mut expected).unwrap();
    for _ in 0..2 {
        assert_eq!(
            prepared
                .instantiate()
                .unwrap()
                .observe()
                .unwrap()
                .native_values::<f32>()
                .unwrap(),
            expected
        );
    }
    let double = definition
        .with_representation::<f64>()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(double.representation_name(), "f64");
    let mut normal = Tensor::declare([axis.clone()]).unwrap();
    normal
        .with_initializer(
            seeded_normal(identity)
                .mean(real!(2))
                .standard_deviation(real!(0.5)),
        )
        .unwrap();
    let mut stream = NativeRandomStream::<f32>::new(
        identity,
        Distribution::Normal {
            mean: 2.,
            standard_deviation: 0.5,
        },
        RandomStreamLayout::ContiguousLanesVersion1,
    )
    .unwrap();
    stream.fill_slice(&mut expected).unwrap();
    assert_eq!(
        normal
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .unwrap()
            .observe()
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        expected
    );
    let mut integers = Tensor::declare([axis.clone()]).unwrap();
    integers
        .with_initializer(
            seeded_uniform_integer(identity)
                .minimum(integer!(0))
                .maximum(integer!(65535)),
        )
        .unwrap();
    let integers = integers
        .with_integer_bounds(staged_math::scalar::IntegerBounds::inclusive(0..=65535u32).unwrap())
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(integers.representation_name(), "u16");
    let mut wide = Tensor::declare([axis.clone()]).unwrap();
    wide.with_initializer(
        seeded_uniform_integer(identity)
            .minimum(integer!(0))
            .maximum(integer!(340282366920938463463374607431768211455)),
    )
    .unwrap();
    let wide = wide
        .with_integer_bounds(staged_math::scalar::IntegerBounds::inclusive(0..=u128::MAX).unwrap())
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert_eq!(wide.representation_name(), "u128");
    let mut bools = Tensor::declare([axis.clone()]).unwrap();
    bools
        .with_initializer(seeded_bernoulli(identity).probability(real!(1)))
        .unwrap();
    let bools = bools
        .with_domain::<staged_math::domain::Boolean>()
        .unwrap()
        .prepare(&context)
        .and_then(|prepared| prepared.instantiate())
        .unwrap();
    assert!(
        bools
            .observe()
            .unwrap()
            .native_values::<bool>()
            .unwrap()
            .iter()
            .all(|&value| value)
    );
    let empty = Axis::with_length(0)
        .and_then(|declared_axis| declared_axis.with_name("empty"))
        .unwrap();
    let mut invalid = Tensor::declare([empty]).unwrap();
    invalid
        .with_initializer(seeded_uniform(identity).minimum(real!(2)).maximum(real!(1)))
        .unwrap();
    assert!(
        invalid
            .prepare(&context)
            .and_then(|prepared| prepared.instantiate())
            .is_err()
    );
}
