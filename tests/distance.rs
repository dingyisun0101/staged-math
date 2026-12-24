//! Binary64 rounding and inclusion at the exact boundary of a pair.
use staged_math::{CartesianSpace, DISTANCE_VERSION, GeometryError, PairMode, PairWorkspace};

fn pair(x: f64, y: f64) -> f64 {
    CartesianSpace::open()
        .unwrap()
        .distance([0.0; 2], [x, y])
        .unwrap()
}

#[test]
fn halfway_lengths_round_to_even_on_either_side_of_a_grid_point() {
    // 3s and 4s are exact for both odd s. The hypotenuse 5s lies exactly
    // halfway between two binary64 numbers in the next exponent bin.
    for (s, expected, rounds_down) in [
        (2_251_799_813_685_249.0, 11_258_999_068_426_244.0, true),
        (2_251_799_813_685_251.0, 11_258_999_068_426_256.0, false),
    ] {
        let x = 3.0 * s;
        let y = 4.0 * s;
        assert_eq!(pair(x, y), expected);
        assert_eq!(pair(-y, x), expected);
        assert_eq!(
            pair(x.next_down(), y),
            if rounds_down {
                expected
            } else {
                expected.next_down()
            }
        );
        assert_eq!(
            pair(x.next_up(), y),
            if rounds_down {
                expected.next_up()
            } else {
                expected
            }
        );
    }
}

#[test]
fn the_cutoff_is_inclusive_across_the_normal_exponent_range() {
    assert_eq!(DISTANCE_VERSION, "cartesian-distance-v1");
    let space = CartesianSpace::<2>::open().unwrap();
    let mut work = PairWorkspace::new(2).unwrap();
    // sqrt(26) rounded by the integer reference in the CUDA cutoff check.
    let fraction = 0x0004_6565_5f12_2ff6;
    for exponent in 1..=2044_u64 {
        let x = f64::from_bits(exponent << 52);
        let radius = f64::from_bits(((exponent + 2) << 52) | fraction);
        let points = [[0.0; 2], [-x, 5.0 * x]];
        assert_eq!(space.distance(points[0], points[1]), Ok(radius));
        for (r, count) in [(radius.next_down(), 0), (radius, 1), (radius.next_up(), 1)] {
            let view = space.neighbors(&points, r).unwrap();
            assert_eq!(view.pairs(PairMode::Unordered).count(), count);
            assert_eq!(
                view.indexed_pairs(PairMode::Directed, &mut work)
                    .unwrap()
                    .count(),
                2 * count
            );
        }
    }
}

#[test]
fn subnormals_gap_threshold_overflow_and_positive_zero() {
    let tiny = f64::from_bits(1);
    assert_eq!(pair(tiny, tiny), tiny);
    assert_eq!(pair(3.0 * tiny, 4.0 * tiny), 5.0 * tiny);
    assert_eq!(
        pair(f64::MIN_POSITIVE.next_down(), tiny),
        f64::MIN_POSITIVE.next_down()
    );
    assert_eq!(pair(-0.0, 0.0).to_bits(), 0);
    let threshold: f64 = 1.0 / 67_108_864.0;
    assert_eq!(pair(1.0, threshold.next_down()), 1.0);
    assert_eq!(pair(1.0, threshold), 1.0);
    assert_eq!(pair(1.0, threshold.next_up()), 1.0_f64.next_up());
    assert_eq!(pair(f64::MAX, tiny), f64::MAX);
    let space = CartesianSpace::<3>::open().unwrap();
    let points = [[0.0; 3], [f64::MAX, f64::MAX, 1.0]];
    assert_eq!(
        space.distance(points[0], points[1]),
        Err(GeometryError::Overflow)
    );
    assert_eq!(
        space
            .neighbors(&points, f64::MAX)
            .unwrap()
            .pairs(PairMode::Unordered)
            .count(),
        0
    );
}

#[test]
fn each_component_rounds_before_the_next() {
    // sqrt(round(sqrt(2))² + 1) rounds one unit above round(sqrt(3)).
    let space = CartesianSpace::<3>::open().unwrap();
    let r = space.distance([0.0; 3], [1.0; 3]).unwrap();
    assert_eq!(r.to_bits(), 0x3ffb_b67a_e858_4cab);
    assert_eq!(r, 3.0_f64.sqrt().next_up());
}
