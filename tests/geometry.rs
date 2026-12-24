//! Standalone spatial checks. Integer image enumeration is independent of
//! the floating-point reduction used by the native operation.
use staged_math::{CartesianSpace, GeometryError::*};

#[test]
fn an_open_pair_and_a_periodic_pair_can_have_different_neighborhoods() {
    let open = CartesianSpace::<3>::open().unwrap();
    let cell = CartesianSpace::periodic([10.0, 12.0, 15.0]).unwrap();
    assert_eq!(open.periods(), None);
    assert_eq!(cell.periods(), Some(&[10.0, 12.0, 15.0]));
    let (a, b) = ([9.0, 1.0, 0.0], [2.0, 9.0, 15.0]);
    assert_eq!(open.displacement(a, b), Ok([-7.0, 8.0, 15.0]));
    assert_eq!(cell.displacement(a, b), Ok([3.0, -4.0, 0.0]));
    assert_eq!(cell.distance(a, b), Ok(5.0));
    assert!(open.distance(a, b).unwrap() > 5.0);
    assert_eq!(cell.displacement(b, a), Ok([-3.0, 4.0, 0.0]));
    // Translate each endpoint by a different whole number of box lengths.
    assert_eq!(
        cell.displacement([-21.0, 25.0, 15.0], [22.0, -15.0, -30.0]),
        cell.displacement(a, b)
    );
}

#[test]
fn nearest_image_matches_integer_enumeration_including_ties() {
    for period in 1_i32..=13 {
        let cell = CartesianSpace::periodic([f64::from(period)]).unwrap();
        // Enumerate the representatives in the centered cell using integer offsets.
        let center = |x: i32| (x + (period - 1) / 2).rem_euclid(period) - (period - 1) / 2;
        for from in -31..=31 {
            for to in -31..=31 {
                let direct = center(to) - center(from);
                let expected = [direct, direct - period, direct + period]
                    .into_iter()
                    .min_by_key(|x| x.abs())
                    .unwrap();
                let [dx] = cell
                    .displacement([f64::from(from)], [f64::from(to)])
                    .unwrap();
                let (a, b) = ([f64::from(from)], [f64::from(to)]);
                let image = cell.nearest_image(a, b).unwrap();
                assert_eq!(image, [i64::from((expected - (to - from)) / period)]);
                assert_eq!(cell.displacement_in_image(a, b, image), Ok([dx]));
                assert_eq!(
                    dx.to_bits(),
                    f64::from(expected).to_bits(),
                    "{period} {from} {to}"
                );
            }
        }
    }
}

#[test]
fn rounding_at_the_seam_does_not_erase_a_gap_or_reverse_a_near_tie() {
    let cell = CartesianSpace::periodic([2.0]).unwrap();
    let small = f64::EPSILON / 8.0;
    // Both ordinary subtractions round to +1. The closer images differ.
    assert_eq!(cell.displacement([small], [1.0]), Ok([1.0]));
    assert_eq!(cell.displacement([-small], [1.0]), Ok([-1.0]));
    assert_eq!(cell.displacement([1.0], [-small]), Ok([1.0]));
    assert_eq!(cell.displacement([-small], [0.0]), Ok([small]));
    let x = 1.0_f64.next_down();
    assert_eq!(cell.displacement([-x], [1.0]), Ok([x - 1.0]));
    assert_eq!(cell.displacement([1.0], [-x]), Ok([1.0 - x]));
}

#[test]
fn extreme_magnitudes_do_not_require_squaring_or_a_finite_unwrapped_difference() {
    let open = CartesianSpace::<2>::open().unwrap();
    let huge = f64::MAX;
    assert_eq!(open.distance([0.0; 2], [huge, 0.0]), Ok(huge));
    assert_eq!(open.distance([0.0; 2], [huge; 2]), Err(Overflow));
    assert_eq!(open.displacement([-huge; 2], [huge; 2]), Err(Overflow));
    let tiny = f64::from_bits(1);
    assert_eq!(open.distance([0.0; 2], [tiny, 0.0]), Ok(tiny));
    let cell = CartesianSpace::periodic([8.0, 3.0 * tiny]).unwrap();
    assert_eq!(
        cell.displacement([-huge, 0.0], [huge, 2.0 * tiny]),
        Ok([0.0, -tiny])
    );
}

#[test]
fn reject_empty_space_bad_periods_and_nonfinite_coordinates() {
    assert_eq!(CartesianSpace::<0>::open(), Err(EmptySpace));
    assert_eq!(CartesianSpace::periodic([]), Err(EmptySpace));
    for bad in [0.0, -0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(CartesianSpace::periodic([2.0, bad]), Err(InvalidPeriod));
    }
    for space in [
        CartesianSpace::open().unwrap(),
        CartesianSpace::periodic([4.0]).unwrap(),
    ] {
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(space.displacement([bad], [0.0]), Err(InvalidPosition));
            assert_eq!(space.distance([0.0], [bad]), Err(InvalidPosition));
        }
    }
}

#[test]
fn an_explicit_image_survives_stretching_and_reversal() {
    let space = CartesianSpace::periodic([10.0, 8.0]).unwrap();
    let a = [9.0, 1.0];
    let image = space.nearest_image(a, [1.0, 7.0]).unwrap();
    assert_eq!(image, [1, -1]);
    let b = [5.0, 3.0];
    assert_eq!(space.displacement(a, b), Ok([-4.0, 2.0]));
    assert_eq!(space.displacement_in_image(a, b, image), Ok([6.0, -6.0]));
    assert_eq!(space.displacement_in_image(b, a, [-1, 1]), Ok([-6.0, 6.0]));
    assert_eq!(
        space.displacement_in_image(a, [25.0, -13.0], image),
        Ok([26.0, -22.0])
    );
}

#[test]
fn explicit_images_preserve_small_gaps_and_reject_loss_of_winding() {
    let space = CartesianSpace::periodic([2.0]).unwrap();
    let near = 1.0_f64.next_down();
    assert_eq!(
        space.displacement_in_image([-near], [1.0], [-1]),
        Ok([near - 1.0])
    );
    assert_eq!(space.nearest_image([0.0], [f64::MAX]), Err(ImageRange));
    assert_eq!(
        space.displacement_in_image([0.0], [0.0], [(1_i64 << 53) + 1]),
        Err(ImageRange)
    );
    assert_eq!(space.nearest_image([f64::NAN], [0.0]), Err(InvalidPosition));
    assert_eq!(
        space.displacement_in_image([0.0], [f64::INFINITY], [0]),
        Err(InvalidPosition)
    );
    let open = CartesianSpace::<1>::open().unwrap();
    assert_eq!(open.nearest_image([12.0], [0.5]), Ok([0]));
    assert_eq!(open.displacement_in_image([12.0], [0.5], [0]), Ok([-11.5]));
    assert_eq!(
        open.displacement_in_image([12.0], [0.5], [1]),
        Err(NonzeroOpenImage)
    );
    let huge = CartesianSpace::periodic([f64::MAX]).unwrap();
    assert_eq!(huge.nearest_image([-f64::MAX], [f64::MAX]), Ok([-2]));
    assert_eq!(
        huge.displacement_in_image([-f64::MAX], [f64::MAX], [-2]),
        Ok([0.0])
    );
    assert_eq!(huge.displacement_in_image([0.0], [0.0], [2]), Err(Overflow));
}

#[test]
fn formation_preserves_an_odd_quotient_before_the_final_image_adjustment() {
    // 5 * 2^53 + 8 has integer quotient 2^53+1 and remainder 3.
    // The final adjustment yields an even, exactly representable image.
    let space = CartesianSpace::periodic([5.0]).unwrap();
    let x = 45_035_996_273_704_968.0;
    let image = space.nearest_image([x], [0.0]).unwrap();
    assert_eq!(image, [(1_i64 << 53) + 2]);
    assert_eq!(space.displacement_in_image([x], [0.0], image), Ok([2.0]));
}

#[test]
fn relative_crossings_are_checked_after_cancellation() {
    let cell = CartesianSpace::periodic([10.0]).unwrap();
    assert_eq!(
        cell.image_after_crossings([1], [i64::MAX], [i64::MAX]),
        Ok([1])
    );
    assert_eq!(cell.image_after_crossings([-1], [3], [-2]), Ok([-6]));
    assert_eq!(
        cell.image_after_crossings([0], [i64::MIN], [i64::MAX]),
        Err(ImageRange)
    );
    assert_eq!(
        cell.image_after_crossings([1_i64 << 53], [0], [1]),
        Err(ImageRange)
    );
    let open = CartesianSpace::<1>::open().unwrap();
    assert_eq!(
        open.image_after_crossings([0], [1], [1]),
        Err(NonzeroOpenImage)
    );
}
